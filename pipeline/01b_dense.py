#!/usr/bin/env python3
"""
STAGE 1B: COLMAP Dense Reconstruction

Run COLMAP's Multi-View Stereo (MVS) pipeline to create a dense point cloud.
This runs AFTER sparse reconstruction (01_process.py) and produces the
reference point cloud for comparison against NeRF output.

PIPELINE:
    1. Image undistortion - Undistort images using calibration from sparse
    2. Patch match stereo - Compute depth maps for each image
    3. Stereo fusion     - Fuse depth maps into dense point cloud

OUTPUT:
    <data_dir>/colmap/dense/0/fused.ply

REQUIREMENTS:
    - COLMAP with CUDA support (for patch_match_stereo)
    - Completed sparse reconstruction (01_process.py)

USAGE:
    # Basic usage (auto-detect paths)
    python 01b_dense.py --data /projects/my_scene

    # With explicit paths
    python 01b_dense.py --data /projects/my_scene \
        --images /projects/my_scene/images \
        --sparse /projects/my_scene/colmap/sparse/0

    # Adjust quality settings
    python 01b_dense.py --data /projects/my_scene --quality high

    # Skip geometric consistency pass (fallback if geom pass crashes)
    python 01b_dense.py --data /projects/my_scene --no-geom-consistency

NOTES:
    - This is computationally expensive (GPU recommended)
    - On Unity HPC, request a GPU node: #SBATCH --gres=gpu:1
    - Memory usage scales with image count and resolution
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Try to import helpers if available
try:
    from utils.helpers import print_banner, print_success, print_error, print_warning, run_command
except ImportError:
    def print_banner(text: str) -> None:
        print(f"\n{'='*60}")
        print(f"  {text}")
        print(f"{'='*60}\n")

    def print_success(text: str) -> None:
        print(f"✓ {text}")

    def print_error(text: str) -> None:
        print(f"✗ ERROR: {text}")

    def print_warning(text: str) -> None:
        print(f"WARNING: {text}")

    def run_command(cmd: str, description: str, exit_on_error: bool = True) -> Tuple[int, str, str]:
        print(f"\n>>> {description}")
        print(f"    {cmd}\n")
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0 and exit_on_error:
            print_error(f"Command failed: {result.stderr}")
            sys.exit(1)
        return result.returncode, result.stdout, result.stderr


def find_sparse_model(data_dir: Path) -> Path:
    """Find COLMAP sparse model directory."""
    search_paths = [
        data_dir / "colmap" / "sparse" / "0",
        data_dir / "colmap" / "sparse",
        data_dir / "sparse" / "0",
        data_dir / "sparse",
    ]

    for path in search_paths:
        if path.exists() and (path / "cameras.bin").exists():
            return path

    # Try glob search
    sparse_dirs = list(data_dir.glob("**/cameras.bin"))
    if sparse_dirs:
        return sparse_dirs[0].parent

    raise FileNotFoundError(
        f"COLMAP sparse model not found in {data_dir}.\n"
        "Run sparse reconstruction first with 01_process.py"
    )


def find_images_dir(data_dir: Path) -> Path:
    """Find images directory."""
    search_paths = [
        data_dir / "images",
        data_dir / "colmap" / "images",
        data_dir / "input",
    ]

    for path in search_paths:
        if path.exists():
            has_images = (
                any(path.glob("*.jpg")) or
                any(path.glob("*.jpeg")) or
                any(path.glob("*.JPG")) or
                any(path.glob("*.JPEG")) or
                any(path.glob("*.png")) or
                any(path.glob("*.PNG"))
            )
            if has_images:
                return path

    raise FileNotFoundError(f"Images directory not found in {data_dir}")


def run_dense_reconstruction(
    data_dir: Path,
    images_dir: Optional[Path] = None,
    sparse_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    quality: str = "medium",
    gpu_index: str = "0",
    geom_consistency: bool = True,
) -> Path:
    """
    Run COLMAP dense reconstruction pipeline.

    Args:
        data_dir: Project data directory
        images_dir: Path to images (auto-detected if None)
        sparse_dir: Path to sparse model (auto-detected if None)
        output_dir: Output directory (default: data_dir/colmap/dense)
        quality: Quality preset (low, medium, high)
        gpu_index: GPU index for CUDA operations
        geom_consistency: Run geometric consistency pass (default True).
                          Set False if patch_match_stereo crashes on the
                          geom pass (exit 134 / SIGABRT).

    Returns:
        Path to fused.ply output file
    """
    # Auto-detect paths if not specified
    if images_dir is None:
        images_dir = find_images_dir(data_dir)
    if sparse_dir is None:
        sparse_dir = find_sparse_model(data_dir)
    if output_dir is None:
        output_dir = data_dir / "colmap" / "dense"

    print(f"Images directory: {images_dir}")
    print(f"Sparse model: {sparse_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Quality preset: {quality}")
    print(f"Geom consistency: {geom_consistency}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    dense_workspace = output_dir / "0"
    dense_workspace.mkdir(exist_ok=True)

    # Quality settings
    # NOTE: max_image_size must be consistent between undistorter and
    # PatchMatchStereo to avoid dimension mismatch crashes (COLMAP bug).
    # Always use even numbers divisible by 4 for best compatibility.
    quality_settings = {
        "low": {
            "max_image_size": 1000,
            "window_radius": 3,
            "num_iterations": 3,
        },
        "medium": {
            "max_image_size": 1920,
            "window_radius": 5,
            "num_iterations": 5,
        },
        "high": {
            "max_image_size": 2560,
            "window_radius": 7,
            "num_iterations": 7,
        },
    }

    settings = quality_settings.get(quality, quality_settings["medium"])

    # Step 1: Image Undistortion
    print_banner("STEP 1: IMAGE UNDISTORTION")

    undistort_cmd = f"""colmap image_undistorter \
        --image_path {images_dir} \
        --input_path {sparse_dir} \
        --output_path {dense_workspace} \
        --output_type COLMAP \
        --max_image_size {settings['max_image_size']}"""

    run_command(undistort_cmd, "Undistorting images")
    print_success("Image undistortion complete")

    # Step 2: Patch Match Stereo (requires CUDA)
    print_banner("STEP 2: PATCH MATCH STEREO")

    # Clear stale depth maps from any previous run before starting.
    # Leftover depth maps made at a different max_image_size cause COLMAP's
    # geometric consistency pass to SIGABRT (exit 134) due to dimension
    # mismatches between the old depth maps and the freshly undistorted images.
    depth_maps_dir = dense_workspace / "stereo" / "depth_maps"
    if depth_maps_dir.exists():
        print_warning(f"Clearing stale depth maps: {depth_maps_dir}")
        shutil.rmtree(depth_maps_dir)
        depth_maps_dir.mkdir()
        print_success("Stale depth maps cleared")

    geom_flag = "true" if geom_consistency else "false"
    stereo_cmd = f"""colmap patch_match_stereo \
        --workspace_path {dense_workspace} \
        --workspace_format COLMAP \
        --PatchMatchStereo.window_radius {settings['window_radius']} \
        --PatchMatchStereo.num_iterations {settings['num_iterations']} \
        --PatchMatchStereo.geom_consistency {geom_flag} \
        --PatchMatchStereo.max_image_size {settings['max_image_size']} \
        --PatchMatchStereo.gpu_index {gpu_index}"""

    returncode, stdout, stderr = run_command(stereo_cmd, "Computing depth maps", exit_on_error=False)

    if returncode != 0:
        if "CUDA" in stderr or "GPU" in stderr:
            print_error(
                "Patch match stereo requires CUDA GPU.\n"
                "On Unity HPC, request a GPU node:\n"
                "  #SBATCH --gres=gpu:1\n"
                "  module load cuda/12.1"
            )
        elif geom_consistency:
            print_error(
                f"Stereo matching failed (exit {returncode}).\n"
                "If this is a SIGABRT (exit 134) on the geometric consistency\n"
                "pass, try rerunning with --no-geom-consistency to skip it."
            )
        else:
            print_error(f"Stereo matching failed:\n{stderr}")
        sys.exit(1)

    print_success("Stereo matching complete")

    # Step 3: Stereo Fusion
    print_banner("STEP 3: STEREO FUSION")

    # Use photometric depth maps if geom consistency was skipped
    input_type = "geometric" if geom_consistency else "photometric"
    output_ply = dense_workspace / "fused.ply"

    fusion_cmd = f"""colmap stereo_fusion \
        --workspace_path {dense_workspace} \
        --workspace_format COLMAP \
        --input_type {input_type} \
        --output_path {output_ply}"""

    run_command(fusion_cmd, "Fusing depth maps into point cloud")

    if not output_ply.exists():
        print_error(f"Fusion failed - output file not created: {output_ply}")
        sys.exit(1)

    print_success(f"Dense reconstruction complete: {output_ply}")

    return output_ply


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1B: COLMAP Dense Reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage (auto-detect paths)
    python 01b_dense.py --data /projects/my_scene

    # With explicit paths
    python 01b_dense.py --data /projects/my_scene \\
        --images /projects/my_scene/images \\
        --sparse /projects/my_scene/colmap/sparse/0

    # High quality reconstruction
    python 01b_dense.py --data /projects/my_scene --quality high

    # Skip geometric consistency (fallback if exit 134 crash)
    python 01b_dense.py --data /projects/my_scene --no-geom-consistency

    # Specify GPU
    python 01b_dense.py --data /projects/my_scene --gpu 1

Quality presets:
    low    : Faster, lower resolution (max 1000px)
    medium : Balanced (max 1920px) [default]
    high   : High quality (max 2560px)
        """
    )

    parser.add_argument("--data", "-d", type=str, required=True,
                        help="Project data directory")
    parser.add_argument("--images", "-i", type=str,
                        help="Path to images directory (auto-detected if not specified)")
    parser.add_argument("--sparse", "-s", type=str,
                        help="Path to sparse model directory (auto-detected if not specified)")
    parser.add_argument("--output", "-o", type=str,
                        help="Output directory for dense reconstruction")
    parser.add_argument("--quality", "-q", type=str, default="medium",
                        choices=["low", "medium", "high"],
                        help="Quality preset (default: medium)")
    parser.add_argument("--gpu", "-g", type=str, default="0",
                        help="GPU index for CUDA operations (default: 0)")
    parser.add_argument("--no-geom-consistency", action="store_true",
                        help="Skip geometric consistency pass. Use if patch_match_stereo "
                             "crashes with exit 134 (SIGABRT) on the geom pass. Fuses "
                             "photometric depth maps instead (slightly lower quality).")

    args = parser.parse_args()

    data_dir = Path(args.data)

    if not data_dir.exists():
        print_error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    print_banner("STAGE 1B: COLMAP DENSE RECONSTRUCTION")

    output_ply = run_dense_reconstruction(
        data_dir=data_dir,
        images_dir=Path(args.images) if args.images else None,
        sparse_dir=Path(args.sparse) if args.sparse else None,
        output_dir=Path(args.output) if args.output else None,
        quality=args.quality,
        gpu_index=args.gpu,
        geom_consistency=not args.no_geom_consistency,
    )

    print_banner("STAGE 1B COMPLETE")
    print(f"Dense point cloud: {output_ply}")

    # Get point count
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(str(output_ply))
        print(f"Point count: {len(pcd.points):,}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()