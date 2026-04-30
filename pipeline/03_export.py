#!/usr/bin/env python3
"""
STAGE 3: Export Model

Export trained NeRF model to point cloud or mesh format.

EXPORT TYPES:
    pointcloud      : Sample points from density field (.ply)
                      - Fast, lightweight
                      - Good for comparison metrics and Poisson meshing in 04_compare.py
                      - Default: 1,000,000 points (higher = better Poisson mesh quality)
                      - Exports with normals (--normal-method open3d) by default

    tsdf            : TSDF fusion mesh (.ply)
                      - Watertight mesh
                      - Good for volume calculations
                      - Adjustable resolution

    poisson         : Poisson surface reconstruction (.ply)
                      - Smooth surfaces
                      - Fills holes
                      - May over-smooth details

    marching-cubes  : Direct density to mesh (.ply)
                      - Fast export
                      - Can be noisy

    gaussian-splat  : Gaussian splat data (.splat)
                      - Only for splatfacto models
                      - For real-time rendering

USAGE:
    # Export as point cloud (default, 1M points with normals)
    python 03_export.py --data /path/to/project

    # Export as TSDF mesh
    python 03_export.py --data /path/to/project --type tsdf

    # Multiple export types
    python 03_export.py --data /path/to/project --type pointcloud tsdf

    # Custom point count
    python 03_export.py --data /path/to/project --num-points 2000000

    # High resolution mesh
    python 03_export.py --data /path/to/project --type tsdf --resolution 512

NOTE ON POINT COUNT:
    The point cloud is used by 04_compare.py for Poisson mesh reconstruction
    to compute volume, surface area, height, and length. More points = better
    mesh quality. Recommended minimums:
        Quick preview:      500,000
        Standard analysis:  1,000,000  (default)
        High quality:       2,000,000+

OUTPUT:
    Creates exports/<type>/ directory containing:
        - point_cloud.ply   (for pointcloud export, includes normals)
        - mesh.ply          (for mesh exports)
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.helpers import (
    run_command,
    check_environment,
    find_config_file,
    find_exported_files,
    print_banner,
    print_success,
    print_error,
)


# Available export types
EXPORT_TYPES = [
    "pointcloud",
    "tsdf",
    "poisson",
    "marching-cubes",
    "gaussian-splat",
]


def export_model(config_path: str, export_type: str, output_dir: str, extra_args: str = "") -> bool:
    """
    Export trained model to point cloud or mesh.

    Args:
        config_path: Path to trained model's config.yml
        export_type: Type of export (pointcloud, tsdf, etc.)
        output_dir: Directory to save exported files
        extra_args: Additional arguments for ns-export

    Returns:
        True if successful, False otherwise
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Build command
    command = f'ns-export {export_type} --load-config "{config_path}" --output-dir "{output_dir}"'

    if extra_args:
        command += f" {extra_args}"

    # Run export
    returncode, _, _ = run_command(command, f"Exporting model as {export_type}")

    return returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Export trained model to point cloud or mesh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Export as point cloud (default — 1M points with normals)
    python 03_export.py --data /projects/my_scene

    # Export as TSDF mesh (good for volume calculation)
    python 03_export.py --data /projects/my_scene --type tsdf

    # Export both point cloud and mesh
    python 03_export.py --data /projects/my_scene --type pointcloud tsdf

    # Higher quality point cloud for detailed iceberg analysis
    python 03_export.py --data /projects/my_scene --num-points 2000000

    # High resolution TSDF mesh
    python 03_export.py --data /projects/my_scene --type tsdf --resolution 512

    # Export gaussian splat (only for splatfacto models)
    python 03_export.py --data /projects/my_scene --type gaussian-splat

Export Type Recommendations:
    - Quick visualization:        pointcloud
    - Volume/surface area:        pointcloud → fed into 04_compare.py --measure
    - Watertight mesh directly:   tsdf
    - Smooth surface:             poisson
    - Comparison metrics:         pointcloud
        """
    )

    parser.add_argument("--data", "-d", type=str, required=True,
                        help="Path to project directory (containing outputs/)")
    parser.add_argument("--type", "-t", type=str, nargs='+',
                        default=["pointcloud"],
                        choices=EXPORT_TYPES,
                        help="Export type(s) (default: pointcloud)")
    parser.add_argument("--output", "-o", type=str,
                        help="Custom output directory (default: <data>/exports/<type>)")
    parser.add_argument("--num-points", type=int, default=1000000,
                        help="Number of points for pointcloud export (default: 1000000). "
                             "Higher = better Poisson mesh quality in 04_compare.py --measure")
    parser.add_argument("--resolution", type=int, default=256,
                        help="Resolution for mesh exports (default: 256)")
    parser.add_argument("--no-normals", action="store_true",
                        help="Skip normal estimation during pointcloud export (not recommended)")
    parser.add_argument("--export-args", type=str, default="",
                        help="Additional arguments for ns-export")

    args = parser.parse_args()

    # Validate data directory
    data_dir = Path(args.data)
    if not data_dir.exists():
        print_error(f"Data directory does not exist: {data_dir}")
        sys.exit(1)

    # Print banner
    print_banner("STAGE 3: EXPORT MODEL")

    # Check environment
    if not check_environment(require_colmap=False):
        sys.exit(1)

    # Find config file
    config_path = find_config_file(str(data_dir))
    if not config_path:
        print_error("Could not find trained model config.yml")
        print("Make sure you ran 02_train.py first")
        sys.exit(1)

    # Print configuration
    print(f"Data directory: {data_dir}")
    print(f"Config file:    {config_path}")
    print(f"Export types:   {', '.join(args.type)}")
    if "pointcloud" in args.type:
        print(f"Point count:    {args.num_points:,}")
        print(f"Normals:        {'disabled' if args.no_normals else 'enabled (open3d)'}")

    # Process each export type
    export_paths = []
    for export_type in args.type:
        # Determine output directory
        if args.output:
            output_dir = Path(args.output) / export_type
        else:
            output_dir = data_dir / "exports" / export_type

        # Build extra arguments based on export type
        extra_args = args.export_args

        if export_type == "pointcloud":
            extra_args += f" --num-points {args.num_points}"
            # Normal estimation is required for good Poisson reconstruction in 04_compare.py
            if not args.no_normals:
                extra_args += " --normal-method open3d"

        elif export_type in ["tsdf", "marching-cubes"]:
            extra_args += f" --resolution {args.resolution}"

        elif export_type == "poisson":
            extra_args += f" --num-points {args.num_points}"
            extra_args += " --normal-method open3d"

        # Run export
        print(f"\n--- Exporting {export_type} ---")
        success = export_model(str(config_path), export_type, str(output_dir), extra_args.strip())

        if success:
            export_paths.append((export_type, output_dir))
        else:
            print_error(f"Failed to export {export_type}")

    # Summary
    if export_paths:
        print_banner("STAGE 3 COMPLETE")
        print_success("Export(s) completed!")
        print("\nExported files:")
        for export_type, output_dir in export_paths:
            files = find_exported_files(str(output_dir))
            for f in files:
                print(f"  {export_type}: {f}")

        # Point to next stage
        pcd_exports = [(t, d) for t, d in export_paths if t == "pointcloud"]
        if pcd_exports:
            pcd_dir = pcd_exports[0][1]
            print(f"\nNext step — compare + measure:")
            print(f"  python 04_compare.py \\")
            print(f"      --nerf {pcd_dir}/point_cloud.ply \\")
            print(f"      --colmap <data>/colmap/dense/0/fused.ply \\")
            print(f"      --align --measure")
            print(f"\n  Measurements only (no COLMAP needed):")
            print(f"  python 04_compare.py \\")
            print(f"      --nerf {pcd_dir}/point_cloud.ply \\")
            print(f"      --measure --skip-compare")
    else:
        print_error("All exports failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
