#!/usr/bin/env python3
"""
STAGE 4: Compare COLMAP Dense Reconstruction to NeRF Output
         + Iceberg Geometric Measurements

Compares COLMAP's dense reconstruction against NeRFStudio's exported point cloud,
then computes physical measurements from the NeRF point cloud (which is higher
quality than mesh exports):

    - Volume (via Poisson closed mesh reconstruction from NeRF point cloud)
    - Surface Area (from the same closed mesh)
    - Longest horizontal length (bounding dimension in XZ plane)
    - Tallest height (Y-axis extent)

WHY NERF POINT CLOUD FOR MEASUREMENTS?
    NeRFStudio point clouds consistently outperform mesh exports in geometric
    fidelity. We use Poisson reconstruction to generate a closed mesh from the
    NeRF point cloud specifically for volume/area calculations, rather than
    using any direct mesh output.

USAGE:
    # Basic comparison only
    python 04_compare.py --colmap fused.ply --nerf point_cloud.ply

    # Comparison + measurements
    python 04_compare.py --colmap fused.ply --nerf point_cloud.ply --measure

    # With ICP alignment (recommended if coordinate frames differ)
    python 04_compare.py --colmap fused.ply --nerf point_cloud.ply --align --measure

    # Scale + align (use if reconstructions are at different scales)
    python 04_compare.py --colmap fused.ply --nerf point_cloud.ply --scale-align --measure

    # Full pipeline with metric scale factor
    python 04_compare.py \\
        --colmap /projects/iceberg/colmap/dense/0/fused.ply \\
        --nerf /projects/iceberg/exports/pointcloud/point_cloud.ply \\
        --align --measure \\
        --scale-factor 0.5643 \\
        --output /projects/iceberg/comparison_metrics.json \\
        --visualize-colmap /projects/iceberg/colmap_disagreement.ply \\
        --visualize-nerf /projects/iceberg/nerf_disagreement.ply \\
        --export-mesh /projects/iceberg/iceberg_closed_mesh.ply

UNITS:
    All measurements are in COLMAP units by default.
    Pass --scale-factor (from scale_factor.json) to convert to meters.
    Volume scales by factor^3, area by factor^2, lengths by factor^1.

DEPENDENCIES:
    Required: numpy, scipy, open3d
    Install:  pip install numpy scipy open3d
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    from scipy.spatial import KDTree, ConvexHull
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("WARNING: scipy not found. Install with: pip install scipy")

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("WARNING: open3d not found. Install with: pip install open3d")


# ─────────────────────────────────────────────────────────────────────────────
# PRINTING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def print_banner(title: str):
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)

def print_success(msg: str):
    print(f"✓ {msg}")

def print_error(msg: str):
    print(f"✗ ERROR: {msg}", file=sys.stderr)

def print_warning(msg: str):
    print(f"⚠ WARNING: {msg}")

def print_section(title: str):
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print('─' * 50)


# ─────────────────────────────────────────────────────────────────────────────
# POINT CLOUD I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_point_cloud(path: str) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Point cloud not found: {path}")

    if HAS_OPEN3D:
        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points)
        if len(points) == 0:
            raise ValueError(f"No points loaded from: {path}")
        return points
    else:
        return _parse_ply_fallback(path)


def _parse_ply_fallback(path: Path) -> np.ndarray:
    points = []
    n_vertices = 0

    with open(path, 'rb') as f:
        while True:
            line = f.readline().decode('ascii', errors='ignore').strip()
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
            elif line == "end_header":
                break

        for _ in range(n_vertices):
            line = f.readline().decode('ascii', errors='ignore').strip()
            vals = line.split()
            if len(vals) >= 3:
                points.append([float(vals[0]), float(vals[1]), float(vals[2])])

    if not points:
        raise ValueError(f"Could not parse point cloud: {path}")

    return np.array(points)


def load_point_cloud_with_normals(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if not HAS_OPEN3D:
        return load_point_cloud(path), None

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals) if pcd.has_normals() else None
    return points, normals


def save_colored_pointcloud(
    points: np.ndarray,
    distances: np.ndarray,
    output_path: str,
    label: str = "points"
):
    if not HAS_OPEN3D:
        print_warning(f"Open3D required for colored export — skipping {label}")
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    max_dist = np.percentile(distances, 95)
    normalized = np.clip(distances / max_dist, 0, 1) if max_dist > 0 else np.zeros_like(distances)
    colors = plt.get_cmap('jet')(normalized)[:, :3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(output_path, pcd)
    print_success(f"Saved colored cloud ({label}): {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────

def align_point_clouds_icp(
    source: np.ndarray,
    target: np.ndarray,
    threshold: float = 1.0,
    max_iterations: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    if not HAS_OPEN3D:
        raise ImportError("Open3D required for ICP alignment")

    src_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(source)
    src_pcd.estimate_normals()

    tgt_pcd = o3d.geometry.PointCloud()
    tgt_pcd.points = o3d.utility.Vector3dVector(target)
    tgt_pcd.estimate_normals()

    result = o3d.pipelines.registration.registration_icp(
        src_pcd, tgt_pcd, threshold, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
    )

    src_pcd.transform(result.transformation)
    aligned = np.asarray(src_pcd.points)

    print(f"  ICP Fitness: {result.fitness:.4f}  |  RMSE: {result.inlier_rmse:.6f}")
    return aligned, result.transformation


def scale_and_align(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
    src_extent = np.max(source, axis=0) - np.min(source, axis=0)
    tgt_extent = np.max(target, axis=0) - np.min(target, axis=0)

    scale = np.median(tgt_extent / (src_extent + 1e-10))
    centroid = np.mean(source, axis=0)
    scaled = (source - centroid) * scale + centroid

    aligned, _ = align_point_clouds_icp(scaled, target)
    return aligned, float(scale)


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compare_reconstructions(
    colmap_pts: np.ndarray,
    nerf_pts: np.ndarray,
    threshold: float = 0.05
) -> Tuple[dict, np.ndarray, np.ndarray]:
    if not HAS_SCIPY:
        raise ImportError("scipy required for comparison metrics")

    print("  Building KD-trees...")
    colmap_tree = KDTree(colmap_pts)
    nerf_tree = KDTree(nerf_pts)

    print("  COLMAP → NeRF distances...")
    colmap_dists, _ = nerf_tree.query(colmap_pts, workers=-1)

    print("  NeRF → COLMAP distances...")
    nerf_dists, _ = colmap_tree.query(nerf_pts, workers=-1)

    def stats(d, label):
        within = float(np.mean(d <= threshold) * 100)
        return {
            f"{label}_mean":   float(np.mean(d)),
            f"{label}_std":    float(np.std(d)),
            f"{label}_median": float(np.median(d)),
            f"{label}_rmse":   float(np.sqrt(np.mean(d**2))),
            f"{label}_95th":   float(np.percentile(d, 95)),
            f"{label}_max":    float(np.max(d)),
            f"{label}_within_threshold": within,
        }

    metrics = {}
    metrics.update(stats(colmap_dists, "colmap_to_nerf"))
    metrics.update(stats(nerf_dists, "nerf_to_colmap"))

    metrics["chamfer_distance"] = float(
        (np.mean(colmap_dists) + np.mean(nerf_dists)) / 2
    )
    metrics["hausdorff_distance"] = float(
        max(np.max(colmap_dists), np.max(nerf_dists))
    )
    metrics["agreement_score"] = float(
        (metrics["colmap_to_nerf_within_threshold"] +
         metrics["nerf_to_colmap_within_threshold"]) / 2
    )
    metrics["threshold"] = threshold
    metrics["num_colmap_points"] = len(colmap_pts)
    metrics["num_nerf_points"] = len(nerf_pts)
    metrics["point_ratio"] = round(len(nerf_pts) / len(colmap_pts), 4)

    return metrics, colmap_dists, nerf_dists


# ─────────────────────────────────────────────────────────────────────────────
# ICEBERG MEASUREMENTS
# ─────────────────────────────────────────────────────────────────────────────

def build_closed_mesh_from_pointcloud(
    points: np.ndarray,
    normals: Optional[np.ndarray] = None,
    poisson_depth: int = 9,
    density_quantile: float = 0.05
) -> "o3d.geometry.TriangleMesh":
    if not HAS_OPEN3D:
        raise ImportError("Open3D required for mesh reconstruction")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(normals)
    else:
        print("  Estimating normals...")
        bbox = np.max(points, axis=0) - np.min(points, axis=0)
        radius = float(np.linalg.norm(bbox)) * 0.01
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(100)

    print(f"  Running Poisson reconstruction (depth={poisson_depth})...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth
    )

    if density_quantile > 0:
        densities_np = np.asarray(densities)
        cutoff = np.quantile(densities_np, density_quantile)
        verts_to_remove = densities_np < cutoff
        mesh.remove_vertices_by_mask(verts_to_remove)
        print(f"  Removed low-density vertices (quantile < {density_quantile})")

    mesh.compute_vertex_normals()

    n_tri = len(mesh.triangles)
    n_vert = len(mesh.vertices)
    print_success(f"Mesh built: {n_vert:,} vertices, {n_tri:,} triangles")

    return mesh


def compute_iceberg_measurements(
    points: np.ndarray,
    normals: Optional[np.ndarray] = None,
    poisson_depth: int = 9,
    density_quantile: float = 0.05,
    export_mesh_path: Optional[str] = None
) -> dict:
    print_section("ICEBERG GEOMETRIC MEASUREMENTS")
    print("  Source: NeRF point cloud → Poisson closed mesh")

    if HAS_OPEN3D:
        print("  Removing outliers...")
        pcd_temp = o3d.geometry.PointCloud()
        pcd_temp.points = o3d.utility.Vector3dVector(points)
        pcd_clean, inlier_idx = pcd_temp.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        points = np.asarray(pcd_clean.points)
        if normals is not None:
            normals = normals[inlier_idx]
        print(f"  Points after outlier removal: {len(points):,}")

    mesh = build_closed_mesh_from_pointcloud(
        points, normals, poisson_depth, density_quantile
    )

    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)

    def signed_mesh_volume(vertices, triangles):
        v0 = vertices[triangles[:, 0]]
        v1 = vertices[triangles[:, 1]]
        v2 = vertices[triangles[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return abs(np.sum(v0 * cross) / 6.0)

    volume = signed_mesh_volume(verts, tris)
    surface_area = float(mesh.get_surface_area())

    min_pt = verts.min(axis=0)
    max_pt = verts.max(axis=0)
    extents = max_pt - min_pt

    height = float(extents[1])
    horiz_extents = [float(extents[0]), float(extents[2])]
    longest_length = float(max(horiz_extents))
    full_longest = float(max(extents))

    is_watertight = mesh.is_watertight()
    if not is_watertight:
        print_warning("Mesh is NOT watertight — volume estimate may be imprecise.")
        print_warning("Try increasing --poisson-depth or adjusting --density-quantile.")

    if export_mesh_path:
        o3d.io.write_triangle_mesh(export_mesh_path, mesh)
        print_success(f"Closed mesh saved: {export_mesh_path}")

    return {
        "volume":               round(volume, 6),
        "surface_area":         round(surface_area, 6),
        "height_y_axis":        round(height, 6),
        "longest_horiz_length": round(longest_length, 6),
        "longest_any_axis":     round(full_longest, 6),
        "bounding_box_x":       round(float(extents[0]), 6),
        "bounding_box_y":       round(float(extents[1]), 6),
        "bounding_box_z":       round(float(extents[2]), 6),
        "mesh_is_watertight":   is_watertight,
        "mesh_vertices":        len(verts),
        "mesh_triangles":       len(tris),
        "poisson_depth_used":   poisson_depth,
    }


def apply_scale_factor(meas: dict, scale_factor: float) -> dict:
    """Apply metric scale factor to all measurements. Volume scales by f^3,
    area by f^2, lengths by f^1."""
    sf  = scale_factor
    sf2 = sf ** 2
    sf3 = sf ** 3

    meas["volume"]               = round(meas["volume"]               * sf3, 6)
    meas["surface_area"]         = round(meas["surface_area"]         * sf2, 6)
    meas["height_y_axis"]        = round(meas["height_y_axis"]        * sf,  6)
    meas["longest_horiz_length"] = round(meas["longest_horiz_length"] * sf,  6)
    meas["longest_any_axis"]     = round(meas["longest_any_axis"]     * sf,  6)
    meas["bounding_box_x"]       = round(meas["bounding_box_x"]       * sf,  6)
    meas["bounding_box_y"]       = round(meas["bounding_box_y"]       * sf,  6)
    meas["bounding_box_z"]       = round(meas["bounding_box_z"]       * sf,  6)
    meas["scale_factor_applied"] = sf
    meas["units"]                = "meters"

    return meas


def print_measurements(m: dict):
    print_section("ICEBERG MEASUREMENTS")

    unit = m.get("units", "colmap_units")

    if "scale_factor_applied" in m:
        print(f"\n  Scale factor applied: {m['scale_factor_applied']} (measurements in meters)")
    else:
        print(f"\n  No scale factor applied (measurements in COLMAP units)")

    print(f"\n  Volume:              {m['volume']:.4f}  {unit}³")
    print(f"  Surface Area:        {m['surface_area']:.4f}  {unit}²")
    print(f"  Tallest Height (Y):  {m['height_y_axis']:.4f}  {unit}")
    print(f"  Longest Length (XZ): {m['longest_horiz_length']:.4f}  {unit}")
    print(f"  Longest (any axis):  {m['longest_any_axis']:.4f}  {unit}")

    print(f"\n  Bounding Box:")
    print(f"    X: {m['bounding_box_x']:.4f}  {unit}")
    print(f"    Y: {m['bounding_box_y']:.4f}  {unit}  ← height")
    print(f"    Z: {m['bounding_box_z']:.4f}  {unit}")

    print(f"\n  Mesh Quality:")
    print(f"    Watertight:  {'YES ✓' if m['mesh_is_watertight'] else 'NO ⚠ (volume approximate)'}")
    print(f"    Vertices:    {m['mesh_vertices']:,}")
    print(f"    Triangles:   {m['mesh_triangles']:,}")

    if not m["mesh_is_watertight"]:
        print("\n  TIP: If not watertight, try:")
        print("    --poisson-depth 10      (more detail)")
        print("    --density-quantile 0.02 (keep more faces)")


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON RESULTS PRINTING
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics(m: dict):
    print_section("COLMAP vs NeRF COMPARISON RESULTS")

    print(f"\n  COLMAP → NeRF (does NeRF capture COLMAP geometry?):")
    print(f"    Mean distance:   {m['colmap_to_nerf_mean']:.6f}")
    print(f"    Median:          {m['colmap_to_nerf_median']:.6f}")
    print(f"    RMSE:            {m['colmap_to_nerf_rmse']:.6f}")
    print(f"    95th pct:        {m['colmap_to_nerf_95th']:.6f}")
    print(f"    Coverage:        {m['colmap_to_nerf_within_threshold']:.1f}% within τ={m['threshold']}")

    print(f"\n  NeRF → COLMAP (is NeRF output geometrically close to COLMAP?):")
    print(f"    Mean distance:   {m['nerf_to_colmap_mean']:.6f}")
    print(f"    Median:          {m['nerf_to_colmap_median']:.6f}")
    print(f"    RMSE:            {m['nerf_to_colmap_rmse']:.6f}")
    print(f"    95th pct:        {m['nerf_to_colmap_95th']:.6f}")
    print(f"    Fidelity:        {m['nerf_to_colmap_within_threshold']:.1f}% within τ={m['threshold']}")

    print(f"\n  COMBINED:")
    print(f"    Chamfer Distance:   {m['chamfer_distance']:.6f}")
    print(f"    Hausdorff Distance: {m['hausdorff_distance']:.6f}")
    print(f"    Agreement Score:    {m['agreement_score']:.1f}%")

    print(f"\n  POINT COUNTS:")
    print(f"    COLMAP: {m['num_colmap_points']:,}")
    print(f"    NeRF:   {m['num_nerf_points']:,}")
    print(f"    Ratio:  {m['point_ratio']:.3f}x  (NeRF/COLMAP)")


def print_interpretation(m: dict):
    score = m["agreement_score"]
    ratio = m["point_ratio"]

    print_section("INTERPRETATION")

    if score >= 90:
        print("  ✓ EXCELLENT: Strong agreement between COLMAP and NeRF")
    elif score >= 70:
        print("  ◐ GOOD: General consistency with some local differences")
    elif score >= 50:
        print("   MODERATE: Noticeable disagreement — check alignment/scale")
    else:
        print("  ✗ POOR: Significant mismatch — likely alignment or scale issue")

    if ratio < 0.5:
        print("\n  NeRF is MUCH sparser than COLMAP:")
        print("    → Consider longer training or exporting more points")
    elif ratio > 2.0:
        print("\n  NeRF is MUCH denser than COLMAP:")
        print("    → NeRF may be hallucinating geometry in low-coverage areas")

    print("\n  Iceberg-specific notes:")
    print("    - Water/ice boundary disagreement is expected (reflections)")
    print("    - Sky/ice confusion common (similar grey tones)")
    print("    - Use colored .ply outputs in CloudCompare to find problem regions")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare COLMAP dense reconstruction to NeRF output, with optional iceberg measurements",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Comparison only
  python 04_compare.py --colmap fused.ply --nerf point_cloud.ply

  # Comparison + measurements in meters
  python 04_compare.py --colmap fused.ply --nerf point_cloud.ply --measure --scale-factor 0.5643

  # With ICP alignment
  python 04_compare.py --colmap fused.ply --nerf point_cloud.ply --align --measure

  # Measurements only (skip comparison)
  python 04_compare.py --nerf point_cloud.ply --measure --skip-compare --scale-factor 0.5643

  # Higher quality mesh (slower)
  python 04_compare.py --nerf point_cloud.ply --measure --poisson-depth 10
        """
    )

    # Inputs
    parser.add_argument("--colmap", "-c", type=str,
                        help="Path to COLMAP dense reconstruction (.ply)")
    parser.add_argument("--nerf", "-n", type=str, required=True,
                        help="Path to NeRF exported point cloud (.ply)")

    # Comparison options
    parser.add_argument("--skip-compare", action="store_true",
                        help="Skip COLMAP vs NeRF comparison (measure only)")
    parser.add_argument("--threshold", "-t", type=float, default=0.05,
                        help="Distance threshold for agreement scoring (default: 0.05)")
    parser.add_argument("--align", "-a", action="store_true",
                        help="ICP-align NeRF to COLMAP before comparing")
    parser.add_argument("--scale-align", action="store_true",
                        help="Scale + ICP-align NeRF to COLMAP (use if scales differ)")

    # Measurement options
    parser.add_argument("--measure", "-m", action="store_true",
                        help="Compute iceberg measurements (volume, area, height, length)")
    parser.add_argument("--poisson-depth", type=int, default=9,
                        help="Poisson reconstruction octree depth (default: 9). "
                             "8=fast/coarse, 9=good, 10-11=high detail/slow")
    parser.add_argument("--density-quantile", type=float, default=0.05,
                        help="Remove bottom N%% lowest-density mesh faces (default: 0.05)")
    parser.add_argument("--scale-factor", type=float, default=None,
                        help="Metric scale factor from scale_factor.json. "
                             "Multiplies measurements to convert COLMAP units to meters. "
                             "Volume scales by factor^3, area by factor^2, lengths by factor^1.")

    # Outputs
    parser.add_argument("--output", "-o", type=str,
                        help="Save all metrics to JSON file")
    parser.add_argument("--visualize-colmap", type=str,
                        help="Save COLMAP points colored by disagreement (.ply)")
    parser.add_argument("--visualize-nerf", type=str,
                        help="Save NeRF points colored by disagreement (.ply)")
    parser.add_argument("--export-mesh", type=str,
                        help="Save the Poisson closed mesh used for measurements (.ply)")

    args = parser.parse_args()

    # Validate args
    if not args.skip_compare and args.colmap is None:
        parser.error("--colmap is required unless --skip-compare is set")
    if not args.measure and args.skip_compare:
        parser.error("Nothing to do: --skip-compare without --measure")

    print_banner("STAGE 4: COLMAP vs NeRF COMPARISON + ICEBERG MEASUREMENTS")

    all_metrics = {}

    # ── Load NeRF point cloud ──────────────────────────────────────────────
    print(f"\nLoading NeRF point cloud: {args.nerf}")
    nerf_points, nerf_normals = load_point_cloud_with_normals(args.nerf)
    print_success(f"NeRF: {len(nerf_points):,} points")

    # ── Comparison ────────────────────────────────────────────────────────
    if not args.skip_compare:
        print(f"\nLoading COLMAP point cloud: {args.colmap}")
        colmap_points = load_point_cloud(args.colmap)
        print_success(f"COLMAP: {len(colmap_points):,} points")

        if args.scale_align:
            print("\nScale + ICP aligning NeRF to COLMAP...")
            nerf_points, scale = scale_and_align(nerf_points, colmap_points)
            print_success(f"Scale factor applied: {scale:.4f}")
        elif args.align:
            print("\nICP aligning NeRF to COLMAP...")
            nerf_points, _ = align_point_clouds_icp(nerf_points, colmap_points)
            print_success("ICP alignment complete")

        print("\nComputing comparison metrics...")
        comp_metrics, colmap_dists, nerf_dists = compare_reconstructions(
            colmap_points, nerf_points, args.threshold
        )
        all_metrics.update(comp_metrics)

        print_metrics(comp_metrics)
        print_interpretation(comp_metrics)

        if args.visualize_colmap:
            save_colored_pointcloud(colmap_points, colmap_dists,
                                    args.visualize_colmap, "COLMAP disagreement")
        if args.visualize_nerf:
            save_colored_pointcloud(nerf_points, nerf_dists,
                                    args.visualize_nerf, "NeRF disagreement")

    # ── Measurements ──────────────────────────────────────────────────────
    if args.measure:
        if not HAS_OPEN3D:
            print_error("Open3D is required for measurements. Install: pip install open3d")
            sys.exit(1)

        meas = compute_iceberg_measurements(
            nerf_points,
            normals=nerf_normals,
            poisson_depth=args.poisson_depth,
            density_quantile=args.density_quantile,
            export_mesh_path=args.export_mesh
        )

        if args.scale_factor:
            meas = apply_scale_factor(meas, args.scale_factor)
        else:
            meas["units"] = "colmap_units"

        all_metrics.update({"measurements": meas})
        print_measurements(meas)

    # ── Save JSON ─────────────────────────────────────────────────────────
    if args.output and all_metrics:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        print_success(f"\nAll metrics saved: {args.output}")
    
    
    # ── Ingest eval metrics (PSNR/SSIM from ns-eval) ──────────────────────
    eval_path = Path(args.nerf).parent.parent.parent / "eval_metrics.json"
    if eval_path.exists():
        with open(eval_path) as f:
            eval_data = json.load(f)
        psnr = eval_data.get("psnr", eval_data.get("PSNR", None))
        ssim = eval_data.get("ssim", eval_data.get("SSIM", None))
        if psnr or ssim:
            all_metrics["render_quality"] = {
                "psnr": psnr,
                "ssim": ssim,
                "source": str(eval_path)
            }
            print_section("RENDER QUALITY (from ns-eval)")
            print(f"\n  PSNR:  {psnr:.4f} dB" if psnr else "  PSNR:  not found")
            print(f"  SSIM:  {ssim:.4f}" if ssim else "  SSIM:  not found")
    else:
        print_warning(f"No eval_metrics.json found at {eval_path} — run ns-eval after training")
    
    
    print_banner("STAGE 4 COMPLETE")


if __name__ == "__main__":
    main()