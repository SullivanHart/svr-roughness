from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
from scipy.spatial import cKDTree

from .algorithm import (
    compute_heatmap_grid,
    compute_variogram_and_svr,
    detect_surface_abnormalities,
    interpolate_heatmap_at_points,
    pca_align_plane,
    rasterize_elevation_grid,
)
from .config import RoughnessConfig
from .deployed_metrology import (
    DeployedMetrologyConfig,
    analyze_deployed_scan,
    filter_boundary_normalized_bandpass,
)
from .io import load_points
from .result import PlaneFit, RoughnessResult
from .segmentation import _kdtree_workers, segment_faces, voxel_downsample


def _finite_round(value: float, ndigits: int) -> float | None:
    val = float(value)
    return round(val, ndigits) if math.isfinite(val) else None


@dataclass(frozen=True)
class DecompositionConfig:
    """Configuration for 3D multi-patch surface decomposition."""

    plane_distance_thresh_mm: float = 1.4
    edge_margin_mm: float = 0.0  # boundary peeling margin; 0.0 retains perimeter points and prevents artificial speckles
    edge_neighbor_radius_mm: float = 4.5
    edge_neighbor_count: int = 30
    edge_curvature_threshold: float = 0.02
    cluster_cell_mm: float = 2.5
    min_patch_points: int = 3000
    min_patch_area_mm2: float = 8.0
    astm_min_area_mm2: float = 2500.0  # ASTM WK92969 §3.1.5 recommends >= 50x50 mm
    max_faces: int = 24
    ransac_iterations: int = 250
    subsample_target: int = 250000
    parallel_angle_thresh_deg: float = 15.0
    flatness_ratio_thresh: float = 0.002
    min_plane_separation_mm: float = 4.0

    # 3D Casting Metrology extensions
    pitch_mm: float = 0.5
    short_cutoff_mm: float = 1.0
    default_long_cutoff_mm: float = 25.0
    edge_angle_deg: float = 8.0
    min_fillet_radius_mm: float = 4.0
    max_chart_angle_deg: float = 14.0
    support_guard_mm: float = 0.50
    min_face_area_mm2: float = 80.0
    carrier_order: int = 4
    compute_point_metrics: bool = True
    auto_hierarchical_cutoff: bool = True


@dataclass
class SurfacePatchResult:
    """ASTM metrology results for an individual segmented 3D surface patch."""

    patch_id: int
    name: str
    normal: tuple[float, float, float]
    centroid: tuple[float, float, float]
    area_mm2: float
    dims_mm: tuple[float, float]
    point_count: int
    is_astm_compliant: bool
    roughness: RoughnessResult
    points: np.ndarray = field(repr=False)
    invalid_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)
    point_svr: np.ndarray | None = field(default=None, repr=False)

    # 3D Casting Metrology extensions
    patch_type: str = "planar"
    mean_radius_mm: float = float("inf")
    inradius_mm: float = 0.0
    coverage_pct: float = 0.0
    quality_status: str = "PASS_COMPLIANT"
    evaluated_area_mm2: float = 0.0
    evaluated_cells: int = 0

    @property
    def face_id(self) -> int:
        return self.patch_id

    @property
    def face_type(self) -> str:
        return self.patch_type

    @property
    def svr_um(self) -> float:
        return self.roughness.svr_um

    @property
    def sa_um(self) -> float:
        return self.roughness.sa_um

    @property
    def sq_um(self) -> float:
        return self.roughness.sq_um

    @property
    def total_area_mm2(self) -> float:
        return self.area_mm2

    @property
    def cutoff_wavelength_mm(self) -> float:
        return getattr(self.roughness.config, "long_cutoff_mm", 25.0) if self.roughness else 25.0

    def to_dict(self) -> dict[str, Any]:
        """Convert patch result to clean JSON-serializable dictionary."""
        return {
            "patch_id": self.patch_id,
            "name": self.name,
            "patch_type": getattr(self, "patch_type", "planar"),
            "mean_radius_mm": _finite_round(self.mean_radius_mm, 1),
            "inradius_mm": _finite_round(self.inradius_mm, 2),
            "coverage_pct": _finite_round(self.coverage_pct, 1) or 0.0,
            "quality_status": getattr(self, "quality_status", "PASS_COMPLIANT"),
            "normal": [round(float(x), 4) for x in self.normal],
            "centroid": [round(float(x), 2) for x in self.centroid],
            "area_mm2": _finite_round(self.area_mm2, 1),
            "dims_mm": [_finite_round(x, 1) for x in self.dims_mm],
            "point_count": int(self.point_count),
            "is_astm_compliant": bool(self.is_astm_compliant),
            "roughness": self.roughness.to_dict(),
        }


@dataclass
class ObjectRoughnessResult:
    """Aggregate multi-surface ASTM metrology result for a complete 3D object."""

    patches: list[SurfacePatchResult]
    total_points: int
    assigned_points: int
    unassigned_points: int
    coverage_pct: float
    mean_svr_um: float
    worst_svr_um: float
    best_svr_um: float
    dominant_patch: SurfacePatchResult
    config: RoughnessConfig
    decomp_config: DecompositionConfig
    unassigned_points_arr: np.ndarray | None = field(default=None, repr=False)

    # 3D Casting Metrology extensions
    quality_status: str = "PASS_COMPLIANT"
    gating_reasons: tuple[str, ...] = ()
    evaluated_area_mm2: float = 0.0
    evaluated_points: int = 0
    part_coverage_pct: float = 0.0
    area_weighted_svr_um: float = 0.0
    point_eval_mask: np.ndarray | None = field(default=None, repr=False)
    point_local_svr_um: np.ndarray | None = field(default=None, repr=False)

    @property
    def total_face_area_mm2(self) -> float:
        return float(sum(p.area_mm2 for p in self.patches))

    @property
    def face_coverage_pct(self) -> float:
        tot = self.total_face_area_mm2
        return 100.0 * self.evaluated_area_mm2 / max(tot, 1e-12) if tot > 0 else 0.0

    @property
    def mean_radius_mm(self) -> float:
        radii = [p.mean_radius_mm for p in self.patches if np.isfinite(p.mean_radius_mm)]
        return float(np.mean(radii)) if radii else float("inf")

    @property
    def patch_count(self) -> int:
        return len(self.patches)

    @property
    def faces(self) -> list[SurfacePatchResult]:
        return self.patches

    @property
    def num_faces(self) -> int:
        return len(self.patches)

    @property
    def scan_quality_status(self) -> str:
        return self.quality_status

    def to_dict(self) -> dict[str, Any]:
        """Convert object result to clean JSON-serializable dictionary."""
        return {
            "patch_count": self.patch_count,
            "total_points": int(self.total_points),
            "assigned_points": int(self.assigned_points),
            "unassigned_points": int(self.unassigned_points),
            "coverage_pct": _finite_round(self.coverage_pct, 1),
            "mean_svr_um": _finite_round(self.mean_svr_um, 3),
            "worst_svr_um": _finite_round(self.worst_svr_um, 3),
            "best_svr_um": _finite_round(self.best_svr_um, 3),
            "area_weighted_svr_um": _finite_round(self.area_weighted_svr_um, 3),
            "part_coverage_pct": _finite_round(self.part_coverage_pct, 1),
            "quality_status": self.quality_status,
            "dominant_patch_id": self.dominant_patch.patch_id if self.dominant_patch else 1,
            "patches": [p.to_dict() for p in self.patches],
        }

    def format_report(self, target_svr_mm: float | None = None) -> str:
        """Format a multi-face inspection summary report."""
        lines = [
            "═══════════════════════════════════════════════════════════════",
            "  Multi-Surface 3D Object Roughness Report",
            "═══════════════════════════════════════════════════════════════",
            "",
            f"  Total Scan Points:       {self.total_points:,}",
            f"  Assigned Face Points:    {self.assigned_points:,} ({self.coverage_pct:.1f}% surface coverage)",
            f"  Detected Surface Faces:  {self.patch_count}",
            "",
            "───────────────────────────────────────────────────────────────",
            "  Global 3D Object Roughness Summary",
            "───────────────────────────────────────────────────────────────",
            f"  Area-Weighted Mean S_VR: {self.mean_svr_um:.1f} µm",
            f"  Worst-Case Face S_VR:    {self.worst_svr_um:.1f} µm  (Primary Spec Gating)",
            f"  Best-Case Face S_VR:     {self.best_svr_um:.1f} µm",
        ]
        if target_svr_mm is not None and target_svr_mm > 0:
            passed = (self.worst_svr_um * 0.001) <= target_svr_mm
            status_str = "PASS (Within specification)" if passed else "FAIL (Exceeds specification)"
            lines.extend(
                [
                    f"  Purchaser Spec Target:   <= {target_svr_mm:.4f} mm",
                    f"  Worst Face Spec Status:  {status_str}",
                ]
            )
        lines.extend(
            [
                "",
                "───────────────────────────────────────────────────────────────",
                "  Individual Detected Surface Faces",
                "───────────────────────────────────────────────────────────────",
            ]
        )
        for p in self.patches:
            r = p.roughness
            comp = r.comparator_equivalents()
            scrata = comp.get("SCRATA (A802)", comp.get("SCRATA (ASTM A802)", "N/A"))
            status = "PASS (>=50x50mm)" if p.is_astm_compliant else "WARN (<50x50mm)"
            area = p.area_mm2
            pts_count = p.point_count
            density = (pts_count / area) if area > 0 else 0.0
            spacing = float(1.0 / np.sqrt(density)) if density > 0 else 0.0
            density_status = f"PASS ({spacing:.3f} mm spacing)" if spacing <= 0.20 else f"WARNING ({spacing:.3f} mm > 0.20 mm required)"
            lines.extend(
                [
                    f"  [{p.name}]",
                    f"    Points:     {p.point_count:,} ({p.dims_mm[0]:.1f} × {p.dims_mm[1]:.1f} mm, Area: {p.area_mm2:.0f} mm²)",
                    f"    Face Size:  {status}",
                    f"    Density:    {density_status}",
                    f"    S_VR:       {r.svr_um:.1f} µm  |  Sa: {r.sa_um:.1f} µm  |  Sq: {r.sq_um:.1f} µm",
                    f"    SCRATA:     {scrata}",
                    "",
                ]
            )
        lines.append("═══════════════════════════════════════════════════════════════")
        return "\n".join(lines)


def is_planar_surface(
    points: npt.ArrayLike,
    flatness_ratio_thresh: float = 0.002,
    subsample_max: int = 50000,
) -> bool:
    """Determine whether an Nx3 point cloud represents a single planar surface patch."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 10:
        return True
    if len(pts) > subsample_max:
        pts = pts[:: len(pts) // subsample_max]

    c = np.mean(pts, axis=0)
    centered = pts - c
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    # Eigenvalues proportional to s^2
    eig = s**2
    if eig[0] <= 1e-12:
        return True

    flatness = eig[2] / (eig[0] + eig[1] + eig[2])
    pca_dims = np.ptp(centered @ vh.T, axis=0)
    sorted_dims = np.sort(pca_dims)
    thickness_ratio = sorted_dims[0] / max(sorted_dims[2], 1e-6)

    return bool(flatness < flatness_ratio_thresh and thickness_ratio < 0.25)


def _near_face_boundary(points: np.ndarray, radius_mm: float, cell_mm: float = 1.0) -> np.ndarray:
    """Locate the outer contour without treating enclosed scan gaps as part edges."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    uv = centered @ axes[:2].T
    cells = np.floor((uv - uv.min(axis=0)) / cell_mm).astype(np.intp)
    shape = cells.max(axis=0) + 1
    if np.prod(shape) > max(4_000_000, len(points) * 100):
        return np.zeros(len(points), dtype=bool)
    occupied = np.zeros(tuple(shape + 2), dtype=bool)
    occupied[cells[:, 0] + 1, cells[:, 1] + 1] = True
    # Close narrow scanner gaps before filling interior holes. The padding keeps
    # the actual exterior outside the scan rather than at the array boundary.
    occupied = ndimage.binary_closing(occupied, structure=np.ones((3, 3), dtype=bool))
    occupied = ndimage.binary_fill_holes(occupied)
    distance = ndimage.distance_transform_edt(occupied) * cell_mm
    return distance[cells[:, 0] + 1, cells[:, 1] + 1] <= radius_mm


def _curvature_edge_mask(
    points: np.ndarray,
    candidates: np.ndarray,
    config: DecompositionConfig,
    tree: cKDTree,
    boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Flag locally non-planar points via covariance eigenvalue ratio (Bazazian 2015).

    σ = λ_min / (λ_min + λ_mid + λ_max) measures how planar a point's local
    neighborhood is. On a flat surface σ ≈ 0; on an edge/corner σ > 0.01-0.03.

    Unlike the old plane-distance approach, this is geometry-independent: it
    works on cubes, cylinders, fillets, and organic castings because it examines
    the LOCAL shape rather than checking distance to other detected planes.

    After flagging high-curvature seeds, expands a margin around them so the
    transition zone between flat faces is fully excluded.
    """
    if len(candidates) == 0 or config.edge_curvature_threshold <= 0:
        return np.zeros(len(candidates), dtype=bool)

    cand_pts = points[candidates]

    # Casting pits, pores, and rough surface textures in the interior of a face
    # have elevated local curvature but are valid surface data, not part edges.
    # Restricting edge seeds to the boundary zone of the face first skips
    # expensive KD-tree queries and 3x3 eigenvalue decompositions on 90-95% of points.
    if boundary is None:
        margin = config.edge_margin_mm if config.edge_margin_mm > 0 else 2.5
        boundary = _near_face_boundary(cand_pts, margin)
    if not np.any(boundary):
        return np.zeros(len(candidates), dtype=bool)

    boundary_sub_indices = np.where(boundary)[0]
    sub_cands = candidates[boundary_sub_indices]

    # Use full-cloud tree for neighbor lookup so edge points whose neighbors
    # span multiple faces are correctly detected as non-planar.
    k = min(config.edge_neighbor_count, len(points))

    _, indices = tree.query(
        points[sub_cands], k=k,
        distance_upper_bound=config.edge_neighbor_radius_mm,
        workers=_kdtree_workers(),
    )
    if indices.ndim == 1:
        indices = indices[:, None]

    usable = indices < len(points)
    counts = usable.sum(axis=1)

    # Gather neighbor coordinates, masking invalid slots
    xyz = points[np.minimum(indices, len(points) - 1)]
    xyz = np.where(usable[..., None], xyz, 0.0)
    mean = xyz.sum(axis=1) / np.maximum(counts[:, None], 1)
    centered = np.where(usable[..., None], xyz - mean[:, None, :], 0.0)

    # Batch covariance via BLAS matmul → eigenvalues
    covariance = (np.swapaxes(centered, 1, 2) @ centered) / np.maximum(
        counts[:, None, None], 1,
    )
    eigenvalues = np.linalg.eigvalsh(covariance)  # sorted ascending
    total_var = eigenvalues.sum(axis=1)
    sigma = eigenvalues[:, 0] / np.maximum(total_var, 1e-12)

    sub_flagged = (counts >= 8) & (sigma > config.edge_curvature_threshold)

    flagged = np.zeros(len(candidates), dtype=bool)
    flagged[boundary_sub_indices[sub_flagged]] = True

    # ── Expand edge margin around confirmed boundary edge seed points ──
    # Only test points near the boundary margin; interior points are already far from seeds.
    if np.any(flagged) and config.edge_margin_mm > 0:
        seed_pts = cand_pts[flagged]
        seed_tree = cKDTree(seed_pts)
        distance, _ = seed_tree.query(
            cand_pts[boundary],
            distance_upper_bound=config.edge_margin_mm,
            workers=_kdtree_workers(),
        )
        flagged[boundary] |= (distance <= config.edge_margin_mm)

    return flagged


def _stat_outlier_filter(
    points: np.ndarray,
    k_neighbors: int = 6,
    std_mul: float = 3.0,
) -> np.ndarray:
    """Statistical outlier removal matching C++ StatOutlierRemoval(setMeanK=6, setStddevMulThresh=3.0).

    For each point, computes the mean distance to its K nearest neighbors.
    Points whose mean neighbor distance exceeds (global_mean + std_mul * global_std)
    are flagged as outliers (True = outlier, False = inlier).
    """
    if len(points) < k_neighbors + 1:
        return np.zeros(len(points), dtype=bool)

    tree = cKDTree(points)
    k = min(k_neighbors + 1, len(points))  # +1 because query includes self
    dists, _ = tree.query(points, k=k, workers=_kdtree_workers())

    # Mean distance to K nearest neighbors (exclude self at index 0)
    mean_dists = dists[:, 1:].mean(axis=1)

    global_mean = float(np.mean(mean_dists))
    global_std = float(np.std(mean_dists))
    threshold = global_mean + std_mul * global_std

    return mean_dists > threshold


def _largest_spatial_component(points: np.ndarray, cell_mm: float) -> np.ndarray:
    """Keep the largest connected occupied region in a face's local 2D plane."""
    if len(points) == 0 or cell_mm <= 0:
        return np.ones(len(points), dtype=bool)
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    uv = centered @ axes[:2].T
    cells = np.floor((uv - uv.min(axis=0)) / cell_mm).astype(np.intp)
    shape = cells.max(axis=0) + 1
    if np.prod(shape) > max(4_000_000, len(points) * 100):
        return np.ones(len(points), dtype=bool)
    occupied = np.zeros(tuple(shape), dtype=bool)
    occupied[cells[:, 0], cells[:, 1]] = True
    labels, count = ndimage.label(occupied, structure=np.ones((3, 3), dtype=np.int8))
    if count <= 1:
        return np.ones(len(points), dtype=bool)
    point_labels = labels[cells[:, 0], cells[:, 1]]
    sizes = np.bincount(point_labels, minlength=count + 1)
    return point_labels == np.argmax(sizes[1:]) + 1


def _clean_face_points(
    points: np.ndarray,
    cand_idx: np.ndarray,
    decomp_config: DecompositionConfig,
    edge_tree: cKDTree,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean candidate face points through spatial, edge, outlier, and residual filters."""
    cand_pts = points[cand_idx]

    # ── Phase 1: Spatial component filter ──
    connected = _largest_spatial_component(cand_pts, decomp_config.cluster_cell_mm)
    connected_idx = cand_idx[connected]
    connected_pts = points[connected_idx]

    # ── Phase 2: Curvature edge filtering ──
    boundary = (
        _near_face_boundary(connected_pts, decomp_config.edge_margin_mm)
        if decomp_config.edge_margin_mm > 0
        else np.zeros(len(connected_pts), dtype=bool)
    )
    edge_mask = _curvature_edge_mask(
        points, connected_idx, decomp_config, edge_tree, boundary=boundary
    )
    clean_idx = connected_idx[~edge_mask]
    clean_pts = points[clean_idx]

    # ── Phase 3: Statistical outlier removal ──
    if len(clean_pts) > 10:
        outlier_mask = _stat_outlier_filter(clean_pts, k_neighbors=6, std_mul=3.0)
        face_idx = clean_idx[~outlier_mask]
        face_pts = points[face_idx]
        stat_outliers = clean_pts[outlier_mask]
    else:
        face_idx = clean_idx
        face_pts = clean_pts
        stat_outliers = np.zeros((0, 3), dtype=np.float64)

    # ── Phase 4: Robust out-of-plane residual & 3D connectivity filter ──
    if len(face_pts) > 10:
        c_tmp = np.mean(face_pts, axis=0)
        diff_tmp = face_pts - c_tmp
        _, _, v_tmp = np.linalg.svd((diff_tmp.T @ diff_tmp) / len(face_pts))
        z_res = np.dot(diff_tmp, v_tmp[2])
        med_z = np.median(z_res)
        mad_z = np.median(np.abs(z_res - med_z))
        z_limit = max(0.40, min(decomp_config.plane_distance_thresh_mm, 4.0 * 1.4826 * mad_z))
        valid_z = np.abs(z_res - med_z) <= z_limit

        if np.any(valid_z):
            u_res = np.dot(diff_tmp, v_tmp[0])
            v_res = np.dot(diff_tmp, v_tmp[1])
            sub_pts = np.column_stack((u_res[valid_z], v_res[valid_z], z_res[valid_z]))
            min_c = sub_pts.min(axis=0)
            voxels = np.floor((sub_pts - min_c) / 1.0).astype(int)
            grid_shape = voxels.max(axis=0) + 1
            if np.prod(grid_shape) < 5_000_000:
                vox_grid = np.zeros(tuple(grid_shape), dtype=bool)
                vox_grid[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = True
                vox_labels, num_comp = ndimage.label(vox_grid, structure=ndimage.generate_binary_structure(3, 1))
                pt_vox = vox_labels[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
                vox_sizes = np.bincount(pt_vox, minlength=num_comp + 1)
                main_comp = pt_vox == np.argmax(vox_sizes[1:]) + 1
                valid_z_idx = np.where(valid_z)[0]
                clean_mask = np.zeros(len(face_pts), dtype=bool)
                clean_mask[valid_z_idx[main_comp]] = True
            else:
                clean_mask = valid_z
        else:
            clean_mask = np.ones(len(face_pts), dtype=bool)

        residual_outliers = face_pts[~clean_mask]
        face_idx = face_idx[clean_mask]
        face_pts = face_pts[clean_mask]
    else:
        residual_outliers = np.zeros((0, 3), dtype=np.float64)

    invalid_pts = np.concatenate((
        cand_pts[~connected],
        points[connected_idx[edge_mask]],
        stat_outliers,
        residual_outliers,
    ), axis=0)

    return face_idx, face_pts, invalid_pts


def _fill_interior_grid_gaps(grid: np.ndarray, target_mask: np.ndarray, passes: int = 3) -> np.ndarray:
    """Fill small interior NaN dropouts inside a closed face mask by local neighbor averaging."""
    out = np.asarray(grid, dtype=np.float64).copy()
    if not np.any(target_mask & ~np.isfinite(out)):
        return out
    kernel = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    for _ in range(passes):
        holes = target_mask & ~np.isfinite(out)
        if not np.any(holes):
            break
        fin = np.isfinite(out)
        vals = np.where(fin, out, 0.0)
        num = ndimage.convolve(vals, kernel, mode="constant", cval=0.0)
        den = ndimage.convolve(fin.astype(np.float64), kernel, mode="constant", cval=0.0)
        fill_here = holes & (den > 0.0)
        if not np.any(fill_here):
            break
        out[fill_here] = num[fill_here] / den[fill_here]
    return out


def _perimeter_distance_mm(valid: np.ndarray, pitch_mm: float) -> np.ndarray:
    """Distance from the true outer perimeter, ignoring small interior scan dropouts."""
    closed = binary_fill_holes(binary_closing(valid, structure=np.ones((5, 5), dtype=bool)))
    return distance_transform_edt(np.pad(closed, 1, constant_values=False))[1:-1, 1:-1] * pitch_mm


def _analyze_planar_face_boundary_normalized(
    face_pts: np.ndarray,
    config: RoughnessConfig,
    compute_point_metrics: bool = True,
) -> tuple[RoughnessResult, np.ndarray | None, float]:
    """Compute ASTM WK92969 roughness on an arbitrarily shaped planar face using ISO boundary-normalized bandpass."""
    pts_m = face_pts * 0.001
    rot_m, _, basis = pca_align_plane(pts_m)
    xy_m = rot_m[:, :2]
    if len(xy_m) > 15_000:
        seed = xy_m[len(xy_m) // 2]
        d1 = np.abs(xy_m[:, 0] - seed[0]) + np.abs(xy_m[:, 1] - seed[1])
        ball_idx = np.argpartition(d1, 5999)[:6000]
        ball = xy_m[ball_idx]
        inner_idx = np.argpartition(d1[ball_idx], 1999)[:2000]
        d_nn, _ = cKDTree(ball).query(ball[inner_idx], k=2)
    else:
        f_tree = cKDTree(xy_m)
        d_nn, _ = f_tree.query(xy_m, k=min(2, len(xy_m)))
    local_nn_mm = float(np.median(d_nn[:, 1]) * 1000.0) if d_nn.shape[1] > 1 else config.grid_mm
    pitch_mm = max(config.grid_mm, local_nn_mm)

    grid_m, valid, ox, oy = rasterize_elevation_grid(
        rot_m, pitch_mm * 0.001, check_density=False, method="nearest"
    )
    grid_mm = np.where(valid, grid_m * 1000.0, 0.0)
    H_g, W_g = grid_mm.shape
    uu_g = np.arange(W_g) * pitch_mm + (ox * 1000.0)
    vv_g = np.arange(H_g) * pitch_mm + (oy * 1000.0)
    UU_g, VV_g = np.meshgrid(uu_g, vv_g)

    u_v, v_v, z_v = UU_g[valid], VV_g[valid], grid_mm[valid]
    if len(z_v) < 12:
        raise ValueError("Insufficient raster cells for planar roughness")

    A_plane = np.column_stack([u_v, v_v, np.ones_like(u_v)])
    sol_p, _, _, _ = np.linalg.lstsq(A_plane, z_v, rcond=1e-4)
    rms_plane = float(np.sqrt(np.mean((z_v - A_plane @ sol_p) ** 2)))
    carrier = sol_p[0] * UU_g + sol_p[1] * VV_g + sol_p[2]

    # Auto-promote bowed walls to quadric form removal without reclassifying flat rough plates
    promoted_radius = float("inf")
    if rms_plane > 0.18 and len(z_v) >= 24:
        A_quad = np.column_stack([u_v**2, u_v * v_v, v_v**2, u_v, v_v, np.ones_like(u_v)])
        sol_q, _, _, _ = np.linalg.lstsq(A_quad, z_v, rcond=1e-4)
        rms_quad = float(np.sqrt(np.mean((z_v - A_quad @ sol_q) ** 2)))
        H_mat = np.array([[2.0 * sol_q[0], sol_q[1]], [sol_q[1], 2.0 * sol_q[2]]])
        max_k = float(np.max(np.abs(np.linalg.eigvalsh(H_mat))))
        min_radius = float(1.0 / max(max_k, 1e-6))
        if 6.0 <= min_radius < 200.0 and rms_quad < 0.60 * rms_plane:
            carrier = (
                sol_q[0] * UU_g**2
                + sol_q[1] * UU_g * VV_g
                + sol_q[2] * VV_g**2
                + sol_q[3] * UU_g
                + sol_q[4] * VV_g
                + sol_q[5]
            )
            promoted_radius = min_radius

    res_mm = np.where(valid, grid_mm - carrier, 0.0)

    # Prune perimeter rounded-edge/fillet roll-off (where smoothed macro surface slopes > 0.11)
    sig_cells = max(1.0, 1.0 / pitch_mm)
    w_m = valid.astype(np.float64)
    m_num = ndimage.gaussian_filter(np.where(valid, res_mm, 0.0), sigma=sig_cells, mode="constant", cval=0.0)
    m_den = ndimage.gaussian_filter(w_m, sigma=sig_cells, mode="constant", cval=0.0)
    macro_z = np.where(valid & (m_den > 0.2), m_num / np.maximum(m_den, 1e-6), 0.0)
    gx = np.zeros_like(macro_z)
    gy = np.zeros_like(macro_z)
    if W_g >= 3:
        vx = valid[:, 2:] & valid[:, :-2]
        gx[:, 1:-1] = np.where(vx, (macro_z[:, 2:] - macro_z[:, :-2]) / (2.0 * pitch_mm), 0.0)
    if H_g >= 3:
        vy = valid[2:, :] & valid[:-2, :]
        gy[1:-1, :] = np.where(vy, (macro_z[2:, :] - macro_z[:-2, :]) / (2.0 * pitch_mm), 0.0)
    grad = np.hypot(gx, gy)
    dt_raw = _perimeter_distance_mm(valid, pitch_mm)
    mad_macro = 1.4826 * float(np.median(np.abs(macro_z[valid])))
    bad_rolloff = valid & (dt_raw <= 4.0) & ((grad > 0.11) | (np.abs(macro_z) > max(0.22, 3.2 * mad_macro)))
    clean_valid = valid & (~bad_rolloff)
    valid_changed = False
    if np.any(bad_rolloff) and np.count_nonzero(clean_valid) >= 20:
        valid = clean_valid
        valid_changed = True

    # Suppress isolated 1-cell scanner spikes surrounded by quiet neighbors (preserves >= 2 mm^2 abnormalities)
    if H_g >= 3 and W_g >= 3 and np.any(valid):
        mad_res = 1.4826 * float(np.median(np.abs(res_mm[valid])))
        spike_thresh = max(0.35, 6.0 * mad_res)
        nbr_quiet = max(0.25, 4.0 * mad_res)
        n4_v = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
        nbr_avg = 0.25 * (res_mm[:-2, 1:-1] + res_mm[2:, 1:-1] + res_mm[1:-1, :-2] + res_mm[1:-1, 2:])
        all_quiet = (
            (np.abs(res_mm[:-2, 1:-1]) <= nbr_quiet)
            & (np.abs(res_mm[2:, 1:-1]) <= nbr_quiet)
            & (np.abs(res_mm[1:-1, :-2]) <= nbr_quiet)
            & (np.abs(res_mm[1:-1, 2:]) <= nbr_quiet)
        )
        iso_spike = n4_v & all_quiet & (np.abs(res_mm[1:-1, 1:-1] - nbr_avg) > spike_thresh)
        if np.any(iso_spike):
            valid[1:-1, 1:-1] &= ~iso_spike
            res_mm[1:-1, 1:-1][iso_spike] = 0.0
            valid_changed = True

    filt = filter_boundary_normalized_bandpass(
        res_mm,
        valid,
        pitch_mm=pitch_mm,
        short_cutoff_mm=config.short_cutoff_mm,
        long_cutoff_mm=config.long_cutoff_mm,
    )

    dt = _perimeter_distance_mm(valid, pitch_mm) if valid_changed else dt_raw
    guard_val = max(1.0, pitch_mm * 1.5)
    eligible = valid & (dt >= guard_val)
    if np.count_nonzero(eligible) < 12:
        eligible = valid

    sa_um, sq_um, svr_raw_um, var_bins, var_counts = compute_variogram_and_svr(
        filt * 0.001,
        pitch_mm * 0.001,
        points_on_var=config.svr_points,
        span_m=config.svr_span_mm * 0.001,
        valid_mask=eligible,
    )

    # Short-cutoff bandpass already attenuates sensor white noise; avoid double-subtraction
    noise_floor_um = 0.0
    svr_um = svr_raw_um

    centroid = tuple(float(x) for x in np.mean(face_pts, axis=0))
    diff = face_pts - centroid
    coords = np.column_stack([
        np.dot(diff, basis[:, 0]),
        np.dot(diff, basis[:, 1]),
        np.dot(diff, basis[:, 2]),
    ])
    plane = PlaneFit(
        centroid=centroid,
        normal=tuple(float(x) for x in basis[:, 2]),
        x_axis=tuple(float(x) for x in basis[:, 0]),
        y_axis=tuple(float(x) for x in basis[:, 1]),
        coords=coords,
    )

    closed_valid = binary_fill_holes(binary_closing(valid, structure=np.ones((3, 3), dtype=bool)))
    grid_z_mm = _fill_interior_grid_gaps(np.where(valid, filt, np.nan), closed_valid)
    elev_grid_mm = _fill_interior_grid_gaps(np.where(valid, grid_mm, np.nan), closed_valid)
    hmap = None
    pt_svr = None
    if compute_point_metrics or config.detect_abnormalities:
        # Mask out outer guard border cells before local Svr heatmap convolution, closing 1-cell dropouts
        closed_elig = binary_fill_holes(binary_closing(eligible, structure=np.ones((3, 3), dtype=bool)))
        filt_elig = _fill_interior_grid_gaps(np.where(eligible, filt, np.nan), closed_elig)
        hmap = compute_heatmap_grid(filt_elig, pitch_mm, radius_mm=5.0)
        if compute_point_metrics:
            u_p = coords[:, 0]
            v_p = coords[:, 1]
            interp = interpolate_heatmap_at_points(hmap, float(ox * 1000.0), float(oy * 1000.0), pitch_mm, u_p, v_p)
            pt_svr = np.nan_to_num(interp, nan=svr_um)

    abnormalities = ()
    abnormal_mask = None
    svr_clean_um = svr_um
    if config.detect_abnormalities:
        abn_list, abn_mask = detect_surface_abnormalities(
            grid_z_mm,
            pitch_mm,
            svr_um,
            threshold_factor=config.abnormality_threshold,
            min_area_mm2=config.min_abnormality_area_mm2,
            valid_mask=np.isfinite(grid_z_mm),
            heatmap_grid_um=hmap,
        )
        abnormalities = tuple(abn_list)
        abnormal_mask = abn_mask
        if abnormalities:
            clean_elig = eligible & ~abn_mask
            if np.any(clean_elig):
                _, _, svr_clean_um, _, _ = compute_variogram_and_svr(
                    filt * 0.001,
                    pitch_mm * 0.001,
                    points_on_var=config.svr_points,
                    span_m=config.svr_span_mm * 0.001,
                    valid_mask=clean_elig,
                )

    res = RoughnessResult(
        svr_um=svr_um,
        sa_um=sa_um,
        sq_um=sq_um,
        noise_floor_um=noise_floor_um,
        svr_raw_um=svr_raw_um,
        points=len(face_pts),
        processed_points=int(np.count_nonzero(eligible)),
        plane=plane,
        grid=grid_z_mm,
        elevation_grid=elev_grid_mm,
        grid_pitch_mm=pitch_mm,
        grid_origin_mm=(float(ox * 1000.0), float(oy * 1000.0)),
        variogram_bins_um=var_bins,
        variogram_counts=var_counts,
        config=config,
        abnormalities=abnormalities,
        svr_clean_um=svr_clean_um,
        abnormal_mask=abnormal_mask,
        heatmap_grid_um=hmap,
    )
    return res, pt_svr, promoted_radius


def _analyze_segmented_faces(
    points: np.ndarray,
    config: RoughnessConfig | None = None,
    decomp_config: DecompositionConfig | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> ObjectRoughnessResult:
    """Segment 3D faces and compute per-face ASTM/local metrology."""
    cfg = config or RoughnessConfig()
    d_cfg = decomp_config or DecompositionConfig()
    total_pts = len(points)

    if progress:
        progress("Segmenting 3D faces", 0.15)

    full_labels, models = segment_faces(
        points,
        plane_dist=max(1.5, d_cfg.plane_distance_thresh_mm),
        max_faces=max(24, d_cfg.max_faces),
    )

    if not models:
        raise RuntimeError("No planar or curved macro faces could be extracted from 3D object scan")

    patches: list[SurfacePatchResult] = []
    assigned_mask = np.zeros(total_pts, dtype=bool)
    ordered_fids = sorted(models.keys())
    if d_cfg.max_faces > 0:
        ordered_fids = ordered_fids[:d_cfg.max_faces]

    for idx, fid in enumerate(ordered_fids):
        m = models[fid]
        face_idx = np.flatnonzero(full_labels == fid)
        if len(face_idx) < 20:
            continue
        face_pts = points[face_idx]

        if progress:
            pct = 0.50 + 0.45 * (idx / max(1, len(ordered_fids)))
            progress(f"Computing roughness for Face {idx + 1}/{len(ordered_fids)}", pct)

        inv_pts = np.zeros((0, 3), dtype=np.float64)
        if d_cfg.edge_margin_mm > 0 and len(face_pts) > 20:
            b_mask = _near_face_boundary(face_pts, d_cfg.edge_margin_mm)
            if np.any(b_mask):
                inv_pts = face_pts[b_mask]
                face_pts = face_pts[~b_mask]
                face_idx = face_idx[~b_mask]

        if len(face_pts) < 20:
            continue

        m_type = m.get("type", "plane")
        r: RoughnessResult | None = None
        face_pt_svr: np.ndarray | None = None
        patch_type = "planar"
        mean_radius_mm = float("inf")
        area_mm2 = 0.0
        dims = (0.0, 0.0)
        normal = tuple(float(x) for x in m.get("normal", (0.0, 0.0, 1.0)))
        centroid = tuple(float(x) for x in np.mean(face_pts, axis=0))

        if m_type == "curved":
            patch_type = "curved"
            pitch_c = max(0.5, d_cfg.pitch_mm if d_cfg.pitch_mm > 0 else cfg.grid_mm)
            eval_c = voxel_downsample(face_pts, pitch_c)
            if len(eval_c) > 15000:
                eval_c = eval_c[::(len(eval_c) + 14999) // 15000]
            dm_cfg = DeployedMetrologyConfig(
                pitch_mm=pitch_c,
                default_long_cutoff_mm=d_cfg.default_long_cutoff_mm or cfg.long_cutoff_mm,
                short_cutoff_mm=d_cfg.short_cutoff_mm or cfg.short_cutoff_mm,
                min_fillet_radius_mm=max(6.0, d_cfg.min_fillet_radius_mm),
                edge_angle_deg=min(8.0, d_cfg.edge_angle_deg),
                support_guard_mm=max(1.0, d_cfg.support_guard_mm),
                min_face_area_mm2=min(d_cfg.min_patch_area_mm2, d_cfg.min_face_area_mm2),
                max_chart_angle_deg=14.0,
                auto_hierarchical_cutoff=d_cfg.auto_hierarchical_cutoff,
                compute_point_metrics=d_cfg.compute_point_metrics,
            )
            dm_res = analyze_deployed_scan(eval_c, config=dm_cfg)
            if dm_res.num_faces >= 1 and dm_res.faces:
                f_rep = max(dm_res.faces, key=lambda f: f.total_area_mm2)
                area_mm2 = float(sum(f.total_area_mm2 for f in dm_res.faces))
                tot_eval_c = sum(f.evaluated_area_mm2 for f in dm_res.faces)
                if tot_eval_c > 0:
                    f_svr = sum(f.svr_um * f.evaluated_area_mm2 for f in dm_res.faces) / tot_eval_c
                    f_sa = sum(f.sa_um * f.evaluated_area_mm2 for f in dm_res.faces) / tot_eval_c
                    f_sq = sum(f.sq_um * f.evaluated_area_mm2 for f in dm_res.faces) / tot_eval_c
                else:
                    f_svr, f_sa, f_sq = f_rep.svr_um, f_rep.sa_um, f_rep.sq_um

                basis = getattr(f_rep, "basis", None)
                if basis is None:
                    basis = np.eye(3)
                diff = face_pts - f_rep.centroid
                u_p = np.dot(diff, basis[:, 0])
                v_p = np.dot(diff, basis[:, 1])
                w_p = np.dot(diff, basis[:, 2])
                dims = (round(float(max(np.ptp(u_p), np.ptp(v_p))), 1), round(float(min(np.ptp(u_p), np.ptp(v_p))), 1))
                plane = PlaneFit(
                    centroid=f_rep.centroid,
                    normal=f_rep.normal,
                    x_axis=tuple(float(x) for x in basis[:, 0]),
                    y_axis=tuple(float(x) for x in basis[:, 1]),
                    coords=np.column_stack([u_p, v_p, w_p]),
                )
                grid_z = getattr(f_rep, "grid_z_mm", None)
                v_bins = getattr(f_rep, "variogram_bins_um", None)
                v_counts = getattr(f_rep, "variogram_counts", None)
                rep_pitch = float(getattr(f_rep, "pitch_mm", 0.0) or dm_cfg.pitch_mm)
                c_abns = ()
                c_abn_mask = None
                c_svr_clean = f_svr
                if cfg.detect_abnormalities and grid_z is not None:
                    abn_list_c, abn_mask_c = detect_surface_abnormalities(
                        grid_z,
                        rep_pitch,
                        f_svr,
                        threshold_factor=cfg.abnormality_threshold,
                        min_area_mm2=cfg.min_abnormality_area_mm2,
                        valid_mask=np.isfinite(grid_z),
                        heatmap_grid_um=getattr(f_rep, "heatmap_grid_um", None),
                    )
                    c_abns = tuple(abn_list_c)
                    c_abn_mask = abn_mask_c
                    if c_abns:
                        clean_c = np.isfinite(grid_z) & ~abn_mask_c
                        if np.any(clean_c):
                            _, _, c_svr_clean, _, _ = compute_variogram_and_svr(
                                np.where(clean_c, grid_z, 0.0) * 0.001,
                                rep_pitch * 0.001,
                                points_on_var=cfg.svr_points,
                                span_m=cfg.svr_span_mm * 0.001,
                                valid_mask=clean_c,
                            )
                r = RoughnessResult(
                    svr_um=f_svr,
                    sa_um=f_sa,
                    sq_um=f_sq,
                    noise_floor_um=0.0,
                    svr_raw_um=f_svr,
                    points=len(face_pts),
                    processed_points=sum(f.evaluated_cells for f in dm_res.faces),
                    plane=plane,
                    grid=grid_z,
                    grid_pitch_mm=rep_pitch,
                    grid_origin_mm=getattr(f_rep, "grid_origin_mm", (0.0, 0.0)),
                    variogram_bins_um=v_bins if v_bins is not None else np.zeros(10),
                    variogram_counts=v_counts if v_counts is not None else np.zeros(10, dtype=int),
                    config=cfg,
                    heatmap_grid_um=getattr(f_rep, "heatmap_grid_um", None),
                    abnormalities=c_abns,
                    svr_clean_um=c_svr_clean,
                    abnormal_mask=c_abn_mask,
                    elevation_grid=getattr(f_rep, "elevation_grid_mm", grid_z),
                )
                normal = f_rep.normal
                centroid = f_rep.centroid
                mean_radius_mm = f_rep.mean_radius_mm
                if getattr(dm_res, "point_local_svr_um", None) is not None:
                    _, nn_c = cKDTree(eval_c).query(face_pts, workers=_kdtree_workers())
                    raw_svr = dm_res.point_local_svr_um[nn_c]
                    max_phys = max(150.0, f_svr * 2.2)
                    face_pt_svr = np.where(np.isfinite(raw_svr), np.clip(raw_svr, 0.0, max_phys), f_svr)

        if r is None:
            patch_type = "planar"
            try:
                r, face_pt_svr, promoted_r = _analyze_planar_face_boundary_normalized(
                    face_pts, config=cfg, compute_point_metrics=d_cfg.compute_point_metrics
                )
            except (ValueError, RuntimeError):
                continue

            if math.isfinite(promoted_r):
                patch_type = "curved"
                mean_radius_mm = promoted_r

            normal = tuple(float(x) for x in r.plane.normal)
            centroid = tuple(float(x) for x in r.plane.centroid)
            u_p = r.plane.coords[:, 0]
            v_p = r.plane.coords[:, 1]
            dims = (round(float(max(np.ptp(u_p), np.ptp(v_p))), 1), round(float(min(np.ptp(u_p), np.ptp(v_p))), 1))
            area_mm2 = max(1.0, float(dims[0] * dims[1]))
            if face_pt_svr is None:
                face_pt_svr = np.full(len(face_pts), float(r.svr_um))

        assigned_mask[face_idx] = True
        is_compliant = bool(area_mm2 >= d_cfg.astm_min_area_mm2 and min(dims) >= 50.0)
        tag = "Curved" if patch_type == "curved" else "Face"
        patch_name = f"{tag} {len(patches) + 1} ({dims[0]:.0f}×{dims[1]:.0f} mm)"
        cov_pct = float(np.count_nonzero(~np.isnan(r.grid)) / r.grid.size * 100.0) if (r.grid is not None and r.grid.size > 0) else 100.0

        patches.append(
            SurfacePatchResult(
                patch_id=len(patches) + 1,
                name=patch_name,
                normal=normal,
                centroid=centroid,
                area_mm2=area_mm2,
                dims_mm=dims,
                point_count=len(face_pts),
                is_astm_compliant=is_compliant,
                roughness=r,
                points=face_pts,
                invalid_points=inv_pts,
                point_svr=face_pt_svr,
                patch_type=patch_type,
                mean_radius_mm=mean_radius_mm,
                inradius_mm=float(min(dims) / 2.0),
                coverage_pct=cov_pct,
                quality_status="PASS_COMPLIANT",
                evaluated_area_mm2=area_mm2,
                evaluated_cells=len(face_pts),
            )
        )

    if not patches:
        raise RuntimeError("No planar or curved macro faces could be extracted from 3D object scan")

    if progress:
        progress("Complete", 1.0)

    unassigned_pts = points[~assigned_mask]
    total_assigned = int(np.sum(assigned_mask))
    coverage = 100.0 * total_assigned / max(total_pts, 1)
    areas = np.array([p.area_mm2 for p in patches])
    svrs = np.array([p.roughness.svr_um for p in patches])
    mean_svr = float(np.sum(areas * svrs) / max(float(np.sum(areas)), 1e-12))
    worst_svr = float(np.max(svrs))
    best_svr = float(np.min(svrs))
    eval_area = float(sum(p.evaluated_area_mm2 for p in patches))
    eval_pts = int(sum(p.evaluated_cells for p in patches))

    return ObjectRoughnessResult(
        patches=patches,
        total_points=total_pts,
        assigned_points=total_assigned,
        unassigned_points=len(unassigned_pts),
        coverage_pct=coverage,
        mean_svr_um=mean_svr,
        worst_svr_um=worst_svr,
        best_svr_um=best_svr,
        dominant_patch=patches[0],
        config=cfg,
        decomp_config=d_cfg,
        unassigned_points_arr=unassigned_pts,
        quality_status="PASS_COMPLIANT",
        gating_reasons=(),
        evaluated_area_mm2=eval_area,
        evaluated_points=eval_pts,
        part_coverage_pct=coverage,
        area_weighted_svr_um=mean_svr,
    )


def decompose_3d_object(
    points_or_file: str | Path | npt.ArrayLike,
    config: RoughnessConfig | None = None,
    decomp_config: DecompositionConfig | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> ObjectRoughnessResult:
    """Decompose a complete 3D object scan into surface patches and compute ASTM WK92969 metrology.

    Parameters
    ----------
    points_or_file : str, Path, or Nx3 array
        Point cloud file path (.ply, .pcd, .stl, .obj, .csv) or coordinate array in mm.
    config : RoughnessConfig, optional
        Metrology configuration (grid pitch, cutoffs, noise subtraction).
    decomp_config : DecompositionConfig, optional
        Decomposition parameters (plane distance, edge margins, minimum area).
    progress : callable, optional
        Progress callback taking (status_text, percent_0_to_1).

    Returns
    -------
    ObjectRoughnessResult
        Container holding segmented surface patches and multi-face metrology.
    """
    if config is None:
        config = RoughnessConfig()
    if decomp_config is None:
        decomp_config = DecompositionConfig(
            pitch_mm=config.grid_mm,
            short_cutoff_mm=config.short_cutoff_mm,
            default_long_cutoff_mm=config.long_cutoff_mm,
        )

    if progress:
        progress("Loading 3D scan points", 0.05)

    if isinstance(points_or_file, (str, Path)):
        points = load_points(points_or_file)
    else:
        points = np.asarray(points_or_file, dtype=np.float64)

    finite = np.isfinite(points).all(axis=1) if points.ndim == 2 else np.array([])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an Nx3 point array")
    points = points[finite]
    total_pts = len(points)
    if total_pts < min(20, decomp_config.min_patch_points):
        raise ValueError(f"Insufficient points ({total_pts}) for 3D object decomposition")

    # Scan Quality Gate: Check nominal point density against ISO / ASTM Nyquist limit
    if total_pts > 100_000:
        seed = points[total_pts // 2]
        d1 = (
            np.abs(points[:, 0] - seed[0])
            + np.abs(points[:, 1] - seed[1])
            + np.abs(points[:, 2] - seed[2])
        )
        ball_idx = np.argpartition(d1, 7999)[:8000]
        ball = points[ball_idx]
        inner_idx = np.argpartition(d1[ball_idx], 2999)[:3000]
        d_nn, _ = cKDTree(ball).query(ball[inner_idx], k=2)
    else:
        n_sample = min(5000, total_pts)
        stride = max(1, total_pts // n_sample)
        full_tree = cKDTree(points)
        d_nn, _ = full_tree.query(points[::stride][:n_sample], k=2)
    median_nn_mm = float(np.median(d_nn[:, 1]))
    if median_nn_mm > config.short_cutoff_mm * 1.6:
        reason = (
            f"Median point spacing ({median_nn_mm:.2f} mm) exceeds Nyquist cutoff limit "
            f"({config.short_cutoff_mm * 1.6:.2f} mm) for lambda_s = {config.short_cutoff_mm:.2f} mm"
        )
        empty_res = RoughnessResult(svr_um=0.0, sa_um=0.0, sq_um=0.0, points=total_pts, processed_points=0, config=config)
        dummy_patch = SurfacePatchResult(
            patch_id=0, name="Gated", normal=(0.0, 0.0, 1.0), centroid=(0.0, 0.0, 0.0),
            area_mm2=0.0, dims_mm=(0.0, 0.0), point_count=0, is_astm_compliant=False,
            roughness=empty_res, points=np.zeros((0, 3)), invalid_points=np.zeros((0, 3)),
            quality_status="GATED_LOW_POINT_DENSITY",
        )
        return ObjectRoughnessResult(
            patches=[], total_points=total_pts, assigned_points=0, unassigned_points=total_pts,
            coverage_pct=0.0, mean_svr_um=0.0, worst_svr_um=0.0, best_svr_um=0.0,
            dominant_patch=dummy_patch, config=config, decomp_config=decomp_config,
            unassigned_points_arr=points, evaluated_points=0,
            evaluated_area_mm2=0.0, part_coverage_pct=0.0, quality_status="GATED_LOW_POINT_DENSITY",
            gating_reasons=(reason,),
        )

    # Auto-adapt working pitch if scan point spacing is coarser than requested grid pitch
    if median_nn_mm > config.grid_mm * 1.25:
        eff_grid_mm = max(config.grid_mm, round(median_nn_mm, 2))
        config = replace(config, grid_mm=eff_grid_mm)
        decomp_config = replace(decomp_config, pitch_mm=eff_grid_mm)

    # Fast single-plane check
    if is_planar_surface(points, flatness_ratio_thresh=decomp_config.flatness_ratio_thresh):
        if progress:
            progress("Surface identified as single planar patch", 0.40)
        from .analyze import analyze_points

        edge_tree = cKDTree(points)
        cand_idx = np.arange(total_pts)
        _, face_points, excluded = _clean_face_points(
            points, cand_idx, decomp_config, edge_tree
        )

        if len(face_points) < min(20, decomp_config.min_patch_points):
            raise RuntimeError("Planar surface has too few connected, non-edge points")
        roughness = analyze_points(face_points, config=config)
        bbox = np.ptp(face_points, axis=0)
        dims = (float(np.sort(bbox)[2]), float(np.sort(bbox)[1]))
        area = dims[0] * dims[1]
        single_patch = SurfacePatchResult(
            patch_id=1,
            name="Primary Surface",
            normal=tuple(float(x) for x in roughness.plane.normal),
            centroid=tuple(float(x) for x in roughness.plane.centroid),
            area_mm2=area,
            dims_mm=dims,
            point_count=len(face_points),
            is_astm_compliant=bool(area >= decomp_config.astm_min_area_mm2 and min(dims) >= 50.0),
            roughness=roughness,
            points=face_points,
            invalid_points=excluded,
            patch_type="planar",
            mean_radius_mm=float("inf"),
            inradius_mm=float(min(dims) / 2.0),
            coverage_pct=100.0 * len(face_points) / max(total_pts, 1),
            quality_status="PASS_COMPLIANT",
            evaluated_area_mm2=area,
            evaluated_cells=len(face_points),
        )
        return ObjectRoughnessResult(
            patches=[single_patch],
            total_points=total_pts,
            assigned_points=len(face_points),
            unassigned_points=len(excluded),
            coverage_pct=100.0 * len(face_points) / total_pts,
            mean_svr_um=roughness.svr_um,
            worst_svr_um=roughness.svr_um,
            best_svr_um=roughness.svr_um,
            dominant_patch=single_patch,
            config=config,
            decomp_config=decomp_config,
            unassigned_points_arr=excluded,
            quality_status="PASS_COMPLIANT",
            gating_reasons=(),
            evaluated_area_mm2=area,
            evaluated_points=len(face_points),
            part_coverage_pct=100.0 * len(face_points) / total_pts,
            area_weighted_svr_um=roughness.svr_um,
        )

    return _analyze_segmented_faces(
        points,
        config=config,
        decomp_config=decomp_config,
        progress=progress,
    )
