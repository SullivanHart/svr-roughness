"""Curved and multi-chart 3D surface metrology with ISO 16610-28 bandpass filtration.

Implements:
1. Centroid-corrected curvature and crease gating (filtering tight fillets while retaining macro curved and planar faces).
2. Normal-guided manifold chart partitioning (splitting wrapped cylinders/annuli into Monge patches).
3. Morphological support closure and adaptive local pitch estimation.
4. ISO 4288 / ISO 16610-61 hierarchical cutoffs, boundary-normalized bandpass filtration, and ASTM WK92969 variogram core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    binary_closing,
    distance_transform_edt,
)
from scipy.spatial import cKDTree

from .algorithm import (
    _convolve1d_constant,
    compute_variogram_and_svr,
    iso_gaussian_filter_1d_kernel,
    pca_align_plane,
    rasterize_elevation_grid,
)


@dataclass(frozen=True)
class DeployedFaceResult:
    face_id: int
    face_type: str  # "planar", "curved_macro", "tilted_wall"
    mean_radius_mm: float
    normal: tuple[float, float, float]
    centroid: tuple[float, float, float]
    total_area_mm2: float
    evaluated_area_mm2: float
    coverage_pct: float
    svr_um: float
    sa_um: float
    sq_um: float
    cutoff_wavelength_mm: float
    evaluated_cells: int
    quality_status: str = "PASS_COMPLIANT"
    inradius_mm: float = 0.0
    point_indices: np.ndarray | None = None
    invalid_indices: np.ndarray | None = None
    grid_z_mm: np.ndarray | None = None
    elevation_grid_mm: np.ndarray | None = None
    heatmap_grid_um: np.ndarray | None = None
    grid_origin_mm: tuple[float, float] | None = None
    basis: np.ndarray | None = None
    variogram_bins_um: np.ndarray | None = None
    variogram_counts: np.ndarray | None = None
    dims_mm: tuple[float, float] = (0.0, 0.0)
    invalid_points: np.ndarray | None = None
    pitch_mm: float = 0.0


@dataclass(frozen=True)
class DeployedScanResult:
    num_faces: int
    faces: list[DeployedFaceResult]
    total_points: int
    evaluated_points: int
    total_area_mm2: float
    total_face_area_mm2: float
    evaluated_area_mm2: float
    part_coverage_pct: float      # Evaluated / Total Part Area
    face_coverage_pct: float      # Evaluated / Total Surviving Face Area
    area_weighted_svr_um: float
    mean_radius_mm: float
    point_eval_mask: np.ndarray | None = None
    point_local_svr_um: np.ndarray | None = None
    scan_quality_status: str = "PASS_COMPLIANT"
    gating_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeployedMetrologyConfig:
    pitch_mm: float = 0.5
    default_long_cutoff_mm: float = 25.0
    short_cutoff_mm: float = 1.0
    min_fillet_radius_mm: float = 4.0        # Fences tight non-functional fillets (R < 4 mm)
    edge_angle_deg: float = 8.0              # Sharp crease threshold (separates non-coplanar faces)
    support_guard_mm: float = 0.50           # ISO 16610-28 minimal boundary guard margin
    min_face_area_mm2: float = 80.0          # Minimum area for compliant inspection patch
    max_chart_angle_deg: float = 14.0        # Max normal divergence within a planar chart patch
    auto_hierarchical_cutoff: bool = True    # Automatically adapts cutoff to 8.0 mm on narrow/curved features
    compute_point_metrics: bool = True       # Computes point-wise local Svr and eval mask


def apply_bilateral_normal_filter(
    pts: np.ndarray,
    normals: np.ndarray,
    r_spatial: float = 1.2,
    cutoff_deg: float = 8.0,
    k_neighbors: int = 24,
) -> np.ndarray:
    """Filter point normals using bilateral weighting to remove micro-roughness tilt while preserving true CAD creases."""
    n_pts = len(pts)
    if n_pts < 5:
        return normals
    tree = cKDTree(pts)
    k_n = min(k_neighbors, n_pts)
    _, k_near = tree.query(pts, k=k_n)

    diffs = pts[k_near] - pts[:, None, :]
    dists_sq = np.sum(diffs**2, axis=2)
    sigma_s = r_spatial / 2.0
    w_spatial = np.exp(-dists_sq / (2.0 * sigma_s**2))

    sigma_deg = cutoff_deg / 2.5
    sigma_n = 2.0 * (1.0 - math.cos(math.radians(sigma_deg)))

    n_near = normals[k_near]
    dots = np.sum(n_near * normals[:, None, :], axis=2)
    n_sub = np.where(dots[:, :, None] < 0, -n_near, n_near)
    chord_sq = np.sum((n_sub - normals[:, None, :])**2, axis=2)
    w_normal = np.exp(-chord_sq / (2.0 * max(sigma_n, 1e-6)))

    weights = w_spatial * w_normal
    m = np.sum(n_sub * weights[:, :, None], axis=1)
    norm_m = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norm_m, 1e-12)


def compute_local_svr_grid(
    filtered_mm: np.ndarray,
    eligible_mask: np.ndarray,
    pitch_mm: float = 0.5,
    max_radius_mm: float = 5.0,
) -> np.ndarray:
    """Compute ASTM WK92969 local Svr variogram at every eligible grid cell."""
    H, W = filtered_mm.shape
    max_cells = int(math.ceil(max_radius_mm / pitch_mm))
    n_bins = 10
    span_mm = max_radius_mm / n_bins
    sums = np.zeros((n_bins, H, W), dtype=np.float64)
    counts = np.zeros((n_bins, H, W), dtype=np.int32)

    for dy in range(-max_cells, max_cells + 1):
        if abs(dy) >= H:
            continue
        for dx in range(-max_cells, max_cells + 1):
            if abs(dx) >= W:
                continue
            r = math.hypot(dx * pitch_mm, dy * pitch_mm)
            if r <= 1e-6 or r >= max_radius_mm:
                continue
            b = min(int(r / span_mm), n_bins - 1)
            src = (slice(max(0, -dy), min(H, H - dy)), slice(max(0, -dx), min(W, W - dx)))
            tgt = (slice(max(0, dy), min(H, H + dy)), slice(max(0, dx), min(W, W + dx)))
            valid = eligible_mask[src] & eligible_mask[tgt]
            diff_um = 1000.0 * (filtered_mm[src] - filtered_mm[tgt])
            sums[b][src] += np.where(valid, diff_um**2, 0.0)
            counts[b][src] += valid

    active = counts >= 2
    gamma = np.where(active, np.sqrt(sums / (2.0 * np.maximum(counts, 1))), 0.0)
    n_active = np.sum(active, axis=0)
    has_metrics = eligible_mask & (n_active >= 3)
    local_svr = np.where(has_metrics, np.sum(gamma, axis=0) / np.maximum(n_active, 1), np.nan)
    return local_svr


def filter_boundary_normalized_bandpass(
    grid_mm: np.ndarray,
    mask_bool: np.ndarray,
    pitch_mm: float,
    short_cutoff_mm: float,
    long_cutoff_mm: float,
) -> np.ndarray:
    """Boundary-normalized separable 2D Gaussian bandpass (ISO 16610-28 / ISO 16610-61)."""
    k_short = iso_gaussian_filter_1d_kernel(short_cutoff_mm / 1000.0, pitch_mm / 1000.0)
    k_long = iso_gaussian_filter_1d_kernel(long_cutoff_mm / 1000.0, pitch_mm / 1000.0)

    w = mask_bool.astype(np.float64)
    v = np.where(mask_bool, grid_mm, 0.0)

    def apply_pass(arr: np.ndarray, k_1d: np.ndarray) -> np.ndarray:
        num = _convolve1d_constant(_convolve1d_constant(arr, k_1d, axis=1), k_1d, axis=0)
        den = _convolve1d_constant(_convolve1d_constant(w, k_1d, axis=1), k_1d, axis=0)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    short_pass = apply_pass(v, k_short)
    long_pass = apply_pass(np.where(mask_bool, short_pass, 0.0), k_long)
    return np.where(mask_bool, short_pass - long_pass, 0.0)


def analyze_deployed_scan(
    points_or_grid: np.ndarray,
    config: DeployedMetrologyConfig | None = None,
) -> DeployedScanResult:
    """Analyze surface roughness across complex 3D casting geometry with high-coverage robustness."""
    cfg = config or DeployedMetrologyConfig()
    pitch_mm = cfg.pitch_mm

    # 1. Standardize Input into (N, 3) 3D Point List
    arr = np.asarray(points_or_grid, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        pts = arr.reshape(-1, 3)
    elif arr.ndim == 2 and arr.shape[1] == 3:
        pts = arr
    else:
        raise ValueError(f"Expected (N, 3) or (H, W, 3) point array, got {arr.shape}")

    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    total_pts = len(pts)
    if total_pts < 50:
        raise ValueError(f"Insufficient points ({total_pts}) for industrial metrology")

    tree = cKDTree(pts)

    # Scan Quality Gate: Check nominal point density against ISO / ASTM Nyquist limit
    # To resolve roughness with short cutoff lambda_s (e.g. 1.0 mm), sampling pitch must be <= lambda_s / 2
    n_sample = min(5000, total_pts)
    d_nn, _ = tree.query(pts[:n_sample], k=2)
    median_nn_mm = float(np.median(d_nn[:, 1]))
    pitch_mm = max(cfg.pitch_mm, median_nn_mm)
    if median_nn_mm > cfg.short_cutoff_mm * 1.6:
        reason = (
            f"Median point spacing ({median_nn_mm:.2f} mm) exceeds Nyquist cutoff limit "
            f"({cfg.short_cutoff_mm * 1.6:.2f} mm for lambda_s = {cfg.short_cutoff_mm:.1f} mm)"
        )
        return DeployedScanResult(
            num_faces=0, faces=[], total_points=total_pts, evaluated_points=0,
            total_area_mm2=total_pts * (pitch_mm**2), total_face_area_mm2=0.0, evaluated_area_mm2=0.0,
            part_coverage_pct=0.0, face_coverage_pct=0.0, area_weighted_svr_um=0.0, mean_radius_mm=0.0,
            scan_quality_status="GATED_LOW_POINT_DENSITY",
            gating_reasons=(reason,),
        )

    # 2. Planar Sample Fast-Path (ASTM Coupons, SCRATA Plates A1-A4)
    # Planar samples have out-of-plane PCA variance orders of magnitude lower than lateral dimensions:
    # lambda0 / lambda2 < 0.0005. They contain zero CAD creases and are processed directly with the
    # standard ISO boundary-normalized planar Gaussian bandpass pipeline.
    diff_glob = pts - np.mean(pts, axis=0)
    cov_glob = (diff_glob.T @ diff_glob) / total_pts
    ev_glob, _ = np.linalg.eigh(cov_glob)
    if (ev_glob[0] / max(ev_glob[2], 1e-12)) < 0.0005:
        pts_m = pts * 0.001
        rot_m, cent_m, basis = pca_align_plane(pts_m)
        grid_m, valid, ox, oy = rasterize_elevation_grid(
            rot_m, pitch_mm * 0.001, check_density=False, method="nearest"
        )
        grid_mm = np.where(valid, grid_m * 1000.0, 0.0)
        H_g, W_g = grid_mm.shape
        uu_g = np.arange(W_g) * pitch_mm + (ox * 1000.0)
        vv_g = np.arange(H_g) * pitch_mm + (oy * 1000.0)
        UU_g, VV_g = np.meshgrid(uu_g, vv_g)

        u_v, v_v, z_v = UU_g[valid], VV_g[valid], grid_mm[valid]
        A_plane = np.column_stack([u_v, v_v, np.ones_like(u_v)])
        sol_p, _, _, _ = np.linalg.lstsq(A_plane, z_v, rcond=1e-4)
        carrier = sol_p[0] * UU_g + sol_p[1] * VV_g + sol_p[2]
        res_mm = np.where(valid, grid_mm - carrier, 0.0)

        filt = filter_boundary_normalized_bandpass(
            res_mm, valid, pitch_mm=pitch_mm,
            short_cutoff_mm=cfg.short_cutoff_mm,
            long_cutoff_mm=cfg.default_long_cutoff_mm,
        )

        dt = distance_transform_edt(valid) * pitch_mm
        guard_val = min(cfg.support_guard_mm, pitch_mm * 0.75)
        eligible = valid & (dt >= guard_val)
        inradius = float(dt.max()) if np.any(valid) else 0.0
        eval_cells = int(np.sum(eligible))
        eval_area = float(eval_cells * (pitch_mm**2))
        total_face_area = float(np.sum(valid) * (pitch_mm**2))

        sa_val, sq_val, svr_val, var_bins, var_counts = compute_variogram_and_svr(
            filt * 0.001, pitch_mm * 0.001,
            points_on_var=10, span_m=0.0005, valid_mask=eligible,
        )

        loc_grid = None
        point_eval = np.zeros(total_pts, dtype=bool)
        point_svr = np.full(total_pts, np.nan, dtype=np.float64)
        if cfg.compute_point_metrics:
            loc_grid = compute_local_svr_grid(filt, eligible, pitch_mm=pitch_mm)
            u_pt = np.clip(np.round((rot_m[:, 0] - ox) / (pitch_mm * 0.001)).astype(np.intp), 0, W_g - 1)
            v_pt = np.clip(np.round((rot_m[:, 1] - oy) / (pitch_mm * 0.001)).astype(np.intp), 0, H_g - 1)
            pt_elig = eligible[v_pt, u_pt]
            point_eval[pt_elig] = True
            point_svr[pt_elig] = loc_grid[v_pt[pt_elig], u_pt[pt_elig]]

        eval_pts_count = int(np.sum(point_eval)) if cfg.compute_point_metrics else eval_cells
        part_cov = 100.0 * eval_pts_count / max(total_pts, 1)

        face_res = DeployedFaceResult(
            face_id=1,
            face_type="planar",
            mean_radius_mm=float("inf"),
            normal=tuple(float(x) for x in basis[:, 2]),
            centroid=tuple(float(x) for x in np.mean(pts, axis=0)),
            total_area_mm2=total_face_area,
            evaluated_area_mm2=eval_area,
            coverage_pct=100.0 * eval_area / max(total_face_area, 1e-12),
            svr_um=svr_val,
            sa_um=sa_val,
            sq_um=sq_val,
            cutoff_wavelength_mm=cfg.default_long_cutoff_mm,
            evaluated_cells=eval_cells,
            quality_status="PASS_COMPLIANT",
            inradius_mm=inradius,
            point_indices=np.arange(total_pts),
            grid_z_mm=np.where(valid, filt, np.nan),
            elevation_grid_mm=np.where(valid, grid_mm, np.nan),
            heatmap_grid_um=loc_grid,
            grid_origin_mm=(float(ox * 1000.0), float(oy * 1000.0)),
            basis=basis,
            variogram_bins_um=var_bins,
            variogram_counts=var_counts,
            dims_mm=(round(float(W_g * pitch_mm), 1), round(float(H_g * pitch_mm), 1)),
            invalid_points=np.zeros((0, 3)),
            pitch_mm=pitch_mm,
        )

        return DeployedScanResult(
            num_faces=1,
            faces=[face_res],
            total_points=total_pts,
            evaluated_points=eval_pts_count,
            total_area_mm2=total_face_area,
            total_face_area_mm2=total_face_area,
            evaluated_area_mm2=eval_area,
            part_coverage_pct=part_cov,
            face_coverage_pct=100.0 * eval_area / max(total_face_area, 1e-12),
            area_weighted_svr_um=svr_val,
            mean_radius_mm=float("inf"),
            point_eval_mask=point_eval if cfg.compute_point_metrics else None,
            point_local_svr_um=point_svr if cfg.compute_point_metrics else None,
            scan_quality_status="PASS_COMPLIANT",
        )

    # 3. Centroid-Corrected Normal & Curvature/Crease Gating
    # Use localized k=25-30 neighborhood to prevent normal noise on rough sand-cast surfaces
    k_norm = min(30, total_pts)
    _, k_near = tree.query(pts, k=k_norm)
    pts_k = pts[k_near]
    cent = np.mean(pts_k, axis=1, keepdims=True)
    diff = pts_k - cent
    cov = np.einsum("nki,nkj->nij", diff, diff) / float(k_norm)
    _, evec = np.linalg.eigh(cov)
    normals = evec[:, :, 0]

    # Consistent normal orientation via BFS graph propagation:
    # Local PCA eigenvectors have an arbitrary +/-1 sign. Propagate orientation to ensure
    # neighbor normals never flip sign across continuous surfaces.
    adj_norm = tree.query_ball_tree(tree, r=max(0.6, pitch_mm * 2.2))
    visited_norm = np.zeros(total_pts, dtype=bool)
    for start in range(total_pts):
        if visited_norm[start]:
            continue
        visited_norm[start] = True
        q = [start]
        while q:
            curr = q.pop()
            curr_n = normals[curr]
            for nb in adj_norm[curr]:
                if not visited_norm[nb]:
                    dot_val = np.dot(curr_n, normals[nb])
                    if abs(dot_val) > 0.3:
                        if dot_val < 0:
                            normals[nb] = -normals[nb]
                        visited_norm[nb] = True
                        q.append(nb)

    # 2. Bilateral Normal Filter:
    # Sand-casting micro-roughness induces local normal deviations of 8-10 deg.
    # Bilateral filtering smooths micro-roughness tilt variance to < 1.6 deg within continuous surfaces,
    # while maintaining true CAD crease sharpness (> 8 deg).
    r_bi = max(1.5, pitch_mm * 2.8)
    bi_normals = apply_bilateral_normal_filter(
        pts, normals, r_spatial=r_bi, cutoff_deg=cfg.edge_angle_deg, k_neighbors=24
    )

    # Crease Seam Detection (Differential Geometry with Curvature Compensation):
    # Test divergence of center point normal against its immediate neighbors in bilateral normals.
    # Exclude points directly on sharp non-differentiable edges (> edge_angle_deg).
    # On curved features of curvature kappa, normal naturally rotates by kappa * r_crease.
    # Compensating for expected geometric rotation prevents falsely fencing tight curved functional surfaces (e.g. volute tubes).
    k_curv = min(20, total_pts)
    _, k_c = tree.query(pts, k=k_curv)
    diffs_curv = pts[k_c] - pts[:, None, :]
    covs_curv = np.einsum("nki,nkj->nij", diffs_curv, diffs_curv) / float(k_curv)
    evs_curv, _ = np.linalg.eigh(covs_curv)
    r_patch = pitch_mm * 2.0
    kappa_local = 2.0 * np.sqrt(np.maximum(0.0, evs_curv[:, 0])) / (r_patch**2)

    r_crease = max(0.6, pitch_mm * 1.5)
    idxs_crease = tree.query_ball_point(pts, r=r_crease)

    fence_mask = np.zeros(total_pts, dtype=bool)
    for i in range(total_pts):
        nc = idxs_crease[i]
        if len(nc) <= 1:
            fence_mask[i] = True
            continue
        d_theta_curv = kappa_local[i] * r_crease
        thresh_deg = min(25.0, cfg.edge_angle_deg + math.degrees(d_theta_curv))
        thresh_cos = math.cos(math.radians(thresh_deg))
        dots_i = np.abs(bi_normals[nc] @ bi_normals[i])
        min_dev = 2 if len(nc) > 2 else 1
        if np.sum(dots_i < thresh_cos) >= min_dev:
            fence_mask[i] = True

    surviving_indices = np.where(~fence_mask)[0]
    total_part_area = total_pts * (pitch_mm**2)

    if len(surviving_indices) < 30:
        return DeployedScanResult(
            num_faces=0, faces=[], total_points=total_pts, evaluated_points=0,
            total_area_mm2=total_part_area, total_face_area_mm2=0.0, evaluated_area_mm2=0.0,
            part_coverage_pct=0.0, face_coverage_pct=0.0, area_weighted_svr_um=0.0, mean_radius_mm=0.0,
        )

    # 3. Manifold Region Growing by Unoriented Normal Continuity
    sub_pts = pts[surviving_indices]
    sub_normals = bi_normals[surviving_indices]
    sub_tree = cKDTree(sub_pts)
    cluster_radius = max(0.65, pitch_mm * 1.8)
    adj = sub_tree.query_ball_tree(sub_tree, r=cluster_radius)

    visited = np.zeros(len(sub_pts), dtype=bool)
    charts: list[list[int]] = []
    min_pts_face = max(20, int(np.ceil(cfg.min_face_area_mm2 / (pitch_mm**2))))
    cos_edge = math.cos(math.radians(cfg.edge_angle_deg))

    # Adaptive normal span: flat faces tolerate larger span without Monge distortion,
    # while curved surfaces use a tighter span to prevent wrapping around corners before annulus partitioning.
    k_seed_num = min(25, len(sub_pts))
    _, k_seed = sub_tree.query(sub_pts, k=k_seed_num)
    diffs_seed = sub_pts[k_seed] - sub_pts[:, None, :]
    covs_seed = np.einsum("nki,nkj->nij", diffs_seed, diffs_seed) / float(k_seed_num)
    evs_seed, _ = np.linalg.eigh(covs_seed)
    is_seed_planar = (evs_seed[:, 0] / np.maximum(evs_seed[:, 2], 1e-12)) < 0.005

    cos_planar_span = math.cos(math.radians(10.0))
    cos_curved_span = math.cos(math.radians(max(14.0, cfg.max_chart_angle_deg)))

    for i in range(len(sub_pts)):
        if visited[i]:
            continue
        chart = [i]
        queue = [i]
        visited[i] = True
        seed_normal = sub_normals[i].copy()
        cos_span = cos_planar_span if is_seed_planar[i] else cos_curved_span
        while queue:
            curr = queue.pop()
            curr_n = sub_normals[curr]
            for nb in adj[curr]:
                if not visited[nb]:
                    nb_n = sub_normals[nb]
                    dot_val = np.dot(curr_n, nb_n)
                    if abs(dot_val) >= cos_edge:
                        if dot_val < 0:
                            sub_normals[nb] = -sub_normals[nb]
                            nb_n = sub_normals[nb]
                        if abs(np.dot(seed_normal, nb_n)) >= cos_span:
                            visited[nb] = True
                            queue.append(nb)
                            chart.append(nb)
        if len(chart) >= min_pts_face:
            charts.append(chart)

    # Topological Annulus & Large-Arc Chart Partitioning:
    # A single Cartesian Monge patch z(u, v) cannot fit a curved ring or large angular arc (> 45 deg)
    # around a center of curvature without severe Taylor form error.
    # Partition truly curved annular rings or arcs (> 45 deg) into simply-connected sector charts.
    refined_charts: list[list[int]] = []
    for comp in charts:
        f_pts = sub_pts[comp]
        if len(comp) < 60:
            refined_charts.append(comp)
            continue
        diff = f_pts - np.mean(f_pts, axis=0)
        cov = (diff.T @ diff) / len(f_pts)
        ev, evec = np.linalg.eigh(cov)
        sigma_out_of_plane = float(np.sqrt(max(0.0, ev[0])))

        # Truly planar face: out-of-plane variation is within physical roughness amplitude (<= 0.40 mm)
        if sigma_out_of_plane <= 0.40:
            refined_charts.append(comp)
            continue

        rot_m = diff @ evec[:, ::-1]
        u, v = rot_m[:, 0], rot_m[:, 1]
        A = np.column_stack([2.0 * u, 2.0 * v, np.ones(len(u))])
        b = u**2 + v**2
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=1e-4)
            cu, cv = sol[0], sol[1]
            r_c = np.hypot(u - cu, v - cv)
            r_min = np.min(r_c)
            r_max = np.max(r_c)
            if r_min > max(4.0, pitch_mm * 5.0) and (r_max / r_min < 2.5):
                angles = np.arctan2(v - cv, u - cu)
                span_ang = float(np.ptp(angles))
                if span_ang > np.deg2rad(45.0):
                    n_sec = max(2, int(np.ceil(span_ang / np.deg2rad(45.0))))
                    bins = np.linspace(angles.min(), angles.max() + 1e-6, n_sec + 1)
                    sec_idxs = np.digitize(angles, bins) - 1
                    for s_i in range(n_sec):
                        sec = [comp[j] for j in np.where(sec_idxs == s_i)[0]]
                        if len(sec) >= min_pts_face:
                            refined_charts.append(sec)
                    continue
        except Exception:
            pass
        refined_charts.append(comp)
    charts = refined_charts

    face_results: list[DeployedFaceResult] = []
    total_eval_area = 0.0
    total_face_area = 0.0
    weighted_svr_sum = 0.0
    total_eval_cells = 0
    point_eval = np.zeros(total_pts, dtype=bool)
    point_svr = np.full(total_pts, np.nan, dtype=np.float64)

    # 4. Process Each Chart in its Own Local PCA Tangent Frame
    for face_idx, comp in enumerate(charts, start=1):
        f_pts = sub_pts[comp]
        centroid = np.mean(f_pts, axis=0)

        # Intrinsic local 3D PCA frame
        pts_m = f_pts * 0.001
        rot_m, cent_m, basis = pca_align_plane(pts_m)

        # Estimate local sampling pitch to prevent SparseScanError on grazing points
        f_tree = cKDTree(rot_m[:, :2])
        d_nn, _ = f_tree.query(rot_m[:, :2], k=2)
        local_pitch_mm = max(pitch_mm, float(np.median(d_nn[:, 1]) * 1000.0))

        try:
            grid_m, valid, origin_x, origin_y = rasterize_elevation_grid(
                rot_m, local_pitch_mm * 0.001, check_density=False, method="nearest"
            )
        except Exception:
            # Fallback if rasterization fails
            continue

        # Morphological support closure: close small 1-2 cell sensor dropouts without filling macro bores/pockets
        valid_closed = binary_closing(valid, structure=np.ones((3, 3)))
        face_area = float(np.sum(valid_closed) * (local_pitch_mm**2))
        total_face_area += face_area

        H, W = grid_m.shape
        uu, vv = np.meshgrid(
            np.arange(W) * local_pitch_mm + (origin_x * 1000.0),
            np.arange(H) * local_pitch_mm + (origin_y * 1000.0),
        )
        grid_mm = np.where(valid, grid_m * 1000.0, 0.0)

        # Fit macro carrier: Degree-1 Plane for planar faces, Normalized Degree-4 Polynomial for curved faces
        u_v, v_v, z_v = uu[valid], vv[valid], grid_mm[valid]
        A_quad = np.column_stack([u_v**2, u_v * v_v, v_v**2, u_v, v_v, np.ones_like(u_v)])
        sol_q, _, _, _ = np.linalg.lstsq(A_quad, z_v, rcond=1e-4)
        H_mat = np.array([[2.0 * sol_q[0], sol_q[1]], [sol_q[1], 2.0 * sol_q[2]]])
        eigvals = np.abs(np.linalg.eigvalsh(H_mat))
        max_k = float(np.max(eigvals))
        min_radius = float(1.0 / max(max_k, 1e-6))

        # True Fillet Gating: Exclude tight blend fillets (R < min_fillet_radius_mm, e.g. 6.0 mm)
        if min_radius < cfg.min_fillet_radius_mm:
            continue

        is_planar = min_radius > 500.0
        face_type = "planar" if is_planar else "curved_macro"
        if is_planar:
            # Degree-1 plane carrier: avoids fitting and absorbing low-frequency roughness on planar faces
            A_plane = np.column_stack([u_v, v_v, np.ones_like(u_v)])
            sol_p, _, _, _ = np.linalg.lstsq(A_plane, z_v, rcond=1e-4)
            carrier = sol_p[0] * uu + sol_p[1] * vv + sol_p[2]
        else:
            # Quadric carrier for curved features (prevents unconstrained degree-4 Runge edge flare-up)
            carrier = (
                sol_q[0] * uu**2
                + sol_q[1] * uu * vv
                + sol_q[2] * vv**2
                + sol_q[3] * uu
                + sol_q[4] * vv
                + sol_q[5]
            )
        valid_pad = np.pad(valid_closed, 1, mode="constant", constant_values=False)
        dt = distance_transform_edt(valid_pad)[1:-1, 1:-1] * local_pitch_mm
        inradius = float(dt.max()) if np.any(valid_closed) else 0.0

        # Thin Feature Gating (ISO 25178-3 / ASTM WK92969):
        # A compliant feature must have inscribed radius >= short_cutoff_mm (full thickness >= 2 * short_cutoff_mm).
        # Narrow knife edges or thin heat sink fins (< 2.0 mm) cannot support ISO bandpass filtering.
        if inradius < cfg.short_cutoff_mm:
            continue

        if is_planar:
            lc = cfg.default_long_cutoff_mm
        elif cfg.auto_hierarchical_cutoff:
            if min_radius < 50.0 or inradius < 6.0:
                lc = 8.0
            else:
                lc = cfg.default_long_cutoff_mm
        else:
            lc = cfg.default_long_cutoff_mm

        residuals_mm = np.where(valid, grid_mm - carrier, 0.0)

        # Distance transform for minimal guard margin (ISO 16610-28 boundary normalization)
        guard_val = min(cfg.support_guard_mm, local_pitch_mm * 0.75)
        eligible = valid & (dt >= guard_val)
        eval_cells = int(np.sum(eligible))
        eval_area = float(eval_cells * (local_pitch_mm**2))

        if eval_cells < 20:
            continue

        # ISO 16610-28 boundary-normalized Gaussian bandpass
        filtered = filter_boundary_normalized_bandpass(
            residuals_mm,
            valid,
            pitch_mm=local_pitch_mm,
            short_cutoff_mm=cfg.short_cutoff_mm,
            long_cutoff_mm=lc,
        )

        z_um = filtered[eligible] * 1000.0
        sa_um = float(np.mean(np.abs(z_um)))
        sq_um = float(np.sqrt(np.mean(z_um**2)))

        sa_val, sq_val, svr_val, var_bins, var_counts = compute_variogram_and_svr(
            filtered * 0.001,
            local_pitch_mm * 0.001,
            points_on_var=10,
            span_m=0.0005,
            valid_mask=eligible,
        )

        cov_pct = 100.0 * eval_area / max(face_area, 1e-12)
        total_eval_area += eval_area
        weighted_svr_sum += svr_val * eval_area
        total_eval_cells += eval_cells

        loc_grid = None
        orig_idxs = surviving_indices[comp]
        if cfg.compute_point_metrics:
            loc_grid = compute_local_svr_grid(filtered, eligible, pitch_mm=local_pitch_mm)
            max_phys_svr = max(150.0, svr_val * 2.2)
            loc_grid = np.where(np.isfinite(loc_grid), np.clip(loc_grid, 0.0, max_phys_svr), np.nan)
            u_idx = np.clip(np.round((rot_m[:, 0] - origin_x) / (local_pitch_mm * 0.001)).astype(np.intp), 0, W - 1)
            v_idx = np.clip(np.round((rot_m[:, 1] - origin_y) / (local_pitch_mm * 0.001)).astype(np.intp), 0, H - 1)
            pt_elig = eligible[v_idx, u_idx]
            pt_svr_vals = loc_grid[v_idx, u_idx]
            point_eval[orig_idxs[pt_elig]] = True
            point_svr[orig_idxs[pt_elig]] = pt_svr_vals[pt_elig]

        u_span = float(np.ptp(u_v)) if len(u_v) > 0 else 0.0
        v_span = float(np.ptp(v_v)) if len(v_v) > 0 else 0.0
        dims = (round(max(u_span, v_span), 1), round(min(u_span, v_span), 1))

        inv_pts = np.zeros((0, 3))

        face_results.append(
            DeployedFaceResult(
                face_id=face_idx,
                face_type=face_type,
                mean_radius_mm=min_radius,
                normal=tuple(float(x) for x in basis[:, 2]),
                centroid=tuple(float(x) for x in centroid),
                total_area_mm2=face_area,
                evaluated_area_mm2=eval_area,
                coverage_pct=cov_pct,
                svr_um=svr_val,
                sa_um=sa_um,
                sq_um=sq_um,
                cutoff_wavelength_mm=lc,
                evaluated_cells=eval_cells,
                quality_status="PASS_COMPLIANT",
                inradius_mm=inradius,
                point_indices=orig_idxs,
                grid_z_mm=np.where(valid, filtered, np.nan),
                elevation_grid_mm=np.where(valid, grid_mm, np.nan),
                heatmap_grid_um=loc_grid,
                grid_origin_mm=(float(origin_x * 1000.0), float(origin_y * 1000.0)),
                basis=basis,
                variogram_bins_um=var_bins,
                variogram_counts=var_counts,
                dims_mm=dims,
                invalid_points=inv_pts,
                pitch_mm=local_pitch_mm,
            )
        )

    overall_svr = weighted_svr_sum / max(total_eval_area, 1e-12)
    eval_pts_count = int(np.sum(point_eval)) if cfg.compute_point_metrics else total_eval_cells
    part_cov = 100.0 * eval_pts_count / max(total_pts, 1)
    face_cov = 100.0 * total_eval_area / max(total_face_area, 1e-12)
    mean_r = float(np.mean([f.mean_radius_mm for f in face_results])) if face_results else 0.0

    return DeployedScanResult(
        num_faces=len(face_results),
        faces=face_results,
        total_points=total_pts,
        evaluated_points=eval_pts_count,
        total_area_mm2=total_part_area,
        total_face_area_mm2=total_face_area,
        evaluated_area_mm2=total_eval_area,
        part_coverage_pct=part_cov,
        face_coverage_pct=face_cov,
        area_weighted_svr_um=overall_svr,
        mean_radius_mm=mean_r,
        point_eval_mask=point_eval if cfg.compute_point_metrics else None,
        point_local_svr_um=point_svr if cfg.compute_point_metrics else None,
    )
