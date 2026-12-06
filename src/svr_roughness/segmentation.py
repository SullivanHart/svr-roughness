"""Edge-buffered 3D face segmentation for planar and curved surface patches."""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy.spatial import cKDTree


def _kdtree_workers() -> int:
    return 1 if sys.platform == "emscripten" else -1


def voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxel-grid centroid downsampling using pure NumPy."""
    if len(pts) == 0 or voxel_size <= 0.0:
        return pts
    keys = np.floor(pts / voxel_size).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    if int(span[0]) * int(span[1]) * int(span[2]) < 2**62:
        packed = (keys[:, 0] * int(span[1]) + keys[:, 1]) * int(span[2]) + keys[:, 2]
        _, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    else:
        _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.astype(np.intp, copy=False)
    denom = counts.astype(np.float64)
    return np.column_stack([
        np.bincount(inv, weights=pts[:, 0]) / denom,
        np.bincount(inv, weights=pts[:, 1]) / denom,
        np.bincount(inv, weights=pts[:, 2]) / denom,
    ])


def fit_plane(pts: np.ndarray):
    """Least-squares plane fit via PCA."""
    c = pts.mean(axis=0)
    diff = pts - c
    cov = (diff.T @ diff) / max(len(pts), 1)
    vals, vecs = np.linalg.eigh(cov)
    n = vecs[:, 0]
    d = -float(n @ c)
    res = np.abs(diff @ n)
    return n, c, d, float(np.sqrt(np.mean(res**2))), float(np.quantile(res, 0.95))


def compute_geometry(xyz: np.ndarray, k_norm: int = 20):
    """Compute PCA normals and local surface curvature."""
    tree = cKDTree(xyz)
    k = min(k_norm, len(xyz))
    _, idx = tree.query(xyz, k=k, workers=_kdtree_workers())
    normals = np.empty((len(xyz), 3), dtype=np.float64)
    curv = np.empty(len(xyz), dtype=np.float64)
    for start in range(0, len(xyz), 4000):
        pts_k = xyz[idx[start:start + 4000]]
        cent = np.mean(pts_k, axis=1, keepdims=True)
        diff = pts_k - cent
        cov = np.einsum("nki,nkj->nij", diff, diff) / float(k)
        vals, vecs = np.linalg.eigh(cov)
        normals[start:start + len(pts_k)] = vecs[:, :, 0]
        curv[start:start + len(pts_k)] = vals[:, 0] / np.maximum(vals.sum(axis=1), 1e-12)
    return tree, normals, curv


def build_guarded_graph(
    xyz: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    grow_radius: float,
    min_wall_dist: float,
    k_max: int = 24,
) -> list[list[int]]:
    """Build neighbor graph with tangent-plane anti-thin-wall guard."""
    dists, ids = tree.query(xyz, k=min(k_max + 1, len(xyz)), workers=_kdtree_workers())
    nbrs = ids[:, 1:]
    nd = dists[:, 1:]
    vec = xyz[nbrs] - xyz[:, None, :]
    nd_safe = np.where(nd > 1e-12, nd, 1.0)
    proj = np.abs(np.einsum("nki,ni->nk", vec, normals)) / nd_safe
    self_idx = np.arange(len(xyz), dtype=nbrs.dtype)[:, None]
    keep = (nd <= grow_radius) & (nbrs != self_idx) & ((nd <= min_wall_dist) | (proj <= 0.65))
    return [row[m].tolist() for row, m in zip(nbrs, keep)]


def extract_faces_probabilistic(
    xyz: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    graph: list[list[int]],
    angle_deg: float = 17.0,
    plane_dist: float = 2.0,
    max_rms: float = 1.2,
    max_p95: float = 2.5,
    min_region: int = 80,
    max_faces: int = 40,
    trials: int = 140,
    seed_val: int = 42,
):
    """Iterative planar face extraction with probabilistic low-curvature seed exploration."""
    n_pts = len(xyz)
    labels = np.full(n_pts, -1, dtype=np.int32)
    remaining = np.ones(n_pts, dtype=bool)
    rng = np.random.default_rng(seed_val)
    cos_angle = math.cos(math.radians(angle_deg))
    cos_same_plane = math.cos(math.radians(10.0))
    min_bfs = max(25, min_region // 3)
    face_models = {}

    for _ in range(max_faces):
        base_idx = np.flatnonzero(remaining & (curvature <= 0.060))
        if len(base_idx) < min_bfs:
            break
        curv_base = curvature[base_idx]
        seeds = base_idx[curv_base <= 0.020]
        if len(seeds) < min_region:
            seeds = base_idx[curv_base <= 0.045]
            if len(seeds) < min_bfs:
                break

        if len(seeds) > trials:
            prob = 1.0 / (0.0001 + curvature[seeds])
            prob /= prob.sum()
            chosen_seeds = rng.choice(seeds, size=trials, replace=False, p=prob)
        else:
            chosen_seeds = seeds

        if len(chosen_seeds) == 0:
            break

        # Batch normal alignment & plane proximity ONLY across active points (contiguous T x M)
        seed_normals = normals[chosen_seeds]
        seed_d = -np.sum(xyz[chosen_seeds] * seed_normals, axis=1)
        base_xyz = xyz[base_idx]
        base_normals = normals[base_idx]
        all_good_sub = (
            (np.abs(seed_normals @ base_normals.T) >= cos_angle)
            & (np.abs(seed_normals @ base_xyz.T + seed_d[:, None]) <= (plane_dist * 1.1))
        )

        best = None
        round_explored: list[tuple[np.ndarray, float, bytearray]] = []

        for t_idx, s in enumerate(chosen_seeds):
            s_int = int(s)
            n_seed = seed_normals[t_idx]
            skip_seed = False
            for n_prev, d_prev, vis_prev in round_explored:
                if (
                    vis_prev[s_int]
                    and abs(float(n_prev @ n_seed)) >= cos_same_plane
                    and abs(float(xyz[s_int] @ n_prev + d_prev)) <= 0.6 * plane_dist
                ):
                    skip_seed = True
                    break
            if skip_seed:
                continue

            active = base_idx[all_good_sub[t_idx]]
            if len(active) < min_bfs:
                continue
            good_mask = np.zeros(n_pts, dtype=np.uint8)
            good_mask[active] = 1
            if not good_mask[s_int]:
                continue

            good_bytes = good_mask.tobytes()
            visited = bytearray(n_pts)
            visited[s_int] = 1
            queue = [s_int]
            qi = 0
            while qi < len(queue):
                curr = queue[qi]
                qi += 1
                for nb in graph[curr]:
                    if good_bytes[nb] and not visited[nb]:
                        visited[nb] = 1
                        queue.append(nb)

            if len(queue) < min_bfs:
                continue

            cand = np.array(queue, dtype=np.intp)
            fit_ok = True
            for _ in range(3):
                n_fit, c_fit, d_fit, rms, p95 = fit_plane(xyz[cand])
                valid = (
                    (np.abs(xyz[cand] @ n_fit + d_fit) <= plane_dist)
                    & (np.abs(normals[cand] @ n_fit) >= cos_angle)
                )
                cand = cand[valid]
                if len(cand) < min_bfs:
                    fit_ok = False
                    break
            if not fit_ok:
                continue

            n_fit, c_fit, d_fit, rms, p95 = fit_plane(xyz[cand])
            round_explored.append((n_fit, d_fit, visited))
            if rms <= max_rms and p95 <= max_p95 and len(cand) >= min_region:
                if best is None or len(cand) > len(best[0]):
                    best = (cand, n_fit, c_fit, d_fit, rms, p95)

        if best is None:
            break

        cand_idx, n_fit, c_fit, d_fit, rms, p95 = best
        fid = len(face_models)
        labels[cand_idx] = fid
        remaining[cand_idx] = False
        face_models[fid] = {
            "type": "plane",
            "normal": n_fit,
            "center": c_fit,
            "d": d_fit,
            "rms": rms,
            "p95": p95,
            "points": len(cand_idx),
        }

    return labels, face_models


def _merge_face_pair(
    xyz: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    fa: int,
    fb: int,
    planar_rms: float = 0.85,
    planar_p95: float = 1.8,
) -> None:
    """Merge fb into fa and keep 'plane' type if combined surface remains planar."""
    ia = np.flatnonzero(labels == fa)
    ib = np.flatnonzero(labels == fb)
    joined = np.concatenate((ia, ib))
    labels[ib] = fa
    n_new, c_new, d_new, rms_new, p95_new = fit_plane(xyz[joined])
    is_planar = rms_new <= planar_rms and p95_new <= planar_p95
    face_models[fa] = {
        "type": "plane" if is_planar else "curved",
        "normal": n_new,
        "center": c_new,
        "d": d_new,
        "rms": rms_new,
        "p95": p95_new,
        "points": len(joined),
    }
    if fb in face_models:
        del face_models[fb]


def consolidate_coplanar_step_aware(
    xyz: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    merge_angle: float = 10.0,
    max_step_offset: float = 1.0,
    max_rms: float = 0.80,
    max_p95: float = 1.8,
):
    """Principled coplanar consolidation: respects macro steps while merging coplanar patches."""
    labels = labels.copy()
    cos_merge = math.cos(math.radians(merge_angle))

    for _ in range(30):
        existing = sorted(int(x) for x in np.unique(labels) if x >= 0)
        merged = False
        for i, a in enumerate(existing):
            if a not in face_models or face_models[a]["type"] != "plane":
                continue
            na, ca = face_models[a]["normal"], face_models[a]["center"]
            for b in existing[i + 1:]:
                if b not in face_models or face_models[b]["type"] != "plane":
                    continue
                nb, cb = face_models[b]["normal"], face_models[b]["center"]

                if abs(float(na @ nb)) < cos_merge:
                    continue

                nb_align = nb if float(na @ nb) > 0 else -nb
                n_avg = na + nb_align
                n_avg /= np.linalg.norm(n_avg)
                if abs(float((cb - ca) @ n_avg)) > max_step_offset:
                    continue

                ia = np.flatnonzero(labels == a)
                ib = np.flatnonzero(labels == b)
                joined = np.concatenate((ia, ib))
                n_new, c_new, d_new, rms_new, p95_new = fit_plane(xyz[joined])

                if rms_new <= max_rms and p95_new <= max_p95:
                    labels[ib] = a
                    face_models[a] = {
                        "type": "plane",
                        "normal": n_new,
                        "center": c_new,
                        "d": d_new,
                        "rms": rms_new,
                        "p95": p95_new,
                        "points": len(joined),
                    }
                    del face_models[b]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break

    return labels, face_models


def _flat_edges_from_graph(graph: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten adjacency list to edge arrays (eu, ev)."""
    lens = np.fromiter((len(g) for g in graph), dtype=np.intp, count=len(graph))
    if lens.sum() == 0:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty
    eu = np.repeat(np.arange(len(graph), dtype=np.intp), lens)
    ev = np.fromiter((nb for g in graph for nb in g), dtype=np.intp, count=int(lens.sum()))
    return eu, ev


def consolidate_smooth_curves(
    xyz: np.ndarray,
    normals: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    graph: list[list[int]],
    max_edge_angle_deg: float = 14.0,
    min_edges: int = 15,
    max_step: float = 0.6,
):
    """Consolidate continuous curved surfaces across smooth boundary transitions."""
    labels = labels.copy()
    eu, ev = _flat_edges_from_graph(graph)
    if len(eu) == 0:
        return labels, face_models

    step = np.abs(np.sum((xyz[ev] - xyz[eu]) * normals[eu], axis=1))
    valid_step = step <= max_step
    eu = eu[valid_step]
    ev = ev[valid_step]
    cos_edge = np.abs(np.sum(normals[eu] * normals[ev], axis=1))
    cos_smooth = math.cos(math.radians(max_edge_angle_deg))
    stride_fid = max(int(labels.max()) + 1, 1)

    for _ in range(30):
        la = labels[eu]
        lb = labels[ev]
        cross = (la >= 0) & (lb >= 0) & (la != lb)
        if not np.any(cross):
            break
        fa = la[cross].astype(np.intp)
        fb = lb[cross].astype(np.intp)
        pmin = np.minimum(fa, fb)
        pmax = np.maximum(fa, fb)
        keys = pmin * stride_fid + pmax
        uniq_k, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        qual = counts >= min_edges
        if not np.any(qual):
            break
        inv = inv.astype(np.intp, copy=False)
        sum_cos = np.bincount(inv, weights=cos_edge[cross], minlength=len(uniq_k))
        mean_cos = sum_cos / counts
        mean_cos[~qual] = -1.0
        best_idx = int(np.argmax(mean_cos))
        if mean_cos[best_idx] < cos_smooth:
            break
        best_k = int(uniq_k[best_idx])
        best_fa = best_k // stride_fid
        best_fb = best_k % stride_fid
        _merge_face_pair(xyz, labels, face_models, best_fa, best_fb)

    return labels, face_models


def consolidate_parallel_curved(
    xyz: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    graph: list[list[int]],
    max_normal_angle: float = 8.0,
    max_step: float = 1.6,
):
    """Merge adjacent curved/planar faces with near-identical orientation."""
    labels = labels.copy()
    eu, ev = _flat_edges_from_graph(graph)
    if len(eu) == 0:
        return labels, face_models

    cos_angle = math.cos(math.radians(max_normal_angle))
    stride_fid = max(int(labels.max()) + 1, 1)

    for _ in range(15):
        la = labels[eu]
        lb = labels[ev]
        cross = (la >= 0) & (lb >= 0) & (la != lb)
        if not np.any(cross):
            break
        fa_arr = la[cross].astype(np.intp)
        fb_arr = lb[cross].astype(np.intp)
        keys = np.unique(np.minimum(fa_arr, fb_arr) * stride_fid + np.maximum(fa_arr, fb_arr))

        merged = False
        for k in keys:
            fa = int(k // stride_fid)
            fb = int(k % stride_fid)
            ma = face_models.get(fa, {})
            mb = face_models.get(fb, {})
            if "normal" in ma and "normal" in mb:
                na, nb = ma["normal"], mb["normal"]
                if abs(float(na @ nb)) >= cos_angle:
                    ca, cb = ma["center"], mb["center"]
                    n_avg = na + nb if float(na @ nb) > 0 else na - nb
                    n_avg = n_avg / np.linalg.norm(n_avg)
                    if abs(float((cb - ca) @ n_avg)) <= max_step:
                        _merge_face_pair(xyz, labels, face_models, fa, fb)
                        merged = True
                        break
        if not merged:
            break

    return labels, face_models


def expand_assigned(
    xyz: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    graph: list[list[int]],
    angle_deg: float = 13.5,
    plane_dist: float = 1.4,
    max_curv: float = 0.038,
    max_passes: int = 8,
    curved_step_mm: float = 0.6,
):
    """Expand unassigned interior points into adjacent faces without climbing into rounded fillets."""
    labels = labels.copy()
    cos_angle = math.cos(math.radians(angle_deg))
    cos_curved = math.cos(math.radians(min(12.0, angle_deg)))

    for _ in range(max_passes):
        proposed = {}
        for i in np.flatnonzero((labels < 0) & (curvature <= max_curv)):
            nbr_ids = [j for j in graph[i] if labels[j] >= 0]
            if not nbr_ids:
                continue
            nbr_lbls = [int(labels[j]) for j in nbr_ids]
            valid = []
            resids = {}
            for fid in set(nbr_lbls):
                m = face_models.get(fid)
                if m is None:
                    continue
                if m.get("type") == "plane":
                    n, d = m["normal"], m["d"]
                    r = abs(float(xyz[i] @ n + d))
                    if r <= plane_dist and abs(float(normals[i] @ n)) >= cos_angle:
                        valid.append(fid)
                        resids[fid] = r
                else:
                    fid_nbrs = [j for j in nbr_ids if labels[j] == fid]
                    best_step = min(
                        (
                            abs(float((xyz[i] - xyz[j]) @ normals[j]))
                            for j in fid_nbrs
                            if abs(float(normals[i] @ normals[j])) >= cos_curved
                        ),
                        default=None,
                    )
                    if best_step is not None and best_step <= curved_step_mm:
                        valid.append(fid)
                        resids[fid] = best_step

            if len(valid) == 1:
                proposed[i] = valid[0]
            elif len(valid) > 1:
                proposed[i] = min(valid, key=lambda f: (resids[f], -nbr_lbls.count(f)))

        if not proposed:
            break
        for i, fid in proposed.items():
            labels[i] = fid

    return labels


def fill_face_holes(
    xyz: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    labels: np.ndarray,
    face_models: dict,
    graph: list[list[int]],
    plane_dist: float = 1.6,
    max_curv: float = 0.045,
    passes: int = 4,
):
    """Eliminate interior salt-and-pepper dropouts without filling rounded-edge transitions."""
    labels = labels.copy()
    cos_curved = math.cos(math.radians(14.0))
    plane_max_curv = max(max_curv, 0.18)
    for _ in range(passes):
        filled = {}
        for i in np.flatnonzero((labels < 0) & (curvature <= plane_max_curv)):
            nbr_ids = [j for j in graph[i] if labels[j] >= 0]
            if len(nbr_ids) >= 2:
                nbr_lbls = [int(labels[j]) for j in nbr_ids]
                vals, counts = np.unique(nbr_lbls, return_counts=True)
                top_fid = int(vals[np.argmax(counts)])
                if float(np.max(counts)) / len(nbr_lbls) >= 0.70:
                    m = face_models.get(top_fid)
                    if m is not None and m.get("type") == "plane":
                        if abs(float(xyz[i] @ m["normal"] + m["d"])) <= plane_dist:
                            filled[i] = top_fid
                    elif m is not None and curvature[i] <= max_curv:
                        fid_nbrs = [j for j in nbr_ids if labels[j] == top_fid]
                        if any(abs(float(normals[i] @ normals[j])) >= cos_curved for j in fid_nbrs):
                            filled[i] = top_fid
        if not filled:
            break
        for i, fid in filled.items():
            labels[i] = fid
    return labels


def apply_boundary_buffer(
    xyz: np.ndarray,
    normals: np.ndarray,
    labels: np.ndarray,
    curvature: np.ndarray,
    tree: cKDTree,
    voxel_size: float,
    buffer_mm: float = 1.2,
    edge_curv_thresh: float = 0.022,
    edge_tilt_deg: float = 14.0,
) -> np.ndarray:
    """Peel a physical Euclidean distance buffer around creases and curved/tilting fillet edges."""
    res = labels.copy()
    if buffer_mm <= 0.0 or len(xyz) == 0:
        return res

    r_adj = max(1.5, voxel_size * 1.7)
    cos_tilt = math.cos(math.radians(edge_tilt_deg))
    dists, ids = tree.query(xyz, k=min(16, len(xyz)), distance_upper_bound=r_adj, workers=_kdtree_workers())
    n_xyz = len(xyz)
    nbrs = ids[:, 1:]
    nd = dists[:, 1:]
    valid_nbr = (nd <= r_adj) & (nbrs < n_xyz)
    safe_nbrs = np.where(valid_nbr, nbrs, 0)
    nbr_lbl = np.where(valid_nbr, res[safe_nbrs], -2)
    cross_face = valid_nbr & (nbr_lbl >= 0) & (nbr_lbl != res[:, None])
    dots = np.abs(np.einsum("ni,nki->nk", normals, normals[safe_nbrs]))
    n_valid = np.maximum(valid_nbr.sum(axis=1), 1)
    # Ignore small enclosed interior dropouts; only fillet/perimeter zones trigger tilt_edge
    edge_unassigned = (res == -1) & (((nbr_lbl == -1).sum(axis=1) / n_valid) >= 0.30)
    tilt_edge = valid_nbr & edge_unassigned[safe_nbrs] & ((curvature[safe_nbrs] > edge_curv_thresh) | (dots < cos_tilt))
    edge_pts_idx = np.flatnonzero((res >= 0) & np.any(cross_face | tilt_edge, axis=1))

    if len(edge_pts_idx) > 0:
        etree = cKDTree(xyz[edge_pts_idx])
        buf_d, _ = etree.query(xyz, distance_upper_bound=buffer_mm, workers=_kdtree_workers())
        res[buf_d <= buffer_mm] = -1
    return res


def relabel_by_size(labels: np.ndarray, face_models: dict):
    """Relabel faces 0..N sorted by point count descending and reindex models."""
    existing = sorted(
        (int(x) for x in np.unique(labels) if x >= 0),
        key=lambda x: int((labels == x).sum()),
        reverse=True,
    )
    out_labels = np.full_like(labels, -1)
    new_models = {}
    for new_id, old_id in enumerate(existing):
        out_labels[labels == old_id] = new_id
        if old_id in face_models:
            new_models[new_id] = dict(face_models[old_id])
            new_models[new_id]["points"] = int((out_labels == new_id).sum())
    return out_labels, new_models


def segment_faces(
    points: np.ndarray,
    voxel_size: float | None = None,
    plane_dist: float = 2.0,
    max_faces: int = 35,
    min_region: int | None = None,
    trials: int = 90,
    target_ds_points: int = 55000,
    buffer_mm: float = 1.2,
) -> tuple[np.ndarray, dict[int, dict]]:
    """Segment 3D surfaces into edge-buffered planar and curved macro faces."""
    if sys.platform == "emscripten":
        target_ds_points = min(target_ds_points, 35000)
        trials = min(trials, 55)

    if voxel_size is None:
        extents = np.ptp(points, axis=0)
        diag = float(np.linalg.norm(extents))
        voxel_size = float(np.clip(diag / 320.0, 0.50, 1.05))

    vox_src = points[::max(1, len(points) // 600_000)] if len(points) > 600_000 else points
    xyz = voxel_downsample(vox_src, voxel_size)
    if len(xyz) > int(target_ds_points * 1.45):
        scale = math.sqrt(len(xyz) / float(target_ds_points))
        voxel_size = min(1.4, voxel_size * scale)
        xyz = voxel_downsample(vox_src, voxel_size)

    if len(xyz) > 25000:
        trials = min(trials, 65)

    if min_region is None:
        min_region = max(40, min(100, len(xyz) // 600))

    tree, normals, curv = compute_geometry(xyz, k_norm=20)
    grow_r = max(2.2, voxel_size * 3.5)
    min_wall_d = max(0.8, voxel_size * 1.4)
    graph = build_guarded_graph(xyz, normals, tree, grow_radius=grow_r, min_wall_dist=min_wall_d)

    labels, models = extract_faces_probabilistic(
        xyz,
        normals,
        curv,
        graph,
        angle_deg=14.0,
        plane_dist=plane_dist,
        max_rms=1.2,
        max_p95=2.5,
        min_region=min_region,
        max_faces=max_faces,
        trials=trials,
    )

    labels, models = consolidate_coplanar_step_aware(
        xyz,
        labels,
        models,
        merge_angle=10.0,
        max_step_offset=min(1.0, max(0.7, voxel_size)),
        max_rms=0.80,
        max_p95=1.8,
    )

    labels, models = consolidate_smooth_curves(
        xyz,
        normals,
        labels,
        models,
        graph,
        max_edge_angle_deg=10.5,
        min_edges=15,
        max_step=0.45,
    )

    labels, models = consolidate_parallel_curved(
        xyz,
        labels,
        models,
        graph,
        max_normal_angle=8.0,
        max_step=1.6,
    )

    labels = expand_assigned(
        xyz,
        normals,
        curv,
        labels,
        models,
        graph,
        angle_deg=13.5,
        plane_dist=min(1.4, plane_dist * 0.85),
        max_curv=0.038,
        max_passes=8,
    )
    labels = fill_face_holes(
        xyz,
        normals,
        curv,
        labels,
        models,
        graph,
        plane_dist=min(1.6, plane_dist),
        max_curv=0.045,
        passes=2,
    )
    labels = apply_boundary_buffer(xyz, normals, labels, curv, tree, voxel_size, buffer_mm=buffer_mm)

    min_keep = max(30, min_region // 2)
    for fid in np.unique(labels):
        if fid >= 0 and (labels == fid).sum() < min_keep:
            labels[labels == fid] = -1
    labels, models = relabel_by_size(labels, models)

    # Transfer labels to full-resolution cloud (buffer nodes remain -1)
    stree = cKDTree(xyz)
    r_transfer = max(3.5, voxel_size * 4.5)
    dists, nn = stree.query(points, distance_upper_bound=r_transfer, workers=_kdtree_workers())
    vnn = dists <= r_transfer
    nnc = np.clip(nn, 0, len(xyz) - 1)
    full_labels = np.where(vnn, labels[nnc], -1)

    for fid, m in models.items():
        if m.get("type") != "plane" or "normal" not in m:
            continue
        chosen = np.flatnonzero(full_labels == fid)
        if len(chosen) == 0:
            continue
        dist_p = np.abs(points[chosen] @ m["normal"] + m["d"])
        robust_sigma = 1.4826 * float(np.median(dist_p))
        cutoff = min(plane_dist, max(0.35, 3.2 * robust_sigma))
        full_labels[chosen[dist_p > cutoff]] = -1

    full_labels, models = relabel_by_size(full_labels, models)
    return full_labels, models
