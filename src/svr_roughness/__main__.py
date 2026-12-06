from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze import analyze_object
from .config import RoughnessConfig
from .decomposition import DecompositionConfig
from .result import format_report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Calculate surface roughness from a point-cloud file.")
    parser.add_argument("input", type=Path, help="Input PLY, PCD, STL, OBJ, CSV, XYZ, TXT, TSV, NPY, or NPZ file")
    parser.add_argument(
        "--3d",
        "--decompose",
        dest="decompose_3d",
        action="store_true",
        help="Decompose 3D object scan into planar faces and evaluate roughness per face",
    )
    parser.add_argument(
        "--2d",
        "--single-surface",
        dest="force_2d",
        action="store_true",
        default=False,
        help="Force single 2.5D surface analysis even if volumetric 3D geometry is detected",
    )
    parser.add_argument(
        "--grid-mm",
        type=float,
        default=None,
        help="Grid pitch / downsample in mm (default: auto-detected from scan density, nominal 0.20)",
    )
    parser.add_argument("--short-cutoff-mm", type=float, default=1.0, help="Short cutoff lambda_s in mm (default: 1.0)")
    parser.add_argument("--long-cutoff-mm", type=float, default=25.0, help="Long cutoff lambda_c in mm (default: 25.0)")
    parser.add_argument(
        "--gaussian-mesh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce ISO 16610-61 Gaussian filtration (pass --no-gaussian-mesh to disable)",
    )
    parser.add_argument(
        "--edge-margin-mm",
        type=float,
        default=1.5,
        help="Edge margin buffer in mm to remove rounded fillets and parting lines (default: 1.5)",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=12,
        help="Maximum number of planar faces to extract in 3D mode (default: 12)",
    )
    parser.add_argument(
        "--disc-averaging",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="[Legacy] Use disc-averaged neighborhood variance for heatmap instead of standard point-centered semivariance",
    )
    parser.add_argument(
        "--detect-abnormalities",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable ASTM WK92969 §8.7 surface abnormality detection and removal",
    )
    parser.add_argument(
        "--abnormality-threshold",
        type=float,
        default=2.0,
        help="Abnormality detection threshold factor relative to global S_VR (default: 2.0 per ASTM §8.7)",
    )
    parser.add_argument(
        "--min-abnormality-area-mm2",
        type=float,
        default=2.0,
        help="Minimum connected abnormal area in mm² (default: 2.0 mm² per ASTM §8.7)",
    )
    parser.add_argument("--metrics-out", type=Path, help="Path to save metrics as JSON")
    parser.add_argument("--grid-out", type=Path, help="Path to save 2D roughness grid as NPZ")
    parser.add_argument("--heatmap-out", type=Path, help="Path to save 2D Svr heatmap as NPY or NPZ")
    args = parser.parse_args()

    cfg_grid = args.grid_mm if args.grid_mm is not None else 0.20
    config = RoughnessConfig(
        grid_mm=cfg_grid,
        short_cutoff_mm=args.short_cutoff_mm,
        long_cutoff_mm=args.long_cutoff_mm,
        gaussian_mesh=args.gaussian_mesh,
        disc_averaging=bool(args.disc_averaging),
        detect_abnormalities=bool(args.detect_abnormalities),
        abnormality_threshold=args.abnormality_threshold,
        min_abnormality_area_mm2=args.min_abnormality_area_mm2,
    )

    from .decomposition import is_planar_surface
    from .io import load_points

    points = load_points(args.input)

    is_3d = args.decompose_3d
    if not is_3d and not args.force_2d and not is_planar_surface(points):
        is_3d = True

    if is_3d:
        decomp_cfg = DecompositionConfig(
            pitch_mm=cfg_grid,
            short_cutoff_mm=args.short_cutoff_mm,
            default_long_cutoff_mm=args.long_cutoff_mm,
            edge_margin_mm=args.edge_margin_mm,
            max_faces=args.max_faces,
        )
        obj_result = analyze_object(points, config=config, decomp_config=decomp_cfg)
        print(obj_result.format_report())
        if args.metrics_out:
            args.metrics_out.write_text(json.dumps(obj_result.to_dict(), indent=2), encoding="utf-8")
        if args.grid_out:
            # Save grids from all detected patches into a single NPZ
            import numpy as np

            grids = {f"face_{p.patch_id}": p.roughness.grid for p in obj_result.patches if p.roughness.grid is not None}
            np.savez(args.grid_out, **grids)
        if args.heatmap_out:
            import numpy as np

            heatmaps = {
                f"face_{p.patch_id}": p.roughness.heatmap(disc_averaging=bool(args.disc_averaging))
                for p in obj_result.patches
                if p.roughness is not None
            }
            if args.heatmap_out.suffix == ".npz":
                np.savez(args.heatmap_out, **heatmaps)
            else:
                dominant = (
                    obj_result.dominant_patch.roughness.heatmap(disc_averaging=bool(args.disc_averaging))
                    if obj_result.dominant_patch and obj_result.dominant_patch.roughness
                    else None
                )
                if dominant is not None:
                    np.save(args.heatmap_out, dominant)
        return

    from dataclasses import replace
    from .algorithm import SparseScanError
    from .analyze import analyze_points

    try:
        result = analyze_points(points, config)
    except SparseScanError as exc:
        if exc.suggested_pitch and args.grid_mm is None:
            config = replace(config, grid_mm=exc.suggested_pitch)
            result = analyze_points(points, config)
        else:
            raise
    print(format_report(result))
    if args.metrics_out:
        result.save_metrics_json(args.metrics_out)
    if args.grid_out:
        result.save_grid_npz(args.grid_out)
    if args.heatmap_out:
        hmap = result.heatmap(disc_averaging=bool(args.disc_averaging))
        if args.heatmap_out.suffix == ".npz":
            import numpy as np

            np.savez(args.heatmap_out, heatmap=hmap, pitch_mm=result.grid_pitch_mm, origin=result.grid_origin_mm)
        else:
            import numpy as np

            np.save(args.heatmap_out, hmap)


if __name__ == "__main__":
    main()

