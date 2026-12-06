"""Automated tests for production industrial deployed metrology pipeline."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from svr_roughness.deployed_metrology import (
    DeployedMetrologyConfig,
    analyze_deployed_scan,
    filter_boundary_normalized_bandpass,
)


def test_deployed_metrology_flat_coupon():
    """Verify flat coupon metrology gives exact zero Svr and >95% face coverage."""
    pitch_mm = 0.5
    u = np.arange(-25.0, 25.0 + pitch_mm, pitch_mm)
    xx, yy = np.meshgrid(u, u)
    pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=-1)

    res = analyze_deployed_scan(pts, config=DeployedMetrologyConfig(pitch_mm=0.5, support_guard_mm=0.6))
    assert res.num_faces == 1
    assert res.faces[0].coverage_pct >= 95.0
    assert res.area_weighted_svr_um < 0.05
    assert res.faces[0].face_type == "planar"


def test_deployed_metrology_rotational_invariance():
    """Verify metrology results are invariant to arbitrary SO(3) 3D spatial rotation."""
    pitch_mm = 0.5
    u = np.arange(-30.0, 30.0 + pitch_mm, pitch_mm)
    xx, yy = np.meshgrid(u, u)
    # Tilted plane with draft angle
    zz = 0.1 * xx - 0.05 * yy + 5.0
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)

    # Rotate by Roll 20, Pitch 35, Yaw 50
    rot = Rotation.from_euler("xyz", [20.0, 35.0, 50.0], degrees=True)
    pts_rot = rot.apply(pts)

    res1 = analyze_deployed_scan(pts, config=DeployedMetrologyConfig(pitch_mm=0.5, support_guard_mm=0.6))
    res2 = analyze_deployed_scan(pts_rot, config=DeployedMetrologyConfig(pitch_mm=0.5, support_guard_mm=0.6))

    assert res1.num_faces == res2.num_faces == 1
    assert abs(res1.faces[0].coverage_pct - res2.faces[0].coverage_pct) < 1.0
    assert abs(res1.area_weighted_svr_um - res2.area_weighted_svr_um) < 0.1


def test_deployed_metrology_curved_carrier():
    """Verify curved macro surface carrier elimination on R=35mm cylindrical shell."""
    pitch_mm = 0.5
    u = np.arange(-20.0, 20.0 + pitch_mm, pitch_mm)
    xx, yy = np.meshgrid(u, u)
    # Cylindrical shell R = 35 mm
    zz = 35.0 - np.sqrt(np.maximum(0.0, 35.0**2 - xx**2))
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)

    res = analyze_deployed_scan(pts, config=DeployedMetrologyConfig(pitch_mm=0.5, support_guard_mm=0.6))
    assert res.num_faces >= 1
    assert res.face_coverage_pct >= 90.0
    assert res.area_weighted_svr_um < 5.0  # Smooth macro form eliminated below 5 um


def test_deployed_metrology_shadow_holes_closure():
    """Verify morphological closure robustly retains coverage despite scanner shadow holes."""
    pitch_mm = 0.5
    u = np.arange(-25.0, 25.0 + pitch_mm, pitch_mm)
    xx, yy = np.meshgrid(u, u)
    pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=-1)

    # Carve 3 interior shadow holes of radius 2.5 mm
    keep = np.ones(len(pts), dtype=bool)
    for cx, cy in [(-10, -10), (10, 10), (0, 12)]:
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        keep &= d >= 2.5
    pts_holes = pts[keep]

    res = analyze_deployed_scan(pts_holes, config=DeployedMetrologyConfig(pitch_mm=0.5, support_guard_mm=0.6))
    assert res.num_faces == 1
    assert res.faces[0].coverage_pct >= 90.0
    assert res.area_weighted_svr_um < 0.05
    assert res.faces[0].pitch_mm == pytest.approx(0.5)
    assert np.isnan(res.faces[0].grid_z_mm).any()
    assert np.isnan(res.faces[0].elevation_grid_mm).any()
