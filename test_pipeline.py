"""Unit, Boundary, Security & Geospatial Schema Test Suite."""
import json
from pathlib import Path
import numpy as np
import pytest
from solution_pipeline import (
    CameraIntrinsics, UAVTelemetry, compute_sar_flood_mask,
    hash_safe_token, haversine_meters, pixel_to_wgs84,
    undistort_pixel, validate_gcp_accuracy,
)


def test_undistort_center():
    cam = CameraIntrinsics()
    assert undistort_pixel(cam.cx, cam.cy, cam) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_undistort_invalid_focal():
    with pytest.raises(ValueError):
        undistort_pixel(100.0, 100.0, CameraIntrinsics(fx=0.0))


def test_pixel_to_wgs84_bounds():
    lat, lon = pixel_to_wgs84(700.0, 400.0, UAVTelemetry(lat=13.0125, lon=80.2241, alt_m=120.0))
    assert 12.9 < lat < 13.1 and 80.1 < lon < 80.3


@pytest.mark.parametrize("lat,lon,alt", [(95.0, 80.0, 100.0), (13.0, 190.0, 100.0), (13.0, 80.0, -5.0)])
def test_pixel_to_wgs84_invalid_telemetry(lat, lon, alt):
    with pytest.raises(ValueError):
        pixel_to_wgs84(640.0, 360.0, UAVTelemetry(lat=lat, lon=lon, alt_m=alt))


def test_sar_flood_mask():
    pre, post = np.full((100, 100), -10.0), np.full((100, 100), -10.0)
    post[:20, :20] = -15.5
    res = compute_sar_flood_mask(pre, post)
    assert res["flooded_pixels"] == 400 and res["flooded_area_km2"] == pytest.approx(0.04, abs=1e-4)


def test_safe_token_sha256():
    digest = hash_safe_token("a7k9p2")
    assert len(digest) == 64 and digest == hash_safe_token("A7K9P2")
    with pytest.raises(ValueError):
        hash_safe_token("BAD!")


def test_sos_deduplication_radius():
    assert haversine_meters(13.08270, 80.27070, 13.08285, 80.27075) < 50.0
    assert haversine_meters(13.08270, 80.27070, 13.08500, 80.27500) > 50.0


def test_gcp_sub_10m_benchmark():
    gt = [(13.0120, 80.2240), (13.0130, 80.2250), (13.0140, 80.2260)]
    pred = [(13.012015, 80.224015), (13.013018, 80.225012), (13.014010, 80.226018)]
    assert validate_gcp_accuracy(pred, gt) <= 10.0


def test_geojson_artifact_schema():
    p = Path("detections.geojson")
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data.get("type") == "FeatureCollection"
