"""ISRO DMSP-Aligned Agentic AI Disaster Assessment & Georeferencing Pipeline."""
from __future__ import annotations
import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

EARTH_RADIUS_M: float = 6378137.0


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float = 1420.0
    fy: float = 1420.0
    cx: float = 640.0
    cy: float = 360.0
    k1: float = -0.12
    k2: float = 0.03


@dataclass(frozen=True)
class UAVTelemetry:
    lat: float
    lon: float
    alt_m: float
    pitch_deg: float = -35.0
    yaw_deg: float = 15.0
    constellation: str = "NavIC+GPS"


def undistort_pixel(u: float, v: float, cam: CameraIntrinsics) -> Tuple[float, float]:
    """Apply Brown-Conrady radial lens distortion correction."""
    if cam.fx <= 0.0 or cam.fy <= 0.0:
        raise ValueError("Focal lengths must be positive.")
    x = (u - cam.cx) / cam.fx
    y = (v - cam.cy) / cam.fy
    r2 = x * x + y * y
    factor = 1.0 + cam.k1 * r2 + cam.k2 * (r2 * r2)
    return x * factor, y * factor


def pixel_to_wgs84(
    u: float, v: float, telemetry: UAVTelemetry, cam: CameraIntrinsics = CameraIntrinsics()
) -> Tuple[float, float]:
    """Project 2D UAV pixel coordinates onto WGS84 ground plane via 3D ray-tracing."""
    if not (-90.0 <= telemetry.lat <= 90.0 and -180.0 <= telemetry.lon <= 180.0):
        raise ValueError("Invalid WGS84 telemetry coordinates.")
    if telemetry.alt_m <= 0.0:
        raise ValueError("UAV altitude must be positive (> 0m).")

    xn, yn = undistort_pixel(u, v, cam)
    pitch = math.radians(telemetry.pitch_deg)
    yaw = math.radians(telemetry.yaw_deg)

    ray_down = max(0.15, -math.sin(pitch) + yn * math.cos(pitch))
    slant_range = telemetry.alt_m / ray_down
    forward_m = slant_range * math.cos(pitch)
    right_m = slant_range * xn

    east_m = forward_m * math.sin(yaw) + right_m * math.cos(yaw)
    north_m = forward_m * math.cos(yaw) - right_m * math.sin(yaw)

    d_lat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    d_lon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(telemetry.lat)))) * (180.0 / math.pi)
    return round(telemetry.lat + d_lat, 6), round(telemetry.lon + d_lon, 6)


def compute_sar_flood_mask(pre_db: np.ndarray, post_db: np.ndarray, threshold_db: float = -3.0) -> Dict[str, float]:
    """Compute multi-temporal Sentinel-1 SAR backscatter flood inundation metrics."""
    if pre_db.shape != post_db.shape or pre_db.size == 0:
        raise ValueError("Pre- and post-event SAR rasters must match in shape and be non-empty.")
    flooded_pixels = int(np.sum((post_db - pre_db) <= threshold_db))
    return {"flooded_pixels": flooded_pixels, "flooded_area_km2": round((flooded_pixels * 100.0) / 1e6, 4)}


def hash_safe_token(token: str) -> str:
    """Hash shelter Safe-Token with SHA-256 for zero-PII family verification."""
    cleaned = token.strip().upper()
    if len(cleaned) != 6 or not cleaned.isalnum():
        raise ValueError("Safe-Token must be a 6-character alphanumeric code.")
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate geodesic distance in meters for <50m SOS deduplication."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def validate_gcp_accuracy(predicted: List[Tuple[float, float]], ground_truth: List[Tuple[float, float]]) -> float:
    """Compute Mean Positional Error (MPE) in meters across Ground Control Points."""
    if len(predicted) != len(ground_truth) or not predicted:
        raise ValueError("GCP lists must be non-empty and of equal length.")
    errors = [haversine_meters(p[0], p[1], g[0], g[1]) for p, g in zip(predicted, ground_truth)]
    return round(float(np.mean(errors)), 2)
