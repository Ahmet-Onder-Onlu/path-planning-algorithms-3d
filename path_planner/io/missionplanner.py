from __future__ import annotations

"""
Mission Planner/QGC waypoint export helpers (no ArduPilot dependency).

- path_to_geo_points: ENU (x=east, y=north, z=up) -> (lat, lon, alt)
- write_qgc_wpl: writes QGC WPL 110 text file Mission Planner can load
"""

import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

EARTH_RADIUS_M = 6378137.0


def _enu_to_latlon(origin_lat: float, origin_lon: float, east_m: float, north_m: float) -> Tuple[float, float]:
    dlat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    dlon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(origin_lat)))) * (180.0 / math.pi)
    return origin_lat + dlat, origin_lon + dlon


def latlon_to_enu(origin_lat: float, origin_lon: float, lat: float, lon: float) -> Tuple[float, float]:
    """
    Convert geodetic latitude/longitude to local ENU east/north meters.

    Args:
        origin_lat/origin_lon: Local tangent origin (deg).
        lat/lon: Target coordinate (deg).

    Returns:
        (east_m, north_m)
    """
    dlat_rad = math.radians(lat - origin_lat)
    dlon_rad = math.radians(lon - origin_lon)
    north = dlat_rad * EARTH_RADIUS_M
    east = dlon_rad * EARTH_RADIUS_M * math.cos(math.radians(origin_lat))
    return east, north


def _normalize_path(path: Iterable[Sequence[float]]) -> List[Tuple[float, float, float]]:
    arr = np.asarray(path, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("Path must be (N,3)+ array-like")
    return [(float(x), float(y), float(z)) for x, y, z, *_ in arr]


def path_to_geo_points(path: Iterable[Sequence[float]], origin_lat: float, origin_lon: float, origin_alt: float) -> List[Tuple[float, float, float]]:
    pts = _normalize_path(path)
    geo_pts: List[Tuple[float, float, float]] = []
    for east, north, up in pts:
        lat, lon = _enu_to_latlon(origin_lat, origin_lon, east, north)
        geo_pts.append((lat, lon, origin_alt + up))
    return geo_pts


def write_qgc_wpl(
    geo_points: List[Tuple[float, float, float]],
    out_path: Path,
    start_yaw_deg: float | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heading = 0.0 if start_yaw_deg is None else float(start_yaw_deg)
    lines = ["QGC WPL 110"]
    for idx, (lat, lon, alt) in enumerate(geo_points):
        cmd = 22 if idx == 0 else 16  # MAV_CMD_NAV_TAKEOFF / MAV_CMD_NAV_WAYPOINT
        current = 1 if idx == 0 else 0
        # frame=3: global relative alt; autocontinue=1
        lines.append(
            f"{idx}\t{current}\t3\t{cmd}\t0\t0\t0\t{heading:.2f}\t{lat:.7f}\t{lon:.7f}\t{alt:.2f}\t1"
        )
    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    return out_path

