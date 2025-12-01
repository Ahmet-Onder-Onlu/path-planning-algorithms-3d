"""
ArduPilot integration bridge.

Converts planner ENU coordinates (x=East, y=North, z=Up) to GPS, writes a
QGC WPL 110 mission file, and optionally uploads it to SITL over MAVLink.
"""
from __future__ import annotations

import math
import re
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

EARTH_RADIUS_M = 6378137.0
DEFAULT_ORIGIN = (47.397742, 8.545594, 488.0)  # ETH Zurich SITL default


def _enu_to_latlon(
    origin_lat: float, origin_lon: float, east_m: float, north_m: float
) -> Tuple[float, float]:
    """Basic local ENU -> GPS conversion (good enough for small areas)."""
    dlat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    dlon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(origin_lat)))) * (
        180.0 / math.pi
    )
    return origin_lat + dlat, origin_lon + dlon


def _normalize_path(path: Iterable[Sequence[float]]) -> List[Tuple[float, float, float]]:
    arr = np.asarray(path, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("Path must be (N,3)+ array-like")
    return [(float(x), float(y), float(z)) for x, y, z, *_ in arr]


def path_to_geo_points(
    path: Iterable[Sequence[float]],
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
) -> List[Tuple[float, float, float]]:
    """Convert ENU (x=East, y=North, z=Up) to (lat, lon, alt)."""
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
    mirror_paths: List[Path] | None = None,
) -> Path:
    """Write a QGC WPL 110 mission file (Mission Planner compatible)."""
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
    for mirror in mirror_paths or []:
        mirror_path = Path(mirror)
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        mirror_path.write_text(text, encoding="utf-8")
    return out_path


def _build_mission_items(geo_points, master, start_yaw_deg=None):
    from pymavlink import mavutil

    heading = 0.0 if start_yaw_deg is None else float(start_yaw_deg)
    items = []
    for idx, (lat, lon, alt) in enumerate(geo_points):
        cmd = (
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
            if idx == 0
            else mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
        )
        items.append(
            mavutil.mavlink.MAVLink_mission_item_int_message(
                master.target_system,
                master.target_component,
                idx,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                cmd,
                1 if idx == 0 else 0,
                1,
                0,
                0,
                0,
                heading,
                int(lat * 1e7),
                int(lon * 1e7),
                float(alt),
            )
        )
    return items


def upload_to_sitl(
    geo_points: List[Tuple[float, float, float]],
    endpoint: str = "udp:127.0.0.1:14550",
    start_yaw_deg: float | None = None,
    timeout: float = 10.0,
):
    """Upload mission via MAVLink. Requires pymavlink."""
    from pymavlink import mavutil

    master = mavutil.mavlink_connection(endpoint, autoreconnect=True)
    hb = master.wait_heartbeat(timeout=timeout)
    if hb is None:
        raise RuntimeError(f"Heartbeat not received ({endpoint})")
    items = _build_mission_items(geo_points, master, start_yaw_deg=start_yaw_deg)
    master.mav.mission_clear_all_send(master.target_system, master.target_component)
    master.mav.mission_count_send(
        master.target_system, master.target_component, len(items)
    )
    for _ in items:
        req = master.recv_match(
            type=["MISSION_REQUEST_INT", "MISSION_REQUEST"], timeout=timeout
        )
        if req is None:
            raise RuntimeError("MISSION_REQUEST timeout")
        seq = int(getattr(req, "seq", 0))
        if seq < 0 or seq >= len(items):
            seq = 0
        master.mav.send(items[seq])
    ack = master.recv_match(type=["MISSION_ACK", "MISSION_ACK_INT"], timeout=timeout)
    if ack is None:
        raise RuntimeError("MISSION_ACK not received")
    ack_type = getattr(ack, "type", mavutil.mavlink.MAV_MISSION_ACCEPTED)
    if ack_type != mavutil.mavlink.MAV_MISSION_ACCEPTED:
        raise RuntimeError(f"Mission upload rejected: ack_type={ack_type}")
    return True


def export_path_for_ardupilot(
    path: Iterable[Sequence[float]],
    cfg: dict,
    algo_label: str = "Path",
) -> dict:
    """
    Convert planned path for ArduPilot and write artifacts.

    Returns:
      - geo_points: list of (lat,lon,alt)
      - mission_path: path to WPL file
      - json_path: path to stored raw/geo points
      - upload_status / upload_error: optional MAVLink upload result
    """
    origin_lat = float(cfg.get("ardupilot_origin_lat", DEFAULT_ORIGIN[0]))
    origin_lon = float(cfg.get("ardupilot_origin_lon", DEFAULT_ORIGIN[1]))
    origin_alt = float(cfg.get("ardupilot_origin_alt", DEFAULT_ORIGIN[2]))
    out_dir = Path(cfg.get("ardupilot_output_dir", "sim/ardupilot/output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    geo_pts = path_to_geo_points(path, origin_lat, origin_lon, origin_alt)

    def _slug(name: str) -> str:
        # Mission Planner prefers concise ASCII file names.
        raw = (name or "").strip().lower()
        raw = raw.replace("*", "star").replace("+", "plus")
        raw = raw.replace(" ", "_").replace("-", "_").replace("/", "_")
        raw = re.sub(r"[^a-z0-9_]+", "_", raw)
        raw = re.sub(r"_+", "_", raw).strip("_")
        return raw or "path"

    base = _slug(algo_label)
    mission_file = out_dir / f"{base}_qgc.waypoints"
    alias_file = None
    mirror_targets = None
    if cfg.get("ardupilot_write_alias"):
        alias_file = out_dir / f"{base}.waypoint"
        mirror_targets = [alias_file]
    write_qgc_wpl(
        geo_pts,
        mission_file,
        start_yaw_deg=cfg.get("start_yaw_deg"),
        mirror_paths=mirror_targets,
    )

    json_path = out_dir / f"{base}_path.json"
    npy_path = out_dir / f"{base}_path.npy"
    payload = {
        "algorithm": algo_label,
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "origin_alt": origin_alt,
        "points_enu": _normalize_path(path),
        "points_geodetic": geo_pts,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.save(npy_path, np.asarray(_normalize_path(path), dtype=float))

    meta = {
        "mission_path": str(mission_file),
        "mission_alias_path": str(alias_file) if alias_file else None,
        "json_path": str(json_path),
        "npy_path": str(npy_path),
        "geo_points": geo_pts,
    }

    if cfg.get("ardupilot_upload"):
        endpoint = cfg.get("ardupilot_endpoint") or "udp:127.0.0.1:14550"
        try:
            upload_to_sitl(
                geo_pts, endpoint=endpoint, start_yaw_deg=cfg.get("start_yaw_deg")
            )
            meta["upload_status"] = f"Uploaded -> {endpoint}"
        except ModuleNotFoundError:
            meta["upload_error"] = (
                "pymavlink not installed. Install via"
                " sim/ardupilot/requirements-sitl.txt."
            )
        except Exception as exc:  # pragma: no cover - error reporting helper
            meta["upload_error"] = str(exc)
    return meta
