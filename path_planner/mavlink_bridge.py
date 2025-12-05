"""MAVLink bridge utilities for sending pipeline commands to ArduPilot SITL."""

from __future__ import annotations

import time
import math
from typing import Optional, Dict, Any

import numpy as np

try:
    from pymavlink import mavutil
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "pymavlink is required for MAVLinkBridge. Install it via pip install pymavlink"
    ) from exc

from path_planner.io.missionplanner import latlon_to_enu


def _wrap_angle_rad(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


class MavlinkBridge:
    """Minimal MAVLink helper for controlling ArduPilot in GUIDED mode."""

    def __init__(
        self,
        connection: str,
        origin_lat: float,
        origin_lon: float,
        origin_alt: float = 0.0,
        source_system: int = 250,
        source_component: int = 158,
    ) -> None:
        self.connection = connection
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)
        self.origin_alt = float(origin_alt)
        self.master = mavutil.mavlink_connection(
            connection,
            autoreconnect=True,
            source_system=source_system,
            source_component=source_component,
        )
        self._boot_time = time.time()
        self._state: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------
    def wait_heartbeat(self, timeout: float = 10.0) -> None:
        msg = self.master.wait_heartbeat(timeout=timeout)
        if msg is None:
            raise TimeoutError("No heartbeat from vehicle")

    def set_guided_mode(self) -> None:
        self.master.set_mode("GUIDED")

    def arm(self, wait: bool = True) -> None:
        self.master.arducopter_arm()
        if wait:
            self.master.motors_armed_wait()

    def disarm(self) -> None:
        self.master.arducopter_disarm()

    # ------------------------------------------------------------------
    # Telemetry/state helpers
    # ------------------------------------------------------------------
    def _handle_message(self, msg: Any) -> None:
        mtype = msg.get_type()
        if mtype == "GLOBAL_POSITION_INT":
            lat = msg.lat / 1e7
            lon = msg.lon / 1e7
            rel_alt = msg.relative_alt / 1000.0
            east, north = latlon_to_enu(self.origin_lat, self.origin_lon, lat, lon)
            up = rel_alt - self.origin_alt
            # Convert NED vel (cm/s) -> ENU (m/s)
            vn = msg.vx / 100.0
            ve = msg.vy / 100.0
            vd = msg.vz / 100.0
            vel = np.array([ve, vn, -vd], dtype=float)
            heading_ned = math.radians(msg.hdg / 100.0) if msg.hdg != 65535 else None
            if heading_ned is not None:
                heading_enu = _wrap_angle_rad(math.pi / 2.0 - heading_ned)
                self._state["heading"] = heading_enu
            self._state.update(
                {
                    "position": np.array([east, north, up], dtype=float),
                    "velocity": vel,
                    "timestamp": time.time(),
                }
            )
        elif mtype == "ATTITUDE":
            roll = float(msg.roll)
            yaw_ned = float(msg.yaw)
            heading_enu = _wrap_angle_rad(math.pi / 2.0 - yaw_ned)
            self._state.update({"roll": roll, "heading": heading_enu})

    def update_state(self, timeout: float = 0.5) -> Optional[Dict[str, Any]]:
        deadline = time.time() + float(timeout)
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            msg = self.master.recv_match(blocking=True, timeout=remaining)
            if msg is None:
                break
            self._handle_message(msg)
            if {"position", "velocity", "heading", "roll"}.issubset(self._state):
                break
        if not self._state:
            return None
        return dict(self._state)

    # ------------------------------------------------------------------
    # Command helpers
    # ------------------------------------------------------------------
    def send_velocity_heading(
        self,
        vel_enu: np.ndarray,
        heading_enu: Optional[float] = None,
        yaw_rate: float = 0.0,
    ) -> None:
        vel = np.asarray(vel_enu, dtype=float)
        # ENU -> NED
        vn = float(vel[1])
        ve = float(vel[0])
        vd = float(-vel[2])
        if heading_enu is None:
            heading_enu = math.atan2(float(vel[1]), float(vel[0] + 1e-9))
        yaw_ned = _wrap_angle_rad(math.pi / 2.0 - float(heading_enu))
        now_us = int((time.time() - self._boot_time) * 1e6)
        mask = (
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_FORCE_SET
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
        )
        self.master.mav.set_position_target_local_ned_send(
            now_us,
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            mask,
            0,
            0,
            0,
            vn,
            ve,
            vd,
            0,
            0,
            0,
            yaw_ned,
            yaw_rate,
        )


__all__ = ["MavlinkBridge"]

