"""
Local planning coordination helpers.

Implements the corridor/target/latency mechanisms described in the design
notes: the global path is treated as a Safe Flight Corridor (SFC), the local
planner receives lookahead targets extracted from this global guide, and the
execution stack optionally compensates for planning latency via basic
path-following and predictive control heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _point_to_box_distance(pt: np.ndarray, box: Sequence[float]) -> float:
    """Distance from point to axis-aligned box."""
    xmin, ymin, zmin, xmax, ymax, zmax = [float(v) for v in box]
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if zmin > zmax:
        zmin, zmax = zmax, zmin
    clamped = np.array([
        min(max(pt[0], xmin), xmax),
        min(max(pt[1], ymin), ymax),
        min(max(pt[2], zmin), zmax),
    ], dtype=float)
    return float(np.linalg.norm(pt - clamped))


def _point_to_cylinder_distance(pt: np.ndarray, cyl: Sequence[float]) -> float:
    """Approximate distance from point to upright cylinder."""
    ox, oy, oz0, radius, height = [float(v) for v in cyl[:5]]
    top = oz0 + height
    pz = min(max(pt[2], oz0), top)
    horiz = np.array([pt[0] - ox, pt[1] - oy])
    dxy = float(np.linalg.norm(horiz))
    if dxy < 1e-9:
        dxy = 1e-9
    return float(math.sqrt(max(dxy - radius, 0.0)**2 + (pt[2] - pz)**2))


def _distance_to_obstacles(pt: np.ndarray, obstacles) -> float:
    """Return conservative clearance to the nearest known obstacle."""
    best = float("inf")
    for obs in obstacles or []:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            best = min(best, _point_to_box_distance(pt, arr[:6]))
        elif arr.size >= 5:
            best = min(best, _point_to_cylinder_distance(pt, arr[:5]))
    return best


def _ensure_array(path) -> Optional[np.ndarray]:
    if path is None:
        return None
    arr = np.asarray(path, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < 2:
        return None
    return arr


class SafeFlightCorridor:
    """Bubble/SFC corridor built around the reference path."""

    def __init__(self,
                 centers: np.ndarray,
                 obstacles,
                 base_radius: float,
                 margin: float,
                 min_radius: float,
                 mode: str = "bubble",
                 bezier_segments: int = 3):
        self.centers = np.asarray(centers, dtype=float)
        self.mode = (mode or "bubble").lower()
        self.base_radius = max(1.0, float(base_radius))
        self.margin = max(0.0, float(margin))
        self.min_radius = max(1.0, float(min_radius))
        self.obstacles = obstacles or []
        self.radii = self._compute_radii()
        self._bezier_segments = max(1, int(bezier_segments))
        self._bezier_ctrl = self._build_bezier_segments()

    def _compute_radii(self) -> np.ndarray:
        radii = []
        for pt in self.centers:
            clearance = _distance_to_obstacles(pt, self.obstacles)
            if not math.isfinite(clearance):
                clearance = self.base_radius
            r = min(self.base_radius, clearance - self.margin)
            radii.append(max(self.min_radius, r))
        return np.asarray(radii, dtype=float)

    def project_point(self, pt: np.ndarray) -> np.ndarray:
        if self.centers.size == 0:
            return np.asarray(pt, dtype=float)
        pts = self.centers
        dists = np.linalg.norm(pts - pt, axis=1)
        idx = int(np.argmin(dists))
        center = pts[idx]
        rad = float(self.radii[idx])
        diff = pt - center
        dist = float(np.linalg.norm(diff))
        if dist <= rad or dist < 1e-6:
            return np.asarray(pt, dtype=float)
        return center + (diff / dist) * (rad * 0.98)

    def constrain_path(self, path: Sequence[Sequence[float]]) -> List[Tuple[float, float, float]]:
        coerced = []
        for pt in path or []:
            arr = np.asarray(pt, dtype=float)
            coerced.append(tuple(self.project_point(arr)))
        return coerced

    def to_payload(self) -> Dict[str, List]:
        """Dictionary for dumping into params/logs."""
        payload = {
            "centers": self.centers.tolist(),
            "radii": self.radii.tolist(),
            "mode": self.mode,
        }
        if self._bezier_ctrl:
            payload["bezier_segments"] = [seg.tolist() for seg in self._bezier_ctrl]
        return payload

    def _build_bezier_segments(self) -> List[np.ndarray]:
        if len(self.centers) < 2:
            return []
        segments = []
        pts = self.centers
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p3 = pts[i + 1]
            direction = p3 - p0
            seg_len = np.linalg.norm(direction)
            if seg_len < 1e-6:
                continue
            direction = direction / seg_len
            ctrl_dist = seg_len / max(1, self._bezier_segments)
            p1 = p0 + direction * ctrl_dist
            p2 = p3 - direction * ctrl_dist
            segments.append(np.vstack([p0, p1, p2, p3]))
        return segments


class LocalTargetSelector:
    """Lookahead target logic along the reference path."""

    def __init__(self, cfg: dict, reference_path: Optional[np.ndarray]):
        self.enabled = bool(cfg.get("local_target_enable"))
        self.lookahead = float(cfg.get("local_target_lookahead") or 1500.0)
        self.spacing = float(cfg.get("local_target_spacing") or self.lookahead)
        self.multi = max(1, int(cfg.get("local_target_multi_step") or 1))
        self.reference_path = None
        self.arc_lengths = None
        self.update_path(reference_path)
        self.goal = tuple(cfg.get("goal") or (0.0, 0.0, 0.0))

    def update_path(self, path: Optional[np.ndarray]):
        arr = _ensure_array(path)
        self.reference_path = arr
        if arr is None:
            self.arc_lengths = None
            return
        segs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        self.arc_lengths = np.concatenate([[0.0], np.cumsum(segs)])

    def _closest_index(self, pos: np.ndarray) -> int:
        if self.reference_path is None:
            return 0
        d = np.linalg.norm(self.reference_path - pos, axis=1)
        return int(np.argmin(d))

    def _point_ahead(self, start_idx: int, distance: float) -> np.ndarray:
        if self.reference_path is None or self.arc_lengths is None:
            return np.asarray(self.goal, dtype=float)
        target_s = self.arc_lengths[start_idx] + max(0.0, distance)
        if target_s >= self.arc_lengths[-1]:
            return self.reference_path[-1]
        for i in range(start_idx, len(self.arc_lengths) - 1):
            s0 = self.arc_lengths[i]
            s1 = self.arc_lengths[i + 1]
            if target_s <= s1 + 1e-9:
                ratio = (target_s - s0) / max(1e-9, s1 - s0)
                return self.reference_path[i] + ratio * (self.reference_path[i + 1] - self.reference_path[i])
        return self.reference_path[-1]

    def choose_target(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if not self.enabled or self.reference_path is None:
            return tuple(self.goal)
        idx = self._closest_index(np.asarray(pos, dtype=float))
        target = self._point_ahead(idx, self.lookahead)
        return tuple(target)

    def build_subtargets(self, pos: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
        if not self.enabled or self.reference_path is None:
            return [self.goal]
        idx = self._closest_index(np.asarray(pos, dtype=float))
        targets = []
        dist = self.lookahead
        for _ in range(self.multi):
            targets.append(tuple(self._point_ahead(idx, dist)))
            dist += self.spacing
        return targets


@dataclass
class LatencyDirective:
    mode: str
    target: Tuple[float, float, float]
    cross_track_error: float


class LatencyManager:
    """Predictive + path-following compensation."""

    def __init__(self, cfg: dict):
        self.mode = (cfg.get("latency_path_following_mode") or "off").lower()
        self.gain = float(cfg.get("latency_path_following_gain") or 0.4)
        self.lookahead = float(cfg.get("local_target_lookahead") or 1200.0)
        self.predictive_enable = bool(cfg.get("latency_predictive_enable"))
        self.predict_delay = max(0.0, float(cfg.get("latency_predict_delay") or 0.0))
        self.predict_horizon = max(self.predict_delay, float(cfg.get("latency_predict_horizon") or self.predict_delay or 0.0))

    def predict_position(self,
                         pos: Tuple[float, float, float],
                         yaw_deg: float,
                         speed: float) -> Tuple[float, float, float]:
        if not self.predictive_enable or self.predict_delay <= 1e-6:
            return tuple(pos)
        yaw = math.radians(float(yaw_deg))
        dist = max(0.0, speed) * self.predict_delay
        offset = np.array([math.cos(yaw) * dist, math.sin(yaw) * dist, 0.0], dtype=float)
        predicted = np.asarray(pos, dtype=float) + offset
        return tuple(predicted)

    def inject_path_following(self,
                              start: Tuple[float, float, float],
                              path: Sequence[Sequence[float]],
                              reference: Optional[np.ndarray]) -> Tuple[Optional[List[Tuple[float, float, float]]], Optional[LatencyDirective]]:
        if self.mode in ("off", "", None) or path is None or len(path) < 2:
            return list(path) if path else None, None

        arr = np.asarray(path, dtype=float)
        arr[0] = np.asarray(start, dtype=float)

        if len(arr) < 2:
            return [tuple(arr[0])], None

        target_dir = arr[1] - arr[0]
        if np.linalg.norm(target_dir) < 1e-6:
            # fall back to next waypoint if needed
            for i in range(2, len(arr)):
                target_dir = arr[i] - arr[0]
                if np.linalg.norm(target_dir) > 1e-6:
                    break
        if np.linalg.norm(target_dir) < 1e-6:
            target_dir = np.array([1.0, 0.0, 0.0], dtype=float)
        target_dir = target_dir / np.linalg.norm(target_dir)

        cross_vec = np.zeros(3)
        if reference is not None and len(reference) >= 1:
            ref = np.asarray(reference, dtype=float)
            dists = np.linalg.norm(ref - arr[0], axis=1)
            idx = int(np.argmin(dists))
            cross_vec = ref[idx] - arr[0]

        mode = self.mode
        lookahead = self.lookahead
        if mode in ("vfg", "vectorfield", "vector", "vf"):
            correction = self.gain * cross_vec
            carrot = arr[0] + correction + target_dir * lookahead
        elif mode in ("l1", "l1guidance"):
            carrot = arr[0] + target_dir * lookahead
        elif mode in ("carrot", "carrotchase", "carrot-chasing"):
            carrot = arr[0] + target_dir * lookahead * (1.0 + self.gain * 0.2)
        else:
            return [tuple(pt) for pt in arr], None

        arr[1] = carrot
        directive = LatencyDirective(
            mode=mode,
            target=tuple(carrot.tolist()),
            cross_track_error=float(np.linalg.norm(cross_vec[:2])),
        )
        coerced = [tuple(pt.tolist()) for pt in arr]
        return coerced, directive


class LocalPlannerContext:
    """Facade that ties together corridor, targets, and latency handling."""

    def __init__(self,
                 reference_path,
                 cfg: dict,
                 static_obstacles):
        self.cfg = cfg
        self.goal = tuple(cfg.get("goal") or (0.0, 0.0, 0.0))
        self.static_obstacles = list(static_obstacles or [])
        self.dynamic_obstacles: List = []
        self.reference_path = _ensure_array(reference_path)
        self.safe_corridor: Optional[SafeFlightCorridor] = None
        self.target_selector = LocalTargetSelector(cfg, self.reference_path)
        self.latency = LatencyManager(cfg)
        self.corridor_enabled = bool(cfg.get("local_corridor_enable"))
        self.corridor_mode = cfg.get("local_corridor_mode") or "bubble"
        self.corridor_radius = float(cfg.get("local_corridor_radius") or max(cfg.get("r_min") or 100.0, 100.0))
        self.corridor_margin = float(cfg.get("local_corridor_margin") or 200.0)
        self.corridor_min_radius = float(cfg.get("local_corridor_min_radius") or 100.0)
        self.corridor_bezier_segments = int(cfg.get("local_corridor_bezier_segments") or 3)
        self._last_directive: Optional[LatencyDirective] = None
        self._rebuild_corridor()

    def has_reference(self) -> bool:
        return self.reference_path is not None

    def _combined_obstacles(self):
        return list(self.static_obstacles) + list(self.dynamic_obstacles)

    def _rebuild_corridor(self):
        if not self.corridor_enabled or self.reference_path is None:
            self.safe_corridor = None
            return
        self.safe_corridor = SafeFlightCorridor(
            self.reference_path,
            self._combined_obstacles(),
            base_radius=self.corridor_radius,
            margin=self.corridor_margin,
            min_radius=self.corridor_min_radius,
            mode=self.corridor_mode,
            bezier_segments=self.corridor_bezier_segments,
        )

    def update_global_path(self, path):
        self.reference_path = _ensure_array(path)
        self.target_selector.update_path(self.reference_path)
        self._rebuild_corridor()

    def update_obstacles(self, active_obstacles):
        self.dynamic_obstacles = list(active_obstacles or [])
        self._rebuild_corridor()

    def prepare_start_state(self,
                            cur_pos: Tuple[float, float, float],
                            cur_yaw_deg: float,
                            speed: float) -> Tuple[float, float, float]:
        start = np.asarray(cur_pos, dtype=float)
        start = np.asarray(self.latency.predict_position(tuple(start), cur_yaw_deg, speed), dtype=float)
        if self.safe_corridor is not None:
            start = self.safe_corridor.project_point(start)
        return tuple(start.tolist())

    def choose_local_target(self, start_pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return self.target_selector.choose_target(start_pos)

    def subtargets(self, start_pos: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
        return self.target_selector.build_subtargets(start_pos)

    def corridor_payload(self) -> Optional[Dict[str, List]]:
        if self.safe_corridor is None:
            return None
        return self.safe_corridor.to_payload()

    def post_process_local_path(self,
                                start_pos: Tuple[float, float, float],
                                path: Optional[List[Tuple[float, float, float]]]) -> Tuple[Optional[List[Tuple[float, float, float]]], Optional[LatencyDirective]]:
        if path is None:
            return None, None
        coerced = path
        if self.safe_corridor is not None:
            coerced = self.safe_corridor.constrain_path(path)
        coerced, directive = self.latency.inject_path_following(start_pos, coerced, self.reference_path)
        self._last_directive = directive
        return coerced, directive

    def last_directive(self) -> Optional[LatencyDirective]:
        return self._last_directive

