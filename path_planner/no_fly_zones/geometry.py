from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np


def is_polygon_obstacle(obstacle) -> bool:
    return isinstance(obstacle, dict) and obstacle.get("type") == "polygon" and obstacle.get("vertices")


def polygon_vertices(obstacle) -> np.ndarray:
    verts = np.asarray(obstacle.get("vertices"), dtype=float)
    if verts.ndim != 2 or verts.shape[1] < 2 or len(verts) < 3:
        raise ValueError("Polygon obstacle requires >=3 vertices with XY components")
    return verts[:, :2]


def polygon_z_range(obstacle) -> Tuple[float, float]:
    z_min = float(obstacle.get("z_min", 0.0))
    z_max = float(obstacle.get("z_max", z_min))
    if z_min > z_max:
        z_min, z_max = z_max, z_min
    return z_min, z_max


def obstacle_bounds(obstacle) -> Tuple[float, float, float, float, float, float]:
    if is_polygon_obstacle(obstacle):
        verts = polygon_vertices(obstacle)
        z_min, z_max = polygon_z_range(obstacle)
        xmin = float(np.min(verts[:, 0]))
        xmax = float(np.max(verts[:, 0]))
        ymin = float(np.min(verts[:, 1]))
        ymax = float(np.max(verts[:, 1]))
        return xmin, ymin, z_min, xmax, ymax, z_max

    arr = np.asarray(obstacle, dtype=float).reshape(-1)
    if arr.size >= 5 and arr.size != 6:
        # Cylinder: [ox, oy, oz0, radius, height]
        ox, oy, oz0, radius, height = arr[:5]
        xmin = ox - radius
        xmax = ox + radius
        ymin = oy - radius
        ymax = oy + radius
        return xmin, ymin, oz0, xmax, ymax, oz0 + height
    if arr.size >= 6:
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if zmin > zmax:
            zmin, zmax = zmax, zmin
        return xmin, ymin, zmin, xmax, ymax, zmax
    raise ValueError("Unsupported obstacle format")


def obstacle_center(obstacle) -> np.ndarray:
    if is_polygon_obstacle(obstacle):
        verts = polygon_vertices(obstacle)
        z_min, z_max = polygon_z_range(obstacle)
        center_xy = np.mean(verts, axis=0)
        z = 0.5 * (z_min + z_max)
        return np.array([center_xy[0], center_xy[1], z], dtype=float)
    arr = np.asarray(obstacle, dtype=float).reshape(-1)
    if arr.size >= 5 and arr.size != 6:
        ox, oy, oz0, radius, height = arr[:5]
        return np.array([ox, oy, oz0 + 0.5 * height], dtype=float)
    if arr.size >= 6:
        xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(arr[:6])
        return np.array(
            [
                0.5 * (xmin + xmax),
                0.5 * (ymin + ymax),
                0.5 * (zmin + zmax),
            ]
        )
    raise ValueError("Unsupported obstacle format")


def point_in_polygon_xy(point: Sequence[float], vertices: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(vertices)
    if n < 3:
        return False
    x0, y0 = vertices.T
    j = n - 1
    for i in range(n):
        xi, yi = x0[i], y0[i]
        xj, yj = x0[j], y0[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def _segment_intersection(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    return (ccw(a, c, d) != ccw(b, c, d)) and (ccw(a, b, c) != ccw(a, b, d))


def segment_intersects_polygon_xy(a_xy: Sequence[float], b_xy: Sequence[float], vertices: np.ndarray) -> bool:
    a_xy = np.asarray(a_xy, dtype=float)[:2]
    b_xy = np.asarray(b_xy, dtype=float)[:2]
    if point_in_polygon_xy(a_xy, vertices) or point_in_polygon_xy(b_xy, vertices):
        return True
    n = len(vertices)
    if n < 3:
        return False
    for i in range(n):
        p1 = vertices[i]
        p2 = vertices[(i + 1) % n]
        if _segment_intersection(a_xy, b_xy, p1, p2):
            return True
    return False


def segment_intersects_polygon_prism(a: Sequence[float], b: Sequence[float], obstacle) -> bool:
    if not is_polygon_obstacle(obstacle):
        return False
    verts = polygon_vertices(obstacle)
    z_min, z_max = polygon_z_range(obstacle)
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return False
    seg_zmin = min(a[2], b[2])
    seg_zmax = max(a[2], b[2])
    if seg_zmax < z_min - 1e-9 or seg_zmin > z_max + 1e-9:
        return False
    return segment_intersects_polygon_xy(a[:2], b[:2], verts)


__all__ = [
    "is_polygon_obstacle",
    "polygon_vertices",
    "polygon_z_range",
    "obstacle_bounds",
    "obstacle_center",
    "point_in_polygon_xy",
    "segment_intersects_polygon_xy",
    "segment_intersects_polygon_prism",
]
