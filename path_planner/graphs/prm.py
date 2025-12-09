"""
Probabilistic Roadmap (PRM) algorithm
Sampling free-space and building a graph in 3D with obstacle checks
"""
import numpy as np
import random

from path_planner.no_fly_zones.geometry import (
    is_polygon_obstacle,
    polygon_vertices,
    polygon_z_range,
    point_in_polygon_xy,
    segment_intersects_polygon_prism,
    obstacle_bounds,
)


def _is_cylinder(obs_arr):
    return obs_arr.shape[0] >= 5 and obs_arr.shape[0] != 6


def _is_box(obs_arr):
    return obs_arr.shape[0] >= 6


def point_in_obstacle(p, obstacles):
    """Robustly check whether a 3D point lies inside any obstacle.

    Supported obstacle formats:
    - Vertical cylinder: [ox, oy, oz0, radius, height]
    - Axis-aligned box: [xmin, ymin, zmin, xmax, ymax, zmax]
    """
    p_arr = np.asarray(p, dtype=float).reshape(-1)
    if p_arr.shape[0] < 3:
        return False
    x, y, z = p_arr[:3]
    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            try:
                verts = polygon_vertices(obs)
                zmin, zmax = polygon_z_range(obs)
            except ValueError:
                continue
            if z >= zmin - 1e-9 and z <= zmax + 1e-9 and point_in_polygon_xy((x, y), verts):
                return True
            continue
        try:
            obs_arr = np.asarray(
                obs if isinstance(obs, (list, tuple, np.ndarray)) else list(obs),
                dtype=float,
            ).reshape(-1)
        except Exception:
            continue
        if _is_cylinder(obs_arr):
            ox, oy, oz0, radius, height = obs_arr[:5]
            if z >= oz0 and z <= oz0 + height:
                dx = x - ox
                dy = y - oy
                if (dx * dx + dy * dy) <= (radius * radius + 1e-9):
                    return True
        elif _is_box(obs_arr):
            xmin, ymin, zmin, xmax, ymax, zmax = obs_arr[:6]
            # Normalize in case mins/maxes are swapped
            if xmin > xmax: xmin, xmax = xmax, xmin
            if ymin > ymax: ymin, ymax = ymax, ymin
            if zmin > zmax: zmin, zmax = zmax, zmin
            if (x >= xmin - 1e-9 and x <= xmax + 1e-9 and
                y >= ymin - 1e-9 and y <= ymax + 1e-9 and
                z >= zmin - 1e-9 and z <= zmax + 1e-9):
                return True
    return False


def _segment_hits_aabb(a, b, box):
    """Segment-AABB intersection using the slabs method.

    a, b: 3D endpoints
    box: [xmin, ymin, zmin, xmax, ymax, zmax]
    """
    a = np.asarray(a, dtype=float)[:3]
    b = np.asarray(b, dtype=float)[:3]
    try:
        box_arr = np.asarray(box, dtype=float).reshape(-1)
    except Exception:
        return False
    if box_arr.size < 6:
        return False
    xmin, ymin, zmin, xmax, ymax, zmax = [float(v) for v in box_arr[:6]]
    if xmin > xmax: xmin, xmax = xmax, xmin
    if ymin > ymax: ymin, ymax = ymax, ymin
    if zmin > zmax: zmin, zmax = zmax, zmin

    d = b - a
    tmin, tmax = 0.0, 1.0
    for i, (p, qmin, qmax) in enumerate(((a[0], xmin, xmax), (a[1], ymin, ymax), (a[2], zmin, zmax))):
        di = d[i]
        if abs(di) < 1e-12:
            # Parallel to slab; must be within bounds
            if p < qmin - 1e-12 or p > qmax + 1e-12:
                return False
        else:
            t1 = (qmin - p) / di
            t2 = (qmax - p) / di
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def segment_in_obstacle(a, b, obstacles):
    """Segment-obstacle intersection test in 3D.

    Supports vertical cylinders, axis-aligned boxes (AABBs), and polygonal prisms.
    Returns True if the segment intersects any obstacle.
    """
    if not obstacles:
        return False
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return True
    x1, y1, z1 = a[:3]
    x2, y2, z2 = b[:3]
    dx = x2 - x1
    dy = y2 - y1
    dz = z2 - z1
    A = dx * dx + dy * dy

    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            if segment_intersects_polygon_prism(a, b, obs):
                return True
            continue
        try:
            obs_arr = np.asarray(
                obs if isinstance(obs, (list, tuple, np.ndarray)) else list(obs),
                dtype=float,
            ).reshape(-1)
        except Exception:
            continue
        if _is_cylinder(obs_arr):
            ox, oy, oz0, radius, height = obs_arr[:5]
            r = float(radius)
            zmin = float(oz0)
            zmax = zmin + float(height)

            # Degenerate XY (vertical in XY)
            if A < 1e-12:
                d2 = (x1 - ox) ** 2 + (y1 - oy) ** 2
                if d2 <= r * r:
                    seg_zmin = min(z1, z2)
                    seg_zmax = max(z1, z2)
                    if not (seg_zmax < zmin or seg_zmin > zmax):
                        return True
                continue

            Bq = 2.0 * (dx * (x1 - ox) + dy * (y1 - oy))
            Cq = (x1 - ox) ** 2 + (y1 - oy) ** 2 - r * r
            disc = Bq * Bq - 4.0 * A * Cq
            if disc < 0.0:
                continue
            sqrt_disc = float(np.sqrt(max(disc, 0.0)))
            t1 = (-Bq - sqrt_disc) / (2.0 * A)
            t2 = (-Bq + sqrt_disc) / (2.0 * A)
            t_in = max(0.0, min(t1, t2))
            t_out = min(1.0, max(t1, t2))
            if t_in > t_out:
                continue
            z_in = z1 + dz * t_in
            z_out = z1 + dz * t_out
            seg_zmin = min(z_in, z_out)
            seg_zmax = max(z_in, z_out)
            if not (seg_zmax < zmin or seg_zmin > zmax):
                return True
        elif _is_box(obs_arr):
            if _segment_hits_aabb(a[:3], b[:3], obs_arr[:6]):
                return True
    return False


def sample_free(bounds, obstacles, n):
    """Uniform random sampling within bounds, rejecting obstacle points."""
    xmin, xmax = bounds[0]
    ymin, ymax = bounds[1]
    zmin, zmax = bounds[2]
    samples = []
    tries = 0
    while len(samples) < n and tries < n * 20:
        tries += 1
        x = np.random.uniform(xmin, xmax)
        y = np.random.uniform(ymin, ymax)
        z = np.random.uniform(zmin, zmax)
        if not point_in_obstacle((x, y, z), obstacles):
            samples.append((x, y, z))
    return samples


def sample_free_obstacle_biased(bounds, obstacles, n, bias_ratio=0.6, sigma_scale=2.0):
    """Obstacle-centered Gaussian-biased sampling in 3D.

    - Cylinder: XY around (ox,oy) with sigma = sigma_scale * radius; Z around mid-height
    - Box: XY around box center with sigma proportional to half max(width, depth); Z around mid-height
    - Samples clipped to bounds and rejected if inside obstacles; remainder uniform
    """
    if not obstacles or bias_ratio <= 0.0:
        return sample_free(bounds, obstacles, n)

    xmin, xmax = bounds[0]
    ymin, ymax = bounds[1]
    zmin, zmax = bounds[2]

    n_bias = int(round(n * min(max(bias_ratio, 0.0), 1.0)))
    n_uniform = max(0, n - n_bias)

    samples = []
    tries = 0
    max_tries = n_bias * 50 + 100
    while len(samples) < n_bias and tries < max_tries:
        tries += 1
        choice = random.choice(obstacles)
        if is_polygon_obstacle(choice):
            try:
                bxmin, bymin, bzmin, bxmax, bymax, bzmax = obstacle_bounds(choice)
            except ValueError:
                continue
            cx = 0.5 * (bxmin + bxmax)
            cy = 0.5 * (bymin + bymax)
            cz = 0.5 * (bzmin + bzmax)
            width = max(1e-6, bxmax - bxmin)
            depth = max(1e-6, bymax - bymin)
            height = max(1e-6, bzmax - bzmin)
            sigma_xy = max(1e-6, float(sigma_scale) * 0.5 * max(width, depth))
            sigma_z = max(1.0, 0.35 * float(height))
            x = np.random.normal(loc=cx, scale=sigma_xy)
            y = np.random.normal(loc=cy, scale=sigma_xy)
            z = np.random.normal(loc=cz, scale=sigma_z)
        else:
            arr = np.asarray(choice, dtype=float).reshape(-1)
            if _is_cylinder(arr):
                ox, oy, oz0, radius, height = arr[:5]
                sigma_xy = max(1e-6, float(sigma_scale) * float(radius))
                z_center = float(oz0) + 0.5 * float(height)
                sigma_z = max(1.0, 0.35 * float(height))
                x = np.random.normal(loc=ox, scale=sigma_xy)
                y = np.random.normal(loc=oy, scale=sigma_xy)
                z = np.random.normal(loc=z_center, scale=sigma_z)
            elif _is_box(arr):
                xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
                if xmin > xmax: xmin, xmax = xmax, xmin
                if ymin > ymax: ymin, ymax = ymax, ymin
                if zmin > zmax: zmin, zmax = zmax, zmin
                cx = 0.5 * (xmin + xmax)
                cy = 0.5 * (ymin + ymax)
                cz = 0.5 * (zmin + zmax)
                width = max(1e-6, xmax - xmin)
                depth = max(1e-6, ymax - ymin)
                height = max(1e-6, zmax - zmin)
                sigma_xy = max(1e-6, float(sigma_scale) * 0.5 * max(width, depth))
                z_center = cz
                sigma_z = max(1.0, 0.35 * float(height))
                x = np.random.normal(loc=cx, scale=sigma_xy)
                y = np.random.normal(loc=cy, scale=sigma_xy)
                z = np.random.normal(loc=z_center, scale=sigma_z)
            else:
                # Fallback uniform if unknown format
                x = np.random.uniform(xmin, xmax)
                y = np.random.uniform(ymin, ymax)
                z = np.random.uniform(zmin, zmax)

        x = float(np.clip(x, xmin, xmax))
        y = float(np.clip(y, ymin, ymax))
        z = float(np.clip(z, zmin, zmax))

        if not point_in_obstacle((x, y, z), obstacles):
            samples.append((x, y, z))

    if len(samples) < n_bias:
        add = n_bias - len(samples)
        samples.extend(sample_free(bounds, obstacles, add))

    if n_uniform > 0:
        samples.extend(sample_free(bounds, obstacles, n_uniform))

    return samples


def build_prm(samples, k=10, obstacles=None):
    """Build PRM adjacency list with obstacle-safe KNN connections."""
    N = len(samples)
    if N == 0:
        return {}
    pts = np.array(samples, dtype=float)
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    neighbors = {i: [] for i in range(N)}
    for i in range(N):
        idxs = np.argsort(dists[i])[1 : k + 1]
        for j in idxs:
            if not segment_in_obstacle(pts[i], pts[j], obstacles):
                neighbors[i].append(int(j))
    return neighbors

