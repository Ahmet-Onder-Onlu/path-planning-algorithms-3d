"""
Probabilistic Roadmap (PRM) algorithm
Sampling free-space and building a graph in 3D with obstacle checks
"""
import numpy as np
import random


def point_in_obstacle(p, obstacles):
    """Robustly check whether a 3D point lies inside any cylinder obstacle.
    Obstacles are [ox, oy, oz0, radius, height]; returns True if inside.
    """
    p_arr = np.asarray(p, dtype=float).reshape(-1)
    if p_arr.shape[0] < 3:
        return False
    x, y, z = p_arr[:3]
    for obs in obstacles or []:
        try:
            obs_arr = np.asarray(
                obs if isinstance(obs, (list, tuple, np.ndarray)) else list(obs),
                dtype=float,
            ).reshape(-1)
        except Exception:
            continue
        if obs_arr.shape[0] < 5:
            continue
        ox, oy, oz0, radius, height = obs_arr[:5]
        if z >= oz0 and z <= oz0 + height:
            dx = x - ox
            dy = y - oy
            if (dx * dx + dy * dy) <= (radius * radius + 1e-9):
                return True
    return False


def segment_in_obstacle(a, b, obstacles):
    """Analytic segment-cylinder intersection test in 3D.
    Returns True if the segment intersects any vertical cylinder obstacle.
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
        try:
            obs_arr = np.asarray(
                obs if isinstance(obs, (list, tuple, np.ndarray)) else list(obs),
                dtype=float,
            ).reshape(-1)
        except Exception:
            continue
        if obs_arr.shape[0] < 5:
            continue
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

    - XY: around obstacle centers with Gaussian N(0, sigma^2), sigma = sigma_scale * radius
    - Z: around obstacle mid-height; clip to bounds
    - Reject samples inside obstacles; remaining are uniform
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
        ox, oy, oz0, radius, height = random.choice(obstacles)
        sigma_xy = max(1e-6, float(sigma_scale) * float(radius))
        z_center = oz0 + 0.5 * float(height)
        sigma_z = max(1.0, 0.35 * float(height))

        x = np.random.normal(loc=ox, scale=sigma_xy)
        y = np.random.normal(loc=oy, scale=sigma_xy)
        z = np.random.normal(loc=z_center, scale=sigma_z)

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

