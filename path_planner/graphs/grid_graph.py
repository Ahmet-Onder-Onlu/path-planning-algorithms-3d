"""
3D grid-based graph construction
Creates nodes and connections on a regular grid
"""
import numpy as np


def build_grid(bounds, resolution=(20, 20, 5), obstacles=None):
    """
    Build a 3D grid graph within given bounds
    
    Args:
        bounds: [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
        resolution: (nx, ny, nz) number of grid points per dimension
        obstacles: Obstacles (unused currently; voxel collision can be added)
    
    Returns:
        samples: List of grid points
        adj: Adjacency dictionary
    """
    # Create linearly spaced points per dimension
    xs = np.linspace(bounds[0][0], bounds[0][1], resolution[0])
    ys = np.linspace(bounds[1][0], bounds[1][1], resolution[1])
    zs = np.linspace(bounds[2][0], bounds[2][1], resolution[2])

    # Create grid points and map indices
    samples = []
    index_map = {}
    idx = 0
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                samples.append((float(x), float(y), float(z)))
                index_map[(i, j, k)] = idx
                idx += 1

    # 6-connected neighborhood (von Neumann)
    # For simplicity, use 6 directions instead of full 26-connected
    adj = {i: [] for i in range(len(samples))}
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    
    for i in range(resolution[0]):
        for j in range(resolution[1]):
            for k in range(resolution[2]):
                u = index_map[(i, j, k)]
                # Check neighbors in each of 6 directions
                for di, dj, dk in directions:
                    ni, nj, nk = i + di, j + dj, k + dk
                    # Within bounds?
                    if (0 <= ni < resolution[0] and
                        0 <= nj < resolution[1] and
                        0 <= nk < resolution[2]):
                        v = index_map[(ni, nj, nk)]
                        adj[u].append(v)

    return samples, adj
