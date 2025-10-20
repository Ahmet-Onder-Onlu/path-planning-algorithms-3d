"""
Probabilistic Roadmap (PRM) algorithm
Sampling free/obstacle space and building a graph in 3D environments
"""
import numpy as np
from path_planner.utils import euclid


def sample_free(bounds, obstacles, n):
    """
    Uniform random sampling within bounds
    
    Args:
        bounds: [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
        obstacles: List of obstacles
        n: Number of samples
    
    Returns:
        samples: List of sampled positions
    """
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

def sample_free_biased(bounds, obstacles, n, start, goal, corridor_width, corridor_height):
    """
    Corridor-biased sampling focused between start and goal
    Places most samples within the start-goal corridor
    
    Args:
        bounds: Bounds
        obstacles: List of obstacles  
        n: Number of samples
        start: Start position
        goal: Goal position
        corridor_width: Corridor width (m)
    
    Returns:
        samples: List of sampled positions
    """
    xmin, xmax = bounds[0]
    ymin, ymax = bounds[1]
    zmin, zmax = bounds[2]
    samples = []
    tries = 0
    start = np.array(start)
    goal = np.array(goal)
    sg_vec = goal[:2] - start[:2]
    sg_len = np.linalg.norm(sg_vec)
    sg_dir = sg_vec / (sg_len + 1e-9)

    while len(samples) < n and tries < n * 30:
        tries += 1
        x = np.random.uniform(xmin, xmax)
        y = np.random.uniform(ymin, ymax)
        z = np.random.uniform(zmin, zmax)

        # Başlangıç-hedef koridoruna mesafeyi kontrol et
        v = np.array([x - start[0], y - start[1]])
        proj_len = np.dot(v, sg_dir)
        dist_along = proj_len / (sg_len + 1e-9)
        
        # Koridor dışındaysa atla
        if dist_along < -0.2 or dist_along > 1.2:
            continue
            
        proj_point = start[:2] + proj_len * sg_dir
        lateral_dist = np.linalg.norm(v - proj_len * sg_dir)
        if lateral_dist > corridor_width:
            continue

        # Z ekseninde de koridor yüksekliği sınırı uygula (start-goal z bandı etrafında)
        # Start ve goal'ün ortalaması merkez alınır
        z_center = 0.5 * (start[2] + goal[2])
        if abs(z - z_center) > 0.5 * corridor_height:
            continue

        if not point_in_obstacle((x, y, z), obstacles):
            samples.append((x, y, z))
    return samples

def point_in_obstacle(p, obstacles):
    """
    Check whether a point lies within an obstacle
    Obstacles are modeled as cylinders
    
    Args:
        p: Point position (x,y,z)
        obstacles: List of obstacles [(ox,oy,oz0,radius,height), ...]
    
    Returns:
        bool: True if inside obstacle
    """
    x, y, z = p
    for (ox, oy, oz0, radius, height) in obstacles:
        # Z ekseni kontrolü
        if z >= oz0 and z <= oz0 + height:
            # XY düzleminde mesafe kontrolü
            d = ((x - ox)**2 + (y - oy)**2)**0.5
            if d <= radius:
                return True
    return False


def build_prm(samples, k=10, obstacles=None):
    """
    Build PRM adjacency list
    Connect each node to its k nearest neighbors (with obstacle checks)
    
    Args:
        samples: Sample positions
        k: Number of neighbors per node
        obstacles: List of obstacles
    
    Returns:
        neighbors: Adjacency list (dict)
    """
    N = len(samples)
    pts = np.array(samples)
    
    # Compute pairwise distances between all points
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    neighbors = {i: [] for i in range(N)}

    for i in range(N):
    # Find k+1 nearest neighbors (excluding itself)
        idxs = np.argsort(dists[i])[1:k+1]
        for j in idxs:
            # Check that the segment does not intersect obstacles
            if not segment_in_obstacle(pts[i], pts[j], obstacles):
                neighbors[i].append(int(j))
    return neighbors


def segment_in_obstacle(a, b, obstacles):
    """
    Check whether the line segment between two points intersects obstacles
    
    Args:
        a, b: Endpoints
        obstacles: List of obstacles
    
    Returns:
        bool: True if the segment intersects any obstacle
    """
    if not obstacles:
        return False
        
    a = np.array(a)
    b = np.array(b)
    # Subdivide the line segment and check each sample point
    L = max(int(np.linalg.norm(b - a) // 5), 5)
    for t in np.linspace(0, 1, L):
        p = a * (1 - t) + b * t
        if point_in_obstacle(p, obstacles):
            return True
    return False
