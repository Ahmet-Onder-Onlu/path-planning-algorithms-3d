"""
3D visualization utilities
Visualize path planning results using matplotlib
"""
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from matplotlib.animation import FuncAnimation
from typing import List, Tuple, Optional

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius
)


def plot_3d_scene(bounds, obstacles, samples, raw_path, smooth_path, start, goal, show_plot=False, params=None, graph_type="PRM", astar_path=None, theta_path=None, lazy_theta_path=None, theta_smooth_path=None, lazy_theta_smooth_path=None, dijkstra_path=None, dijkstra_smooth_path=None):
    """
    Visualize the 3D scene: samples, paths, start/goal
    
    Args:
        bounds: Area bounds
        obstacles: List of obstacles
        samples: PRM samples
        raw_path: Raw path
        smooth_path: Smoothed path  
        start: Start position
        goal: Goal position
        show_plot: Show on screen (True) or save to file (False)
        params: Parameters dict (to display)
        graph_type: Graph type (PRM, Octree, Grid, etc.)
        astar_path: Points selected by the A* algorithm
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Show PRM samples
    if samples:
        pts = np.array(samples)
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], 
                      s=6, alpha=0.3, color='red', label='PRM samples')

    # NOTE: We do NOT scatter raw_path points here to avoid confusion
    # with algorithm-selected nodes. Raw path is visualized as an orange
    # line below, while A*/Theta*/LazyTheta* selected nodes are shown as
    # black markers in their dedicated sections.

    # Show points selected by A* (in dark color)
    if astar_path:
        astar_pts = np.array(astar_path)
        if astar_pts.size:
            ax.scatter(astar_pts[:, 0], astar_pts[:, 1], astar_pts[:, 2], 
                      s=25, alpha=0.9, color='black', label='A* selected points', 
                      edgecolors='darkgray', linewidth=0.5, marker='o')

    # Show obstacles (cylinders and/or boxes)
    for obs in obstacles or []:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
            # Draw as translucent gray box (same as before)
            try:
                def _box_faces(xmin, xmax, ymin, ymax, zmin, zmax):
                    return [
                        np.array([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin]]),
                        np.array([[xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax]]),
                        np.array([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymin, zmax], [xmin, ymin, zmax]]),
                        np.array([[xmin, ymax, zmin], [xmax, ymax, zmin], [xmax, ymax, zmax], [xmin, ymax, zmax]]),
                        np.array([[xmin, ymin, zmin], [xmin, ymax, zmin], [xmin, ymax, zmax], [xmin, ymin, zmax]]),
                        np.array([[xmax, ymin, zmin], [xmax, ymax, zmin], [xmax, ymax, zmax], [xmax, ymin, zmax]]),
                    ]
                faces = _box_faces(xmin, xmax, ymin, ymax, zmin, zmax)
                box = Poly3DCollection(faces, facecolor='gray', edgecolor='dimgray', alpha=0.35)
                ax.add_collection3d(box)
            except Exception:
                # Outline fallback
                ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], [zmin]*5, color='gray', alpha=0.7)
                ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], [zmax]*5, color='gray', alpha=0.7)
        elif arr.size >= 5:
            # Draw vertical cylinder as wireframe like the example runner
            ox, oy, oz0, radius, height = arr[:5]
            _draw_cylinder_wireframe(ax, float(ox), float(oy), float(oz0), float(radius), float(oz0 + height),
                                     color="#444444", alpha=0.2, res=24)

    # Show raw path (line only; points will be shown as black markers below)
    if raw_path:
        rp = np.array(raw_path)
        ax.plot(rp[:, 0], rp[:, 1], rp[:, 2], 
               '-', linewidth=1.5, 
               color='orange', label='Raw path')

    # Show smoothed path (final path in green)
    if smooth_path is not None:
        sp = np.array(smooth_path)
        ax.plot(sp[:, 0], sp[:, 1], sp[:, 2], 
               '-', linewidth=2.5, color='green', label='Smoothed (final)')

    # Start and goal points
    ax.scatter([start[0]], [start[1]], [start[2]], 
              c='green', s=100, label='Start', marker='o')
    ax.scatter([goal[0]], [goal[1]], [goal[2]], 
              c='magenta', s=100, label='Goal', marker='s')

    # Theta* path (optional) — line + black nodes
    if theta_path:
        t_pts = np.array(theta_path)
        if t_pts.size:
            ax.plot(t_pts[:, 0], t_pts[:, 1], t_pts[:, 2],
                    '-', linewidth=1.5,
                    color='green', label='Theta* path')
            ax.scatter(t_pts[:, 0], t_pts[:, 1], t_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Theta* selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o')
    # Theta* smoothed path
    if theta_smooth_path is not None:
        tsp = np.array(theta_smooth_path)
        if tsp.size:
            ax.plot(tsp[:, 0], tsp[:, 1], tsp[:, 2],
                    '-', linewidth=2.0, color='green', label='Theta* B-spline')

    # Lazy Theta* path (optional) — line + black nodes
    if lazy_theta_path:
        lt_pts = np.array(lazy_theta_path)
        if lt_pts.size:
            ax.plot(lt_pts[:, 0], lt_pts[:, 1], lt_pts[:, 2],
                    '-', linewidth=1.5,
                    color='purple', label='Lazy Theta* path')
            ax.scatter(lt_pts[:, 0], lt_pts[:, 1], lt_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Lazy Theta* selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o')
    # Lazy Theta* smoothed path
    if lazy_theta_smooth_path is not None:
        ltsp = np.array(lazy_theta_smooth_path)
        if ltsp.size:
            ax.plot(ltsp[:, 0], ltsp[:, 1], ltsp[:, 2],
                    '-', linewidth=2.0, color='green', label='Lazy Theta* B-spline')

    # Dijkstra path (optional) — line + black nodes
    if dijkstra_path:
        d_pts = np.array(dijkstra_path)
        if d_pts.size:
            ax.plot(d_pts[:, 0], d_pts[:, 1], d_pts[:, 2],
                    '-', linewidth=1.8,
                    color='hotpink', label='Dijkstra path')
            ax.scatter(d_pts[:, 0], d_pts[:, 1], d_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Dijkstra selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o')
    if dijkstra_smooth_path is not None:
        dsp = np.array(dijkstra_smooth_path)
        if dsp.size:
            ax.plot(dsp[:, 0], dsp[:, 1], dsp[:, 2],
                    '-', linewidth=2.2, color='green', label='Dijkstra B-spline')

    # Axis settings
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()
    
    # Dynamic title based on graph type and selected algorithms from params
    algos = []
    if dijkstra_path is not None:
        algos.append('Dijkstra')
    if astar_path is not None:
        algos.append('A*')
    if theta_path is not None:
        algos.append('Theta*')
    if lazy_theta_path is not None:
        algos.append('Lazy Theta*')

    sel_alg = (params or {}).get('global_algorithm', '')
    opt_alg = (params or {}).get('optimization_algorithm', '')
    smooth_alg = (params or {}).get('curve_smoothing', '')
    alg_part = ", ".join(algos) if algos else sel_alg
    title = f"UAV Path Planning: {graph_type} + {alg_part}"
    if smooth_alg and smooth_alg.lower() == 'b_spline':
        title += " + B-spline"
    ax.set_title(title)
    
    # Show parameters at bottom-left
    if params:
        param_text = []
        param_keys = ['optimization_algorithm', 'global_algorithm', 'curve_smoothing', 'num_samples', 'k', 'r_min', 'speed', 'max_pitch_deg', 
                      'max_roll_deg', 'max_yaw_deg', 'start', 'goal']

        for key in param_keys:
            if key in params:
                value = params[key]
                if isinstance(value, list):
                    value_str = f"[{', '.join(map(str, value))}]"
                else:
                    value_str = str(value)
                param_text.append(f'"{key}": {value_str}')

        # Place text at bottom-left (outside world coordinates)
        text_content = ',\n'.join(param_text)
        ax.text2D(0.005, 0.02, text_content, transform=ax.transAxes, 
                  fontsize=9, fontweight='bold', verticalalignment='bottom', 
                  horizontalalignment='left',
                  bbox=dict(boxstyle='round,pad=0.8', facecolor='lightgray', 
                           alpha=0.9, edgecolor='black', linewidth=1),
                  family='monospace', color='black')
    
    if show_plot:
        plt.show()
    else:
        # Save to file
        plt.savefig("demo_output.png", dpi=200, bbox_inches='tight')
        print("Visualization saved to demo_output.png")
        plt.close()


def _draw_cylinder(ax, ox: float, oy: float, oz0: float, radius: float, height: float,
                   color: str = 'blue', alpha: float = 0.8, n: int = 36):
    """Draw a vertical cylinder (closed) using a surface + caps.
    Uses plot_surface for sides and Poly3DCollection for top/bottom disks.
    """
    theta = np.linspace(0, 2*np.pi, n)
    z = np.array([oz0, oz0 + height])
    Theta, Z = np.meshgrid(theta, z)
    X = ox + radius * np.cos(Theta)
    Y = oy + radius * np.sin(Theta)
    # side surface
    ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, antialiased=True, shade=True)
    # top and bottom caps
    top = np.column_stack([ox + radius*np.cos(theta), oy + radius*np.sin(theta), np.full_like(theta, oz0 + height)])
    bottom = np.column_stack([ox + radius*np.cos(theta), oy + radius*np.sin(theta), np.full_like(theta, oz0)])
    ax.add_collection3d(Poly3DCollection([top], facecolor=color, edgecolor=color, alpha=alpha))
    ax.add_collection3d(Poly3DCollection([bottom], facecolor=color, edgecolor=color, alpha=alpha))


def _draw_cylinder_wireframe(ax, cx: float, cy: float, z0: float, r: float, z1: float,
                             color: str = "#444444", alpha: float = 0.2, res: int = 24):
    """Draw a simple wireframe cylinder (top/bottom rings + vertical lines),
    matching the example runner's style.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, int(max(8, res)))
    x = cx + r * np.cos(theta)
    y = cy + r * np.sin(theta)
    z0s = np.full_like(theta, z0)
    z1s = np.full_like(theta, z1)
    # rings
    ax.plot(x, y, z0s, color=color, alpha=alpha)
    ax.plot(x, y, z1s, color=color, alpha=alpha)
    # verticals every ~45 degrees
    step = max(1, int(len(theta) // 8))
    for i in range(0, len(theta), step):
        ax.plot([x[i], x[i]], [y[i], y[i]], [z0, z1], color=color, alpha=alpha)


def _draw_box(ax, xmin: float, ymin: float, zmin: float,
              xmax: float, ymax: float, zmax: float,
              color: str = 'gray', alpha: float = 0.35):
    faces = [
        np.array([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin]]),
        np.array([[xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax]]),
        np.array([[xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymin, zmax], [xmin, ymin, zmax]]),
        np.array([[xmin, ymax, zmin], [xmax, ymax, zmin], [xmax, ymax, zmax], [xmin, ymax, zmax]]),
        np.array([[xmin, ymin, zmin], [xmin, ymax, zmin], [xmin, ymax, zmax], [xmin, ymin, zmax]]),
        np.array([[xmax, ymin, zmin], [xmax, ymax, zmin], [xmax, ymax, zmax], [xmax, ymin, zmax]]),
    ]
    box = Poly3DCollection(faces, facecolor=color, edgecolor='dimgray', alpha=alpha)
    ax.add_collection3d(box)


def _resample_path_by_speed(path: List[Tuple[float, float, float]], speed: float, dt: float):
    """
    Resample a discrete path to constant time-step positions following speed.
    Returns: positions, yaw_deg, pitch_deg, roll_deg, times
    """
    if not path or len(path) < 2:
        return [], [], [], [], []
    pts = np.array(path, dtype=float)
    # Segment lengths and cumulative distance
    seg_len = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    total_len = float(np.sum(seg_len))
    if total_len <= 1e-9:
        return [], [], [], [], []

    # Build target arc lengths per frame
    step = max(speed * dt, 1e-6)
    num_frames = max(int(math.ceil(total_len / step)) + 1, 2)
    s_targets = np.linspace(0.0, total_len, num_frames)

    # Map target s to (segment idx, local t)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    positions = []
    yaw_deg = []
    pitch_deg = []
    roll_deg = []
    times = [i * dt for i in range(num_frames)]

    for s in s_targets:
        # find segment: cum[k] <= s <= cum[k+1]
        k = int(np.searchsorted(cum, s, side='right') - 1)
        if k >= len(seg_len):
            k = len(seg_len) - 1
        if k < 0:
            k = 0
        ds = s - cum[k]
        L = seg_len[k] if seg_len[k] > 1e-9 else 1.0
        tloc = max(0.0, min(1.0, ds / L))
        p = (1 - tloc) * pts[k] + tloc * pts[k + 1]
        positions.append(tuple(p))

        # Orientation and roll estimates using neighbors
        # choose neighborhood for heading
        if k < len(seg_len) - 1:
            # use direction of the same segment if moving forward, otherwise next
            p_prev = pts[max(0, k - 1)]
            p_next = pts[min(len(pts) - 1, k + 2)]
            forward = pts[k + 1] - pts[k]
        else:
            p_prev = pts[max(0, k - 1)]
            p_next = pts[min(len(pts) - 1, k + 1)]
            forward = pts[k] - pts[k - 1]

        # heading and pitch from forward vector
        h = heading_xy(p - forward*0, p + forward*0.0001) if np.linalg.norm(forward[:2]) > 1e-9 else 0.0
        yaw_deg.append(math.degrees(h))

        pitch = pitch_angle(p_prev, p_next)
        pitch_deg.append(math.degrees(pitch))

        # roll from chord turn (prev-next)
        chord = euclid(p_prev, p_next)
        if chord < 1e-6:
            roll = 0.0
        else:
            h1 = heading_xy(p_prev, p)
            h2 = heading_xy(p, p_next)
            dpsi = angle_diff(h2, h1)
            r_req = required_turning_radius_chord(chord, dpsi)
            roll = roll_from_turning_radius(speed, r_req)
        roll_deg.append(math.degrees(roll))

    return positions, yaw_deg, pitch_deg, roll_deg, times


def animate_simulation(bounds, obstacles, samples,
                       path: Optional[List[Tuple[float, float, float]]],
                       speed: float,
                       dt: float,
                       show_plot: bool,
                       params=None,
                       graph_type: str = "Graph",
                       algo_label: str = "Path",
                       playback_speed: float = 1.0,
                       agent_type: str = "uav",
                       uav_scale: float = 200.0,
                       algo_nodes: Optional[List[Tuple[float, float, float]]] = None,
                       nodes_label: Optional[str] = None):
    """
    Animate following the path at constant speed using Matplotlib.
    Saves to simulation.gif if show_plot is False.
    """
    # Accept numpy arrays too
    if path is None:
        print("Simulation: path yok.")
        return
    try:
        # numpy array -> list of tuples
        if hasattr(path, 'shape'):
            path = [tuple(map(float, p)) for p in np.asarray(path)]
    except Exception:
        pass
    if len(path) < 2:
        print("Simulation: path yok veya çok kısa.")
        return

    positions, yaw, pitch, roll, times = _resample_path_by_speed(path, speed, dt)
    if not positions:
        print("Simulation: yeniden örnekleme başarısız.")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Samples
    if samples:
        pts = np.array(samples)
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, alpha=0.15, color='red', label='Samples')

    # Obstacles (cylinders and boxes)
    if obstacles:
        for obs in obstacles:
            arr = np.asarray(obs, dtype=float).reshape(-1)
            try:
                if arr.size >= 6:
                    _draw_box(ax, float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]), float(arr[5]), color='blue', alpha=0.5)
                elif arr.size >= 5:
                    # Wireframe style to match example visualization
                    ox, oy, oz0, radius, height = [float(v) for v in arr[:5]]
                    _draw_cylinder_wireframe(ax, ox, oy, oz0, radius, oz0 + height, color="#444444", alpha=0.2, res=24)
            except Exception:
                # Fallback outlines
                if arr.size >= 6:
                    xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
                    ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], [zmin]*5, color='blue', alpha=0.9)
                    ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], [zmax]*5, color='blue', alpha=0.9)
                elif arr.size >= 5:
                    ox, oy, oz0, radius, height = arr[:5]
                    theta = np.linspace(0, 2 * np.pi, 36)
                    x = ox + radius * np.cos(theta)
                    y = oy + radius * np.sin(theta)
                    ztop = oz0 + height
                    ax.plot(x, y, np.full_like(x, oz0), color='blue', alpha=0.9)
                    ax.plot(x, y, np.full_like(x, ztop), color='blue', alpha=0.9)

    # Full path (final path in green)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], p[:, 2], '-', linewidth=1.8, color='green', label=f'{algo_label} path')

    # Overlay algorithm's raw nodes as black markers (to match requested look)
    if algo_nodes is not None:
        try:
            ap = np.asarray(algo_nodes)
            if ap.size:
                ax.scatter(ap[:, 0], ap[:, 1], ap[:, 2],
                           s=25, alpha=0.9, color='black',
                           edgecolors='darkgray', linewidth=0.5, marker='o',
                           label=(nodes_label or f'{algo_label} nodes'))
        except Exception:
            pass

    # Agent marker and heading line
    agent_line, = ax.plot([], [], [], 'o', color='blue', markersize=6, label='UAV')
    head_line, = ax.plot([p[0, 0], p[0, 0] + 200], [p[0, 1], p[0, 1]], [p[0, 2], p[0, 2]], '-', color='navy', linewidth=1.8, label='Heading')

    # UAV mesh (optional)
    uav_mesh = None
    def _base_uav_faces():
        # Simple low-poly aircraft in body frame (forward +X)
        L, W, H = 1.0, 0.7, 0.35
        nose = np.array([ L,   0.0,  0.0])
        tail = np.array([-0.6*L, 0.0, 0.0])
        wl   = np.array([ 0.0, -W,   0.0])
        wr   = np.array([ 0.0,  W,   0.0])
        vt   = np.array([-0.5*L, 0.0,  H])
        faces = [
            [nose, wl, tail],
            [nose, tail, wr],
            [tail, vt,  nose],
            [tail, wl,  wr],
        ]
        return faces

    def _rot_matrix(yaw_rad, pitch_rad, roll_rad):
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        return Rz @ Ry @ Rx

    if agent_type.lower() == 'uav':
        faces = _base_uav_faces()
        uav_mesh = Poly3DCollection(faces, facecolor='steelblue', edgecolor='k', linewidths=0.5, alpha=0.9)
        ax.add_collection3d(uav_mesh)

    # Start/Goal
    start = path[0]; goal = path[-1]
    ax.scatter([start[0]], [start[1]], [start[2]], c='green', s=80, marker='o', label='Start')
    ax.scatter([goal[0]], [goal[1]], [goal[2]], c='magenta', s=80, marker='s', label='Goal')

    # Bounds
    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(bounds[2])
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    # Title with graph, algorithm and optional curve smoothing
    title = f"UAV Simulation: {graph_type} + {algo_label}"
    try:
        if params:
            use_smooth = bool(params.get('simulation_use_smooth'))
            smooth_alg = (params.get('curve_smoothing') or '').strip().lower()
            if smooth_alg:
                mapping = {
                    'b_spline': 'B-spline', 'bspline': 'B-spline', 'b-spline': 'B-spline',
                    'bezier': 'Bezier', 'catmullrom': 'Catmull-Rom', 'catmull-rom': 'Catmull-Rom',
                    'dubins': 'Dubins-like', 'dubins_like': 'Dubins-like', 'fillet': 'Dubins-like',
                    'euler_spiral': 'Euler spiral', 'eulerspiral': 'Euler spiral', 'clothoid': 'Euler spiral',
                }
                pretty = mapping.get(smooth_alg, smooth_alg)
                title += f" + {pretty}" + ("" if use_smooth else " (off)")
    except Exception:
        pass
    ax.set_title(title)
    ax.legend(loc='upper left')

    # Info box
    info = ax.text2D(0.01, 0.02, "", transform=ax.transAxes, fontsize=10, family='monospace',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

    def update(i):
        x, y, z = positions[i]
        # Agent glyph
        if agent_type.lower() == 'uav' and uav_mesh is not None:
            # Build rotated/scaled faces around (x,y,z)
            R = _rot_matrix(math.radians(yaw[i]), math.radians(pitch[i]), math.radians(roll[i]))
            base_faces = _base_uav_faces()
            world_faces = []
            for tri in base_faces:
                tri_arr = np.array(tri) * float(uav_scale)
                tri_rot = (R @ tri_arr.T).T + np.array([x, y, z])
                world_faces.append(tri_rot)
            uav_mesh.set_verts(world_faces)
            # Hide point marker when mesh used
            agent_line.set_data([], [])
            agent_line.set_3d_properties([])
        else:
            agent_line.set_data([x], [y])
            agent_line.set_3d_properties([z])

        # Heading line forward estimate using next point
        j = min(i + 1, len(positions) - 1)
        dx = positions[j][0] - x
        dy = positions[j][1] - y
        dz = positions[j][2] - z
        norm = math.sqrt(dx*dx + dy*dy + dz*dz) or 1.0
        scale = 200.0
        hx, hy, hz = x + scale * dx / norm, y + scale * dy / norm, z + scale * dz / norm
        head_line.set_data([x, hx], [y, hy])
        head_line.set_3d_properties([z, hz])

        info_str = (
            f"t={times[i]:5.2f}s  v={speed:.1f} m/s\n"
            f"yaw={yaw[i]:6.1f}°  pitch={pitch[i]:5.1f}°  roll={roll[i]:5.1f}°"
        )
        info.set_text(info_str)
        return agent_line, head_line, info

    # Playback interval (ms) scaled by playback_speed
    interval_ms = max(10, int((dt * 1000.0) / max(1e-6, float(playback_speed))))
    ani = FuncAnimation(fig, update, frames=len(positions), interval=interval_ms, blit=False)

    if show_plot:
        plt.show()
    else:
        # Try GIF first (Pillow)
        try:
            from matplotlib.animation import PillowWriter
            fps = max(1, int(round((1.0 / max(1e-3, dt)) * max(1e-6, float(playback_speed)))))
            ani.save('simulation.gif', writer=PillowWriter(fps=fps))
            print('Simulation saved to simulation.gif')
        except Exception as e:
            print('GIF save failed, fallback to MP4 or PNG frames:', e)
            try:
                ani.save('simulation.mp4', writer='ffmpeg', fps=max(1, int(round(1.0 / max(1e-3, dt)))))
                print('Simulation saved to simulation.mp4')
            except Exception as e2:
                # Final fallback: save frames
                import os
                outdir = 'sim_frames'
                os.makedirs(outdir, exist_ok=True)
                for i in range(len(positions)):
                    update(i)
                    plt.savefig(f"{outdir}/frame_{i:04d}.png", dpi=120)
                print(f'Simulation frames saved to {outdir}/')
        plt.close()
