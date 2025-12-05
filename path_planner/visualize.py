"""
3D visualization utilities
Visualize path planning results using matplotlib
"""
import math
import concurrent.futures
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from matplotlib import cbook
from matplotlib.animation import FuncAnimation
from typing import List, Tuple, Optional

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius
)
from path_planner.graphs.prm import segment_in_obstacle
from path_planner.no_fly_zones.geometry import (
    is_polygon_obstacle,
    polygon_vertices,
    polygon_z_range,
)


def _sanitize_matplotlib_callbacks(fig):
    """
    Remove any stale or non-callable callback references attached to
    Matplotlib artists to prevent TkAgg from crashing with
    ``TypeError: 'str' object is not callable`` during draw events.
    """
    removed = 0
    for artist in fig.findobj():
        cb = getattr(artist, "_callbacks", None)
        if cb is None or not isinstance(cb, cbook.CallbackRegistry):
            continue
        signals = list(cb.callbacks.items())
        for signal, mapping in signals:
            bad = []
            for cid, ref in list(mapping.items()):
                func = None
                try:
                    func = ref()
                except Exception:
                    func = None
                if not callable(func):
                    del mapping[cid]
                    removed += 1
            if not mapping:
                cb.callbacks.pop(signal, None)
    if removed:
        print(f"Sanitized {removed} Matplotlib callback(s) that were not callable.")


def _clean_obstacles(obstacles):
    """Return obstacles formatted for plotting (boxes/cylinders/polygons)."""
    clean = []
    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            clean.append(obs)
            continue
        try:
            arr = np.asarray(obs, dtype=float).reshape(-1)
        except Exception:
            continue
        if arr.size >= 5:
            clean.append(arr.tolist())
    return clean


def _clean_points(seq):
    """Return list of 3D points that can be converted to float."""
    pts = []
    for p in seq or []:
        try:
            q = np.asarray(p, dtype=float).reshape(-1)
            if q.size >= 3:
                pts.append((float(q[0]), float(q[1]), float(q[2])))
        except Exception:
            continue
    return pts


def _draw_polygon_prism(ax, obstacle, color="gray", alpha=0.3):
    """Render a vertical polygonal prism obstacle."""
    try:
        verts = polygon_vertices(obstacle)
        zmin, zmax = polygon_z_range(obstacle)
    except ValueError:
        return
    base = np.column_stack((verts, np.full(len(verts), zmin)))
    top = np.column_stack((verts, np.full(len(verts), zmax)))
    faces = [base, top]
    for i in range(len(verts)):
        p1 = verts[i]
        p2 = verts[(i + 1) % len(verts)]
        faces.append(
            np.array(
                [
                    [p1[0], p1[1], zmin],
                    [p2[0], p2[1], zmin],
                    [p2[0], p2[1], zmax],
                    [p1[0], p1[1], zmax],
                ]
            )
        )
    poly = Poly3DCollection(faces, facecolor=color, edgecolor="dimgray", alpha=alpha)
    ax.add_collection3d(poly)


def _media_slug(name: Optional[str]) -> str:
    """Return a filesystem-friendly stem for saving animations."""
    if not name:
        return "simulation"
    raw = str(name).strip().lower().replace(" ", "_")
    out = []
    last_underscore = False
    for ch in raw:
        if ch.isalnum():
            out.append(ch)
            last_underscore = False
        else:
            if not last_underscore:
                out.append("_")
                last_underscore = True
    slug = "".join(out).strip("_")
    return slug or "simulation"


def _ffmpeg_available() -> bool:
    """Return True if ffmpeg executable is on PATH."""
    try:
        return shutil.which("ffmpeg") is not None
    except Exception:
        return False


def plot_3d_scene(bounds, obstacles, samples, raw_path, smooth_path, start, goal, show_plot=False, params=None, graph_type="PRM", astar_path=None, theta_path=None, lazy_theta_path=None, theta_smooth_path=None, lazy_theta_smooth_path=None, dijkstra_path=None, dijkstra_smooth_path=None, dstar_path=None, dstar_smooth_path=None, dubins_path=None, dubins_smooth_path=None, local_planner_points=None, algo_label=None):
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
    
    obstacles = _clean_obstacles(obstacles)
    samples = _clean_points(samples)

    # Show PRM samples
    if samples:
        pts = np.array(samples, dtype=float)
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], 
                      s=6, alpha=0.25, color='red', label='PRM samples', depthshade=False)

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
                      edgecolors='darkgray', linewidth=0.5, marker='o', depthshade=False)

    # Show points selected by D* Lite
    if dstar_path:
        dsp = np.array(dstar_path)
        if dsp.size:
            ax.scatter(dsp[:, 0], dsp[:, 1], dsp[:, 2],
                       s=22, alpha=0.9, color='purple', label='D*Lite selected points',
                       edgecolors='white', linewidth=0.5, marker='^', depthshade=False)

    # Show obstacles (cylinders and/or boxes)
    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            _draw_polygon_prism(ax, obs, color="gray", alpha=0.3)
            continue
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
        rp = np.array(_clean_points(raw_path), dtype=float)
        ax.plot(rp[:, 0], rp[:, 1], rp[:, 2], 
               '-', linewidth=1.5, 
               color='orange', label='Raw path')

    # Show smoothed path (final path in green) — keep thin
    if smooth_path is not None:
        sp = np.array(_clean_points(smooth_path), dtype=float)
        ax.plot(sp[:, 0], sp[:, 1], sp[:, 2], 
               '-', linewidth=1.0, alpha=0.95, color='green', label='Smoothed (final)')

    # Local planner discrete points overlay
    if local_planner_points is not None:
        try:
            lp = np.asarray(local_planner_points, dtype=float)
            if lp.size and lp.shape[0] >= 2:
                ax.plot(lp[:, 0], lp[:, 1], lp[:, 2], '-', color='tab:blue', linewidth=0.7, alpha=0.5, label='Local planner path')
                ax.scatter(lp[:, 0], lp[:, 1], lp[:, 2], s=16, c='tab:blue', alpha=0.7, marker='o', label='Local waypoints', depthshade=False)
        except Exception:
            pass

    # Start and goal points
    ax.scatter([start[0]], [start[1]], [start[2]], 
              c='green', s=100, label='Start', marker='o', depthshade=False)
    ax.scatter([goal[0]], [goal[1]], [goal[2]], 
              c='magenta', s=100, label='Goal', marker='s', depthshade=False)

    # Theta* path (optional) — line + black nodes
    if theta_path:
        t_pts = np.array(_clean_points(theta_path), dtype=float)
        if t_pts.size:
            ax.plot(t_pts[:, 0], t_pts[:, 1], t_pts[:, 2],
                    '-', linewidth=1.5,
                    color='green', label='Theta* path')
            ax.scatter(t_pts[:, 0], t_pts[:, 1], t_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Theta* selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o', depthshade=False)
    # Theta* smoothed path
    if theta_smooth_path is not None:
        tsp = np.array(_clean_points(theta_smooth_path), dtype=float)
        if tsp.size:
            ax.plot(tsp[:, 0], tsp[:, 1], tsp[:, 2],
                    '-', linewidth=1.0, alpha=0.95, color='green', label='Theta* B-spline')

    # Lazy Theta* path (optional) — line + black nodes
    if lazy_theta_path:
        lt_pts = np.array(_clean_points(lazy_theta_path), dtype=float)
        if lt_pts.size:
            ax.plot(lt_pts[:, 0], lt_pts[:, 1], lt_pts[:, 2],
                    '-', linewidth=1.5,
                    color='purple', label='Lazy Theta* path')
            ax.scatter(lt_pts[:, 0], lt_pts[:, 1], lt_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Lazy Theta* selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o', depthshade=False)
    # Lazy Theta* smoothed path
    if lazy_theta_smooth_path is not None:
        ltsp = np.array(_clean_points(lazy_theta_smooth_path), dtype=float)
        if ltsp.size:
            ax.plot(ltsp[:, 0], ltsp[:, 1], ltsp[:, 2],
                    '-', linewidth=1.0, alpha=0.95, color='green', label='Lazy Theta* B-spline')

    # Dijkstra path (optional) - line + black nodes
    if dijkstra_path:
        d_pts = np.array(_clean_points(dijkstra_path), dtype=float)
        if d_pts.size:
            ax.plot(d_pts[:, 0], d_pts[:, 1], d_pts[:, 2],
                    '-', linewidth=1.8,
                    color='hotpink', label='Dijkstra path')
            ax.scatter(d_pts[:, 0], d_pts[:, 1], d_pts[:, 2],
                       s=25, alpha=0.9, color='black', label='Dijkstra selected points',
                       edgecolors='darkgray', linewidth=0.5, marker='o', depthshade=False)
    if dijkstra_smooth_path is not None:
        dsp = np.array(_clean_points(dijkstra_smooth_path), dtype=float)
        if dsp.size:
            ax.plot(dsp[:, 0], dsp[:, 1], dsp[:, 2],
                    '-', linewidth=1.0, alpha=0.95, color='green', label='Dijkstra B-spline')

    # D* Lite path (optional)
    if dstar_path:
        ppts = np.array(_clean_points(dstar_path), dtype=float)
        if ppts.size:
            ax.plot(ppts[:, 0], ppts[:, 1], ppts[:, 2],
                    '-', linewidth=1.8, color='purple', label='D*Lite path')
    if dstar_smooth_path is not None:
        ps = np.array(_clean_points(dstar_smooth_path), dtype=float)
        if ps.size:
            ax.plot(ps[:, 0], ps[:, 1], ps[:, 2],
                    '--', linewidth=1.0, alpha=0.95, color='magenta', label='D*Lite smooth')

    # Dubins-A* path
    if dubins_path:
        db_pts = np.array(_clean_points(dubins_path), dtype=float)
        if db_pts.size:
            ax.plot(db_pts[:, 0], db_pts[:, 1], db_pts[:, 2],
                    '-', linewidth=1.6, color='darkorange', label='Dubins-A* path')
    if dubins_smooth_path is not None:
        dbsp = np.array(_clean_points(dubins_smooth_path), dtype=float)
        if dbsp.size:
            ax.plot(dbsp[:, 0], dbsp[:, 1], dbsp[:, 2],
                    '--', linewidth=1.0, color='peru', label='Dubins-A* smooth')

    # Axis settings
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(True, linewidth=0.3, alpha=0.3)
    ax.legend(loc='upper left')
    _sanitize_matplotlib_callbacks(fig)
    
    # Dynamic title based on graph type and selected algorithms from params
    algos = []
    if dijkstra_path is not None:
        algos.append('Dijkstra')
    if dstar_path is not None:
        algos.append('D*Lite')
    if dubins_path is not None:
        algos.append('Dubins-A*')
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
    # Prefer composed label if provided
    if algo_label:
        try:
            ax.set_title(f"UAV Planning: {algo_label}")
            fig = ax.get_figure()
            if hasattr(fig.canvas.manager, 'set_window_title'):
                fig.canvas.manager.set_window_title(f"UAV Planning: {algo_label}")
        except Exception:
            pass
    else:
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

        # Place text at top-left in axes coordinates to avoid covering scene
        text_content = ',\n'.join(param_text)
        ax.text2D(0.01, 0.99, text_content, transform=ax.transAxes, 
                  fontsize=9, fontweight='bold', va='top', ha='left',
                  bbox=dict(boxstyle='round,pad=0.6', facecolor='white', 
                           alpha=0.85, edgecolor='gray', linewidth=0.8),
                  family='monospace', color='black')
    
    if show_plot:
        plt.show()
    else:
        # Save to file
        plt.savefig("demo_output.png", dpi=200, bbox_inches='tight')
        print("Visualization saved to demo_output.png")
        plt.close()
    try:
        executor.shutdown(wait=False)
    except Exception:
        pass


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
                       nodes_label: Optional[str] = None,
                       local_planner_points: Optional[List[Tuple[float, float, float]]] = None,
                       algo_meta: Optional[dict] = None,
                       media_dir: Optional[str] = None,
                       media_prefix: Optional[str] = None,
                       save_media: bool = True):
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
        print("Simulation: path is missing or too short.")
        return

    positions, yaw, pitch, roll, times = _resample_path_by_speed(path, speed, dt)
    if not positions:
        print("Simulation: resampling failed.")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Samples
    if samples:
        pts = np.array(samples)
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, alpha=0.25, color='red', label='Samples', depthshade=False)

    # Obstacles (cylinders and boxes)
    if obstacles:
        for obs in obstacles:
            if is_polygon_obstacle(obs):
                _draw_polygon_prism(ax, obs, color="blue", alpha=0.3)
                continue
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
    ax.plot(p[:, 0], p[:, 1], p[:, 2], '-', linewidth=1.0, alpha=0.95, color='green', label=f'{algo_label} path')

    # Overlay algorithm's raw nodes as black markers (to match requested look)
    if algo_nodes is not None:
        try:
            ap = np.asarray(algo_nodes)
            if ap.size:
                ax.scatter(ap[:, 0], ap[:, 1], ap[:, 2],
                           s=25, alpha=0.9, color='black',
                           edgecolors='darkgray', linewidth=0.5, marker='o',
                           label=(nodes_label or f'{algo_label} nodes'),
                           depthshade=False)
        except Exception:
            pass

    # Local planner points overlay (optional): small markers + thin translucent line
    if local_planner_points is not None:
        try:
            lp = np.asarray(local_planner_points, dtype=float)
            if lp.size and lp.shape[0] >= 2:
                ax.plot(lp[:, 0], lp[:, 1], lp[:, 2], '-', color='tab:blue', linewidth=0.7, alpha=0.5, label='Local planner path')
                ax.scatter(lp[:, 0], lp[:, 1], lp[:, 2], s=16, c='tab:blue', alpha=0.7, marker='o', label='Local waypoints', depthshade=False)
        except Exception:
            pass

    # Agent marker and heading line
    agent_line, = ax.plot([], [], [], 'o', color='blue', markersize=6, label='UAV')
    head_line, = ax.plot([p[0, 0], p[0, 0] + 200], [p[0, 1], p[0, 1]], [p[0, 2], p[0, 2]], '-', color='navy', linewidth=1.2, label='Heading')

    # UAV mesh (optional)
    uav_mesh = None
    def _base_uav_faces():
        """Return a stylized low‑poly UAV (forward +X) with wings + tail.
        Geometry is unit-sized and will be scaled by `uav_scale`.
        """
        L = 1.2   # fuselage half-length forward
        Lt = 1.0  # fuselage half-length backward
        R = 0.12  # fuselage half-radius (thickness)
        S = 1.8   # half-span of main wings
        C = 0.35  # chord of main wings
        Sd = np.deg2rad(10.0)  # main-wing dihedral
        T = 0.9   # half-span of tailplane
        Ct = 0.22 # tailplane chord
        Td = np.deg2rad(20.0)  # tailplane dihedral

        # Fuselage key points
        nose = np.array([ L, 0.0, 0.0])
        midf = np.array([ 0.2, 0.0, 0.0])
        tail = np.array([-Lt, 0.0, 0.0])
        # Fuselage cross points (simple diamond cross‑section)
        fu = np.array([0.0, 0.0,  R])
        fd = np.array([0.0, 0.0, -R])
        fl = np.array([0.0, -R, 0.0])
        fr = np.array([0.0,  R, 0.0])

        # Wing root and tip (left/right)
        x_rf = 0.05   # wing leading edge at root
        x_rb = x_rf - C
        z_tip = S * np.tan(Sd)
        # Left wing
        lw_rf = np.array([x_rf, -0.05, 0.0])
        lw_rb = np.array([x_rb, -0.05, 0.0])
        lw_tf = np.array([x_rf - 0.02, -S,  z_tip])
        lw_tb = np.array([x_rb - 0.02, -S,  z_tip - 0.02])
        # Right wing
        rw_rf = np.array([x_rf,  0.05, 0.0])
        rw_rb = np.array([x_rb,  0.05, 0.0])
        rw_tf = np.array([x_rf - 0.02,  S,  z_tip])
        rw_tb = np.array([x_rb - 0.02,  S,  z_tip - 0.02])

        # Tailplane (horizontal) with dihedral
        x_tf = -0.85 * Lt
        x_tb = x_tf - Ct
        z_ttip = T * np.tan(Td)
        lt_tf = np.array([x_tf, -T,  z_ttip])
        lt_tb = np.array([x_tb, -T,  z_ttip - 0.02])
        rt_tf = np.array([x_tf,  T,  z_ttip])
        rt_tb = np.array([x_tb,  T,  z_ttip - 0.02])

        # V‑tail fins (two small fins canted outwards)
        fin_ang = np.deg2rad(25.0)
        fin_h = 0.35
        fin_span = 0.18
        vf_l_base = np.array([x_tb - 0.05, -fin_span, 0.0])
        vf_l_tip  = vf_l_base + np.array([0.0, -0.01, fin_h*np.cos(fin_ang)])
        vf_r_base = np.array([x_tb - 0.05,  fin_span, 0.0])
        vf_r_tip  = vf_r_base + np.array([0.0,  0.01, fin_h*np.cos(fin_ang)])

        faces = []
        # Fuselage (diamond-like)
        faces += [[nose, fr, fu], [nose, fu, fl], [nose, fl, fd], [nose, fd, fr]]
        faces += [[tail, fu, fr], [tail, fr, fd], [tail, fd, fl], [tail, fl, fu]]
        # Main wings (each as two triangles)
        faces += [[lw_rf, lw_tf, lw_tb], [lw_rf, lw_tb, lw_rb]]
        faces += [[rw_rf, rw_rb, rw_tb], [rw_rf, rw_tb, rw_tf]]
        # Tailplane (two triangles each side)
        faces += [[lt_tf, lt_tb, tail], [rt_tf, tail, rt_tb]]
        # V‑tail fins (triangles)
        faces += [[vf_l_base, vf_l_tip, tail], [vf_r_base, tail, vf_r_tip]]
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
        uav_mesh = Poly3DCollection(faces, facecolor='lightsteelblue', edgecolor='k', linewidths=0.6, alpha=0.95)
        ax.add_collection3d(uav_mesh)

    # Start/Goal
    start = path[0]; goal = path[-1]
    ax.scatter([start[0]], [start[1]], [start[2]], c='green', s=80, marker='o', label='Start', depthshade=False)
    ax.scatter([goal[0]], [goal[1]], [goal[2]], c='magenta', s=80, marker='s', label='Goal', depthshade=False)

    # Bounds
    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(bounds[2])
    ax.set_xlabel('X (m)', fontsize=12); ax.set_ylabel('Y (m)', fontsize=12); ax.set_zlabel('Z (m)', fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(True, linewidth=0.3, alpha=0.3)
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
    _sanitize_matplotlib_callbacks(fig)

    # Info box
    info = ax.text2D(0.01, 0.02, "", transform=ax.transAxes, fontsize=10, family='monospace',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
    frame_indices = list(range(len(positions)))

    def update(i):
        if not frame_indices:
            return agent_line, head_line, info
        idx = max(0, min(int(i), frame_indices[-1]))
        x, y, z = positions[idx]
        if agent_type.lower() == 'uav' and uav_mesh is not None:
            R = _rot_matrix(math.radians(yaw[idx]), math.radians(pitch[idx]), math.radians(roll[idx]))
            base_faces = _base_uav_faces()
            world_faces = []
            for tri in base_faces:
                tri_arr = np.array(tri) * float(uav_scale)
                tri_rot = (R @ tri_arr.T).T + np.array([x, y, z])
                world_faces.append(tri_rot)
            uav_mesh.set_verts(world_faces)
            agent_line.set_data([], [])
            agent_line.set_3d_properties([])
        else:
            agent_line.set_data([x], [y])
            agent_line.set_3d_properties([z])
        j = min(idx + 1, len(positions) - 1)
        dx = positions[j][0] - x
        dy = positions[j][1] - y
        dz = positions[j][2] - z
        norm = math.sqrt(dx*dx + dy*dy + dz*dz) or 1.0
        scale = 200.0
        hx, hy, hz = x + scale * dx / norm, y + scale * dy / norm, z + scale * dz / norm
        head_line.set_data([x, hx], [y, hy])
        head_line.set_3d_properties([z, hz])
        info_str = (
            f"t = {times[idx]:5.2f}s   v = {speed:.1f} m/s\n"
            f"yaw = {yaw[idx]:6.1f} deg   pitch = {pitch[idx]:5.1f} deg   roll = {roll[idx]:5.1f} deg"
        )
        info.set_text(info_str)
        return agent_line, head_line, info

    need_animation = show_plot or save_media
    ani = None
    if need_animation:
        interval_ms = max(10, int((dt * 1000.0) / max(1e-6, float(playback_speed))))
        ani = FuncAnimation(fig, update, frames=frame_indices, interval=interval_ms,
                            blit=False, save_count=len(frame_indices))
    else:
        plt.close(fig)
        return

    if show_plot:
        plt.show()
        return
    if not save_media:
        plt.close(fig)
        return
    save_dir = Path(media_dir) if media_dir else Path(".")
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    stem = _media_slug(media_prefix or algo_label or "simulation")
    gif_path = save_dir / f"{stem}.gif"
    mp4_path = save_dir / f"{stem}.mp4"
    frame_dir = save_dir / f"{stem}_frames"
    # Try GIF first (Pillow)
    try:
        from matplotlib.animation import PillowWriter
        fps = max(1, int(round((1.0 / max(1e-3, dt)) * max(1e-6, float(playback_speed)))))
        ani.save(gif_path, writer=PillowWriter(fps=fps))
        print(f'Simulation saved to {gif_path}')
    except Exception as e:
        print('GIF save failed, fallback to MP4 or PNG frames:', e)
        mp4_saved = False
        if _ffmpeg_available():
            try:
                ani.save(mp4_path, writer='ffmpeg', fps=max(1, int(round(1.0 / max(1e-3, dt)))))
                print(f'Simulation saved to {mp4_path}')
                mp4_saved = True
            except Exception as e2:
                print('FFmpeg save failed:', e2)
        if not mp4_saved:
            frame_dir.mkdir(parents=True, exist_ok=True)
            frame_files = []
            for i in frame_indices:
                update(i)
                frame_path = frame_dir / f"frame_{i:04d}.png"
                plt.savefig(frame_path, dpi=120)
                frame_files.append(frame_path)
            print(f'Simulation frames saved to {frame_dir}/')
            # Assemble GIF manually via Pillow (if available)
            try:
                from PIL import Image
                images = [Image.open(fp) for fp in frame_files if fp.exists()]
                if images:
                    frame_duration = max(20, int((dt * 1000.0) / max(1e-6, float(playback_speed))))
                    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=frame_duration, loop=0)
                    print(f'Simulation saved to {gif_path}')
            except Exception as pil_err:
                print(f'GIF assemble failed: {pil_err}')
    plt.close(fig)


def animate_dynamic_simulation(bounds, obstacles, samples,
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
                               nodes_label: Optional[str] = None,
                               dynamic_cfg: Optional[dict] = None,
                               replan_cb=None,
                               local_planner_points: Optional[List[Tuple[float, float, float]]] = None,
                               algo_meta: Optional[dict] = None,
                               media_dir: Optional[str] = None,
                               media_prefix: Optional[str] = None,
                               save_media: bool = True):
    """
    Dynamic version of the simulation which can spawn new obstacles and trigger
    replanning using a callback when the remaining path intersects any newly
    perceived obstacle within the sensing range.

    replan_cb: callable(pos_xyz_tuple, yaw_deg, active_obstacles) -> (new_path, new_nodes)
    """
    if path is None:
        print("Dynamic simulation: path yok.")
        return
    try:
        if hasattr(path, 'shape'):
            path = [tuple(map(float, p)) for p in np.asarray(path)]
    except Exception:
        pass
    if len(path) < 2:
        print("Dynamic simulation: path yok veya cok kisa.")
        return

    # Configuration
    dyn = dynamic_cfg or {}
    sense = float(dyn.get('sensing_range') or dyn.get('range') or 3000.0)
    spawns = []
    for it in (dyn.get('obstacles') or []):
        if isinstance(it, dict):
            data = it.get('data') or it.get('shape') or []
            t = float(it.get('time') or it.get('spawn_time') or 0.0)
        else:
            data = it
            t = float(dyn.get('default_spawn_time') or 0.0)
        if is_polygon_obstacle(data):
            spawns.append({"data": data, "time": t, "spawned": False})
            continue
        try:
            arr = np.asarray(data, dtype=float).reshape(-1)
            spawns.append({"data": arr.tolist(), "time": t, "spawned": False})
        except Exception:
            continue

    # Helper: obstacle 'center' for range check
    def _obs_center(arr):
        if is_polygon_obstacle(arr):
            try:
                verts = polygon_vertices(arr)
                zmin, zmax = polygon_z_range(arr)
                center_xy = np.mean(verts, axis=0)
                return np.array([center_xy[0], center_xy[1], 0.5 * (zmin + zmax)])
            except ValueError:
                return np.zeros(3)
        arr = np.asarray(arr, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
            return np.array([(xmin+xmax)/2.0, (ymin+ymax)/2.0, (zmin+zmax)/2.0])
        elif arr.size >= 5:
            ox, oy, oz0, r, h = arr[:5]
            return np.array([ox, oy, oz0 + 0.5*h])
        else:
            return np.array([0.0,0.0,0.0])

    # Active obstacles list begins with baseline ones
    active_obstacles = []
    for o in (obstacles or []):
        if is_polygon_obstacle(o):
            active_obstacles.append(o)
        else:
            try:
                arr = np.asarray(o, dtype=float).reshape(-1)
                active_obstacles.append(arr.tolist())
            except Exception:
                continue

    # Initial path + nodes
    path_pts = [tuple(map(float, p)) for p in path]
    nodes_pts = list(algo_nodes) if algo_nodes is not None else list(path_pts)

    # Build figure
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    # Samples cloud
    if samples:
        pts = np.array(samples)
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, alpha=0.25, color='red', label='Samples', depthshade=False)

    # Artists for obstacles; draw baseline
    def _draw_obs(ax, obs):
        if is_polygon_obstacle(obs):
            _draw_polygon_prism(ax, obs, color="gray", alpha=0.35)
            return
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            _draw_box(ax, float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]), float(arr[5]), color='gray', alpha=0.35)
        elif arr.size >= 5:
            ox, oy, oz0, radius, height = [float(v) for v in arr[:5]]
            _draw_cylinder_wireframe(ax, ox, oy, oz0, radius, oz0 + height, color="#444444", alpha=0.25, res=24)

    for obs in active_obstacles:
        _draw_obs(ax, obs)

    # Path line and node markers
    p = np.array(path_pts)
    path_line, = ax.plot(p[:,0], p[:,1], p[:,2], '-', linewidth=1.0, alpha=0.95, color='green', label=f'{algo_label} path')
    node_scatter = None
    if nodes_pts:
        npn = np.array(nodes_pts)
        node_scatter = ax.scatter(npn[:,0], npn[:,1], npn[:,2], s=25, alpha=0.9, color='black', edgecolors='darkgray', linewidth=0.5, marker='o', label=(nodes_label or f'{algo_label} nodes'), depthshade=False)

    # Local planner overlay artists (optional)
    local_line = None
    local_scatter = None
    if local_planner_points is not None:
        try:
            lp = np.asarray(local_planner_points, dtype=float)
            if lp.size and lp.shape[0] >= 2:
                local_line, = ax.plot(lp[:, 0], lp[:, 1], lp[:, 2], '-', color='tab:blue', linewidth=0.7, alpha=0.5, label='Local planner path')
                local_scatter = ax.scatter(lp[:, 0], lp[:, 1], lp[:, 2], s=16, c='tab:blue', alpha=0.7, marker='o', label='Local waypoints', depthshade=False)
        except Exception:
            pass

    # Agent + heading (mesh for UAV)
    agent_line, = ax.plot([], [], [], 'o', color='blue', markersize=6, label='UAV')
    head_line, = ax.plot([], [], [], '-', color='navy', linewidth=1.2, label='Heading')
    uav_mesh = None
    def _base_uav_faces_dyn():
        # reuse same geometry as static animation
        L = 1.2; Lt = 1.0; R = 0.12; S = 1.8; C = 0.35
        Sd = np.deg2rad(10.0); T = 0.9; Ct = 0.22; Td = np.deg2rad(20.0)
        nose = np.array([ L, 0.0, 0.0]); tail = np.array([-Lt, 0.0, 0.0])
        fu = np.array([0.0, 0.0,  R]); fd = np.array([0.0, 0.0, -R])
        fl = np.array([0.0, -R, 0.0]); fr = np.array([0.0,  R, 0.0])
        x_rf = 0.05; x_rb = x_rf - C; z_tip = S*np.tan(Sd)
        lw_rf = np.array([x_rf, -0.05, 0.0]); lw_rb = np.array([x_rb, -0.05, 0.0])
        lw_tf = np.array([x_rf-0.02, -S, z_tip]); lw_tb = np.array([x_rb-0.02, -S, z_tip-0.02])
        rw_rf = np.array([x_rf,  0.05, 0.0]); rw_rb = np.array([x_rb,  0.05, 0.0])
        rw_tf = np.array([x_rf-0.02,  S, z_tip]); rw_tb = np.array([x_rb-0.02,  S, z_tip-0.02])
        x_tf = -0.85*Lt; x_tb = x_tf - Ct; z_ttip = T*np.tan(Td)
        lt_tf = np.array([x_tf, -T, z_ttip]); lt_tb = np.array([x_tb, -T, z_ttip-0.02])
        rt_tf = np.array([x_tf,  T, z_ttip]); rt_tb = np.array([x_tb,  T, z_ttip-0.02])
        fin_ang = np.deg2rad(25.0); fin_h = 0.35; fin_span = 0.18
        vf_l_base = np.array([x_tb-0.05, -fin_span, 0.0]); vf_l_tip = vf_l_base + np.array([0.0, -0.01, fin_h*np.cos(fin_ang)])
        vf_r_base = np.array([x_tb-0.05,  fin_span, 0.0]); vf_r_tip = vf_r_base + np.array([0.0,  0.01, fin_h*np.cos(fin_ang)])
        faces = []
        faces += [[nose, fr, fu], [nose, fu, fl], [nose, fl, fd], [nose, fd, fr]]
        faces += [[tail, fu, fr], [tail, fr, fd], [tail, fd, fl], [tail, fl, fu]]
        faces += [[lw_rf, lw_tf, lw_tb], [lw_rf, lw_tb, lw_rb]]
        faces += [[rw_rf, rw_rb, rw_tb], [rw_rf, rw_tb, rw_tf]]
        faces += [[lt_tf, lt_tb, tail], [rt_tf, tail, rt_tb]]
        faces += [[vf_l_base, vf_l_tip, tail], [vf_r_base, tail, vf_r_tip]]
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
        uav_mesh = Poly3DCollection(_base_uav_faces_dyn(), facecolor='lightsteelblue', edgecolor='k', linewidths=0.6, alpha=0.95)
        ax.add_collection3d(uav_mesh)

    # Bounds, labels
    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(bounds[2])
    ax.set_xlabel('X (m)', fontsize=12); ax.set_ylabel('Y (m)', fontsize=12); ax.set_zlabel('Z (m)', fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(True, linewidth=0.3, alpha=0.3)
    meta_state = dict(algo_meta or {})
    title = meta_state.get('algo_label') or f"UAV Simulation: {graph_type} + {algo_label}"
    try:
        ax.set_title(title)
        if hasattr(fig.canvas.manager, 'set_window_title'):
            fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    ax.legend(loc='upper left')
    _sanitize_matplotlib_callbacks(fig)

    # Resampler state and dynamic vars
    positions, yaw_deg, pitch_deg, roll_deg, times = _resample_path_by_speed(path_pts, speed, dt)
    step = 0

    # Info box
    info = ax.text2D(0.01, 0.02, "", transform=ax.transAxes, fontsize=11, family='monospace',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85))

    # Background planning executor (keep GUI responsive)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    planning_future = None
    planning_inflight = False

    def _path_hits_any_obstacle(path_xyz, obs_list):
        if not path_xyz or not obs_list:
            return False
        arr = np.asarray(path_xyz, dtype=float)
        for i in range(len(arr)-1):
            a, b = arr[i], arr[i+1]
            if segment_in_obstacle(a, b, obs_list):
                return True
        return False

    def update(_frame):
        nonlocal step, positions, yaw_deg, pitch_deg, roll_deg, times, path_pts, nodes_pts, node_scatter, planning_future, planning_inflight, local_line, local_scatter

        if step >= len(positions):
            # stop
            try:
                ani.event_source.stop()
            except Exception:
                pass
            return agent_line, head_line, info

        x, y, z = positions[step]
        if agent_type.lower() == 'uav' and uav_mesh is not None:
            R = _rot_matrix(math.radians(yaw_deg[step] if step < len(yaw_deg) else 0.0),
                            math.radians(pitch_deg[step] if step < len(pitch_deg) else 0.0),
                            math.radians(roll_deg[step] if step < len(roll_deg) else 0.0))
            base_faces = _base_uav_faces_dyn()
            world_faces = []
            for tri in base_faces:
                tri_arr = np.array(tri) * float(uav_scale)
                tri_rot = (R @ tri_arr.T).T + np.array([x, y, z])
                world_faces.append(tri_rot)
            uav_mesh.set_verts(world_faces)
            agent_line.set_data([], []); agent_line.set_3d_properties([])
        else:
            agent_line.set_data([x], [y]); agent_line.set_3d_properties([z])

        j = min(step + 1, len(positions) - 1)
        dx = positions[j][0] - x; dy = positions[j][1] - y; dz = positions[j][2] - z
        norm = max(1e-6, float(np.linalg.norm([dx, dy, dz])))
        scale = 200.0
        hx, hy, hz = x + scale * dx / norm, y + scale * dy / norm, z + scale * dz / norm
        head_line.set_data([x, hx], [y, hy]); head_line.set_3d_properties([z, hz])

        # Spawn obstacles entering sensing range at current time
        tnow = times[step]
        cur = np.array([x, y, z])
        spawned_any = False
        for it in spawns:
            if it.get('spawned'):
                continue
            if tnow + 1e-9 >= float(it['time']):
                cen = _obs_center(it['data'])
                if np.linalg.norm(cur - cen) <= sense + 1e-6:
                    if is_polygon_obstacle(it['data']):
                        active_obstacles.append(it['data'])
                    else:
                        active_obstacles.append(list(np.asarray(it['data']).reshape(-1)))
                    _draw_obs(ax, it['data'])
                    it['spawned'] = True
                    spawned_any = True

        # If new obstacles came into view, and the remaining path collides -> replan
        need_replan = False
        if spawned_any:
            # remainder from current step
            rem = [tuple(p) for p in positions[step:]]
            need_replan = _path_hits_any_obstacle(rem, active_obstacles)

        # If we need to replan, submit background job and continue animating
        if need_replan and callable(replan_cb) and not planning_inflight:
            planning_inflight = True
            cur_yaw = float(yaw_deg[step] if step < len(yaw_deg) else 0.0)
            def _worker():
                try:
                    return replan_cb((float(x), float(y), float(z)), cur_yaw, active_obstacles)
                except Exception:
                    return None
            planning_future = executor.submit(_worker)

        # If a background plan finished, apply results
        if planning_future is not None and planning_future.done():
            planning_inflight = False
            try:
                out = planning_future.result()
            except Exception:
                out = None
            planning_future = None
            new_path = None
            new_nodes = None
            meta = None
            if isinstance(out, tuple):
                if len(out) >= 3:
                    new_path, new_nodes, meta = out[0], out[1], out[2]
                elif len(out) == 2:
                    new_path, new_nodes = out
            if new_path is not None and len(new_path) >= 2:
                path_pts = [tuple(map(float, p)) for p in new_path]
                nodes_pts = list(new_nodes) if new_nodes is not None else list(path_pts)
                P = np.asarray(path_pts)
                path_line.set_data(P[:,0], P[:,1]); path_line.set_3d_properties(P[:,2])
                try:
                    if node_scatter is not None:
                        node_scatter.remove()
                except Exception:
                    pass
                node_scatter = ax.scatter(P[:,0], P[:,1], P[:,2], s=25, alpha=0.9, color='black', edgecolors='darkgray', linewidth=0.5, marker='o', label=(nodes_label or f'{algo_label} nodes'), depthshade=False)
                # Update local overlay if provided from meta
                try:
                    if isinstance(meta, dict) and meta.get('local_points') is not None:
                        lp = np.asarray(meta.get('local_points'), dtype=float)
                        try:
                            if local_line is not None:
                                local_line.remove()
                            if local_scatter is not None:
                                local_scatter.remove()
                        except Exception:
                            pass
                        if lp.size and lp.shape[0] >= 2:
                            local_line, = ax.plot(lp[:, 0], lp[:, 1], lp[:, 2], '-', color='tab:blue', linewidth=0.7, alpha=0.5, label='Local planner path')
                            local_scatter = ax.scatter(lp[:, 0], lp[:, 1], lp[:, 2], s=16, c='tab:blue', alpha=0.7, marker='o', label='Local waypoints', depthshade=False)
                except Exception:
                    pass
                # Update title/meta if provided
                if isinstance(meta, dict):
                    if meta.get("algo_label"):
                        meta_state["algo_label"] = meta["algo_label"]
                        try:
                            ax.set_title(meta["algo_label"])
                        except Exception:
                            pass
                    if meta.get("local_algo_used"):
                        meta_state["local_algo_used"] = meta["local_algo_used"]
                # Resample from current pose
                positions, yaw_deg, pitch_deg, roll_deg, times = _resample_path_by_speed(path_pts, speed, dt)
                step = 0

        info_str = (
            f"t={tnow:5.2f}s  v={speed:.1f} m/s\n"
            f"yaw={yaw_deg[step] if step < len(yaw_deg) else 0.0:6.1f}°  pitch={pitch_deg[step] if step < len(pitch_deg) else 0.0:5.1f}°  roll={roll_deg[step] if step < len(roll_deg) else 0.0:5.1f}°"
        )
        info.set_text(info_str)
        step += 1
        return agent_line, head_line, info

    need_animation = show_plot or save_media
    ani = None
    if need_animation:
        interval_ms = max(10, int((dt * 1000.0) / max(1e-6, float(playback_speed))))
        ani = FuncAnimation(fig, update, frames=range(10**9), interval=interval_ms, blit=False)
    else:
        plt.close()
        return

    if show_plot:
        plt.show()
        return
    if not save_media:
        plt.close()
        return
    save_dir = Path(media_dir) if media_dir else Path(".")
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    stem = _media_slug(media_prefix or algo_label or "simulation")
    gif_path = save_dir / f"{stem}.gif"
    mp4_path = save_dir / f"{stem}.mp4"
    frame_dir = save_dir / f"{stem}_frames"
    fps = max(1, int(round((1.0 / max(1e-3, dt)) * max(1e-6, float(playback_speed)))))
    saved = False
    if _ffmpeg_available():
        try:
            from matplotlib.animation import FFMpegWriter
            ani.save(mp4_path, writer=FFMpegWriter(fps=fps))
            print(f'Simulation saved to {mp4_path}')
            saved = True
        except Exception as e_ff:
            print('FFmpeg save failed, trying GIF:', e_ff)
    if not saved:
        try:
            from matplotlib.animation import PillowWriter
            ani.save(gif_path, writer=PillowWriter(fps=fps))
            print(f'Simulation saved to {gif_path}')
            saved = True
        except Exception as e_gif:
            print('GIF save failed, dumping PNG frames instead:', e_gif)
    if not saved:
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_files = []
        max_frames = min(300, len(positions)) or len(positions)
        for idx in range(max_frames):
            update(idx if idx < len(positions) else 0)
            frame_path = frame_dir / f"frame_{idx:04d}.png"
            plt.savefig(frame_path, dpi=120)
            frame_files.append(frame_path)
        print(f'Simulation frames saved to {frame_dir}/')
        try:
            from PIL import Image
            images = [Image.open(fp) for fp in frame_files if fp.exists()]
            if images:
                frame_duration = max(20, int((dt * 1000.0) / max(1e-6, float(playback_speed))))
                images[0].save(gif_path, save_all=True, append_images=images[1:], duration=frame_duration, loop=0)
                print(f'Simulation saved to {gif_path}')
        except Exception as pil_err:
            print(f'GIF assemble failed: {pil_err}')
    plt.close()
