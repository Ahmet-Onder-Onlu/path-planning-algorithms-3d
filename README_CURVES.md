Curve Smoothing Algorithms

This project supports multiple curve smoothing methods for 3D paths. Choose one by setting `"curve_smoothing"` in your JSON params and (optionally) provide method-specific parameters.

Available values for `curve_smoothing`
- "b_spline" (or "bspline", "b-spline")
- "bezier" (Catmull-Rom–like composite Bezier)
- "dubins" (corner fillet with circular arcs, XY plane)
- "euler_spiral" (Euler-spiral-like heading easing)

Common optional parameter
- `curve_num_pts` (int): number of points in the output smoothed path (default 200)

B-spline
- `b_spline_degree` (int): B-spline degree (default 3)
- Notes: Uses SciPy splines. Attempts to respect constraints (`r_min`, pitch/roll/yaw). If constraints are violated, increases smoothing.

Bezier (Catmull-Rom)
- `bezier_tension` (float, 0..1): 0 = smoother, 1 = tighter to polyline (default 0.0)
- Notes: Converts Catmull-Rom to cubic Bezier per segment and samples. Tries to reduce violations by lowering tension if needed.

Dubins (fillet)
- `dubins_arc_samples` (int): samples per 90° arc (default 10)
- Notes: Replaces each interior sharp corner with a circular fillet of radius ≥ `r_min` in XY; Z is linearly interpolated along the arc.

Euler Spiral (approximate)
- `euler_window` (float, meters): length of heading-change window around each corner (default 400.0)
- `euler_samples_per_corner` (int): samples across the window (default 40)
- Notes: Approximates Euler spiral by easing heading from incoming to outgoing over a finite window; integrates to produce XY; Z interpolated.

JSON examples

1) B-spline
{
  "curve_smoothing": "b_spline",
  "curve_num_pts": 200,
  "b_spline_degree": 3
}

2) Bezier
{
  "curve_smoothing": "bezier",
  "curve_num_pts": 250,
  "bezier_tension": 0.2
}

3) Dubins
{
  "curve_smoothing": "dubins",
  "curve_num_pts": 300,
  "dubins_arc_samples": 12
}

4) Euler spiral
{
  "curve_smoothing": "euler_spiral",
  "curve_num_pts": 220,
  "euler_window": 500.0,
  "euler_samples_per_corner": 60
}

Usage
- Set `curve_smoothing` and optional parameters in your JSON. Then run:
  powershell> python .\run.py --params .\examples\example_params.json
- You can also override from CLI, e.g.:
  powershell> python .\run.py --params .\examples\example_params.json --curve_smoothing dubins --curve_num_pts 300

Notes
- Curves are applied after a discrete path is found by your selected global algorithm (A*, Dijkstra, Theta*, Lazy Theta*).
- Dubins and Euler-spiral operate primarily in XY and interpolate Z; ensure pitch limits are not too strict relative to your path altitudes.
- If constraints remain violated even after smoothing, consider increasing `r_min`, relaxing angle limits, or adjusting per-curve parameters.

