from __future__ import annotations

"""
Mission Planner "Local Server" hazard ingestion utilities.

Mission Planner exposes the current hazard overlays via:
- http://127.0.0.1:56781/wps.kml
- http://127.0.0.1:56781/hazards.kml
- http://127.0.0.1:56781/groundhazards.kml

This module downloads those KML files, parses polygon placemarks, converts
them into local ENU obstacles, and returns polygonal no-fly zones that the
rest of the planner can consume.
"""

import pathlib
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Tuple

from path_planner.io.missionplanner import latlon_to_enu


def _read_text_from_source(source: str, timeout: float = 2.0) -> Optional[str]:
    src = source.strip()
    if not src:
        return None
    try:
        if src.startswith("http://") or src.startswith("https://"):
            req = urllib.request.Request(src, headers={"User-Agent": "path-planning-uav"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            return data.decode("utf-8", errors="ignore")
        path = pathlib.Path(src)
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    return None


def _parse_coordinate_text(text: str) -> List[Tuple[float, float, Optional[float]]]:
    coords: List[Tuple[float, float, Optional[float]]] = []
    if not text:
        return coords
    for chunk in text.replace("\n", " ").split():
        parts = chunk.split(",")
        if len(parts) < 2:
            continue
        try:
            lon = float(parts[0])
            lat = float(parts[1])
            alt = float(parts[2]) if len(parts) >= 3 and parts[2] not in ("", None) else None
        except Exception:
            continue
        coords.append((lat, lon, alt))
    return coords


def _extract_polygons_from_kml(kml_text: str) -> List[Dict]:
    if not kml_text:
        return []
    try:
        root = ET.fromstring(kml_text)
    except ET.ParseError:
        return []

    polygons: List[Dict] = []

    for placemark in root.findall(".//{*}Placemark"):
        name_elem = placemark.find("./{*}name")
        poly = placemark.find(".//{*}Polygon")
        coords: List[Tuple[float, float, Optional[float]]] = []
        if poly is not None:
            outer = poly.find(".//{*}outerBoundaryIs/{*}LinearRing/{*}coordinates")
            if outer is None:
                outer = poly.find(".//{*}coordinates")
            if outer is not None:
                coords = _parse_coordinate_text(outer.text or "")
        else:
            # Fall back to LineString (Mission Planner sometimes uses it)
            line = placemark.find(".//{*}LineString/{*}coordinates")
            if line is not None:
                coords = _parse_coordinate_text(line.text or "")

        if len(coords) < 3:
            continue
        label = (name_elem.text.strip() if name_elem is not None and name_elem.text else "hazard")
        polygons.append({"name": label, "coordinates": coords})

    return polygons

def _extract_polygons_from_poly(poly_text: str) -> List[Dict]:
    """
    Parse a .poly file and return outer rings as polygons.

    Supports both:
    - OSM .poly format with ring headers and END markers (coordinates usually "lon lat")
    - Simple newline-separated coordinate lists (as exported by Mission Planner),
      where each line is "lat lon" and the first line may be a comment.
    """
    if not poly_text:
        return []

    # Normalize lines, strip comments and blanks
    raw_lines = [ln.strip() for ln in poly_text.splitlines()]
    lines = [ln for ln in raw_lines if ln and not ln.lstrip().startswith("#")]
    if not lines:
        return []

    def parse_pair(a: float, b: float) -> Tuple[float, float]:
        # Heuristic: decide if inputs are (lat, lon) or (lon, lat)
        # Prefer lat in [-90,90], lon in [-180,180]. Fallback to (lat,lon)
        if -90.0 <= a <= 90.0 and -180.0 <= b <= 180.0:
            return float(a), float(b)
        if -180.0 <= a <= 180.0 and -90.0 <= b <= 90.0:
            return float(b), float(a)
        return float(a), float(b)

    out: List[Dict] = []

    # Detect OSM .poly structure: first non-comment line is a name, then ring headers until END
    # Example:
    #   name
    #   1
    #     lon lat
    #   END
    #   !2      (hole)
    #     lon lat
    #   END
    #   END
    is_osm_poly = False
    if len(lines) >= 2 and lines[-1].upper() == "END":
        # If we see at least one ring header before the final END, treat as OSM .poly
        for i in range(1, len(lines) - 1):
            tok = lines[i].split()
            if len(tok) == 1 and tok[0].upper() != "END":
                is_osm_poly = True
                break

    if is_osm_poly:
        name = lines[0] or "poly"
        i = 1
        while i < len(lines):
            header = lines[i]
            i += 1
            if header.upper() == "END":
                break
            # Holes start with '!'; we ignore holes for outer boundary building.
            is_hole = header.startswith("!")
            ring: List[Tuple[float, float, Optional[float]]] = []
            while i < len(lines) and lines[i].upper() != "END":
                parts = lines[i].split()
                i += 1
                if len(parts) < 2:
                    continue
                try:
                    a = float(parts[0]); b = float(parts[1])
                    lat, lon = parse_pair(a, b)
                    ring.append((lat, lon, None))
                except Exception:
                    continue
            # Skip the ring's END if present
            if i < len(lines) and lines[i].upper() == "END":
                i += 1
            if (not is_hole) and len(ring) >= 3:
                out.append({"name": name, "coordinates": ring})
        return out

    # Fallback: simple list of coordinates, usually "lat lon" per line
    coords: List[Tuple[float, float, Optional[float]]] = []
    for ln in lines:
        # Skip a stray single-word title line
        if len(ln.split()) == 1 and not any(ch.isdigit() or ch in ".-" for ch in ln):
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            a = float(parts[0]); b = float(parts[1])
            lat, lon = parse_pair(a, b)
            coords.append((lat, lon, None))
        except Exception:
            continue
    if len(coords) >= 3:
        return [{"name": "poly", "coordinates": coords}]
    return []


def _convert_polygon_to_obstacle(
    polygon: Dict,
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
    hazard_floor_m: float,
    hazard_ceiling_m: Optional[float],
    default_height_m: float,
    metadata: Optional[Dict] = None,
) -> Dict:
    vertices_local: List[Tuple[float, float]] = []
    z_values: List[float] = []
    for lat, lon, alt in polygon.get("coordinates", []):
        east, north = latlon_to_enu(origin_lat, origin_lon, lat, lon)
        vertices_local.append((float(east), float(north)))
        if alt is not None:
            z_values.append(float(alt) - float(origin_alt))

    if not vertices_local:
        raise ValueError("Polygon without vertices cannot be converted")

    z_min = float(hazard_floor_m)
    if z_values:
        z_min = min(z_values)
    z_min = max(0.0, z_min)

    if z_values:
        z_max = max(z_values)
    else:
        z_max = z_min + float(default_height_m)

    if hazard_ceiling_m is not None:
        z_max = min(float(hazard_ceiling_m), z_max)
    else:
        z_max = max(z_max, z_min + float(default_height_m))

    if z_max <= z_min:
        z_max = z_min + max(5.0, float(default_height_m))

    obstacle = {
        "type": "polygon",
        "name": polygon.get("name", "hazard"),
        "vertices": vertices_local,
        "z_min": float(z_min),
        "z_max": float(z_max),
        "metadata": metadata or {},
    }
    return obstacle


def fetch_mission_planner_hazards(
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
    sources: Iterable[str],
    hazard_floor_m: float = 0.0,
    hazard_ceiling_m: Optional[float] = None,
    default_height_m: float = 1500.0,
    timeout: float = 2.0,
) -> List[Dict]:
    """
    Download and convert hazard polygons exposed by Mission Planner.

    Args:
        origin_lat/lon/alt: Local ENU reference (must match planner config).
        sources: Iterable of URLs or file paths to Mission Planner KML outputs.
        hazard_floor_m: Minimum altitude (meters, ENU) to clamp hazards to.
        hazard_ceiling_m: Optional altitude ceiling (meters, ENU).
        default_height_m: Applied when KML lacks altitude information.
        timeout: Per-request timeout for HTTP sources.

    Returns:
        List of polygon obstacle dictionaries.
    """
    obstacles: List[Dict] = []
    for src in sources:
        text = _read_text_from_source(src, timeout=timeout)
        if not text:
            continue
        src_l = str(src).lower()
        if src_l.endswith('.poly'):
            polygons = _extract_polygons_from_poly(text)
        else:
            polygons = _extract_polygons_from_kml(text)
        if not polygons:
            continue
        for pg in polygons:
            try:
                obs = _convert_polygon_to_obstacle(
                    pg,
                    origin_lat,
                    origin_lon,
                    origin_alt,
                    hazard_floor_m=hazard_floor_m,
                    hazard_ceiling_m=hazard_ceiling_m,
                    default_height_m=default_height_m,
                    metadata={"source": src, "label": pg.get("name")},
                )
                obstacles.append(obs)
            except Exception:
                continue
    return obstacles


__all__ = ["fetch_mission_planner_hazards"]
