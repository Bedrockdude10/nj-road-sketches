"""OSM, read and drawn: an area's cached OSM with a proposal (.osc) applied, as the world JSON
scripts/blender/blender_scene.py `--build` reads.

Everything drawn is something OSM maps, placed where OSM puts it:
  carriageway   a street's `area:highway` polygons where it has them - the street as built -
                else half each way's `width` either side of it. Every marking below is laid from
                the way's `width` (the way runs down the middle of its carriageway), never from a
                kerb, and then kept on that surface: paint stops at the kerb. The band at the kerb
                - a shoulder's hatching, a cycle lane's green - runs on out to the kerb as built,
                taking up whatever `width` leaves there, so the lanes hold their widths
  bike lanes    `cycleway[:<side>]=lane|track`, a band of `cycleway:<side>:width` inside that
                edge - green where `cycleway:<side>:surface:colour=green`, in skip bars with
                dotted edges where `cycleway:<side>:crossing:markings=dashes` - then
                `cycleway:<side>:buffer`, with a bollard every BOLLARD_SPACING_M down its centre
                where `cycleway:<side>:separation:*=flex_post|bollard`;
                `cycleway:<side>:oneway=no` adds the dashed yellow divider down its middle;
                a `lane` (not a `track`) gets MUTCD's bicycle symbol and arrow at the start of
                each block (Reader.markings_all)
  shoulder      `shoulder=both|left|right|yes`, or `shoulder:<side>=yes`; `:width` at the edge; where
                `shoulder:<side>:markings=hatched` (a project convention), hatched from its inner
                line out to the kerb as built; its edge line solid where untagged, dotted where
                `dotted` (a driveway), none where `hatched` or `no`
  parking      `parking:<side>=lane`, an edge line `parking:<side>:width` inside that edge;
                where `parking:<side>:markings=yes`, its `parking:<side>:capacity` stalls marked,
                in equal stalls along each run of parked pieces joined end to end
                `street_side` bays paved beside the carriageway, `on_kerb` parking on the
                pavement beyond it, `half_on_kerb` half on each (Reader.street_parking)
  lane lines    white where two `lanes` running the same way meet, the travel way shared
                equally among all of them unless `width:lanes` places them; broken, solid where
                `change:lanes` keeps traffic from crossing; none where `lane_markings=no`;
                each ends at the stop bar of the lanes beside it (Reader.on_carriageway)
  centre line   two-way ways with 2+ lanes, or with `overtaking*` or `lane_markings=yes` tagged
                (has_centre_line), unless `lane_markings=no` - so where it stops is
                where the way is split and tagged, never decided here, but it ends at a stop bar
                (Reader.on_carriageway). It never jumps where the way is split: it tapers to the
                next piece's (Reader.stripe_centres). Double yellow where
                `overtaking[:forward|:backward]=no`, dashed where `=yes`; untagged, double yellow
                within a taper length (taper_rate) of a yellow flush median (MUTCD 3B.10,
                Reader.stripe_centres), dashed elsewhere; where it runs into a flush median's
                tip (Reader.stripe_centres). Where the
                backward lanes meet the forward ones - the lanes equal, or as `width:lanes` has
                them, so off the way beside a turn lane - see Reader.cross_section
  cycle crossings `highway=cycleway` + `cycleway=crossing` ways: a band of their `width`, green
                where `surface:colour=green`; where `crossing:markings=dashes`, edged in
                CROSSBIKE_DASH_M dots and the green in skip bars of the same pattern; a dashed
                yellow divider where `oneway=no`
  sidewalks     `footway=sidewalk` ways, and paved footpaths (_footpath), buffered to their
                `width`, concrete unless `surface=asphalt`
  crossings     `footway=crossing` ways, painted as their `crossing:markings` says, on the
                carriageway only: two edge lines for `lines`/`dashes`/`dots`, bars for `zebra`,
                both for `ladder`; any other kind - `yes` among them - drawn as zebra and counted;
                none of it on a solid area, which is painted over it (a curb extension)
  markings      `road_marking=stop_line` bars (STOP_BAR_M wide) across the lanes they cover, none on a solid area, `road_marking=restriction`
                hatched areas - filled solid in their `colour`, edged white, where
                `pattern=solid` (a painted curb extension); neither on a bikeway, lane or buffer
  lane arrows   `turn:lanes[:forward|:backward]`: in each lane, MUTCD's arrow for its `left`,
                `through` and `right` - two to a run of ways with the same indications up to a
                junction, one at each end, held clear of what crosses the lane (Reader.markings_all)
  transitions   a `placement=transition` way (wiki Key:placement) interpolates every width of
                its section from the piece before to the piece after, on an S-curve; every
                other way's layout is constant along it, as its tags are
  kerbs         `barrier=kerb` ways, at the height their `kerb` / `kerb:height` says, and a
                dark red detectable warning pad behind each `tactile_paving=yes` one
  paved ground  driveways, parking aisles, `amenity=parking` areas and `highway=*` areas
                (src/sources/osm_context.py:is_highway_area) - except `parking=lane`
                areas, which are on the carriageway and drawn as their marked outline - and
                a lowered kerb's driveway mouth (Reader.mouths), and any mapped driveway
                surface (`area:highway=service` + `service=driveway`)
  buildings     their footprints, at `height` / `building:levels`
  surface       a street, its `area:highway`, paved ground or an unpaved path is drawn in its
                `surface`'s material (SURFACE_MATERIAL): concrete, gravel, dirt, else asphalt
  turn boxes    `area:highway=cycleway` + `cycleway=two_stage_box` areas (MUTCD 9E.11): green,
                outlined in white, a bicycle symbol and a through arrow into the bikeway; the
                track's divider stops at the box
  bollards      `barrier=bollard`: a post at a node, and along a way (a row) one at each end
                and evenly between, at most BOLLARD_SPACING_M apart

Where OSM records no width, DEFAULT_WIDTHS_M stands in, and every use of it is counted in
`stats` so a render says how much of it is OSM and how much is the fallback.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import osmnx as ox
import pyproj
import shapely
import shapely.affinity
from shapely import STRtree, unary_union
from shapely.affinity import scale as _mirror
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, nearest_points, split, substring

from src.sources.osm_change import OsmChange, load_change
from src.sources.osm_context import SNAPSHOT_AREAS, osm_layers
from src.standards import FIGURES, TO_SI, in_unit, si
from src.turning import Edge
from src.turning import centre as edges_meet

FT_TO_M = TO_SI["ft"]
WGS84, NJ_STATE_PLANE_FT = "EPSG:4326", "EPSG:3424"   # NAD83(HARN) / New Jersey (ftUS)

# What each `surface` value (wiki Key:surface) is drawn in - its material, and the texture
# src/render/theme.py fetches for it. Any other value, or none, is asphalt.
SURFACE_MATERIAL = {**dict.fromkeys(("concrete", "concrete:plates", "concrete:lanes"), "concrete"),
                    **dict.fromkeys(("gravel", "fine_gravel", "compacted", "pebblestone"), "gravel"),
                    **dict.fromkeys(("unpaved", "ground", "dirt", "earth", "mud", "sand"), "dirt")}
UNPAVED = ("gravel", "dirt")
ON_FOOT = ("footway", "pedestrian", "path", "track", "bridleway")

# Vehicular highway values (wiki Key:highway, "Roads" and "Link roads"), plus non-driveway service.
CARRIAGEWAY = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
               "residential", "living_street", "service", "motorway_link", "trunk_link",
               "primary_link", "secondary_link", "tertiary_link", "busway"}


def is_street(tags: dict) -> bool:
    """A carriageway that is a street - a junction is where two of them meet - and not a
    `highway=service` way: a driveway, alley or parking aisle leaves a street, it does not cross it."""
    return tags.get("highway") in CARRIAGEWAY and tags.get("highway") != "service"

# Every figure below is declared in standards.toml, with its source and status; read in SI.
# NOT OSM: what is drawn where a way carries no width tag. Counted every time it is used.
DEFAULT_WIDTHS_M = {"lane": si("lane.width"), "service": si("default_width.service"),
                    "cycleway": si("cycleway.width"), "parking": si("parking.lane_depth"),
                    "sidewalk": si("default_width.sidewalk"), "crossing": si("default_width.crossing"),
                    "shoulder": si("default_width.shoulder")}
DEFAULT_BUILDING_HEIGHT_M = si("building.default_height")
# A kerb's reveal above the gutter by `kerb=*`, where `kerb:height` is absent; a curb ramp's.
KERB_HEIGHT_M = {"raised": si("kerb.raised"), "regular": si("kerb.raised"), "rolled": si("kerb.rolled"),
                 "lowered": si("kerb.lowered"), "flush": si("kerb.flush"), "apron": si("kerb.apron")}
RAMP_HEIGHT_M = si("kerb.ramp")
TACTILE_DEPTH_M, RAMP_WIDTH_M = si("tactile.depth"), si("tactile.width")
SIGNAL_CLEARANCE_M = si("signal.clearance")
STATION_STEP_M, CHUNK_M = si("numerical.station_step"), si("numerical.chunk")
CENTRE_PAIR_OFFSET_M = si("line.double_offset")
LINE_M = si("line.width")
DASH_M, DASH_CYCLE_M = si("line.dash"), si("line.dash_cycle")
STOP_BAR_M = si("stop_line.width")
BOLLARD_SPACING_M = si("bollard.spacing")
CROSSBIKE_DASH_M = si("line.dot")
STALL_WIDTH_M, STALL_BODY_M, DIAGONAL_DEG = si("stall.width"), si("stall.length"), si("stall.diagonal_angle")
PARALLEL_STALL_M = si("stall.parallel_length")
SYMBOL_LENGTH_M, SYMBOL_WIDTH_M = si("symbol.length"), si("symbol.width")
TURN_ARROW_CLEAR_M, TURN_ARROW_STEP_M = si("arrow.clearance"), si("arrow.search_step")
ZEBRA_BAR_M = si("crosswalk.bar_width")
HATCH_ANGLE_DEG, HATCH_SPACING_M = si("hatch.angle"), si("hatch.spacing")
HATCH_WIDE_MPH = si("hatch.wide_speed")
SEAM_M, TANGENT_M = si("numerical.seam"), si("numerical.tangent_probe")
SEARCH_STEP_M = si("numerical.search_step")
# The `colour`s a `road_marking=restriction` area is hatched in other than white, and those a
# `pattern=solid` one is filled in (tan: NYC's painted curb extension), each its own channels.
HATCH_COLOURS = ("yellow", "blue")
FILL_COLOURS = ("tan",)
# EVERY PAINT CHANNEL, and how it is drawn - the one table: the reader writes them and keeps them
# on the street (Reader.on_carriageway), and the world JSON carries the table to
# scripts/blender/blender_scene.py, which draws each channel by it. (kind, paint, width figure):
# a `line` is a stripe along each polyline and a `stroke` one between a line's two ends, at the
# stripe layer; a `fill` is coloured pavement under the stripes; a `mark` a symbol, on them.
PAINT = {
    "lane_lines": ("line", "white", "line.width"),
    "bike_lane_contraflow_lines": ("line", "yellow", "line.width"),     # centre lines, dividers
    "bike_lane_edge_lines": ("line", "white", "line.width"),
    "parking_edge_lines": ("line", "white", "line.width"),
    "lane_narrowing_edge_lines": ("line", "white", "line.width"),       # hatching's outline, edges
    "turn_box_edge_lines": ("line", "white", "line.width"),
    "cycle_crossing_edge_lines": ("line", "white", "line.width"),
    "cycle_crossing_divider_lines": ("line", "yellow", "line.width"),
    **{f"{c}_hatch_edge_lines": ("line", c, "line.width") for c in HATCH_COLOURS},
    "lane_narrowing_hatch_lines": ("stroke", "white", "hatch.stroke_width"),
    "lane_narrowing_hatch_wide_lines": ("stroke", "white", "hatch.stroke_width_wide"),
    **{f"{c}_hatch_stroke_lines": ("stroke", c, "hatch.stroke_width") for c in HATCH_COLOURS},
    "parking_stall_divider_lines": ("stroke", "white", "line.width"),
    "bike_lane_surface_polygons": ("fill", "green", None),
    "cycle_crossing_surface_polygons": ("fill", "green", None),
    "turn_box_surface_polygons": ("fill", "green", None),
    **{f"{c}_fill_polygons": ("fill", c, None) for c in FILL_COLOURS},
    "speed_reduction_polygons": ("mark", "white", None),
    "bike_lane_symbol_polygons": ("mark", "white", None),
    "lane_arrow_polygons": ("mark", "white", None),
}
# Every surface, by its material and level - `road` the carriageway's top, `kerb` a sidewalk's -
# carried to Blender the same way. A street's surface is `pavement_<material>` but for asphalt.
SURFACES = {"pavement": ("asphalt", "road"),
            **{f"pavement_{m}": (m, "road") for m in ("concrete", "gravel", "dirt")},
            "sidewalks": ("concrete", "kerb"), "sidewalks_asphalt": ("asphalt", "kerb"),
            "truck_aprons": ("concrete", "apron")}
# Parking restrictions that forbid parking in a bay (wiki Street parking, "Restrictions").
PROHIBITIONS = ("no_parking", "no_standing", "no_stopping")
# Street parking positions off the carriageway (wiki Street_parking, "Parking position").
OFF_CARRIAGEWAY = ("street_side", "on_kerb", "half_on_kerb")

_WIDTH = re.compile(r"""^\s*(?:(?P<ft>\d+(?:\.\d+)?)\s*'\s*(?:(?P<in>\d+(?:\.\d+)?)\s*")?
                       |(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>m|ft)?)\s*$""", re.VERBOSE)


def width_m(value: str | None) -> float | None:
    """An OSM width in metres: `3`, `3.5 m`, `12 ft`, `7'8"` (wiki Key:width). None if absent or
    unreadable."""
    if not value:
        return None
    match = _WIDTH.match(value.split(";")[0])
    if match is None:
        return None
    if match["ft"] is not None:
        return (float(match["ft"]) + float(match["in"] or 0) / 12) * FT_TO_M
    return float(match["num"]) * (FT_TO_M if match["unit"] == "ft" else 1.0)


def sided(tags: dict, key: str, side: str, rest: str = "") -> str | None:
    """`<key>:<side><rest>`, else `<key>:both<rest>`: a key OSM tags per side of a way (wiki
    Street parking, Key:cycleway, Key:shoulder)."""
    return tags.get(f"{key}:{side}{rest}") or tags.get(f"{key}:both{rest}")


def shoulder(tags: dict, side: str) -> str | None:
    """Whether `side` ("left"/"right", in the way's drawing direction) has a shoulder: "yes", "no",
    or None where nothing says (wiki Key:shoulder, standards.toml [tag.shoulder]). A sided key
    (`shoulder:<side>`, else `shoulder:both`) is the most specific and wins. The bare `shoulder`
    says both sides, one side, or neither; a generic `yes` is both sides on a two-way way, and on a
    oneway only the side traffic keeps to (right for `oneway=yes`, left for `-1`), the other unsaid."""
    found = sided(tags, "shoulder", side)
    if found in ("yes", "no"):
        return found
    key = tags.get("shoulder")
    if key == "both":
        return "yes"
    if key in ("left", "right"):
        return "yes" if key == side else "no"
    if key == "no":
        return "no"
    if key == "yes":
        oneway = tags.get("oneway")
        if oneway == "yes":
            return "yes" if side == "right" else None
        if oneway == "-1":
            return "yes" if side == "left" else None
        return "yes"
    return None


def shoulder_width(tags: dict, side: str) -> float | None:
    """`side`'s shoulder width in metres as tagged: `shoulder:<side>:width` (else
    `shoulder:both:width`), else a bare `shoulder:width` for both sides. None where OSM says nothing."""
    found = width_m(sided(tags, "shoulder", side, ":width"))
    return found if found is not None else width_m(tags.get("shoulder:width"))


def is_oneway(tags: dict) -> bool:
    return tags.get("oneway") in ("yes", "-1")


def tagged_width(tags: dict) -> float | None:
    """A way's kerb-to-kerb width as OSM tags it: `width`, else `width:carriageway`."""
    return width_m(tags.get("width")) or width_m(tags.get("width:carriageway"))


def _tagged_half(tags: dict) -> float | None:
    """Half a neighbour's tagged width, or None where it tags none (an untagged width is the
    section summed - wider where parking is - not a measurement, so it does not taper)."""
    width = tagged_width(tags)
    return width / 2 if width else None


def width_or_default(tags: dict, key: str, default: str) -> tuple[float, bool]:
    """`key`'s width, else DEFAULT_WIDTHS_M[default] - and whether OSM gave it."""
    found = width_m(tags.get(key))
    return (found, True) if found is not None else (DEFAULT_WIDTHS_M[default], False)


def crossing_markings(tags: dict) -> str | None:
    """How a crossing is painted: its `crossing:markings`, else `zebra` where `crossing` says it is
    marked (`marked`, `zebra`, `uncontrolled`); None where nothing says."""
    return tags.get("crossing:markings") or (
        "zebra" if tags.get("crossing") in ("marked", "zebra", "uncontrolled") else None)


def tangent(line: LineString, s: float) -> np.ndarray:
    """`line`'s unit direction at station `s`, taken across TANGENT_M either side."""
    a = np.asarray(line.interpolate(max(s - TANGENT_M, 0.0)).coords[0])
    b = np.asarray(line.interpolate(min(s + TANGENT_M, line.length)).coords[0])
    return (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)


class LocalFrame:
    """WGS84 -> local metres about the area's centre, through NJ State Plane."""

    def __init__(self, bbox: tuple[float, float, float, float]):
        self._to_ft = pyproj.Transformer.from_crs(WGS84, NJ_STATE_PLANE_FT, always_xy=True)
        west, south, east, north = bbox
        self.origin_ft = self._to_ft.transform((west + east) / 2, (south + north) / 2)

    def line(self, coords_wgs84: list) -> LineString | None:
        if not coords_wgs84 or len(coords_wgs84) < 2:
            return None
        xs, ys = self._to_ft.transform(*zip(*coords_wgs84, strict=True))
        ox, oy = self.origin_ft
        return LineString([((x - ox) * FT_TO_M, (y - oy) * FT_TO_M)
                           for x, y in zip(xs, ys, strict=True)])

    def point(self, lon: float, lat: float) -> list[float]:
        x, y = self._to_ft.transform(lon, lat)
        return [(x - self.origin_ft[0]) * FT_TO_M, (y - self.origin_ft[1]) * FT_TO_M]

    def wgs84(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Local metres back to (lon, lat), rounded to OSM's 7 decimal places."""
        lon, lat = self._to_ft.transform(x_m / FT_TO_M + self.origin_ft[0],
                                         y_m / FT_TO_M + self.origin_ft[1],
                                         direction=pyproj.enums.TransformDirection.INVERSE)
        return round(lon, 7), round(lat, 7)


def _rings(geometry: BaseGeometry) -> list[list[list[float]]]:
    parts = getattr(geometry, "geoms", [geometry])
    return [[list(p) for p in part.exterior.coords]
            for part in parts if isinstance(part, Polygon) and not part.is_empty]


def line_parts(geometry: BaseGeometry) -> list[list[list[float]]]:
    parts = getattr(geometry, "geoms", [geometry])
    return [[list(p) for p in part.coords]
            for part in parts if isinstance(part, LineString) and len(part.coords) >= 2]


def _strip(line: LineString, half_m: float) -> list[list[list[float]]]:
    """`line` widened to `half_m` either side, as hole-free rings. Blender extrudes a ring's
    outline only, so a closed sidewalk around a block, buffered whole, would pave the block it
    encloses; a line whose strip has a hole is drawn as its two halves instead."""
    strip = line.buffer(half_m, cap_style="flat")
    parts = getattr(strip, "geoms", [strip])
    if all(not part.interiors for part in parts if isinstance(part, Polygon)):
        return _rings(strip)
    if len(line.coords) < 3:
        return _rings(strip)
    middle = len(line.coords) // 2
    return (_strip(LineString(line.coords[:middle + 1]), half_m)
            + _strip(LineString(line.coords[middle:]), half_m))


def heading(v: np.ndarray) -> float:
    """A direction's angle anticlockwise from east, in [0, 2pi)."""
    return math.atan2(v[1], v[0]) % (2 * math.pi)


def vertex_stations(line: LineString | np.ndarray) -> np.ndarray:
    """Each vertex's distance along `line` - a node's station on its way."""
    xy = np.asarray(line.coords if isinstance(line, LineString) else line)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def street_of(tags: dict) -> str | None:
    """Which street a way is part of: its `name`, else its `ref` (NJ 31 through Pennington has only a
    `ref`, and every piece it is split into is the one street); None for a way with neither. The one
    answer: everything that asks which street a way is, asks this."""
    return tags.get("name") or tags.get("ref")


def street_key(way: dict) -> str:
    """street_of as a key, else the way itself: for what must tell two unnamed streets apart (a
    junction's legs, whose kerb a kerb is)."""
    return street_of(way["tags"]) or f"way {way['id']}"


@dataclasses.dataclass(eq=False)
class Leg:
    """The run of street ways out of a junction, node by node, to the next junction or a dead end."""
    junction: int
    street: str
    steps: list[tuple[int, int]]      # (way id, node index), from the junction out
    nodes: list[int]
    xy: np.ndarray
    d: np.ndarray                     # each step's distance out from the junction along the leg
    end: int | None                   # the junction it reaches; None at a dead end
    outbound: bool = False            # a oneway's traffic only leaves the junction along it
    inbound: bool = False             # a oneway's traffic only comes into the junction along it

    @property
    def length(self) -> float:
        return float(self.d[-1])

    def direction(self) -> np.ndarray | None:
        """The leg's first segment out of the junction, as a unit vector."""
        ahead = np.flatnonzero(self.d > 0)
        if not len(ahead):
            return None
        out = self.xy[ahead[0]] - self.xy[0]
        return out / np.linalg.norm(out)

    def line(self) -> LineString:
        keep = np.concatenate([[True], np.diff(self.d) > 0])
        return LineString(self.xy[keep])

    def dark(self, reach: float, stations: dict[int, np.ndarray]) -> list[tuple[int, float, float]]:
        """(way, from, to) stations of each way the leg covers from the junction out to `reach`."""
        out = []
        for k in range(len(self.steps) - 1):
            (way, i), (other, j) = self.steps[k], self.steps[k + 1]
            if way != other or self.d[k + 1] == self.d[k]:
                continue
            if self.d[k] >= reach:
                break
            a, b = stations[way][i], stations[way][j]
            t = min(1.0, (reach - self.d[k]) / (self.d[k + 1] - self.d[k]))
            end = a + (b - a) * t
            out.append((way, min(a, end), max(a, end)))
        return out


class StreetGraph:
    """The area's one street graph. Every carriageway way (CARRIAGEWAY) by the nodes it has, and
    OSMnx's graph of the streets among them (is_street; nothing fetched - built from these ways):
    each street segment both ways, simplified to one edge per run between its endpoints
    (osmnx.simplify_graph). A junction is a node where 3+ streets meet
    (osmnx.stats.count_streets_per_node); a leg is the run of street out of one."""

    def __init__(self, roads: list[dict], frame: LocalFrame):
        self.ways: dict[int, dict] = {}
        self.streets: dict[int, dict] = {}
        self.lines: dict[int, LineString] = {}
        self.stations: dict[int, np.ndarray] = {}            # each way's vertex stations
        self.on_node: dict[int, list[tuple[int, int]]] = defaultdict(list)   # node -> (way, index)
        self.node_xy: dict[int, np.ndarray] = {}
        for way in roads:
            line = frame.line(way.get("coords_wgs84") or [])
            node_ids = way.get("node_ids") or []
            if way["tags"].get("highway") not in CARRIAGEWAY or line is None or len(node_ids) != len(line.coords):
                continue
            self.ways[way["id"]], self.lines[way["id"]] = way, line
            self.stations[way["id"]] = vertex_stations(line)
            if is_street(way["tags"]):
                self.streets[way["id"]] = way
            for i, (node, xy) in enumerate(zip(node_ids, line.coords, strict=True)):
                self.on_node[node].append((way["id"], i))
                self.node_xy[node] = np.asarray(xy)
        self._legs: dict[int, list[Leg]] = {}

    def on_street(self, node: int) -> list[tuple[int, int]]:
        """(way, index) of each street way through `node`."""
        return [(way, i) for way, i in self.on_node.get(node, []) if way in self.streets]

    def onward(self, way_id: int, end: int) -> tuple[int, int] | None:
        """The way that carries `way_id` on past its `end` (0 or -1), and its own end there (0 or
        -1): the one other way of the same street ending there (through a junction) - one `name`,
        or one `ref` where unnamed (a state route mapped by its number alone) - else the one other
        carriageway at a node no third one touches - a street that changes its name there, or two
        unnamed pieces of one; to a street, a driveway or other non-street there is no third. None
        where neither is."""
        way = self.ways[way_id]
        node, street = way["node_ids"][end], street_of(way["tags"])
        at_end = [(o, 0 if i == 0 else -1) for o, i in self.on_node[node]
                  if o != way_id and i in (0, len(self.ways[o]["node_ids"]) - 1)]
        same = [(o, e) for o, e in at_end if street and street_of(self.ways[o]["tags"]) == street]
        if len(same) == 1:
            return same[0]
        others = {o for o, _i in self.on_node[node] if o != way_id
                  and (o in self.streets or way_id not in self.streets)}
        carried = [(o, e) for o, e in at_end if o in others]
        if len(others) == 1 and carried:
            return carried[0]
        return None

    def beyond(self, way_id: int) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """At each end of the way, the point TANGENT_M into the way that carries on from it
        (onward), else None - what Stations spans the join with."""
        out = []
        for end in (0, -1):
            on = self.onward(way_id, end)
            if on is None:
                out.append(None)
                continue
            other = self.lines[on[0]]
            at = min(TANGENT_M, other.length)
            out.append(other.interpolate(at if on[1] == 0 else other.length - at).coords[0])
        return out[0], out[1]

    @functools.cached_property
    def _simplified(self) -> tuple[set[int], dict[tuple[int, int], list[int]], dict]:
        """The junctions; (endpoint, the next node out of it) -> the simplified edge's nodes from
        there; and (from node, to node) -> each (street way, from index, to index) that segment is."""
        segments: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for way_id, way in self.streets.items():
            for i, (a, b) in enumerate(itertools.pairwise(way["node_ids"])):
                segments[a, b].append((way_id, i, i + 1))
                segments[b, a].append((way_id, i + 1, i))
        used = list(dict.fromkeys(node for pair in segments for node in pair))
        nodes = gpd.GeoDataFrame({"x": [self.node_xy[n][0] for n in used], "y": [self.node_xy[n][1] for n in used]},
                                 index=used, geometry=[Point(self.node_xy[n]) for n in used])
        edges = gpd.GeoDataFrame({"u": [a for a, _b in segments], "v": [b for _a, b in segments], "key": 0},
                                 geometry=[LineString([self.node_xy[a], self.node_xy[b]]) for a, b in segments]
                                 ).set_index(["u", "v", "key"])
        graph = ox.simplify_graph(ox.convert.graph_from_gdfs(nodes, edges), remove_rings=False, track_merged=True)
        junctions = {node for node, count in ox.stats.count_streets_per_node(graph).items() if count >= 3}
        paths = {(u, path[1]): path for u, v, data in graph.edges(data=True)
                 for path in [[u, *(b for _a, b in data.get("merged_edges", [(u, v)]))]]}
        return junctions, paths, segments

    @property
    def junctions(self) -> set[int]:
        return self._simplified[0]

    def legs(self, junction: int) -> list[Leg]:
        if junction not in self._legs:
            self._legs[junction] = [self._leg(junction, way, i, step) for way, i in self.on_street(junction)
                                    for step in (-1, 1) if 0 <= i + step < len(self.streets[way]["node_ids"])]
        return self._legs[junction]

    def around(self, junction: int) -> list[Leg]:
        """The junction's legs that leave it, anticlockwise from east."""
        return sorted((leg for leg in self.legs(junction) if leg.direction() is not None),
                      key=lambda leg: heading(leg.direction()))

    def spokes(self, node: int) -> list[tuple[np.ndarray, int]]:
        """Each carriageway's direction out of `node` along its first segment, and its way -
        anticlockwise from east: every road meeting there, a service road too, which `around`
        leaves out."""
        out = []
        for way, i in self.on_node.get(node, []):
            coords = np.asarray(self.lines[way].coords)
            for j in (i - 1, i + 1):
                if 0 <= j < len(coords) and (n := float(np.linalg.norm(coords[j] - coords[i]))) > 0:
                    out.append(((coords[j] - coords[i]) / n, way))
        return sorted(out, key=lambda spoke: heading(spoke[0]))

    def corners(self, junction: int) -> list[tuple[Leg, Leg]]:
        """Each corner of `junction`: a leg and the next one anticlockwise (around)."""
        legs = self.around(junction)
        return [(a, b) for a, b in zip(legs, legs[1:] + legs[:1], strict=True) if a is not b]

    def _leg(self, junction: int, way: int, i: int, step: int) -> Leg:
        """The leg out of `junction` along `way` from its node `i` the way `step` goes: the
        simplified edge it begins, as (way, node index) steps - a step at each way it changes on to."""
        junctions, paths, segments = self._simplified
        path = paths[junction, self.streets[way]["node_ids"][i + step]]
        steps = [(way, i)]
        for a, b in itertools.pairwise(path):
            on = segments[a, b]
            w, k, j = next((s for s in on if s[0] == steps[-1][0]), on[0])
            if steps[-1] != (w, k):
                steps.append((w, k))
            steps.append((w, j))
        end = path[-1] if path[-1] in junctions else None
        nodes = [self.streets[w]["node_ids"][k] for w, k in steps]
        xy = np.array([self.node_xy[n] for n in nodes])
        d = vertex_stations(xy)
        (way_a, i_a), (way_b, i_b) = steps[0], steps[min(1, len(steps) - 1)]
        oneway = self.streets[way_a]["tags"].get("oneway")
        with_way = way_a == way_b and i_b > i_a
        outbound = way_a == way_b and i_a != i_b and ((oneway == "yes" and with_way) or (oneway == "-1" and not with_way))
        inbound = way_a == way_b and i_a != i_b and oneway in ("yes", "-1") and not outbound
        return Leg(junction, street_key(self.streets[way_a]), steps, nodes, xy, d, end, outbound, inbound)


def is_corner(a: Leg, b: Leg) -> bool:
    """Whether two legs make a corner: `b` less than 180 degrees anticlockwise of `a` - the right
    turn from `a` into `b`."""
    out_a, out_b = a.direction(), b.direction()
    return float(out_a[0] * out_b[1] - out_a[1] * out_b[0]) > 0


def meeting(kerb: dict, line: LineString, way: dict, frame: LocalFrame) -> Point | None:
    """Where `way` meets a kerb way (`line`): at a node they share, else where it crosses it."""
    path = frame.line(way.get("coords_wgs84") or [])
    if path is None:
        return None
    nodes = set(kerb.get("node_ids") or [])
    shared = [c for n, c in zip(way.get("node_ids") or [], path.coords, strict=False) if n in nodes]
    if shared:
        return Point(shared[0])
    crossed = path.intersection(line)
    return None if crossed.is_empty else crossed if isinstance(crossed, Point) else crossed.centroid


def meets(kerb: dict, line: LineString, ways: list[dict], frame: LocalFrame) -> list[LineString]:
    """The `ways` that meet a kerb way (`line`) - at a node they share, or across it."""
    return [frame.line(way["coords_wgs84"]) for way in ways if meeting(kerb, line, way, frame) is not None]


class Stations:
    """Cross-sections along a centreline every STATION_STEP_M: each one's point and left normal.
    `before` / `after` are points on the way the line continues from / into, where there is one:
    an end's normal then spans the join, so two ways of one street share their end cross-section
    and a split draws as no seam."""

    def __init__(self, line: LineString, before=None, after=None, s: np.ndarray | None = None):
        """Every STATION_STEP_M along `line`, else at stations `s`."""
        self.s = s if s is not None else np.linspace(
            0.0, line.length, max(2, math.ceil(line.length / STATION_STEP_M) + 1))
        self.xy = np.array([line.interpolate(at).coords[0] for at in self.s])
        path = LineString([*([before] if before is not None else []), *line.coords,
                           *([after] if after is not None else [])])
        lead = math.dist(before, line.coords[0]) if before is not None else 0.0
        ahead = np.array([tangent(path, lead + at) for at in self.s])
        self.left = np.column_stack([-ahead[:, 1], ahead[:, 0]])

    def at(self, offsets: np.ndarray) -> np.ndarray:
        """The points at signed `offsets` (positive = left of the way's direction)."""
        return self.xy + self.left * offsets[:, None]

    def strips(self, inner: np.ndarray, outer: np.ndarray,
               part: slice = slice(None)) -> list[list[list[float]]]:
        """The band between two signed offset profiles (over the stations in `part`), as hole-free
        rings CHUNK_M long."""
        step = max(1, round(CHUNK_M / STATION_STEP_M))
        a, b, rings = self.at(inner)[part], self.at(outer)[part], []
        for i in range(0, len(a) - 1, step):
            j = min(i + step, len(a) - 1) + 1
            polygon = Polygon([*a[i:j].tolist(), *b[i:j][::-1].tolist()])
            rings += _rings(polygon if polygon.is_valid else polygon.buffer(0))
        return rings

    def line(self, offsets: np.ndarray, part: slice = slice(None)) -> list[list[float]]:
        return self.at(offsets)[part].tolist()


class Reader:
    def __init__(self, frame: LocalFrame, areas: dict[str | None, list[Polygon]], graph: StreetGraph):
        self.frame = frame
        self.graph = graph
        # Each street's `area:highway` polygons, by name: the street as built, where it is mapped.
        self.areas = areas
        self._own: dict[str, BaseGeometry] = {}
        self.hatched: list[tuple[Polygon, str | None]] = []   # (area, street): hatch_all draws them
        # restriction areas hatched in a colour other than white, by HATCH_COLOURS colour
        self.hatched_coloured: dict[str, list[Polygon]] = defaultdict(list)
        # restriction areas filled solid (`pattern=solid`), by FILL_COLOURS colour
        self.filled: dict[str, list[Polygon]] = defaultdict(list)
        self.parking: list[dict] = []        # marked parking lanes, piece by piece: stall_all draws them
        self.parked: list[Polygon] = []      # every strip a car may stand in, marked or not
        # every bikeway's lane and buffer along a street, green or not, dotted or not; whether it is a
        # track (`cycleway=track`, wiki: separated from the road), and whether traffic crosses it there
        # (`cycleway:<side>:crossing:markings=dashes`)
        self.bike_along: list[tuple[Polygon, bool, bool]] = []
        self.bike_crossings: list[Polygon] = []   # every cycle crossing and turn box: traffic drives across it
        # each way's lane boundaries, signed offsets (left positive) at its Stations: every lane's left
        # edge, lanes counted left to right, then the last lane's right edge
        self.lane_bounds: dict[int, list[np.ndarray]] = {}
        self.aprons: list[Polygon] = []      # each truck apron's outline (kerb): cut out of the paint
        self._way: dict = {}                 # the way being drawn
        # Each named street's centrelines and widest carriageway: what its hatching is struck along.
        self.street_lines: dict[str, list[LineString]] = defaultdict(list)
        self.street_width: dict[str, float] = defaultdict(float)
        self.street_mph: dict[str, float] = defaultdict(float)     # its highest posted `maxspeed`
        self.crosswalk_bands: list[BaseGeometry] = []   # kept clear of other paint (on_carriageway)
        self.turn_boxes: list[Polygon] = []              # likewise, bar their own markings
        self.stop_bars: list[BaseGeometry] = []          # what a lane's arrows are held clear of
        # each laid stop bar's hold (Held): what the centre and lane lines end at
        self.held: list[Held] = []
        # centre lines, deferred until all are read (stripe_centres)
        self.centres: list[tuple[tuple[int, str | None, bool], dict, LineString]] = []
        self.turns: list[dict] = []          # turn:lanes, piece by piece: markings_all draws them
        self.bike_lanes: list[dict] = []     # cycleway=lane, piece by piece: markings_all draws them
        # Per road way: (id, street, {channel: (first, end) index of its paint}, carried across)
        self.paint_of: list[tuple[int, str | None, dict[str, tuple[int, int]], bool]] = []
        self._transition: tuple[dict, dict, float, float] | None = None   # this way's, if one
        # Per road way drawn (road): its surface - what a crossing is painted on.
        self.road_surfaces: dict[int, list[Polygon]] = {}
        self.edges: dict[int, tuple[Stations, np.ndarray, np.ndarray]] = {}
        self.stats: Counter[str] = Counter()
        self.out: dict[str, list] = {
            **{key: [] for key in (*PAINT, *SURFACES)}, "buildings": [], "kerbs": [], "paved_surfaces": [],
            "surveyed_crossings": [], "tree_points": [], "props": [], "tactile_paving_polygons": []}

    def width(self, tags: dict, key: str, default: str) -> float:
        found, from_osm = width_or_default(tags, key, default)
        self.stats[f"{default} width {'from OSM' if from_osm else 'DEFAULTED'}"] += 1
        return found

    def shoulder_m(self, tags: dict, side: str) -> float:
        found = shoulder_width(tags, side)
        self.stats[f"shoulder width {'from OSM' if found is not None else 'DEFAULTED'}"] += 1
        return DEFAULT_WIDTHS_M["shoulder"] if found is None else found

    def transition(self, way: dict) -> tuple[dict, dict, float, float] | None:
        """For a `placement=transition` way (wiki Key:placement: the street's layout changes along
        it, from the way before to the way after): the tags of the first piece of the same street
        that is not a transition on each side - as seen from this way, its left and right swapped
        where the run turns round - how far along the whole transition run this way starts, and
        the run's length. Ways split inside one transition (at a driveway) are one run; each piece
        carries on into the next as StreetGraph.onward has it."""
        if way["tags"].get("placement") != "transition":
            return None
        ends, lengths = [], []
        for end in (0, -1):
            current, at, flipped, walked = way["id"], end, False, 0.0
            while True:
                on = self.graph.onward(current, at)
                if on is None or on[0] == way["id"]:
                    ends.append(None)
                    break
                other, other_end = on
                # turned round where both pieces start, or both end, at the shared node
                flipped ^= (other_end == 0) == (at == 0)
                tags = self.graph.ways[other]["tags"]
                if tags.get("placement") != "transition":
                    ends.append(self._seen_from(tags, flipped))
                    break
                walked += self.graph.lines[other].length
                current, at = other, -1 if other_end == 0 else 0
            lengths.append(walked)
        if None in ends:
            self.stats["transitions with no plain piece at an end: drawn as tagged"] += 1
            return None
        return ends[0], ends[1], lengths[0], lengths[0] + self.graph.lines[way["id"]].length + lengths[1]

    def _seen_from(self, tags: dict, turned: bool) -> dict:
        """A piece's tags as seen from the way being drawn: its left and right swapped where `turned`
        (the two pieces start, or both end, at the shared node), with `_reversed` marking that."""
        return {_flip(k): v for k, v in tags.items()} | {"_reversed": "yes"} if turned else dict(tags)

    def along(self, own: float, theirs, stations: Stations) -> np.ndarray:
        """`own` at every station - a way's layout is constant along it, as its tags are - except
        on a `placement=transition` way, where each value runs from the piece before's
        (`theirs(tags)`) to the piece after's on an S-curve along the transition run. On any other
        way a width never steps where the way is split: within half a taper (taper_rate; MUTCD 2009
        3B.10 03) of an end that the same street carries on from - not at a junction, nor into a
        transition way - it shifts straight to the midpoint of the two values. A width tapers only
        where both pieces have the feature (a carriageway: both tag `width`; parking: parked the same
        way); a feature's untagged width is its default."""
        out = np.full(len(stations.s), own, dtype=float)
        if self._transition is None:
            way_id, length = self._way["id"], stations.s[-1]
            for end in (0, -1):
                on = self.graph.onward(way_id, end)
                if on is None or self.graph.ways[on[0]]["tags"].get("placement") == "transition":
                    continue
                if self.graph.ways[way_id]["node_ids"][end] in self.graph.junctions:
                    continue
                other, other_end = on
                there = theirs(self._seen_from(self.graph.ways[other]["tags"], (other_end == 0) == (end == 0)))
                if there is None or abs(there - own) < 1e-9:
                    continue
                half = min(abs(there - own) / 2 / taper_rate(self._way["tags"]), length / 2)
                if half <= 0:
                    continue
                d = stations.s if end == 0 else length - stations.s
                out += ((own + there) / 2 - own) * np.clip(1 - d / half, 0, 1)
            return out
        before, after, start, run = self._transition
        a, b = theirs(before), theirs(after)
        a = own if a is None else a
        b = own if b is None else b
        if run > 0:
            out[:] = a + (b - a) * ease((start + stations.s) / run)
        return out

    def eased(self, tags: dict, key: str, default: str, stations: Stations, has) -> np.ndarray:
        """A width tag's value (else its default) at every station, eased into the neighbours' where
        `has(tags)` says the neighbour has the feature at all (along: a width never steps where a way
        is split, and an untagged neighbour width is its default)."""
        return self.along(self.width(tags, key, default),
                          lambda t: width_or_default(t, key, default)[0] if has(t) else None, stations)

    def drawn_at(self, node: int) -> list[tuple[int, int]]:
        """(way, index) of each road drawn (road) through `node`."""
        return [(way, i) for way, i in self.graph.on_node.get(node, []) if way in self.road_surfaces]

    def carriageway_width(self, tags: dict) -> float:
        width, source = carriageway_width_m(tags)
        self.stats[f"carriageway width {source}"] += 1
        return width

    def road(self, way: dict) -> None:
        tags = way["tags"]
        if way["id"] not in self.graph.ways or tags.get("area") == "yes":
            return
        if tags.get("service") in ("driveway", "parking_aisle"):
            return  # paved_surfaces draws these
        line = self.graph.lines[way["id"]]
        stations = Stations(line, *self.graph.beyond(way["id"]))
        self._way = way
        self._transition = self.transition(way)
        # The way runs down the middle of its carriageway (wiki Key:placement, the default), so
        # its edges are half its `width` either side, and every marking is laid from them.
        half = self.along(self.carriageway_width(tags) / 2,
                          lambda t: _tagged_half(t) if tagged_width(tags) is not None else None, stations)
        edges = {"left": half, "right": half}
        surface = stations.strips(-half, half)
        street = street_of(tags)
        if self.own_surface(street) is None or tags.get("highway") == "service":
            # where its street's own area is mapped (own_surface), the area is the pavement
            self.out[_pavement_key(tags)] += surface
        if street is not None:
            self.street_lines[street].append(line)
            self.street_mph[street] = max(self.street_mph[street], _mph(tags.get("maxspeed")))
            self.street_width[street] = max(self.street_width[street], carriageway_width_m(tags)[0])
        self.road_surfaces[way["id"]] = [Polygon(ring) for ring in surface]
        self.edges[way["id"]] = (stations, half, half)
        marks = {key: len(self.out[key]) for key in PAINT}
        centre = self.cross_section(tags, line, stations, edges)
        carried = any(k.startswith("cycleway:") and k.endswith(":crossing:markings") and v == "dashes"
                      for k, v in tags.items())
        if has_centre_line(tags):
            self.stripe_centre(tags, centre, (way["id"], street_of(tags), carried))
        self.paint_of.append((way["id"], street_of(tags),
                              {key: (marks[key], len(self.out[key])) for key in PAINT}, carried))

    def cross_section(self, tags: dict, line: LineString, stations: Stations,
                      edges: dict[str, np.ndarray]) -> LineString:
        """Draw the way's side features and return its centre line.

        Without `width:lanes` each side's shoulder, cycleway, buffer and parking are laid from its
        edge inward, every lane shares what is left equally, and the centre line is where the
        backward lanes meet the forward ones. With every lane's width (wiki Key:width:lanes,
        left to right) the section is laid IN ORDER from the edge whose side carries a cycleway
        (else the left): its cycleway, buffer and parking, then the lanes, then the far side's
        parking lane against the last lane, and its shoulder from there out - so the shoulder's
        hatching starts where the section ends wherever the widths are eased (a transition), never
        over a stall. A far side with a cycleway of its own is laid from its own edge."""
        lanes = _int(tags.get("lanes")) or 0
        widths = lane_widths(tags)
        backward = backward_lanes(tags, lanes)
        if len(widths) != lanes or None in widths:
            left, right = (self.kerbside(tags, stations, side, edges[side]) for side in ("left", "right"))
            # Every lane shares the travel way equally - nothing says otherwise without
            # `width:lanes` - so a two-way way's centre line is where its backward lanes meet its
            # forward ones: off the way where more run one way than the other (a turn lane), or
            # where the two sides' kerbside features differ. Lane j's left edge, counting lanes left
            # to right from 0; the last lane's right edge is `every[n]`. Untagged, n is lane_count's.
            n = lanes or lane_count(tags)
            every = [left - j * (left + right) / n for j in range(n + 1)]
            self.lane_bounds[self._way["id"]] = every
            if lanes < 1:
                return line
            oneway = is_oneway(tags)
            self.lane_lines(tags, stations, lanes, backward,
                            {j: every[j] for j in range(1, lanes) if oneway or j != backward})
            self.turn_lanes(tags, stations, lanes, backward, every)
            if oneway or not 0 < backward < lanes:
                return line
            return LineString(stations.line(every[backward]))
        def lane(i: int):
            def theirs(t: dict) -> float | None:
                values = lane_widths(t)[::-1] if t.get("_reversed") else lane_widths(t)
                return values[i] if len(values) == len(widths) and values[i] is not None else None
            return theirs
        widths = [self.along(w, lane(i), stations) for i, w in enumerate(widths)]
        anchor = "right" if has_cycleway(tags, "right") and not has_cycleway(tags, "left") else "left"
        far = "left" if anchor == "right" else "right"
        sign = 1 if anchor == "left" else -1
        inner = self.kerbside(tags, stations, anchor, edges[anchor])
        lane_edge = inner - sum(widths)
        leftmost = sign * inner + (sum(widths) if anchor == "right" else 0)
        lefts = [leftmost - sum(widths[:j]) for j in range(lanes + 1)]   # each lane's left edge
        self.lane_bounds[self._way["id"]] = lefts
        outer = lane_edge
        if sided(tags, "parking", far) == "lane":
            outer = lane_edge - self.parking_depth(tags, far, stations)
            self.out["parking_edge_lines"].append(stations.line(sign * lane_edge))
            self.stalls(tags, far, stations, sign * lane_edge, sign * outer)
        self.kerbside(tags, stations, far, edges[far], parking=False,
                      shoulder_from=None if has_cycleway(tags, far) else -outer)
        near = widths[:backward] if anchor == "left" else widths[backward:]
        self.lane_lines(tags, stations, lanes, backward,
                        {j: lefts[j] for j in range(1, lanes)
                         if is_oneway(tags) or j != backward})
        self.turn_lanes(tags, stations, lanes, backward, lefts)
        self.stats["cross-section laid by width:lanes (ways)"] += 1
        return LineString(stations.line(sign * (inner - sum(near))))

    def kerbside(self, tags: dict, stations: Stations, side: str, edge: np.ndarray,
                 parking: bool = True, shoulder_from: np.ndarray | None = None) -> np.ndarray:
        """Draw one side's shoulder, cycleway, its buffer (with its posts) and, if `parking`, its
        parking lane, edge inward, and return the travel way's edge on that side. The shoulder's
        inner line is `shoulder_from` where given (cross_section's far side), else its width in."""
        sign = 1 if side == "left" else -1
        # Every band is laid from `width`'s edge inward, so the lanes hold their widths; the one at
        # the kerb runs on out to the kerb as built (Reader.band). Parking off the carriageway
        # stands between the section and the kerb, so then no band is at it.
        at_kerb = sided(tags, "parking", side) not in OFF_CARRIAGEWAY
        edge = self.street_parking(tags, side, stations, edge)
        if shoulder(tags, side) == "yes":
            # A shoulder at the edge (wiki Key:shoulder), `shoulder:<side>:width` wide; hatched
            # where `shoulder:<side>:markings=hatched` - a project convention, as OSM has no tag
            # for painted hatching along a way.
            inner = (shoulder_from if shoulder_from is not None
                     else edge - self.along(self.shoulder_m(tags, side), lambda t: (
                         None if shoulder(t, side) != "yes" else
                         DEFAULT_WIDTHS_M["shoulder"] if (w := shoulder_width(t, side)) is None else w), stations))
            markings = tags.get(f"shoulder:{side}:markings")
            if markings == "hatched":
                self.hatched += [(part, street_of(tags))
                                 for part in self.band(tags, stations, side, inner, edge, at_kerb)]
            # The shoulder's inner line is its edge line: solid unless `markings` says otherwise. A
            # driveway opening is `dotted`, as the MUTCD keeps the edge line across a driveway
            # (3B.11(09)) and dots it through a conflict area (3B.11(10)); project convention. Where
            # `hatched` or `no`, none: the hatching's outline is the line.
            if markings not in ("hatched", "no"):
                edge_line = LineString(stations.line(sign * inner))
                self.out["lane_narrowing_edge_lines"] += (_dotted(edge_line) if markings == "dotted"
                                                          else line_parts(edge_line))
                self.stats["shoulder edge lines drawn (sides)"] += 1
            edge, at_kerb = inner, False
        section = kerb_section(tags, side)
        parked = parking and section.parking_m > 0
        if parked and section.cycleway_m and not section.cycleway_at_kerb:
            edge, parked, at_kerb = self.parking_lane(tags, side, stations, edge), False, False
        if section.cycleway_m:
            inner = edge - self.eased(tags, f"cycleway:{side}:width", "cycleway", stations,
                                      lambda t: has_cycleway(t, side))
            green = tags.get(f"cycleway:{side}:surface:colour") == "green"
            crossed = tags.get(f"cycleway:{side}:crossing:markings") == "dashes"
            edge_line = LineString(stations.line(sign * inner))
            track = cycleway(tags, side) == "track"
            lane = self.band(tags, stations, side, inner, edge, at_kerb)
            self.bike_along += [(part, track, crossed) for part in lane]
            if crossed:
                # Where traffic crosses the track the green is skipped and the edge dotted, in
                # the dotted line's pattern (MUTCD IA-14, as cited): bars across the whole lane,
                # cut from its band.
                if green:
                    bars = _union(_skip_bars(LineString(stations.line(sign * (edge + inner) / 2)),
                                             carriageway_width_m(tags)[0]))
                    self.out["bike_lane_surface_polygons"] += _rings(unary_union(lane).intersection(bars))
                self.out["bike_lane_edge_lines"] += _dotted(edge_line)
            else:
                if green:
                    self.out["bike_lane_surface_polygons"] += [ring for part in lane for ring in _rings(part)]
                self.out["bike_lane_edge_lines"] += line_parts(edge_line)
            if tags.get(f"cycleway:{side}:oneway") == "no":
                self.out["bike_lane_contraflow_lines"] += _dashes(
                    LineString(stations.line(sign * (edge + inner) / 2)))
            if cycleway(tags, side) == "lane":
                self.bike_lane(tags, side, stations, sign * (edge + inner) / 2, float(np.min(edge - inner)))
            edge = inner
            buffer = width_m(tags.get(f"cycleway:{side}:buffer"))
            if buffer:
                buffer = self.along(buffer, lambda t: width_m(t.get(f"cycleway:{side}:buffer")), stations)
                if any(v in ("flex_post", "bollard") for k, v in tags.items()
                       if k.startswith(f"cycleway:{side}:separation")):
                    posts = LineString(stations.line(sign * (edge - buffer / 2)))
                    self.out["props"] += [_bollard(posts.interpolate(at).coords[0])
                                          for at in np.arange(BOLLARD_SPACING_M / 2, posts.length, BOLLARD_SPACING_M)]
                self.bike_along += [(Polygon(ring), track, crossed) for ring in stations.strips(sign * (edge - buffer), sign * edge)]
                edge = edge - buffer
                buffer_line = LineString(stations.line(sign * edge))
                self.out["bike_lane_edge_lines"] += _dotted(buffer_line) if crossed else line_parts(buffer_line)
        if parked:
            edge = self.parking_lane(tags, side, stations, edge)
        return edge

    def band(self, tags: dict, stations: Stations, side: str, inner: np.ndarray, edge: np.ndarray,
             at_kerb: bool) -> list[Polygon]:
        """`side`'s band from `inner` out to `edge`. At the kerb it runs to the street as built
        instead: out to wherever its own street's `area:highway` ends, so whatever `width` leaves
        between the section and the kerb is the kerbmost band's, and none of it overhangs the
        kerb. Cast out a full carriageway width, which reaches past any kerb of this street;
        without an area, to `edge`."""
        sign = 1 if side == "left" else -1
        own = self.own_surface(street_of(tags)) if at_kerb else None
        if own is None:
            return [Polygon(ring) for ring in stations.strips(sign * inner, sign * edge)]
        reach = edge + carriageway_width_m(tags)[0]
        return [part for ring in stations.strips(sign * inner, sign * reach)
                for part in _polygons(Polygon(ring).buffer(0).intersection(own))]

    def parking_lane(self, tags: dict, side: str, stations: Stations, edge: np.ndarray) -> np.ndarray:
        """A parking lane from `edge` inward - as deep as parking_depth_m says - its inner edge
        line and its stalls; return its inner edge. An angled stall's lines stop at its length
        (stall_all), short of that edge, so the bay is open to the lane it is driven into from."""
        sign = 1 if side == "left" else -1
        outer, edge = edge, edge - self.parking_depth(tags, side, stations)
        self.out["parking_edge_lines"].append(stations.line(sign * edge))
        self.stalls(tags, side, stations, sign * edge, sign * outer)
        return edge

    def street_parking(self, tags: dict, side: str, stations: Stations, edge: np.ndarray) -> np.ndarray:
        """Street parking that is not a lane on the carriageway, by its position (wiki
        Street_parking): `street_side` bays paved beside the carriageway, `on_kerb` on the
        pavement beyond it, `half_on_kerb` half on each - as deep as parking_depth_m says. Return
        the carriageway's edge left for the rest of the section: half the depth in, for parking
        astride the kerb."""
        position = sided(tags, "parking", side)
        if position not in OFF_CARRIAGEWAY:
            return edge
        sign = 1 if side == "left" else -1
        depth = self.parking_depth(tags, side, stations)
        inside = depth / 2 if position == "half_on_kerb" else np.zeros_like(depth)
        rings = stations.strips(sign * edge, sign * (edge + depth - inside))
        if position == "street_side":
            surface = sided(tags, "parking", side, ":surface")
            self.out["paved_surfaces"] += [_paving(ring, {"surface": surface}) for ring in rings]
        else:
            self.out["sidewalks"] += rings
        self.stats[f"parking={position} (way sides)"] += 1
        if sided(tags, "parking", side, ":markings") == "yes":
            # Paint is kept on the carriageway (on_carriageway), so stalls off it are not drawn.
            self.stats[f"parking={position} markings: not drawn off the carriageway"] += 1
        return edge - inside

    def parking_depth(self, tags: dict, side: str, stations: Stations) -> np.ndarray:
        """`side`'s parking as deep as parking_depth_m says, at every station, eased into a
        neighbour's only where that neighbour parks the same way (orientation); otherwise it steps."""
        def theirs(t: dict) -> float | None:
            if kerb_section(t, side).parking_m > 0 and _orientation(t, side) == _orientation(tags, side):
                return parking_depth_m(t, side) or width_or_default(t, f"parking:{side}:width", "parking")[0]
            return None
        own = parking_depth_m(tags, side) or self.width(tags, f"parking:{side}:width", "parking")
        return self.along(own, theirs, stations)

    def lane_lines(self, tags: dict, stations: Stations, lanes: int, backward: int,
                   bounds: dict[int, np.ndarray]) -> None:
        """A lane line where two lanes running the same way meet - lane j's left boundary at
        signed offset `bounds[j]`, lanes counted left to right - white (MUTCD 3B.06):
        broken, solid where either lane's `change:lanes` keeps traffic from crossing it, or with no
        `change:lanes`, between a turn-only lane (its `turn:lanes` excludes `through`) and one that
        is not."""
        if tags.get("lane_markings") == "no":
            return
        changes = per_lane(tags, "change:lanes", lanes, backward)
        turns = [_turn_only(v) for v in per_lane(tags, "turn:lanes", lanes, backward)]
        for j, offset in bounds.items():
            line = LineString(stations.line(offset))
            solid = changes[j - 1] in NO_CHANGE_RIGHT or changes[j] in NO_CHANGE_LEFT
            if changes[j - 1] is None and changes[j] is None:
                # With no `change:lanes` to say: solid between a turn-only lane and one that is not
                # (MUTCD 3B.04(25), a through lane beside an added mandatory turn lane).
                solid = turns[j - 1] != turns[j]
            self.out["lane_lines"] += line_parts(line) if solid else _dashes(line)
            self.stats[f"lane lines ({'solid' if solid else 'broken'}, pieces of way)"] += 1

    def bike_lane(self, tags: dict, side: str, stations: Stations, centre: np.ndarray,
                  width_m: float) -> None:
        """A `cycleway:<side>=lane` piece, kept for markings_all: its centre line in the direction
        its riders travel - the traffic's on that side of the way, unless `cycleway:<side>:oneway`
        says otherwise - and its width. A two-way lane (`:oneway=no`) gets its symbol, no arrow."""
        nodes = self._way.get("node_ids") or []
        if len(nodes) < 2:
            return
        own = tags.get(f"cycleway:{side}:oneway")
        along = rides_along(tags, side)
        line = stations.line(centre)
        self.bike_lanes.append({
            "street": street_of(tags), "id": self._way["id"], "values": ("bike lane", own == "no"),
            "first": nodes[0] if along else nodes[-1], "last": nodes[-1] if along else nodes[0],
            "centres": [line if along else line[::-1]], "widths": [width_m]})

    def turn_lanes(self, tags: dict, stations: Stations, lanes: int, backward: int,
                   bounds: list[np.ndarray]) -> None:
        """This way's `turn:lanes` (wiki Key:turn), kept for markings_all: in each direction that has
        them, its lanes as their drivers see them, left to right - each lane's indications, its
        centre line in the direction of travel and its width. `bounds[j]` is lane j's left edge,
        lanes counted left to right across the way, `bounds[lanes]` the last one's right edge.
        A oneway's are `turn:lanes`; a two-way way's `turn:lanes:forward` and `:backward`, the
        backward lanes listed from the point of view of their drivers, as the wiki has it."""
        nodes = self._way.get("node_ids") or []
        if len(nodes) < 2 or lanes < 1:
            return
        if is_oneway(tags):
            groups = [("turn:lanes", list(range(lanes)), tags["oneway"] == "-1")]
        else:
            groups = [("turn:lanes:forward", list(range(backward, lanes)), False),
                      ("turn:lanes:backward", list(range(backward)), True)]
            if "turn:lanes" in tags:
                self.stats["turn:lanes on a two-way way, no :forward/:backward: not drawn"] += 1
        for key, here, against in groups:
            if key not in tags:
                continue
            values = tags[key].split("|")
            if len(values) != len(here):
                self.stats[f"{key} not one value per lane: not drawn"] += 1
                continue
            order = here[::-1] if against else here
            centres = [stations.line((bounds[i] + bounds[i + 1]) / 2) for i in order]
            self.turns.append({
                "street": street_of(tags), "id": self._way["id"], "values": tuple(values),
                "first": nodes[-1] if against else nodes[0], "last": nodes[0] if against else nodes[-1],
                "centres": [c[::-1] if against else c for c in centres],
                "widths": [float(np.min(bounds[i] - bounds[i + 1])) for i in order]})

    def stalls(self, tags: dict, side: str, stations: Stations, one: np.ndarray,
               other: np.ndarray) -> None:
        """A marked parking lane on this way's piece, kept for stall_all: its two edges and its
        `parking:<side>:capacity`. Any lane a car may stand in, marked or not, is kept in `parked`."""
        markings = sided(tags, "parking", side, ":markings")
        restriction = sided(tags, "parking", side, ":restriction")
        nodes = self._way.get("node_ids") or []
        if restriction not in PROHIBITIONS:
            self.parked += [Polygon(ring) for ring in stations.strips(one, other)]
        if markings != "yes" or restriction in PROHIBITIONS or len(nodes) < 2:
            return
        # Which way traffic passes this kerb, along the way: a diagonal stall leans with it.
        oneway = tags.get("oneway")
        ahead = -1 if oneway == "-1" or (oneway != "yes" and side == "left") else 1
        direction = sided(tags, "parking", side, ":direction") or "head_in"
        self.parking.append({"street": street_of(tags), "id": self._way["id"], "values": side, "first": nodes[0],
                             "last": nodes[-1], "capacity": _int(tags.get(f"parking:{side}:capacity")),
                             "orientation": _orientation(tags, side),
                             "lean": ahead * (1 if direction == "head_in" else -1),
                             "one": stations.line(one), "other": stations.line(other)})

    def stall_all(self) -> None:
        """Every marked parking lane's stalls, run by run: its pieces - a way split for any other
        reason - joined end to end, and the run's capacity, summed (else as many standard stalls as
        it holds, stall_pitch_m), laid in equal stalls along it, a stall line at each end of each. Stalls are laid only where no painted area is - a `road_marking=restriction`
        of any colour, or a hatched shoulder - so the hatching's edge is where they start."""
        painted = unary_union([part for part, _name in self.hatched]
                              + [part for parts in self.hatched_coloured.values() for part in parts]
                              + [part for parts in self.filled.values() for part in parts])
        painted = painted.buffer(-SEARCH_STEP_M)     # a divider on its edge touches; it does not overlap
        shapely.prepare(painted)
        for run in self.runs(self.parking):
            one, other = _joined(run, "one"), _joined(run, "other")
            # An angled divider leans with its stall: its kerb end lies along the street from its
            # lane end by the lane's depth there / tan(angle) - with traffic for a head-in bay,
            # against it for a back-in one - and the stalls fit between the run's ends.
            angle = {"diagonal": DIAGONAL_DEG, "perpendicular": 90.0}.get(run[0]["orientation"])

            def lean(s: float, run: list = run, angle: float | None = angle,
                     one: LineString = one, other: LineString = other) -> float:
                if angle is None:
                    return 0.0
                return run[0]["lean"] * other.distance(one.interpolate(s)) / math.tan(math.radians(angle))

            def divider(s: float, one: LineString = one, other: LineString = other, lean=lean,
                        angled: bool = angle is not None) -> LineString:
                """The stall line at `s`: from the kerb toward the lane - an angled one the
                stall's length along it (stall.length), the lane beyond open; a parallel one
                across the lane."""
                lane = np.asarray(one.interpolate(s).coords[0])
                kerb = np.asarray(other.interpolate(other.project(Point(lane)) + lean(s)).coords[0])
                reach = float(np.linalg.norm(lane - kerb))
                if angled and reach > STALL_BODY_M:
                    lane = kerb + (lane - kerb) * STALL_BODY_M / reach
                return LineString([lane, kerb])

            first, last = max(0.0, -lean(0.0)), one.length - max(0.0, lean(one.length))
            if last <= first:
                continue
            # The stretches of the run whose dividers cross no painted area, searched along it.
            free = [(first, last)]
            lane_strip = Polygon([*one.coords, *other.coords[::-1]]).buffer(0)
            if painted.intersects(lane_strip):
                at = np.append(np.arange(first, last, SEARCH_STEP_M), last)
                clear = np.array([not painted.intersects(divider(float(s))) for s in at])
                edges = np.flatnonzero(np.diff(np.concatenate([[0], clear.astype(int), [0]])))
                free = [(float(at[a]), float(at[b - 1])) for a, b in zip(edges[::2], edges[1::2], strict=True)
                        if b - 1 > a]
                self.stats["marked parking beside a painted area: stalls kept off it (runs)"] += 1
            tagged = sum(p["capacity"] or 0 for p in run)
            if not tagged:
                self.stats["marked parking with no capacity: standard stalls (runs)"] += 1
            total = sum(b - a for a, b in free)
            for a, b in free:
                # A tagged `capacity` shared over the free stretches by length; else as many
                # standard stalls as each holds.
                capacity = (round(tagged * (b - a) / total) if tagged and total > 0
                            else int((b - a) // stall_pitch_m(run[0]["orientation"])))
                for k in range(capacity + 1 if capacity else 0):
                    line = divider(a + (b - a) * k / capacity)
                    self.out["parking_stall_divider_lines"].append([list(c) for c in line.coords])

    def runs(self, pieces: list[dict]) -> list[list[dict]]:
        """`pieces` joined end to end into runs: the same street and `values`, past nodes that are
        not junctions (StreetGraph.junctions) - so a run ends at a junction, which is how far the
        wiki's turn indication reaches ("from the first indication ... to the junction"), where a
        bike lane begins again (MUTCD 9C.04(03)) and where a kerb's parking stops."""
        starting: dict[tuple, list[dict]] = defaultdict(list)
        for piece in pieces:
            starting[(piece["street"], piece["values"], piece["first"])].append(piece)

        def following(piece: dict) -> dict | None:
            nexts = [p for p in starting[(piece["street"], piece["values"], piece["last"])]
                     if p["id"] != piece["id"]]
            return nexts[0] if len(nexts) == 1 and piece["last"] not in self.graph.junctions else None

        continued = {id(nxt) for piece in pieces if (nxt := following(piece)) is not None}
        runs = []
        for start in pieces:
            if id(start) in continued:
                continue
            run: list[dict] = []
            current: dict | None = start
            while current is not None and all(current is not p for p in run):
                run.append(current)
                current = following(current)
            runs.append(run)
        return runs

    def markings_all(self) -> None:
        """Every lane's markings, run by run (runs), drawn after the crossings and stop lines that
        they are held clear of (lane_markings):
          turn:lanes   each lane's lane-use arrow (MUTCD 3B.20(21)), one at the run's upstream end,
                       its first indication, and one at its downstream end; where the run holds
                       only one, the upstream one (3B.20(22): a short lane may omit the other)
          cycleway=lane  the bike lane symbol and its arrow at the run's upstream end - the
                       beginning of the lane (MUTCD 9C.04(03))."""
        surfaces = [(way_id, polygon) for way_id, polygons in self.road_surfaces.items()
                    for polygon in polygons]
        tree = STRtree([polygon for _way_id, polygon in surfaces])

        for run in self.runs(self.turns):
            ids = {p["id"] for p in run}
            for k, value in enumerate(run[0]["values"]):
                indications = {v for v in value.split(";") if v not in ("", "none")}
                if not indications:
                    continue
                glyph = lane_use_arrow(indications)
                if glyph is None:
                    self.stats[f"turn:lanes `{value}`: no arrow drawn for it (lanes)"] += 1
                    continue
                self.lane_markings(_polygons(glyph), _joined(run, "centres", k), min(p["widths"][k] for p in run),
                                   ids, tree, surfaces, "lane_arrow_polygons", "lane-use arrows",
                                   both_ends=True)
        for run in self.runs(self.bike_lanes):
            self.lane_markings(bike_lane_marking(arrow=not run[0]["values"][1]), _joined(run, "centres", 0),
                               min(p["widths"][0] for p in run), {p["id"] for p in run}, tree, surfaces,
                               "bike_lane_symbol_polygons", "bike lane symbols", both_ends=False)

    def lane_markings(self, parts: list[Polygon], lane: LineString, width_m: float, ids: set[int],
                      tree: STRtree, surfaces: list[tuple[int, Polygon]], channel: str, label: str,
                      both_ends: bool) -> None:
        """One lane's marking (markings_all): `parts` in metres, x along the lane from the tail and
        y to its left, laid along `lane`, its centre line in the direction of travel, `width_m`
        wide, and scaled down to that width where it is wider (MUTCD 3B.20(11)); all of it on the
        street as drawn, which the way's `width` can overstate where the kerbs close in. At the run's
        upstream end and, `both_ends`, its downstream end; each held arrow.clearance along the lane
        clear of anything across it - a crosswalk, a stop line, another road's surface (`ids` are
        the ways the lane runs on, whose own surface is no obstacle)."""
        min_x, min_y, max_x, max_y = unary_union(parts).bounds
        to_m = min(1.0, width_m / (max_y - min_y))
        if to_m < 1.0:
            self.stats[f"{label} scaled to their lane's width"] += 1
        length, half = (max_x - min_x) * to_m, (max_y - min_y) * to_m / 2
        if lane.length < length:
            self.stats[f"{label}: lanes too short for one"] += 1
            return
        reach = lane.buffer(half, cap_style="flat")
        across = [shape for shape in (*self.crosswalk_bands, *self.stop_bars) if shape.intersects(reach)]
        across += [surfaces[i][1] for i in tree.query(reach) if surfaces[i][0] not in ids]
        obstacle = unary_union(across) if across else None
        if obstacle is not None:
            shapely.prepare(obstacle)

        street = self.carriageway().buffer(SEAM_M)
        shapely.prepare(street)

        def clear(tail: float) -> bool:
            # All of it on the street as drawn - paint is kept on the street - and held clear.
            if not street.contains(substring(lane, tail, tail + length).buffer(half, cap_style="flat")):
                return False
            if obstacle is None:
                return True
            under = substring(lane, max(0.0, tail - TURN_ARROW_CLEAR_M),
                               min(lane.length, tail + length + TURN_ARROW_CLEAR_M))
            return not obstacle.intersects(under.buffer(half, cap_style="flat"))

        # Searched from each end of the run, starting AT it, so a marking with nothing to clear is
        # at the end exactly.
        steps = np.arange(0.0, lane.length - length + 1e-9, TURN_ARROW_STEP_M)
        upstream = next((t for t in steps if clear(t)), None)
        if upstream is None:
            self.stats[f"{label}: lanes with no room clear of the junction"] += 1
            return
        placed = [upstream]
        if both_ends:
            # A stop line across this lane - one crossing its centre line - is what the arrow
            # nearest the junction stands upstream of (MUTCD 3B.20(21)), not the gap beyond it.
            stop = min((lane.project(Point(c)) for bar in self.stop_bars if bar.intersects(lane)
                        for piece in line_parts(bar.intersection(lane)) for c in piece), default=lane.length)
            last = min(lane.length, stop - TURN_ARROW_CLEAR_M) - length
            downstream = next((t for t in last - steps if t >= 0 and clear(t)), None)
            if downstream is not None and downstream >= upstream + length:
                placed.append(downstream)
            else:
                self.stats[f"{label}: one, a short lane (MUTCD 3B.20(22))"] += 1
        middle = (min_y + max_y) / 2
        for tail in placed:
            a = np.asarray(lane.interpolate(tail).coords[0])
            b = np.asarray(lane.interpolate(tail + length).coords[0])
            ahead = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
            left = np.array([-ahead[1], ahead[0]])
            for part in parts:
                self.out[channel].append([list(a + (x - min_x) * to_m * ahead + (y - middle) * to_m * left)
                                          for x, y in part.exterior.coords])
            self.stats[label] += 1

    def cycle_crossing(self, way: dict) -> None:
        tags, line = way["tags"], self.frame.line(way["coords_wgs84"])
        if line is None:
            return
        # Its own channels; where it runs through a crosswalk, the crosswalk cuts through it
        # (on_carriageway).
        half = self.width(tags, "width", "cycleway") / 2
        dotted = tags.get("crossing:markings") == "dashes"
        self.bike_crossings.append(line.buffer(half, cap_style="flat"))
        if tags.get("surface:colour") == "green":
            self.out["cycle_crossing_surface_polygons"] += (_skip_bars(line, half) if dotted
                                                            else _strip(line, half))
        for offset in (half, -half):
            edge = line.offset_curve(offset)
            self.out["cycle_crossing_edge_lines"] += _dotted(edge) if dotted else line_parts(edge)
        if tags.get("oneway") == "no":
            self.out["cycle_crossing_divider_lines"] += _dashes(line)

    def bollard(self, item: dict) -> None:
        """`barrier=bollard`: a post at a node; along a way (a row of them), a post at each end
        and as many between, evenly, as keep them at most BOLLARD_SPACING_M apart."""
        if not item.get("coords_wgs84"):
            if "lon" in item:
                self.out["props"].append(_bollard(self.frame.point(item["lon"], item["lat"])))
            return
        line = self.frame.line(item["coords_wgs84"])
        if line is None:
            return
        count = max(2, math.ceil(line.length / BOLLARD_SPACING_M) + 1)
        self.out["props"] += [_bollard(line.interpolate(at).coords[0]) for at in np.linspace(0.0, line.length, count)]
        self.stats["bollard rows (barrier=bollard ways)"] += 1

    def sidewalk(self, way: dict) -> None:
        """A sidewalk or paved footpath, at kerb height: concrete unless `surface=asphalt`."""
        line = self.frame.line(way["coords_wgs84"])
        if line is not None:
            half = self.width(way["tags"], "width", "sidewalk") / 2
            key = "sidewalks_asphalt" if way["tags"].get("surface") == "asphalt" else "sidewalks"
            self.out[key] += _strip(line, half)

    def turn_box(self, box: Polygon) -> None:
        """A two-stage turn box (`cycleway=two_stage_box`, MUTCD 9E.11): green all over (12), a
        solid white line on all four sides (07), and a bicycle symbol beside a THROUGH arrow (05,
        06 - through, for a two-way bikeway), both pointing along its length into the bikeway: the
        way the nearest of the track's green outside it lies. Drawn after the roads."""
        self.turn_boxes.append(box)
        self.bike_crossings.append(box)
        self.out["turn_box_surface_polygons"] += _rings(box)
        self.out["turn_box_edge_lines"] += line_parts(box.exterior)
        long, width = _axes(box)
        along = long / np.linalg.norm(long)
        middle = np.asarray(box.centroid.coords[0])
        green = _union(self.out["bike_lane_surface_polygons"]).difference(box.buffer(STATION_STEP_M))
        if not green.is_empty:
            toward = np.asarray(nearest_points(box.centroid, green)[1].coords[0]) - middle
            along = along if float(np.dot(toward, along)) >= 0 else -along
        across = np.array([-along[1], along[0]])
        nose, half = SYMBOL_LENGTH_M / 2, SYMBOL_WIDTH_M / 2
        symbol, arrow = ([(a * nose, c * half) for a, c in si(f"symbol.{name}_outline")]
                         for name in ("bicycle", "arrow"))
        for outline, side in ((symbol, 1), (arrow, -1)):
            at = middle + across * side * width / 4
            self.out["bike_lane_symbol_polygons"].append(
                [list(at + a * along + c * across) for a, c in [*outline, outline[0]]])
        self.stats["two-stage turn boxes"] += 1

    def trail(self, way: dict) -> None:
        """An unpaved path or track, at grade: its ground (gravel or dirt) to its `width`."""
        line = self.frame.line(way["coords_wgs84"])
        if line is not None:
            default = "service" if way["tags"].get("highway") == "track" else "sidewalk"
            half = self.width(way["tags"], "width", default) / 2
            self.out["paved_surfaces"] += [_paving(ring, way["tags"]) for ring in _strip(line, half)]

    def crossing(self, way: dict) -> None:
        tags, line = way["tags"], self.frame.line(way["coords_wgs84"])
        markings = crossing_markings(tags)
        if line is None or markings in (None, "no"):
            return
        half = self.width(tags, "width", "crossing") / 2
        # Painted on the road it crosses - the one it shares a node with - and nowhere else, so
        # at a junction its lines stop at that road's edge rather than running on into the next.
        on = {road_id for node in way.get("node_ids") or [] for road_id, _i in self.drawn_at(node)}
        roads = [road_id for road_id in self.road_surfaces if road_id in on]
        crossed = [polygon for road_id in roads for polygon in self.road_surfaces[road_id]]
        crossed += [own for road_id in roads
                    if (own := self.own_surface(street_of(self.graph.ways[road_id]["tags"]))) is not None]
        road = unary_union(crossed) if crossed else self.carriageway()
        # Solid paint - a curb extension - is laid over the crossing: none of it is painted there.
        road = road.difference(self.solid())
        # Painted straight across that road: the chord from where the crossing's way enters its
        # surface to where it leaves it - so a kerb ramp mapped at an angle at either end bends
        # nothing.
        at = sorted(line.project(Point(c)) for piece in line_parts(line.intersection(road))
                    for c in (piece[0], piece[-1]))
        if not at or at[-1] - at[0] <= 0:
            return
        chord = LineString([line.interpolate(at[0]), line.interpolate(at[-1])])
        # Its band is the road's own asphalt under the bars: no other paint is laid in it.
        self.crosswalk_bands.append(chord.buffer(half, cap_style="flat").intersection(road))
        # The two lines along its edges: all of a `lines` / `dashes` / `dots` crossing, and a
        # `ladder`'s rails either side of its bars (wiki Key:crossing:markings).
        edges = [c for g in (chord.offset_curve(half).intersection(road),
                             chord.offset_curve(-half).intersection(road)) for c in line_parts(g)]
        if markings in ("lines", "dashes", "dots"):
            self.out["surveyed_crossings"].append({"lines": edges})
            return
        if markings not in ("zebra", "ladder"):
            # `yes` (marked, kind unknown) and kinds not drawn here (`zebra:paired`, ...)
            self.stats[f"crossings crossing:markings={markings}: drawn as zebra"] += 1
        elif "crossing:markings" not in tags:
            self.stats[f"crossings crossing={tags.get('crossing')}, no crossing:markings: drawn as zebra"] += 1
        # zebra and its variants: bars square to the chord, one bar width apart, as many as fit,
        # centred on it so the gaps at either kerb are equal.
        count = int((chord.length + ZEBRA_BAR_M) // (2 * ZEBRA_BAR_M))
        start = (chord.length - (2 * count - 1) * ZEBRA_BAR_M) / 2
        bars = []
        for i in range(count):
            piece = substring(chord, start + 2 * i * ZEBRA_BAR_M, start + (2 * i + 1) * ZEBRA_BAR_M)
            bars += [ring for bar in _strip(piece, half)
                     for ring in _rings(Polygon(bar).intersection(road))]
        self.out["surveyed_crossings"].append({"bars": bars, **({"lines": edges} if markings == "ladder" else {})})

    def own_surface(self, name: str | None) -> BaseGeometry | None:
        """A street's own `area:highway` polygons (street_of), as one shape - not the junctions', which
        have no street."""
        if name is None or name not in self.areas:
            return None
        if name not in self._own:
            self._own[name] = unary_union(self.areas[name])
        return self._own[name]

    @property
    def bikeway(self) -> list[Polygon]:
        """Every bikeway piece: its lanes and buffers along streets, and its crossings and boxes."""
        return [strip for strip, _track, _crossed in self.bike_along] + self.bike_crossings

    def tracks(self, crossed: bool = True) -> list[Polygon]:
        """Every track's lane and buffer along a street (`cycleway=track`): no car drives along it.
        Without `crossed`, only where no car crosses it either - not where it is dotted for that."""
        return [strip for strip, track, dotted in self.bike_along if track and (crossed or not dotted)]

    def carriageway(self) -> BaseGeometry:
        """The drawn street surface, as one shape. Built once, after the roads."""
        if not hasattr(self, "_carriageway"):
            self._carriageway = _union([ring for key, (_m, level) in SURFACES.items() if level == "road"
                                        for ring in self.out[key]])
            shapely.prepare(self._carriageway)
        return self._carriageway

    def off_other_streets(self) -> None:
        """Each way's own paint (PAINT) cut out of every other street's surface,
        so a street's markings stop where the street it meets begins - none across a junction or
        a side street's mouth (is_street: a driveway or alley mapped as `highway=service` cuts
        nothing - the street's lines run on past it). Not a piece tagged as carried across the conflict
        (`cycleway:<side>:crossing:markings=dashes`), whose dotted lines are drawn there on purpose.
        Another way of the same street (its name, else its ref: _street_of) is not another street."""
        surfaces = [(way_id, polygon) for way_id, polygons in self.road_surfaces.items()
                    if way_id in self.graph.streets for polygon in polygons]
        if not surfaces:
            return
        tree = STRtree([polygon for _way_id, polygon in surfaces])
        replaced: dict[str, dict[int, list]] = defaultdict(dict)
        for way_id, street, spans, carried in self.paint_of:
            if carried:
                continue
            for key, (first, end) in spans.items():
                for i in range(first, end):
                    item = self.out[key][i]
                    shape = Polygon(item) if key.endswith("_polygons") else LineString(item)
                    if not shape.is_valid or shape.is_empty:
                        continue
                    others = [surfaces[k][1] for k in tree.query(shape)
                              if surfaces[k][0] != way_id
                              and (street is None or street_of(self.graph.ways[surfaces[k][0]]["tags"]) != street)]
                    if not others:
                        continue
                    left = shape.difference(unary_union(others))
                    replaced[key][i] = _rings(left) if key.endswith("_polygons") else line_parts(left)
                    self.stats["markings cut where another street begins (pieces)"] += 1
        for key, parts in replaced.items():
            self.out[key] = [piece for i, item in enumerate(self.out[key])
                             for piece in parts.get(i, [item])]

    def on_carriageway(self) -> None:
        """Paint is on the street and off the crosswalks: every marking clipped to the drawn
        surface, so where the street as built is narrower than its `width` the paint stops at its
        kerb, and cut out of every crosswalk's band, which a crosswalk cuts through - asphalt
        under its bars, the bikeway's green and lines stopping either side. No line under solid
        paint (a curb extension), which is laid over it."""
        road = self.carriageway().difference(unary_union(self.crosswalk_bands))
        if self.aprons:
            road = road.difference(unary_union(self.aprons))      # no paint on a truck apron
        shapely.prepare(road)
        # A flush median (`colour=yellow` restriction area) is outlined by its own yellow lines
        # (MUTCD 3B.24, as cited), which carry the centre line past it: no centre line across it.
        if self.hatched_coloured.get("yellow"):
            median = unary_union(self.hatched_coloured["yellow"])
            self.out["bike_lane_contraflow_lines"] = [
                part for line in self.out["bike_lane_contraflow_lines"] if len(line) >= 2
                for part in line_parts(LineString(line).difference(median))]
        # The centre and lane lines end at the stop bar of the lanes beside them: a line between two
        # lanes ends at the bar nearer the junction (one lying in a bar's ahead and another's behind
        # is not cut). Edge lines run on.
        if self.held:
            furthest = defaultdict(float)
            for h in self.held:
                furthest[h.junction] = max(furthest[h.junction], h.reach)
            # (ahead grown by a seam: a line reaching the junction is float noise short of it)
            ahead = unary_union([_swept(h.edge, h.toward * h.reach).buffer(SEAM_M) for h in self.held])
            # a bar's behind runs back to the furthest bar at its junction, however the way is split
            behind = unary_union([_swept(h.edge, -h.toward * (furthest[h.junction] - h.reach + STOP_BAR_M))
                                  for h in self.held])
            stopped = ahead.difference(behind)
            for key in ("bike_lane_contraflow_lines", "lane_lines"):
                kept = []
                for line in self.out[key]:
                    if len(line) < 2:
                        continue
                    geometry = LineString(line)
                    rest = geometry.difference(stopped)
                    if rest.length < geometry.length - SEAM_M:
                        self.stats["centre and lane lines ended at a stop bar (lines)"] += 1
                    kept += line_parts(rest)
                self.out[key] = kept
        # Inside a turn box, nothing but the box's own line, symbol and arrow: the lines along
        # its sides stay (a hair inside them is cut), the track's divider stops at it. Under solid
        # paint, none: it is laid over them, its own outline staying likewise.
        lined = road.difference(unary_union([box.buffer(-SEAM_M) for box in self.turn_boxes]
                                            + [self.solid().buffer(-SEAM_M)]))
        shapely.prepare(lined)
        for key, (kind, _paint, _width) in PAINT.items():
            if kind in ("line", "stroke"):
                clipped = [part for line in self.out[key] if len(line) >= 2
                           for part in line_parts(LineString(line).intersection(lined))]
                self.out[key] = [[part[0], part[-1]] for part in clipped] if kind == "stroke" else clipped
            else:
                self.out[key] = [ring for poly in self.out[key] if len(poly) >= 4
                                 for ring in _rings(Polygon(poly).buffer(0).intersection(road))]
        self.out["props"] = [prop for prop in self.out["props"] if prop["type"] != "bollard"
                             or road.contains(Point(prop["position_m"]))]

    def stripe_centres(self) -> None:
        """Every centre line, drawn once all are read. A piece's end that the centre line of the
        piece carrying on from it (StreetGraph.onward) does not meet - beside a turn lane it is laid
        off the way - shifts straight to it over the taper for the shift at its speed (taper_rate;
        MUTCD 2009 3B.10 01): the piece with fewer lanes to the other's, equal ones each midway. At a junction,
        only where the more-lanes piece's extra lane begins (_taper_end). A centre line meeting a flush
        median ends at its tip, cut where the way passes it and shifted straight on to it over the taper
        for the shift (MUTCD 2009 3B.24 01: the median's outline carries it past) (_into_medians). Then an
        untagged one is solid double yellow within one taper length
        (taper_rate, of the median's width) of a yellow flush median, dashed elsewhere (MUTCD 2009
        3B.10 07, 3B.24 01). Each piece's paint is recorded (paint_of), so off_other_streets cuts it."""
        key = "bike_lane_contraflow_lines"
        original = {owner[0]: line for owner, _tags, line in self.centres}
        tags_of = {owner[0]: tags for owner, tags, _line in self.centres}
        medians = self.hatched_coloured.get("yellow", [])
        for (way_id, street, carried), tags, centre in self.centres:
            line = centre
            for end in (0, -1):
                line = self._taper_end(way_id, end, tags, line, original, tags_of)
            parts = self._into_medians(line, medians, tags) if medians else [line]
            first = len(self.out[key])
            forward, backward = _overtaking(tags)
            if forward is None and backward is None:
                # the median's short side is its width (W in metres; L = W / taper_rate, in metres)
                zone = unary_union([poly.buffer(_short_side(poly) / taper_rate(tags)) for poly in medians])
                for part in parts:
                    for solid in line_parts(part.intersection(zone)):
                        self.stats["centre line: untagged, no passing on a flush median's approach (pieces)"] += 1
                        self._stripe("no", "no", LineString(solid))
                    self.out[key] += _dashes(part.difference(zone))
            else:
                for part in parts:
                    self._stripe(forward, backward, part)
            self.paint_of.append((way_id, street, {key: (first, len(self.out[key]))}, carried))
        self.centres = []

    def _into_medians(self, line: LineString, medians: list[Polygon], tags: dict) -> list[LineString]:
        """`line` in the parts off the yellow flush `medians`, each end that meets one pulled to its
        tip (_pull_end); parts shorter than SEAM_M are dropped."""
        parts = [LineString(part) for part in line_parts(line.difference(unary_union(medians)))]
        pulled = [self._pull_end(self._pull_end(part, medians, tags, True), medians, tags, False)
                  for part in parts]
        return [part for part in pulled if part.length >= SEAM_M]

    def _pull_end(self, part: LineString, medians: list[Polygon], tags: dict, first: bool) -> LineString:
        """`part` with its first (or last) end, if it meets a median, run into that median's nearest
        tip: the way is cut where it passes the tip, and the line shifts straight on to the tip over
        the taper for the shift (taper_rate)."""
        end = Point(part.coords[0] if first else part.coords[-1])
        near = min(medians, key=lambda median: median.distance(end))
        if near.distance(end) > SEAM_M:
            return part
        tip = min(_tips(near), key=part.distance)     # the tip the way passes, not the one beyond it
        self.stats["centre lines run into a flush median's tip (ends)"] += 1
        s = part.project(tip)
        reach = part.interpolate(s).distance(tip) / taper_rate(tags)
        if first:
            length = min(reach, part.length - s)
            if s + length >= part.length:
                return LineString([tip, part.coords[-1]])
            return LineString([tip, *substring(part, s + length, part.length).coords])
        length = min(reach, s)
        if s - length <= 0:
            return LineString([part.coords[0], tip])
        return LineString([*substring(part, 0, s - length).coords, tip])

    def _taper_end(self, way_id: int, end: int, tags: dict, line: LineString,
                   original: dict[int, LineString], tags_of: dict[int, dict]) -> LineString:
        """`line` with its `end` (0 or -1) shifted straight to the onward piece's centre line over
        the taper, unless the pieces already meet or this piece has more lanes - and at a junction,
        unless the onward piece has more and its extra lane begins there: the traffic entering it
        there has more lanes in it than it had here (a turn bay opening at a side street), not a
        lane ending, turning there."""
        on = self.graph.onward(way_id, end)
        if on is None or on[0] not in original:
            return line
        other, other_end = on
        here = Point(original[way_id].coords[end])
        there = Point(original[other].coords[other_end])
        if here.distance(there) <= SEAM_M or lane_count(tags) > lane_count(tags_of[other]):
            return line
        if self.graph.ways[way_id]["node_ids"][end] in self.graph.junctions and not (
                lane_count(tags) < lane_count(tags_of[other])
                and _lanes_toward(tags_of[other], other_end == 0) > _lanes_toward(tags, end == -1)):
            return line
        if lane_count(tags) < lane_count(tags_of[other]):
            meet = there
        else:
            meet = Point((here.x + there.x) / 2, (here.y + there.y) / 2)
        length = min(here.distance(meet) / taper_rate(tags), line.length)
        self.stats["centre lines tapered to the next piece's (ends)"] += 1
        if length == line.length:
            return LineString([meet, line.coords[-1 if end == 0 else 0]])
        if end == 0:
            return LineString([meet, *substring(line, length, line.length).coords])
        return LineString([*substring(line, 0, line.length - length).coords, meet])

    def stripe_centre(self, tags: dict, line: LineString, owner: tuple[int, str | None, bool]) -> None:
        """The centre line along `line`, as `tags` overtaking has it: deferred to stripe_centres,
        with `owner` (way, street, carried) its paint_of record."""
        forward, backward = _overtaking(tags)
        untagged = forward is None and backward is None
        self.stats["centre line: overtaking " + ("not tagged" if untagged else "from OSM") + " (pieces)"] += 1
        self.centres.append((owner, tags, line))

    def _stripe(self, forward: str | None, backward: str | None, line: LineString) -> None:
        """The centre line along `line`, each direction's stripe solid where its overtaking is `no`."""
        if "no" not in (forward, backward):
            self.out["bike_lane_contraflow_lines"] += _dashes(line)
            return
        # Forward traffic keeps right of the way, so its stripe is the one on the right.
        for allowed, offset in ((forward, -CENTRE_PAIR_OFFSET_M), (backward, CENTRE_PAIR_OFFSET_M)):
            stripe = line.offset_curve(offset)
            self.out["bike_lane_contraflow_lines"] += (line_parts(stripe) if allowed == "no"
                                                      else _dashes(stripe))

    def stop_line(self, way: dict) -> None:
        """A `road_marking=stop_line` bar: across the lanes it covers of its approach, on the laid
        way it crosses at its mapped station; as mapped where no laid way is under it."""
        line = self.frame.line(way["coords_wgs84"])
        if line is None:
            return
        found = self._road_under(line)
        if found is None:
            self.stats["stop bars on no laid way: drawn as mapped"] += 1
            bar = line.buffer(STOP_BAR_M / 2, cap_style="flat")
        else:
            self.stats["stop bars across their lanes"] += 1
            bar = self._bar_across(*found, line)
        bar = bar.intersection(self.carriageway()).difference(self.solid())
        self.stop_bars.append(bar)
        self.out["surveyed_crossings"].append({"bars": _rings(bar)})

    def _road_under(self, bar: LineString) -> tuple[int, float] | None:
        """The laid way under the bar's middle, and its station there: of several, the one most
        nearly square to the bar."""
        middle = bar.interpolate(bar.length / 2)
        bar_dir = tangent(bar, bar.length / 2)
        best = None
        for way, surfaces in self.road_surfaces.items():
            if way not in self.lane_bounds or not any(p.contains(middle) for p in surfaces):
                continue
            road = self.graph.lines[way]
            s = road.project(middle)
            square = abs(float(np.dot(tangent(road, s), bar_dir)))
            if best is None or square < best[0]:
                best = (square, way, s)
        return None if best is None else best[1:]

    def _lanes_at(self, way: int, s: float) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
        """The lane edges' signed offsets across `way` at station `s` (left positive, lanes counted
        left to right), its centre point there, and its unit tangent and left normal."""
        road = self.graph.lines[way]
        stations = self.edges[way][0]
        bounds = [float(np.interp(s, stations.s, arr)) for arr in self.lane_bounds[way]]
        centre, t = np.asarray(road.interpolate(s).coords[0]), tangent(road, s)
        return bounds, centre, t, np.array([-t[1], t[0]])

    def _across(self, way: int, s: float, bar: LineString) -> _Across:
        """The lanes across `way` at station `s` that `bar` is traced over (_lanes_at), and the bar's
        two end offsets, lo to hi."""
        bounds, centre, t, nrm = self._lanes_at(way, s)
        ends = [float(np.dot(np.asarray(end) - centre, nrm)) for end in (bar.coords[0], bar.coords[-1])]
        return _Across(bounds, centre, t, nrm, min(ends), max(ends))

    def _bar_across(self, way: int, s: float, bar: LineString) -> Polygon:
        """The bar across the lanes of its approach on `way` at station `s` that it covers: square to
        the way, lane edge to lane edge. The approach is the traffic heading for the junction nearest
        `s` in space (the nearer end of the way, with no junctions in the graph); a lane is covered
        where its middle lies within the bar's offsets, else the nearest. Its hold (Held) is
        recorded in self.held, for on_carriageway to end the lines of its lanes at."""
        road, tags = self.graph.lines[way], self.graph.ways[way]["tags"]
        across = self._across(way, s, bar)
        b, n, centre, t, nrm = across.bounds, len(across.bounds) - 1, across.centre, across.tangent, across.normal
        reach = min(s, road.length - s)
        near_node = None
        if self.graph.junctions:
            near_node = min(self.graph.junctions,
                            key=lambda node: float(np.linalg.norm(self.graph.node_xy[node] - centre)))
            near = self.graph.node_xy[near_node]
            forward = float(np.dot(near - centre, t)) > 0
            reach = abs(float(np.dot(near - centre, t)))
        else:
            forward = min([0.0, road.length], key=lambda x: abs(x - s)) > s
        covered = _covered(across, _approach_lanes(tags, n, forward) or list(range(n)))
        half = t * STOP_BAR_M / 2
        a, z = b[min(covered)], b[max(covered) + 1]
        toward = t if forward else -t
        pad = CENTRE_PAIR_OFFSET_M + LINE_M
        span_lo, span_hi = min(a, z) - pad, max(a, z) + pad
        self.held.append(Held(near_node, reach, LineString([centre + nrm * span_lo, centre + nrm * span_hi]), toward))
        return Polygon([centre - half + nrm * a, centre + half + nrm * a,
                        centre + half + nrm * z, centre - half + nrm * z])

    def _speed_bars_at(self, way: int, s: float, lanes: list[int]) -> int:
        """Optical speed bars (MUTCD 2009 3B.22) on each of `lanes` of `way` at station `s`: two to a
        lane, each from one of the lane's edges speed_bar.length across it inward, speed_bar.width
        along the way. Rings in speed_reduction_polygons; returns the bars drawn."""
        bounds, centre, t, nrm = self._lanes_at(way, s)
        length, width = si("speed_bar.length"), si("speed_bar.width")
        along = t * width / 2
        for j in lanes:
            edges = (bounds[j], bounds[j + 1])
            middle = sum(edges) / 2
            for edge in edges:
                near = centre + nrm * edge
                far = centre + nrm * (edge + math.copysign(length, middle - edge))
                ring = [near - along, near + along, far + along, far - along]
                self.out["speed_reduction_polygons"].append([*(p.tolist() for p in ring), ring[0].tolist()])
        return 2 * len(lanes)

    def _drop(self, way: int, end: int) -> float | None:
        """Where the stretch of `way` that ends at its `end` (0 or -1) reaches a drop in `maxspeed`: walking
        out along the pieces that carry on (StreetGraph.onward), through marked pieces at the same posted
        speed (their lengths returned) and then unmarked ones at that speed, to the first unmarked piece
        posted lower (above 0). Returns the marked length walked past, else None."""
        mph = _mph(self.graph.ways[way]["tags"].get("maxspeed"))
        walked, piece, out, seen, marked_run = 0.0, way, end, {way}, True
        while True:
            on = self.graph.onward(piece, out)
            if on is None or on[0] in seen:
                return None
            nxt, entry = on
            seen.add(nxt)
            tags = self.graph.ways[nxt]["tags"]
            posted = _mph(tags.get("maxspeed"))
            marked = tags.get("traffic_calming") == "markings"
            if posted == mph and (marked_run or not marked):
                if marked:
                    walked += self.graph.lines[nxt].length
                else:
                    marked_run = False
                piece, out = nxt, (-1 if entry == 0 else 0)
                continue
            drop = not marked and 0 < posted < mph
            return walked if drop else None

    def speed_bars_all(self) -> None:
        """Optical speed bars (MUTCD 2009 3B.22) on each road way tagged `traffic_calming=markings` that
        ends at a speed drop (_drop) - and on no other end: two to each lane heading for the drop, at
        speed_bar_offsets for its posted speed, from the drop back along the way as far as it runs.
        A marked way with no drop at either end is counted and not drawn. Each way's bars are its
        paint (paint_of), so off_other_streets cuts any on another street's surface."""
        for way in self.lane_bounds:
            tags = self.graph.ways[way]["tags"]
            if tags.get("traffic_calming") != "markings":
                continue
            found = []
            for end in (0, -1):
                walked = self._drop(way, end)
                if walked is not None:
                    found.append((end, walked))
            if len(found) != 1:
                self.stats["traffic_calming=markings at no speed drop: not drawn (ways)"] += 1
                continue
            (end, walked), = found
            length = self.graph.lines[way].length
            lanes = _approach_lanes(tags, len(self.lane_bounds[way]) - 1, forward=(end == -1))
            bars, first = 0, len(self.out["speed_reduction_polygons"])
            for d in speed_bar_offsets(_mph(tags.get("maxspeed"))):
                x = d - walked                          # back from this way's end `end`; half-open,
                if 0 <= x < length:                     # so a bar on a joint is drawn once
                    bars += self._speed_bars_at(way, x if end == 0 else length - x, lanes)
            self.paint_of.append((way, street_of(tags),
                                  {"speed_reduction_polygons": (first, len(self.out["speed_reduction_polygons"]))},
                                  False))
            self.stats["speed bars drawn"] += bars

    def restriction(self, way: dict) -> None:
        """A `road_marking=restriction` area, hatched in its `colour` - one of HATCH_COLOURS, else
        white, the colour of a marking with none tagged - or with `pattern=solid`, filled in it,
        one of FILL_COLOURS."""
        line = self.frame.line(way["coords_wgs84"])
        if line is not None and len(line.coords) >= 4:
            # On a street - its centre inside that street's own surface - it is struck along that
            # street, so it hatches as one with the street's shoulders (hatch_all).
            polygons = _polygons(Polygon(line.coords).buffer(0))
            name = next((street for street, own in self.areas.items() if street and polygons
                         and any(a.contains(polygons[0].representative_point()) for a in own)), None)
            parts = [(part, name) for part in polygons]
            colour = way["tags"].get("colour")
            if way["tags"].get("pattern") == "solid" and colour in FILL_COLOURS:
                # None on a bikeway, whose lane and buffer are its own (drawn before it, road).
                bikeway = unary_union(self.bikeway)
                self.filled[colour] += [piece for part, _name in parts for piece in _polygons(part.difference(bikeway))]
            elif colour in HATCH_COLOURS:
                self.hatched_coloured[colour] += [part for part, _name in parts]
            else:
                if colour not in (None, "white"):
                    self.stats[f"restriction areas colour={colour}: no such paint, hatched white"] += 1
                self.hatched += parts

    def solid(self) -> BaseGeometry:
        """Every solid area (`pattern=solid`), as one shape: paint laid over any other on it. Built
        once, after the restriction areas."""
        if not hasattr(self, "_solid"):
            self._solid = unary_union([part for parts in self.filled.values() for part in parts])
        return self._solid

    def hatch_all(self) -> None:
        """Every hatched area - shoulders and `road_marking=restriction` - outlined as one shape,
        so a way split for any other reason does not split its hatching, and struck at 45 degrees
        to the street it is on: from points HATCH_SPACING_M * sqrt(2) apart along that street's
        centreline, its ways joined end to end, so the strokes run on unbroken across the splits
        and turn with the street. A restriction area on no street takes its own long axis. A
        solid area (`pattern=solid`) is painted over the hatching it lies on, so none is struck
        there - a curb extension laid across a hatched shoulder - and none is on a bikeway, whose
        lane and buffer are its own: its posts stand on asphalt."""
        covered = unary_union([self.solid(), *self.bikeway])
        if not covered.is_empty:
            self.hatched = [(piece, name) for part, name in self.hatched
                            for piece in _polygons(part.difference(covered))]
        merged = _seamless([part for part, _name in self.hatched])
        for area in _polygons(merged):
            self.out["lane_narrowing_edge_lines"] += line_parts(area.exterior)
        by_street: dict[str | None, list[Polygon]] = defaultdict(list)
        for part, name in self.hatched:
            by_street[name if name in self.street_lines else None].append(part)
        for name, parts in by_street.items():
            area = _seamless(parts)
            if name is None:
                for piece in _polygons(area):
                    self.strokes(*_long_axis(piece), wide=False)
                continue
            shapely.prepare(area)
            for line in getattr(linemerge(self.street_lines[name]), "geoms", None) or [
                    linemerge(self.street_lines[name])]:
                self.strokes(line, area, self.street_width[name], wide=self.street_mph[name] >= HATCH_WIDE_MPH)
        # Solid restriction areas: filled in their colour's channel, outlined in white.
        for colour, parts in self.filled.items():
            for piece in _polygons(_seamless(parts)):
                self.out[f"{colour}_fill_polygons"] += _rings(piece)
                self.out["lane_narrowing_edge_lines"] += line_parts(piece.exterior)
        # Coloured restriction areas: their own outline and strokes, in their colour's channels.
        for colour, parts in self.hatched_coloured.items():
            for piece in _polygons(_seamless(parts)):
                self.out[f"{colour}_hatch_edge_lines"] += line_parts(piece.exterior)
                self.strokes(*_long_axis(piece), wide=False, channel=f"{colour}_hatch_stroke_lines")

    def strokes(self, along: LineString, area: BaseGeometry, reach: float, wide: bool,
                channel: str | None = None) -> None:
        """Strokes at 45 degrees to `along`, from points HATCH_SPACING_M apart along it - the
        longitudinal spacing - `reach` either side, clipped to `area`; in the wide strokes'
        channel where the street is posted at HATCH_WIDE_MPH or more."""
        channel = channel or ("lane_narrowing_hatch_wide_lines" if wide else "lane_narrowing_hatch_lines")
        for at in np.arange(HATCH_SPACING_M / 2, along.length, HATCH_SPACING_M):
            p = np.asarray(along.interpolate(at).coords[0])
            t = tangent(along, at)
            angle = math.radians(HATCH_ANGLE_DEG)                  # off the street
            d = math.cos(angle) * t + math.sin(angle) * np.array([-t[1], t[0]])
            stroke = LineString([p - d * reach, p + d * reach])
            for piece in line_parts(stroke.intersection(area)):
                self.out[channel].append([piece[0], piece[-1]])

    def kerb(self, way: dict) -> None:
        """A kerb at its `kerb:height`, else its `kerb=*` reveal - a lowered one tagged
        `wheelchair=yes` (wiki Key:wheelchair: passable in a wheelchair, which is what makes a
        curb ramp) flush with the road. An untagged one is not guessed at: src/osm_osc.py reports
        each a crossing meets, for mapping."""
        line = self.frame.line(way.get("coords_wgs84") or [])
        if line is None:
            return
        tags = way["tags"]
        height = width_m(tags.get("kerb:height"))
        if height is None and tags.get("kerb") == "lowered" and tags.get("wheelchair") == "yes":
            height = RAMP_HEIGHT_M
            self.stats["lowered kerbs flush: curb ramps (wheelchair=yes)"] += 1
        if height is None:
            height = KERB_HEIGHT_M.get(tags.get("kerb", "raised"), KERB_HEIGHT_M["raised"])
        self.out["kerbs"].append({"coords": line_parts(line)[0], "height_m": height})

    def apron(self, way: dict) -> None:
        """An `area:highway=apron` area: a truck apron's surface - concrete, its top kerb.apron above the
        road, no paint on it. Its outline is cut out of the paint (on_carriageway)."""
        line = self.frame.line(way["coords_wgs84"])
        if line is not None and len(line.coords) >= 4:
            apron = Polygon(line.coords).buffer(0)
            self.aprons.append(apron)
            self.out["truck_aprons"] += _rings(apron)

    def paved(self, way: dict, closed: bool) -> None:
        line = self.frame.line(way["coords_wgs84"])
        if line is None:
            return
        if closed and way["tags"].get("parking") == "lane":
            # A parking lane mapped as its own area is ON the carriageway: it is paint, its
            # outline marked where `markings=yes`, not a lot paved beside the road.
            if way["tags"].get("markings") == "yes":
                self.out["parking_edge_lines"] += line_parts(Polygon(line.coords).buffer(0).exterior)
            return
        rings = (_rings(Polygon(line.coords).buffer(0)) if closed and len(line.coords) >= 4
                 else _strip(line, self.width(way["tags"], "width", "service") / 2))
        self.out["paved_surfaces"] += [_paving(ring, way["tags"]) for ring in rings]

    def sidewalks_off_the_street(self) -> None:
        """Sidewalks stop where the street, or a ramp's tactile pad, begins: they stand at kerb
        height, above both, so a sidewalk strip drawn over a junction's corner would cover the
        road. A sidewalk runs on across a driveway, a lot's mouth or an apron, as it is built -
        the slab stands above the paving and draws over it."""
        paving = unary_union([self.carriageway(), _union(self.out["tactile_paving_polygons"])])
        # Where an asphalt walk meets a concrete one, each keeps its own slab: no two overlap.
        asphalt = _union(self.out["sidewalks_asphalt"]).difference(paving)
        concrete = _union(self.out["sidewalks"]).difference(paving).difference(asphalt)
        for key, shape in (("sidewalks", concrete), ("sidewalks_asphalt", asphalt)):
            self.out[key] = [ring for part in _hole_free(shape) for ring in _rings(part)]

    @functools.cached_property
    def centrelines(self) -> list[LineString]:
        """Every named street's centreline. Read after the roads."""
        return [one for lines in self.street_lines.values() for one in lines]

    def away(self, line: LineString) -> tuple[np.ndarray, np.ndarray] | None:
        """A kerb's middle, and the unit normal there pointing away from the nearest street."""
        if not self.centrelines:
            return None
        middle = np.asarray(line.interpolate(0.5, normalized=True).coords[0])
        t = tangent(line, line.length / 2)
        street = min(self.centrelines, key=lambda one: one.distance(Point(middle)))
        normal = np.array([-t[1], t[0]])
        if np.dot(normal, middle - np.asarray(street.interpolate(street.project(Point(middle))).coords[0])) < 0:
            normal = -normal
        return middle, normal

    def tactile(self, kerb: dict, crossings: list[dict]) -> None:
        """A curb ramp's detectable warning surface (`tactile_paving=yes`): a pad RAMP_WIDTH_M wide
        and TACTILE_DEPTH_M deep at the foot of each ramp, behind the kerb, away from the street.
        OSM maps where a ramp is - where a footway crossing meets the kerb - not how wide it is,
        so each pad is centred there at the ramp's minimum width (tactile.width), not spread
        along a lowered kerb that also carries the ramp's flares or the rest of the corner.
        - a kerb way: a pad along it about each point a crossing meets it, at a node they share or
          across it;
        - a kerb node on a crossing way: a pad square to that crossing, from the node away from the
          street, along the direction of travel.
        A tactile kerb no crossing meets says nothing of where its ramp is, so draws none."""
        if kerb["tags"].get("tactile_paving") != "yes":
            return
        half = RAMP_WIDTH_M / 2
        line = self.frame.line(kerb.get("coords_wgs84") or [])
        if line is None:                         # a kerb node: on the crossing whose ramp it is
            at = np.asarray(self.frame.point(kerb["lon"], kerb["lat"]))
            for crossing in crossings:
                ids = crossing.get("node_ids") or []
                path = self.frame.line(crossing.get("coords_wgs84") or [])
                if kerb["id"] not in ids or path is None or len(ids) != len(path.coords):
                    continue
                i = ids.index(kerb["id"])
                coords = np.asarray(path.coords)
                ends = [coords[j] for j in (i - 1, i + 1) if 0 <= j < len(coords)]
                if not ends or not self.centrelines:
                    continue
                # away from the street: the neighbouring vertex further from its nearest centreline
                far = max(ends, key=lambda c: min(one.distance(Point(c)) for one in self.centrelines))
                d = (far - at) / max(float(np.linalg.norm(far - at)), 1e-9)
                w = np.array([-d[1], d[0]])
                self.out["tactile_paving_polygons"].append(
                    [list(at - w * half), list(at + w * half), list(at + w * half + d * TACTILE_DEPTH_M),
                     list(at - w * half + d * TACTILE_DEPTH_M), list(at - w * half)])
                self.stats["tactile paving pads (kerb node on a crossing)"] += 1
                return
            self.stats["tactile paving on a kerb node no crossing passes: not drawn"] += 1
            return
        if (away := self.away(line)) is None:
            return
        middle, normal = away
        ahead = np.asarray(line.interpolate(min(line.length / 2 + TANGENT_M, line.length)).coords[0])
        left = np.cross(np.append(ahead - middle, 0.0), np.append(normal, 0.0))[2] > 0
        ramps = [line.project(at) for crossing in crossings
                 if (at := meeting(kerb, line, crossing, self.frame)) is not None]
        if not ramps:
            self.stats["tactile paving on a kerb no crossing meets: not drawn"] += 1
            return
        for at in ramps:
            # Off the kerb's own vertices, not resampled stations: a corner ramp's curve would be cut.
            piece = substring(line, max(at - half, 0.0), min(at + half, line.length))
            pad = piece.buffer(TACTILE_DEPTH_M if left else -TACTILE_DEPTH_M, single_sided=True,
                               cap_style="flat", join_style="round")
            self.out["tactile_paving_polygons"] += _rings(pad)
            self.stats["tactile paving pads (kerb way, at a crossing)"] += 1

    def mouths(self, layers: dict) -> None:
        """Each lowered kerb's driveway mouth, paved - a rendering of what OSM maps (the lowered
        kerb, the driveway, the sidewalk, the lot), not a surface OSM has: a `kerb=lowered` way is
        where traffic leaves the street, so what lies between it and where that traffic goes is
        paved, the whole kerb wide.
        - one a footway crossing meets is that crossing's ramp - a landing, not a mouth;
        - one a driveway or parking aisle crosses is paved out to the sidewalk the branch crosses
          nearest the kerb, through that sidewalk's band - as far as the branch itself is paved;
        - any other is paved out to the lot (`amenity=parking`) or `highway=*` area met first
          straight out behind it, away from its street, where no building or other kerb is met
          before it - through any sidewalk, as a driveway is.
        Built after the buildings, which it reads; the sidewalk draws over it."""
        branches = layers["driveways"] + layers["parking_aisles"]
        areas = [Polygon(line.coords).buffer(0).exterior
                 for way in layers["parking_lots"] + layers["highway_areas"]
                 if way["tags"].get("parking") != "lane"
                 and (line := self.frame.line(way["coords_wgs84"])) is not None and len(line.coords) >= 4]
        blockers = [Polygon(b["coords"]).exterior for b in self.out["buildings"] if len(b["coords"]) >= 4]
        kerb_lines = {way["id"]: line for way in layers["kerbs"]
                      if (line := self.frame.line(way.get("coords_wgs84") or [])) is not None}
        west, south, east, north = self.carriageway().bounds
        reach = math.hypot(east - west, north - south)

        def first(ray: LineString, edges: list) -> float:
            start = Point(ray.coords[0])
            return min((start.distance(ray.intersection(e)) for e in edges if ray.intersects(e)), default=math.inf)

        for kerb in layers["kerbs"]:
            line = kerb_lines.get(kerb["id"])
            if line is None or kerb["tags"].get("kerb") not in ("lowered", "flush"):
                continue
            if meets(kerb, line, layers["crossings"], self.frame):
                continue
            back, more = None, []
            for path in meets(kerb, line, branches, self.frame):
                met = [(path.intersection(walk).distance(line), walk, way) for way in layers["sidewalks"]
                       if (walk := self.frame.line(way["coords_wgs84"])) is not None and walk.intersects(path)]
                if met:
                    _d, walk, way = min(met, key=lambda m: m[0])
                    back = [walk.interpolate(walk.project(Point(c))).coords[0] for c in line.coords]
                    along = sorted(walk.project(Point(c)) for c in back)
                    more = [substring(walk, along[0], along[-1]).buffer(
                        self.width(way["tags"], "width", "sidewalk") / 2, cap_style="flat")]
                    self.stats["driveway mouths: to the sidewalk the driveway crosses"] += 1
                    break
            if back is None:
                if (away := self.away(line)) is None:
                    continue
                middle, normal = away
                ray = LineString([middle, middle + normal * reach])
                between = first(ray, blockers + [o for kid, o in kerb_lines.items() if kid != kerb["id"]])
                met = [(d, edge) for edge in areas if (d := first(ray, [edge])) < between]
                if not met:
                    self.stats["lowered kerbs with nothing paved straight behind them"] += 1
                    continue
                _d, edge = min(met, key=lambda m: m[0])
                back = [edge.interpolate(edge.project(Point(c))).coords[0] for c in line.coords]
                self.stats["driveway mouths: to the lot behind"] += 1
            mouth = unary_union([Polygon([*line.coords, *back[::-1]]).buffer(0), *more])
            self.out["paved_surfaces"] += [{"coords": ring} for ring in _rings(mouth)]

    def off_the_street(self, at: np.ndarray, outward: np.ndarray, limit: float) -> np.ndarray | None:
        """The first point from `at` along `outward` (a unit vector) standing SIGNAL_CLEARANCE_M from
        the drawn street - None if there is none before `limit`."""
        road = self.carriageway()
        for d in np.arange(0.0, limit, SEARCH_STEP_M):
            if not road.contains(point := Point(at + outward * d)) and road.distance(point) >= SIGNAL_CLEARANCE_M:
                return at + outward * d
        return None

    def signals(self, controls: list[dict], crossings: list[dict]) -> None:
        """Signal hardware where OSM maps it. OSM maps a signalized junction (a
        `highway=traffic_signals` node) and how its heads are held (`support=*`), not where each
        pole stands, so the poles follow the rule confirmed against street view for Broad &
        Greenwood: one at each corner, on the corner of the leg whose left edge (looking out from
        the junction) forms it, its head facing back into the junction - the far-side signal for
        traffic arriving from across it. With `support=mast_arm` the head hangs at the end of an
        arm square to that leg, over its centreline; otherwise it is on the pole (`support=pole`).
        A corner is where two neighbouring legs' edges meet - two legs less than 180 degrees
        apart - and the pole stands SIGNAL_CLEARANCE_M behind where the street ends along the
        corner's bisector. Each end of a `crossing=traffic_signals` crossing gets a pedestrian
        signal facing across it to the other end, with a push button where `button_operated=yes`."""
        for node in controls:
            if node["tags"].get("highway") != "traffic_signals":
                continue
            here = np.asarray(self.frame.point(node["lon"], node["lat"]))
            # Every carriageway the signal controls - a service road's leg too, whose corners
            # have their poles - each half its width out.
            spokes = [(u, self.carriageway_width(self.graph.ways[way]["tags"]) / 2)
                      for u, way in self.graph.spokes(node["id"]) if way in self.road_surfaces]
            if len(spokes) < 3:
                self.stats["traffic signals not at a junction: not drawn"] += 1
                continue
            arm = node["tags"].get("support") == "mast_arm"
            if node["tags"].get("support") is None:
                self.stats["signalized junctions with no support tag: heads drawn on their poles"] += 1
            for (u_a, h_a), (u_b, h_b) in zip(spokes, spokes[1:] + spokes[:1], strict=True):
                if float(u_a[0] * u_b[1] - u_a[1] * u_b[0]) <= 0:
                    continue                         # no corner between them
                left_a = np.array([-u_a[1], u_a[0]])
                # where a's left edge meets b's right edge, each half its carriageway out
                corner = edges_meet(Edge(here + left_a * h_a, u_a, 1),
                                    Edge(here + np.array([u_b[1], -u_b[0]]) * h_b, u_b, -1), 0.0)
                outward = (corner - here) / max(float(np.linalg.norm(corner - here)), 1e-9)
                pole = self.off_the_street(corner, outward, h_a + h_b + SIGNAL_CLEARANCE_M * 4)
                if pole is None:
                    self.stats["signal poles with no corner clear of the street: not drawn"] += 1
                    continue
                self.out["props"].append({
                    "type": "traffic_signal_pole", "position_m": pole.tolist(),
                    "heading_deg": math.degrees(math.atan2(-u_a[1], -u_a[0])),
                    "arm_heading_deg": math.degrees(math.atan2(-left_a[1], -left_a[0])),
                    # out to the leg's centreline: the pole's distance from it, square to the leg
                    "arm_length_m": float(np.dot(pole - here, left_a)) if arm else 0.0})
                self.stats["traffic signal poles"] += 1
        for way in crossings:
            line = self.frame.line(way.get("coords_wgs84") or [])
            if line is None or way["tags"].get("crossing") != "traffic_signals":
                continue
            # From the crossing's middle out along it each way, to where it has left the street:
            # the post stands at its end of the crosswalk, not where the footway goes on to.
            middle = np.asarray(line.interpolate(0.5, normalized=True).coords[0])
            for end in (np.asarray(line.coords[0]), np.asarray(line.coords[-1])):
                outward = (end - middle) / max(float(np.linalg.norm(end - middle)), 1e-9)
                post = self.off_the_street(middle, outward, line.length)
                if post is None:
                    continue
                facing = math.degrees(math.atan2(-outward[1], -outward[0]))
                self.out["props"].append({"type": "pedestrian_signal_head", "position_m": post.tolist(),
                                          "heading_deg": facing, "own_post": True})
                self.stats["pedestrian signal heads"] += 1
                if way["tags"].get("button_operated") == "yes":
                    self.out["props"].append({"type": "pedestrian_pushbutton", "position_m": post.tolist(),
                                              "heading_deg": facing})
                    self.stats["pedestrian push buttons"] += 1

    def building(self, way: dict) -> None:
        line = self.frame.line(way["coords_wgs84"])
        if line is None or len(line.coords) < 4:
            return
        height = way.get("height_m")
        self.stats["building height " + ("from OSM" if height else "DEFAULTED")] += 1
        for ring in _rings(Polygon(line.coords).buffer(0)):
            self.out["buildings"].append({"mesh": False, "coords": ring,
                                          "height_m": height or DEFAULT_BUILDING_HEIGHT_M})


def has_centre_line(tags: dict) -> bool:
    """Whether a way's centre line is painted: a two-way way with 2+ `lanes`, or with
    `overtaking[:forward|:backward]` or `lane_markings=yes` - overtaking is only regulated by a
    centre line - unless `lane_markings=no`."""
    if is_oneway(tags) or tags.get("lane_markings") == "no":
        return False
    return ((_int(tags.get("lanes")) or 0) >= 2 or tags.get("lane_markings") == "yes"
            or any(key == "overtaking" or key.startswith("overtaking:") for key in tags))


class _Across(NamedTuple):
    """The lanes across a way at a station, for a bar traced over them (Reader._across): `bounds`, each
    lane edge's signed offset (left positive), lanes counted left to right; `centre`, the way's point
    there; `tangent` and `normal` (left), its unit directions; `lo` and `hi`, the bar's end offsets."""
    bounds: list[float]
    centre: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    lo: float
    hi: float


def _covered(across: _Across, lanes: list[int]) -> list[int]:
    """Of `lanes`, those a bar from `across.lo` to `across.hi` covers: every lane whose middle lies
    within it, else the one whose middle lies nearest the bar's."""
    mid = {j: (across.bounds[j] + across.bounds[j + 1]) / 2 for j in lanes}
    return [j for j in lanes if across.lo <= mid[j] <= across.hi] or [
        min(lanes, key=lambda j: abs(mid[j] - (across.lo + across.hi) / 2))]


class Held(NamedTuple):
    """A laid stop bar's hold on the lines beside its lanes (Reader.on_carriageway): `edge`, across
    its lanes (padded) at its station; `toward`, the unit vector to its junction; `reach`, how far
    that junction is along the way; `junction`, its node (None with no junctions in the graph)."""
    junction: int | None
    reach: float
    edge: LineString
    toward: np.ndarray


def _swept(edge: LineString, v: np.ndarray) -> Polygon:
    """The rectangle `edge` sweeps moved by `v`."""
    ends = np.asarray(edge.coords)
    return Polygon([*ends, *(ends[::-1] + v)])


def _approach_lanes(tags: dict, n: int, forward: bool) -> list[int]:
    """The lanes of an n-lane way that carry traffic one way: all of a oneway's, else its forward or
    backward lanes as `backward_lanes` splits them."""
    if is_oneway(tags):
        return list(range(n))
    backward = backward_lanes(tags, n)
    return list(range(backward, n)) if forward else list(range(backward))


def lane_count(tags: dict) -> int:
    """A way's travel lanes: its `lanes`, else one on a oneway and two on a two-way way."""
    return _int(tags.get("lanes")) or (1 if is_oneway(tags) else 2)


def carriageway_width_m(tags: dict) -> tuple[float, str]:
    """A way's kerb-to-kerb width: `width` / `width:carriageway`, else a counted fallback."""
    found = tagged_width(tags)
    if found is not None:
        return found, "from OSM"
    if tags.get("highway") == "service":
        return DEFAULT_WIDTHS_M["service"], "DEFAULTED (service)"
    lanes = lane_count(tags)
    # Everything the way's tags put on its carriageway, each as wide as Reader.kerbside lays it:
    # `width` includes lane parking and never street-side parking (wiki Street_parking).
    section = lanes * DEFAULT_WIDTHS_M["lane"]
    for side in ("left", "right"):
        kerb = kerb_section(tags, side)
        section += kerb.shoulder_m + kerb.cycleway_m
        position = sided(tags, "parking", side)
        if position in ("lane", "half_on_kerb"):
            depth = parking_depth_m(tags, side) or DEFAULT_WIDTHS_M["parking"]
            section += depth if position == "lane" else depth / 2
    return section, "DEFAULTED (its tagged section summed)"


def has_lane_lines(tags: dict) -> bool:
    """Whether a way's lane lines are painted (lane_lines): two or more of its `lanes` run the
    same way - every lane of a oneway - unless `lane_markings=no`."""
    if tags.get("lane_markings") == "no":
        return False
    lanes = _int(tags.get("lanes")) or 0
    if is_oneway(tags):
        return lanes >= 2
    backward = backward_lanes(tags, lanes)
    return max(backward, lanes - backward) >= 2


def _lanes_toward(tags: dict, forward: bool) -> int:
    """How many of a two-way way's lanes run its way (`forward`), or against it."""
    lanes = lane_count(tags)
    backward = backward_lanes(tags, lanes)
    return lanes - backward if forward else backward


def backward_lanes(tags: dict, lanes: int) -> int:
    """How many of a two-way way's `lanes` run against it: `lanes:backward`, else what
    `lanes:forward` leaves, else half."""
    backward, forward = _int(tags.get("lanes:backward")), _int(tags.get("lanes:forward"))
    if backward is not None:
        return backward
    return lanes - forward if forward is not None else lanes // 2


# `change:lanes` values that keep traffic in a lane from crossing to its right / its left
# (wiki Key:change; `only_left` is `not_right`, `only_right` is `not_left`).
NO_CHANGE_RIGHT = ("no", "not_right", "only_left")
NO_CHANGE_LEFT = ("no", "not_left", "only_right")
_SWAP_CHANGE = {"not_left": "not_right", "not_right": "not_left",
                "only_left": "only_right", "only_right": "only_left"}


def per_lane(tags: dict, key: str, lanes: int, backward: int) -> list[str | None]:
    """Each lane's `<key>` value (`change:lanes`, `turn:lanes`), lanes left to right across the
    way; None where untagged. A list is read only where it has one value per lane it covers. A
    oneway's is `<key>`; a two-way way's is `<key>:backward` then `<key>:forward`. Lanes run
    against the way (`:backward`, `oneway=-1`) are listed as their drivers see them, so they are
    reversed - and a `change:lanes` value's left and right swapped - into the way's frame."""
    def values(key: str, count: int, against: bool) -> list[str | None]:
        found: list[str | None] = list((tags.get(key) or "").split("|"))
        if len(found) != count:
            return [None] * count
        return [_SWAP_CHANGE.get(v, v) for v in reversed(found)] if against else found
    if is_oneway(tags):
        return values(key, lanes, tags.get("oneway") == "-1")
    return values(f"{key}:backward", backward, True) + values(f"{key}:forward", lanes - backward, False)


def lane_widths(tags: dict) -> list[float | None]:
    """Each lane's width (wiki Key:width:lanes), left to right."""
    return [width_m(w) for w in (tags.get("width:lanes") or "").split("|")]


def _turn_only(value: str | None) -> bool:
    """A mandatory turn lane: indications, and `through` not among them (wiki Key:turn)."""
    indications = {v for v in (value or "").split(";") if v not in ("", "none")}
    return bool(indications) and "through" not in indications


def stall_pitch_m(orientation: str) -> float:
    """How much kerb one standard stall takes: a parallel stall's length; an angled stall's width
    across the kerb, W / sin(angle) - a diagonal bay at stall.diagonal_angle, a perpendicular one
    square to it."""
    if orientation == "parallel":
        return PARALLEL_STALL_M
    angle = DIAGONAL_DEG if orientation == "diagonal" else 90.0
    return STALL_WIDTH_M / math.sin(math.radians(angle))


def _orientation(tags: dict, side: str) -> str:
    return sided(tags, "parking", side, ":orientation") or "parallel"


def parking_depth_m(tags: dict, side: str) -> float | None:
    """How deep a parking lane is off the kerb: its `parking:<side>:width`, else by orientation -
    a diagonal bay `L sin(a) + W cos(a)`, a perpendicular one the stall's length;
    None for a parallel lane, which takes DEFAULT_WIDTHS_M."""
    tagged = width_m(sided(tags, "parking", side, ":width"))
    if tagged:
        return tagged
    angle = {"diagonal": DIAGONAL_DEG, "perpendicular": 90.0}.get(_orientation(tags, side))
    if angle is None:
        return None
    a = math.radians(angle)
    return STALL_BODY_M * math.sin(a) + STALL_WIDTH_M * math.cos(a)


def kerbward(tags: dict, side: str) -> str:
    """Which side of `side`'s cycle lane its kerb is on, as the lane is ridden (wiki Key:separation:
    left and right are the direction a oneway cycle lane is used in). A right lane rides with the
    way; a left lane rides with it on a oneway street, against it on a two-way one."""
    if side == "right":
        return "right"
    return "left" if tags.get("oneway") == "yes" and tags.get("cycleway:left:oneway") != "-1" else "right"


def parking_at_the_kerb(tags: dict, side: str) -> bool:
    """Whether `side`'s parking lies between its cycle lane and the kerb - the lane outside it -
    as `cycleway:<side>:traffic_mode:<kerb side>` says (Proposal:Separation: `parking` there).
    Where it says nothing: a painted `lane` runs outside the parked cars, as a bike lane beside
    parking does (Danny, 2026-10-08); a `track` is at the kerb, the parking outside protecting it."""
    mode = tags.get(f"cycleway:{side}:traffic_mode:{kerbward(tags, side)}")
    if mode is not None:
        return mode == "parking"
    return cycleway(tags, side) == "lane"


class KerbSection(NamedTuple):
    """What a way's tags lay on one side, in metres: the cycle lane and its buffer, the parking
    lane, the shoulder - each 0.0 where the side has none - and whether the cycle lane is the
    one at the kerb, with the parking inside it."""
    cycleway_m: float
    parking_m: float
    shoulder_m: float
    cycleway_at_kerb: bool

    @property
    def inside_m(self) -> float:
        """From the kerb in to the travel lane: all of it."""
        return self.cycleway_m + self.parking_m + self.shoulder_m

    @property
    def cycleway_from_m(self) -> float:
        """From the kerb in to the cycle lane: past the shoulder, and the parking where the lane
        is outside it - kerbside's order."""
        return self.shoulder_m + (0.0 if self.cycleway_at_kerb else self.parking_m)


def kerb_section(tags: dict, side: str) -> KerbSection:
    """`side`'s section as `Reader.kerbside` lays it, from the same lookups and defaults:
    DEFAULT_WIDTHS_M where a width is not tagged, parking_depth_m for the parking lane, and the
    cycle lane at the kerb unless parking_at_the_kerb puts the parking there."""
    cycle = has_cycleway(tags, side)
    return KerbSection(
        width_or_default(tags, f"cycleway:{side}:width", "cycleway")[0]
        + (width_m(tags.get(f"cycleway:{side}:buffer")) or 0.0) if cycle else 0.0,
        parking_depth_m(tags, side) or DEFAULT_WIDTHS_M["parking"] if sided(tags, "parking", side) == "lane" else 0.0,
        (DEFAULT_WIDTHS_M["shoulder"] if (w := shoulder_width(tags, side)) is None else w)
        if shoulder(tags, side) == "yes" else 0.0,
        cycle and not parking_at_the_kerb(tags, side))


def _footpath(tags: dict) -> bool:
    """A paved way on foot that is not a sidewalk or a crossing (those have their own layers):
    `highway=footway` / `pedestrian` unless its `surface` is unpaved, and `highway=path` - a
    generic way, often a trail - only where its `surface` says it is paved."""
    if tags.get("footway") in ("sidewalk", "crossing") or _trail(tags):
        return False
    if tags.get("highway") == "path":
        return tags.get("surface") in ("asphalt", "concrete", "concrete:plates", "concrete:lanes")
    return tags.get("highway") in ("footway", "pedestrian")


def _trail(tags: dict) -> bool:
    """A way on foot or a track whose `surface` is unpaved: drawn as that ground, at grade."""
    return tags.get("highway") in ON_FOOT and SURFACE_MATERIAL.get(tags.get("surface")) in UNPAVED


def _pavement_key(tags: dict) -> str:
    """The output a street's surface goes to, by its material."""
    material = SURFACE_MATERIAL.get(tags.get("surface"), "asphalt")
    return "pavement" if material == "asphalt" else f"pavement_{material}"


def _paving(ring: list, tags: dict) -> dict:
    """A paved-ground ring, and its material where that is not asphalt."""
    material = SURFACE_MATERIAL.get(tags.get("surface"), "asphalt")
    return {"coords": ring} if material == "asphalt" else {"coords": ring, "surface": material}


def rides_along(tags: dict, side: str) -> bool:
    """Whether a `cycleway:<side>` lane's riders travel in the way's direction: the traffic's on
    that side of the way, unless `cycleway:<side>:oneway=-1` says otherwise."""
    along = tags.get("oneway") == "yes" or (tags.get("oneway") != "-1" and side == "right")
    return not along if tags.get(f"cycleway:{side}:oneway") == "-1" else along


def cycleway(tags: dict, side: str) -> str | None:
    """`side`'s cycleway (`cycleway:<side>`, `:both` or the bare key; wiki Key:cycleway)."""
    return sided(tags, "cycleway", side) or tags.get("cycleway")


def has_cycleway(tags: dict, side: str) -> bool:
    """Whether `side` has a cycle lane or track."""
    return cycleway(tags, side) in ("lane", "track")


def _seamless(parts: list[Polygon]) -> BaseGeometry:
    """`parts` as one area. Each way's band ends square to its own last segment, so where the next
    way turns the two miss by millimetres and a plain union keeps them apart - an outline across
    the hatching at every split. Closing by SEAM_M (mitred, so corners stay square) joins them."""
    return (unary_union(parts).buffer(SEAM_M, join_style="mitre")
            .buffer(-SEAM_M, join_style="mitre").buffer(0))


def _hole_free(geometry: BaseGeometry) -> list[Polygon]:
    """`geometry`'s polygons with no holes: one with a hole is cut in two across it, as often as
    it takes. Blender extrudes a ring's outline only, so a hole drawn as a ring would be filled."""
    out = []
    for part in _polygons(geometry):
        if not part.interiors:
            out.append(part)
            continue
        x = Polygon(part.interiors[0]).representative_point().x   # inside the hole, so the cut crosses it
        _west, south, _east, north = part.bounds
        halves = _polygons(split(part, LineString([(x, south - 1.0), (x, north + 1.0)])))
        out += [whole for half in halves for whole in _hole_free(half)] if len(halves) > 1 else [
            Polygon(part.exterior)]
    return out


def _union(rings: list) -> BaseGeometry:
    """Rings - a channel's, say - as one shape."""
    return unary_union([part for ring in rings if len(ring) >= 4 for part in _polygons(Polygon(ring).buffer(0))])


def _joined(run: list[dict], key: str, k: int | None = None) -> LineString:
    """A run's pieces' `key` lines (the `k`th of each, where they hold several) end to end."""
    lines = [p[key] if k is None else p[key][k] for p in run]
    return LineString([c for n, line in enumerate(lines) for c in line[(n > 0):]])


def _axes(area: BaseGeometry) -> tuple[np.ndarray, float]:
    """`area`'s long side, as a vector, and its short side's length - its least rotated rectangle's."""
    sides = np.diff(np.asarray(area.minimum_rotated_rectangle.exterior.coords)[:3], axis=0)
    lengths = np.linalg.norm(sides, axis=1)
    return sides[np.argmax(lengths)], float(np.min(lengths))


def _long_axis(area: BaseGeometry) -> tuple[LineString, BaseGeometry, float]:
    """What a hatched area struck along its own long axis is struck along (Reader.strokes): that
    axis through its centroid, as long either way as the area, the area, and that length."""
    long, _short = _axes(area)
    middle = np.asarray(area.centroid.coords[0])
    return LineString([middle - long, middle + long]), area, float(np.linalg.norm(long))


def _bollard(xy) -> dict:
    return {"type": "bollard", "heading_deg": 0.0, "position_m": list(xy)}


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    return [part for part in getattr(geometry, "geoms", [geometry])
            if isinstance(part, Polygon) and not part.is_empty]


def _short_side(poly: Polygon) -> float:
    """The width of a polygon: the short side of its minimum rotated rectangle."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    return float(np.hypot(*np.diff(rect, axis=0).T).min())


def _tips(poly: Polygon) -> list[Point]:
    """A polygon's two tips along its long axis (the longer side of its minimum rotated rectangle):
    at each extreme, the mean of the outline's vertices within its width of it - a pointed end is
    its vertex, a square end the middle of it. The width, not SEAM_M, because the rectangle's axis
    may tilt a square end's corners apart by more than SEAM_M."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    sides = np.diff(rect, axis=0)
    axis = sides[0] if np.hypot(*sides[0]) >= np.hypot(*sides[1]) else sides[1]
    axis = axis / np.hypot(*axis)
    ring = np.asarray(poly.exterior.coords)[:-1]           # without the ring's closing repeat
    along = ring @ axis
    width = _short_side(poly)
    return [Point(*ring[np.abs(along - extreme) <= width].mean(axis=0))
            for extreme in (along.min(), along.max())]


def _dashes(geometry: BaseGeometry, dash_m: float = DASH_M,
            cycle_m: float = DASH_CYCLE_M) -> list[list[list[float]]]:
    """A broken line: `dash_m` painted in every `cycle_m` along each part of `geometry`."""
    out = []
    for part in line_parts(geometry):
        line = LineString(part)
        at = 0.0
        while at < line.length:
            out += line_parts(substring(line, at, min(at + dash_m, line.length)))
            at += cycle_m
    return out


def _dotted(geometry: BaseGeometry) -> list[list[list[float]]]:
    """A dotted line through a conflict area: CROSSBIKE_DASH_M dashes, CROSSBIKE_DASH_M gaps."""
    return _dashes(geometry, CROSSBIKE_DASH_M, 2 * CROSSBIKE_DASH_M)


def _skip_bars(line: LineString, half_m: float) -> list[list[list[float]]]:
    """Green skip-paint along `line`, `half_m` either side: bars in the dotted line's pattern."""
    return [ring for dash in _dotted(line) for ring in _strip(LineString(dash), half_m)]


def _through_arrow(length_m: float) -> Polygon:
    """A through arrow `length_m` long, in metres (arrow.through_outline: x along the lane from the
    tail, y to its left); longer than arrow.through_length only as the through part of a
    turn-and-through arrow, which carries the same head out along a longer shaft."""
    head = length_m - si("arrow.through_length")
    return Polygon([(x + head if x > 0 else x, y) for x, y in si("arrow.through_outline")])


def _left_arrow() -> Polygon:
    """A left turn arrow, in metres (arrow.left_outline): a shaft bending left between two arcs
    whose centres stand apart, so the bend widens into the head."""
    shape = FIGURES["arrow.left_outline"]
    half = shape.si(shape.extra["shaft_half_width"])
    (ox, oy, outer_r), (ix, iy, inner_r) = (shape.si(shape.extra[k]) for k in ("outer_bend", "inner_bend"))
    bend = np.linspace(0.0, math.pi / 2, 12)
    outer = [(ox + outer_r * math.sin(t), oy - outer_r * math.cos(t)) for t in bend]
    inner = [(ix + inner_r * math.sin(t), iy - inner_r * math.cos(t)) for t in bend[::-1]]
    return Polygon([(0.0, -half), *outer, *shape.si(shape.extra["head"]), *inner, (0.0, half)])


# The `turn:lanes` indications a lane-use arrow is drawn for (wiki Key:turn; MUTCD Figure 3B-24).
LANE_USE_ARROWS = ("left", "through", "right")


def lane_use_arrow(indications: set[str]) -> BaseGeometry | None:
    """The arrow painted in a lane with these `turn:lanes` indications, in metres, x along the lane
    from the tail and y to its left: a turn arrow for `left` and for `right`, a through arrow for
    `through`, on one shaft - Figure 3B-24's arrows, and its turn-and-through arrow where a lane has
    both. None for any other indication: MUTCD has no arrow for a slight, sharp, reverse or merge."""
    if not indications or not indications <= set(LANE_USE_ARROWS):
        return None
    parts = []
    if "through" in indications:
        parts.append(_through_arrow(si("arrow.through_length" if len(indications) == 1 else "arrow.turn_through_length")))
    if "left" in indications:
        parts.append(_left_arrow())
    if "right" in indications:
        parts.append(_mirror(_left_arrow(), 1.0, -1.0, origin=(0.0, 0.0)))
    return unary_union(parts)


def bike_lane_marking(arrow: bool = True) -> list[Polygon]:
    """A bike lane's marking (MUTCD 9C.04, Figure 9C-3), in metres, x along the lane from its
    upstream end and y to its left: the bicycle symbol (bike_lane.symbol_shape), and with `arrow`
    its through arrow beyond it. Pieces, not one shape: a wheel is a ring, which a single outline
    without holes cannot draw, so each is two half-rings."""
    length = si("bike_lane.symbol_length")
    shape = FIGURES["bike_lane.symbol_shape"]
    stroke = shape.value * length
    parts: list[Polygon] = []
    for x, y, along, across in shape.extra["wheels"]:
        ring = shapely.affinity.scale(Point(x * length, y * length).buffer(1.0), along * length, across * length)
        hole = shapely.affinity.scale(Point(x * length, y * length).buffer(1.0),
                                      along * length - stroke, across * length - stroke)
        band = ring.difference(hole)
        for half in (shapely.box(-1e3, -1e3, x * length, 1e3), shapely.box(x * length, -1e3, 1e3, 1e3)):
            parts += _polygons(band.intersection(half))
    for line in shape.extra["strokes"]:
        parts.append(LineString([(x * length, y * length) for x, y in line]).buffer(stroke / 2))
    x, y, r = shape.extra["head"]
    parts.append(Point(x * length, y * length).buffer(r * length))
    if arrow:
        tail = length + si("bike_lane.symbol_to_arrow")
        scale = si("bike_lane.arrow_length") / si("arrow.through_length")
        parts.append(Polygon([(tail + x * scale, y * scale) for x, y in si("arrow.through_outline")]))
    return parts


def speed_bar_offsets(mph: float) -> list[float]:
    """Where each optical speed bar lies, in metres back from the drop in the speed limit (MUTCD 2009
    3B.22; FHWA-HRT-14-020's headways): the upstream headway repeated, then the transition headways
    stepping down to the downstream one, then the downstream headway repeated, each in seconds at
    `mph` a gap rounded up to speed_bar.rounding feet. The first offset is 0, at the drop itself."""
    upstream, downstream = si("speed_bar.upstream_headway"), si("speed_bar.downstream_headway")
    step, rounding = si("speed_bar.headway_step"), in_unit("speed_bar.rounding", "ft")
    transition, headway = [], round(upstream - step, 6)
    while headway > downstream:
        transition.append(headway)
        headway = round(headway - step, 6)
    count = round(si("speed_bar.set_bars"))
    headways = [upstream] * (count - 1) + transition + [downstream] * count
    feet_per_s = mph * 5280 / 3600
    gaps = [math.ceil(feet_per_s * h / rounding - 1e-9) * rounding for h in headways]
    return [offset * FT_TO_M for offset in itertools.accumulate([0.0, *reversed(gaps)])]


def _mph(value: str | None) -> float:
    """A `maxspeed` in mph: "25 mph", or a bare number, which OSM reads as km/h. 0 where unknown."""
    if not value:
        return 0.0
    number = re.match(r"\s*(\d+(?:\.\d+)?)", value)
    if number is None:
        return 0.0
    return float(number.group(1)) * (1.0 if "mph" in value else 0.621371)


def taper_rate(tags: dict) -> float:
    """How far a marking may shift sideways per unit length: the MUTCD taper, L = W*S^2/D at or
    below taper.speed_break, L = W*S above, at the street's `maxspeed` (else speed.default)."""
    mph = _mph(tags.get("maxspeed")) or si("speed.default")
    return si("taper.low_speed_divisor") / mph ** 2 if mph <= si("taper.speed_break") else 1.0 / mph


def _overtaking(tags: dict) -> tuple[str | None, str | None]:
    """A way's overtaking, forward and backward: `overtaking:forward|backward`, else `overtaking`."""
    both = tags.get("overtaking")
    return tags.get("overtaking:forward", both), tags.get("overtaking:backward", both)


def ease(x: float | np.ndarray) -> float | np.ndarray:
    """0 to 1 on an S-curve as `x` runs 0 to 1 (half a cosine): a shift that starts and ends
    parallel to the street, with no corner at either end."""
    return (1.0 - np.cos(np.pi * np.clip(x, 0.0, 1.0))) / 2.0


def _flip(key: str) -> str:
    """A tag key seen from a way drawn the other way: its left is this one's right."""
    return re.sub(r"(left|right)", lambda m: "right" if m.group(1) == "left" else "left", key)


def _int(value: str | None) -> int | None:
    try:
        return int(str(value).split(";")[0])
    except ValueError:
        return None


def read(area: str, change: OsmChange | None = None) -> tuple[dict, Reader]:
    """`area`'s OSM layers with `change` applied, and the reader that has drawn them."""
    layers = osm_layers(area, change)
    frame = LocalFrame(SNAPSHOT_AREAS[area])
    areas: dict[str | None, list[Polygon]] = defaultdict(list)
    mouths: list[dict] = []
    boxes: list[Polygon] = []
    aprons: list[dict] = []
    pavement: dict[str, list] = defaultdict(list)
    for way in layers.get("road_areas", []):
        line = frame.line(way["coords_wgs84"])
        if line is not None and len(line.coords) >= 4:
            polygons = _polygons(Polygon(line.coords).buffer(0))
            if way["tags"].get("cycleway") == "two_stage_box":
                boxes += polygons          # paint on the street, drawn by Reader.turn_box
                continue
            if way["tags"].get("area:highway") == "apron":
                aprons.append(way)         # a truck apron, drawn by Reader.apron: not the street's
                continue
            # A driveway's surface (`area:highway=service` + `service=driveway`) is paved ground
            # beside the street, not its carriageway.
            if way["tags"].get("area:highway") == "service" and way["tags"].get("service") == "driveway":
                mouths += [_paving(ring, way["tags"]) for p in polygons for ring in _rings(p)]
                continue
            areas[street_of(way["tags"])].extend(polygons)
            pavement[_pavement_key(way["tags"])] += [
                ring for p in polygons for ring in _rings(p)]
    reader = Reader(frame, dict(areas), StreetGraph(layers["roads"], frame))
    reader.out["paved_surfaces"] += mouths
    for key, rings in pavement.items():
        reader.out[key] += rings
    for way in layers["roads"]:
        if way["tags"].get("highway") == "cycleway" and way["tags"].get("cycleway") == "crossing":
            reader.cycle_crossing(way)
        else:
            reader.road(way)
    for way in aprons:
        reader.apron(way)
    for box in boxes:
        reader.turn_box(box)
    for way in layers["sidewalks"] + [w for w in layers["roads"] if _footpath(w["tags"])]:
        reader.sidewalk(way)
    for way in layers["roads"]:
        if _trail(way["tags"]):
            reader.trail(way)
    for way in layers["road_markings"]:
        reader.restriction(way)
    reader.stripe_centres()
    for way in layers["crossings"]:
        reader.crossing(way)
    for way in layers["stop_lines"]:
        reader.stop_line(way)
    reader.speed_bars_all()
    for way in layers["kerbs"]:
        reader.kerb(way)
        reader.tactile(way, layers["crossings"])
    for way in layers["driveways"] + layers["parking_aisles"]:
        reader.paved(way, closed=False)
    for way in layers["parking_lots"] + layers["highway_areas"]:
        reader.paved(way, closed=True)
    for way in layers["buildings"]:
        reader.building(way)
    reader.mouths(layers)
    reader.sidewalks_off_the_street()
    reader.signals(layers["traffic_control"], layers["crossings"])
    for item in layers.get("bollards", []):
        reader.bollard(item)
    reader.out["tree_points"] = [frame.point(n["lon"], n["lat"]) for n in layers["street_furniture"]
                                 if n["tags"].get("natural") == "tree"]
    reader.hatch_all()
    reader.stall_all()
    reader.markings_all()
    reader.off_other_streets()
    reader.on_carriageway()
    return layers, reader


def osm_world(area: str, proposal: Path | None = None) -> dict:
    """The world JSON for `area`, with `proposal` (an .osc) applied if given."""
    _layers, reader = read(area, load_change(proposal) if proposal is not None else None)
    try:
        from src.render.theme import build_default_theme

        reader.out["theme"] = build_default_theme()
    except Exception as error:  # textures are dressing; a world without them still renders
        reader.stats[f"no textures ({type(error).__name__})"] += 1
    return {**reader.out, "paint": PAINT, "surfaces": SURFACES, "stats": dict(reader.stats)}
