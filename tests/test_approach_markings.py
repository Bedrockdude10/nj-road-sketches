"""An approach reads as one picture (NJ 31 at W Delaware, northbound): 12 ft lanes between a white
edge line and the centre line, and each stop bar across exactly the lanes it stops.

- A shoulder's inner line is an edge line (standards.toml [tag."shoulder:<side>:markings"]):
  solid where its markings are untagged, dotted where `dotted` (a driveway opening, project
  convention), none where `hatched` (the hatching's outline is the line) or `no`. One home:
  `Reader.kerbside`, for both of cross_section's branches.
- A `road_marking=stop_line` is placed by where it is mapped, not by how long it is traced
  (standards.toml [tag.road_marking]): it is drawn across every lane of its approach whose middle it
  covers - else the lane its middle is nearest - lane edge to lane edge, square to the way it
  crosses, at its mapped station. Its approach is the traffic heading for the junction nearest it."""
import numpy as np
import pytest
from shapely.geometry import LineString, Point

from src.osm_world import CENTRE_PAIR_OFFSET_M, FT_TO_M, STOP_BAR_M, LocalFrame, StreetGraph, Reader, taper_rate

FRAME = LocalFrame((-74.80, 40.31, -74.78, 40.33))
FT = FT_TO_M


def _way(way_id: int, nodes: list[int], xy: list[tuple[float, float]], tags: dict) -> dict:
    return {"id": way_id, "node_ids": nodes, "tags": tags,
            "coords_wgs84": [list(FRAME.wgs84(x, y)) for x, y in xy]}


# A four-way junction at the origin, node 11: the south leg runs north into it (way 1), the north
# leg out of it (way 3), and the cross street runs west to east through it (way 2).
SOUTH = {"highway": "trunk", "lanes": "3", "lanes:forward": "2", "lanes:backward": "1",
         "turn:lanes:forward": "left|through", "width": "42'",
         "shoulder:left": "yes", "shoulder:left:width": "3'",
         "shoulder:right": "yes", "shoulder:right:width": "3'"}
NORTH = {"highway": "trunk", "lanes": "2", "width": "30'"}
CROSS = {"highway": "residential", "width": "24'"}        # no `lanes`: lane_count's two


def _reader(south: dict = SOUTH) -> tuple[Reader, dict]:
    roads = {1: _way(1, [10, 11], [(0, -150), (0, 0)], south),
             3: _way(3, [11, 12], [(0, 0), (0, 150)], NORTH),
             2: _way(2, [20, 11, 21], [(-150, 0), (0, 0), (150, 0)], CROSS)}
    reader = Reader(FRAME, {}, StreetGraph(list(roads.values()), FRAME))
    for way in roads.values():
        reader.road(way)
    reader.stripe_centres()
    return reader, roads


def _bar(reader: Reader, a: tuple[float, float], b: tuple[float, float]):
    """The bar drawn for a stop line mapped from `a` to `b` (local metres)."""
    reader.stop_line(_way(99, [98, 99], [a, b], {"road_marking": "stop_line"}))
    return reader.stop_bars[-1]


# Offsets on the south leg, left of its direction (west, -x) positive: shoulders 3 ft, then three
# 12 ft lanes - southbound 18..6, the left turn 6..-6, the through lane -6..-18.
@pytest.mark.parametrize("a_x, b_x, y, want_x", [
    # the through bar, traced from inside the turn lane out across the shoulder
    (3 * FT, 23 * FT, -8.0, (6 * FT, 18 * FT)),
    # the turn bar, set back, traced across the centre line: it stops at the centre line
    (1 * FT, -9 * FT, -18.0, (-6 * FT, 6 * FT)),
    # a stub covering no lane's middle: the lane its middle is nearest (the turn lane's, at 0)
    (2 * FT, 7 * FT, -8.0, (-6 * FT, 6 * FT)),
])
def test_a_stop_bar_spans_the_lanes_it_is_placed_on(a_x, b_x, y, want_x):
    reader, _ = _reader()
    bar = _bar(reader, (a_x, y), (b_x, y))
    minx, miny, maxx, maxy = bar.bounds
    assert (minx, maxx) == pytest.approx(want_x, abs=0.03)
    # square to the way, at its mapped station, as wide as a bar
    assert (miny, maxy) == pytest.approx((y - STOP_BAR_M / 2, y + STOP_BAR_M / 2), abs=0.02)


def test_the_approach_is_the_traffic_heading_for_the_junction():
    reader, _ = _reader()
    # the north leg leaves the junction: its bar stops southbound traffic, on its left (west),
    # one 15 ft lane from the centre line to the kerb
    bar = _bar(reader, (-2 * FT, 8.0), (-10 * FT, 8.0))
    assert (bar.bounds[0], bar.bounds[2]) == pytest.approx((-15 * FT, 0.0), abs=0.03)
    # the cross street runs on through the junction: east of it, a bar stops westbound traffic,
    # on its left (north) - half of an untagged two-way street, traced past its kerb
    bar = _bar(reader, (10.0, 1 * FT), (10.0, 14 * FT))
    assert (bar.bounds[1], bar.bounds[3]) == pytest.approx((0.0, 12 * FT), abs=0.03)


def _at(reader: Reader, x: float) -> list[LineString]:
    """Edge-line pieces along the south leg at x (local metres)."""
    lines = [LineString(p) for p in reader.out["lane_narrowing_edge_lines"] if len(p) >= 2]
    return [ln for ln in lines if all(abs(px - x) < 0.05 for px, _py in ln.coords)
            and all(-150.5 < py < 0.5 for _px, py in ln.coords)]


@pytest.mark.parametrize("extra, left, right", [
    ({}, "solid", "solid"),
    ({"shoulder:right:markings": "dotted"}, "solid", "dotted"),
    ({"shoulder:right:markings": "no"}, "solid", None),
    ({"shoulder:left:markings": "hatched"}, None, "solid"),     # its hatching's outline is the line
    ({"width:lanes": "12'|12'|12'"}, "solid", "solid"),         # laid by width:lanes, the same
    ({"width:lanes": "12'|12'|12'", "shoulder:left:markings": "dotted"}, "dotted", "solid"),
])
def test_a_shoulder_is_edged_by_its_markings(extra, left, right):
    reader, _ = _reader({**SOUTH, **extra})
    for side, want, x in (("left", left, -18 * FT), ("right", right, 18 * FT)):
        pieces = _at(reader, x)
        if want is None:
            assert not pieces, side
        elif want == "solid":
            assert sum(p.length for p in pieces) == pytest.approx(150.0, abs=1.0), side
            assert len(pieces) <= 2, side
        else:
            assert len(pieces) >= 10, side
            assert sum(p.length for p in pieces) < 0.8 * 150.0, side


def test_no_shoulder_no_edge_line():
    reader, _ = _reader({k: v for k, v in SOUTH.items() if not k.startswith("shoulder")})
    assert not _at(reader, -21 * FT / 2) and not _at(reader, 21 * FT / 2)
    assert not [p for p in reader.out["lane_narrowing_edge_lines"] if len(p) >= 2
                and all(-150.5 < py < 0.5 and abs(px) < 7 for px, py in p)]


def test_a_bar_is_where_it_was_mapped_along_the_way():
    reader, _ = _reader()
    bar = _bar(reader, (3 * FT, -30.0), (23 * FT, -30.0))
    assert bar.centroid.distance(Point(12 * FT, -30.0)) < 0.05
    assert np.isclose(bar.area, 12 * FT * STOP_BAR_M, atol=0.01)


def test_a_bar_on_a_short_piece_stops_traffic_heading_for_the_junction():
    # existing.osc splits a street at its stop bar and its crosswalk: the bar is on a short piece
    # that does not reach the junction, near the end of it AWAY from the junction - so its approach
    # is found by where the junction nearest it is, not by which end of that piece is nearer
    roads = [_way(1, [10, 13], [(0, -150), (0, -8)], SOUTH), _way(4, [13, 14], [(0, -8), (0, -3)], SOUTH),
             _way(5, [14, 11], [(0, -3), (0, 0)], SOUTH), _way(3, [11, 12], [(0, 0), (0, 150)], NORTH),
             _way(2, [20, 11, 21], [(-150, 0), (0, 0), (150, 0)], CROSS)]
    reader = Reader(FRAME, {}, StreetGraph(roads, FRAME))
    for way in roads:
        reader.road(way)
    bar = _bar(reader, (3 * FT, -7.9), (23 * FT, -7.9))
    assert (bar.bounds[0], bar.bounds[2]) == pytest.approx((6 * FT, 18 * FT), abs=0.03)


# A stop bar is where its lanes' lines end (standards.toml [tag.road_marking]): the centre line and
# the lane lines beside the lanes it stops go no further toward the junction - a line between two
# lanes ends at the bar nearer the junction, so a set-back turn bar leaves the lane line to the
# through lane's bar. Edge lines run on.
def _lines(reader: Reader, key: str, x: float, y0: float, y1: float) -> list[LineString]:
    """Pieces of `key` lying along x (local metres) between y0 and y1, after the paint is clipped."""
    lines = [LineString(p) for p in reader.out[key] if len(p) >= 2]
    return [ln for ln in lines if all(abs(px - x) < 0.3 for px, _py in ln.coords)
            and all(y0 - 0.5 < py < y1 + 0.5 for _px, py in ln.coords)]


def _reach(pieces: list[LineString], toward: float) -> float:
    """How far toward y = `toward` the pieces reach."""
    ys = [py for ln in pieces for _px, py in ln.coords]
    return max(ys) if toward > 0 else min(ys)


def test_a_stop_bar_ends_the_lines_of_the_lanes_it_stops():
    reader, _ = _reader({**SOUTH, "overtaking": "no"})
    _bar(reader, (1 * FT, -18.0), (-9 * FT, -18.0))        # the turn bar, set back
    _bar(reader, (3 * FT, -8.0), (23 * FT, -8.0))          # the through bar
    _bar(reader, (-2 * FT, 8.0), (-10 * FT, 8.0))          # southbound, on the north leg
    reader.on_carriageway()
    # the double yellow beside the turn lane ends at the turn bar, both stripes
    for x in (-6 * FT - 0.1, -6 * FT + 0.1):
        assert _reach(_lines(reader, "bike_lane_contraflow_lines", x, -150, 0), +1) \
            == pytest.approx(-18.0, abs=0.2), x
    # the lane line between the turn and the through lane runs on to the through bar
    assert _reach(_lines(reader, "lane_lines", 6 * FT, -150, 0), +1) == pytest.approx(-8.0, abs=0.2)
    # on the north leg (its centre line dashed) none of it is past the southbound bar
    for x in (-0.1, 0.1):
        assert _reach(_lines(reader, "bike_lane_contraflow_lines", x, 0, 150), -1) > 8.0 - 0.2, x
    # the edge line runs on to the junction
    assert _reach(_at(reader, 18 * FT), +1) == pytest.approx(0.0, abs=0.5)


def test_without_a_stop_bar_the_lines_run_to_the_junction():
    reader, _ = _reader({**SOUTH, "overtaking": "no"})
    reader.on_carriageway()
    assert _reach(_lines(reader, "bike_lane_contraflow_lines", -6 * FT - 0.1, -150, 0), +1) \
        == pytest.approx(0.0, abs=0.5)
    assert _reach(_lines(reader, "lane_lines", 6 * FT, -150, 0), +1) == pytest.approx(0.0, abs=0.5)


def test_a_set_back_bar_leaves_the_lane_line_to_the_through_bar_across_a_split():
    # existing.osc splits the street at its stop bars: the through bar sits on a short piece that
    # ends behind it, short of the set-back turn bar - the lane line between them still runs on
    # from the turn bar to the through bar, unbroken
    south = {**SOUTH, "overtaking": "no"}
    roads = [_way(1, [10, 13], [(0, -150), (0, -8)], south), _way(4, [13, 14], [(0, -8), (0, -3)], south),
             _way(5, [14, 11], [(0, -3), (0, 0)], south), _way(3, [11, 12], [(0, 0), (0, 150)], NORTH),
             _way(2, [20, 11, 21], [(-150, 0), (0, 0), (150, 0)], CROSS)]
    reader = Reader(FRAME, {}, StreetGraph(roads, FRAME))
    for way in roads:
        reader.road(way)
    reader.stripe_centres()
    _bar(reader, (1 * FT, -18.0), (-9 * FT, -18.0))        # the turn bar, on the long piece
    _bar(reader, (3 * FT, -7.9), (23 * FT, -7.9))          # the through bar, on the short one
    reader.on_carriageway()
    lane_line = _lines(reader, "lane_lines", 6 * FT, -150, 0)
    assert _reach(lane_line, +1) == pytest.approx(-7.9, abs=0.2)
    between = sum(ln.intersection(LineString([(6 * FT, -18.0), (6 * FT, -7.9)]).buffer(0.3, cap_style="flat")).length
                  for ln in lane_line)
    assert between == pytest.approx(10.1, abs=0.3)
    assert _reach(_lines(reader, "bike_lane_contraflow_lines", -6 * FT - 0.1, -150, 0), +1) \
        == pytest.approx(-18.0, abs=0.2)


# A flush median's approaches are no-passing (MUTCD 2009 3B.10 07, 3B.24 01): a centre line with no
# `overtaking` tagged is a solid double yellow within one taper length L of a yellow flush median
# (`road_marking=restriction` + `colour=yellow`) - L = W*S^2/60 at the way's `maxspeed`, W the
# median's width (taper_rate) - and dashed beyond it. A tagged `overtaking` is drawn as tagged.
MEDIAN_W_FT = 12.0


def _median_reader(tags: dict) -> Reader:
    """A two-lane street from y=-300 to 300 with a 12 ft flush median from y=50 to 150, drawn."""
    road = _way(1, [1, 2], [(0, -300), (0, 300)], {"highway": "trunk", "lanes": "2", "width": "30'", **tags})
    reader = Reader(FRAME, {}, StreetGraph([road], FRAME))
    reader.road(road)
    w = MEDIAN_W_FT / 2 * FT
    reader.restriction(_way(50, [51, 52, 53, 54, 51], [(-w, 50), (w, 50), (w, 150), (-w, 150), (-w, 50)],
                            {"road_marking": "restriction", "colour": "yellow"}))
    reader.stripe_centres()
    reader.on_carriageway()
    return reader


def _painted(reader: Reader, x: float, y0: float, y1: float) -> float:
    """Metres of centre line along x (local metres) between y0 and y1."""
    strip = LineString([(x, y0), (x, y1)]).buffer(0.05, cap_style="flat")
    return sum(LineString(p).intersection(strip).length
               for p in reader.out["bike_lane_contraflow_lines"] if len(p) >= 2)


@pytest.mark.parametrize("mph", [35, 25])
def test_a_flush_medians_approaches_are_no_passing(mph):
    reach = MEDIAN_W_FT * mph ** 2 / 60 * FT
    reader = _median_reader({"maxspeed": f"{mph} mph"})
    for x in (-CENTRE_PAIR_OFFSET_M, CENTRE_PAIR_OFFSET_M):
        # solid, both stripes, from L short of each end of the median to it
        assert _painted(reader, x, 50 - reach + 1, 49) == pytest.approx(reach - 2, abs=0.3), x
        assert _painted(reader, x, 151, 150 + reach - 1) == pytest.approx(reach - 2, abs=0.3), x
        # none across the median, whose own outline carries the centre line past it
        assert _painted(reader, x, 51, 149) == 0.0, x
        # beyond L, no double
        assert _painted(reader, x, -280, 50 - reach - 3) == 0.0, x
        assert _painted(reader, x, 150 + reach + 3, 280) == 0.0, x
    # beyond L, dashed down the middle: 10 ft in every 40
    for y0, y1 in ((-280, 50 - reach - 3), (150 + reach + 3, 280)):
        assert 0.15 < _painted(reader, 0.0, y0, y1) / (y1 - y0) < 0.35


def test_a_tagged_overtaking_is_drawn_as_tagged_beside_a_median():
    reader = _median_reader({"maxspeed": "35 mph", "overtaking": "yes"})
    for x in (-CENTRE_PAIR_OFFSET_M, CENTRE_PAIR_OFFSET_M):
        assert _painted(reader, x, 0, 49) == 0.0, x
    assert 0.15 < _painted(reader, 0.0, 0, 49) / 49 < 0.35


def test_an_untagged_centre_line_stops_where_another_street_begins():
    # striped after the medians are read, it is still its own way's paint, cut out of the streets
    # it meets (Reader.off_other_streets): the cross street's dashes none across the legs
    reader, _ = _reader()
    reader.off_other_streets()
    across = LineString([(-4.0, 0.0), (4.0, 0.0)]).buffer(0.3, cap_style="flat")
    assert sum(LineString(p).intersection(across).length
               for p in reader.out["bike_lane_contraflow_lines"] if len(p) >= 2) == 0.0
    assert _painted(reader, 0.0, 20, 150) > 0          # the north leg's own dashes are there


# A centre line never jumps where OSM splits a street (Reader.stripe_centres): where one piece's
# centre line ends off where the piece carrying it on (StreetGraph.onward) begins - beside a turn
# lane it is laid off the way - the piece with fewer lanes shifts to meet the other's, straight,
# over the MUTCD taper for the shift at its speed (taper_rate; MUTCD 2009 3B.10 01's tapered line);
# with as many lanes, each meets the other midway. At a junction, only where the more-lanes piece's
# extra lane begins - the traffic in it enters the piece there (a turn bay opening at a side
# street) - never where it ends, turning there: the legs' centre lines are each their own.
TURN = {"highway": "trunk", "name": "Main St", "maxspeed": "35 mph", "width": "40'", "overtaking": "no",
        "lanes": "3", "lanes:forward": "1", "lanes:backward": "2", "turn:lanes:backward": "left|none"}
THROUGH = {"highway": "trunk", "name": "Main St", "maxspeed": "35 mph", "width": "40'", "overtaking": "no",
           "lanes": "2"}


def _centre_x(reader: Reader, y: float) -> float:
    """The middle of the double yellow across y (local metres): its two stripes, averaged."""
    across = LineString([(-20, y), (20, y)])
    hits = [LineString(p).intersection(across) for p in reader.out["bike_lane_contraflow_lines"] if len(p) >= 2]
    xs = [hit.x for hit in hits if hit.geom_type == "Point"]
    assert len(xs) == 2, (y, xs)
    return sum(xs) / 2


@pytest.mark.parametrize("side_street", [False, True])
def test_a_centre_line_tapers_to_the_next_pieces_instead_of_jumping(side_street):
    # the turn lane's piece runs north to y=0, the two-lane piece on from there; its southbound turn
    # lane begins at y=0 - with a side street there too, a junction
    a = _way(1, [1, 2], [(0, -300), (0, 0)], TURN)
    b = _way(2, [2, 3], [(0, 0), (0, 300)], THROUGH)
    ways = [a, b] + ([_way(4, [2, 5], [(0, 0), (150, 0)], CROSS)] if side_street else [])
    reader = Reader(FRAME, {}, StreetGraph(ways, FRAME))
    assert (2 in reader.graph.junctions) == side_street
    for way in ways:
        reader.road(way)
    reader.stripe_centres()
    reader.on_carriageway()
    d = _centre_x(reader, -50)                 # beside the turn lane, off the way
    assert abs(d) > 0.5
    reach = abs(d) / taper_rate(THROUGH)
    # the turn lane's piece keeps its own, to its end
    for y in (-reach / 2, -0.5):
        assert _centre_x(reader, y) == pytest.approx(d, abs=0.05), y
    # the two-lane piece starts where it ended and tapers, straight, back on to its way
    assert _centre_x(reader, 0.5) == pytest.approx(d * (1 - 0.5 / reach), abs=0.05)
    assert _centre_x(reader, reach / 2) == pytest.approx(d / 2, abs=0.05)
    for y in (reach + 1, 150):
        assert _centre_x(reader, y) == pytest.approx(0.0, abs=0.05), y


def test_a_centre_line_does_not_taper_across_a_junction():
    # the legs of one street through a junction: the south leg's centre line, beside its turn lane,
    # stays off its way to the junction
    named = {"name": "Main St"}
    roads = {1: _way(1, [10, 11], [(0, -150), (0, 0)], {**SOUTH, **named, "overtaking": "no"}),
             3: _way(3, [11, 12], [(0, 0), (0, 150)], {**NORTH, **named, "overtaking": "no"}),
             2: _way(2, [20, 11, 21], [(-150, 0), (0, 0), (150, 0)], CROSS)}
    reader = Reader(FRAME, {}, StreetGraph(list(roads.values()), FRAME))
    for way in roads.values():
        reader.road(way)
    reader.stripe_centres()
    d = _centre_x(reader, -60)
    assert abs(d) > 0.5
    assert _centre_x(reader, -2) == pytest.approx(d, abs=0.05)
    assert _centre_x(reader, 2) == pytest.approx(0.0, abs=0.05)


# The way that carries a street on (StreetGraph.onward) - one home, which the centre line's taper,
# Stations and osm_osc all read: a driveway (`highway=service`, not a street) touching the join
# does not stop it, and a route mapped by `ref` alone (an unnamed state highway) is one street by
# its `ref`, as by a `name`, through a side street's junction.
ROUTE = {"highway": "trunk", "lanes": "2", "ref": "NJ 31"}


def test_a_driveway_at_the_join_does_not_stop_the_street_carrying_on():
    ways = [_way(1, [1, 2], [(0, -300), (0, 0)], ROUTE), _way(2, [2, 3], [(0, 0), (0, 300)], ROUTE),
            _way(4, [2, 5], [(0, 0), (40, 0)], {"highway": "service", "service": "driveway"})]
    graph = StreetGraph(ways, FRAME)
    assert graph.onward(1, -1) == (2, 0)
    assert graph.onward(2, 0) == (1, -1)


def test_an_unnamed_route_carries_on_by_its_ref_through_a_junction():
    ways = [_way(1, [1, 2], [(0, -300), (0, 0)], ROUTE), _way(2, [2, 3], [(0, 0), (0, 300)], ROUTE),
            _way(4, [2, 5], [(0, 0), (150, 0)], CROSS)]
    graph = StreetGraph(ways, FRAME)
    assert 2 in graph.junctions
    assert graph.onward(1, -1) == (2, 0)
    assert graph.onward(4, 0) is None          # the side street ends there


# A centre line meeting a flush median ends at its tip (Reader.stripe_centres): the median's outline
# carries it past the median (MUTCD 2009 3B.24 01), so where the way runs on beside the median before
# entering it, the line is cut where the way passes the tip and shifts, straight, on to the tip over
# the taper for the shift (taper_rate). A tip is the median's furthest point along its length at
# that end (a square end: the middle of it).
def test_a_centre_line_runs_into_a_flush_medians_tip():
    road = _way(1, [1, 2], [(0, -300), (0, 300)], THROUGH)
    reader = Reader(FRAME, {}, StreetGraph([road], FRAME))
    reader.road(road)
    # a wedge from a tip 1.5 m east of the way at y=60 to a square end at y=160: the way enters it
    # through its west side at y=120
    reader.restriction(_way(50, [51, 52, 53, 51], [(1.5, 60), (4.0, 160), (-1.0, 160), (1.5, 60)],
                            {"road_marking": "restriction", "colour": "yellow"}))
    reader.stripe_centres()
    reader.on_carriageway()
    reach = 1.5 / taper_rate(THROUGH)
    # on the way short of the taper, half way over half way along it, at the tip at its end
    assert _centre_x(reader, 60 - reach - 2) == pytest.approx(0.0, abs=0.05)
    assert _centre_x(reader, 60 - reach / 2) == pytest.approx(0.75, abs=0.1)
    ends = [pt for p in reader.out["bike_lane_contraflow_lines"] if len(p) >= 2
            for pt in (p[0], p[-1]) if 50 < pt[1] < 70]
    assert len(ends) == 2
    assert np.mean(ends, axis=0) == pytest.approx((1.5, 60.0), abs=0.3)
    # none beside the median, where the way runs on to enter it
    assert _painted(reader, 0.0, 61, 119) == 0.0
    for x in (-CENTRE_PAIR_OFFSET_M, CENTRE_PAIR_OFFSET_M):
        assert _painted(reader, x, 61, 119) == 0.0, x
    # at the square end the same: it leaves from the middle of it, and tapers back on to the way
    assert _centre_x(reader, 160.5) == pytest.approx(1.5, abs=0.1)
    assert _centre_x(reader, 160 + reach + 2) == pytest.approx(0.0, abs=0.05)
