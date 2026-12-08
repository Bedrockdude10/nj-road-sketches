"""Two treatments a proposal can lay (proposals/<area>/<name>.toml), each written as OSM tags and
drawn from them (standards.toml [tag.kerb], [tag."area:highway"], [tag.traffic_calming]):

- A truck apron: an `area:highway=apron` area (taginfo: in use) is its surface - concrete,
  kerb.apron above the road, no paint on it - edged where it meets traffic by a `barrier=kerb` +
  `kerb=apron` way (wiki Key:kerb: a truck apron's kerb). A proposal's `[truck_aprons]` lays one at
  every corner between a leg of a way matching `legs[0]` and one matching `legs[1]`: the carriageway
  outside both legs' travel lanes, from where an apron.car_radius arc on the lanes' edges
  (src/turning.py) leaves one edge to where it meets the other, outside that arc - the turn a car
  keeps - and off every crosswalk (apron_shape).
- Optical speed bars (MUTCD 2009 3B.22): a stretch of street tagged `traffic_calming=markings` (wiki:
  non-physical markings that slow traffic) that ends where `maxspeed` drops is drawn as
  FHWA-HRT-14-020's bars - two on each lane heading for the drop, speed_bar.length across from each
  of the lane's edges, speed_bar.width along it, the last at the drop and the rest back from it at
  the headways at the stretch's posted speed (speed_bar_offsets), as far as the stretch runs. The
  last bar is at the stretch's end facing the drop: the drop may lie further on, past unmarked
  street at the stretch's speed. A proposal's `[speed_reduction]` tags that stretch on each
  approach to a drop along the ways it chooses, splitting the way where the pattern begins - ending
  it at the drop, or where the drop is at a junction, where that approach enters it (the
  junction's mouth), so no bar is in the junction. A bar is its way's paint: where it lies on another
  street's surface it is cut out of it, as every marking is (Reader.off_other_streets)."""
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from src.osm_osc import Proposal, apron_shape
from src.osm_world import FT_TO_M, PAINT, SURFACES, LocalFrame, Reader, StreetGraph, speed_bar_offsets
from src.sources.osm_change import NewNode, OsmChange, WayChange, apply_change
from src.sources.osm_context import layers_of
from src.standards import si
from src.turning import Edge

FRAME = LocalFrame((-74.80, 40.31, -74.78, 40.33))
FT = FT_TO_M
ROAD = {"highway": "trunk", "ref": "NJ 31", "lanes": "2", "width": "40'", "maxspeed": "40 mph"}


def _way(way_id: int, nodes: list[int], xy: list[tuple[float, float]], tags: dict) -> dict:
    return {"id": way_id, "node_ids": nodes, "tags": tags,
            "coords_wgs84": [list(FRAME.wgs84(x, y)) for x, y in xy]}


def _reader(tags: dict = ROAD) -> Reader:
    """NJ 31 north along x=0, y -150 to 150: its east lane, northbound, is x 0 to 20 ft."""
    road = _way(1, [10, 11], [(0, -150), (0, 150)], tags)
    reader = Reader(FRAME, {}, StreetGraph([road], FRAME))
    reader.road(road)
    reader.stripe_centres()
    return reader


# --- speed reduction markings --------------------------------------------------------------------

def _stretch(pieces: list[tuple[list[float], dict]], reverse: set[int] = frozenset()) -> Reader:
    """NJ 31 north along x=0, piece by piece: each (its y from and to, its tags), joined end to end;
    a piece in `reverse` drawn southward. Its east lane, northbound, is x 0 to 20 ft."""
    roads = []
    for k, ((y0, y1), tags) in enumerate(pieces):
        ends, xy = [100 + k, 101 + k], [(0, y0), (0, y1)]
        if k in reverse:
            ends, xy = ends[::-1], xy[::-1]
        roads.append(_way(k + 1, ends, xy, tags))
    reader = Reader(FRAME, {}, StreetGraph(roads, FRAME))
    for road in roads:
        reader.road(road)
    reader.stripe_centres()
    reader.speed_bars_all()
    return reader


MARKED = {**ROAD, "traffic_calming": "markings"}
SLOWER = {**ROAD, "maxspeed": "35 mph"}


def _bar_stations(reader: Reader) -> tuple[list[float], list[tuple[float, float]]]:
    """Each bar's middle y, and each bar's x extent."""
    bars = [Polygon(ring) for ring in reader.out["speed_reduction_polygons"]]
    return sorted(round(b.centroid.y, 3) for b in bars), sorted((b.bounds[0], b.bounds[2]) for b in bars)


@pytest.mark.parametrize("pieces, reverse", [
    ([([-300, 0], MARKED), ([0, 300], SLOWER)], set()),
    ([([-300, -100], MARKED), ([-100, 0], MARKED), ([0, 300], SLOWER)], set()),   # split: one stretch
    ([([-300, 0], MARKED), ([0, 300], SLOWER)], {0}),                               # drawn southward
])
def test_a_marked_stretch_ending_at_a_speed_drop_is_fhwas_bars(pieces, reverse):
    reader = _stretch(pieces, reverse)
    ys, xs = _bar_stations(reader)
    want = sorted(round(-d, 3) for d in speed_bar_offsets(40) for _bar in (1, 2))
    assert ys == pytest.approx(want, abs=0.02)
    length, width = si("speed_bar.length"), si("speed_bar.width")
    # on the northbound lane only, one bar in from each of its edges
    assert {(round(a, 2), round(b, 2)) for a, b in xs} == {(0.0, round(length, 2)),
                                                           (round(20 * FT - length, 2), round(20 * FT, 2))}
    bar = Polygon(reader.out["speed_reduction_polygons"][0])
    assert bar.bounds[3] - bar.bounds[1] == pytest.approx(width, abs=0.01)
    assert PAINT["speed_reduction_polygons"][1] == "white"


def test_bars_stop_where_the_marked_stretch_does():
    reader = _stretch([([-300, -100], ROAD), ([-100, 0], MARKED), ([0, 300], SLOWER)])
    ys, _xs = _bar_stations(reader)
    assert ys and min(ys) >= -100.0
    assert len(ys) == 2 * sum(d <= 100.0 for d in speed_bar_offsets(40))


def test_bars_end_at_the_stretch_short_of_a_drop_further_on():
    # the stretch stops 20 m short of the drop (where its approach enters a junction): its last bar
    # is at its own end, the pattern measured back from there
    reader = _stretch([([-300, -20], MARKED), ([-20, 0], ROAD), ([0, 300], SLOWER)])
    ys, _xs = _bar_stations(reader)
    want = sorted(round(-20.0 - d, 3) for d in speed_bar_offsets(40) for _bar in (1, 2))
    assert ys == pytest.approx(want, abs=0.02)


@pytest.mark.parametrize("highway, cut", [("residential", True), ("service", False)])
def test_bars_stop_where_another_street_begins(highway, cut):
    # a side street skewed in from the north-east at the drop: a bar on its surface is cut out of
    # it like every other marking (Reader.off_other_streets); a driveway cuts nothing
    roads = [_way(1, [100, 101], [(0, -300), (0, 0)], MARKED), _way(2, [101, 102], [(0, 0), (0, 300)], SLOWER),
             _way(3, [101, 103], [(0, 0), (100, 100)], {"highway": highway, "name": "Side St", "width": "24'"})]
    reader = Reader(FRAME, {}, StreetGraph(roads, FRAME))
    for road in roads:
        reader.road(road)
    reader.stripe_centres()
    reader.speed_bars_all()
    drawn = unary_union([Polygon(ring) for ring in reader.out["speed_reduction_polygons"]])
    reader.off_other_streets()
    side = unary_union(reader.road_surfaces[3])
    kept = unary_union([Polygon(ring) for ring in reader.out["speed_reduction_polygons"]])
    assert drawn.intersection(side).area > 0.05                 # the fixture puts a bar on it
    if cut:
        assert kept.intersection(side).area < 1e-6
        assert kept.area == pytest.approx(drawn.difference(side).area, abs=1e-6)
    else:
        assert kept.area == pytest.approx(drawn.area, abs=1e-6)


def test_a_stretch_short_of_a_rise_in_speed_is_not_drawn():
    reader = _stretch([([-300, -20], MARKED), ([-20, 0], ROAD), ([0, 300], {**ROAD, "maxspeed": "50 mph"})])
    assert not reader.out["speed_reduction_polygons"]


def test_a_marked_stretch_at_no_speed_drop_is_not_drawn_as_bars():
    reader = _stretch([([-300, 0], MARKED), ([0, 300], ROAD)])
    assert not reader.out["speed_reduction_polygons"]


@pytest.mark.parametrize("mph, gaps_ft", [
    # 40 mph = 58.7 ft/s: 1.0 s (60 ft) x3, 0.9, 0.8, 0.7 s, then 0.6 s (40 ft) x4; each up to 5 ft
    (40, [60, 60, 60, 55, 50, 45, 40, 40, 40, 40]),
    (35, [55, 55, 55, 50, 45, 40, 35, 35, 35, 35]),
])
def test_speed_bars_are_spaced_back_from_the_drop_by_fhwas_headways(mph, gaps_ft):
    offsets = speed_bar_offsets(mph)
    back = np.cumsum([0, *gaps_ft[::-1]]) * FT
    assert offsets == pytest.approx(list(back), abs=0.001)    # from the drop (0) back upstream


# --- truck aprons --------------------------------------------------------------------------------

def test_an_apron_area_is_a_raised_concrete_surface_with_no_paint_on_it():
    reader = _reader({**ROAD, "shoulder:right": "yes", "shoulder:right:width": "3'"})
    ring = [(4.0, 20.0), (7.0, 20.0), (7.0, 23.0), (4.0, 23.0), (4.0, 20.0)]
    reader.apron(_way(60, [61, 62, 63, 64, 61], ring, {"area:highway": "apron"}))
    reader.kerb(_way(65, [61, 64], [ring[0], ring[3]], {"barrier": "kerb", "kerb": "apron"}))
    assert SURFACES["truck_aprons"] == ("concrete", "apron")
    aprons = [Polygon(r) for r in reader.out["truck_aprons"]]
    assert unary_union(aprons).area == pytest.approx(9.0, abs=0.05)
    assert reader.out["kerbs"][-1]["height_m"] == pytest.approx(si("kerb.apron"))
    reader.on_carriageway()
    edge = unary_union([LineString(p) for p in reader.out["lane_narrowing_edge_lines"] if len(p) >= 2])
    apron = Polygon(ring)
    assert edge.intersection(apron.buffer(-0.01)).length < 0.01          # none on the apron
    assert edge.length == pytest.approx(300.0 - 3.0, abs=0.5)            # and all of it off it


# A corner NE of a junction at the origin: one leg out east, its lane edge 5 m north of it (the
# corner on its left), one out north, its lane edge 5 m east (the corner on its right). The
# carriageway is each leg's 8 m half (shoulders 3 m), with the kerb round the corner a 6 m arc.
A = Edge(np.array([0.0, 5.0]), np.array([1.0, 0.0]), 1)
B = Edge(np.array([5.0, 0.0]), np.array([0.0, 1.0]), -1)
KERB = Point(14.0, 14.0).buffer(6.0, quad_segs=64)
FREE = unary_union([box(-50, -8, 50, 8), box(-8, -50, 8, 50), box(8, 8, 14, 14).difference(KERB)])
R = si("apron.car_radius")                     # its arc's centre (5 + R, 5 + R), tangent at x = 5 + R


def _apron(keep_clear=None):
    return unary_union(apron_shape(FREE, A, B, R, Polygon() if keep_clear is None else keep_clear))


@pytest.mark.parametrize("x, y, inside", [
    (6.6, 6.6, True),            # past the car's arc, on the corner's diagonal
    (6.0, 6.0, False),           # inside the turn a car keeps
    (5 + R - 0.6, 5.5, True),    # beside the arc, where it nears the east leg's lane edge
    (5 + R + 0.5, 6.0, False),   # past where the arc meets that edge: the leg's shoulder, as it was
    (4.0, 6.0, False),           # in the north leg's travel lane
    (5 + R - 0.1, 5 + R - 0.1, True),
    (13.0, 13.0, False),         # beyond the kerb
])
def test_an_apron_is_the_corner_outside_a_cars_turn(x, y, inside):
    assert _apron().contains(Point(x, y)) is inside


def test_an_apron_is_kept_off_the_crosswalks():
    crosswalk = box(6.5, -8, 7.5, 8)          # across the east leg, through the corner's reach
    assert not _apron(crosswalk).intersects(box(6.55, 5.0, 7.45, 8.0))
    assert _apron(crosswalk).contains(Point(8.0, 7.0))


# --- the proposal file and the layers ------------------------------------------------------------

def test_a_proposal_may_lay_only_aprons_and_speed_bars(tmp_path):
    path = tmp_path / "aprons.toml"
    path.write_text('note = "Proposal: for a test"\n'
                    '[truck_aprons]\nlegs = [{ ref = "NJ 31" }, { name = ["West Delaware Avenue"] }]\n'
                    '[speed_reduction]\nways = { ref = "NJ 31" }\n')
    proposal = Proposal.load(path)
    assert proposal.truck_aprons == ({"ref": ("NJ 31",)}, {"name": ("West Delaware Avenue",)})
    assert proposal.speed_reduction == {"ref": ("NJ 31",)}
    assert not proposal.retag and not proposal.kerb_extensions


def test_a_proposal_with_an_unknown_key_in_a_treatment_is_refused(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('note = "Proposal: for a test"\n[speed_reduction]\nwyas = { ref = "NJ 31" }\n')
    with pytest.raises(ValueError):
        Proposal.load(path)


def test_the_treatments_land_in_their_layers():
    nodes = {i: {"type": "node", "id": i, "lon": lon, "lat": 40.39}
             for i, lon in ((1, -74.770), (2, -74.769))}
    snapshot = {"nodes": nodes, "relations": [], "ways": []}
    new = (NewNode(-1, -74.7700, 40.3900, {}), NewNode(-2, -74.7699, 40.3900, {}),
           NewNode(-3, -74.7699, 40.3901, {}), NewNode(-4, -74.7700, 40.3901, {}))
    note = {"note": "for a test"}
    change = OsmChange(new, (
        WayChange(-10, "create", (-1, -2), {**MARKED, **note}),
        WayChange(-11, "create", (-1, -2, -3, -4, -1), {"area:highway": "apron", **note}),
        WayChange(-12, "create", (-1, -4), {"barrier": "kerb", "kerb": "apron", **note})))
    layers = layers_of(apply_change(snapshot, change))
    assert [w["id"] for w in layers["roads"]] == [-10]
    assert [w["id"] for w in layers["road_areas"]] == [-11]
    assert [w["id"] for w in layers["kerbs"]] == [-12]
    assert "speed_reductions" not in layers
