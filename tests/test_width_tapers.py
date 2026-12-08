"""A street's cross-section never steps where its way is split (Reader.along): every width a piece
lays - its carriageway, each shoulder, each cycleway - runs at the piece's own value except within
half a taper of an end that a piece of the same street carries on from (StreetGraph.onward), where
it shifts straight to the midpoint of the two pieces' values. The two halves make one straight taper
of the MUTCD length for the shift at the street's speed (taper_rate; MUTCD 2009 3B.10 03). A width
the onward piece leaves untagged is its default, as that piece itself draws it. At a junction the
pieces are drawn as tagged; a `placement=transition` way eases across its whole run instead."""
import pytest
from shapely.geometry import LineString
from shapely.ops import unary_union

from src.osm_world import (DEFAULT_WIDTHS_M, FT_TO_M, STATION_STEP_M, LocalFrame, Reader, StreetGraph,
                            taper_rate)

FRAME = LocalFrame((-74.80, 40.31, -74.78, 40.33))
FT = FT_TO_M
STREET = {"highway": "trunk", "name": "Main St", "lanes": "2", "maxspeed": "35 mph", "width": "40'",
          "shoulder": "both"}


def _way(way_id: int, nodes: list[int], xy: list[tuple[float, float]], tags: dict) -> dict:
    return {"id": way_id, "node_ids": nodes, "tags": tags,
            "coords_wgs84": [list(FRAME.wgs84(x, y)) for x, y in xy]}


def _reader(south: dict, north: dict, reversed_north: bool = False, cross: bool = False,
            middle: dict | None = None) -> Reader:
    """Main St north along x=0: way 1 from y=-150 to the join at the origin (node 11), way 2 on to
    y=150 (drawn southward where `reversed_north`). With `middle`, a 4 m piece between them; with
    `cross`, a side street through the join, making it a junction."""
    roads = [_way(1, [10, 11], [(0, -150), (0, 0)], south)]
    start = 11
    if middle is not None:
        roads.append(_way(4, [11, 13], [(0, 0), (0, 4)], middle))
        start = 13
    y0 = 4 if middle is not None else 0
    roads.append(_way(2, [12, start], [(0, 150), (0, y0)], north) if reversed_north
                 else _way(2, [start, 12], [(0, y0), (0, 150)], north))
    if cross:
        roads.append(_way(3, [20, 11, 21], [(-150, 0), (0, 0), (150, 0)],
                          {"highway": "residential", "name": "Side St", "width": "24'"}))
    reader = Reader(FRAME, {}, StreetGraph(roads, FRAME))
    for way in roads:
        reader.road(way)
    reader.stripe_centres()
    return reader


def _east(reader: Reader, key: str) -> list[LineString]:
    return [LineString(p) for p in reader.out[key] if len(p) >= 2 and all(x > 0.5 for x, _y in p)]


def _x(lines, y: float) -> float:
    """Where `lines` (or a surface) cross the east-west line at `y`: its easternmost x."""
    hit = unary_union(lines).intersection(LineString([(0.01, y), (40, y)]))
    assert not hit.is_empty, y
    return max(x for g in getattr(hit, "geoms", [hit]) for x, _y in g.coords)


def _continuous(lines: list[LineString]) -> None:
    """Every end but the run's two is within 1 cm of another piece's end: no skip, no step."""
    ends = [p for ln in lines for p in (ln.coords[0], ln.coords[-1])]
    loose = [p for p in ends if not any(q is not p and abs(p[0] - q[0]) < 0.01 and abs(p[1] - q[1]) < 0.01
                                        for q in ends)]
    assert len(loose) == 2, loose


def _half_taper(tags: dict, shift: float) -> float:
    """Half the taper for `shift`: each piece's share. A piece is drawn at its stations, every
    STATION_STEP_M, so its own width holds from the first station past it."""
    return shift / taper_rate(tags) / 2


def test_a_shoulder_edge_line_tapers_into_the_next_pieces():
    # east shoulder inner line: 20 - 3 = 17 ft on the south piece, 20 - 1 = 19 ft on the north
    south = {**STREET, "shoulder:width": "3'"}
    north = {**STREET, "shoulder:width": "1'"}
    reader = _reader(south, north)
    lines = _east(reader, "lane_narrowing_edge_lines")
    _continuous(lines)
    half = _half_taper(south, 2 * FT)
    assert _x(lines, 0.0) == pytest.approx(18 * FT, abs=0.01)            # the midpoint at the join
    assert _x(lines, -half / 2) == pytest.approx(17.5 * FT, abs=0.01)    # a straight taper
    assert _x(lines, half / 2) == pytest.approx(18.5 * FT, abs=0.01)
    assert _x(lines, -half - STATION_STEP_M) == pytest.approx(17 * FT, abs=0.01)    # each piece's own beyond it
    assert _x(lines, half + STATION_STEP_M) == pytest.approx(19 * FT, abs=0.01)
    assert _x(lines, -100) == pytest.approx(17 * FT, abs=0.01)
    assert _x(lines, 100) == pytest.approx(19 * FT, abs=0.01)


def test_an_untagged_width_on_the_next_piece_is_its_default():
    south = {**STREET, "shoulder:width": "3'"}
    reader = _reader(south, dict(STREET))
    lines = _east(reader, "lane_narrowing_edge_lines")
    _continuous(lines)
    here, there = 17 * FT, 20 * FT - DEFAULT_WIDTHS_M["shoulder"]
    assert _x(lines, 0.0) == pytest.approx((here + there) / 2, abs=0.01)
    assert _x(lines, 100) == pytest.approx(there, abs=0.01)


def test_the_carriageway_tapers_into_the_next_pieces():
    south = {**STREET, "shoulder": "no", "width": "40'"}
    north = {**STREET, "shoulder": "no", "width": "13.1"}
    reader = _reader(south, north)
    surface = [p for way in (1, 2) for p in reader.road_surfaces[way]]
    there = 13.1 / 2
    half = _half_taper(south, there - 20 * FT)
    assert _x(surface, 0.0) == pytest.approx((20 * FT + there) / 2, abs=0.01)
    assert _x(surface, -half - STATION_STEP_M) == pytest.approx(20 * FT, abs=0.01)
    assert _x(surface, half + STATION_STEP_M) == pytest.approx(there, abs=0.01)


def test_a_cycleway_edge_line_tapers_into_the_next_pieces():
    south = {**STREET, "shoulder": "no", "cycleway:right": "lane", "cycleway:right:width": "6'"}
    north = {**STREET, "shoulder": "no", "cycleway:right": "lane"}       # its default width
    reader = _reader(south, north)
    lines = [ln for ln in _east(reader, "bike_lane_edge_lines") if ln.length > 1.0]
    _continuous(lines)
    here, there = 14 * FT, 20 * FT - DEFAULT_WIDTHS_M["cycleway"]
    assert _x(lines, 0.0) == pytest.approx((here + there) / 2, abs=0.01)


def test_a_piece_drawn_the_other_way_is_read_from_its_own_sides():
    # the north piece runs south: its left is east. Both pieces lay 3 ft west and 1 ft east.
    south = {**STREET, "shoulder:left:width": "3'", "shoulder:right:width": "1'"}
    north = {**STREET, "shoulder:left:width": "1'", "shoulder:right:width": "3'"}
    reader = _reader(south, north, reversed_north=True)
    lines = _east(reader, "lane_narrowing_edge_lines")
    _continuous(lines)
    for y in (-100, -2, 0.0, 2, 100):
        assert _x(lines, y) == pytest.approx(19 * FT, abs=0.01), y


def test_a_junction_is_drawn_as_tagged():
    south = {**STREET, "shoulder:width": "3'"}
    north = {**STREET, "shoulder:width": "1'"}
    reader = _reader(south, north, cross=True)
    lines = _east(reader, "lane_narrowing_edge_lines")
    assert _x(lines, -0.5) == pytest.approx(17 * FT, abs=0.01)
    assert _x(lines, 0.5) == pytest.approx(19 * FT, abs=0.01)


def test_a_piece_shorter_than_its_tapers_still_meets_both_neighbours():
    south = {**STREET, "shoulder:width": "3'"}
    middle = {**STREET, "shoulder:width": "2'"}
    north = {**STREET, "shoulder:width": "1'"}
    reader = _reader(south, north, middle=middle)
    lines = _east(reader, "lane_narrowing_edge_lines")
    _continuous(lines)
    assert _x(lines, 0.0) == pytest.approx(17.5 * FT, abs=0.01)
    assert _x(lines, 4.0) == pytest.approx(18.5 * FT, abs=0.01)


def _stepped(lines, near: float = 0.5, far: float = 100.0) -> None:
    """Each piece runs at its own value right up to the join: no taper either side."""
    assert _x(lines, -near) == pytest.approx(_x(lines, -far), abs=0.005)
    assert _x(lines, near) == pytest.approx(_x(lines, far), abs=0.005)


def test_a_carriageway_untagged_on_either_piece_is_not_tapered():
    # no `width`: each piece is its section summed, and the south one's is wider by its diagonal
    # parking - where the parking begins, not a width measured twice
    base = {k: v for k, v in STREET.items() if k != "width"} | {"shoulder": "no"}
    south = base | {"parking:right": "lane", "parking:right:orientation": "diagonal"}
    reader = _reader(south, dict(base))
    surface = [p for way in (1, 2) for p in reader.road_surfaces[way]]
    assert _x(surface, -100) > _x(surface, 100) + 1.0
    _stepped(surface)


@pytest.mark.parametrize("parallel", [{}, {"parking:right:width": "3"}])
def test_parking_laid_another_way_is_not_tapered(parallel):
    # diagonal bays give way to a parallel lane (its width tagged or not): the stalls change there,
    # as signed
    south = {**STREET, "width": "50'", "shoulder": "no", "parking:right": "lane",
             "parking:right:orientation": "diagonal"}
    north = {**STREET, "width": "50'", "shoulder": "no", "parking:right": "lane",
             "parking:right:orientation": "parallel"} | parallel
    reader = _reader(south, north)
    lines = _east(reader, "parking_edge_lines")
    assert _x(lines, -100) < _x(lines, 100) - 1.0
    _stepped(lines)
