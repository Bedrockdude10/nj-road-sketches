"""Which street a way is part of has one answer (street_of): its `name`, else its `ref` - NJ 31
through Pennington carries only `ref=NJ 31`, and every piece it is split into is the one street.
Everything that asks - what carries a way on, a junction's legs, whose kerb a kerb is, whose paint
another street cuts, a street's own area, its line for hatching, its parking and bike-lane runs -
asks street_of. Where a key is needed even for a way with neither (a junction's legs must tell two
unnamed side streets apart), street_key is street_of, else the way itself."""
import pytest
from shapely.geometry import box

from src.osm_world import LocalFrame, Reader, StreetGraph, street_key, street_of

FRAME = LocalFrame((-74.80, 40.31, -74.78, 40.33))
TRUNK = {"highway": "trunk", "ref": "NJ 31", "lanes": "2", "width": "40'", "maxspeed": "40 mph"}


def _way(way_id: int, nodes: list[int], xy: list[tuple[float, float]], tags: dict) -> dict:
    return {"id": way_id, "node_ids": nodes, "tags": tags,
            "coords_wgs84": [list(FRAME.wgs84(x, y)) for x, y in xy]}


def _junction(trunk: dict = TRUNK, areas: dict | None = None) -> tuple[list[dict], Reader]:
    """NJ 31 north along x=0, split at the junction (node 11); Side St to the west, an unnamed
    street to the east. Every way drawn."""
    roads = [_way(1, [10, 11], [(0, -150), (0, 0)], trunk), _way(2, [11, 12], [(0, 0), (0, 150)], trunk),
             _way(3, [20, 11], [(-150, 0), (0, 0)], {"highway": "residential", "name": "Side St"}),
             _way(4, [11, 21], [(0, 0), (150, 0)], {"highway": "residential"})]
    reader = Reader(FRAME, areas or {}, StreetGraph(roads, FRAME))
    for road in roads:
        reader.road(road)
    return roads, reader


@pytest.mark.parametrize("tags, want", [({"name": "Main St", "ref": "NJ 31"}, "Main St"),
                                        ({"ref": "NJ 31"}, "NJ 31"),
                                        ({"highway": "residential"}, None)])
def test_a_way_is_its_names_street_else_its_refs(tags, want):
    assert street_of(tags) == want


def test_a_key_is_the_street_else_the_way_itself():
    assert street_key({"id": 7, "tags": {"ref": "NJ 31"}}) == "NJ 31"
    assert street_key({"id": 7, "tags": {"highway": "residential"}}) == "way 7"


def test_a_junctions_legs_of_one_ref_are_one_street():
    _roads, reader = _junction()
    assert sorted(leg.street for leg in reader.graph.legs(11)) == ["NJ 31", "NJ 31", "Side St", "way 4"]


def test_a_ref_only_street_is_one_street_to_the_reader():
    _roads, reader = _junction()
    assert len(reader.street_lines["NJ 31"]) == 2           # its line, for hatching struck along it
    assert reader.street_mph["NJ 31"] == 40


def test_a_ref_only_streets_area_is_its_pavement():
    # its `area:highway` (keyed by street_of) is drawn instead of its ways' strips
    _roads, reader = _junction(areas={"NJ 31": [box(-7, -150, 7, 150)]})
    own = {tuple(map(tuple, p.exterior.coords)) for way in (1, 2) for p in reader.road_surfaces[way]}
    assert reader.own_surface("NJ 31") is not None
    assert not own & {tuple(map(tuple, ring)) for ring in reader.out["pavement"]}


def test_a_ref_only_streets_parking_and_bike_lanes_are_its_runs():
    trunk = {**TRUNK, "parking:right": "lane", "parking:right:orientation": "parallel",
             "parking:right:markings": "yes", "cycleway:left": "lane"}
    _roads, reader = _junction(trunk)
    assert reader.parking and {p["street"] for p in reader.parking} == {"NJ 31"}
    assert reader.bike_lanes and {b["street"] for b in reader.bike_lanes} == {"NJ 31"}
