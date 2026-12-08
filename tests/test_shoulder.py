"""A shoulder is read one way (wiki Key:shoulder): its presence by `shoulder`, its width by
`shoulder_width`, both in src/osm_world.py, and every reader of either goes through them - the
bare `shoulder=both|left|right|no|yes` the wiki gives first, as well as `shoulder:<side>`
(standards.toml [tag.shoulder])."""
import ast
import re
from pathlib import Path

import pytest

from src.osm_world import DEFAULT_WIDTHS_M, FT_TO_M, kerb_section, shoulder, shoulder_width

SRC = Path(__file__).resolve().parent.parent / "src"


@pytest.mark.parametrize("tags, left, right", [
    ({"shoulder": "both"}, "yes", "yes"),
    ({"shoulder": "left"}, "yes", "no"),
    ({"shoulder": "right"}, "no", "yes"),
    ({"shoulder": "no"}, "no", "no"),
    # generic yes: both sides on a two-way way ...
    ({"shoulder": "yes"}, "yes", "yes"),
    ({"shoulder": "yes", "oneway": "no"}, "yes", "yes"),
    # ... on a oneway, the right of traffic (NJ drives on the right); the other side unsaid
    ({"shoulder": "yes", "oneway": "yes"}, None, "yes"),
    ({"shoulder": "yes", "oneway": "-1"}, "yes", None),
    ({}, None, None),
    ({"shoulder": "unknown"}, None, None),
    ({"highway": "trunk", "lanes": "2"}, None, None),
])
def test_bare_shoulder_key(tags, left, right):
    assert (shoulder(tags, "left"), shoulder(tags, "right")) == (left, right)


@pytest.mark.parametrize("tags, left, right", [
    ({"shoulder:right": "yes"}, None, "yes"),
    ({"shoulder:left": "no"}, "no", None),
    ({"shoulder:both": "yes"}, "yes", "yes"),
    # the sided key is the specific one, so it wins over the bare key ...
    ({"shoulder": "both", "shoulder:left": "no"}, "no", "yes"),
    ({"shoulder": "no", "shoulder:both": "yes"}, "yes", "yes"),
    ({"shoulder": "left", "shoulder:right": "yes"}, "yes", "yes"),
    # ... and `shoulder:<side>` over `shoulder:both`, as sided() reads every sided key
    ({"shoulder:both": "no", "shoulder:right": "yes"}, "no", "yes"),
])
def test_sided_shoulder_key_wins(tags, left, right):
    assert (shoulder(tags, "left"), shoulder(tags, "right")) == (left, right)


@pytest.mark.parametrize("tags, left, right", [
    ({"shoulder:width": "3"}, 3.0, 3.0),
    ({"shoulder:width": "3", "shoulder:left:width": "1.5"}, 1.5, 3.0),
    ({"shoulder:both:width": "2", "shoulder:width": "3"}, 2.0, 2.0),
    ({"shoulder:right:width": "10'"}, None, 10 * FT_TO_M),
    ({"shoulder:both:width": "2", "shoulder:right:width": "1"}, 2.0, 1.0),
    ({}, None, None),
    ({"shoulder:width": "wide"}, None, None),
])
def test_shoulder_width(tags, left, right):
    for side, want in (("left", left), ("right", right)):
        got = shoulder_width(tags, side)
        assert (got is None) if want is None else got == pytest.approx(want), (side, got)


DEFAULT = DEFAULT_WIDTHS_M["shoulder"]


@pytest.mark.parametrize("tags, left, right", [
    # NJ 31 in Pennington, way 553264232, as OSM has it: `shoulder=both`, no width
    ({"highway": "trunk", "lanes": "2", "shoulder": "both"}, DEFAULT, DEFAULT),
    ({"highway": "trunk", "lanes": "2", "shoulder": "both", "shoulder:width": "2.5"}, 2.5, 2.5),
    ({"highway": "trunk", "lanes": "2", "shoulder": "right", "shoulder:width": "2.5"}, 0.0, 2.5),
    ({"highway": "trunk", "lanes": "2", "shoulder": "no", "shoulder:width": "2"}, 0.0, 0.0),
    ({"highway": "trunk", "lanes": "2", "shoulder": "yes", "oneway": "yes"}, 0.0, DEFAULT),
    # the sided form, as before
    ({"highway": "trunk", "shoulder:left": "yes", "shoulder:left:width": "1.2"}, 1.2, 0.0),
    ({"highway": "trunk", "shoulder:both": "yes", "shoulder:both:width": "1.8"}, 1.8, 1.8),
    ({"highway": "trunk"}, 0.0, 0.0),
])
def test_kerb_section_lays_the_shoulder_read(tags, left, right):
    assert kerb_section(tags, "left").shoulder_m == pytest.approx(left)
    assert kerb_section(tags, "right").shoulder_m == pytest.approx(right)


# Every way a shoulder used to be read around these two functions - a second copy of the lookup.
SECOND_COPY = re.compile(
    r"""sided\(\s*\w+\s*,\s*["']shoulder["']"""            # sided(tags, "shoulder", side)
    r"""|\.get\(\s*f["']shoulder:\{side\}["']\s*\)"""       # tags.get(f"shoulder:{side}")
    r"""|\.get\(\s*f["']shoulder:\{side\}:width["']\s*\)"""  # tags.get(f"shoulder:{side}:width")
    r"""|f["']shoulder:\{side\}:width["']\s*,\s*["']shoulder["']""")  # eased/width_or_default by key


def _bodies(tree: ast.Module) -> set[int]:
    """The lines inside `shoulder` and `shoulder_width` themselves - the one home of the lookup."""
    return {n for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
            and node.name in ("shoulder", "shoulder_width")
            for n in range(node.lineno, (node.end_lineno or node.lineno) + 1)}


def test_no_second_copy_of_the_shoulder_lookup():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text()
        home = _bodies(ast.parse(text))
        found += [f"{path.relative_to(SRC.parent)}:{n}: {line.strip()}"
                  for n, line in enumerate(text.splitlines(), 1)
                  if n not in home and SECOND_COPY.search(line)]
    assert not found, "read a shoulder through shoulder() / shoulder_width():\n  " + "\n  ".join(found)
