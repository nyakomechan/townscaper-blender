import collections

import pytest

from core.builtin_tiles import (
    CUBE_CORNERS,
    EAVE,
    RIDGE_RISE,
    _canonical_masks,
    _rotate_mask,
    _spread_weight,
    build_tileset,
    height_field,
    initial_domains,
)
from core.frontgrow import generate
from core.lattice import CellLattice
from core.relax import relax
from core.wfc import Solver

SEEDS = [0, 1, 2, 5]


def town(seed=1, rings=6, levels=6, **field):
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    lat = CellLattice(mesh, levels=levels)
    ts = build_tileset()
    caps = height_field(lat, seed=seed, **field)
    result = Solver(lat, ts, seed=seed, initial=initial_domains(lat, ts, max_level=caps)).solve()
    return lat, ts, result, caps


def kinds(ts, result):
    out = []
    for r in result:
        name = ts.tiles[ts.modules[r].tile].name
        for prefix in ("base", "body", "roof", "plot", "air"):
            if name.startswith(prefix):
                out.append(prefix)
                break
    return out


def columns(lat, kind_list):
    return [
        [kind_list[lat.cell(f, level)] for level in range(lat.levels)]
        for f in range(lat.num_faces)
    ]


# -- mask bookkeeping -------------------------------------------------------


def test_canonical_masks_are_one_per_rotation_class():
    masks = _canonical_masks()
    assert len(masks) == 6
    covered = set()
    for mask in masks:
        for r in range(4):
            covered.add(_rotate_mask(mask, r))
    assert covered == set(range(16))


def test_canonical_masks_do_not_overlap():
    """Two masks in one rotation class would double that shape's weight."""
    masks = _canonical_masks()
    seen = set()
    for mask in masks:
        orbit = {_rotate_mask(mask, r) for r in range(4)}
        assert not (orbit & seen)
        seen |= orbit


def test_rotate_mask_wraps():
    assert _rotate_mask(0b0001, 1) == 0b0010
    assert _rotate_mask(0b1000, 1) == 0b0001
    assert _rotate_mask(0b1011, 4) == 0b1011


def test_spread_weight_falls_off_with_wall_count():
    """Wide masks conscript neighbours, so they have to get rarer, fast."""
    weights = [_spread_weight(m, 0.45) for m in (0b0000, 0b0001, 0b0011, 0b0111, 0b1111)]
    assert weights == sorted(weights, reverse=True)
    assert weights[0] == pytest.approx(1.0)
    assert weights[-1] < 0.05


# -- the tileset ------------------------------------------------------------


def test_tileset_is_coherent():
    assert build_tileset().validate() == []


def test_tileset_stays_small_enough_to_solve_fast():
    ts = build_tileset()
    assert ts.num_modules < 128


def test_only_invisible_tiles_have_empty_geometry():
    """Air, and a body walled in on all four sides: both are genuinely unseen."""
    ts = build_tileset()
    empty = set()
    for tile in ts.tiles:
        assert tile.mesh is not None
        if tile.mesh.is_empty:
            empty.add(tile.name)
    assert empty == {"air", "body15", "body15w"}


def test_tile_geometry_stays_inside_the_unit_cube():
    """Anything outside pokes through the neighbouring cell."""
    for tile in build_tileset().tiles:
        for x, y, z in tile.mesh.verts:
            assert -1e-9 <= x <= 1.0 + 1e-9
            assert -1e-9 <= y <= 1.0 + 1e-9
            assert -1e-9 <= z <= 1.0 + 1e-9


def test_roof_stays_under_the_cell_ceiling():
    assert EAVE + RIDGE_RISE <= 1.0


def test_tile_faces_reference_real_vertices():
    for tile in build_tileset().tiles:
        for face in tile.mesh.faces:
            assert len(face) >= 3
            assert all(0 <= i < len(tile.mesh.verts) for i in face)


def test_cube_corners_are_the_lattice_corner_order():
    assert CUBE_CORNERS == ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def test_roof_edge_profile_only_depends_on_that_side():
    """Corners stay at eave height so neighbouring roofs always meet.

    A corner height that depended on its *other* neighbours could not agree:
    every cell around a grid vertex sees a different pair of edges.
    """
    ts = build_tileset()
    for tile in ts.tiles:
        if not tile.name.startswith("roof"):
            continue
        for x, y, z in tile.mesh.verts:
            at_corner = (x, y) in CUBE_CORNERS
            if at_corner and z > EAVE + 1e-9:
                pytest.fail("roof %s lifts a cube corner above eave" % tile.name)


# -- the height field -------------------------------------------------------


@pytest.mark.parametrize("density", [0.2, 0.5, 0.9])
def test_height_field_hits_the_requested_density(density):
    mesh = generate(rings=7, seed=3)
    lat = CellLattice(mesh, levels=8)
    caps = height_field(lat, seed=3, density=density)
    built = sum(1 for c in caps if c > 0)
    assert abs(built / len(caps) - density) < 0.02


def test_height_field_never_exceeds_the_lattice():
    mesh = generate(rings=6, seed=1)
    lat = CellLattice(mesh, levels=5)
    caps = height_field(lat, seed=1, mean_height=99.0)
    assert max(caps) <= lat.levels - 1


def test_height_field_responds_to_mean_height():
    mesh = generate(rings=7, seed=2)
    lat = CellLattice(mesh, levels=9)
    low = height_field(lat, seed=2, mean_height=2.0)
    high = height_field(lat, seed=2, mean_height=6.0)
    assert sum(high) > sum(low)


def test_height_field_is_deterministic():
    mesh = generate(rings=5, seed=4)
    lat = CellLattice(mesh, levels=6)
    assert height_field(lat, seed=4) == height_field(lat, seed=4)


def test_height_field_is_spatially_smooth():
    """Smoothing is what gives a town districts instead of salt-and-pepper towers."""
    mesh = generate(rings=8, seed=5)
    lat = CellLattice(mesh, levels=8)
    smooth = height_field(lat, seed=5, smoothing=6)
    rough = height_field(lat, seed=5, smoothing=0)

    def roughness(caps):
        total = 0
        count = 0
        for f in range(lat.num_faces):
            for link in lat.lateral[f]:
                if link is not None:
                    total += abs(caps[f] - caps[link[0]])
                    count += 1
        return total / count

    assert roughness(smooth) < roughness(rough)


# -- generated towns --------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_town_always_solves(seed):
    lat, ts, result, _ = town(seed=seed)
    assert len(result) == lat.num_cells


@pytest.mark.parametrize("seed", SEEDS)
def test_ground_level_is_never_air(seed):
    lat, ts, result, _ = town(seed=seed)
    kind_list = kinds(ts, result)
    for column in columns(lat, kind_list):
        assert column[0] in {"plot", "base"}


@pytest.mark.parametrize("seed", SEEDS)
def test_every_building_is_capped_by_a_roof(seed):
    lat, ts, result, _ = town(seed=seed)
    for column in columns(lat, kinds(ts, result)):
        built = [c for c in column if c in {"base", "body", "roof"}]
        if built:
            assert built[-1] == "roof"


@pytest.mark.parametrize("seed", SEEDS)
def test_buildings_are_contiguous_from_the_ground(seed):
    """Nothing floats: a building occupies levels 0..h with no gaps."""
    lat, ts, result, _ = town(seed=seed)
    for column in columns(lat, kinds(ts, result)):
        built = [i for i, c in enumerate(column) if c in {"base", "body", "roof"}]
        if built:
            assert built == list(range(len(built)))
            assert column[0] == "base"


@pytest.mark.parametrize("seed", SEEDS)
def test_air_is_only_ever_above_a_town(seed):
    lat, ts, result, _ = town(seed=seed)
    for column in columns(lat, kinds(ts, result)):
        for lower, upper in zip(column, column[1:]):
            if lower in {"plot", "roof", "air"}:
                assert upper == "air"


def test_a_town_respects_its_height_caps():
    lat, ts, result, caps = town(seed=7, levels=8)
    for f, column in enumerate(columns(lat, kinds(ts, result))):
        built = sum(1 for c in column if c in {"base", "body", "roof"})
        assert built <= caps[f] + 1


def test_density_shows_up_in_the_result():
    _, ts_a, res_a, _ = town(seed=3, density=0.2)
    _, ts_b, res_b, _ = town(seed=3, density=0.85)
    sparse = collections.Counter(kinds(ts_a, res_a))["air"]
    dense = collections.Counter(kinds(ts_b, res_b))["air"]
    assert sparse > dense


def test_a_town_is_reproducible():
    _, _, first, _ = town(seed=9)
    _, _, second, _ = town(seed=9)
    assert first == second


def test_a_town_actually_contains_buildings():
    lat, ts, result, _ = town(seed=1, rings=7)
    counts = collections.Counter(kinds(ts, result))
    assert counts["base"] > 0
    assert counts["roof"] > 0
    assert counts["base"] == counts["roof"]  # exactly one of each per building
