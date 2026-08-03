import pytest

from core.frontgrow import generate
from core.lattice import CellLattice
from core.relax import relax
from core.sockets import AIR_H, AIR_V, HSocket, VSocket
from core.tileset import Tile, Tileset, air_tile
from core.wfc import (
    Progress,
    SolveFailure,
    Solver,
    build_initial_domains,
    entropy_of,
    solve,
)

WALL = HSocket(1)
FLOOR = VSocket(1)
GROUND = VSocket(2)


def lattice(rings=4, seed=1, levels=3) -> CellLattice:
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    return CellLattice(mesh, levels=levels)


def stack_set() -> Tileset:
    """air / plot / body / roof, with a ground socket only plot and body meet."""
    return Tileset(
        [
            air_tile(weight=1.0),
            Tile(name="plot", sides=(AIR_H,) * 4, up=AIR_V, down=GROUND, rotations=(0,)),
            Tile(name="body", sides=(AIR_H,) * 4, up=FLOOR, down=GROUND, rotations=(0,)),
            Tile(name="upper", sides=(AIR_H,) * 4, up=FLOOR, down=FLOOR, rotations=(0,)),
            Tile(name="roof", sides=(AIR_H,) * 4, up=AIR_V, down=FLOOR, rotations=(0,)),
        ],
        ground=GROUND,
        sky=AIR_V,
        rim=AIR_H,
    )


def names(ts, result):
    return [ts.tiles[ts.modules[r].tile].name for r in result]


# -- initial domains --------------------------------------------------------


def test_initial_domains_cover_every_cell():
    lat = lattice()
    ts = stack_set()
    assert len(build_initial_domains(lat, ts)) == lat.num_cells


def test_ground_rule_excludes_what_cannot_meet_it():
    lat = lattice()
    ts = stack_set()
    domains = build_initial_domains(lat, ts)
    for f in range(lat.num_faces):
        allowed = set(ts.mask_to_names(domains[lat.cell(f, 0)]))
        assert allowed <= {"plot@0", "body@0"}


def test_sky_rule_excludes_what_cannot_meet_it():
    lat = lattice()
    ts = stack_set()
    domains = build_initial_domains(lat, ts)
    for f in range(lat.num_faces):
        top = lat.cell(f, lat.levels - 1)
        for name in ts.mask_to_names(domains[top]):
            assert name in {"air@0", "plot@0", "roof@0"}


def test_boundary_sockets_come_from_the_tileset_by_default():
    """The regression this guards: a solver that assumed air for the ground
    socket silently collapsed every level-0 cell, and with it the whole town."""
    lat = lattice()
    ts = stack_set()
    domains = build_initial_domains(lat, ts)
    for f in range(lat.num_faces):
        assert domains[lat.cell(f, 0)] != 0
        assert domains[lat.cell(f, 0)].bit_count() >= 2


def test_explicit_boundary_sockets_override_the_tileset():
    """And show what the old bug did: assuming air below leaves only air above."""
    lat = lattice()
    ts = stack_set()
    domains = build_initial_domains(lat, ts, ground=AIR_V)
    assert ts.mask_to_names(domains[lat.cell(0, 0)]) == ["air@0"]


def test_inactive_faces_are_forced_to_air():
    lat = lattice()
    ts = stack_set()
    mask = [True] * lat.num_faces
    mask[0] = False
    domains = build_initial_domains(lat, ts, active_faces=mask)
    for level in range(lat.levels):
        assert domains[lat.cell(0, level)] == ts.air_mask


def test_max_level_caps_a_column():
    lat = lattice(levels=4)
    ts = stack_set()
    caps = [1] * lat.num_faces
    domains = build_initial_domains(lat, ts, max_level=caps)
    assert domains[lat.cell(0, 1)] != ts.air_mask
    assert domains[lat.cell(0, 2)] == ts.air_mask
    assert domains[lat.cell(0, 3)] == ts.air_mask


def test_rim_rule_applies_at_the_grid_edge():
    lat = lattice()
    ts = Tileset(
        [air_tile(), Tile(name="wall", sides=(WALL,) * 4, rotations=(0,))],
        rim=AIR_H,
    )
    domains = build_initial_domains(lat, ts)
    for f in lat.boundary_faces():
        assert ts.mask_to_names(domains[lat.cell(f, 0)]) == ["air@0"]


# -- solving ----------------------------------------------------------------


def test_solves_and_assigns_one_module_per_cell():
    lat = lattice()
    ts = stack_set()
    result = solve(lat, ts, seed=1)
    assert len(result) == lat.num_cells
    assert all(0 <= r < ts.num_modules for r in result)


def test_the_result_respects_every_adjacency():
    lat = lattice(levels=3)
    ts = stack_set()
    result = solve(lat, ts, seed=2)
    from core.lattice import NUM_DIRS

    table = lat.build_neighbor_table()
    for cell in lat.cells():
        m = result[cell]
        for d in range(NUM_DIRS):
            link = table[cell * NUM_DIRS + d]
            if link is None:
                continue
            other, back = link
            if d < 4:
                assert ts.allowed_lateral(m, d, back) >> result[other] & 1
            elif d == 4:
                assert ts.up_allowed[m] >> result[other] & 1
            else:
                assert ts.down_allowed[m] >> result[other] & 1


def test_the_result_respects_the_ground_rule():
    lat = lattice()
    ts = stack_set()
    result = names(ts, solve(lat, ts, seed=3))
    for f in range(lat.num_faces):
        assert result[lat.cell(f, 0)] in {"plot", "body"}


def test_no_column_stops_without_a_cap():
    """body/upper present a floor socket upward, so something must continue them."""
    lat = lattice(levels=4)
    ts = stack_set()
    result = names(ts, solve(lat, ts, seed=4))
    for f in range(lat.num_faces):
        column = [result[lat.cell(f, level)] for level in range(lat.levels)]
        built = [c for c in column if c in {"body", "upper", "roof"}]
        if built:
            assert built[-1] == "roof"
            assert column[0] == "body"
            assert built == column[: len(built)]


def test_nothing_floats_above_air():
    lat = lattice(levels=4)
    ts = stack_set()
    result = names(ts, solve(lat, ts, seed=5))
    for f in range(lat.num_faces):
        column = [result[lat.cell(f, level)] for level in range(lat.levels)]
        for lower, upper in zip(column, column[1:]):
            if lower in {"air", "plot", "roof"}:
                assert upper == "air"


# -- determinism ------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_same_seed_gives_the_same_town(seed):
    lat = lattice()
    ts = stack_set()
    assert solve(lat, ts, seed=seed) == solve(lat, ts, seed=seed)


def test_different_seeds_give_different_towns():
    lat = lattice(rings=5, levels=4)
    ts = stack_set()
    towns = {tuple(solve(lat, ts, seed=s)) for s in range(6)}
    assert len(towns) > 1


def test_driving_the_generator_in_slices_changes_nothing():
    """The modal operator pumps run() a chunk at a time; it must match execute()."""
    lat = lattice(rings=5, levels=3)
    ts = stack_set()
    whole = solve(lat, ts, seed=11)

    sliced = Solver(lat, ts, seed=11)
    for _ in sliced.run(chunk=1):
        pass
    assert sliced.result == whole


# -- progress ---------------------------------------------------------------


def test_progress_advances_and_finishes_complete():
    lat = lattice(rings=5, levels=3)
    ts = stack_set()
    seen = [p for p in Solver(lat, ts, seed=1).run(chunk=8)]
    assert seen
    assert seen[-1].decided == seen[-1].total
    assert seen[-1].fraction == 1.0
    assert all(isinstance(p, Progress) for p in seen)


def test_progress_fraction_of_an_empty_lattice():
    assert Progress(0, 0, 0).fraction == 1.0


# -- failure reporting ------------------------------------------------------


def test_an_unsatisfiable_tileset_reports_the_cell_and_not_a_hang():
    lat = lattice(rings=3, levels=2)
    # Nothing here can meet the ground socket at all.
    ts = Tileset([air_tile()], ground=VSocket(9))
    with pytest.raises(SolveFailure) as excinfo:
        solve(lat, ts, seed=1, attempts=2)
    assert excinfo.value.cell >= 0
    assert "cell" in excinfo.value.report


def test_failure_report_names_the_directions():
    lat = lattice(rings=3, levels=2)
    ts = Tileset([air_tile()], ground=VSocket(9))
    solver = Solver(lat, ts, seed=1, attempts=1)
    with pytest.raises(SolveFailure):
        solver.solve()
    assert "dir 0" in solver.diagnose(0)


def test_diagnose_handles_a_cell_that_does_not_exist():
    lat = lattice(rings=3, levels=2)
    assert "no failing cell" in Solver(lat, stack_set()).diagnose(-1)


def test_initial_domains_of_the_wrong_length_are_rejected():
    lat = lattice(rings=3, levels=2)
    with pytest.raises(ValueError, match="every cell"):
        Solver(lat, stack_set(), initial=[1, 2, 3])


# -- entropy helper ---------------------------------------------------------


def test_entropy_of_a_decided_cell_is_zero():
    assert entropy_of(0b100, [1.0, 1.0, 1.0]) == pytest.approx(0.0)


def test_entropy_grows_with_the_number_of_options():
    weights = [1.0] * 4
    assert entropy_of(0b0011, weights) < entropy_of(0b1111, weights)


def test_entropy_is_lower_when_one_option_dominates():
    even = entropy_of(0b11, [1.0, 1.0])
    skewed = entropy_of(0b11, [100.0, 1.0])
    assert skewed < even


def test_entropy_of_an_empty_domain():
    assert entropy_of(0, [1.0]) == 0.0
