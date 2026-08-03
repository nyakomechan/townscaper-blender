import pytest

from core.frontgrow import (
    DEFAULT_VALENCE_WEIGHTS,
    OP_CLOSE,
    OP_DFAN,
    OP_FAN,
    OP_ROW,
    GrowthError,
    _choose_ops,
    _fit_length,
    _legal_k_range,
    _repair,
    generate,
    grow,
)
from core.rng import Rng

SEEDS = [0, 1, 2, 3, 7, 11, 42, 1234]


# -- the valence bound ------------------------------------------------------


@pytest.mark.parametrize("p,expected", [(1, (2, 4)), (2, (1, 3)), (3, (1, 2))])
def test_legal_k_range_lands_in_three_to_five(p, expected):
    assert _legal_k_range(p) == expected


@pytest.mark.parametrize("p", [1, 2, 3])
def test_every_legal_op_closes_inside_the_bound(p):
    lo, hi = _legal_k_range(p)
    for k in range(lo, hi + 1):
        assert 3 <= p + k <= 5


# -- generated meshes -------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rings", [2, 3, 5, 8])
def test_topology_is_clean(seed, rings):
    mesh = grow(rings=rings, seed=seed)
    assert mesh.check_topology(face_size=4) == []


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rings", [2, 3, 5, 8])
def test_interior_valence_stays_in_three_to_five(seed, rings):
    """The ring formulation guarantees this by construction, not by cleanup."""
    mesh = grow(rings=rings, seed=seed)
    assert mesh.check_valence() == []
    for v in mesh.interior_vertices():
        assert 3 <= mesh.valence(v) <= 5


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rings", [2, 3, 5, 8])
def test_gauss_bonnet_index_is_four(seed, rings):
    assert grow(rings=rings, seed=seed).gauss_bonnet() == 4


@pytest.mark.parametrize("seed", SEEDS)
def test_every_face_is_a_quad(seed):
    mesh = grow(rings=6, seed=seed)
    for f in range(mesh.num_faces):
        assert len(mesh.face_vertices(f)) == 4


@pytest.mark.parametrize("seed", SEEDS)
def test_single_boundary_loop_of_even_length(seed):
    mesh = grow(rings=6, seed=seed)
    loops = mesh.boundary_loops()
    assert len(loops) == 1
    assert len(loops[0]) % 2 == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_no_interior_doublets(seed):
    """Interior valence-2 vertices would break the 3-connectivity Tutte needs."""
    mesh = grow(rings=6, seed=seed)
    for v in mesh.interior_vertices():
        assert mesh.valence(v) != 2


def test_irregular_vertices_actually_appear():
    """A round patch cannot be all-valence-4; Gauss-Bonnet forbids it."""
    hist = grow(rings=8, seed=0).valence_histogram()
    assert hist.get(3, 0) > 0
    assert hist.get(5, 0) > 0
    assert hist.get(4, 0) > hist.get(3, 0) + hist.get(5, 0)


def test_most_interior_vertices_are_regular():
    hist = grow(rings=10, seed=5).valence_histogram()
    assert hist[4] / sum(hist.values()) > 0.6


def test_growth_is_monotone_in_rings():
    counts = [grow(rings=r, seed=1).num_faces for r in (2, 4, 6, 8, 10)]
    assert counts == sorted(counts)
    assert len(set(counts)) == len(counts)


def test_density_controls_the_footprint():
    small = grow(rings=7, seed=2, density=0.6).num_faces
    large = grow(rings=7, seed=2, density=1.6).num_faces
    assert large > small


# -- determinism ------------------------------------------------------------


def test_same_seed_gives_an_identical_mesh():
    a = grow(rings=7, seed=99)
    b = grow(rings=7, seed=99)
    assert a.num_vertices == b.num_vertices
    assert a.num_faces == b.num_faces
    assert a.vx == b.vx and a.vy == b.vy
    assert [a.face_vertices(f) for f in range(a.num_faces)] == [
        b.face_vertices(f) for f in range(b.num_faces)
    ]


def test_different_seeds_give_different_meshes():
    meshes = [grow(rings=7, seed=s) for s in range(6)]
    signatures = {(m.num_vertices, m.num_faces, tuple(m.vx[:20])) for m in meshes}
    assert len(signatures) > 1


# -- op selection -----------------------------------------------------------


def test_choose_ops_only_emits_legal_ops():
    rng = Rng(4)
    p = [1, 2, 2, 3, 2, 1, 2, 2, 1, 2, 3, 2]
    ops = _choose_ops(p, goal_length=len(p), rng=rng, valence_weights=DEFAULT_VALENCE_WEIGHTS)
    assert len(ops) == len(p)
    for pi, k in zip(p, ops):
        lo, hi = _legal_k_range(pi)
        assert lo <= k <= hi
        assert 3 <= pi + k <= 5


def test_choose_ops_rejects_a_front_vertex_that_cannot_close():
    """p == 6 cannot reach [3, 5] with any op; that must be loud, not silent."""
    with pytest.raises(GrowthError):
        _choose_ops([6], goal_length=6, rng=Rng(0), valence_weights=DEFAULT_VALENCE_WEIGHTS)


@pytest.mark.parametrize("goal", [8, 12, 20, 30, 40])
def test_fit_length_steers_the_ring_toward_the_goal(goal):
    n = 20
    p = [2] * n
    ranges = [_legal_k_range(pi) for pi in p]
    ops = [OP_ROW] * n
    _fit_length(ops, ranges, n, goal, Rng(1))
    produced = n + 2 * (sum(ops) - 2 * n)
    assert abs(produced - goal) <= 2


def test_fit_length_gives_up_gracefully_when_pinned():
    """Every vertex at p == 3 can only do close or row, so huge goals are out of reach."""
    n = 8
    ranges = [_legal_k_range(3)] * n
    ops = [OP_ROW] * n
    _fit_length(ops, ranges, n, 400, Rng(1))
    assert all(lo <= k <= hi for k, (lo, hi) in zip(ops, ranges))


# -- op repair --------------------------------------------------------------


def test_repair_breaks_up_adjacent_closes():
    """Neighbouring closes would both claim the front edge between them."""
    n = 6
    ranges = [_legal_k_range(2)] * n
    ops = [OP_CLOSE, OP_CLOSE, OP_ROW, OP_CLOSE, OP_CLOSE, OP_ROW]
    _repair(ops, ranges, n)
    for i in range(n):
        assert not (ops[i] == OP_CLOSE and ops[(i + 1) % n] == OP_CLOSE)


def test_repair_widens_a_row_trapped_between_two_closes():
    """close-row-close would force one row to have two different outer vertices."""
    n = 6
    ranges = [_legal_k_range(2)] * n
    ops = [OP_CLOSE, OP_ROW, OP_CLOSE, OP_ROW, OP_ROW, OP_ROW]
    _repair(ops, ranges, n)
    assert ops[1] == OP_FAN
    assert not any(
        ops[i] == OP_ROW and ops[i - 1] == OP_CLOSE and ops[(i + 1) % n] == OP_CLOSE
        for i in range(n)
    )


def _violations(ops, n):
    """Op pairings the ring emitter cannot represent."""
    bad = []
    for i in range(n):
        if ops[i] == OP_CLOSE and ops[(i + 1) % n] == OP_CLOSE:
            bad.append(("adjacent-close", i))
        if (
            ops[i] == OP_ROW
            and ops[i - 1] == OP_CLOSE
            and ops[(i + 1) % n] == OP_CLOSE
        ):
            bad.append(("close-row-close", i))
    return bad


def test_repair_drops_a_close_when_the_middle_cannot_widen():
    """A p == 3 vertex cannot fan, so a neighbouring close has to give way."""
    n = 6
    ranges = [_legal_k_range(2)] * n
    ranges[1] = _legal_k_range(3)  # only close or row available
    ops = [OP_CLOSE, OP_ROW, OP_CLOSE, OP_ROW, OP_ROW, OP_ROW]
    _repair(ops, ranges, n)
    assert _violations(ops, n) == []
    assert ops[1] == OP_ROW  # unchanged: it had nowhere to widen to
    assert all(lo <= k <= hi for k, (lo, hi) in zip(ops, ranges))


@pytest.mark.parametrize("trial", range(40))
def test_repair_always_converges_and_stays_legal(trial):
    """Fuzz: whatever _choose_ops throws at it, repair must reach a clean ring."""
    rng = Rng(trial)
    n = rng.randint(6, 24)
    ps = [rng.choice((1, 2, 3)) for _ in range(n)]
    ranges = [_legal_k_range(p) for p in ps]
    ops = [rng.randint(lo, hi) for lo, hi in ranges]
    _repair(ops, ranges, n)
    assert _violations(ops, n) == []
    for k, (lo, hi) in zip(ops, ranges):
        assert lo <= k <= hi


@pytest.mark.parametrize("trial", range(40))
def test_choose_ops_never_emits_an_unrepresentable_ring(trial):
    rng = Rng(1000 + trial)
    n = rng.randint(6, 30)
    ps = [rng.choice((1, 2, 3)) for _ in range(n)]
    ops = _choose_ops(
        ps,
        goal_length=rng.randint(6, 60),
        rng=rng,
        valence_weights=DEFAULT_VALENCE_WEIGHTS,
    )
    assert _violations(ops, n) == []


def test_repair_leaves_a_clean_ring_alone():
    n = 6
    ranges = [_legal_k_range(2)] * n
    ops = [OP_ROW, OP_FAN, OP_ROW, OP_CLOSE, OP_ROW, OP_ROW]
    before = list(ops)
    _repair(ops, ranges, n)
    assert ops == before


def test_op_codes_are_the_face_counts_they_add():
    assert (OP_CLOSE, OP_ROW, OP_FAN, OP_DFAN) == (1, 2, 3, 4)


# -- the generate() safety net ---------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_generate_returns_a_fully_valid_mesh(seed):
    mesh = generate(rings=7, seed=seed)
    assert mesh.check_topology(face_size=4) == []
    assert mesh.check_valence() == []
    assert mesh.gauss_bonnet() == 4


def test_generate_is_deterministic():
    a = generate(rings=6, seed=8)
    b = generate(rings=6, seed=8)
    assert a.vx == b.vx and a.vy == b.vy


def test_generate_reports_failure_instead_of_looping_forever():
    with pytest.raises(GrowthError, match="attempts"):
        generate(rings=6, seed=0, attempts=0)


def test_rings_must_be_positive():
    with pytest.raises(ValueError):
        grow(rings=0)
