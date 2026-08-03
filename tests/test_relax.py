import math

import pytest

from core.frontgrow import generate
from core.halfedge import quad_grid
from core.relax import (
    area_stats,
    best_fit_square,
    normalize,
    pin_boundary_to_circle,
    pulls_for_uniformity,
    relax,
    square_relax,
    squareness,
    tutte,
)

SEEDS = [0, 1, 2, 5, 13, 77]
UNIT_SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def _transform(pts, angle=0.0, scale=1.0, dx=0.0, dy=0.0):
    s, c = math.sin(angle), math.cos(angle)
    return [(dx + scale * (x * c - y * s), dy + scale * (x * s + y * c)) for x, y in pts]


def _sse(a, b):
    return sum((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for p, q in zip(a, b))


# -- the closed-form square fit --------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 0.3, 1.1, 2.7, -0.9])
@pytest.mark.parametrize("scale", [0.25, 1.0, 7.5])
def test_fit_is_exact_on_an_actual_square(angle, scale):
    pts = _transform(UNIT_SQUARE, angle=angle, scale=scale, dx=3.0, dy=-1.5)
    assert _sse(pts, best_fit_square(pts)) == pytest.approx(0.0, abs=1e-24)


def test_fit_of_a_skewed_quad_really_is_a_square():
    pts = [(0.0, 0.0), (1.4, -0.2), (1.1, 1.3), (-0.3, 0.9)]
    t = best_fit_square(pts)
    sides = [math.dist(t[i], t[(i + 1) % 4]) for i in range(4)]
    assert sides[0] == pytest.approx(sides[1])
    assert sides[0] == pytest.approx(sides[2])
    assert sides[0] == pytest.approx(sides[3])
    # Adjacent sides meet at a right angle.
    ax, ay = t[1][0] - t[0][0], t[1][1] - t[0][1]
    bx, by = t[2][0] - t[1][0], t[2][1] - t[1][1]
    assert ax * bx + ay * by == pytest.approx(0.0, abs=1e-12)


def test_fit_beats_any_nearby_square():
    """Spot-check the least-squares claim against perturbed alternatives."""
    pts = [(0.1, -0.2), (1.3, 0.1), (1.0, 1.2), (-0.2, 1.1)]
    best = _sse(pts, best_fit_square(pts))
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    for angle in [i * 0.2 for i in range(-8, 9)]:
        for scale in [0.7, 0.85, 1.0, 1.15, 1.4]:
            alt = _transform(
                [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)],
                angle=angle,
                scale=scale,
                dx=cx,
                dy=cy,
            )
            assert best <= _sse(pts, alt) + 1e-12


def test_size_forces_the_edge_length():
    pts = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]
    t = best_fit_square(pts, size=1.0)
    assert math.dist(t[0], t[1]) == pytest.approx(1.0)


def test_backwards_winding_collapses_the_fit():
    """The mirrored optimum is a different one -- winding is load-bearing.

    A clockwise square has no counter-clockwise square near it at all: the fit
    degenerates to a single point, so a flipped face relaxes toward nonsense
    rather than merely converging slowly.
    """
    cw = list(reversed(UNIT_SQUARE))
    t = best_fit_square(cw)
    assert _sse(cw, t) > 1.0
    assert math.dist(t[0], t[2]) == pytest.approx(0.0, abs=1e-12)


# -- Tutte ------------------------------------------------------------------


def test_pin_boundary_puts_the_loop_on_a_circle():
    mesh = generate(rings=5, seed=1)
    loop = pin_boundary_to_circle(mesh, radius=4.0)
    assert len(loop) == len(mesh.boundary_loops()[0])
    for v in loop:
        assert math.hypot(mesh.vx[v], mesh.vy[v]) == pytest.approx(4.0)


def test_pinned_boundary_is_wound_to_match_the_faces():
    """Pinning the clockwise loop onto counter-clockwise angles inverts everything."""
    mesh = generate(rings=6, seed=2)
    tutte(mesh)
    assert mesh.check_geometry() == []


@pytest.mark.parametrize("seed", SEEDS)
def test_tutte_produces_a_fold_free_embedding(seed):
    mesh = generate(rings=6, seed=seed)
    tutte(mesh)
    assert mesh.check_geometry() == []


def test_tutte_keeps_the_interior_inside_the_boundary_circle():
    mesh = generate(rings=6, seed=3)
    pinned = set(pin_boundary_to_circle(mesh, radius=5.0))
    tutte(mesh, radius=5.0)
    for v in mesh.interior_vertices():
        if v in pinned:
            continue
        assert math.hypot(mesh.vx[v], mesh.vy[v]) < 5.0 + 1e-9


def test_tutte_stops_early_once_converged():
    mesh = generate(rings=4, seed=1)
    assert tutte(mesh, iters=5000) < 5000


# -- the flip guard ---------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_square_relax_never_leaves_an_inverted_face(seed):
    mesh = generate(rings=6, seed=seed)
    tutte(mesh)
    square_relax(mesh, iters=80)
    assert mesh.check_geometry() == []


def test_flip_guard_bails_out_instead_of_folding():
    """A wildly oversized step is exactly what the guard exists to catch.

    Shape matching is not a convex combination, so unlike the Tutte pass it can
    fold quads. The guard must give up rather than push through.
    """
    mesh = generate(rings=5, seed=4)
    tutte(mesh)
    accepted = square_relax(mesh, iters=20, step=40.0)
    assert accepted < 20  # it ran out of halvings and stopped
    assert mesh.check_geometry() == []


def test_a_sane_step_is_never_rejected():
    mesh = generate(rings=5, seed=4)
    tutte(mesh)
    assert square_relax(mesh, iters=20, step=0.6) == 20


# -- the full pass ----------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_relax_yields_a_clean_embedding(seed):
    mesh = generate(rings=8, seed=seed)
    relax(mesh)
    assert mesh.check_geometry() == []
    assert mesh.check_topology(face_size=4) == []


@pytest.mark.parametrize("seed", SEEDS)
def test_relax_reaches_a_usable_squareness(seed):
    """The mesh builder's unit-cube map is non-rigid, so skew shows up as skewed buildings.

    The bar sits where the default ``uniformity`` puts it: pure shape matching
    reaches ~0.89 but leaves cells wildly uneven in size, so the default trades
    some of that away.
    """
    mesh = generate(rings=8, seed=seed)
    relax(mesh)
    mean, worst = squareness(mesh)
    assert mean > 0.75
    assert worst > 0.30


@pytest.mark.parametrize("seed", SEEDS)
def test_the_default_balances_squareness_against_even_areas(seed):
    mesh = generate(rings=8, seed=seed)
    relax(mesh)
    assert squareness(mesh)[0] > 0.78
    assert area_stats(mesh)[2] < 5.0


def test_relax_improves_squareness():
    mesh = generate(rings=8, seed=1)
    before, _ = squareness(mesh)
    relax(mesh)
    after, _ = squareness(mesh)
    assert after > before


def test_relax_is_deterministic():
    a = generate(rings=6, seed=21)
    b = generate(rings=6, seed=21)
    relax(a)
    relax(b)
    assert a.vx == b.vx and a.vy == b.vy


def test_irregular_vertices_cap_the_squareness():
    """A near-regular grid relaxes squarer than a deliberately irregular one."""
    from core.frontgrow import weights_for_irregularity

    regular = generate(rings=9, seed=6, valence_weights=weights_for_irregularity(0.0))
    organic = generate(rings=9, seed=6, valence_weights=weights_for_irregularity(1.0))
    relax(regular)
    relax(organic)
    assert squareness(regular)[0] > squareness(organic)[0]


# -- no crossings -----------------------------------------------------------


def _segments_cross(p1, p2, p3, p4):
    def orient(a, b, c):
        val = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(val) < 1e-12:
            return 0
        return 1 if val > 0 else -1

    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    return o1 != o2 and o3 != o4 and 0 not in (o1, o2, o3, o4)


@pytest.mark.parametrize("seed", [0, 3, 9])
def test_no_edges_cross_after_relaxation(seed):
    mesh = generate(rings=5, seed=seed)
    relax(mesh)
    edges = []
    for h in range(mesh.num_half_edges):
        if h < mesh.he_twin[h]:
            a, b = mesh.he_origin[h], mesh.head(h)
            edges.append((a, b))
    pos = list(zip(mesh.vx, mesh.vy))
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1:]:
            if len({a, b, c, d}) < 4:
                continue  # sharing an endpoint is not a crossing
            assert not _segments_cross(pos[a], pos[b], pos[c], pos[d])


# -- helpers ----------------------------------------------------------------


def test_squareness_of_a_regular_grid_is_perfect():
    mean, worst = squareness(quad_grid(4, 4))
    assert mean == pytest.approx(1.0)
    assert worst == pytest.approx(1.0)


def test_normalize_sets_the_mean_edge_and_centres_the_mesh():
    mesh = generate(rings=6, seed=1)
    normalize(mesh, edge=2.5)
    assert mesh.mean_edge_length() == pytest.approx(2.5)
    assert sum(mesh.vx) / mesh.num_vertices == pytest.approx(0.0, abs=1e-9)
    assert sum(mesh.vy) / mesh.num_vertices == pytest.approx(0.0, abs=1e-9)


def test_relax_honours_the_requested_edge_length():
    mesh = generate(rings=7, seed=2)
    relax(mesh, edge=3.0)
    assert mesh.mean_edge_length() == pytest.approx(3.0)


def test_zero_iterations_is_a_no_op_pass():
    mesh = generate(rings=4, seed=1)
    assert relax(mesh, tutte_iters=0, square_iters=0) == (0, 0)


# -- even cell areas --------------------------------------------------------


def test_area_stats_of_a_regular_grid_is_perfectly_even():
    mean, cv, ratio = area_stats(quad_grid(4, 4, spacing=2.0))
    assert mean == pytest.approx(4.0)
    assert cv == pytest.approx(0.0, abs=1e-12)
    assert ratio == pytest.approx(1.0)


def test_area_stats_is_scale_invariant():
    """cv and ratio are dimensionless, so normalising must not move them."""
    mesh = generate(rings=7, seed=1)
    relax(mesh, edge=1.0)
    _, cv_a, ratio_a = area_stats(mesh)
    normalize(mesh, edge=7.5)
    _, cv_b, ratio_b = area_stats(mesh)
    assert cv_a == pytest.approx(cv_b)
    assert ratio_a == pytest.approx(ratio_b)


def test_area_stats_of_an_empty_mesh():
    from core.halfedge import HalfEdgeMesh

    assert area_stats(HalfEdgeMesh()) == (0.0, 0.0, 1.0)


def test_pulls_for_uniformity_is_monotone_and_clamped():
    assert pulls_for_uniformity(0.0) == (0.0, 0.0)
    assert pulls_for_uniformity(-5.0) == (0.0, 0.0)
    assert pulls_for_uniformity(9.0) == pulls_for_uniformity(1.0)
    sizes = [pulls_for_uniformity(x)[0] for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    areas = [pulls_for_uniformity(x)[1] for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert sizes == sorted(sizes)
    assert areas == sorted(areas)


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_the_uniformity_dial_evens_out_cell_areas(seed):
    loose = generate(rings=9, seed=seed)
    tight = generate(rings=9, seed=seed)
    relax(loose, uniformity=0.0)
    relax(tight, uniformity=1.0)
    assert area_stats(tight)[1] < area_stats(loose)[1]
    assert area_stats(tight)[2] < area_stats(loose)[2]


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_evening_the_areas_costs_squareness(seed):
    """The two objectives genuinely compete; the dial is not a free win."""
    loose = generate(rings=9, seed=seed)
    tight = generate(rings=9, seed=seed)
    relax(loose, uniformity=0.0)
    relax(tight, uniformity=1.0)
    assert squareness(tight)[0] < squareness(loose)[0]


@pytest.mark.parametrize("uniformity", [0.0, 0.5, 1.0])
def test_no_setting_of_the_dial_folds_a_cell(uniformity):
    for seed in (2, 5, 11):
        mesh = generate(rings=8, seed=seed)
        relax(mesh, uniformity=uniformity)
        assert mesh.check_geometry() == []


def test_the_default_keeps_the_area_spread_in_hand():
    """Pure shape matching leaves the largest cell ~20x the smallest."""
    for seed in (1, 3, 7):
        mesh = generate(rings=10, seed=seed)
        relax(mesh)
        _, cv, ratio = area_stats(mesh)
        assert cv < 0.32
        assert ratio < 7.0


def test_area_pull_alone_drives_areas_together():
    """Isolate the area term: with no shape term it should nearly equalise."""
    mesh = generate(rings=9, seed=4)
    tutte(mesh)
    normalize(mesh, 1.0)
    before = area_stats(mesh)[1]
    square_relax(mesh, iters=300, size_pull=0.0, area_pull=1.0, target_edge=1.0)
    after = area_stats(mesh)[1]
    assert after < before * 0.5
    assert mesh.check_geometry() == []


def test_area_pull_zero_leaves_the_shape_pass_untouched():
    a = generate(rings=6, seed=3)
    b = generate(rings=6, seed=3)
    relax(a, size_pull=0.25, area_pull=0.0)
    relax(b, uniformity=0.0, size_pull=0.25)
    assert a.vx == pytest.approx(b.vx)


def test_explicit_pulls_override_the_dial():
    a = generate(rings=6, seed=3)
    b = generate(rings=6, seed=3)
    relax(a, uniformity=1.0, size_pull=0.0, area_pull=0.0)
    relax(b, uniformity=0.0)
    assert a.vx == pytest.approx(b.vx)
