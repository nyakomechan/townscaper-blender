import math

import pytest

from core.frontgrow import generate
from core.halfedge import quad_grid
from core.relax import (
    best_fit_square,
    normalize,
    pin_boundary_to_circle,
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
    """The mesh builder's unit-cube map is non-rigid, so skew shows up as skewed buildings."""
    mesh = generate(rings=8, seed=seed)
    relax(mesh)
    mean, worst = squareness(mesh)
    assert mean > 0.80
    assert worst > 0.35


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
