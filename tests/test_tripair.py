import collections
import math

import pytest

from core.halfedge import BOUNDARY, NonManifoldError
from core.relax import area_stats, normalize, pulls_for_uniformity, square_relax, squareness
from core.tripair import (
    ROW_HEIGHT,
    _Matching,
    build,
    coast_radius,
    compact,
    generate,
    hex_triangles,
    ortho_subdivide,
    pair_triangles,
    prune,
    repair_valence,
    share_for_irregularity,
    triangle_edges,
)

SEEDS = [0, 1, 3, 11, 42]


def signed_area(verts, face):
    total = 0.0
    n = len(face)
    for i in range(n):
        ax, ay = verts[face[i]]
        bx, by = verts[face[(i + 1) % n]]
        total += ax * by - bx * ay
    return 0.5 * total


# -- stage 1: the lattice ---------------------------------------------------


def test_the_bare_hexagon_has_six_triangles_per_ring_squared():
    for rings in (1, 2, 4, 7):
        _, tris = hex_triangles(rings, coast=0.0)
        assert len(tris) == 6 * rings * rings


def test_lattice_triangles_are_wound_counter_clockwise():
    verts, tris = hex_triangles(4, coast=0.0)
    assert all(signed_area(verts, tri) > 0.0 for tri in tris)


def test_lattice_triangles_are_equilateral():
    verts, tris = hex_triangles(3, coast=0.0)
    for tri in tris:
        sides = [
            math.dist(verts[tri[i]], verts[tri[(i + 1) % 3]]) for i in range(3)
        ]
        assert all(abs(s - 1.0) < 1e-9 for s in sides)


def test_rings_must_be_positive():
    with pytest.raises(ValueError):
        hex_triangles(0)


def test_every_returned_vertex_is_used_by_a_triangle():
    """Isolated vertices fail ``check_topology`` and are invisible until then.

    The lattice scan mints a vertex as soon as any *candidate* triangle names
    it, so carving leaves stragglers behind that no surviving triangle uses.
    """
    for seed in SEEDS:
        for coast in (0.0, 0.5, 1.0):
            verts, tris = hex_triangles(7, coast=coast, seed=seed)
            used = {v for tri in tris for v in tri}
            assert used == set(range(len(verts)))


def test_compact_renumbers_without_moving_any_point():
    verts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (9.0, 9.0)]
    tris = [(0, 1, 2)]
    kept, out = compact(verts, tris)
    assert kept == [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert [kept[v] for v in out[0]] == [verts[v] for v in tris[0]]


# -- the coastline ----------------------------------------------------------


def test_coast_zero_leaves_the_hexagon_untouched():
    plain = hex_triangles(6, coast=0.0)[1]
    assert len(plain) == 6 * 36


def test_coast_radius_traces_a_hexagon_when_it_is_not_asked_to_round():
    radius = coast_radius(0.0)
    # Corners sit on the axial directions at radius 1, flats at ROW_HEIGHT.
    for k in range(6):
        assert radius(k * math.pi / 3.0) == pytest.approx(1.0)
        assert radius((k + 0.5) * math.pi / 3.0) == pytest.approx(ROW_HEIGHT)


def corner_mean(radius):
    """Mean radius over the six corner directions, with the wobble cancelled.

    The wobble harmonics are 2, 3 and 5 and none is a multiple of 6, so
    ``sum_j sin(k * 2*pi*j/6 + phase)`` is exactly zero over the six samples.
    What survives is the rounding alone, which makes it testable without
    reaching into the noise.
    """
    return sum(radius(k * math.pi / 3.0) for k in range(6)) / 6.0


def test_coast_rounds_the_corners_in():
    assert corner_mean(coast_radius(0.25, seed=3)) < corner_mean(coast_radius(0.0))


def test_rounding_finishes_at_half_travel_and_lands_on_a_disk():
    from core.tripair import _EQUAL_AREA_RADIUS

    for coast in (0.5, 1.0):
        radius = coast_radius(coast, seed=3)
        corners = corner_mean(radius)
        flats = sum(radius((k + 0.5) * math.pi / 3.0) for k in range(6)) / 6.0
        assert corners == pytest.approx(_EQUAL_AREA_RADIUS)
        assert flats == pytest.approx(_EQUAL_AREA_RADIUS)


def test_the_wobble_grows_with_coast_and_is_seed_dependent():
    def spread(coast, seed):
        radius = coast_radius(coast, seed=seed)
        samples = [radius(k * math.pi / 3.0) for k in range(6)]
        return max(samples) - min(samples)

    assert spread(0.0, 3) < 1e-12  # fmod at the wedge seams, not a wobble
    assert spread(0.25, 3) < spread(0.5, 3) < spread(1.0, 3)
    assert spread(1.0, 3) != spread(1.0, 7)


def test_coast_actually_changes_the_patch():
    shapes = {
        len(hex_triangles(9, coast=c, seed=3)[1]) for c in (0.0, 0.2, 0.6, 1.0)
    }
    assert len(shapes) > 1


# -- pruning ----------------------------------------------------------------


def test_prune_leaves_a_clean_patch_alone():
    tris = hex_triangles(4, coast=0.0)[1]
    assert prune(tris) == tris


def test_prune_drops_a_detached_island():
    verts, tris = hex_triangles(3, coast=0.0)
    island = [(len(verts) + i, len(verts) + i + 1, len(verts) + i + 2) for i in (0, 3)]
    kept = prune(list(tris) + island)
    assert all(tri not in kept for tri in island)
    assert len(kept) == len(tris)


def test_prune_removes_a_pinch_that_is_still_edge_connected():
    """The case the component pass cannot see.

    Knock two opposite triangles out of the fan around the centre and the patch
    stays edge-connected through the outer ring, but the centre now carries two
    separate fans -- which ``finalize()`` rejects outright, since the vertex
    would need two outgoing boundary half-edges.
    """
    verts, tris = hex_triangles(3, coast=0.0)
    centre = min(range(len(verts)), key=lambda v: math.hypot(*verts[v]))
    fan = [t for t, tri in enumerate(tris) if centre in tri]
    assert len(fan) == 6

    carved = None
    for i in range(len(fan)):
        for j in range(i + 1, len(fan)):
            trial = [tri for t, tri in enumerate(tris) if t not in (fan[i], fan[j])]
            if _fan_count(trial, centre) == 2:
                carved = trial
                break
        if carved:
            break
    assert carved is not None and _largest_component_size(carved) == len(carved)

    kept = prune(carved)
    assert _fan_count(kept, centre) <= 1
    assert len(kept) > len(carved) // 2  # it trimmed a fan, it did not give up


def test_pruned_debris_always_yields_a_buildable_mesh():
    """The contract prune actually owes the rest of the pipeline."""
    for seed in SEEDS:
        for coast in (0.3, 0.7, 1.0):
            verts, tris = hex_triangles(7, coast=coast, seed=seed)
            mesh = ortho_subdivide(verts, pair_triangles(tris, seed=seed))
            assert mesh.check_all() == []


def _largest_component_size(tris):
    table = triangle_edges(tris)
    parent = list(range(len(tris)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for owners in table.values():
        if len(owners) == 2:
            ra, rb = find(owners[0]), find(owners[1])
            if ra != rb:
                parent[ra] = rb
    groups = collections.Counter(find(i) for i in range(len(tris)))
    return max(groups.values()) if groups else 0


def _fan_count(tris, vertex):
    table = triangle_edges(tris)
    owners = [t for t, tri in enumerate(tris) if vertex in tri]
    if not owners:
        return 0
    seen = set()
    fans = 0
    for start in owners:
        if start in seen:
            continue
        fans += 1
        stack = [start]
        seen.add(start)
        while stack:
            t = stack.pop()
            tri = tris[t]
            for i in range(3):
                a, b = tri[i], tri[(i + 1) % 3]
                if vertex not in (a, b):
                    continue
                for other in table[(min(a, b), max(a, b))]:
                    if other in owners and other not in seen:
                        seen.add(other)
                        stack.append(other)
    return fans


# -- stage 2: pairing -------------------------------------------------------


def test_pairing_emits_only_triangles_and_quads():
    tris = hex_triangles(5, coast=0.0)[1]
    faces = pair_triangles(tris, seed=3)
    assert {len(f) for f in faces} <= {3, 4}


def test_pairing_uses_every_triangle_exactly_once():
    tris = hex_triangles(5, coast=0.0)[1]
    faces = pair_triangles(tris, seed=3)
    quads = sum(1 for f in faces if len(f) == 4)
    triangles = sum(1 for f in faces if len(f) == 3)
    assert 2 * quads + triangles == len(tris)


def test_paired_quads_keep_the_lattice_winding():
    verts, tris = hex_triangles(5, coast=0.0)
    for face in pair_triangles(tris, seed=3):
        assert signed_area(verts, face) > 0.0


def test_pairing_is_reproducible_for_a_seed():
    tris = hex_triangles(5, coast=0.0)[1]
    assert pair_triangles(tris, seed=9) == pair_triangles(tris, seed=9)


def test_different_seeds_pair_differently():
    tris = hex_triangles(5, coast=0.0)[1]
    assert pair_triangles(tris, seed=1) != pair_triangles(tris, seed=2)


def test_share_leaves_more_triangles_unpaired():
    tris = hex_triangles(8, coast=0.0)[1]
    counts = []
    for share in (1.0, 0.7, 0.4):
        faces = pair_triangles(tris, seed=3, share=share)
        counts.append(sum(1 for f in faces if len(f) == 3))
    assert counts[0] < counts[1] < counts[2]


def test_share_of_zero_pairs_nothing_the_repair_did_not_have_to():
    tris = hex_triangles(6, coast=0.0)[1]
    faces = pair_triangles(tris, seed=3, share=0.0, repair=False)
    assert all(len(f) == 3 for f in faces)


def test_share_for_irregularity_stays_in_the_useful_half():
    assert share_for_irregularity(0.0) == 1.0
    assert share_for_irregularity(1.0) == 0.5
    assert share_for_irregularity(-5.0) == 1.0
    assert share_for_irregularity(5.0) == 0.5


# -- the valence argument ---------------------------------------------------


def test_an_unrepaired_random_pairing_does_leave_valence_six():
    """Without the repair the bound really is violated -- this is not busywork."""
    offenders = 0
    for seed in SEEDS:
        verts, tris = hex_triangles(9, coast=0.0)
        faces = pair_triangles(tris, seed=seed, bias=0.0, repair=False)
        mesh = ortho_subdivide(verts, faces)
        offenders += sum(
            count for val, count in mesh.valence_histogram().items() if val > 5
        )
    assert offenders > 0


def test_the_repair_clears_every_out_of_range_interior_vertex():
    for seed in SEEDS:
        for bias in (0.0, 1.0):
            for share in (1.0, 0.6):
                mesh = build(rings=9, seed=seed, bias=bias, share=share, coast=0.4)
                assert mesh.check_valence() == []


def out_of_range(mesh):
    return sum(count for val, count in mesh.valence_histogram().items() if val > 5)


def test_valence_bias_reduces_the_repair_workload():
    """The bias is not decoration: it is what keeps the repair a mop-up pass."""
    def stuck(bias):
        total = 0
        for seed in SEEDS:
            verts, tris = hex_triangles(9, coast=0.0)
            faces = pair_triangles(tris, seed=seed, bias=bias, repair=False)
            total += out_of_range(ortho_subdivide(verts, faces))
        return total

    assert 0 < stuck(1.0) * 3 < stuck(0.0)


def test_repair_valence_reports_what_it_fixed():
    verts, tris = hex_triangles(9, coast=0.0)
    state = _Matching(tris, triangle_edges(tris))
    # An empty matching leaves every interior lattice vertex at valence 6, so
    # the repair has plenty to do and every fix has to count.
    assert repair_valence(state) > 0
    mesh = ortho_subdivide(verts, _assemble(state))
    assert mesh.check_valence() == []


def _assemble(state):
    from core.tripair import _assemble_faces

    return _assemble_faces(state)


def test_only_lattice_vertices_can_break_the_bound():
    """Midpoints and centroids are structurally safe; the docstring says so.

    Run deliberately unrepaired, so any valence 6 present is genuinely there --
    and check that all of it sits on original lattice vertices.
    """
    verts, tris = hex_triangles(9, coast=0.0)
    faces = pair_triangles(tris, seed=3, bias=0.0, repair=False)
    mesh = ortho_subdivide(verts, faces)
    assert out_of_range(mesh) > 0
    original = set(range(len(verts)))
    for v in mesh.interior_vertices():
        if v not in original:
            assert mesh.valence(v) <= 4


def test_a_leftover_triangle_becomes_three_cells_round_a_point():
    """Where the valence-3 vertices come from, and why leftovers are wanted."""
    verts = [(0.0, 0.0), (1.0, 0.0), (0.5, ROW_HEIGHT)]
    mesh = ortho_subdivide(verts, [(0, 1, 2)])
    assert mesh.num_faces == 3
    # The three corners and three midpoints all land on the boundary, so the
    # centroid is the only interior vertex there is.
    interior = mesh.interior_vertices()
    assert len(interior) == 1
    assert mesh.valence(interior[0]) == 3
    assert mesh.face_count(interior[0]) == 3


# -- stage 3: subdivision ---------------------------------------------------


def test_subdivision_turns_every_ngon_into_n_quads():
    verts, tris = hex_triangles(4, coast=0.0)
    faces = pair_triangles(tris, seed=3)
    mesh = ortho_subdivide(verts, faces)
    assert mesh.num_faces == sum(len(f) for f in faces)
    assert mesh.check_topology(face_size=4) == []


def test_subdivision_rejects_a_neighbour_wound_backwards():
    """Winding survives subdivision, so a backwards face is caught here."""
    verts = [
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (2.0, 1.0), (2.0, 0.0)
    ]
    ortho_subdivide(verts, [(0, 1, 2, 3), (1, 5, 4, 2)])  # both counter-clockwise
    with pytest.raises(NonManifoldError):
        # The neighbour now traverses the shared edge 1 -> 2 the same way its
        # neighbour does, which is exactly what a flipped face looks like.
        ortho_subdivide(verts, [(0, 1, 2, 3), (1, 2, 4, 5)])


def test_subdivision_keeps_the_lattice_positions():
    verts, tris = hex_triangles(3, coast=0.0)
    mesh = ortho_subdivide(verts, tris)
    for v, (x, y) in enumerate(verts):
        assert (mesh.vx[v], mesh.vy[v]) == pytest.approx((x, y))


def test_subdivided_faces_are_all_positively_wound():
    mesh = build(rings=6, seed=3, coast=0.4)
    assert mesh.check_geometry() == []


# -- the whole thing --------------------------------------------------------


def test_generate_is_clean_across_seeds_sizes_and_coastlines():
    for rings in (2, 3, 6, 11):
        for coast in (0.0, 0.45, 1.0):
            for seed in SEEDS[:3]:
                mesh = generate(rings=rings, seed=seed, coast=coast)
                assert mesh.check_all() == [], "rings=%d coast=%.2f seed=%d" % (
                    rings,
                    coast,
                    seed,
                )


def test_gauss_bonnet_holds():
    for seed in SEEDS:
        assert generate(rings=8, seed=seed, coast=0.5).gauss_bonnet() == 4


def test_the_patch_is_a_single_boundary_loop():
    mesh = generate(rings=8, seed=3, coast=0.8)
    assert len(mesh.boundary_loops()) == 1


def test_every_boundary_half_edge_belongs_to_that_loop():
    mesh = generate(rings=6, seed=3, coast=0.6)
    on_boundary = sum(1 for f in mesh.he_face if f == BOUNDARY)
    assert on_boundary == len(mesh.boundary_loops()[0])


def test_generate_scales_to_the_requested_edge_length():
    for edge in (0.5, 1.0, 3.0):
        mesh = generate(rings=5, seed=3, edge=edge)
        assert mesh.mean_edge_length() == pytest.approx(edge, rel=1e-9)


def test_generate_is_reproducible():
    a = generate(rings=7, seed=42, coast=0.5, share=0.8)
    b = generate(rings=7, seed=42, coast=0.5, share=0.8)
    assert (a.vx, a.vy) == (b.vx, b.vy)
    assert [a.face_vertices(f) for f in range(a.num_faces)] == [
        b.face_vertices(f) for f in range(b.num_faces)
    ]


def test_grid_size_grows_with_rings():
    counts = [generate(rings=r, seed=3, coast=0.0).num_faces for r in (2, 4, 6, 8)]
    assert counts == sorted(counts)
    assert len(set(counts)) == len(counts)


def test_irregularity_raises_the_share_of_irregular_vertices():
    def irregular_share(amount):
        total = irregular = 0
        for seed in SEEDS:
            mesh = generate(
                rings=8, seed=seed, coast=0.35, share=share_for_irregularity(amount)
            )
            hist = mesh.valence_histogram()
            total += sum(hist.values())
            irregular += sum(c for val, c in hist.items() if val != 4)
        return irregular / total

    assert irregular_share(0.0) < irregular_share(0.5) < irregular_share(1.0)


# -- relaxation, which is where the payoff shows up -------------------------


def relaxed(rings=8, seed=3, uniformity=0.5, coast=0.35):
    mesh = generate(rings=rings, seed=seed, coast=coast)
    size_pull, area_pull = pulls_for_uniformity(uniformity)
    square_relax(
        mesh, iters=200, size_pull=size_pull, area_pull=area_pull, target_edge=1.0
    )
    normalize(mesh, 1.0)
    return mesh


def test_relaxation_never_folds_a_cell():
    for seed in SEEDS:
        assert relaxed(seed=seed).check_geometry() == []


def test_relaxation_makes_the_cells_squarer():
    mesh = generate(rings=8, seed=3, coast=0.35)
    before, _ = squareness(mesh)
    square_relax(mesh, iters=200, size_pull=0.5, area_pull=0.6, target_edge=1.0)
    after, _ = squareness(mesh)
    assert after > before


def test_the_lattice_starts_out_unfolded_so_tutte_is_not_needed():
    """The reason this method skips Tutte: there is nothing to unfold."""
    for seed in SEEDS:
        assert build(rings=8, seed=seed, coast=0.6).check_geometry() == []


def test_uniformity_still_trades_squareness_against_even_areas():
    _, loose, _ = area_stats(relaxed(uniformity=0.0))
    _, tight, _ = area_stats(relaxed(uniformity=1.0))
    assert tight < loose
    assert squareness(relaxed(uniformity=1.0))[0] < squareness(relaxed(uniformity=0.0))[0]


def test_cells_come_out_more_even_than_front_growth():
    """The headline reason this method is the default."""
    from core.frontgrow import generate as grow
    from core.relax import relax

    front = grow(rings=11, seed=3)
    relax(front, uniformity=0.5)

    _, front_cv, _ = area_stats(front)
    _, pair_cv, _ = area_stats(relaxed(rings=9, seed=3))
    assert pair_cv < front_cv
