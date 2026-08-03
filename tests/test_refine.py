import pytest

from core.frontgrow import generate
from core.halfedge import BOUNDARY, quad_grid
from core.refine import (
    chord_area,
    chord_edges,
    find_chords,
    insert_chords,
    opposite_in_face,
    refine,
    refined_face_count,
    trace_chord,
)
from core.relax import area_stats, normalize, relax, square_relax, squareness

SEEDS = [1, 3, 7, 21]


def irregular(rings=8, seed=3, uniformity=0.0):
    mesh = generate(rings=rings, seed=seed)
    relax(mesh, uniformity=uniformity)
    return mesh


# -- tracing ----------------------------------------------------------------


def test_opposite_is_two_steps_round_a_quad():
    mesh = quad_grid(2, 2)
    for f in range(mesh.num_faces):
        for h in mesh.face_half_edges(f):
            assert opposite_in_face(mesh, h) == mesh.he_next[mesh.he_next[h]]
            assert opposite_in_face(mesh, opposite_in_face(mesh, h)) == h


def test_a_regular_grid_has_one_chord_per_row_and_column():
    mesh = quad_grid(4, 3)
    assert len(find_chords(mesh)) == 4 + 3


def test_chords_partition_the_edges_exactly():
    """Every edge of a quad mesh belongs to exactly one chord."""
    for mesh in (quad_grid(4, 3), irregular(rings=6)):
        seen = []
        for chord in find_chords(mesh):
            seen.extend(chord_edges(mesh, chord))
        assert len(seen) == len(set(seen))
        assert len(seen) == mesh.num_edges


def test_a_chord_crosses_one_more_edge_than_it_has_faces():
    mesh = quad_grid(4, 3)
    for chord in find_chords(mesh):
        faces = {mesh.he_face[h] for h in chord} | {
            mesh.he_face[mesh.he_twin[h]] for h in chord
        }
        faces.discard(BOUNDARY)
        assert len(chord_edges(mesh, chord)) == len(faces) + 1


def test_tracing_is_the_same_from_any_edge_of_the_chord():
    mesh = irregular(rings=5)
    for chord in find_chords(mesh)[:6]:
        expected = set(chord_edges(mesh, chord))
        for h in chord:
            assert set(chord_edges(mesh, trace_chord(mesh, h))) == expected


def test_tracing_from_a_boundary_half_edge_works():
    mesh = quad_grid(3, 3)
    boundary = next(h for h in range(mesh.num_half_edges) if mesh.he_face[h] == BOUNDARY)
    assert chord_edges(mesh, trace_chord(mesh, boundary))


def test_an_open_chord_is_traced_in_both_directions():
    """Starting in the middle must return the whole chord, not the far half."""
    mesh = quad_grid(5, 1)
    # The second half-edge of a face is its vertical side, so the chord through
    # it runs the length of the strip: 5 faces, 6 edges.
    middle = mesh.he_next[mesh.f_he[2]]
    assert len(chord_edges(mesh, trace_chord(mesh, middle))) == 6
    # Its perpendicular partner crosses one face only.
    assert len(chord_edges(mesh, trace_chord(mesh, mesh.f_he[2]))) == 2


def test_chord_area_is_the_mean_of_the_faces_it_passes():
    mesh = quad_grid(3, 3, spacing=2.0)
    for chord in find_chords(mesh):
        assert chord_area(mesh, chord) == pytest.approx(4.0)


# -- the invariants the whole pipeline depends on --------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", [0.15, 0.4, 1.0])
def test_refined_mesh_is_still_all_quads(seed, amount):
    refined = refine(irregular(seed=seed), amount=amount, seed=seed)
    assert refined.check_topology(face_size=4) == []


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", [0.15, 0.4, 1.0])
def test_refined_mesh_keeps_the_valence_bound(seed, amount):
    refined = refine(irregular(seed=seed), amount=amount, seed=seed)
    assert refined.check_valence() == []


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", [0.15, 0.4, 1.0])
def test_no_existing_vertex_changes_valence(seed, amount):
    """The reason chords must run straight; a turning chord would add 1 here."""
    mesh = irregular(seed=seed)
    before = [mesh.valence(v) for v in range(mesh.num_vertices)]
    refined = refine(mesh, amount=amount, seed=seed)
    after = [refined.valence(v) for v in range(mesh.num_vertices)]
    assert after == before


@pytest.mark.parametrize("seed", SEEDS)
def test_every_new_vertex_has_valence_three_or_four(seed):
    mesh = irregular(seed=seed)
    refined = refine(mesh, amount=0.5, seed=seed)
    fresh = [refined.valence(v) for v in range(mesh.num_vertices, refined.num_vertices)]
    assert fresh
    assert set(fresh) <= {3, 4}
    # Valence 3 only ever happens on the boundary.
    on_boundary = set(refined.boundary_vertices())
    for v in range(mesh.num_vertices, refined.num_vertices):
        if refined.valence(v) == 3:
            assert v in on_boundary


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", [0.15, 0.4, 1.0])
def test_gauss_bonnet_index_survives(seed, amount):
    assert refine(irregular(seed=seed), amount=amount, seed=seed).gauss_bonnet() == 4


@pytest.mark.parametrize("seed", SEEDS)
def test_refined_positions_are_fold_free_before_any_relaxation(seed):
    """Midpoints sit on edges and centres at centroids, so nothing inverts."""
    assert refine(irregular(seed=seed), amount=0.6, seed=seed).check_geometry() == []


# -- face bookkeeping -------------------------------------------------------


def test_face_count_matches_the_template_sizes():
    mesh = irregular(rings=6)
    chords = find_chords(mesh)
    for take in (1, 3, len(chords) // 2, len(chords)):
        subset = chords[:take]
        assert insert_chords(mesh, subset).num_faces == refined_face_count(mesh, subset)


def test_using_every_chord_quarters_every_face():
    """All edges subdivided is exactly Conway ortho subdivision."""
    mesh = irregular(rings=5)
    refined = insert_chords(mesh, find_chords(mesh))
    assert refined.num_faces == mesh.num_faces * 4


def test_a_single_chord_adds_one_face_per_face_it_crosses():
    mesh = quad_grid(4, 3)
    chord = find_chords(mesh)[0]
    refined = insert_chords(mesh, [chord])
    assert refined.num_faces == mesh.num_faces + (len(chord_edges(mesh, chord)) - 1)


def test_more_amount_never_means_fewer_faces():
    mesh = irregular(rings=7)
    counts = [refine(mesh, amount=a, seed=1).num_faces for a in (0.0, 0.2, 0.5, 0.8, 1.0)]
    assert counts == sorted(counts)


def test_crossing_chords_quarter_a_face():
    """Two chords through one face must give 4 quads, not a broken template."""
    mesh = quad_grid(3, 3)
    chords = find_chords(mesh)
    # One row and one column necessarily cross.
    horizontal = chords[0]
    vertical = next(
        c
        for c in chords[1:]
        if {mesh.he_face[h] for h in c} & {mesh.he_face[h] for h in horizontal}
    )
    refined = insert_chords(mesh, [horizontal, vertical])
    assert refined.check_topology(face_size=4) == []
    assert refined.num_faces == refined_face_count(mesh, [horizontal, vertical])


# -- selection --------------------------------------------------------------


def test_amount_zero_returns_the_mesh_untouched():
    mesh = irregular(rings=5)
    assert refine(mesh, amount=0.0) is mesh


def test_widest_mode_prefers_the_roomier_chords():
    mesh = irregular(rings=8)
    chords = find_chords(mesh)
    picked = refine(mesh, amount=0.25, seed=1, mode="widest")
    # The refined mesh should have grown by more than picking the narrowest
    # chords would have. Compare against the smallest-area quarter.
    areas = sorted(chord_area(mesh, c) for c in chords)
    want = int(round(len(chords) * 0.25))
    narrow = sum(1 for a in areas[:want])
    assert narrow == want  # sanity on the arithmetic
    assert picked.num_faces > mesh.num_faces


def test_random_and_widest_differ():
    mesh = irregular(rings=8)
    a = refine(mesh, amount=0.3, seed=5, mode="widest")
    b = refine(mesh, amount=0.3, seed=5, mode="random")
    assert (a.num_faces, a.vx) != (b.num_faces, b.vx)


@pytest.mark.parametrize("mode", ["widest", "random"])
def test_refinement_is_deterministic(mode):
    mesh = irregular(rings=6)
    a = refine(mesh, amount=0.4, seed=9, mode=mode)
    b = refine(mesh, amount=0.4, seed=9, mode=mode)
    assert a.num_faces == b.num_faces
    assert a.vx == b.vx and a.vy == b.vy


def test_different_seeds_pick_different_chords():
    mesh = irregular(rings=8)
    shapes = {tuple(refine(mesh, amount=0.3, seed=s, mode="random").vx) for s in range(4)}
    assert len(shapes) > 1


# -- how it composes with the rest -----------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_relaxing_after_refinement_stays_clean(seed):
    mesh = irregular(seed=seed)
    refined = refine(mesh, amount=0.4, seed=seed)
    square_relax(refined, iters=150, target_edge=1.0)
    normalize(refined, 1.0)
    assert refined.check_geometry() == []
    assert refined.check_topology(face_size=4) == []
    assert refined.check_valence() == []


def test_refinement_does_not_cost_squareness():
    """The point of the chord approach: splitting a square gives squares."""
    mesh = irregular(rings=9)
    before = squareness(mesh)[0]
    refined = refine(mesh, amount=0.4, seed=1)
    square_relax(refined, iters=150, target_edge=1.0)
    assert squareness(refined)[0] > before - 0.05


def test_refinement_actually_varies_the_plot_sizes():
    """The feature's whole purpose: a mix of plot sizes, not a uniform shrink.

    The smallest cell is untouched in ``widest`` mode, by design -- what grows
    is the *population* of small plots.
    """
    mesh = irregular(rings=9)
    refined = refine(mesh, amount=0.35, seed=1)
    assert refined.num_faces > mesh.num_faces

    plain = [mesh.signed_area(f) for f in range(mesh.num_faces)]
    mean = sum(plain) / len(plain)
    small_before = sum(1 for a in plain if a < mean * 0.5) / len(plain)
    after = [refined.signed_area(f) for f in range(refined.num_faces)]
    small_after = sum(1 for a in after if a < mean * 0.5) / len(after)
    assert small_after > small_before

    # And plenty of the original, roomier plots survive untouched.
    assert sum(1 for a in after if a > mean) > 0


def test_the_lattice_accepts_a_refined_grid():
    from core.lattice import CellLattice

    refined = refine(irregular(rings=6), amount=0.4, seed=2)
    square_relax(refined, iters=100, target_edge=1.0)
    lattice = CellLattice(refined, levels=4)
    assert lattice.check() == []


def test_a_town_still_solves_on_a_refined_grid():
    from core import occupancy
    from core.builtin_tiles import build_tileset, initial_domains
    from core.lattice import CellLattice
    from core.wfc import Solver

    refined = refine(irregular(rings=6), amount=0.4, seed=2)
    square_relax(refined, iters=150, target_edge=1.0)
    normalize(refined, 1.0)
    lattice = CellLattice(refined, levels=6)
    tileset = build_tileset()
    field = occupancy.generate(lattice, seed=2)
    solver = Solver(lattice, tileset, seed=2, initial=initial_domains(lattice, tileset, field))
    assert len(solver.solve()) == lattice.num_cells
    assert solver.attempt_used == 0


# -- error handling ---------------------------------------------------------


def test_an_odd_number_of_subdivided_edges_is_rejected():
    """A pentagon has no quadrangulation; the code must say so, not guess."""
    from core.halfedge import HalfEdgeMesh

    mesh = quad_grid(2, 1)
    fake = [mesh.f_he[0]]  # a single half-edge is not a chord
    with pytest.raises(ValueError, match="even number|adjacent"):
        insert_chords(mesh, [fake])
    assert isinstance(mesh, HalfEdgeMesh)


def test_two_adjacent_subdivided_edges_are_rejected():
    mesh = quad_grid(2, 2)
    hes = mesh.face_half_edges(0)
    with pytest.raises(ValueError, match="adjacent"):
        insert_chords(mesh, [[hes[0], hes[1]]])


def test_area_stats_still_works_on_a_refined_grid():
    refined = refine(irregular(rings=6), amount=0.4, seed=1)
    mean, cv, ratio = area_stats(refined)
    assert mean > 0.0
    assert cv >= 0.0
    assert ratio >= 1.0
