import pytest

from core.halfedge import (
    BOUNDARY,
    HalfEdgeMesh,
    NonManifoldError,
    quad_grid,
)


def single_quad() -> HalfEdgeMesh:
    m = HalfEdgeMesh()
    a = m.add_vertex(0.0, 0.0)
    b = m.add_vertex(1.0, 0.0)
    c = m.add_vertex(1.0, 1.0)
    d = m.add_vertex(0.0, 1.0)
    m.add_face([a, b, c, d])
    return m.finalize()


# -- construction -----------------------------------------------------------


def test_single_quad_counts():
    m = single_quad()
    assert m.num_vertices == 4
    assert m.num_faces == 1
    # 4 interior half-edges + 4 boundary half-edges
    assert m.num_half_edges == 8
    assert m.num_edges == 4


def test_finalize_is_idempotent():
    m = single_quad()
    n = m.num_half_edges
    m.finalize()
    assert m.num_half_edges == n


def test_cannot_add_face_after_finalize():
    m = single_quad()
    with pytest.raises(RuntimeError):
        m.add_face([0, 1, 2])


def test_backwards_winding_is_rejected():
    """Two faces traversing a shared edge the same way means one is flipped."""
    m = HalfEdgeMesh()
    for x, y in [(0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (2, 1)]:
        m.add_vertex(x, y)
    m.add_face([0, 1, 2, 3])
    # Correct neighbour would be [1, 4, 5, 2]; this one reuses edge (1, 2).
    with pytest.raises(NonManifoldError):
        m.add_face([1, 2, 5, 4])


def test_face_repeating_a_vertex_is_rejected():
    m = HalfEdgeMesh()
    for x, y in [(0, 0), (1, 0), (1, 1)]:
        m.add_vertex(x, y)
    with pytest.raises(NonManifoldError):
        m.add_face([0, 1, 0])


# -- structure --------------------------------------------------------------


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 2), (3, 5), (6, 4)])
def test_grid_topology_is_clean(nx, ny):
    m = quad_grid(nx, ny)
    assert m.check_topology() == []


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 2), (3, 5), (6, 4)])
def test_grid_passes_every_check(nx, ny):
    m = quad_grid(nx, ny)
    assert m.check_all() == []


def test_twin_and_head_agree():
    m = quad_grid(3, 3)
    for h in range(m.num_half_edges):
        t = m.he_twin[h]
        assert m.he_origin[t] == m.head(h)
        assert m.he_origin[h] == m.head(t)


def test_face_vertices_are_ccw():
    m = quad_grid(3, 3)
    for f in range(m.num_faces):
        assert m.signed_area(f) > 0.0


def test_circulation_covers_every_incident_edge():
    m = quad_grid(3, 3)
    for v in range(m.num_vertices):
        spokes = list(m.circulate_vertex(v))
        assert len(spokes) == m.valence(v)
        assert all(m.he_origin[h] == v for h in spokes)
        # Every neighbour reached exactly once.
        heads = [m.head(h) for h in spokes]
        assert len(set(heads)) == len(heads)


# -- boundary ---------------------------------------------------------------


def test_single_quad_boundary_loop():
    m = single_quad()
    loops = m.boundary_loops()
    assert len(loops) == 1
    assert sorted(loops[0]) == [0, 1, 2, 3]


def test_grid_boundary_length():
    nx, ny = 4, 3
    m = quad_grid(nx, ny)
    loops = m.boundary_loops()
    assert len(loops) == 1
    assert len(loops[0]) == 2 * (nx + ny)


def test_boundary_loop_length_is_always_even():
    """B = 4F - 2*E_interior, so a quad mesh cannot have an odd boundary."""
    for nx in range(1, 5):
        for ny in range(1, 5):
            m = quad_grid(nx, ny)
            for loop in m.boundary_loops():
                assert len(loop) % 2 == 0


def test_boundary_walk_goes_the_other_way_round():
    """The boundary loop is clockwise, since the interior lies to its left."""
    m = quad_grid(2, 2)
    loop = m.boundary_loops()[0]
    area = 0.0
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        area += m.vx[a] * m.vy[b] - m.vx[b] * m.vy[a]
    assert area < 0.0


def test_interior_and_boundary_partition_the_vertices():
    m = quad_grid(4, 4)
    interior = set(m.interior_vertices())
    boundary = set(m.boundary_vertices())
    assert interior & boundary == set()
    assert interior | boundary == set(range(m.num_vertices))


def test_boundary_vertex_flag_matches_loops():
    m = quad_grid(3, 4)
    boundary = set(m.boundary_vertices())
    for v in range(m.num_vertices):
        assert m.is_boundary_vertex(v) == (v in boundary)


def test_boundary_half_edges_carry_the_boundary_face():
    m = quad_grid(2, 2)
    count = sum(1 for h in range(m.num_half_edges) if m.he_face[h] == BOUNDARY)
    assert count == len(m.boundary_loops()[0])


# -- valence and the index identity ----------------------------------------


def test_grid_valences():
    m = quad_grid(4, 4)
    assert all(m.valence(v) == 4 for v in m.interior_vertices())
    corners = [v for v in m.boundary_vertices() if m.valence(v) == 2]
    assert len(corners) == 4


def test_face_count_is_valence_minus_one_on_the_boundary():
    m = quad_grid(3, 3)
    for v in m.boundary_vertices():
        assert m.face_count(v) == m.valence(v) - 1
    for v in m.interior_vertices():
        assert m.face_count(v) == m.valence(v)


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 2), (3, 5), (7, 2), (6, 6)])
def test_gauss_bonnet_index_is_four(nx, ny):
    """Holds for any quad-meshed disk, whatever the construction."""
    assert quad_grid(nx, ny).gauss_bonnet() == 4


def test_valence_histogram_counts_interior_only():
    m = quad_grid(4, 4)
    hist = m.valence_histogram()
    assert hist == {4: 9}


def test_check_valence_flags_an_out_of_range_interior_vertex():
    m = quad_grid(4, 4)
    assert m.check_valence() == []
    # Tighten the window so the regular valence-4 interior now violates it.
    problems = m.check_valence(min_valence=5, max_valence=5)
    assert len(problems) == 9


# -- geometry ---------------------------------------------------------------


def test_check_geometry_catches_an_inverted_face():
    m = quad_grid(2, 2)
    assert m.check_geometry() == []
    # Drag one corner across the quad to fold it.
    m.set_position(0, 5.0, 5.0)
    assert m.check_geometry() != []


def test_mean_edge_length_of_a_unit_grid():
    m = quad_grid(3, 3, spacing=2.0)
    assert m.mean_edge_length() == pytest.approx(2.0)


def test_face_centroid():
    m = single_quad()
    cx, cy = m.face_centroid(0)
    assert (cx, cy) == pytest.approx((0.5, 0.5))


def test_bounds():
    m = quad_grid(2, 3, spacing=1.5)
    assert m.bounds() == pytest.approx((0.0, 0.0, 3.0, 4.5))
