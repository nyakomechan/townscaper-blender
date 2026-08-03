import pytest

from core.frontgrow import generate
from core.halfedge import quad_grid
from core.lattice import (
    DIR_DOWN,
    DIR_UP,
    LATERAL_DIRS,
    NUM_DIRS,
    CellLattice,
    active_face_mask,
)

SEEDS = [0, 1, 4, 19]


def small() -> CellLattice:
    return CellLattice(generate(rings=4, seed=1), levels=3)


# -- construction -----------------------------------------------------------


def test_indexing_round_trips():
    lat = small()
    for face in range(lat.num_faces):
        for level in range(lat.levels):
            cell = lat.cell(face, level)
            assert lat.unpack(cell) == (face, level)
            assert lat.face_of(cell) == face
            assert lat.level_of(cell) == level


def test_cell_count():
    lat = small()
    assert lat.num_cells == lat.num_faces * lat.levels
    assert len(list(lat.cells())) == lat.num_cells


def test_column_is_one_face_all_the_way_up():
    lat = small()
    col = lat.column(3)
    assert len(col) == lat.levels
    assert all(lat.face_of(c) == 3 for c in col)
    assert [lat.level_of(c) for c in col] == list(range(lat.levels))


def test_rejects_a_non_quad_mesh():
    from core.halfedge import HalfEdgeMesh

    mesh = HalfEdgeMesh()
    for x, y in [(0, 0), (1, 0), (0, 1)]:
        mesh.add_vertex(x, y)
    mesh.add_face([0, 1, 2])
    mesh.finalize()
    with pytest.raises(ValueError, match="not a quad"):
        CellLattice(mesh)


def test_rejects_zero_levels():
    with pytest.raises(ValueError):
        CellLattice(generate(rings=2, seed=0), levels=0)


def test_rejects_an_unfinalized_mesh():
    from core.halfedge import HalfEdgeMesh

    mesh = HalfEdgeMesh()
    for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        mesh.add_vertex(x, y)
    mesh.add_face([0, 1, 2, 3])
    with pytest.raises(ValueError, match="finalized"):
        CellLattice(mesh)


# -- adjacency --------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_adjacency_is_symmetric(seed):
    lat = CellLattice(generate(rings=4, seed=seed), levels=3)
    assert lat.check() == []


@pytest.mark.parametrize("seed", SEEDS)
def test_every_lateral_link_comes_back(seed):
    """(f, d) -> (g, d') must imply (g, d') -> (f, d), or sockets mismatch silently."""
    lat = CellLattice(generate(rings=4, seed=seed), levels=2)
    for cell in lat.cells():
        for d in LATERAL_DIRS:
            link = lat.neighbor(cell, d)
            if link is None:
                continue
            other, back = link
            assert lat.neighbor(other, back) == (cell, d)


def test_back_direction_is_not_simply_opposite():
    """The whole reason modules carry a rotation: (d + 2) % 4 does not hold here."""
    lat = CellLattice(generate(rings=5, seed=2), levels=1)
    surprising = 0
    for cell in lat.cells():
        for d in LATERAL_DIRS:
            link = lat.neighbor(cell, d)
            if link is not None and link[1] != (d + 2) % 4:
                surprising += 1
    assert surprising > 0


def test_vertical_links():
    lat = small()
    cell = lat.cell(0, 1)
    assert lat.neighbor(cell, DIR_UP) == (lat.cell(0, 2), DIR_DOWN)
    assert lat.neighbor(cell, DIR_DOWN) == (lat.cell(0, 0), DIR_UP)


def test_vertical_links_stop_at_the_lattice_edge():
    lat = small()
    assert lat.neighbor(lat.cell(0, 0), DIR_DOWN) is None
    assert lat.neighbor(lat.cell(0, lat.levels - 1), DIR_UP) is None


def test_bad_direction_is_rejected():
    with pytest.raises(ValueError):
        small().neighbor(0, 9)


def test_neighbor_table_matches_the_direct_query():
    lat = small()
    table = lat.build_neighbor_table()
    assert len(table) == lat.num_cells * NUM_DIRS
    for cell in lat.cells():
        for d in range(NUM_DIRS):
            assert table[cell * NUM_DIRS + d] == lat.neighbor(cell, d)


def test_boundary_faces_are_the_ones_missing_a_neighbour():
    lat = small()
    boundary = set(lat.boundary_faces())
    for f in range(lat.num_faces):
        assert lat.is_boundary_face(f) == (f in boundary)
    assert 0 < len(boundary) < lat.num_faces


# -- the deterministic rotation frame --------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_local_edge_zero_is_deterministic(seed):
    """Without a pinned edge 0 the rotation frame reshuffles and seeds stop reproducing."""
    a = CellLattice(generate(rings=4, seed=seed), levels=2)
    b = CellLattice(generate(rings=4, seed=seed), levels=2)
    assert a.face_corners == b.face_corners
    assert a.face_half_edges == b.face_half_edges
    assert a.lateral == b.lateral


def test_local_edge_zero_starts_at_the_lowest_vertex():
    lat = small()
    for f in range(lat.num_faces):
        corners = lat.face_corners[f]
        assert corners[0] == min(corners)


def test_face_corners_keep_the_faces_winding():
    lat = CellLattice(quad_grid(3, 3), levels=1)
    for f in range(lat.num_faces):
        vs = lat.face_corners[f]
        area = 0.0
        for i in range(4):
            a, b = vs[i], vs[(i + 1) % 4]
            area += lat.mesh.vx[a] * lat.mesh.vy[b] - lat.mesh.vx[b] * lat.mesh.vy[a]
        assert area > 0.0


# -- geometry ---------------------------------------------------------------


def test_corner_positions_are_bottom_then_top():
    lat = CellLattice(quad_grid(2, 2), levels=3, level_height=2.0)
    corners = lat.corner_positions(lat.cell(0, 1))
    assert len(corners) == 8
    assert all(p[2] == pytest.approx(2.0) for p in corners[:4])
    assert all(p[2] == pytest.approx(4.0) for p in corners[4:])
    # The top face sits directly over the bottom one.
    for low, high in zip(corners[:4], corners[4:]):
        assert (low[0], low[1]) == pytest.approx((high[0], high[1]))


def test_storey_height_does_not_vary_with_cell_size():
    """Scaling Z by cell size would drift floors out of alignment between columns."""
    lat = CellLattice(generate(rings=5, seed=3), levels=4, level_height=1.5)
    seen = set()
    for cell in lat.cells():
        corners = lat.corner_positions(cell)
        seen.add(round(corners[4][2] - corners[0][2], 9))
    assert seen == {1.5}


def test_neighbouring_cells_share_their_wall_corners():
    """Both sides must build the shared face from the same points or seams open up."""
    lat = CellLattice(generate(rings=4, seed=1), levels=2)
    for cell in lat.cells():
        for d in LATERAL_DIRS:
            link = lat.neighbor(cell, d)
            if link is None:
                continue
            other, back = link
            mine = lat.corner_positions(cell)
            theirs = lat.corner_positions(other)
            edge_mine = {mine[d], mine[(d + 1) % 4]}
            edge_theirs = {theirs[back], theirs[(back + 1) % 4]}
            assert edge_mine == edge_theirs


# -- face masks -------------------------------------------------------------


def test_active_face_mask_defaults_to_everything():
    lat = small()
    assert active_face_mask(lat, None) == [True] * lat.num_faces


def test_active_face_mask_selects_the_given_faces():
    lat = small()
    mask = active_face_mask(lat, [0, 2])
    assert mask[0] and mask[2]
    assert not mask[1]
    assert sum(mask) == 2
