"""The massing preview of a painted occupancy field."""

from core.halfedge import quad_grid
from core.occupancy_preview import AUTO, EMPTY_LIFT, MAT_EMPTY, MAT_SOLID, preview_arrays

SIZE = 4
#: quad_grid numbers its vertices ``i * (ny + 1) + j``.
STRIDE = SIZE + 1


def grid():
    mesh = quad_grid(SIZE, SIZE)
    positions = [(mesh.vx[v], mesh.vy[v]) for v in range(mesh.num_vertices)]
    faces = [mesh.face_vertices(f) for f in range(mesh.num_faces)]
    return mesh, positions, faces


def at(i, j):
    return i * STRIDE + j


def blank(mesh):
    return [AUTO] * mesh.num_vertices


def normal(points):
    """Newell's normal, which needs no assumption that the face is planar."""
    nx = ny = nz = 0.0
    for k, (x0, y0, z0) in enumerate(points):
        x1, y1, z1 = points[(k + 1) % len(points)]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    return (nx, ny, nz)


def faces_of(arrays):
    return [[arrays.vertex(v) for v in arrays.face(f)] for f in range(arrays.num_faces)]


# -- nothing to draw ---------------------------------------------------------


def test_an_unpainted_grid_draws_nothing():
    mesh, positions, faces = grid()
    arrays = preview_arrays(positions, faces, blank(mesh))
    assert arrays.is_empty
    assert arrays.check() == []


def test_the_preview_ignores_the_generator_entirely():
    """Auto vertices are the generator's business, and drawing them would make
    the preview a lie about what has been decided."""
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 2
    arrays = preview_arrays(positions, faces, heights)
    assert arrays.num_faces == 16


# -- one vertex --------------------------------------------------------------


def test_one_painted_vertex_becomes_a_quarter_of_each_cell_around_it():
    """The shape the whole vertex-based model exists for: a diamond straddling
    the vertex, not a block sitting on a cell."""
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 3
    arrays = preview_arrays(positions, faces, heights, level_height=1.0)

    assert arrays.check() == []
    # Four cells around the vertex, each contributing a cap, a floor and the
    # two walls that separate it from its neighbours inside that cell.
    assert arrays.num_faces == 4 * 4

    zs = [arrays.vertex(v)[2] for v in range(arrays.num_vertices)]
    assert min(zs) == 0.0
    assert max(zs) == 3.0
    # It reaches half a cell in each direction and no further.
    xs = [arrays.vertex(v)[0] for v in range(arrays.num_vertices)]
    ys = [arrays.vertex(v)[1] for v in range(arrays.num_vertices)]
    assert (min(xs), max(xs)) == (1.5, 2.5)
    assert (min(ys), max(ys)) == (1.5, 2.5)


def test_storey_height_scales_the_massing():
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 3
    arrays = preview_arrays(positions, faces, heights, level_height=0.5)
    assert max(arrays.vertex(v)[2] for v in range(arrays.num_vertices)) == 1.5


def test_the_caps_face_up_and_the_floors_face_down():
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 2
    arrays = preview_arrays(positions, faces, heights)

    up = down = 0
    for points in faces_of(arrays):
        if len({round(p[2], 6) for p in points}) != 1:
            continue  # a wall
        if normal(points)[2] > 0:
            up += 1
        else:
            down += 1
    assert (up, down) == (4, 4)


def test_the_walls_face_away_from_the_vertex():
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 2
    arrays = preview_arrays(positions, faces, heights)

    here = positions[at(2, 2)]
    for points in faces_of(arrays):
        if len({round(p[2], 6) for p in points}) == 1:
            continue
        nx, ny, _ = normal(points)
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        assert nx * (cx - here[0]) + ny * (cy - here[1]) > 0


# -- neighbours --------------------------------------------------------------


def test_two_neighbours_at_the_same_height_drop_the_wall_between_them():
    """Otherwise a painted row reads as a line of separate towers rather than
    as the one building it will become."""
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 2
    heights[at(2, 3)] = 2
    arrays = preview_arrays(positions, faces, heights)
    # Two cells share that edge, and in each of them both quarters give up the
    # wall they would have put between themselves.
    assert arrays.num_faces == 32 - 4
    assert arrays.check() == []


def test_a_taller_neighbour_keeps_only_the_wall_above_the_shorter_one():
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 3
    heights[at(2, 3)] = 1
    arrays = preview_arrays(positions, faces, heights)

    spans = set()
    for points in faces_of(arrays):
        levels = {round(p[2], 6) for p in points}
        if len(levels) == 2:
            spans.add((min(levels), max(levels)))
    assert (1.0, 3.0) in spans, spans
    # and the short side never doubles back over the tall one
    assert (1.0, 1.0) not in spans


def test_no_two_faces_are_built_on_top_of_each_other():
    """Coincident faces would z-fight, and ``validate()`` would silently delete
    one of each pair on the way into Blender."""
    mesh, positions, faces = grid()
    heights = blank(mesh)
    for j in range(1, SIZE):
        heights[at(2, j)] = j
        heights[at(3, j)] = 2
    arrays = preview_arrays(positions, faces, heights)

    seen = set()
    for points in faces_of(arrays):
        key = frozenset(tuple(round(c, 6) for c in p) for p in points)
        assert key not in seen
        seen.add(key)
    assert arrays.check() == []


# -- explicitly empty --------------------------------------------------------


def test_an_emptied_vertex_is_drawn_flat_and_in_its_own_material():
    """Empty is a decision; drawing nothing would make it look like a vertex
    nobody had touched."""
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 0
    arrays = preview_arrays(positions, faces, heights, level_height=2.0)

    assert arrays.num_faces == 4
    assert set(arrays.materials) == {MAT_EMPTY}
    zs = {round(arrays.vertex(v)[2], 6) for v in range(arrays.num_vertices)}
    assert zs == {round(EMPTY_LIFT * 2.0, 6)}


def test_solid_and_empty_land_in_different_slots():
    mesh, positions, faces = grid()
    heights = blank(mesh)
    heights[at(2, 2)] = 2
    heights[at(1, 1)] = 0
    arrays = preview_arrays(positions, faces, heights)
    assert set(arrays.materials) == {MAT_SOLID, MAT_EMPTY}
