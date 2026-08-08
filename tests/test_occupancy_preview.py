"""The massing preview of a painted occupancy field, and what it is clickable for."""

import collections

from core.halfedge import quad_grid
from core.occupancy_preview import (
    AUTO,
    EMPTY_LIFT,
    MAT_EMPTY,
    MAT_SOLID,
    NONE,
    preview_arrays,
)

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


def faces_of(preview):
    arrays = preview.arrays
    return [
        [arrays.vertex(v) for v in arrays.face(f)] for f in range(arrays.num_faces)
    ]


def neighbours(faces):
    """Which grid vertices share an edge, which is what a wall can face."""
    out = collections.defaultdict(set)
    for face in faces:
        for k, v in enumerate(face):
            out[v].add(face[(k + 1) % len(face)])
            out[face[(k + 1) % len(face)]].add(v)
    return out


def solid(columns, vertex, level):
    return vertex >= 0 and level >= 0 and max(0, columns[vertex]) >> level & 1


# -- nothing to draw ---------------------------------------------------------


def test_an_unpainted_grid_draws_nothing():
    mesh, positions, faces = grid()
    preview = preview_arrays(positions, faces, blank(mesh))
    assert preview.arrays.is_empty
    assert preview.check() == []


def test_the_preview_ignores_the_generator_entirely():
    """Auto vertices are the generator's business, and drawing them would make
    the preview a lie about what has been decided."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b1
    preview = preview_arrays(positions, faces, columns)
    # Four cells round the vertex, each with a cap above, a cap below and the
    # two walls that separate it from its neighbours inside that cell.
    assert preview.arrays.num_faces == 4 * 4


# -- one vertex --------------------------------------------------------------


def test_one_block_becomes_a_quarter_of_each_cell_around_it():
    """The shape the whole vertex-based model exists for: a diamond straddling
    the vertex, not a block sitting on a cell."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b111
    preview = preview_arrays(positions, faces, columns, level_height=1.0)
    arrays = preview.arrays

    assert preview.check() == []
    zs = [arrays.vertex(v)[2] for v in range(arrays.num_vertices)]
    assert (min(zs), max(zs)) == (0.0, 3.0)
    xs = [arrays.vertex(v)[0] for v in range(arrays.num_vertices)]
    ys = [arrays.vertex(v)[1] for v in range(arrays.num_vertices)]
    assert (min(xs), max(xs)) == (1.5, 2.5)
    assert (min(ys), max(ys)) == (1.5, 2.5)


def test_every_storey_is_drawn_separately():
    """A merged wall would be cheaper and would stop a click naming one block."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b111
    preview = preview_arrays(positions, faces, columns)
    # Per cell: two walls on every storey, one cap on top and one underneath.
    assert preview.arrays.num_faces == 4 * (3 * 2 + 2)


def test_storey_height_scales_the_massing():
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b111
    preview = preview_arrays(positions, faces, columns, level_height=0.5)
    arrays = preview.arrays
    assert max(arrays.vertex(v)[2] for v in range(arrays.num_vertices)) == 1.5


def test_the_caps_face_up_and_the_floors_face_down():
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b11
    preview = preview_arrays(positions, faces, columns)

    up = down = 0
    for points in faces_of(preview):
        if len({round(p[2], 6) for p in points}) != 1:
            continue  # a wall
        if normal(points)[2] > 0:
            up += 1
        else:
            down += 1
    assert (up, down) == (4, 4)


def test_the_walls_face_away_from_the_vertex():
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b11
    preview = preview_arrays(positions, faces, columns)

    here = positions[at(2, 2)]
    for points in faces_of(preview):
        if len({round(p[2], 6) for p in points}) == 1:
            continue
        nx, ny, _ = normal(points)
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        assert nx * (cx - here[0]) + ny * (cy - here[1]) > 0


# -- columns with holes ------------------------------------------------------


def test_a_hole_in_a_column_gets_a_floor_and_a_ceiling():
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b101  # level 0, a gap, level 2
    preview = preview_arrays(positions, faces, columns, level_height=1.0)

    horizontal = collections.Counter()
    for points in faces_of(preview):
        levels = {round(p[2], 6) for p in points}
        if len(levels) == 1:
            horizontal[(levels.pop(), normal(points)[2] > 0)] += 1
    # The gap is closed from below at z=1 and from above at z=2, four quarters
    # each, and the column still has its ground floor and its roof.
    assert horizontal[(1.0, True)] == 4
    assert horizontal[(2.0, False)] == 4
    assert horizontal[(0.0, False)] == 4
    assert horizontal[(3.0, True)] == 4


def test_two_holes_in_one_column_are_both_drawn():
    """Three blocks with two gaps between them has more surface than three
    stacked, and the difference is the four floors and four ceilings a gap
    needs."""
    mesh, positions, faces = grid()
    gapped = preview_arrays(positions, faces, _with(blank(mesh), at(2, 2), 0b10101))
    stacked = preview_arrays(positions, faces, _with(blank(mesh), at(2, 2), 0b00111))
    assert gapped.arrays.num_faces == stacked.arrays.num_faces + 4 * 4


def _with(columns, vertex, mask):
    columns[vertex] = mask
    return columns


# -- what a click means ------------------------------------------------------


def test_every_face_names_a_block_that_is_there_and_a_cell_that_is_not():
    """The invariant the whole Block brush rests on.

    A face is drawn exactly where a filled block meets an empty cell, so its
    owner must be solid and its target must not be.  If either were ever wrong,
    a click would build or delete somewhere the user was not pointing.
    """
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b1011
    columns[at(2, 3)] = 0b0110
    columns[at(1, 2)] = 0b0001
    preview = preview_arrays(positions, faces, columns)
    assert preview.check() == []

    adjacency = neighbours(faces)
    for index in range(preview.arrays.num_faces):
        owner = (preview.owner_vertex[index], preview.owner_level[index])
        target = (preview.target_vertex[index], preview.target_level[index])
        if owner[0] == NONE:
            continue  # the marker for a vertex explicitly emptied
        assert solid(columns, *owner), (index, owner)
        if target[0] == NONE:
            continue  # the underside of a ground-floor block
        assert not solid(columns, *target), (index, target)
        if target[0] == owner[0]:
            assert abs(target[1] - owner[1]) == 1  # a cap
        else:
            assert target[0] in adjacency[owner[0]]  # a wall
            assert target[1] == owner[1]


def test_every_empty_neighbour_of_a_block_is_reachable():
    """The other half: not just that faces name real cells, but that no cell you
    ought to be able to click on is hidden."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b101
    preview = preview_arrays(positions, faces, columns)

    offered = {
        (preview.target_vertex[i], preview.target_level[i])
        for i in range(preview.arrays.num_faces)
    }
    adjacency = neighbours(faces)
    for level in (0, 2):
        assert (at(2, 2), level + 1) in offered or level == 0
        for other in adjacency[at(2, 2)]:
            assert (other, level) in offered
    assert (at(2, 2), 1) in offered  # the gap itself


def test_the_ground_floor_underside_names_nothing_to_fill():
    """There is no level below zero, and offering one would let a click write a
    block the field cannot hold."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b1
    preview = preview_arrays(positions, faces, columns)
    for index in range(preview.arrays.num_faces):
        assert preview.target_level[index] >= 0 or preview.target_vertex[index] == NONE


# -- explicitly empty --------------------------------------------------------


def test_an_emptied_vertex_is_drawn_flat_and_in_its_own_material():
    """Empty is a decision; drawing nothing would make it look like a vertex
    nobody had touched."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0
    preview = preview_arrays(positions, faces, columns, level_height=2.0)
    arrays = preview.arrays

    assert arrays.num_faces == 4
    assert set(arrays.materials) == {MAT_EMPTY}
    zs = {round(arrays.vertex(v)[2], 6) for v in range(arrays.num_vertices)}
    assert zs == {round(EMPTY_LIFT * 2.0, 6)}
    # Clicking it puts a building back on the ground.
    assert set(zip(preview.target_vertex, preview.target_level)) == {(at(2, 2), 0)}


def test_solid_and_empty_land_in_different_slots():
    mesh, positions, faces = grid()
    columns = blank(mesh)
    columns[at(2, 2)] = 0b11
    columns[at(1, 1)] = 0
    preview = preview_arrays(positions, faces, columns)
    assert set(preview.arrays.materials) == {MAT_SOLID, MAT_EMPTY}


def test_no_two_faces_are_built_on_top_of_each_other():
    """Coincident faces would z-fight, and ``validate()`` would silently delete
    one of each pair on the way into Blender -- taking its click target with it."""
    mesh, positions, faces = grid()
    columns = blank(mesh)
    for j in range(1, SIZE):
        columns[at(2, j)] = (1 << j) - 1
        columns[at(3, j)] = 0b1011
    preview = preview_arrays(positions, faces, columns)

    seen = set()
    for points in faces_of(preview):
        key = frozenset(tuple(round(c, 6) for c in p) for p in points)
        assert key not in seen
        seen.add(key)
    assert preview.check() == []
