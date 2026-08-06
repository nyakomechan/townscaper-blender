import collections

import pytest

from core import occupancy
from core.builtin_tiles import CORNERS as CUBE_CORNERS
from core.builtin_tiles import build_tileset, initial_domains
from core.deform import (
    MeshArrays,
    assemble,
    grid_mesh_arrays,
    rotate_uv,
    trilinear,
)
from core.frontgrow import generate
from core.halfedge import quad_grid
from core.lattice import LATERAL_DIRS, CellLattice
from core.relax import relax
from core.wfc import Solver

UNIT_PRISM = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 1.0, 1.0),
]


def solved(seed=1, rings=6, levels=6):
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    lat = CellLattice(mesh, levels=levels)
    ts = build_tileset()
    field = occupancy.generate(lat, seed=seed)
    result = Solver(lat, ts, seed=seed, initial=initial_domains(lat, ts, field)).solve()
    return lat, ts, result


# -- rotation ---------------------------------------------------------------


def test_rotation_zero_is_identity():
    assert rotate_uv(0.3, 0.7, 0) == (0.3, 0.7)


@pytest.mark.parametrize("r", [0, 1, 2, 3])
def test_four_quarter_turns_return_home(r):
    u, v = 0.3, 0.7
    for _ in range(4):
        u, v = rotate_uv(u, v, 1)
    assert (u, v) == pytest.approx((0.3, 0.7))


def test_rotation_wraps_past_three():
    assert rotate_uv(0.3, 0.7, 5) == rotate_uv(0.3, 0.7, 1)


@pytest.mark.parametrize("side", [0, 1, 2, 3])
@pytest.mark.parametrize("r", [0, 1, 2, 3])
def test_rotation_moves_side_k_to_side_k_plus_r(side, r):
    """The convention modules rely on; getting it wrong rotates every wall."""
    ax, ay = CUBE_CORNERS[side]
    bx, by = CUBE_CORNERS[(side + 1) % 4]
    mid = rotate_uv((ax + bx) * 0.5, (ay + by) * 0.5, r)

    target = (side + r) % 4
    cx, cy = CUBE_CORNERS[target]
    dx, dy = CUBE_CORNERS[(target + 1) % 4]
    assert mid == pytest.approx(((cx + dx) * 0.5, (cy + dy) * 0.5))


def test_rotation_keeps_the_centre_still():
    for r in range(4):
        assert rotate_uv(0.5, 0.5, r) == pytest.approx((0.5, 0.5))


# -- trilinear mapping ------------------------------------------------------


@pytest.mark.parametrize("index", range(8))
def test_cube_corners_land_on_prism_corners(index):
    u, v = CUBE_CORNERS[index % 4]
    w = 0.0 if index < 4 else 1.0
    assert trilinear(UNIT_PRISM, u, v, w) == pytest.approx(UNIT_PRISM[index])


def test_unit_prism_is_the_identity_map():
    for u, v, w in [(0.3, 0.7, 0.2), (0.0, 0.5, 1.0), (0.9, 0.1, 0.45)]:
        assert trilinear(UNIT_PRISM, u, v, w) == pytest.approx((u, v, w))


def test_centre_maps_to_the_prism_centroid():
    prism = [
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 2.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 5.0), (2.0, 0.0, 5.0), (3.0, 2.0, 5.0), (0.0, 1.0, 5.0),
    ]
    x, y, z = trilinear(prism, 0.5, 0.5, 0.5)
    assert (x, y) == pytest.approx((1.25, 0.75))
    assert z == pytest.approx(2.5)


def test_z_comes_only_from_the_prism_height():
    """Scaling Z by cell size would drift storeys apart between columns."""
    wide = [
        (0.0, 0.0, 0.0), (9.0, 0.0, 0.0), (9.0, 9.0, 0.0), (0.0, 9.0, 0.0),
        (0.0, 0.0, 1.0), (9.0, 0.0, 1.0), (9.0, 9.0, 1.0), (0.0, 9.0, 1.0),
    ]
    assert trilinear(wide, 0.3, 0.6, 0.25)[2] == pytest.approx(0.25)
    assert trilinear(UNIT_PRISM, 0.3, 0.6, 0.25)[2] == pytest.approx(0.25)


# -- assembly ---------------------------------------------------------------


def test_assembled_arrays_are_well_formed():
    lat, ts, result = solved()
    assert assemble(lat, ts, result).check() == []


def test_assembly_produces_geometry():
    lat, ts, result = solved()
    arrays = assemble(lat, ts, result)
    assert arrays.num_vertices > 0
    assert arrays.num_faces > 0
    assert not arrays.is_empty


def test_every_face_is_at_least_a_triangle():
    lat, ts, result = solved()
    arrays = assemble(lat, ts, result)
    assert all(total >= 3 for total in arrays.loop_totals)


def test_welding_merges_coincident_vertices():
    lat, ts, result = solved()
    welded = assemble(lat, ts, result, weld=True)
    loose = assemble(lat, ts, result, weld=False)
    assert welded.num_vertices < loose.num_vertices
    assert welded.num_faces == loose.num_faces


def test_welding_does_not_move_anything():
    lat, ts, result = solved(seed=2, rings=4, levels=4)
    welded = assemble(lat, ts, result, weld=True)
    loose = assemble(lat, ts, result, weld=False)
    for face in range(welded.num_faces):
        a = [welded.vertex(i) for i in welded.face(face)]
        b = [loose.vertex(i) for i in loose.face(face)]
        assert a == pytest.approx(b)


def test_seams_between_neighbouring_cells_weld_exactly():
    """Both cells parametrise the shared wall from the same four grid points."""
    mesh = generate(rings=5, seed=3)
    relax(mesh)
    lat = CellLattice(mesh, levels=3)
    for cell in lat.cells():
        for d in LATERAL_DIRS:
            link = lat.neighbor(cell, d)
            if link is None:
                continue
            other, back = link
            mine = lat.corner_positions(cell)
            theirs = lat.corner_positions(other)
            # Walk the shared wall and check both sides agree pointwise.
            for t in (0.0, 0.25, 0.5, 1.0):
                for w in (0.0, 0.6, 1.0):
                    ua, va = _edge_point(d, t)
                    ub, vb = _edge_point(back, 1.0 - t)
                    assert trilinear(mine, ua, va, w) == pytest.approx(
                        trilinear(theirs, ub, vb, w)
                    )


def _edge_point(side: int, t: float):
    ax, ay = CUBE_CORNERS[side]
    bx, by = CUBE_CORNERS[(side + 1) % 4]
    return (ax + (bx - ax) * t, ay + (by - ay) * t)


# -- the terrain skirt, which only the coast needs ---------------------------


def _face_keys(arrays):
    return [tuple(sorted(arrays.face(i))) for i in range(arrays.num_faces)]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_two_faces_are_built_on_top_of_each_other(seed):
    """Coincident faces are geometry nobody can see and Blender will not keep.

    Its ``validate()`` deletes one of any such pair and leaves the other, so
    what reaches the viewport is neither what was built nor anything sensible:
    a one-sided wall buried in the terrain.  The skirt used to be emitted on
    all four sides of every ground cell, which put one on every interior grid
    edge, twice.
    """
    lat, ts, result = solved(seed=seed, rings=5, levels=4)
    counts = collections.Counter(_face_keys(assemble(lat, ts, result)))
    assert [k for k, c in counts.items() if c > 1] == []


def test_every_vertex_carries_a_face():
    """Dropping a face must not strand the vertices it brought with it."""
    lat, ts, result = solved(rings=5, levels=4)
    arrays = assemble(lat, ts, result)
    used = {i for f in range(arrays.num_faces) for i in arrays.face(f)}
    assert len(used) == arrays.num_vertices


def test_the_skirt_survives_exactly_on_the_coast():
    """One skirt per boundary edge of the grid, and none anywhere inside."""
    from core.builtin_tiles import GROUND_THICKNESS, MAT_GROUND

    lat, ts, result = solved(rings=5, levels=4)
    arrays = assemble(lat, ts, result)
    skirts = 0
    for index in range(arrays.num_faces):
        if arrays.materials[index] != MAT_GROUND:
            continue
        zs = {round(arrays.vertex(v)[2], 6) for v in arrays.face(index)}
        if zs == {0.0, round(GROUND_THICKNESS, 6)}:
            skirts += 1
    boundary = sum(
        1
        for face in range(lat.mesh.num_faces)
        for d in LATERAL_DIRS
        if lat.neighbor(lat.cell(face, 0), d) is None
    )
    assert skirts == boundary
    assert skirts > 0


def test_a_tile_without_rim_sides_is_drawn_whole():
    """The hand-authored path: no tags, nothing dropped, wherever it lands."""
    from core.sockets import AIR_H, AIR_V
    from core.tileset import Tile, TileMesh, Tileset

    box = TileMesh(
        verts=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        faces=((0, 1, 2, 3),),
        materials=(0,),
    )
    tile = Tile(name="plain", sides=(AIR_H,) * 4, up=AIR_V, down=AIR_V, mesh=box)
    tileset = Tileset([tile])
    mesh = quad_grid(3, 3)
    lat = CellLattice(mesh, levels=1)
    arrays = assemble(lat, tileset, [0] * lat.num_cells)
    assert arrays.num_faces == lat.num_cells


def test_materials_are_one_per_face():
    lat, ts, result = solved()
    arrays = assemble(lat, ts, result)
    assert len(arrays.materials) == arrays.num_faces
    assert set(arrays.materials) <= {0, 1, 2, 3, 4}


# -- arches and tunnels ------------------------------------------------------


def tunnelled(seed=1, rings=5, levels=5):
    """A town whose taller columns have been hollowed out from underneath."""
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    lat = CellLattice(mesh, levels=levels)
    ts = build_tileset()
    field = occupancy.generate(lat, seed=seed, density=0.6, mean_height=4.0)
    carved = 0
    for v in lat.mesh.interior_vertices():
        if field.column[v] < 0b1000:
            continue
        field.set_solid(v, 0, False)  # a passage at ground level
        if field.column[v] >= 0b10000:
            field.set_solid(v, 2, False)  # and a second hole further up
        carved += 1
    assert carved, "nothing was tall enough to carve; the fixture proves nothing"
    result = Solver(lat, ts, seed=seed, initial=initial_domains(lat, ts, field)).solve()
    return lat, ts, result


def _edge_uses(arrays):
    edges = collections.Counter()
    for index in range(arrays.num_faces):
        face = arrays.face(index)
        for k in range(len(face)):
            edges[tuple(sorted((face[k], face[(k + 1) % len(face)])))] += 1
    return edges


def test_a_tunnelled_town_is_still_closed():
    """The whole claim the soffit has to earn.

    An open edge means a hole you can see through, and the only ones a town is
    allowed are where a wall meets the terrain it stands on -- the same two
    heights as a town with no tunnels in it at all.  If the underside of an arch
    were missing, or drawn by the wrong cell, or wound the wrong way, its
    boundary would show up here at some height in between.
    """
    from core.builtin_tiles import GROUND_THICKNESS, MAT_SOFFIT

    lat, ts, result = tunnelled()
    arrays = assemble(lat, ts, result)
    assert MAT_SOFFIT in arrays.materials, "no arch was built; the test proves nothing"

    open_heights = {
        round(max(arrays.vertex(a)[2], arrays.vertex(b)[2]), 6)
        for (a, b), count in _edge_uses(arrays).items()
        if count == 1
    }
    assert open_heights == {0.0, round(GROUND_THICKNESS, 6)}


def test_a_tunnelled_town_has_no_coincident_faces():
    lat, ts, result = tunnelled()
    arrays = assemble(lat, ts, result)
    counts = collections.Counter(_face_keys(arrays))
    assert [k for k, c in counts.items() if c > 1] == []


def test_a_tunnelled_town_strands_no_vertices():
    lat, ts, result = tunnelled()
    arrays = assemble(lat, ts, result)
    used = {i for f in range(arrays.num_faces) for i in arrays.face(f)}
    assert len(used) == arrays.num_vertices


def test_the_soffit_appears_only_where_a_passage_was_asked_for():
    """A town built from the ground up must not grow undersides by accident --
    that would mean the new state was leaking into the ordinary case."""
    from core.builtin_tiles import MAT_SOFFIT

    plain = assemble(*solved(seed=1, rings=5, levels=5))
    holed = assemble(*tunnelled(seed=1, rings=5, levels=5))
    assert MAT_SOFFIT not in plain.materials
    assert holed.materials.count(MAT_SOFFIT) > 0


def test_geometry_stays_within_the_town_footprint():
    lat, ts, result = solved()
    arrays = assemble(lat, ts, result)
    minx, miny, maxx, maxy = lat.mesh.bounds()
    xs = arrays.coords[0::3]
    ys = arrays.coords[1::3]
    zs = arrays.coords[2::3]
    assert minx - 1e-6 <= min(xs) and max(xs) <= maxx + 1e-6
    assert miny - 1e-6 <= min(ys) and max(ys) <= maxy + 1e-6
    assert min(zs) >= -1e-6
    assert max(zs) <= lat.levels * lat.level_height + 1e-6


def test_assembly_is_deterministic():
    lat, ts, result = solved(seed=4)
    assert assemble(lat, ts, result).coords == assemble(lat, ts, result).coords


def test_a_subset_of_cells_can_be_assembled():
    lat, ts, result = solved()
    whole = assemble(lat, ts, result)
    part = assemble(lat, ts, result, cells=lat.column(0))
    assert part.num_faces < whole.num_faces
    assert part.check() == []


def test_result_of_the_wrong_length_is_rejected():
    lat, ts, _ = solved()
    with pytest.raises(ValueError, match="every cell"):
        assemble(lat, ts, [0, 1, 2])


def _air_module(tileset, ground):
    want = "ground" if ground else "body"
    for m in tileset.modules:
        tags = tileset.tiles[m.tile].tags
        if "air" in tags and want in tags:
            return m.index
    raise AssertionError("no %s air module" % want)


def test_an_all_air_town_assembles_to_nothing_above_the_ground():
    mesh = generate(rings=3, seed=1)
    relax(mesh)
    lat = CellLattice(mesh, levels=2)
    ts = build_tileset()
    arrays = assemble(lat, ts, [_air_module(ts, ground=False)] * lat.num_cells)
    assert arrays.is_empty
    assert arrays.check() == []


def test_an_empty_island_still_has_terrain():
    """Ground is not a building tile: an unbuilt island is still an island."""
    from core.builtin_tiles import MAT_GROUND

    mesh = generate(rings=3, seed=1)
    relax(mesh)
    lat = CellLattice(mesh, levels=2)
    ts = build_tileset()
    result = [_air_module(ts, ground=False)] * lat.num_cells
    for face in range(lat.num_faces):
        result[lat.cell(face, 0)] = _air_module(ts, ground=True)
    arrays = assemble(lat, ts, result)
    assert not arrays.is_empty
    assert set(arrays.materials) == {MAT_GROUND}
    assert arrays.check() == []


# -- the base grid preview --------------------------------------------------


def test_grid_arrays_mirror_the_base_mesh():
    lat = CellLattice(quad_grid(3, 3), levels=2)
    arrays = grid_mesh_arrays(lat)
    assert arrays.num_vertices == lat.mesh.num_vertices
    assert arrays.num_faces == lat.mesh.num_faces
    assert arrays.check() == []
    assert all(total == 4 for total in arrays.loop_totals)


def test_grid_arrays_sit_at_the_requested_level():
    lat = CellLattice(quad_grid(2, 2), levels=4, level_height=1.5)
    arrays = grid_mesh_arrays(lat, level=2)
    assert set(arrays.coords[2::3]) == {3.0}


def test_empty_arrays_report_themselves_empty():
    arrays = MeshArrays()
    assert arrays.is_empty
    assert arrays.check() == []
