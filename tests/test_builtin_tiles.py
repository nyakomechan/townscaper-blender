import collections

import pytest

from core import occupancy
from core.builtin_tiles import (
    CENTRE,
    CORNERS,
    EAVE,
    GROUND,
    GROUND_THICKNESS,
    MAT_GROUND,
    MAT_ROOF,
    MAT_WALL,
    MAT_WINDOW,
    MATERIAL_NAMES,
    MIDPOINTS,
    RIDGE,
    RIM,
    SKY,
    build_tileset,
    cell_mesh,
    has_step,
    has_wall,
    initial_domains,
    key_module_masks,
    key_tag,
    missing_keys,
)
from core.deform import assemble
from core.frontgrow import generate
from core.lattice import CellLattice
from core.occupancy import (
    CORNER_AIR,
    CORNER_BODY,
    CORNER_ROOF,
    all_keys,
    body_mask,
    format_states,
    mask_socket,
    pack_key,
    rotation_classes,
    side_socket,
    solid_mask,
    unpack_key,
)
from core.relax import relax
from core.sockets import FLIPPED, NORMAL, SYMMETRIC, h_compatible, mirror_h, v_compatible
from core.wfc import Solver

SEEDS = [1, 3, 7]
STATES = (CORNER_AIR, CORNER_ROOF, CORNER_BODY)


def lattice(rings=5, seed=3, levels=6):
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    return CellLattice(mesh, levels=levels)


def solved(rings=5, seed=3, levels=6, density=0.5, share=0.45):
    lat = lattice(rings=rings, seed=seed, levels=levels)
    tileset = build_tileset(window_share=share)
    field = occupancy.generate(lat, seed=seed, density=density, mean_height=3.0)
    solver = Solver(lat, tileset, seed=seed, initial=initial_domains(lat, tileset, field))
    return lat, tileset, field, solver.solve(), solver


# -- sockets ----------------------------------------------------------------


def test_air_against_air_is_the_reserved_air_socket():
    socket = side_socket(CORNER_AIR, CORNER_AIR)
    assert socket.base == 0 and socket.flip == SYMMETRIC
    assert socket == RIM


def test_a_side_socket_is_the_mirror_of_the_one_across_it():
    """The neighbour sees the same two vertices in the opposite order."""
    for a in STATES:
        for b in STATES:
            ours = side_socket(a, b)
            theirs = side_socket(b, a)
            assert h_compatible(ours, theirs)
            assert mirror_h(ours) == theirs


def test_matching_corner_states_give_a_symmetric_socket():
    for state in STATES:
        assert side_socket(state, state).flip == SYMMETRIC


def test_differing_corner_states_give_the_two_mirror_classes():
    assert side_socket(CORNER_AIR, CORNER_BODY).flip == NORMAL
    assert side_socket(CORNER_BODY, CORNER_AIR).flip == FLIPPED


def test_only_the_mirror_of_a_side_socket_may_meet_it():
    pairs = [(a, b) for a in STATES for b in STATES]
    for a, b in pairs:
        for c, d in pairs:
            expected = (c, d) == (b, a)
            assert h_compatible(side_socket(a, b), side_socket(c, d)) == expected


def test_the_ground_socket_is_distinct_from_every_mask():
    assert all(not v_compatible(GROUND, mask_socket(m)) for m in range(16))
    assert all(not v_compatible(mask_socket(m), GROUND) for m in range(16))


def test_sky_is_the_empty_mask():
    assert SKY == mask_socket(0)


# -- the tileset ------------------------------------------------------------


def test_every_structural_class_is_present_at_both_levels():
    tileset = build_tileset()
    lookup = key_module_masks(tileset)
    for key in all_keys():
        assert lookup.get((key, True)), "no ground tile for key %d" % key
        assert lookup.get((key, False)), "no body tile for key %d" % key


@pytest.mark.parametrize("share", [0.0, 0.45, 1.0])
def test_the_tileset_is_coherent(share):
    assert build_tileset(window_share=share).validate() == []


def test_tiles_are_authored_as_rotation_classes():
    """70 shapes, expanded by the tileset into the 256 orientations."""
    tileset = build_tileset()
    assert len(rotation_classes()) == 70
    assert len(tileset.tiles) < tileset.num_modules
    assert {m.rotation for m in tileset.modules} == {0, 1, 2, 3}


def test_every_key_and_level_is_covered():
    for share in (0.0, 0.45, 1.0):
        assert missing_keys(build_tileset(window_share=share)) == []


def test_the_tileset_stays_small_enough_to_solve_fast():
    """Adding the soffit state took this from 290 to 960, and it did not matter.

    The field pins nearly every cell before the solver starts, so the domains
    it actually searches are tiny whatever the module count is -- the measured
    solve is well under a tenth of a second either side of the change, against
    a fifth of a second to grow the grid.  The bound is here to catch an
    accidental multiplication of variants, not to defend the solver.
    """
    assert build_tileset().num_modules < 1200


def test_window_share_controls_how_many_variants_exist():
    assert build_tileset(window_share=0.0).num_modules < build_tileset(window_share=0.5).num_modules


def test_exactly_two_classes_draw_nothing():
    """Empty air, and the inside of a building -- and nothing else.

    A cell draws nothing when it has no wall, no roof and no step, which forces
    its corners to be uniformly empty or uniformly continuing upward.  Terrain
    is separate, so this only applies to the body variants.
    """
    tileset = build_tileset(window_share=0.0)
    empty = set()
    for tile in tileset.tiles:
        if tile.mesh is None or tile.mesh.is_empty:
            empty.add(tile.name)
    assert empty == {
        format_states((CORNER_AIR,) * 4),
        format_states((CORNER_BODY,) * 4),
    }


def test_geometry_stays_inside_the_unit_cube():
    for key in all_keys():
        for ground in (False, True):
            for window in (False, True):
                mesh = cell_mesh(unpack_key(key), ground=ground, window=window)
                for x, y, z in mesh.verts:
                    assert -1e-9 <= x <= 1.0 + 1e-9
                    assert -1e-9 <= y <= 1.0 + 1e-9
                    assert -1e-9 <= z <= RIDGE + 1e-9


def test_tile_faces_reference_real_vertices():
    for key in all_keys():
        mesh = cell_mesh(unpack_key(key), ground=True, window=True)
        for face in mesh.faces:
            assert len(face) >= 3
            assert all(0 <= i < len(mesh.verts) for i in face)


def test_material_slots_stay_within_the_named_ones():
    tileset = build_tileset()
    used = {slot for tile in tileset.tiles if tile.mesh for slot in tile.mesh.materials}
    assert used <= set(range(len(MATERIAL_NAMES)))


# -- the quarter-cell geometry ----------------------------------------------


def _xy(point):
    return (round(point[0], 6), round(point[1], 6))


def test_walls_only_ever_run_from_an_edge_midpoint_to_the_centre():
    """The claim the whole welding argument rests on."""
    allowed = {_xy(CENTRE)} | {_xy(p) for p in MIDPOINTS}
    for key in all_keys():
        mesh = cell_mesh(unpack_key(key), window=False)
        for index, face in enumerate(mesh.faces):
            if mesh.materials[index] != MAT_WALL:
                continue
            for i in face:
                assert _xy(mesh.verts[i]) in allowed, "key %d at %s" % (key, mesh.verts[i])


def test_a_cell_edge_is_only_ever_touched_at_a_corner_or_its_midpoint():
    for key in all_keys():
        mesh = cell_mesh(unpack_key(key), ground=False, window=True)
        for vert in mesh.verts:
            x, y, _ = vert
            on_edge = (
                abs(x) < 1e-9 or abs(x - 1.0) < 1e-9
                or abs(y) < 1e-9 or abs(y - 1.0) < 1e-9
            )
            if not on_edge:
                continue
            assert _xy(vert) in {_xy(p) for p in CORNERS} | {_xy(p) for p in MIDPOINTS}, (
                "key %d touches a cell edge at %s" % (key, (x, y))
            )


def test_upright_surfaces_stand_exactly_where_a_wall_or_a_step_belongs():
    for key in all_keys():
        states = unpack_key(key)
        mesh = cell_mesh(states, window=False)
        upright = sum(1 for m in mesh.materials if m == MAT_WALL)
        assert (upright > 0) == (has_wall(states) or has_step(states)), "key %d" % key


def test_a_step_only_appears_between_two_solid_corners_at_different_heights():
    assert has_step((CORNER_BODY, CORNER_ROOF, CORNER_ROOF, CORNER_ROOF))
    assert not has_step((CORNER_BODY, CORNER_BODY, CORNER_BODY, CORNER_BODY))
    assert not has_step((CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR))


def test_only_walls_take_windows_never_steps():
    """A step is the strip above eave height; a window there would be absurd."""
    states = (CORNER_BODY, CORNER_ROOF, CORNER_ROOF, CORNER_ROOF)
    assert has_step(states) and not has_wall(states)
    assert not any(m == MAT_WINDOW for m in cell_mesh(states, window=True).materials)


def test_roof_covers_exactly_the_corners_with_air_above():
    for key in all_keys():
        states = unpack_key(key)
        mesh = cell_mesh(states, window=False)
        roofs = sum(1 for m in mesh.materials if m == MAT_ROOF)
        assert roofs == 2 * sum(1 for s in states if s == CORNER_ROOF), "key %d" % key


def test_the_roof_ridge_sits_on_the_grid_corner():
    """Shared with every cell round that vertex, so the surface is continuous."""
    for key in all_keys():
        states = unpack_key(key)
        mesh = cell_mesh(states, window=False)
        peaks = {
            _xy(mesh.verts[i])
            for index, face in enumerate(mesh.faces)
            if mesh.materials[index] == MAT_ROOF
            for i in face
            if abs(mesh.verts[i][2] - RIDGE) < 1e-9
        }
        assert peaks == {_xy(CORNERS[d]) for d in range(4) if states[d] == CORNER_ROOF}


def test_a_roof_meets_an_edge_midpoint_at_eave_height():
    """Why roofs join across cells: the shared height is fixed, not negotiated."""
    mids = {_xy(p) for p in MIDPOINTS}
    for key in all_keys():
        mesh = cell_mesh(unpack_key(key), window=False)
        for index, face in enumerate(mesh.faces):
            if mesh.materials[index] != MAT_ROOF:
                continue
            for i in face:
                if _xy(mesh.verts[i]) in mids:
                    assert abs(mesh.verts[i][2] - EAVE) < 1e-9


def test_ground_tiles_carry_terrain_and_body_tiles_do_not():
    for key in all_keys():
        states = unpack_key(key)
        for ground in (False, True):
            mesh = cell_mesh(states, ground=ground)
            terrain = sum(1 for m in mesh.materials if m == MAT_GROUND)
            assert (terrain > 0) == ground, "key %d ground=%s" % (key, ground)


def test_a_windowed_wall_carries_glass():
    states = (CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR)
    assert not any(m == MAT_WINDOW for m in cell_mesh(states, window=False).materials)
    assert any(m == MAT_WINDOW for m in cell_mesh(states, window=True).materials)


def _outline(mesh):
    """Edges used once, as rounded coordinate pairs."""
    edges = collections.Counter()
    for face in mesh.faces:
        for k in range(len(face)):
            a, b = mesh.verts[face[k]], mesh.verts[face[(k + 1) % len(face)]]
            key = tuple(sorted(tuple(round(c, 6) for c in p) for p in (a, b)))
            edges[key] += 1
    return {e for e, c in edges.items() if c == 1}


def test_a_windowed_panel_keeps_the_same_outline_as_a_plain_one():
    """An inset ring, not a grid.

    A 3x3 grid would fix the opening's rim but split the panel's *outer* edges
    at the column breaks, so a windowed panel would stop meeting the plain one
    stacked above it or the one a neighbour chose instead.  Keeping the outline
    identical is what lets the variant stay a free choice.
    """
    for states in (
        (CORNER_BODY, CORNER_AIR, CORNER_AIR, CORNER_AIR),
        (CORNER_ROOF, CORNER_AIR, CORNER_BODY, CORNER_AIR),
        (CORNER_BODY, CORNER_BODY, CORNER_AIR, CORNER_AIR),
    ):
        assert _outline(cell_mesh(states, window=False)) == _outline(
            cell_mesh(states, window=True)
        ), states


# -- solving ----------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_town_always_solves(seed):
    _, _, _, result, solver = solved(seed=seed)
    assert solver.attempt_used == 0
    assert all(module >= 0 for module in result)


def test_the_field_decides_every_cell_structurally():
    lat, tileset, field, result, _ = solved()
    lookup = key_module_masks(tileset)
    for cell in lat.cells():
        face, level = lat.unpack(cell)
        want = lookup[(field.cell_key(face, level), level == 0)]
        assert want >> result[cell] & 1, "cell %d does not match the field" % cell


def test_the_solver_still_has_variants_to_choose():
    """Structure is pinned; what is left free is the window."""
    lat = lattice()
    tileset = build_tileset(window_share=0.5)
    domains = initial_domains(lat, tileset, occupancy.generate(lat, seed=3, density=0.5))
    assert max(bin(d).count("1") for d in domains) > 1


def test_no_domain_is_empty_whatever_the_field_says():
    for seed in SEEDS:
        for density in (0.0, 0.3, 1.0):
            lat = lattice(seed=seed)
            tileset = build_tileset()
            field = occupancy.generate(lat, seed=seed, density=density, mean_height=4.0)
            domains = initial_domains(lat, tileset, field)
            assert all(domains), "empty domain at seed %d density %.1f" % (seed, density)


def test_without_a_field_the_domains_stay_open():
    lat = lattice()
    tileset = build_tileset()
    assert max(bin(d).count("1") for d in initial_domains(lat, tileset, None)) > 10


def test_a_town_is_reproducible():
    assert solved(seed=5)[3] == solved(seed=5)[3]


@pytest.mark.parametrize("seed", SEEDS)
def test_ground_tiles_sit_only_at_level_zero(seed):
    lat, tileset, _, result, _ = solved(seed=seed)
    for face in range(lat.num_faces):
        tile = tileset.tiles[tileset.modules[result[lat.cell(face, 0)]].tile]
        assert "ground" in tile.tags
        for level in range(1, lat.levels):
            above = tileset.tiles[tileset.modules[result[lat.cell(face, level)]].tile]
            assert "body" in above.tags


@pytest.mark.parametrize("seed", SEEDS)
def test_stacked_cells_agree_on_their_solid_mask(seed):
    """Vertical sockets carry the mask, so a floating storey cannot join on."""
    lat, tileset, _, result, _ = solved(seed=seed)
    for cell in lat.cells():
        link = lat.neighbor(cell, 4)
        if link is None:
            continue
        assert v_compatible(
            tileset.modules[result[cell]].up, tileset.modules[result[link[0]]].down
        )


def test_density_shows_up_in_the_result():
    def built(density):
        lat, tileset, _, result, _ = solved(density=density)
        return sum(
            1
            for cell in lat.cells()
            if not tileset.tiles[tileset.modules[result[cell]].tile].is_air
        )

    assert built(0.1) < built(0.5) < built(0.9)


def test_a_town_actually_contains_buildings():
    lat, tileset, _, result, _ = solved()
    used = set(assemble(lat, tileset, result).materials)
    assert {MAT_WALL, MAT_ROOF, MAT_GROUND} <= used


@pytest.mark.parametrize("seed", SEEDS)
def test_the_building_surface_welds_shut(seed):
    """No free edges except where a wall meets the terrain it stands on.

    One anywhere else would mean two cells disagreed about a shared point,
    which is exactly the failure the geometry is designed to rule out.
    """
    lat, tileset, _, result, _ = solved(seed=seed, share=0.45)
    arrays = assemble(lat, tileset, result)
    edges = collections.Counter()
    for index in range(arrays.num_faces):
        if arrays.materials[index] == MAT_GROUND:
            continue
        face = arrays.face(index)
        for k in range(len(face)):
            a, b = face[k], face[(k + 1) % len(face)]
            edges[(min(a, b), max(a, b))] += 1
    for a, b in (e for e, c in edges.items() if c == 1):
        for v in (a, b):
            z = arrays.vertex(v)[2]
            assert abs(z - GROUND_THICKNESS) < 1e-6, "unwelded edge at z=%.4f" % z


def test_one_filled_vertex_is_enclosed_by_a_ring_of_wall():
    """The case the model exists for: one click, one small room.

    Every cell round the vertex contributes an L of wall, and the L's join into
    a closed loop.  Closed means every vertical wall edge is shared by two
    panels, so nothing is left dangling.
    """
    lat = lattice(rings=4, levels=4)
    tileset = build_tileset(window_share=0.0)
    mesh = lat.mesh
    vertex = next(v for v in mesh.interior_vertices() if mesh.valence(v) == 4)
    field = occupancy.single(lat, vertex, levels=1)
    result = Solver(lat, tileset, seed=1, initial=initial_domains(lat, tileset, field)).solve()
    arrays = assemble(lat, tileset, result)

    walls = [i for i in range(arrays.num_faces) if arrays.materials[i] == MAT_WALL]
    # Four cells round the vertex, two wall panels in each.
    assert len(walls) == 2 * len(mesh.vertex_faces(vertex))

    vertical = collections.Counter()
    for index in walls:
        face = arrays.face(index)
        for k in range(len(face)):
            a, b = face[k], face[(k + 1) % len(face)]
            pa, pb = arrays.vertex(a), arrays.vertex(b)
            if abs(pa[0] - pb[0]) < 1e-9 and abs(pa[1] - pb[1]) < 1e-9:
                vertical[(min(a, b), max(a, b))] += 1
    assert vertical, "no vertical wall edges at all"
    assert all(count == 2 for count in vertical.values()), "the wall loop is open"


def test_two_neighbouring_vertices_merge_into_one_building():
    lat = lattice(rings=4, levels=4)
    tileset = build_tileset(window_share=0.0)
    mesh = lat.mesh
    interior = set(mesh.interior_vertices())
    vertex = next(v for v in interior if mesh.valence(v) == 4)
    neighbour = next(
        mesh.head(h) for h in mesh.circulate_vertex(vertex) if mesh.head(h) in interior
    )

    def wall_count(vertices):
        field = occupancy.Occupancy(lat)
        for v in vertices:
            field.fill(v, 1)
        result = Solver(
            lat, tileset, seed=1, initial=initial_domains(lat, tileset, field)
        ).solve()
        arrays = assemble(lat, tileset, result)
        return sum(1 for i in range(arrays.num_faces) if arrays.materials[i] == MAT_WALL)

    one = wall_count([vertex])
    two = wall_count([vertex, neighbour])
    # Fused rooms share their boundary instead of each keeping a full ring, so
    # the wall count grows by less than doubling.
    assert one < two < 2 * one


# -- helpers ----------------------------------------------------------------


def test_solid_and_body_masks_agree_with_the_states():
    assert solid_mask((CORNER_AIR,) * 4) == 0
    assert solid_mask((CORNER_ROOF, CORNER_AIR, CORNER_BODY, CORNER_AIR)) == 0b0101
    assert body_mask((CORNER_ROOF, CORNER_AIR, CORNER_BODY, CORNER_AIR)) == 0b0100


def test_body_corners_are_a_subset_of_solid_ones():
    for key in all_keys():
        states = unpack_key(key)
        assert body_mask(states) & ~solid_mask(states) == 0


def test_key_tag_round_trips():
    assert key_tag(37) == "key37"
    assert int(key_tag(37)[3:]) == 37


def test_has_wall_matches_the_air_boundary():
    assert not has_wall((CORNER_AIR,) * 4)
    assert not has_wall((CORNER_BODY,) * 4)
    assert not has_wall((CORNER_ROOF, CORNER_BODY, CORNER_ROOF, CORNER_BODY))
    assert has_wall((CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR))


def test_the_tiles_are_tagged_with_the_key_they_realise():
    lookup = key_module_masks(build_tileset())
    key = pack_key((CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR))
    assert lookup[(key, True)] and lookup[(key, False)]
