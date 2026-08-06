import pytest

from core import occupancy
from core.frontgrow import generate
from core.halfedge import quad_grid
from core.lattice import CellLattice
from core.occupancy import (
    CORNER_AIR,
    CORNER_BODY,
    CORNER_ROOF,
    CORNER_UNDER,
    Occupancy,
    all_keys,
    pack_key,
    unpack_key,
    vertex_neighbors,
)
from core.relax import relax

SEEDS = [0, 1, 3, 11]


def lattice(rings=5, seed=3, levels=6):
    mesh = generate(rings=rings, seed=seed)
    relax(mesh)
    return CellLattice(mesh, levels=levels)


def interior_vertex(lat, valence=4):
    mesh = lat.mesh
    for v in mesh.interior_vertices():
        if mesh.valence(v) == valence:
            return v
    raise AssertionError("no interior vertex of valence %d" % valence)


# -- the field --------------------------------------------------------------


def test_a_new_field_is_empty():
    lat = lattice()
    field = Occupancy(lat)
    assert field.solid_vertices() == []
    assert all(field.solid_mask(f, 0) == 0 for f in range(lat.num_faces))


def test_filling_a_vertex_makes_it_solid_from_the_ground_up():
    lat = lattice()
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.fill(v, 3)
    assert [field.is_solid(v, level) for level in range(6)] == [
        True, True, True, False, False, False
    ]


def test_height_is_clamped_to_the_lattice():
    lat = lattice(levels=4)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.set_height(v, 99)
    assert field.height(v) == 4
    field.set_height(v, -5)
    assert field.height(v) == 0


def test_a_wrong_length_height_list_is_rejected():
    lat = lattice()
    with pytest.raises(ValueError):
        Occupancy(lat, [1, 2, 3])


# -- the shoreline invariant ------------------------------------------------


def test_shoreline_vertices_never_fill():
    """A solid boundary vertex would need wall on a cell's outer edge.

    There is no neighbouring cell there to weld to and no side socket that
    could describe it, so the type refuses to represent it at all rather than
    handing the solver a field with no solution.
    """
    lat = lattice()
    field = Occupancy(lat)
    for v in lat.mesh.boundary_vertices():
        assert not field.can_fill(v)
        field.fill(v, 3)
        assert field.height(v) == 0


def test_the_shoreline_is_exactly_the_boundary_loop():
    lat = lattice()
    field = Occupancy(lat)
    assert field.shore == set(lat.mesh.boundary_vertices())
    assert all(field.can_fill(v) for v in lat.mesh.interior_vertices())


def test_a_height_list_is_clamped_on_the_shoreline_too():
    lat = lattice()
    field = occupancy.from_heights(lat, [3] * lat.mesh.num_vertices)
    assert all(field.height(v) == 0 for v in lat.mesh.boundary_vertices())
    assert all(field.height(v) == 3 for v in lat.mesh.interior_vertices())


def test_rim_cells_show_air_on_their_outer_side():
    """What the shoreline invariant buys: the rim socket is always plain air."""
    lat = lattice()
    field = occupancy.generate(lat, seed=3, density=1.0, mean_height=4.0)
    for face in range(lat.num_faces):
        for d in range(4):
            if lat.lateral[face][d] is not None:
                continue
            for level in range(lat.levels):
                states = field.corner_states(face, level)
                assert states[d] == CORNER_AIR
                assert states[(d + 1) % 4] == CORNER_AIR


# -- corner states ----------------------------------------------------------


def test_the_top_solid_level_of_a_column_is_roof():
    lat = lattice(levels=6)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.fill(v, 3)
    face = lat.mesh.vertex_faces(v)[0]
    d = lat.face_corners[face].index(v)
    assert [field.corner_states(face, level)[d] for level in range(5)] == [
        CORNER_BODY, CORNER_BODY, CORNER_ROOF, CORNER_AIR, CORNER_AIR
    ]


def test_a_column_reaching_the_ceiling_is_still_roofed():
    """There is no level above the top one, so the top of a full column roofs."""
    lat = lattice(levels=3)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.fill(v, 3)
    face = lat.mesh.vertex_faces(v)[0]
    d = lat.face_corners[face].index(v)
    assert field.corner_states(face, 2)[d] == CORNER_ROOF


def test_generated_columns_still_only_shrink_going_up():
    """The generator builds from the ground up, and is meant to keep doing so.

    The *model* stopped requiring it when the soffit state arrived -- that is
    what makes an arch expressible -- so this is now a statement about
    :func:`~core.occupancy.generate` alone, not about the type.
    """
    lat = lattice(levels=8)
    field = occupancy.generate(lat, seed=3, density=0.5, mean_height=4.0)
    for face in range(lat.num_faces):
        masks = [field.solid_mask(face, level) for level in range(lat.levels)]
        for lower, upper in zip(masks, masks[1:]):
            assert upper & ~lower == 0


def test_the_above_mask_is_exactly_what_is_solid_one_level_up():
    """The property the vertical sockets are built on, checked on a field with
    holes in it -- where ``body_mask`` would not do, since a corner can be solid
    above without being solid here."""
    from core.occupancy import above_mask, body_mask

    lat = lattice(levels=8)
    field = occupancy.generate(lat, seed=1, density=0.5, mean_height=4.0)
    for v in lat.mesh.interior_vertices()[::7]:
        field.set_column(v, 0b10110)  # air, then two storeys, a gap, one more

    differed = 0
    for face in range(lat.num_faces):
        for level in range(lat.levels - 1):
            states = field.corner_states(face, level)
            assert above_mask(states) == field.solid_mask(face, level + 1)
            differed += above_mask(states) != body_mask(states)
    assert differed, "the holes made no difference; the test proves nothing"


def test_two_cells_sharing_an_edge_agree_about_it():
    """The property that lets walls weld with no socket negotiation."""
    lat = lattice(levels=6)
    field = occupancy.generate(lat, seed=3, density=0.6, mean_height=3.0)
    for cell in lat.cells():
        face, level = lat.unpack(cell)
        states = field.corner_states(face, level)
        for d in range(4):
            link = lat.neighbor(cell, d)
            if link is None:
                continue
            other, back = link
            other_face, other_level = lat.unpack(other)
            theirs = field.corner_states(other_face, other_level)
            # Their corner d' is our corner d+1, and vice versa.
            assert theirs[back] == states[(d + 1) % 4]
            assert theirs[(back + 1) % 4] == states[d]


# -- columns with holes in them ---------------------------------------------


def test_a_column_can_start_off_the_ground():
    """A tunnel: air at level 0, building above it."""
    lat = lattice(levels=6)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.set_column(v, 0b1110)  # levels 1, 2, 3
    face = lat.mesh.vertex_faces(v)[0]
    d = lat.face_corners[face].index(v)
    assert [field.corner_states(face, level)[d] for level in range(6)] == [
        CORNER_UNDER, CORNER_BODY, CORNER_BODY, CORNER_ROOF, CORNER_AIR, CORNER_AIR
    ]


def test_a_column_can_have_two_holes_in_it():
    """The reason the field is a mask and not a pair of heights."""
    lat = lattice(levels=7)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.set_column(v, 0b0101010)  # solid at 1, 3 and 5
    face = lat.mesh.vertex_faces(v)[0]
    d = lat.face_corners[face].index(v)
    assert [field.corner_states(face, level)[d] for level in range(7)] == [
        CORNER_UNDER, CORNER_ROOF,
        CORNER_UNDER, CORNER_ROOF,
        CORNER_UNDER, CORNER_ROOF,
        CORNER_AIR,
    ]


def test_the_soffit_state_never_appears_at_the_top_level():
    """There is nothing above the lattice for it to hang from."""
    lat = lattice(levels=4)
    field = Occupancy(lat)
    for v in lat.mesh.interior_vertices():
        field.set_column(v, 0b1111)
    for face in range(lat.num_faces):
        assert CORNER_UNDER not in field.corner_states(face, lat.levels - 1)


def test_setting_a_height_closes_any_holes():
    lat = lattice(levels=6)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.set_column(v, 0b100001)
    field.set_height(v, 3)
    assert field.column[v] == 0b111


def test_one_block_at_a_time_is_the_unit_a_hand_edit_works_in():
    lat = lattice(levels=6)
    field = Occupancy(lat)
    v = interior_vertex(lat)
    field.set_height(v, 4)
    field.set_solid(v, 1, False)
    assert field.column[v] == 0b1101
    field.set_solid(v, 1, True)
    assert field.column[v] == 0b1111
    # off the end of the lattice, and on the shoreline, both do nothing
    field.set_solid(v, 99, True)
    assert field.column[v] == 0b1111
    shore = next(iter(field.shore))
    field.set_solid(shore, 0, True)
    assert field.column[shore] == 0


def test_the_vertical_sockets_agree_for_every_pair_of_levels():
    """Why an arch is possible at all.

    A cell tells the one above it what is solid up there, and that cell says
    the same thing about itself, so the pair matches whatever the field does.
    Checked over all 256 combinations of two consecutive solid masks.
    """
    from core.occupancy import above_mask, mask_socket, solid_mask
    from core.sockets import v_compatible

    state = ((CORNER_AIR, CORNER_UNDER), (CORNER_ROOF, CORNER_BODY))
    for lower_mask in range(16):
        for upper_mask in range(16):
            lower = tuple(
                state[lower_mask >> d & 1][upper_mask >> d & 1] for d in range(4)
            )
            upper = tuple(state[upper_mask >> d & 1][0] for d in range(4))
            assert v_compatible(
                mask_socket(above_mask(lower)), mask_socket(solid_mask(upper))
            ), (lower_mask, upper_mask)


def test_a_ground_up_column_gets_the_sockets_it_always_did():
    """The compatibility promise: nothing about an existing town moves.

    ``above_mask`` and ``body_mask`` are the same set as long as nothing new
    appears going up, so the whole change is invisible to a field built from
    the ground.
    """
    from core.occupancy import above_mask, body_mask

    for key in all_keys():
        states = unpack_key(key)
        if CORNER_UNDER in states:
            continue
        assert above_mask(states) == body_mask(states)


# -- keys -------------------------------------------------------------------


def test_pack_and_unpack_round_trip():
    for key in all_keys():
        assert pack_key(unpack_key(key)) == key


def test_there_are_two_hundred_and_fifty_six_structural_classes():
    assert len(all_keys()) == 256
    assert len(set(all_keys())) == 256


def test_corner_zero_is_the_least_significant_digit():
    assert unpack_key(pack_key((CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR))) == (
        CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR
    )
    assert pack_key((1, 0, 0, 0)) == 1
    assert pack_key((0, 1, 0, 0)) == 4  # base 4, one digit up


def test_cell_key_agrees_with_corner_states():
    lat = lattice(levels=6)
    field = occupancy.generate(lat, seed=3, density=0.5)
    for cell in lat.cells():
        face, level = lat.unpack(cell)
        assert unpack_key(field.cell_key(face, level)) == field.corner_states(face, level)


# -- generation -------------------------------------------------------------


@pytest.mark.parametrize("density", [0.0, 0.25, 0.5, 1.0])
def test_generate_hits_the_requested_density_of_buildable_vertices(density):
    lat = lattice(rings=7, levels=6)
    field = occupancy.generate(lat, seed=3, density=density)
    buildable = [v for v in range(field.num_vertices) if field.can_fill(v)]
    filled = len(field.solid_vertices())
    assert filled == pytest.approx(len(buildable) * density, abs=1)


def test_generate_never_exceeds_the_lattice():
    lat = lattice(levels=4)
    field = occupancy.generate(lat, seed=3, density=1.0, mean_height=40.0)
    assert field.max_height() <= 4


def test_generate_responds_to_mean_height():
    lat = lattice(levels=12)
    low = occupancy.generate(lat, seed=3, density=0.6, mean_height=2.0)
    high = occupancy.generate(lat, seed=3, density=0.6, mean_height=7.0)
    assert low.stats()["mean_height"] < high.stats()["mean_height"]


def test_generate_is_deterministic():
    lat = lattice()
    assert occupancy.generate(lat, seed=7).column == occupancy.generate(lat, seed=7).column
    assert occupancy.generate(lat, seed=7).column != occupancy.generate(lat, seed=8).column


def test_generate_is_spatially_smooth():
    """Districts, not salt and pepper: neighbours should mostly agree."""
    lat = lattice(rings=8, levels=8)
    smooth = occupancy.generate(lat, seed=3, density=0.5, smoothing=6)
    rough = occupancy.generate(lat, seed=3, density=0.5, smoothing=0)

    def disagreement(field):
        adjacency = vertex_neighbors(lat)
        total = differing = 0
        for v in range(field.num_vertices):
            for u in adjacency[v]:
                total += 1
                if (field.height(v) > 0) != (field.height(u) > 0):
                    differing += 1
        return differing / total

    assert disagreement(smooth) < disagreement(rough)


def test_single_fills_exactly_one_vertex():
    lat = lattice()
    v = interior_vertex(lat)
    field = occupancy.single(lat, v, levels=2)
    assert field.solid_vertices() == [v]
    assert field.height(v) == 2


def test_built_faces_are_the_cells_a_filled_vertex_touches():
    lat = lattice()
    v = interior_vertex(lat)
    field = occupancy.single(lat, v)
    assert sorted(field.built_faces()) == sorted(lat.mesh.vertex_faces(v))


def test_one_vertex_shows_up_in_exactly_one_corner_of_each_cell():
    """The heart of it: one filled vertex, one solid quarter per cell round it."""
    lat = lattice()
    v = interior_vertex(lat)
    field = occupancy.single(lat, v)
    for face in lat.mesh.vertex_faces(v):
        states = field.corner_states(face, 0)
        assert sum(1 for s in states if s != CORNER_AIR) == 1
        assert states[lat.face_corners[face].index(v)] == CORNER_ROOF


def test_a_regular_grid_works_too():
    """Nothing here depends on the grid being irregular."""
    lat = CellLattice(quad_grid(4, 4), levels=3)
    field = occupancy.generate(lat, seed=1, density=0.5)
    assert 0 < len(field.solid_vertices()) < field.num_vertices
    assert all(field.can_fill(v) for v in lat.mesh.interior_vertices())


# -- the socket vocabulary --------------------------------------------------


def test_state_letters_round_trip():
    from core.occupancy import format_states, parse_states

    for key in all_keys():
        states = unpack_key(key)
        assert parse_states(format_states(states)) == states


def test_parse_states_rejects_nonsense():
    from core.occupancy import parse_states

    for text in ("", "RAA", "RAAAA", "RAXA", "1234"):
        with pytest.raises(ValueError):
            parse_states(text)


def test_states_can_be_read_out_of_an_object_name():
    from core.occupancy import CORNER_ROOF, find_states

    assert find_states("wall_RAAA") == (CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR)
    assert find_states("RAAA") == (CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR)
    assert find_states("tile.RAAA.001") == (CORNER_ROOF, CORNER_AIR, CORNER_AIR, CORNER_AIR)
    assert find_states("plain_wall") is None
    assert find_states("") is None


def test_a_side_socket_mirrors_across_the_edge():
    from core.occupancy import CORNER_UNDER, side_socket
    from core.sockets import h_compatible, mirror_h

    states = (CORNER_AIR, CORNER_ROOF, CORNER_BODY, CORNER_UNDER)
    for a in states:
        for b in states:
            assert h_compatible(side_socket(a, b), side_socket(b, a))
            assert mirror_h(side_socket(a, b)) == side_socket(b, a)


def test_mask_socket_turns_in_step_with_the_mask():
    """What makes 70 authored shapes cover all 256 orientations."""
    from core.occupancy import mask_socket, rotate_mask
    from core.sockets import rotate_v

    for mask in range(16):
        for steps in range(4):
            assert rotate_v(mask_socket(mask), steps) == mask_socket(rotate_mask(mask, steps))


def test_the_half_turn_masks_are_the_ones_that_needed_a_phase_class():
    from core.occupancy import mask_socket, rotate_mask
    from core.sockets import HALF_A, HALF_B, INVARIANT

    for mask in range(16):
        period = len({rotate_mask(mask, r) for r in range(4)})
        rot = mask_socket(mask).rot
        if period == 1:
            assert rot == INVARIANT
        elif period == 2:
            assert rot in (HALF_A, HALF_B)
        else:
            assert rot in (0, 1, 2, 3)
    assert {m for m in range(16) if mask_socket(m).rot in (HALF_A, HALF_B)} == {0b0101, 0b1010}


def test_a_rotated_tile_presents_the_rotated_states_sockets():
    from core.occupancy import rotate_states, sockets_for_states
    from core.sockets import rotate_v

    for key in all_keys():
        states = unpack_key(key)
        for ground in (False, True):
            sides, up, down = sockets_for_states(states, ground=ground)
            for steps in range(4):
                want = sockets_for_states(rotate_states(states, steps), ground=ground)
                turned = (
                    tuple(sides[(d - steps) % 4] for d in range(4)),
                    rotate_v(up, steps),
                    rotate_v(down, steps),
                )
                assert turned == want, (key, steps, ground)


def test_ground_never_matches_a_mask():
    from core.occupancy import GROUND_SOCKET, mask_socket
    from core.sockets import v_compatible

    for mask in range(16):
        assert not v_compatible(GROUND_SOCKET, mask_socket(mask))
        assert not v_compatible(mask_socket(mask), GROUND_SOCKET)


# -- rotation classes -------------------------------------------------------


def test_seventy_shapes_cover_all_two_hundred_and_fifty_six_orientations():
    from core.occupancy import canonical_states, rotate_states, rotation_classes

    classes = rotation_classes()
    assert len(classes) == 70
    covered = set()
    for states in classes:
        for steps in range(4):
            covered.add(pack_key(rotate_states(states, steps)))
    assert covered == set(all_keys())
    # and each one really is the canonical member of its own class
    assert all(canonical_states(s)[0] == s for s in classes)


def test_canonical_states_reports_the_turns_back_to_the_original():
    from core.occupancy import canonical_states, rotate_states

    for key in all_keys():
        states = unpack_key(key)
        canonical, steps = canonical_states(states)
        assert rotate_states(canonical, steps) == states


def test_only_two_shapes_have_no_geometry_to_model():
    from core.builtin_tiles import has_step, has_wall
    from core.occupancy import CORNER_UNDER, rotation_classes

    silent = [
        s
        for s in rotation_classes()
        if not has_wall(s)
        and not has_step(s)
        and CORNER_ROOF not in s
        and CORNER_UNDER not in s
    ]
    assert silent == [(CORNER_AIR,) * 4, (CORNER_BODY,) * 4]
