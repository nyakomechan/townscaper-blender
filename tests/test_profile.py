import pytest

from core.deform import rotate_uv
from core.profile import (
    BOTTOM_FACE,
    SIDE_FACES,
    TOP_FACE,
    SocketRegistry,
    extract_profile,
    is_empty,
    mirror,
    out_of_bounds,
    project,
    rotate,
    scan_tile,
)
from core.sockets import (
    FLIPPED,
    INVARIANT,
    NORMAL,
    SYMMETRIC,
    h_compatible,
    rotate_v,
    v_compatible,
)


def build(polygons):
    """Turn a list of 3D polygons into (verts, faces) with shared vertices."""
    verts = []
    index = {}
    faces = []
    for polygon in polygons:
        face = []
        for point in polygon:
            key = tuple(round(c, 6) for c in point)
            if key not in index:
                index[key] = len(verts)
                verts.append(key)
            face.append(index[key])
        faces.append(tuple(face))
    return verts, faces


def turn_tile(verts, steps):
    out = []
    for x, y, z in verts:
        u, v = rotate_uv(x, y, steps)
        out.append((u, v, z))
    return out


def shift(verts, dx=0.0, dy=0.0, dz=0.0):
    return [(x + dx, y + dy, z + dz) for x, y, z in verts]


# Full wall on side 0 (y = 0), with a notch so it is not left-right symmetric.
NOTCHED_WALL = [
    [(0.0, 0.0, 0.0), (0.6, 0.0, 0.0), (0.6, 0.0, 0.5), (0.0, 0.0, 0.5)],
    [(0.0, 0.0, 0.5), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)],
]
PLAIN_WALL = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]]


# -- frames -----------------------------------------------------------------


def test_every_frame_reads_the_unit_square():
    for axis, sign in SIDE_FACES + (TOP_FACE, BOTTOM_FACE):
        for corner in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]:
            u, v = project(corner, axis, sign)
            assert -1e-9 <= u <= 1.0 + 1e-9
            assert -1e-9 <= v <= 1.0 + 1e-9


def test_mating_side_frames_are_mirrors():
    """A face at x=1 and its partner at x=0 see the same point reflected."""
    for y in (0.0, 0.25, 1.0):
        for z in (0.0, 0.7):
            right = project((1.0, y, z), *SIDE_FACES[1])
            left = project((0.0, y, z), *SIDE_FACES[3])
            assert right[0] == pytest.approx(1.0 - left[0])
            assert right[1] == pytest.approx(left[1])


def test_top_and_bottom_share_a_frame():
    """Stacked tiles weld when their profiles are equal, not mirrored."""
    for x, y in [(0.0, 0.0), (0.3, 0.8), (1.0, 1.0)]:
        assert project((x, y, 1.0), *TOP_FACE) == project((x, y, 0.0), *BOTTOM_FACE)


# -- profiles ---------------------------------------------------------------


def test_a_face_with_nothing_on_it_is_empty():
    verts, faces = build(PLAIN_WALL)
    assert is_empty(extract_profile(verts, faces, *SIDE_FACES[2]))


def test_a_face_with_geometry_is_not_empty():
    verts, faces = build(PLAIN_WALL)
    assert not is_empty(extract_profile(verts, faces, *SIDE_FACES[0]))


def test_profile_records_edges_not_just_points():
    """Same corners, different connectivity: these do not weld."""
    square = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]]
    bowtie = [[(0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]]
    a = extract_profile(*build(square), *SIDE_FACES[0])
    b = extract_profile(*build(bowtie), *SIDE_FACES[0])
    assert a[0] == b[0]  # identical point sets
    assert a[1] != b[1]  # different edges
    registry = SocketRegistry()
    assert registry.horizontal(a).base != registry.horizontal(b).base


def test_mirror_is_an_involution():
    profile = extract_profile(*build(NOTCHED_WALL), *SIDE_FACES[0])
    assert mirror(mirror(profile)) == profile


def test_four_rotations_return_home():
    profile = extract_profile(*build(NOTCHED_WALL), *TOP_FACE)
    assert rotate(profile, 4) == profile
    assert rotate(rotate(profile, 1), 3) == profile


# -- horizontal sockets -----------------------------------------------------


def test_empty_face_gets_the_reserved_air_socket():
    registry = SocketRegistry()
    verts, faces = build(PLAIN_WALL)
    socket = registry.horizontal(extract_profile(verts, faces, *SIDE_FACES[2]))
    assert socket.base == 0
    assert socket.flip == SYMMETRIC


def test_a_left_right_symmetric_profile_is_symmetric():
    registry = SocketRegistry()
    verts, faces = build(PLAIN_WALL)
    socket = registry.horizontal(extract_profile(verts, faces, *SIDE_FACES[0]))
    assert socket.flip == SYMMETRIC
    assert h_compatible(socket, socket)


def test_an_asymmetric_profile_splits_into_a_mirror_pair():
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    mirrored_verts = [(1.0 - x, y, z) for x, y, z in verts]
    a = registry.horizontal(extract_profile(verts, faces, *SIDE_FACES[0]))
    b = registry.horizontal(extract_profile(mirrored_verts, faces, *SIDE_FACES[0]))
    assert a.base == b.base
    assert {a.flip, b.flip} == {NORMAL, FLIPPED}
    assert h_compatible(a, b)
    assert not h_compatible(a, a)


def test_two_tiles_that_weld_get_compatible_sockets():
    """The property the whole scheme exists for."""
    registry = SocketRegistry()
    # A presents a notched face at x = 1; B presents the matching face at x = 0.
    a_geom = [[(1.0, y, z) for _, y, z in poly] for poly in NOTCHED_WALL]
    b_geom = [[(0.0, y, z) for _, y, z in poly] for poly in NOTCHED_WALL]
    a = registry.horizontal(extract_profile(*build(a_geom), *SIDE_FACES[1]))
    b = registry.horizontal(extract_profile(*build(b_geom), *SIDE_FACES[3]))
    assert h_compatible(a, b)


def test_tiles_that_do_not_weld_get_incompatible_sockets():
    registry = SocketRegistry()
    a_geom = [[(1.0, y, z) for _, y, z in poly] for poly in NOTCHED_WALL]
    b_geom = [[(0.0, y, z) for _, y, z in poly] for poly in PLAIN_WALL]
    a = registry.horizontal(extract_profile(*build(a_geom), *SIDE_FACES[1]))
    b = registry.horizontal(extract_profile(*build(b_geom), *SIDE_FACES[3]))
    assert not h_compatible(a, b)


def test_the_same_profile_always_gets_the_same_socket():
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    profile = extract_profile(verts, faces, *SIDE_FACES[0])
    assert registry.horizontal(profile) == registry.horizontal(profile)


# -- rotation ---------------------------------------------------------------


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_turning_a_tile_moves_its_sockets_around_unchanged(steps):
    """Exactly the convention modules assume: sides[d] == tile.sides[(d - r) % 4]."""
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    original, _, _ = scan_tile(verts, faces, registry)
    turned, _, _ = scan_tile(turn_tile(verts, steps), faces, registry)
    for d in range(4):
        assert turned[d] == original[(d - steps) % 4]


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_turning_a_tile_advances_its_vertical_rotation_index(steps):
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    _, up, down = scan_tile(verts, faces, registry)
    _, turned_up, turned_down = scan_tile(turn_tile(verts, steps), faces, registry)
    assert turned_up == rotate_v(up, steps)
    assert turned_down == rotate_v(down, steps)


# -- vertical sockets -------------------------------------------------------


def test_a_four_fold_symmetric_cross_section_is_invariant():
    registry = SocketRegistry()
    # A full square cap at z = 1 looks the same from every quarter turn.
    cap = [[(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]]
    socket = registry.vertical(extract_profile(*build(cap), *TOP_FACE))
    assert socket.rot == INVARIANT


def test_an_asymmetric_cross_section_carries_a_rotation_index():
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    socket = registry.vertical(extract_profile(verts, faces, *TOP_FACE))
    assert socket.rot != INVARIANT


def test_stacked_tiles_that_weld_get_compatible_vertical_sockets():
    """A full-height wall presents the same cross-section top and bottom."""
    registry = SocketRegistry()
    verts, faces = build(PLAIN_WALL)
    lower = registry.vertical(extract_profile(verts, faces, *TOP_FACE))
    upper = registry.vertical(extract_profile(verts, faces, *BOTTOM_FACE))
    assert v_compatible(lower, upper)


def test_a_tile_whose_ends_differ_does_not_stack_on_itself():
    """The notched wall reaches full width only above the notch."""
    registry = SocketRegistry()
    verts, faces = build(NOTCHED_WALL)
    lower = registry.vertical(extract_profile(verts, faces, *TOP_FACE))
    upper = registry.vertical(extract_profile(verts, faces, *BOTTOM_FACE))
    assert not v_compatible(lower, upper)


def test_a_turned_tile_no_longer_stacks_on_the_original():
    registry = SocketRegistry()
    verts, faces = build(PLAIN_WALL)
    _, up, _ = scan_tile(verts, faces, registry)
    _, _, turned_down = scan_tile(turn_tile(verts, 1), faces, registry)
    assert not v_compatible(up, turned_down)


def test_empty_vertical_face_gets_the_air_socket():
    registry = SocketRegistry()
    floating = [[(0.0, 0.0, 0.3), (1.0, 0.0, 0.3), (1.0, 1.0, 0.3), (0.0, 1.0, 0.3)]]
    socket = registry.vertical(extract_profile(*build(floating), *TOP_FACE))
    assert socket.base == 0
    assert socket.rot == INVARIANT


# -- scan_tile --------------------------------------------------------------


def test_scan_returns_four_sides_and_two_caps():
    registry = SocketRegistry()
    sides, up, down = scan_tile(*build(NOTCHED_WALL), registry)
    assert len(sides) == 4
    assert up is not None and down is not None


def test_distinct_profiles_get_distinct_bases():
    registry = SocketRegistry()
    plain, _, _ = scan_tile(*build(PLAIN_WALL), registry)
    notched, _, _ = scan_tile(*build(NOTCHED_WALL), registry)
    assert plain[0].base != notched[0].base


def test_epsilon_tolerates_a_slightly_off_plane_vertex():
    nudged = [[(0.0, 5e-5, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]]
    profile = extract_profile(*build(nudged), *SIDE_FACES[0])
    assert not is_empty(profile)
    assert len(profile[0]) == 4


# -- bounds -----------------------------------------------------------------


def test_geometry_inside_the_cube_passes():
    verts, _ = build(NOTCHED_WALL)
    assert out_of_bounds(verts) is None


def test_geometry_outside_the_cube_is_reported():
    assert out_of_bounds([(0.5, 0.5, 1.4)]) == (0.5, 0.5, 1.4)
    assert out_of_bounds([(-0.2, 0.5, 0.5)]) == (-0.2, 0.5, 0.5)


def test_a_hair_outside_is_tolerated():
    assert out_of_bounds([(1.0001, 0.5, 0.5)]) is None
