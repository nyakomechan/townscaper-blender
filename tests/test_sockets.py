import pytest

from core.sockets import (
    AIR_H,
    AIR_V,
    FLIPPED,
    INVARIANT,
    NORMAL,
    SYMMETRIC,
    HSocket,
    VSocket,
    format_h,
    format_v,
    h_compatible,
    mirror_h,
    parse_h,
    parse_v,
    rotate_v,
    v_compatible,
)


# -- horizontal: the s/f mirror convention ---------------------------------


def test_symmetric_mates_with_itself():
    s = HSocket(3, SYMMETRIC)
    assert h_compatible(s, s)


def test_normal_mates_only_with_its_flip():
    n = HSocket(3, NORMAL)
    f = HSocket(3, FLIPPED)
    assert h_compatible(n, f)
    assert h_compatible(f, n)
    assert not h_compatible(n, n)
    assert not h_compatible(f, f)


def test_symmetric_and_asymmetric_never_mate():
    assert not h_compatible(HSocket(3, SYMMETRIC), HSocket(3, NORMAL))
    assert not h_compatible(HSocket(3, SYMMETRIC), HSocket(3, FLIPPED))


def test_different_bases_never_mate():
    for a in (SYMMETRIC, NORMAL, FLIPPED):
        for b in (SYMMETRIC, NORMAL, FLIPPED):
            assert not h_compatible(HSocket(1, a), HSocket(2, b))


@pytest.mark.parametrize("flip", [SYMMETRIC, NORMAL, FLIPPED])
def test_horizontal_compatibility_is_symmetric(flip):
    a = HSocket(4, flip)
    for other in (SYMMETRIC, NORMAL, FLIPPED):
        b = HSocket(4, other)
        assert h_compatible(a, b) == h_compatible(b, a)


def test_mirror_gives_the_socket_that_mates():
    for flip in (SYMMETRIC, NORMAL, FLIPPED):
        s = HSocket(7, flip)
        assert h_compatible(s, mirror_h(s))


def test_mirror_is_an_involution():
    for flip in (SYMMETRIC, NORMAL, FLIPPED):
        s = HSocket(7, flip)
        assert mirror_h(mirror_h(s)) == s


def test_air_mates_with_air():
    assert h_compatible(AIR_H, AIR_H)
    assert v_compatible(AIR_V, AIR_V)


# -- vertical: rotation index ----------------------------------------------


def test_vertical_mates_only_at_the_same_rotation():
    assert v_compatible(VSocket(2, 1), VSocket(2, 1))
    assert not v_compatible(VSocket(2, 1), VSocket(2, 2))


def test_invariant_mates_only_with_invariant():
    """An invariant profile is a different profile, not a wildcard."""
    assert v_compatible(VSocket(2, INVARIANT), VSocket(2, INVARIANT))
    assert not v_compatible(VSocket(2, INVARIANT), VSocket(2, 0))
    assert not v_compatible(VSocket(2, 0), VSocket(2, INVARIANT))


def test_vertical_different_bases_never_mate():
    assert not v_compatible(VSocket(1, 0), VSocket(2, 0))


def test_rotate_wraps_through_four_quarter_turns():
    s = VSocket(5, 1)
    assert rotate_v(s, 1) == VSocket(5, 2)
    assert rotate_v(s, 3) == VSocket(5, 0)
    assert rotate_v(s, 4) == s


def test_rotating_an_invariant_socket_changes_nothing():
    s = VSocket(5, INVARIANT)
    for r in range(4):
        assert rotate_v(s, r) == s


@pytest.mark.parametrize("rot", [0, 1, 2, 3])
@pytest.mark.parametrize("steps", [0, 1, 2, 3])
def test_rotation_round_trips(rot, steps):
    s = VSocket(9, rot)
    assert rotate_v(rotate_v(s, steps), 4 - steps if steps else 0) == s


# -- text form --------------------------------------------------------------


@pytest.mark.parametrize("flip", [SYMMETRIC, NORMAL, FLIPPED])
@pytest.mark.parametrize("base", [0, 1, 42])
def test_horizontal_text_round_trips(base, flip):
    s = HSocket(base, flip)
    assert parse_h(format_h(s)) == s


@pytest.mark.parametrize("rot", [INVARIANT, 0, 1, 2, 3])
@pytest.mark.parametrize("base", [0, 1, 42])
def test_vertical_text_round_trips(base, rot):
    s = VSocket(base, rot)
    assert parse_v(format_v(s)) == s


def test_text_form_is_the_documented_one():
    assert format_h(HSocket(3, SYMMETRIC)) == "3s"
    assert format_h(HSocket(3, NORMAL)) == "3"
    assert format_h(HSocket(3, FLIPPED)) == "3f"
    assert format_v(VSocket(3, INVARIANT)) == "v3i"
    assert format_v(VSocket(3, 2)) == "v3_2"


def test_str_uses_the_text_form():
    assert str(HSocket(3, FLIPPED)) == "3f"
    assert str(VSocket(3, 2)) == "v3_2"


@pytest.mark.parametrize("bad", ["", "v", "v1", "v1_9", "x1"])
def test_bad_socket_text_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_v(bad) if bad.startswith("v") else parse_h(bad)
