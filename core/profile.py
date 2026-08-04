"""Derive sockets from the cross-section a tile presents on each cube face.

Model a tile inside the unit cube and the sockets follow from its geometry, so
tiles that weld are the tiles the solver will place next to each other.  This
is the approach Marian Kleineberg's WFC uses; the details below are the ones
that bite if you get them wrong.

**Read each face in its own 2D frame, not in world coordinates.**  Every frame
here looks at its face from outside the cube with ``u`` running left to right
and ``v`` upward.  Two faces that mate are looking at each other, so their
profiles come out mirrored -- which is exactly the relationship ``s``/``f``
encodes.  Hashing raw world coordinates destroys it.

The frames are also chosen so a quarter turn of the tile leaves each profile
unchanged, just moved to the next side.  That is what lets a module's socket be
``tile.sides[(d - r) % 4]`` with the socket *value* untouched.

**Hash connectivity, not just points.**  Two tiles can present identical
vertices on a face and join them up differently; those do not weld, and a
vertex-set hash would call them equal.

**Quantise to integers before comparing.**  Float tolerance comparisons are not
transitive, so they cannot define the equivalence classes sockets need.

Top and bottom faces are read in the *same* frame, so stacked tiles weld when
their profiles are equal rather than mirrored.  A horizontal cross-section can
be rotated rather than reflected, hence the rotation index on vertical sockets.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from .sockets import (
    FLIPPED,
    INVARIANT,
    NORMAL,
    SYMMETRIC,
    HSocket,
    VSocket,
    rotation_class,
)

#: Coordinates are rounded onto this grid before hashing.
QUANTUM = 1e4

#: Distance from the plane within which a vertex counts as lying on that face.
EPSILON = 1e-4

Point = Tuple[int, int]
Profile = Tuple[FrozenSet[Point], FrozenSet[Tuple[Point, Point]]]

#: Local side index -> the cube face it lives on, as ``(axis, sign)``.
#: Side ``d`` spans cube corners ``d`` and ``d+1`` of (0,0), (1,0), (1,1), (0,1).
SIDE_FACES: Tuple[Tuple[int, int], ...] = (
    (1, -1),  # side 0: y = 0
    (0, +1),  # side 1: x = 1
    (1, +1),  # side 2: y = 1
    (0, -1),  # side 3: x = 0
)

TOP_FACE = (2, +1)
BOTTOM_FACE = (2, -1)


def _quantize(value: float) -> int:
    return int(round(value * QUANTUM))


def project(point: Sequence[float], axis: int, sign: int) -> Tuple[float, float]:
    """Map a 3D point onto its face's 2D frame, seen from outside the cube."""
    x, y, z = point[0], point[1], point[2]
    if axis == 0:
        return (1.0 - y, z) if sign > 0 else (y, z)
    if axis == 1:
        return (x, z) if sign > 0 else (1.0 - x, z)
    return (x, y)


def _plane_value(point: Sequence[float], axis: int, sign: int) -> float:
    return point[axis] - (1.0 if sign > 0 else 0.0)


def extract_profile(
    verts: Sequence[Sequence[float]],
    faces: Iterable[Sequence[int]],
    axis: int,
    sign: int,
    epsilon: float = EPSILON,
) -> Profile:
    """The cross-section a tile presents on one cube face.

    Returns the in-plane points and the in-plane edges, both quantised.
    """
    on_plane = [abs(_plane_value(v, axis, sign)) <= epsilon for v in verts]
    projected: Dict[int, Point] = {}
    for index, keep in enumerate(on_plane):
        if keep:
            u, v = project(verts[index], axis, sign)
            projected[index] = (_quantize(u), _quantize(v))

    points = set(projected.values())
    edges = set()
    for face in faces:
        count = len(face)
        for i in range(count):
            a = face[i]
            b = face[(i + 1) % count]
            if a in projected and b in projected:
                pa, pb = projected[a], projected[b]
                if pa != pb:
                    edges.add((pa, pb) if pa <= pb else (pb, pa))

    return (frozenset(points), frozenset(edges))


def is_empty(profile: Profile) -> bool:
    return not profile[0] and not profile[1]


def mirror(profile: Profile) -> Profile:
    """Reflect across the face's vertical centre line."""
    span = int(QUANTUM)

    def flip(p: Point) -> Point:
        return (span - p[0], p[1])

    points = frozenset(flip(p) for p in profile[0])
    edges = frozenset(
        (flip(a), flip(b)) if flip(a) <= flip(b) else (flip(b), flip(a))
        for a, b in profile[1]
    )
    return (points, edges)


def rotate(profile: Profile, steps: int) -> Profile:
    """Turn a horizontal cross-section by ``steps`` quarter turns."""
    steps &= 3
    if steps == 0:
        return profile
    span = int(QUANTUM)

    def turn(p: Point) -> Point:
        u, v = p
        for _ in range(steps):
            u, v = span - v, u
        return (u, v)

    points = frozenset(turn(p) for p in profile[0])
    edges = frozenset(
        (turn(a), turn(b)) if turn(a) <= turn(b) else (turn(b), turn(a))
        for a, b in profile[1]
    )
    return (points, edges)


def _key(profile: Profile) -> Tuple:
    return (tuple(sorted(profile[0])), tuple(sorted(profile[1])))


class SocketRegistry:
    """Hands out socket ids, keeping equal profiles on the same base.

    Base 0 is reserved for the empty profile.  Making air an explicit id rather
    than letting every blank face collide by accident keeps "air meets air" a
    rule you can point at.
    """

    def __init__(self) -> None:
        self._horizontal: Dict[Tuple, int] = {}
        self._vertical: Dict[Tuple, int] = {}
        self._next_h = 1
        self._next_v = 1

    def horizontal(self, profile: Profile) -> HSocket:
        if is_empty(profile):
            return HSocket(0, SYMMETRIC)

        own = _key(profile)
        reflected = _key(mirror(profile))
        canonical = min(own, reflected)

        base = self._horizontal.get(canonical)
        if base is None:
            base = self._next_h
            self._next_h += 1
            self._horizontal[canonical] = base

        if own == reflected:
            return HSocket(base, SYMMETRIC)
        return HSocket(base, NORMAL if own == canonical else FLIPPED)

    def vertical(self, profile: Profile) -> VSocket:
        if is_empty(profile):
            return VSocket(0, INVARIANT)

        turns = [_key(rotate(profile, r)) for r in range(4)]
        canonical = min(turns)

        base = self._vertical.get(canonical)
        if base is None:
            base = self._next_v
            self._next_v += 1
            self._vertical[canonical] = base

        # The period is how many quarter turns bring the profile back to
        # itself.  Reading it off matters for the half-turn case: such a
        # profile is neither invariant nor a plain rotation index, and pushing
        # it into one would make the tile's own 0 and 2 turns disagree about a
        # shape they physically share.
        period = len(set(turns))
        # rot counts the quarter turns taking the canonical form to this one,
        # so turning the tile by k simply adds k -- matching rotate_v().
        steps = (4 - turns.index(canonical)) % 4
        return VSocket(base, rotation_class(period, steps))


def scan_tile(
    verts: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    registry: SocketRegistry,
    epsilon: float = EPSILON,
) -> Tuple[List[HSocket], VSocket, VSocket]:
    """Sockets for one tile: four sides in local order, then up and down."""
    sides = [
        registry.horizontal(extract_profile(verts, faces, axis, sign, epsilon))
        for axis, sign in SIDE_FACES
    ]
    up = registry.vertical(extract_profile(verts, faces, *TOP_FACE, epsilon))
    down = registry.vertical(extract_profile(verts, faces, *BOTTOM_FACE, epsilon))
    return sides, up, down


def out_of_bounds(
    verts: Sequence[Sequence[float]],
    tolerance: float = 1e-3,
) -> Optional[Tuple[float, float, float]]:
    """The first vertex outside the unit cube, or ``None``.

    Geometry outside the cube pokes through the neighbouring cell, and since
    sockets are read at the cube's faces it will not be accounted for by any
    adjacency rule.
    """
    for v in verts:
        for axis in range(3):
            if v[axis] < -tolerance or v[axis] > 1.0 + tolerance:
                return (v[0], v[1], v[2])
    return None
