"""Socket identities and the rules for when two of them may meet.

This is the convention proven out by Marian Kleineberg's WFC and by DeBroglie,
adapted to a grid with no global orientation.

**Horizontal sockets** describe a vertical cross-section, so two tiles meet
back to back and the profiles must be *mirror images*.  A profile that is its
own mirror is symmetric and mates with itself (``"3s"``).  Otherwise the two
mirror classes are written ``"3"`` and ``"3f"`` and mate only with each other.

**Vertical sockets** describe a horizontal cross-section, which can be rotated
rather than mirrored.  So a vertical socket carries a rotation index and only
mates at the same index (``"v3_0"``), unless the profile is unchanged by all
four rotations, in which case it is invariant and mates at any (``"v3i"``).
A profile that repeats every *half* turn is neither, and gets one of two phase
classes instead (``"v3h0"`` / ``"v3h1"``) -- see :data:`HALF_A`.

A prerequisite that has to hold or all of this quietly breaks: the half-edge
map must be consistently oriented, so the two faces sharing an edge traverse it
in opposite directions.  That mirroring is exactly what ``s``/``f`` encodes.
:meth:`core.halfedge.HalfEdgeMesh.add_face` enforces it at construction.
"""

from __future__ import annotations

from typing import NamedTuple

#: Horizontal flip classes.
SYMMETRIC = 0
NORMAL = 1
FLIPPED = 2

#: Vertical rotation index meaning "unchanged by any rotation".
INVARIANT = -1

#: The two phases of a profile that repeats every *half* turn.
#:
#: A plain rotation index cannot describe one.  Take a profile whose quarter
#: turns read ``A B A B``: turning the tile by two lands on the same shape it
#: started from, but ``rot`` would have advanced from 0 to 2 and the socket
#: would refuse a join that welds perfectly well.  It is a completeness bug
#: rather than a soundness one -- nothing invalid is ever allowed -- but it
#: costs variety and can manufacture contradictions, and two-fold symmetry is
#: common in exactly the tiles people author by hand.
#:
#: Two sentinels are enough because such a profile has exactly two distinct
#: orientations, and a quarter turn simply swaps them.
HALF_A = -2
HALF_B = -3

#: Rotation classes that are not a plain 0-3 index.
_HALF = (HALF_A, HALF_B)


class HSocket(NamedTuple):
    """A horizontal (side) socket: a base profile plus its mirror class."""

    base: int
    flip: int = SYMMETRIC

    def __str__(self) -> str:
        return format_h(self)


class VSocket(NamedTuple):
    """A vertical (top/bottom) socket: a base profile plus its rotation index."""

    base: int
    rot: int = INVARIANT

    def __str__(self) -> str:
        return format_v(self)


#: Nothing on this face.  Air mates with air; giving it a reserved id keeps that
#: an explicit rule rather than an accident of every empty profile hashing alike.
AIR_H = HSocket(0, SYMMETRIC)
AIR_V = VSocket(0, INVARIANT)


def h_compatible(a: HSocket, b: HSocket) -> bool:
    """May a face presenting ``a`` sit against a face presenting ``b``?"""
    if a.base != b.base:
        return False
    if a.flip == SYMMETRIC or b.flip == SYMMETRIC:
        return a.flip == b.flip
    return a.flip != b.flip


def v_compatible(top: VSocket, bottom: VSocket) -> bool:
    """May a module presenting ``top`` upward carry one presenting ``bottom``?"""
    if top.base != bottom.base:
        return False
    if top.rot == INVARIANT or bottom.rot == INVARIANT:
        return top.rot == bottom.rot
    return top.rot == bottom.rot


def rotate_v(socket: VSocket, steps: int) -> VSocket:
    """Rotating a tile by ``steps`` quarter turns rotates its vertical profile."""
    if socket.rot == INVARIANT:
        return socket
    if socket.rot in _HALF:
        if steps % 2 == 0:
            return socket
        return VSocket(socket.base, HALF_B if socket.rot == HALF_A else HALF_A)
    return VSocket(socket.base, (socket.rot + steps) % 4)


def rotation_class(period: int, steps: int) -> int:
    """The ``rot`` value for a profile of ``period`` turned by ``steps``.

    ``period`` is how many quarter turns bring the profile back to itself: 1 for
    a fully symmetric one, 2 for a half-turn symmetric one, 4 for the rest.
    """
    if period == 1:
        return INVARIANT
    if period == 2:
        return HALF_A if steps % 2 == 0 else HALF_B
    if period == 4:
        return steps % 4
    raise ValueError("rotational period must be 1, 2 or 4, got %d" % period)


def mirror_h(socket: HSocket) -> HSocket:
    """The socket a mating face must present."""
    if socket.flip == SYMMETRIC:
        return socket
    return HSocket(socket.base, FLIPPED if socket.flip == NORMAL else NORMAL)


# -- text form, for JSON tilesets and UI --------------------------------------


def format_h(socket: HSocket) -> str:
    if socket.flip == SYMMETRIC:
        return "%ds" % socket.base
    if socket.flip == FLIPPED:
        return "%df" % socket.base
    return str(socket.base)


def format_v(socket: VSocket) -> str:
    if socket.rot == INVARIANT:
        return "v%di" % socket.base
    if socket.rot in _HALF:
        return "v%dh%d" % (socket.base, 0 if socket.rot == HALF_A else 1)
    return "v%d_%d" % (socket.base, socket.rot)


def parse_h(text: str) -> HSocket:
    text = text.strip()
    if not text:
        raise ValueError("empty horizontal socket")
    if text.endswith("s"):
        return HSocket(int(text[:-1]), SYMMETRIC)
    if text.endswith("f"):
        return HSocket(int(text[:-1]), FLIPPED)
    return HSocket(int(text), NORMAL)


def parse_v(text: str) -> VSocket:
    text = text.strip()
    if not text.startswith("v"):
        raise ValueError("vertical socket must start with 'v': %r" % text)
    body = text[1:]
    if body.endswith("i"):
        return VSocket(int(body[:-1]), INVARIANT)
    if "h" in body:
        base, _, phase = body.partition("h")
        if phase not in ("0", "1"):
            raise ValueError("half-turn phase must be 0 or 1: %r" % text)
        return VSocket(int(base), HALF_A if phase == "0" else HALF_B)
    if "_" not in body:
        raise ValueError("vertical socket needs a rotation index or 'i': %r" % text)
    base, _, rot = body.partition("_")
    index = int(rot)
    if not 0 <= index <= 3:
        raise ValueError("vertical rotation index must be 0-3: %r" % text)
    return VSocket(int(base), index)
