"""Advancing-front quad grid generation, ring formulation.

Classical paving (Blacker & Stephenson; White & Kinney) glues one element at a
time onto the front, which is where its two notorious failure modes come from:
the front can reach a state where every vertex sits at the maximum valence and
no legal move exists at all, and repeated growth in one region spirals into a
"swiss roll" whose elements relax to near-zero area.

This module closes the *entire front in one pass* instead.  Two consequences
fall out:

* Every front vertex is a fresh vertex created by the previous ring, so the
  front never accumulates a mix of near-saturated valences.  There is no
  deadlock state to reach.
* Growth is concentric by construction, so there is no spiral.

Topology is decided first and geometry comes entirely from relaxation
(:mod:`core.relax`), so the patch stays a topological disk and no geometric
front-collision test is ever needed.

The valence bound is structural rather than a cleanup pass.  A front vertex
carries ``p``, the number of faces already incident to it, and the ring adds
``k`` more, closing it at valence ``p + k``.  Legal ops are filtered so that
``p + k`` lands in ``[3, 5]``:

======  ==================================  =========
op      faces added ``k``                   front Δn
======  ==================================  =========
close   1                                   -2
row     2                                    0
fan     3                                   +2
dfan    4                                   +4
======  ==================================  =========

``Δn`` is always even, so front-length parity looks after itself -- as it must,
since ``B = 4F - 2*E_interior`` makes the boundary of any quad mesh even.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .halfedge import HalfEdgeMesh
from .rng import Rng, as_rng

#: op code == number of faces the op adds at the front vertex
OP_CLOSE = 1
OP_ROW = 2
OP_FAN = 3
OP_DFAN = 4

MIN_FRONT = 6

#: Sampling weights for target valence 3, 4, 5.  Heavily biased to 4: the share
#: of irregular vertices sets a hard ceiling on how square the relaxed cells can
#: get, because five quads meeting at a valence-5 vertex have to split 360
#: degrees five ways.  Around 10% irregular reads as organic without turning
#: mushy.
DEFAULT_VALENCE_WEIGHTS = (1.0, 40.0, 1.0)


def weights_for_irregularity(amount: float) -> Tuple[float, float, float]:
    """Map a 0..1 "irregularity" dial onto valence sampling weights.

    0 gives an almost fully regular grid (squareness ~0.95, but visibly griddy),
    1 gives a heavily irregular one (squareness ~0.85, organic but soft).
    """
    amount = min(1.0, max(0.0, amount))
    return (1.0, 4.0 + (1.0 - amount) ** 2 * 200.0, 1.0)


class GrowthError(RuntimeError):
    """The front reached a state the generator refuses to continue from."""


def _legal_k_range(p: int) -> Tuple[int, int]:
    """Ops that close a vertex with ``p`` faces into valence ``[3, 5]``."""
    return (max(OP_CLOSE, 3 - p), min(OP_DFAN, 5 - p))


class _Builder:
    """Mesh under construction, plus the per-vertex incident-face counter.

    ``pcount`` is maintained incrementally rather than derived from the mesh
    because the half-edge map has no boundary half-edges until ``finalize()``,
    so vertex circulation is not available mid-growth.
    """

    __slots__ = ("mesh", "pcount")

    def __init__(self) -> None:
        self.mesh = HalfEdgeMesh()
        self.pcount: List[int] = []

    def add_vertex(self, x: float, y: float) -> int:
        v = self.mesh.add_vertex(x, y)
        self.pcount.append(0)
        return v

    def add_face(self, verts: Sequence[int]) -> int:
        f = self.mesh.add_face(verts)
        for v in verts:
            self.pcount[v] += 1
        return f


def _seed_block(b: _Builder, edge: float) -> List[int]:
    """A 2x2 block of quads.  Returns its boundary as a CCW front.

    Starting from a single quad would give every seed vertex ``p == 1``, and a
    2x2 block instead hands the first ring the same ``p in {1, 2}`` mix every
    later ring sees -- one less special case.
    """
    ids = [[b.add_vertex((i - 1) * edge, (j - 1) * edge) for j in range(3)] for i in range(3)]
    for i in range(2):
        for j in range(2):
            b.add_face([ids[i][j], ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]])
    return [
        ids[0][0], ids[1][0], ids[2][0], ids[2][1],
        ids[2][2], ids[1][2], ids[0][2], ids[0][1],
    ]


def _outward_normals(b: _Builder, front: Sequence[int]) -> List[Tuple[float, float]]:
    """Unit outward normal at each front vertex.

    The front runs counter-clockwise with the interior on its left, so the
    outward direction is to the right of travel: ``(dx, dy) -> (dy, -dx)``.
    """
    n = len(front)
    vx, vy = b.mesh.vx, b.mesh.vy
    out: List[Tuple[float, float]] = []
    for i in range(n):
        prev = front[i - 1]
        cur = front[i]
        nxt = front[(i + 1) % n]
        nx = ny = 0.0
        for a, c in ((prev, cur), (cur, nxt)):
            dx = vx[c] - vx[a]
            dy = vy[c] - vy[a]
            length = math.hypot(dx, dy)
            if length > 1e-12:
                nx += dy / length
                ny += -dx / length
        length = math.hypot(nx, ny)
        if length < 1e-12:
            # Degenerate corner; fall back to pointing away from the centroid.
            nx, ny = vx[cur], vy[cur]
            length = math.hypot(nx, ny) or 1.0
        out.append((nx / length, ny / length))
    return out


def _choose_ops(
    p: Sequence[int],
    goal_length: int,
    rng: Rng,
    valence_weights: Sequence[float],
) -> List[int]:
    """Pick an op per front vertex, honouring valence, adjacency, and length."""
    n = len(p)
    ranges = [_legal_k_range(pi) for pi in p]
    ops: List[int] = []
    for i in range(n):
        lo, hi = ranges[i]
        if lo > hi:
            raise GrowthError(
                "front vertex %d has %d faces, which cannot close into [3, 5]" % (i, p[i])
            )
        target = rng.weighted_choice((3, 4, 5), valence_weights)
        ops.append(min(hi, max(lo, target - p[i])))

    _fit_length(ops, ranges, n, goal_length, rng)
    _repair(ops, ranges, n)
    return ops


def _fit_length(
    ops: List[int],
    ranges: Sequence[Tuple[int, int]],
    n: int,
    goal_length: int,
    rng: Rng,
) -> None:
    """Nudge ops until the ring lands near ``goal_length``.

    ``n' = n + 2 * (sum(ops) - 2n)``, so steering the whole ring is just
    steering one integer sum.
    """
    goal_sum = 2 * n + (goal_length - n) // 2
    order = list(range(n))

    for _ in range(8 * n + 32):
        current = sum(ops)
        if current == goal_sum:
            return
        step = 1 if current < goal_sum else -1
        rng.shuffle(order)
        moved = False
        for i in order:
            lo, hi = ranges[i]
            nxt = ops[i] + step
            if lo <= nxt <= hi:
                ops[i] = nxt
                moved = True
                break
        if not moved:
            return  # every vertex is pinned; take what the valence bound allows


def _repair(ops: List[int], ranges: Sequence[Tuple[int, int]], n: int) -> None:
    """Fix op combinations the ring emitter cannot represent.

    Two of them exist:

    * **Adjacent closes.**  A close at ``i`` covers front edges ``e[i-1]`` and
      ``e[i]`` with one quad, so neighbouring closes would both claim ``e[i]``
      and put two faces on one side of an edge.
    * **close-row-close.**  A close forces its neighbour's outer vertex to be
      the close's apex.  Closes on both sides of a row would force that row's
      two outer vertices -- which a row requires to be the *same* vertex -- to
      be two different apexes.  Widening the middle to a fan gives it the two
      distinct spokes it needs, with a wedge spanning the gap.
    """
    for _ in range(4):
        changed = False
        for i in range(n):
            j = (i + 1) % n
            if ops[i] == OP_CLOSE and ops[j] == OP_CLOSE:
                ops[j] = OP_ROW  # a row is legal for every reachable p
                changed = True
        for i in range(n):
            if ops[i] != OP_ROW:
                continue
            if ops[i - 1] == OP_CLOSE and ops[(i + 1) % n] == OP_CLOSE:
                lo, hi = ranges[i]
                if hi >= OP_FAN:
                    ops[i] = OP_FAN
                else:
                    ops[(i + 1) % n] = OP_ROW
                changed = True
        if not changed:
            return


def _grow_ring(
    b: _Builder,
    front: List[int],
    ops: Sequence[int],
    edge: float,
    spread: float,
) -> List[int]:
    """Emit one ring of quads and return the new front."""
    n = len(front)
    normals = _outward_normals(b, front)
    vx, vy = b.mesh.vx, b.mesh.vy

    # Outer vertex on each side of every front vertex.  L[i] borders the quad
    # over e[i-1]; R[i] borders the quad over e[i].
    left: List[Optional[int]] = [None] * n
    right: List[Optional[int]] = [None] * n

    # Closes first: each one allocates a single apex that doubles as the outer
    # vertex of both neighbours, which is exactly what pulls the front in.
    for i in range(n):
        if ops[i] != OP_CLOSE:
            continue
        v = front[i]
        nx, ny = normals[i]
        apex = b.add_vertex(vx[v] + nx * edge, vy[v] + ny * edge)
        right[i - 1] = apex
        left[(i + 1) % n] = apex

    # Everything else fans out from its own vertex.
    arcs: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        k = ops[i]
        if k == OP_CLOSE:
            continue
        spokes_needed = k - 1
        v = front[i]
        # 2*s - 1 new boundary vertices: s spokes with a wedge apex between
        # each consecutive pair.
        angles = _arc_angles(2 * spokes_needed - 1, spread)
        origin = (vx[v], vy[v], normals[i][0], normals[i][1], edge)

        if spokes_needed == 1:
            shared = left[i] if left[i] is not None else right[i]
            if shared is None:
                shared = _place(b, origin, angles[0])
            left[i] = right[i] = shared
            arcs[i] = [shared]
            continue

        if left[i] is None:
            left[i] = _place(b, origin, angles[0])
        if right[i] is None:
            right[i] = _place(b, origin, angles[-1])

        spokes = [left[i]]
        for s in range(1, spokes_needed - 1):
            spokes.append(_place(b, origin, angles[2 * s]))
        spokes.append(right[i])

        arc: List[int] = [spokes[0]]
        for s in range(spokes_needed - 1):
            apex = _place(b, origin, angles[2 * s + 1])
            b.add_face([v, spokes[s], apex, spokes[s + 1]])
            arc.append(apex)
            arc.append(spokes[s + 1])
        arcs[i] = arc

    # Close quads.  CCW order puts the front edges in reverse, since the new
    # quad sits on the right of the front's direction of travel.
    for i in range(n):
        if ops[i] != OP_CLOSE:
            continue
        b.add_face([front[(i + 1) % n], front[i], front[i - 1], right[i - 1]])

    # One quad per front edge not already swallowed by a close.
    for i in range(n):
        j = (i + 1) % n
        if ops[i] == OP_CLOSE or ops[j] == OP_CLOSE:
            continue
        b.add_face([front[i], right[i], left[j], front[j]])

    new_front: List[int] = []
    for arc in arcs:
        for v in arc:
            if not new_front or new_front[-1] != v:
                new_front.append(v)
    while len(new_front) > 1 and new_front[0] == new_front[-1]:
        new_front.pop()
    return new_front


def _place(b: _Builder, origin: Tuple[float, float, float, float, float], angle: float) -> int:
    """Add a vertex one ``edge`` out from ``origin``, rotated by ``angle``."""
    x, y, nx, ny, edge = origin
    ca, sa = math.cos(angle), math.sin(angle)
    return b.add_vertex(x + (nx * ca - ny * sa) * edge, y + (nx * sa + ny * ca) * edge)


def _arc_angles(slots: int, spread: float) -> List[float]:
    if slots <= 1:
        return [0.0]
    half = spread * 0.5
    step = spread / (slots - 1)
    return [-half + step * i for i in range(slots)]


def _ring_goal(ring: int, edge_scale: float) -> int:
    """Boundary vertices wanted at ring ``ring``.

    Ring ``r`` sits at radius ``r * edge``, so a disk wants a circumference of
    ``2*pi*r`` edges.  Rounded to even because the boundary of a quad mesh
    cannot be odd.
    """
    target = int(round(2.0 * math.pi * ring * edge_scale))
    if target % 2:
        target += 1
    return max(MIN_FRONT, target)


def grow(
    rings: int = 8,
    seed: int = 0,
    edge: float = 1.0,
    density: float = 1.0,
    spread: float = 0.9,
    valence_weights: Sequence[float] = DEFAULT_VALENCE_WEIGHTS,
) -> HalfEdgeMesh:
    """Grow a quad disk for ``rings`` rings and return the finalized mesh.

    Positions are a rough outward offset only; run :func:`core.relax.relax` to
    get a usable embedding.
    """
    if rings < 1:
        raise ValueError("rings must be at least 1")
    rng = as_rng(seed).sub("frontgrow")
    b = _Builder()
    front = _seed_block(b, edge)

    for ring in range(2, rings + 1):
        if len(front) < MIN_FRONT:
            raise GrowthError("front shrank to %d vertices" % len(front))
        p = [b.pcount[v] for v in front]
        goal = _ring_goal(ring, density)
        ops = _choose_ops(p, goal, rng, valence_weights)
        front = _grow_ring(b, front, ops, edge, spread)

    return b.mesh.finalize()


def generate(
    rings: int = 8,
    seed: int = 0,
    edge: float = 1.0,
    density: float = 1.0,
    spread: float = 0.9,
    valence_weights: Sequence[float] = DEFAULT_VALENCE_WEIGHTS,
    attempts: int = 8,
) -> HalfEdgeMesh:
    """:func:`grow` plus a validate-and-reseed safety net.

    The ring formulation should not be able to violate its own invariants, but
    "should not" is not "cannot", so a broken mesh is retried with a fresh seed
    rather than handed downstream where it would surface as a baffling tileset
    or relaxation bug.
    """
    base = as_rng(seed)
    last: List[str] = []
    for attempt in range(attempts):
        trial_seed = base.seed if attempt == 0 else base.sub("retry%d" % attempt).seed
        try:
            mesh = grow(
                rings=rings,
                seed=trial_seed,
                edge=edge,
                density=density,
                spread=spread,
                valence_weights=valence_weights,
            )
        except (GrowthError, ValueError) as exc:
            last = [str(exc)]
            continue
        problems = mesh.check_topology()
        problems.extend(mesh.check_valence())
        gb = mesh.gauss_bonnet()
        if gb != 4:
            problems.append("Gauss-Bonnet index is %d, expected 4" % gb)
        if not problems:
            return mesh
        last = problems
    raise GrowthError(
        "front growth failed after %d attempts; last problems: %s"
        % (attempts, "; ".join(last[:5]))
    )
