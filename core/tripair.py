"""Base grid by triangle pairing -- the construction Townscaper itself uses.

Four stages, of which only the middle two are interesting:

1. **Triangulate.**  Take a hexagonal patch of the regular triangular lattice.
2. **Pair.**  Match adjacent triangles into quads.  The matching does not have
   to be perfect; whatever is left over stays a triangle.
3. **Subdivide.**  Ortho-subdivide every face: an ``n``-gon becomes ``n`` quads
   around its centroid.  This is what makes the result all-quad *regardless* of
   how stage 2 went, which is exactly why stage 2 can be a plain random
   matching with no completeness requirement.
4. **Relax.**  Pull the quads toward squares (:mod:`core.relax`).

Compared with the ring growth in :mod:`core.frontgrow` this trades a valence
guarantee for a much more even embedding.  Front growth decides topology first
and leaves geometry entirely to Tutte; here the lattice hands over positions
that are already fold-free and almost uniform, so **the Tutte pass is skipped**
-- running it would pin the outline to a circle and throw away the one thing
this construction is good at.

Valence bookkeeping is the whole difficulty, so it is worth spelling out.  After
stage 3 a vertex's valence depends only on what it was before:

=====================  ==========================================
vertex                 valence after subdivision
=====================  ==========================================
original lattice       unchanged (one midpoint per incident edge)
edge midpoint          4 interior, 3 on the boundary
face centroid          3 for a leftover triangle, 4 for a quad
=====================  ==========================================

So midpoints and centroids can never break the ``[3, 5]`` bound, and the only
vertices that can are original lattice ones.  An interior lattice vertex starts
at valence 6 and each pairing across one of its edges drops it by one; at most
three of its six triangles can pair off across it, so the range is ``[3, 6]``.
Valence 6 is the single failure case, and it means something very specific:

    A vertex keeps valence 6 exactly when **none** of its six incident edges
    was paired across -- which forces every one of its six triangles to have
    been paired across its *opposite* edge instead.

That characterisation is what makes :func:`repair_valence` correct.  Undoing
one of those pairings restores an edge that does not touch the vertex, so the
vertex's own valence is untouched, and the two freed triangles can then be
paired with each other across an edge that does.

A plain random matching leaves valence 6 on roughly 0.7% of interior vertices.
Preferring edges whose endpoints still have a high valence (``bias``) takes
that to 0.1%, and the repair pass clears the rest.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .halfedge import HalfEdgeMesh, NonManifoldError
from .rng import Rng, as_rng

#: Row spacing of the triangular lattice, i.e. ``sin(60 degrees)``.
ROW_HEIGHT = math.sqrt(3.0) / 2.0

#: A regular hexagon of circumradius 1 and a disk of this radius have equal
#: area, so rounding the outline off keeps the patch size roughly constant.
_EQUAL_AREA_RADIUS = math.sqrt(3.0 * math.sqrt(3.0) / (2.0 * math.pi))

Vec2 = Tuple[float, float]
Tri = Tuple[int, int, int]
Edge = Tuple[int, int]


class PairingError(RuntimeError):
    """Raised when the lattice cannot be turned into a usable patch."""


def _key(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


# -- stage 1: the triangular lattice ---------------------------------------


def coast_radius(coast: float, seed: "int | Rng" = 0):
    """A radius function ``theta -> radius`` in units of the patch radius.

    ``coast`` is one dial doing two things in sequence, because they are two
    stages of the same idea -- how far the outline departs from the stamped
    hexagon the lattice hands over:

    * up to 0.5 it rounds the hexagon off toward an equal-area disk;
    * from 0 upward it adds a low-frequency wobble, so the coastline is never a
      polygon.

    The rounding half is deliberately the smaller effect, because there is not
    much of it to have: a hexagon and a disk of the same area differ by only
    about 9% in radius, so on a lattice this coarse the shape change is worth
    barely one ring.  The wobble is what actually stops a town looking stamped,
    and unlike a per-vertex jitter it is smooth in ``theta``, so it moves the
    coastline rather than fraying it.
    """
    coast = min(1.0, max(0.0, coast))
    rng = as_rng(seed).sub("coast")
    round_amount = min(1.0, coast * 2.0)
    wobble = 0.20 * coast
    harmonics = [
        (2, rng.uniform(0.0, 2.0 * math.pi), 1.0),
        (3, rng.uniform(0.0, 2.0 * math.pi), 0.6),
        (5, rng.uniform(0.0, 2.0 * math.pi), 0.35),
    ]
    norm = sum(amp for _, _, amp in harmonics)

    def radius(theta: float) -> float:
        # Hexagon with corners on the axial directions: the flat side sits at
        # ROW_HEIGHT and the corners fall out at 1.
        wedge = math.fmod(theta, math.pi / 3.0)
        if wedge < 0.0:
            wedge += math.pi / 3.0
        hexagon = ROW_HEIGHT / math.cos(wedge - math.pi / 6.0)
        base = hexagon + (_EQUAL_AREA_RADIUS - hexagon) * round_amount
        if wobble <= 0.0:
            return base
        noise = sum(amp * math.sin(k * theta + phase) for k, phase, amp in harmonics)
        return base * (1.0 + wobble * noise / norm)

    return radius


def hex_triangles(
    rings: int,
    coast: float = 0.0,
    seed: "int | Rng" = 0,
) -> Tuple[List[Vec2], List[Tri]]:
    """A patch of the triangular lattice, ``rings`` cells from centre to corner.

    Axial coordinates ``(q, r)`` embed as ``(q + r/2, r * ROW_HEIGHT)``, the
    usual equilateral layout.  Both triangles of a rhombus are wound
    counter-clockwise, matching :class:`~core.halfedge.HalfEdgeMesh`.

    At ``coast == 0`` the patch is exactly the hexagon the lattice gives; above
    that :func:`coast_radius` reshapes the outline, and :func:`prune` cleans up
    whatever debris the reshaping leaves behind.
    """
    if rings < 1:
        raise ValueError("rings must be at least 1, got %d" % rings)

    index: Dict[Tuple[int, int], int] = {}
    verts: List[Vec2] = []
    limit = float(rings)
    plain = coast <= 0.0
    radius = None if plain else coast_radius(coast, seed)

    def inside(q: int, r: int) -> bool:
        if plain:
            return (abs(q) + abs(r) + abs(q + r)) * 0.5 <= limit + 1e-9
        x = q + r * 0.5
        y = r * ROW_HEIGHT
        dist = math.hypot(x, y)
        if dist < 1e-9:
            return True
        return dist <= limit * radius(math.atan2(y, x)) + 1e-9

    def vid(q: int, r: int) -> int:
        k = (q, r)
        got = index.get(k)
        if got is None:
            got = len(verts)
            verts.append((q + r * 0.5, r * ROW_HEIGHT))
            index[k] = got
        return got

    tris: List[Tri] = []
    for q in range(-rings - 2, rings + 2):
        for r in range(-rings - 2, rings + 2):
            if inside(q, r) and inside(q + 1, r) and inside(q, r + 1):
                tris.append((vid(q, r), vid(q + 1, r), vid(q, r + 1)))
            if inside(q + 1, r) and inside(q + 1, r + 1) and inside(q, r + 1):
                tris.append((vid(q + 1, r), vid(q + 1, r + 1), vid(q, r + 1)))

    tris = prune(tris)
    if not tris:
        raise PairingError("no triangles survived; rings=%d is too small" % rings)
    return compact(verts, tris)


def compact(verts: Sequence[Vec2], tris: Sequence[Tri]) -> Tuple[List[Vec2], List[Tri]]:
    """Drop vertices no surviving triangle refers to, renumbering the rest.

    The lattice scan mints a vertex the moment any candidate triangle mentions
    it, so carving and pruning leave stragglers behind.  They are invisible
    until :meth:`~core.halfedge.HalfEdgeMesh.check_topology` calls them isolated
    and generation fails its own validation, so they get cleared here at the one
    point where the surviving triangles are known.
    """
    remap: Dict[int, int] = {}
    kept: List[Vec2] = []
    out: List[Tri] = []
    for tri in tris:
        renumbered = []
        for v in tri:
            got = remap.get(v)
            if got is None:
                got = len(kept)
                remap[v] = got
                kept.append(verts[v])
            renumbered.append(got)
        out.append((renumbered[0], renumbered[1], renumbered[2]))
    return kept, out


def triangle_edges(tris: Sequence[Tri]) -> Dict[Edge, List[int]]:
    """``{undirected edge: incident triangle indices}``."""
    table: Dict[Edge, List[int]] = {}
    for t, tri in enumerate(tris):
        for i in range(3):
            table.setdefault(_key(tri[i], tri[(i + 1) % 3]), []).append(t)
    return table


def prune(tris: Sequence[Tri]) -> List[Tri]:
    """Trim a triangle set down to a clean topological disk.

    Carving a lattice with a distance test can leave three kinds of debris, and
    all three break :meth:`~core.halfedge.HalfEdgeMesh.finalize` or the disk
    assumption downstream: detached islands, ears hanging off by a single edge,
    and pinch vertices where two fans touch at a point.  Each pass removes the
    worst offenders and the next re-checks, since removing an ear can expose a
    pinch and vice versa.
    """
    kept = list(tris)
    for _ in range(64):
        before = len(kept)
        kept = _largest_component(kept)
        kept = _drop_ears(kept)
        kept = _drop_pinches(kept)
        if len(kept) == before or not kept:
            break
    return kept


def _largest_component(tris: List[Tri]) -> List[Tri]:
    if not tris:
        return tris
    table = triangle_edges(tris)
    adj: List[List[int]] = [[] for _ in tris]
    for owners in table.values():
        if len(owners) == 2:
            a, b = owners
            adj[a].append(b)
            adj[b].append(a)
    seen = [False] * len(tris)
    best: List[int] = []
    for start in range(len(tris)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        group = []
        while stack:
            t = stack.pop()
            group.append(t)
            for u in adj[t]:
                if not seen[u]:
                    seen[u] = True
                    stack.append(u)
        if len(group) > len(best):
            best = group
    return [tris[t] for t in sorted(best)]


def _drop_ears(tris: List[Tri]) -> List[Tri]:
    """Remove triangles attached by fewer than two shared edges."""
    table = triangle_edges(tris)
    shared = [0] * len(tris)
    for owners in table.values():
        if len(owners) == 2:
            shared[owners[0]] += 1
            shared[owners[1]] += 1
    if len(tris) <= 2:
        return tris
    return [tri for t, tri in enumerate(tris) if shared[t] >= 2]


def _fans_around(
    tris: Sequence[Tri],
    table: Dict[Edge, List[int]],
    vertex: int,
    owners: Sequence[int],
) -> List[List[int]]:
    """Group ``vertex``'s incident triangles into fans.

    Two of them are in the same fan when they share an edge *at* the vertex --
    sharing the opposite edge does not connect them around it.  A well-formed
    interior vertex gives one fan; more than one means a pinch.
    """
    members = set(owners)
    seen: set = set()
    fans: List[List[int]] = []
    for start in owners:
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        fan = []
        while stack:
            t = stack.pop()
            fan.append(t)
            tri = tris[t]
            for i in range(3):
                a, b = tri[i], tri[(i + 1) % 3]
                if vertex != a and vertex != b:
                    continue
                for other in table[_key(a, b)]:
                    if other in members and other not in seen:
                        seen.add(other)
                        stack.append(other)
        fans.append(fan)
    return fans


def _drop_pinches(tris: List[Tri]) -> List[Tri]:
    """Keep only the largest fan around any vertex touched by several fans.

    A vertex whose incident triangles form two separate fans pinches the patch
    at a point.  ``finalize()`` rejects that outright (two outgoing boundary
    half-edges from one vertex), so it has to go before the mesh is built.
    """
    table = triangle_edges(tris)
    at_vertex: Dict[int, List[int]] = {}
    for t, tri in enumerate(tris):
        for v in tri:
            at_vertex.setdefault(v, []).append(t)

    doomed = set()
    for v, owners in at_vertex.items():
        if len(owners) < 2:
            continue
        fans = _fans_around(tris, table, v, owners)
        if len(fans) > 1:
            keep = max(fans, key=len)
            for group in fans:
                if group is not keep:
                    doomed.update(group)

    if not doomed:
        return tris
    return [tri for t, tri in enumerate(tris) if t not in doomed]


# -- stage 2: pair triangles into quads ------------------------------------


class _Matching:
    """Mutable state of the triangle matching, so the repair can undo moves."""

    __slots__ = ("tris", "table", "valence", "boundary", "neighbours", "partner", "on")

    def __init__(self, tris: Sequence[Tri], table: Dict[Edge, List[int]]) -> None:
        self.tris = tris
        self.table = table
        self.valence: Dict[int, int] = {}
        self.boundary: set = set()
        self.neighbours: List[List[Tuple[Edge, int]]] = [[] for _ in tris]
        for edge, owners in table.items():
            a, b = edge
            self.valence[a] = self.valence.get(a, 0) + 1
            self.valence[b] = self.valence.get(b, 0) + 1
            if len(owners) == 2:
                t1, t2 = owners
                self.neighbours[t1].append((edge, t2))
                self.neighbours[t2].append((edge, t1))
            else:
                self.boundary.add(a)
                self.boundary.add(b)
        self.partner: List[int] = [-1] * len(tris)
        self.on: List[Optional[Edge]] = [None] * len(tris)

    def free(self, t: int) -> bool:
        return self.partner[t] == -1

    def link(self, edge: Edge, t1: int, t2: int) -> None:
        if self.partner[t1] != -1 or self.partner[t2] != -1:
            raise PairingError("pairing triangles %d and %d, one is taken" % (t1, t2))
        self.partner[t1] = t2
        self.partner[t2] = t1
        self.on[t1] = self.on[t2] = edge
        self.valence[edge[0]] -= 1
        self.valence[edge[1]] -= 1

    def unlink(self, t: int) -> int:
        """Undo ``t``'s pairing and return the triangle it was paired with."""
        other = self.partner[t]
        if other == -1:
            raise PairingError("triangle %d is not paired" % t)
        edge = self.on[t]
        self.partner[t] = self.partner[other] = -1
        self.on[t] = self.on[other] = None
        self.valence[edge[0]] += 1
        self.valence[edge[1]] += 1
        return other


def pair_triangles(
    tris: Sequence[Tri],
    seed: "int | Rng" = 0,
    bias: float = 1.0,
    share: float = 1.0,
    repair: bool = True,
) -> List[Sequence[int]]:
    """Match adjacent triangles into quads; unmatched triangles pass through.

    ``bias`` weights the matching toward edges whose endpoints still carry a
    high valence.  At 0 this is the plain shuffled matching, which is the
    reference behaviour; raising it makes the pass actively work valence 6 down
    rather than leaving it to chance.  Since valences are integers and the
    tie-breaking jitter lives in ``[0, 1)``, any ``bias >= 1`` is strict
    valence-first ordering.

    ``share`` keeps only that fraction of the matching, undoing the rest at
    random.  Every triangle left over subdivides into three quads meeting at a
    valence-3 centre, so this is the dial that sets how irregular the grid
    looks -- and it is the *only* one that really does, because the pairing
    order barely moves the valence mix (8.3%/6.0% valence 3/5 at ``bias`` 1
    against 8.3%/7.2% at 0).  Undoing is measured from the full matching rather
    than stopping the greedy early, so the number is exact.

    Pushing ``share`` below about 0.5 backfires: with that many vertices left
    at valence 6 the repair pass ends up doing the pairing itself, and it pairs
    only where it must, which comes out *more* regular than the greedy.

    Returns faces in counter-clockwise order, quads and triangles mixed.
    """
    base = as_rng(seed)
    rng = base.sub("pair")
    state = _Matching(tris, triangle_edges(tris))
    valence = state.valence

    internal = [(edge, owners) for edge, owners in state.table.items() if len(owners) == 2]
    jitter = {edge: rng.random() for edge, _ in internal}

    def score(edge: Edge) -> float:
        return bias * (valence[edge[0]] + valence[edge[1]]) + jitter[edge]

    # Lazy heap: an entry goes stale once either endpoint's valence moves, so
    # it is re-scored and pushed back rather than the whole queue rebuilt.
    heap = [
        (-score(edge), valence[edge[0]] + valence[edge[1]], edge, owners[0], owners[1])
        for edge, owners in internal
    ]
    heapq.heapify(heap)
    while heap:
        _, snapshot, edge, t1, t2 = heapq.heappop(heap)
        if not (state.free(t1) and state.free(t2)):
            continue
        live = valence[edge[0]] + valence[edge[1]]
        if live != snapshot:
            heapq.heappush(heap, (-score(edge), live, edge, t1, t2))
            continue
        state.link(edge, t1, t2)

    if share < 1.0:
        # partner[t] > t picks each pair up exactly once.
        pairs = [t for t in range(len(tris)) if state.partner[t] > t]
        drop = int(round((1.0 - min(1.0, max(0.0, share))) * len(pairs)))
        if drop:
            unpair = as_rng(seed).sub("unpair")
            unpair.shuffle(pairs)
            for t in pairs[:drop]:
                state.unlink(t)

    if repair:
        repair_valence(state)

    return _assemble_faces(state)


def repair_valence(state: "_Matching", max_valence: int = 5, rounds: int = 8) -> int:
    """Drive any interior vertex above ``max_valence`` back into range.

    See the module docstring for why one step per vertex suffices: such a
    vertex has *every* incident triangle paired across its opposite edge, so
    undoing one of those pairings cannot raise the vertex's own valence, and
    the two triangles it frees are adjacent across an edge that does touch it.
    Undoing does bump the two endpoints of the restored edge, which is why this
    runs a few rounds rather than one.  Boundary vertices are left alone --
    only interior valence is constrained.
    """
    at_vertex: Dict[int, List[Edge]] = {}
    for edge, owners in state.table.items():
        if len(owners) == 2:
            at_vertex.setdefault(edge[0], []).append(edge)
            at_vertex.setdefault(edge[1], []).append(edge)

    valence = state.valence
    fixed = 0
    for _ in range(rounds):
        offenders = [
            v
            for v, val in valence.items()
            if val > max_valence and v not in state.boundary
        ]
        if not offenders:
            break
        for v in offenders:
            if valence[v] <= max_valence:
                continue
            # Prefer an edge needing no undo, then one, then two; break ties on
            # how close the restored edges push their own endpoints to the
            # limit, so a repair here does not just move the problem along.
            best = None
            for edge in at_vertex.get(v, ()):
                t1, t2 = state.table[edge]
                undo = 0
                damage = 0
                for t in (t1, t2):
                    if not state.free(t):
                        undo += 1
                        a, b = state.on[t]
                        damage = max(damage, valence[a] + 1, valence[b] + 1)
                rank = (undo, damage)
                if best is None or rank < best[0]:
                    best = (rank, edge, t1, t2)
            if best is None:
                continue
            _, edge, t1, t2 = best
            orphans = [state.unlink(t) for t in (t1, t2) if not state.free(t)]
            state.link(edge, t1, t2)
            # Only now that the repair itself is committed may the orphans look
            # for new partners -- otherwise one of them could grab t1 or t2 and
            # the repair would have nothing left to pair.
            for orphan in orphans:
                _repair_orphan(state, orphan)
            fixed += 1
    return fixed


def _repair_orphan(state: "_Matching", orphan: int) -> None:
    """Re-pair a triangle freed by the repair, if a neighbour is going spare.

    Leaving it alone is perfectly legal -- a stray triangle just subdivides
    into three quads around a valence-3 centre -- so this takes an opportunity,
    it never forces one.
    """
    if not state.free(orphan):
        return
    best = None
    for edge, other in state.neighbours[orphan]:
        if not state.free(other):
            continue
        rank = state.valence[edge[0]] + state.valence[edge[1]]
        if best is None or rank > best[0]:
            best = (rank, edge, other)
    if best is not None:
        _, edge, other = best
        state.link(edge, orphan, other)


def _assemble_faces(state: "_Matching") -> List[Sequence[int]]:
    """Emit one face per triangle or matched pair, wound counter-clockwise."""
    tris = state.tris
    faces: List[Sequence[int]] = []
    done = [False] * len(tris)
    for t, tri in enumerate(tris):
        if done[t]:
            continue
        done[t] = True
        other = state.partner[t]
        if other == -1:
            faces.append(tri)
            continue
        done[other] = True
        ea, eb = state.on[t]
        # Rotate the triangle so the shared edge runs u -> v.  The far corner
        # of the partner then slots in between them, and the quad inherits the
        # triangle's winding for free.
        offset = -1
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            if (a, b) == (ea, eb) or (a, b) == (eb, ea):
                offset = i
                break
        if offset < 0:
            raise PairingError("triangle %d does not carry its own pairing edge" % t)
        u, v, rest = tri[offset], tri[(offset + 1) % 3], tri[(offset + 2) % 3]
        apex = next(x for x in tris[other] if x != u and x != v)
        faces.append((u, apex, v, rest))
    return faces


# -- stage 3: ortho subdivision --------------------------------------------


def ortho_subdivide(verts: Sequence[Vec2], faces: Sequence[Sequence[int]]) -> HalfEdgeMesh:
    """Split every ``n``-gon into ``n`` quads around its centroid.

    The Catmull-Clark topological step without the smoothing, so the positions
    stay exactly on the lattice.  Faces come out wound the same way they went
    in, which :meth:`~core.halfedge.HalfEdgeMesh.add_face` verifies.
    """
    mesh = HalfEdgeMesh()
    for x, y in verts:
        mesh.add_vertex(x, y)

    midpoints: Dict[Edge, int] = {}

    def midpoint(a: int, b: int) -> int:
        k = _key(a, b)
        got = midpoints.get(k)
        if got is None:
            got = mesh.add_vertex(
                (mesh.vx[a] + mesh.vx[b]) * 0.5, (mesh.vy[a] + mesh.vy[b]) * 0.5
            )
            midpoints[k] = got
        return got

    for face in faces:
        n = len(face)
        if n < 3:
            raise PairingError("face with %d corners cannot be subdivided" % n)
        centre = mesh.add_vertex(
            sum(mesh.vx[v] for v in face) / n, sum(mesh.vy[v] for v in face) / n
        )
        for i in range(n):
            corner = face[i]
            mesh.add_face(
                [
                    corner,
                    midpoint(corner, face[(i + 1) % n]),
                    centre,
                    midpoint(face[(i - 1) % n], corner),
                ]
            )
    return mesh.finalize()


# -- the whole pipeline ----------------------------------------------------


def share_for_irregularity(amount: float) -> float:
    """Map a 0..1 irregularity dial onto :func:`pair_triangles`'s ``share``.

    Only the top half of the range is used, because below ``share`` 0.5 the
    repair pass takes over the pairing and the trend reverses.  Measured over
    six seeds at 9 rings, interior valence 3 / 5 shares:

    ======  ========  ========  ==========
    dial    share     val 3/5   squareness
    ======  ========  ========  ==========
    0.0     1.00      8% / 6%     0.83
    0.5     0.75     13% / 10%    0.80
    1.0     0.50     15% / 12%    0.79
    ======  ========  ========  ==========
    """
    return 1.0 - 0.5 * min(1.0, max(0.0, amount))


def build(
    rings: int = 6,
    seed: "int | Rng" = 0,
    bias: float = 1.0,
    share: float = 1.0,
    coast: float = 0.35,
    repair: bool = True,
) -> HalfEdgeMesh:
    """Stages 1 to 3.  Geometry is still the raw lattice; relax it separately."""
    verts, tris = hex_triangles(rings, coast=coast, seed=seed)
    faces = pair_triangles(tris, seed=seed, bias=bias, share=share, repair=repair)
    return ortho_subdivide(verts, faces)


def generate(
    rings: int = 6,
    seed: int = 0,
    edge: float = 1.0,
    bias: float = 1.0,
    share: float = 1.0,
    coast: float = 0.35,
    attempts: int = 6,
) -> HalfEdgeMesh:
    """:func:`build` plus a validate-and-reseed net, then scaled to ``edge``.

    The repair pass clears valence 6 on every seed measured, but "measured" is
    not "proved", so a mesh that fails its own invariants is retried with a
    fresh seed instead of being handed downstream to surface later as a
    baffling tileset or relaxation bug.
    """
    base = as_rng(seed)
    last: List[str] = []
    for attempt in range(attempts):
        trial = base.seed if attempt == 0 else base.sub("retry%d" % attempt).seed
        try:
            mesh = build(rings=rings, seed=trial, bias=bias, share=share, coast=coast)
        except (PairingError, NonManifoldError, ValueError) as exc:
            last = [str(exc)]
            continue
        problems = mesh.check_topology()
        problems.extend(mesh.check_valence())
        gb = mesh.gauss_bonnet()
        if gb != 4:
            problems.append("Gauss-Bonnet index is %d, expected 4" % gb)
        if not problems:
            _rescale(mesh, edge)
            return mesh
        last = problems
    raise PairingError(
        "triangle pairing failed after %d attempts; last problems: %s"
        % (attempts, "; ".join(last[:5]))
    )


def _rescale(mesh: HalfEdgeMesh, edge: float) -> None:
    """Centre on the origin and scale so the mean edge is ``edge``."""
    nv = mesh.num_vertices
    if not nv:
        return
    cx = sum(mesh.vx) / nv
    cy = sum(mesh.vy) / nv
    current = mesh.mean_edge_length()
    scale = (edge / current) if current > 1e-12 else 1.0
    for v in range(nv):
        mesh.vx[v] = (mesh.vx[v] - cx) * scale
        mesh.vy[v] = (mesh.vy[v] - cy) * scale
