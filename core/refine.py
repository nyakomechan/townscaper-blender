"""Cell subdivision by chord insertion, for varying plot sizes.

This is an aesthetic knob, not a way to even out cell areas -- for that see
``uniformity`` in :mod:`core.relax`, which is measurably better at it.
Subdividing targets the wrong tail of the distribution: the largest cell is
only about 3.7x the mean while a third of cells sit below half of it, and a
quarter-split cannot grow anything.

**Why chords, and not "split the big faces".**  A quad face whose edges carry
an odd number of hanging nodes cannot be filled with quads at all: the boundary
of any quad mesh is even, since ``B = 4F - 2*E_interior``.  So a lone face
split into four with its neighbours left alone is not merely awkward, it is
impossible.

Requiring every face to have an even number of subdivided edges is exactly the
cycle-space condition on the dual graph, so the conforming refinements of a
quad mesh *are* its dual cycles -- chords.  Restricting further to chords that
run straight through each face (entering by edge ``i``, leaving by ``i+2``)
buys the property this module depends on:

* every new vertex has valence 4,
* **no existing vertex changes valence at all.**

So the 3-5 valence bound the rest of the pipeline relies on is preserved by
construction, with nothing to check afterwards.  A chord that turned a corner
would add 1 to an original corner's valence and could push a valence-5 vertex
to 6.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .halfedge import BOUNDARY, HalfEdgeMesh
from .rng import as_rng


def opposite_in_face(mesh: HalfEdgeMesh, h: int) -> int:
    """The half-edge across the quad from ``h``."""
    return mesh.he_next[mesh.he_next[h]]


def trace_chord(mesh: HalfEdgeMesh, start: int) -> List[int]:
    """The chord through half-edge ``start``, as one half-edge per crossed edge.

    A chord crossing a face subdivides *two* of its edges -- the one it enters
    by and the one it leaves by -- so a run of ``n`` faces crosses ``n + 1``
    edges, or exactly ``n`` when the chord closes into a loop.

    Steps by ``h -> twin(opposite_in_face(h))``: cross the face, then cross into
    the neighbour.  Stops on returning to the start or on reaching the boundary;
    an open chord is then walked backwards as well, so the whole thing comes
    back rather than the half beyond the starting edge.
    """
    if mesh.he_face[start] == BOUNDARY:
        start = mesh.he_twin[start]

    forward: List[int] = [start]
    visited = {min(start, mesh.he_twin[start])}
    h = start
    closed = False
    while True:
        exit_he = opposite_in_face(mesh, h)
        key = min(exit_he, mesh.he_twin[exit_he])
        if key in visited:
            closed = True
            break
        visited.add(key)
        forward.append(exit_he)
        nxt = mesh.he_twin[exit_he]
        if mesh.he_face[nxt] == BOUNDARY:
            break
        h = nxt

    if closed:
        return forward

    backward: List[int] = []
    h = start
    while True:
        twin = mesh.he_twin[h]
        if mesh.he_face[twin] == BOUNDARY:
            break
        prev = opposite_in_face(mesh, twin)
        key = min(prev, mesh.he_twin[prev])
        if key in visited:
            break
        visited.add(key)
        backward.append(prev)
        h = prev

    backward.reverse()
    return backward + forward


def chord_edges(mesh: HalfEdgeMesh, chord: Sequence[int]) -> List[int]:
    """The undirected edges a chord subdivides, one representative half-edge each."""
    out: List[int] = []
    seen = set()
    for h in chord:
        key = min(h, mesh.he_twin[h])
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def find_chords(mesh: HalfEdgeMesh) -> List[List[int]]:
    """Every chord of the mesh, each returned once."""
    chords: List[List[int]] = []
    claimed = set()
    for h in range(mesh.num_half_edges):
        if mesh.he_face[h] == BOUNDARY:
            continue
        key = min(h, mesh.he_twin[h])
        if key in claimed:
            continue
        chord = trace_chord(mesh, h)
        for edge in chord_edges(mesh, chord):
            claimed.add(edge)
        chords.append(chord)
    return chords


def chord_area(mesh: HalfEdgeMesh, chord: Sequence[int]) -> float:
    """Mean area of the faces a chord passes through.

    This is what "split the widest cells" turns into once the refinement has to
    be a chord: pick the chords running through the roomiest faces.
    """
    faces = set()
    for h in chord:
        face = mesh.he_face[h]
        if face != BOUNDARY:
            faces.add(face)
        twin_face = mesh.he_face[mesh.he_twin[h]]
        if twin_face != BOUNDARY:
            faces.add(twin_face)
    if not faces:
        return 0.0
    return sum(mesh.signed_area(f) for f in faces) / len(faces)


def _midpoint(mesh: HalfEdgeMesh, h: int) -> Tuple[float, float]:
    a = mesh.he_origin[h]
    b = mesh.head(h)
    return ((mesh.vx[a] + mesh.vx[b]) * 0.5, (mesh.vy[a] + mesh.vy[b]) * 0.5)


def insert_chords(mesh: HalfEdgeMesh, chords: Sequence[Sequence[int]]) -> HalfEdgeMesh:
    """Subdivide along ``chords``, returning a new mesh.

    :class:`~core.halfedge.HalfEdgeMesh` has no incremental editing, so this
    re-emits every face through ``add_face`` and ``finalize`` -- which also
    means the winding check runs over the result for free.
    """
    if not chords:
        return mesh

    split_edges = set()
    for chord in chords:
        split_edges.update(chord_edges(mesh, chord))

    out = HalfEdgeMesh()
    for v in range(mesh.num_vertices):
        out.add_vertex(mesh.vx[v], mesh.vy[v])

    # One midpoint vertex per subdivided edge, keyed by the canonical half-edge.
    midpoints: Dict[int, int] = {}
    for key in sorted(split_edges):
        x, y = _midpoint(mesh, key)
        midpoints[key] = out.add_vertex(x, y)

    def midpoint_of(h: int) -> Optional[int]:
        return midpoints.get(min(h, mesh.he_twin[h]))

    for f in range(mesh.num_faces):
        hes = mesh.face_half_edges(f)
        corners = [mesh.he_origin[h] for h in hes]
        mids = [midpoint_of(h) for h in hes]
        count = sum(1 for m in mids if m is not None)

        if count == 0:
            out.add_face(corners)
            continue

        if count == 2:
            first = next(i for i, m in enumerate(mids) if m is not None)
            other = next(i for i in range(4) if i != first and mids[i] is not None)
            if (other - first) % 4 != 2:
                raise ValueError(
                    "face %d has subdivided edges %d and %d, which are adjacent; "
                    "only straight chords are supported" % (f, first, other)
                )
            # Bisect: the cut runs between the two midpoints.
            a, b = first, other
            out.add_face([corners[a], mids[a], mids[b], corners[(b + 1) % 4]])
            out.add_face([mids[a], corners[(a + 1) % 4], corners[b], mids[b]])
            continue

        if count == 4:
            # Two chords cross here; a centre vertex makes four quads.
            cx, cy = mesh.face_centroid(f)
            centre = out.add_vertex(cx, cy)
            for i in range(4):
                out.add_face([corners[i], mids[i], centre, mids[(i - 1) % 4]])
            continue

        raise ValueError(
            "face %d has %d subdivided edges; a quad face needs an even number "
            "and only 0, 2 or 4 are representable" % (f, count)
        )

    return out.finalize()


def refine(
    mesh: HalfEdgeMesh,
    amount: float = 0.0,
    seed: int = 0,
    mode: str = "widest",
) -> HalfEdgeMesh:
    """Insert a share of the mesh's chords, returning a new mesh.

    ``amount`` is the fraction of available chords to use.  ``mode`` picks
    which: ``"widest"`` takes the chords through the roomiest faces, which is
    what "subdivide the big cells" becomes once the refinement has to be a
    chord; ``"random"`` samples them uniformly.

    Chords are allowed to cross.  A face two chords pass through is quartered
    rather than halved, and that mix of untouched, halved and quartered cells is
    the point -- it is what gives plots their variety.  Forbidding crossings
    would also make ``amount`` saturate around 0.4, since past that every
    remaining chord meets one already chosen.
    """
    if amount <= 0.0:
        return mesh

    chords = find_chords(mesh)
    if not chords:
        return mesh

    order = list(range(len(chords)))
    rng = as_rng(seed).sub("refine")
    if mode == "random":
        rng.shuffle(order)
    else:
        # Jitter the ranking slightly so equal-area chords do not always come
        # out in mesh order, which would make the result look mechanical.
        order.sort(key=lambda i: -(chord_area(mesh, chords[i]) * (1.0 + rng.jitter(0.05))))

    wanted = int(round(len(chords) * min(1.0, max(0.0, amount))))
    return insert_chords(mesh, [chords[i] for i in order[:wanted]])


def refined_face_count(mesh: HalfEdgeMesh, chords: Sequence[Sequence[int]]) -> int:
    """How many faces :func:`insert_chords` will produce.  Used by tests."""
    split_edges = set()
    for chord in chords:
        split_edges.update(chord_edges(mesh, chord))
    total = 0
    for f in range(mesh.num_faces):
        count = sum(
            1
            for h in mesh.face_half_edges(f)
            if min(h, mesh.he_twin[h]) in split_edges
        )
        total += {0: 1, 2: 2, 4: 4}[count]
    return total
