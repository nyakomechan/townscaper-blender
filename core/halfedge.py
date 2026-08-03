"""Half-edge planar map used as the base grid for the whole pipeline.

Storage is index-based parallel arrays rather than objects: pure-Python object
graphs are slow and memory-hungry at the sizes involved, and integer indices
make the WFC and mesh-build stages trivial to key off.

Boundary half-edges are materialised in :meth:`HalfEdgeMesh.finalize`, so after
finalisation ``twin`` is total -- every half-edge has an opposite.  Boundary
half-edges carry ``face == BOUNDARY``.  This makes vertex circulation and
boundary-loop traversal uniform instead of riddled with ``-1`` checks.

Orientation is load-bearing downstream: the ``s``/``f`` socket convention in
:mod:`core.sockets` encodes exactly the mirror relationship between the two
faces sharing an edge, and the closed-form best-fit-square in :mod:`core.relax`
lands on a different (much worse) optimum if a face is wound backwards.  So
:meth:`add_face` rejects a directed edge being used twice, which is precisely
the condition that catches inconsistent winding at construction time.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

BOUNDARY = -1

#: Interior vertices of a quad mesh are required to land in this inclusive
#: range.  The ring formulation in :mod:`core.frontgrow` guarantees it by
#: construction; :func:`check_valence` verifies it.
MIN_INTERIOR_VALENCE = 3
MAX_INTERIOR_VALENCE = 5


class NonManifoldError(ValueError):
    """Raised when a face would make the map non-manifold or inconsistently wound."""


class HalfEdgeMesh:
    """A 2D half-edge mesh.  Faces are wound counter-clockwise."""

    __slots__ = (
        "vx",
        "vy",
        "v_out",
        "he_origin",
        "he_next",
        "he_prev",
        "he_twin",
        "he_face",
        "f_he",
        "_edge_map",
        "_finalized",
    )

    def __init__(self) -> None:
        self.vx: List[float] = []
        self.vy: List[float] = []
        # One outgoing half-edge per vertex.  After finalize() this is the
        # boundary half-edge for boundary vertices, which makes "walk the
        # boundary starting here" a one-liner.
        self.v_out: List[int] = []

        self.he_origin: List[int] = []
        self.he_next: List[int] = []
        self.he_prev: List[int] = []
        self.he_twin: List[int] = []
        self.he_face: List[int] = []

        self.f_he: List[int] = []

        self._edge_map: dict = {}
        self._finalized = False

    # -- construction -------------------------------------------------------

    @property
    def finalized(self) -> bool:
        return self._finalized

    def add_vertex(self, x: float, y: float) -> int:
        self.vx.append(float(x))
        self.vy.append(float(y))
        self.v_out.append(-1)
        return len(self.vx) - 1

    def add_face(self, verts: Sequence[int]) -> int:
        """Append a face given its vertices in counter-clockwise order."""
        if self._finalized:
            raise RuntimeError("cannot add faces after finalize()")
        n = len(verts)
        if n < 3:
            raise ValueError("a face needs at least 3 vertices, got %d" % n)
        if len(set(verts)) != n:
            raise NonManifoldError("face repeats a vertex: %r" % (tuple(verts),))

        f = len(self.f_he)
        base = len(self.he_origin)

        for i in range(n):
            a = verts[i]
            b = verts[(i + 1) % n]
            if (a, b) in self._edge_map:
                # The same directed edge twice means two faces traverse the
                # shared edge in the same direction, i.e. one of them is wound
                # backwards.  Refusing here is much cheaper than debugging the
                # mirrored sockets and inverted quads it causes later.
                raise NonManifoldError(
                    "directed edge (%d, %d) used twice -- inconsistent winding" % (a, b)
                )

        for i in range(n):
            a = verts[i]
            h = base + i
            self.he_origin.append(a)
            self.he_next.append(base + (i + 1) % n)
            self.he_prev.append(base + (i - 1) % n)
            self.he_twin.append(-1)
            self.he_face.append(f)
            if self.v_out[a] == -1:
                self.v_out[a] = h

        for i in range(n):
            a = verts[i]
            b = verts[(i + 1) % n]
            h = base + i
            self._edge_map[(a, b)] = h
            opp = self._edge_map.get((b, a), -1)
            if opp != -1:
                self.he_twin[h] = opp
                self.he_twin[opp] = h

        self.f_he.append(base)
        return f

    def finalize(self) -> "HalfEdgeMesh":
        """Materialise boundary half-edges and link them into loops."""
        if self._finalized:
            return self

        unpaired = [h for h in range(len(self.he_origin)) if self.he_twin[h] == -1]

        # Create one boundary half-edge per unpaired interior half-edge.  It
        # runs the other way, so its origin is the head of the interior one.
        boundary_out: dict = {}
        for h in unpaired:
            a = self.he_origin[self.he_next[h]]  # head of h
            b = len(self.he_origin)
            self.he_origin.append(a)
            self.he_next.append(-1)
            self.he_prev.append(-1)
            self.he_twin.append(h)
            self.he_face.append(BOUNDARY)
            self.he_twin[h] = b
            if a in boundary_out:
                # Two boundary half-edges leaving one vertex means the vertex
                # pinches two boundary loops together; the map is not a surface
                # with boundary at that point.
                raise NonManifoldError(
                    "vertex %d has more than one outgoing boundary half-edge" % a
                )
            boundary_out[a] = b

        # next() along the boundary: from b, hop to the boundary half-edge
        # leaving b's head.
        for a, b in boundary_out.items():
            head = self.he_origin[self.he_twin[b]]
            nxt = boundary_out.get(head, -1)
            if nxt == -1:
                raise NonManifoldError(
                    "boundary loop is broken at vertex %d" % head
                )
            self.he_next[b] = nxt
            self.he_prev[nxt] = b

        # Prefer the boundary half-edge as v_out so boundary walks start right.
        for a, b in boundary_out.items():
            self.v_out[a] = b

        self._finalized = True
        return self

    # -- basic queries ------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return len(self.vx)

    @property
    def num_faces(self) -> int:
        return len(self.f_he)

    @property
    def num_half_edges(self) -> int:
        return len(self.he_origin)

    @property
    def num_edges(self) -> int:
        return len(self.he_origin) // 2 if self._finalized else -1

    def head(self, h: int) -> int:
        """Destination vertex of half-edge ``h``."""
        return self.he_origin[self.he_next[h]]

    def is_boundary_edge(self, h: int) -> bool:
        return self.he_face[h] == BOUNDARY or self.he_face[self.he_twin[h]] == BOUNDARY

    def is_boundary_vertex(self, v: int) -> bool:
        for h in self.circulate_vertex(v):
            if self.he_face[h] == BOUNDARY:
                return True
        return False

    def face_half_edges(self, f: int) -> List[int]:
        start = self.f_he[f]
        out = [start]
        h = self.he_next[start]
        while h != start:
            out.append(h)
            h = self.he_next[h]
        return out

    def face_vertices(self, f: int) -> List[int]:
        return [self.he_origin[h] for h in self.face_half_edges(f)]

    def circulate_vertex(self, v: int) -> Iterator[int]:
        """Yield every outgoing half-edge of ``v``.

        Requires :meth:`finalize`, since the walk hops through twins.
        """
        start = self.v_out[v]
        if start == -1:
            return
        h = start
        while True:
            yield h
            h = self.he_next[self.he_twin[h]]
            if h == start:
                return

    def valence(self, v: int) -> int:
        """Number of edges incident to ``v``."""
        return sum(1 for _ in self.circulate_vertex(v))

    def face_count(self, v: int) -> int:
        """Number of faces incident to ``v`` (boundary loops do not count)."""
        return sum(
            1 for h in self.circulate_vertex(v) if self.he_face[h] != BOUNDARY
        )

    def vertex_faces(self, v: int) -> List[int]:
        return [
            self.he_face[h]
            for h in self.circulate_vertex(v)
            if self.he_face[h] != BOUNDARY
        ]

    def boundary_loops(self) -> List[List[int]]:
        """All boundary loops as lists of vertices in traversal order."""
        seen = set()
        loops: List[List[int]] = []
        for h in range(len(self.he_origin)):
            if self.he_face[h] != BOUNDARY or h in seen:
                continue
            loop = []
            cur = h
            while cur not in seen:
                seen.add(cur)
                loop.append(self.he_origin[cur])
                cur = self.he_next[cur]
            loops.append(loop)
        return loops

    def boundary_vertices(self) -> List[int]:
        out: List[int] = []
        for loop in self.boundary_loops():
            out.extend(loop)
        return out

    def interior_vertices(self) -> List[int]:
        on_boundary = set(self.boundary_vertices())
        return [v for v in range(len(self.vx)) if v not in on_boundary]

    # -- geometry -----------------------------------------------------------

    def position(self, v: int) -> Tuple[float, float]:
        return (self.vx[v], self.vy[v])

    def set_position(self, v: int, x: float, y: float) -> None:
        self.vx[v] = float(x)
        self.vy[v] = float(y)

    def signed_area(self, f: int) -> float:
        """Shoelace area; positive when the face is wound counter-clockwise."""
        vs = self.face_vertices(f)
        vx, vy = self.vx, self.vy
        total = 0.0
        n = len(vs)
        for i in range(n):
            a = vs[i]
            b = vs[(i + 1) % n]
            total += vx[a] * vy[b] - vx[b] * vy[a]
        return 0.5 * total

    def face_centroid(self, f: int) -> Tuple[float, float]:
        vs = self.face_vertices(f)
        n = len(vs)
        sx = sy = 0.0
        for v in vs:
            sx += self.vx[v]
            sy += self.vy[v]
        return (sx / n, sy / n)

    def edge_length(self, h: int) -> float:
        a = self.he_origin[h]
        b = self.head(h)
        dx = self.vx[b] - self.vx[a]
        dy = self.vy[b] - self.vy[a]
        return (dx * dx + dy * dy) ** 0.5

    def mean_edge_length(self) -> float:
        if not self._finalized:
            raise RuntimeError("mean_edge_length() requires finalize()")
        total = 0.0
        count = 0
        for h in range(len(self.he_origin)):
            if h < self.he_twin[h]:  # visit each undirected edge once
                total += self.edge_length(h)
                count += 1
        return total / count if count else 0.0

    def bounds(self) -> Tuple[float, float, float, float]:
        if not self.vx:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(self.vx), min(self.vy), max(self.vx), max(self.vy))

    # -- invariants ---------------------------------------------------------

    def gauss_bonnet(self) -> int:
        """``sum_interior(4 - val) + sum_boundary(3 - val)``.

        A discrete Gauss-Bonnet / index identity: for any quad-meshed disk this
        is exactly 4, regardless of how the mesh was built.  It is a far
        stronger check than boundary parity (which cannot be violated at all,
        since ``B = 4F - 2*E_interior``), and it catches whole classes of
        construction bugs in one number.

        Its corollary constrains the design: an all-valence-4 interior forces a
        combinatorially rectangular patch, so a round organic blob *requires*
        scattered valence-3/5 interior vertices.
        """
        on_boundary = set(self.boundary_vertices())
        total = 0
        for v in range(len(self.vx)):
            val = self.valence(v)
            if val == 0:
                continue
            total += (3 - val) if v in on_boundary else (4 - val)
        return total

    def check_topology(self, face_size: int = 4) -> List[str]:
        """Structural problems, as human-readable strings.  Empty means clean."""
        problems: List[str] = []
        nh = len(self.he_origin)

        for h in range(nh):
            t = self.he_twin[h]
            if t == -1:
                problems.append("half-edge %d has no twin (missing finalize?)" % h)
                continue
            if t == h:
                problems.append("half-edge %d is its own twin" % h)
                continue
            if self.he_twin[t] != h:
                problems.append("twin of twin of %d is %d" % (h, self.he_twin[t]))
            if self.he_origin[t] != self.head(h):
                problems.append("twin %d of %d does not start at its head" % (t, h))
            if self.he_prev[self.he_next[h]] != h:
                problems.append("prev(next(%d)) != %d" % (h, h))
            if self.he_next[self.he_prev[h]] != h:
                problems.append("next(prev(%d)) != %d" % (h, h))
            if self.he_face[self.he_next[h]] != self.he_face[h]:
                problems.append("half-edge %d and its next disagree on face" % h)

        for f in range(len(self.f_he)):
            hs = self.face_half_edges(f)
            if len(hs) != face_size:
                problems.append(
                    "face %d has %d sides, expected %d" % (f, len(hs), face_size)
                )
            if len(set(self.he_origin[h] for h in hs)) != len(hs):
                problems.append("face %d repeats a vertex" % f)

        for v in range(len(self.vx)):
            if self.v_out[v] == -1:
                problems.append("vertex %d is isolated" % v)
                continue
            spokes = list(self.circulate_vertex(v))
            if any(self.he_origin[h] != v for h in spokes):
                problems.append("circulation around vertex %d leaves the vertex" % v)
            if len(spokes) != len(set(spokes)):
                problems.append("circulation around vertex %d repeats" % v)

        return problems

    def check_valence(
        self,
        min_valence: int = MIN_INTERIOR_VALENCE,
        max_valence: int = MAX_INTERIOR_VALENCE,
    ) -> List[str]:
        """Interior valences outside ``[min, max]``, plus interior doublets.

        Interior valence-2 vertices (doublets) get their own message because
        they also destroy 3-connectivity, which is what Tutte's theorem needs
        for the relaxation in :mod:`core.relax` to be guaranteed fold-free.
        """
        problems: List[str] = []
        on_boundary = set(self.boundary_vertices())
        for v in range(len(self.vx)):
            if v in on_boundary:
                continue
            val = self.valence(v)
            if val == 2:
                problems.append("interior vertex %d is a doublet (valence 2)" % v)
            elif val < min_valence or val > max_valence:
                problems.append(
                    "interior vertex %d has valence %d, outside [%d, %d]"
                    % (v, val, min_valence, max_valence)
                )
        return problems

    def check_geometry(self) -> List[str]:
        """Faces that are inverted or degenerate in the current embedding."""
        problems: List[str] = []
        for f in range(len(self.f_he)):
            area = self.signed_area(f)
            if area <= 0.0:
                problems.append("face %d has non-positive area %.6g" % (f, area))
        return problems

    def check_all(self, face_size: int = 4) -> List[str]:
        problems = self.check_topology(face_size=face_size)
        if problems:
            # Valence and geometry checks assume a walkable structure.
            return problems
        problems.extend(self.check_valence())
        problems.extend(self.check_geometry())
        gb = self.gauss_bonnet()
        if gb != 4:
            problems.append("Gauss-Bonnet index is %d, expected 4" % gb)
        return problems

    def valence_histogram(self) -> dict:
        """``{valence: count}`` over interior vertices only."""
        hist: dict = {}
        on_boundary = set(self.boundary_vertices())
        for v in range(len(self.vx)):
            if v in on_boundary:
                continue
            val = self.valence(v)
            hist[val] = hist.get(val, 0) + 1
        return hist


def quad_grid(nx: int, ny: int, spacing: float = 1.0) -> HalfEdgeMesh:
    """A regular ``nx`` x ``ny`` quad grid.  Handy as a test fixture."""
    mesh = HalfEdgeMesh()
    ids = [
        [mesh.add_vertex(i * spacing, j * spacing) for j in range(ny + 1)]
        for i in range(nx + 1)
    ]
    for i in range(nx):
        for j in range(ny):
            mesh.add_face(
                [ids[i][j], ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]]
            )
    return mesh.finalize()
