"""Which grid *vertices* are inside a building -- Townscaper's own formulation.

The occupancy lives on the base grid's vertices, not on its faces.  A vertex
column is filled to some height, and a cell's geometry follows from the states
of its four corners.  That one change is what produces the Townscaper look, and
the reason is worth spelling out.

Take a single filled vertex ``v`` with every neighbour empty.  Split each cell
into four quarters, one per corner, and call a quarter *solid* when its corner
is.  Then in every cell touching ``v`` exactly one quarter is solid, and the
boundary of that quarter inside the cell is an L running from one edge midpoint,
through the cell centre, to the next.  Glue those L's across the cells around
``v`` and they close into a **loop of wall enclosing the vertex** -- a small
room, from one click.  Face-based occupancy cannot do this: it puts walls on
cell edges, so the smallest building is a whole cell and walls land on the grid
rather than inside it.

Two properties fall out of the same argument, and the tileset depends on both:

* **Walls only ever cross a cell edge at its midpoint.**  Inside a cell, wall
  runs from an edge midpoint to the centre.  Both cells sharing an edge agree on
  the midpoint, so the wall welds with no socket negotiation at all.
* **Two cells sharing an edge never disagree.**  The edge's two grid vertices
  are the same two vertices for both, so whatever one cell concludes about them
  the other concludes too.  Consistency is a property of the field, not
  something the solver has to enforce.

Columns are filled from the ground up: ``height[v]`` levels, no floating blocks.
That is what the game does, and it collapses the geometry enormously -- the mask
of solid corners can only shrink going up, so a floor is never needed above
level 0 and every place the mask shrinks is exactly a roof.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .lattice import CellLattice
from .rng import as_rng

#: Corner states, in the order the tileset keys its geometry off.
CORNER_AIR = 0
#: Solid here, empty in the level above -- so this corner carries roof.
CORNER_ROOF = 1
#: Solid here and in the level above -- the building continues upward.
CORNER_BODY = 2

NUM_CORNER_STATES = 3


class Occupancy:
    """Per-vertex column heights over a :class:`~core.lattice.CellLattice`.

    ``height[v]`` is how many levels of vertex column ``v`` are inside a
    building; 0 means open ground.  Everything else here is derived.
    """

    __slots__ = ("lattice", "height", "shore")

    def __init__(self, lattice: CellLattice, height: Optional[Sequence[int]] = None) -> None:
        self.lattice = lattice
        count = lattice.mesh.num_vertices
        # The outermost ring of vertices is shoreline and never fills.  This is
        # an invariant of the type rather than a convention, because a solid
        # vertex on the grid boundary would need wall along the *outer* edge of
        # its cells -- and there is no neighbouring cell there to weld to, nor
        # any side socket that could describe it.  Enforcing it here means the
        # solver can never be handed a field that has no solution.
        self.shore = frozenset(lattice.mesh.boundary_vertices())
        if height is None:
            self.height: List[int] = [0] * count
        else:
            if len(height) != count:
                raise ValueError(
                    "height has %d entries, the grid has %d vertices"
                    % (len(height), count)
                )
            self.height = [self._clamp(v, h) for v, h in enumerate(height)]

    def _clamp(self, vertex: int, value: int) -> int:
        if vertex in self.shore:
            return 0
        return max(0, min(self.lattice.levels, int(value)))

    def can_fill(self, vertex: int) -> bool:
        """False for shoreline vertices, which never take a building."""
        return vertex not in self.shore

    # -- the field ----------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return len(self.height)

    def is_solid(self, vertex: int, level: int) -> bool:
        """Is vertex column ``vertex`` inside a building at ``level``?"""
        return level < self.height[vertex]

    def set_height(self, vertex: int, levels: int) -> None:
        """Set a column's height.  Shoreline vertices clamp to 0 -- see the class."""
        self.height[vertex] = self._clamp(vertex, levels)

    def fill(self, vertex: int, levels: int = 1) -> None:
        """Mark a vertex as inside a building, ``levels`` storeys tall."""
        self.set_height(vertex, levels)

    def clear(self, vertex: int) -> None:
        self.height[vertex] = 0

    def solid_vertices(self) -> List[int]:
        return [v for v, h in enumerate(self.height) if h > 0]

    def max_height(self) -> int:
        return max(self.height) if self.height else 0

    # -- what the tileset asks for ------------------------------------------

    def solid_mask(self, face: int, level: int) -> int:
        """4-bit mask of this face's corners that are solid at ``level``.

        Bit ``d`` is the corner at the start of the face's local edge ``d``,
        which is the frame the whole tileset and lattice already work in.
        """
        corners = self.lattice.face_corners[face]
        mask = 0
        for d in range(4):
            if level < self.height[corners[d]]:
                mask |= 1 << d
        return mask

    def corner_states(self, face: int, level: int) -> Tuple[int, int, int, int]:
        """Per-corner ``CORNER_*`` state for one cell.

        This is the cell's entire structural identity.  Because column heights
        are monotone, ``solid`` can only shrink going up, so a corner is one of
        exactly three things and there is never a partial floor to model.
        """
        corners = self.lattice.face_corners[face]
        out = []
        for d in range(4):
            top = self.height[corners[d]]
            if level >= top:
                out.append(CORNER_AIR)
            elif level + 1 >= top:
                out.append(CORNER_ROOF)
            else:
                out.append(CORNER_BODY)
        return (out[0], out[1], out[2], out[3])

    def cell_key(self, face: int, level: int) -> int:
        """``corner_states`` packed base 3, which is how tiles are looked up."""
        corners = self.lattice.face_corners[face]
        key = 0
        for d in range(3, -1, -1):
            top = self.height[corners[d]]
            if level >= top:
                state = CORNER_AIR
            elif level + 1 >= top:
                state = CORNER_ROOF
            else:
                state = CORNER_BODY
            key = key * NUM_CORNER_STATES + state
        return key

    def is_empty_cell(self, face: int, level: int) -> bool:
        return self.solid_mask(face, level) == 0

    def built_faces(self) -> List[int]:
        """Faces with at least one solid corner, i.e. that carry any building."""
        return [
            f
            for f in range(self.lattice.num_faces)
            if self.solid_mask(f, 0) != 0
        ]

    def stats(self) -> Dict[str, float]:
        solid = self.solid_vertices()
        total = len(self.height) or 1
        heights = [self.height[v] for v in solid]
        return {
            "solid_vertices": len(solid),
            "vertex_share": len(solid) / total,
            "mean_height": (sum(heights) / len(heights)) if heights else 0.0,
            "max_height": max(heights) if heights else 0,
            "built_faces": len(self.built_faces()),
        }


def pack_key(states: Sequence[int]) -> int:
    """Pack four ``CORNER_*`` states base 3, corner 0 least significant."""
    key = 0
    for state in reversed(tuple(states)):
        key = key * NUM_CORNER_STATES + state
    return key


def unpack_key(key: int) -> Tuple[int, int, int, int]:
    out = []
    for _ in range(4):
        out.append(key % NUM_CORNER_STATES)
        key //= NUM_CORNER_STATES
    return (out[0], out[1], out[2], out[3])


def all_keys() -> List[int]:
    """Every structurally possible cell, all ``3^4`` of them.

    Not every combination of four independent states is reachable in principle
    -- but every one of them *is* reachable here, because the four corners are
    four independent vertex columns.  So the tileset enumerates the lot rather
    than trying to be clever about which can occur.
    """
    return list(range(NUM_CORNER_STATES**4))


def vertex_neighbors(lattice: CellLattice) -> List[List[int]]:
    """Adjacency over the base grid's vertices, for smoothing the field."""
    mesh = lattice.mesh
    return [
        [mesh.head(h) for h in mesh.circulate_vertex(v)]
        for v in range(mesh.num_vertices)
    ]


def generate(
    lattice: CellLattice,
    seed: int = 0,
    density: float = 0.4,
    mean_height: float = 3.0,
    variation: float = 1.0,
    smoothing: int = 4,
) -> Occupancy:
    """A district-coherent occupancy field.

    Built the same way the old per-face height field was, and for the same
    reason: smoothing the noise over the grid before ranking gives a town with
    tall quarters and open squares rather than salt-and-pepper towers, and
    assigning by *rank* makes ``density`` the exact share of vertices filled
    whatever shape the noise happened to take.

    ``density`` is now a share of **vertices**, not of plots, and the two are
    not interchangeable: a vertex fills the quarter of each cell around it, so
    a given share of vertices touches rather more than that share of cells.
    """
    rng = as_rng(seed).sub("occupancy")
    count = lattice.mesh.num_vertices
    values = [rng.random() for _ in range(count)]

    adjacency = vertex_neighbors(lattice)
    for _ in range(max(0, smoothing)):
        nxt = []
        for v in range(count):
            total = values[v]
            for u in adjacency[v]:
                total += values[u]
            nxt.append(total / (1 + len(adjacency[v])))
        values = nxt

    occupancy = Occupancy(lattice)
    # Rank only over what can actually be filled, so density stays the exact
    # share of buildable vertices rather than silently losing the shoreline.
    buildable = [v for v in range(count) if occupancy.can_fill(v)]
    order = sorted(buildable, key=lambda v: values[v])
    empty = int(round(len(order) * (1.0 - min(1.0, max(0.0, density)))))
    filled = order[empty:]
    span = max(1, len(filled) - 1)
    ceiling = lattice.levels
    for rank, v in enumerate(filled):
        t = (rank / span) - 0.5
        height = mean_height + t * variation * mean_height * 2.0
        occupancy.set_height(v, min(ceiling, max(1, int(round(height)))))
    return occupancy


def single(lattice: CellLattice, vertex: int, levels: int = 1) -> Occupancy:
    """One filled vertex.  The smallest building the model can express."""
    occupancy = Occupancy(lattice)
    occupancy.fill(vertex, levels)
    return occupancy


def from_heights(lattice: CellLattice, heights: Sequence[int]) -> Occupancy:
    return Occupancy(lattice, heights)
