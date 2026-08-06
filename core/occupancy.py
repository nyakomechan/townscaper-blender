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

A column is a **bitmask**, one bit per level, so it can have gaps: that is what
an arch, a bridge or a tunnel is.  The obvious cheaper model -- a single height,
filled from the ground up -- was what this started as, and it is worth being
precise about what lifting it costs, because the answer is *one corner state*.

With gaps allowed, the surface between a cell and the one above it exists in two
cases rather than one: solid below and air above is a **roof**, and air below
and solid above is a **soffit**, the ceiling of the passage.  Both are drawn by
the *lower* cell, which is why a corner only ever has to know what is here and
what is above, never what is below.  Four states, not eight:

* nothing here, nothing above -- :data:`CORNER_AIR`
* solid, air above -- :data:`CORNER_ROOF`
* solid, solid above -- :data:`CORNER_BODY`
* air, solid above -- :data:`CORNER_UNDER`

The vertical sockets fall out of the same choice and become *more* correct.
A cell says upward "this is the solid mask of the level above me" and downward
"this is my own solid mask", and those two are the same set seen from either
side, so they agree for **any** field.  The old pair said upward "the corners I
have that carry on up", which agrees with the cell above only when nothing new
appears -- a monotone column.  Monotonicity was therefore not a convention here
but a consequence of the socket algebra, and replacing one mask with the other
is the whole of removing it.  For a column that does start at the ground the two
masks are identical, so nothing about an existing town changes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .lattice import CellLattice
from .rng import as_rng
from .sockets import (
    FLIPPED,
    NORMAL,
    SYMMETRIC,
    HSocket,
    VSocket,
    rotation_class,
)

#: Corner states, in the order the tileset keys its geometry off.  Air stays 0
#: so that ``AAAA`` is still key 0 and an empty cell still packs to nothing.
CORNER_AIR = 0
#: Solid here, empty in the level above -- so this corner carries roof.
CORNER_ROOF = 1
#: Solid here and in the level above -- the building continues upward.
CORNER_BODY = 2
#: Empty here, solid in the level above -- so this corner carries the soffit
#: that closes the building's underside.  This is the state an arch, a bridge
#: or a tunnel is made of, and the only one added to make them expressible.
CORNER_UNDER = 3

NUM_CORNER_STATES = 4

#: Single letters for the states, so a tile can be named or tagged by its
#: corners: ``"RAAA"`` is a roofed corner 0 with the rest empty.
STATE_LETTERS = {
    CORNER_AIR: "A",
    CORNER_ROOF: "R",
    CORNER_BODY: "B",
    CORNER_UNDER: "U",
}
LETTER_STATES = {letter: state for state, letter in STATE_LETTERS.items()}


#: ``_STATE[here][above]``.  The whole four-state model, as a lookup.
_STATE = (
    (CORNER_AIR, CORNER_UNDER),
    (CORNER_ROOF, CORNER_BODY),
)


class Occupancy:
    """Per-vertex column masks over a :class:`~core.lattice.CellLattice`.

    ``column[v]`` has bit *L* set when level *L* of vertex column ``v`` is
    inside a building.  A mask rather than a height because the gaps are the
    point: a column with a hole in it is an arch, and one with a hole at the
    bottom is a tunnel.  Everything else here is derived.
    """

    __slots__ = ("lattice", "column", "shore", "_ceiling")

    def __init__(self, lattice: CellLattice, column: Optional[Sequence[int]] = None) -> None:
        self.lattice = lattice
        count = lattice.mesh.num_vertices
        self._ceiling = (1 << lattice.levels) - 1
        # The outermost ring of vertices is shoreline and never fills.  This is
        # an invariant of the type rather than a convention, because a solid
        # vertex on the grid boundary would need wall along the *outer* edge of
        # its cells -- and there is no neighbouring cell there to weld to, nor
        # any side socket that could describe it.  Enforcing it here means the
        # solver can never be handed a field that has no solution.
        self.shore = frozenset(lattice.mesh.boundary_vertices())
        if column is None:
            self.column: List[int] = [0] * count
        else:
            if len(column) != count:
                raise ValueError(
                    "column has %d entries, the grid has %d vertices"
                    % (len(column), count)
                )
            self.column = [self._clamp(v, m) for v, m in enumerate(column)]

    def _clamp(self, vertex: int, value: int) -> int:
        if vertex in self.shore:
            return 0
        return int(value) & self._ceiling

    def can_fill(self, vertex: int) -> bool:
        """False for shoreline vertices, which never take a building."""
        return vertex not in self.shore

    # -- the field ----------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return len(self.column)

    def is_solid(self, vertex: int, level: int) -> bool:
        """Is vertex column ``vertex`` inside a building at ``level``?"""
        return bool(self.column[vertex] >> level & 1)

    def set_column(self, vertex: int, mask: int) -> None:
        """Set a whole column.  Shoreline vertices clamp to 0 -- see the class."""
        self.column[vertex] = self._clamp(vertex, mask)

    def set_solid(self, vertex: int, level: int, solid: bool = True) -> None:
        """Fill or empty a single block: the unit a hand edit works in."""
        if level < 0 or level >= self.lattice.levels:
            return
        bit = 1 << level
        mask = self.column[vertex]
        self.set_column(vertex, mask | bit if solid else mask & ~bit)

    def set_height(self, vertex: int, levels: int) -> None:
        """Fill from the ground to ``levels``, closing any gaps on the way."""
        levels = max(0, min(self.lattice.levels, int(levels)))
        self.set_column(vertex, (1 << levels) - 1)

    def fill(self, vertex: int, levels: int = 1) -> None:
        """Mark a vertex as inside a building, ``levels`` storeys tall."""
        self.set_height(vertex, levels)

    def clear(self, vertex: int) -> None:
        self.column[vertex] = 0

    def height(self, vertex: int) -> int:
        """How high the column reaches, counting any gap under the top as built."""
        return self.column[vertex].bit_length()

    def storeys(self, vertex: int) -> int:
        """How many levels of the column are actually solid."""
        return bin(self.column[vertex]).count("1")

    def solid_vertices(self) -> List[int]:
        return [v for v, mask in enumerate(self.column) if mask]

    def max_height(self) -> int:
        return max((mask.bit_length() for mask in self.column), default=0)

    # -- what the tileset asks for ------------------------------------------

    def solid_mask(self, face: int, level: int) -> int:
        """4-bit mask of this face's corners that are solid at ``level``.

        Bit ``d`` is the corner at the start of the face's local edge ``d``,
        which is the frame the whole tileset and lattice already work in.
        """
        corners = self.lattice.face_corners[face]
        mask = 0
        for d in range(4):
            if self.column[corners[d]] >> level & 1:
                mask |= 1 << d
        return mask

    def corner_states(self, face: int, level: int) -> Tuple[int, int, int, int]:
        """Per-corner ``CORNER_*`` state for one cell.

        This is the cell's entire structural identity, and it is a function of
        this level and the one above it only.  Both horizontal surfaces -- the
        roof over a corner with air above, and the soffit under one with air
        below -- are drawn by the *lower* of the two cells, so a cell never has
        to look down.
        """
        corners = self.lattice.face_corners[face]
        roofed = level + 1 >= self.lattice.levels
        out = []
        for d in range(4):
            mask = self.column[corners[d]]
            above = 0 if roofed else (mask >> (level + 1) & 1)
            out.append(_STATE[mask >> level & 1][above])
        return (out[0], out[1], out[2], out[3])

    def cell_key(self, face: int, level: int) -> int:
        """``corner_states`` packed base 4, which is how tiles are looked up."""
        corners = self.lattice.face_corners[face]
        roofed = level + 1 >= self.lattice.levels
        key = 0
        for d in range(3, -1, -1):
            mask = self.column[corners[d]]
            above = 0 if roofed else (mask >> (level + 1) & 1)
            key = key * NUM_CORNER_STATES + _STATE[mask >> level & 1][above]
        return key

    def is_empty_cell(self, face: int, level: int) -> bool:
        return self.solid_mask(face, level) == 0

    def built_faces(self) -> List[int]:
        """Faces with at least one solid corner, i.e. that carry any building."""
        return [
            f
            for f in range(self.lattice.num_faces)
            if any(self.solid_mask(f, level) for level in range(self.lattice.levels))
        ]

    def stats(self) -> Dict[str, float]:
        solid = self.solid_vertices()
        total = len(self.column) or 1
        heights = [self.storeys(v) for v in solid]
        return {
            "solid_vertices": len(solid),
            "vertex_share": len(solid) / total,
            "mean_height": (sum(heights) / len(heights)) if heights else 0.0,
            "max_height": max(heights) if heights else 0,
            "built_faces": len(self.built_faces()),
        }


def pack_key(states: Sequence[int]) -> int:
    """Pack four ``CORNER_*`` states base 4, corner 0 least significant."""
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


def rotate_states(states: Sequence[int], steps: int) -> Tuple[int, int, int, int]:
    """The corner states after turning the cell by ``steps`` quarter turns."""
    return tuple(states[(d - steps) % 4] for d in range(4))  # type: ignore[return-value]


def rotate_mask(mask: int, steps: int) -> int:
    steps %= 4
    return ((mask << steps) | (mask >> (4 - steps))) & 0b1111


def canonical_states(states: Sequence[int]) -> Tuple[Tuple[int, int, int, int], int]:
    """``(canonical form, quarter turns from it back to ``states``)``.

    Enumerating one tile per *rotation class* rather than per orientation is
    what keeps the number of meshes anyone has to model down to 70 instead of
    256, so this is how a tile is identified.

    The representative is the one with the smallest packed key, which puts the
    interesting corners first -- ``RAAA`` rather than ``AAAR`` -- because these
    names end up in object names and error messages.
    """
    best: Optional[Tuple[Tuple[int, int, int, int], int]] = None
    best_key = -1
    for steps in range(4):
        turned = rotate_states(states, -steps)
        key = pack_key(turned)
        if best is None or key < best_key:
            best, best_key = (turned, steps), key
    return best  # type: ignore[return-value]


def rotation_classes() -> List[Tuple[int, int, int, int]]:
    """One representative per rotation class: the 70 shapes worth modelling."""
    seen = set()
    out = []
    for key in all_keys():
        states = unpack_key(key)
        canon, _ = canonical_states(states)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    out.sort(key=lambda s: (sum(1 for x in s if x != CORNER_AIR), s))
    return out


def format_states(states: Sequence[int]) -> str:
    return "".join(STATE_LETTERS[s] for s in states)


def parse_states(text: str) -> Tuple[int, int, int, int]:
    """``"RAAA"`` to corner states.  Raises on anything else."""
    cleaned = text.strip().upper()
    if len(cleaned) != 4 or any(c not in LETTER_STATES for c in cleaned):
        raise ValueError(
            "corner states must be four of A/R/B in local corner order, got %r" % text
        )
    return tuple(LETTER_STATES[c] for c in cleaned)  # type: ignore[return-value]


def find_states(text: str) -> Optional[Tuple[int, int, int, int]]:
    """Pull corner states out of a free-form name, or ``None``.

    Lets someone call an object ``wall_RAAA`` and have it mean something,
    which is the difference between typing 22 strings and typing none.
    """
    for token in _tokens(text):
        try:
            return parse_states(token)
        except ValueError:
            continue
    return None


def _tokens(text: str) -> List[str]:
    out: List[str] = []
    run = ""
    for char in text.upper():
        if char in LETTER_STATES:
            run += char
        else:
            if len(run) >= 4:
                out.append(run[-4:])
            run = ""
    if len(run) >= 4:
        out.append(run[-4:])
    return out


# -- the socket vocabulary, shared by every tileset that speaks this model ---


def side_socket(a: int, b: int) -> HSocket:
    """The socket for a side showing corner states ``a`` then ``b``.

    The tile across that edge sees the same two grid vertices in the opposite
    order, so it presents the mirror -- which is exactly what the ``s``/``f``
    flip classes encode, so no extra machinery is needed.  ``(air, air)`` comes
    out as base 0 symmetric, the reserved air socket.
    """
    if a == b:
        return HSocket(a * NUM_CORNER_STATES + b, SYMMETRIC)
    lo, hi = (a, b) if a < b else (b, a)
    return HSocket(lo * NUM_CORNER_STATES + hi, NORMAL if a < b else FLIPPED)


def mask_socket(mask: int) -> VSocket:
    """A vertical socket carrying the exact set of solid corners.

    Carrying the mask rather than a plain solid/empty flag is what keeps a
    tileset correct on its own: a tower can only stack where the solid regions
    actually line up.

    It is built to survive rotation, which needs care.  A mask like ``0b0101``
    is unchanged by a half turn but not by a quarter, so it is neither
    rotation-invariant nor a plain index; the base is the mask's canonical
    rotation and the index is its phase, which is why
    :func:`~core.sockets.rotation_class` has a half-turn case at all.
    """
    orbit = [rotate_mask(mask, r) for r in range(4)]
    canonical = min(orbit)
    # How many turns take the *canonical* mask to this one -- not how many take
    # this one to itself, which is always none.
    steps = next(r for r in range(4) if rotate_mask(canonical, r) == mask)
    return VSocket(canonical, rotation_class(len(set(orbit)), steps))


#: The two states that mean "there is building in this cell at this corner".
#: ``CORNER_UNDER`` is emphatically not one of them: the building it refers to
#: is in the cell *above*, and this cell only carries its underside.
SOLID_STATES = (CORNER_ROOF, CORNER_BODY)


def solid_mask(states: Sequence[int]) -> int:
    return sum(1 << d for d in range(4) if states[d] in SOLID_STATES)


def above_mask(states: Sequence[int]) -> int:
    """The corners solid in the level above -- what the ``up`` socket carries.

    The cell above presents the same set downward as its own
    :func:`solid_mask`, which is why the two agree whatever the field does.
    """
    return sum(
        1 << d for d in range(4) if states[d] in (CORNER_BODY, CORNER_UNDER)
    )


def body_mask(states: Sequence[int]) -> int:
    """Solid here *and* above.  Only differs from :func:`above_mask` where a
    column starts partway up, which is exactly what a tunnel is."""
    return sum(1 << d for d in range(4) if states[d] == CORNER_BODY)


#: What sits below level 0.  Distinct from every mask socket, so a ground tile
#: can only ever be at level 0 and an upper-storey tile can never be.
GROUND_SOCKET = VSocket(100)
#: What sits above the top level: nothing solid.
SKY_SOCKET = mask_socket(0)
#: Beyond an edge of the base grid.  Shoreline vertices never fill, so a rim
#: side always shows air against air.
RIM_SOCKET = side_socket(CORNER_AIR, CORNER_AIR)


def sockets_for_states(
    states: Sequence[int],
    ground: bool = False,
) -> Tuple[Tuple[HSocket, HSocket, HSocket, HSocket], VSocket, VSocket]:
    """``(sides, up, down)`` for a tile realising these corner states.

    Everything that speaks this model derives its sockets here, so a
    hand-modelled tile and a procedural one weld without either knowing about
    the other.

    ``up`` carries what is solid in the level *above*, and ``down`` what is
    solid in this one.  Those are the same set described from either side of
    the same interface, so the pair agrees for any field at all -- which is what
    lets a column start partway up.  Using ``body_mask`` here instead, as this
    once did, only agrees when nothing new appears going up, and that is
    precisely the rule that made arches impossible.
    """
    sides = tuple(
        side_socket(states[d], states[(d + 1) % 4]) for d in range(4)
    )
    up = mask_socket(above_mask(states))
    down = GROUND_SOCKET if ground else mask_socket(solid_mask(states))
    return (sides, up, down)  # type: ignore[return-value]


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
    """A field of columns that all start at the ground -- the ordinary case."""
    return Occupancy(lattice, [(1 << max(0, h)) - 1 for h in heights])


def from_columns(lattice: CellLattice, columns: Sequence[int]) -> Occupancy:
    return Occupancy(lattice, columns)
