"""A procedural tileset keyed off vertex occupancy, the way Townscaper is.

A cell's structure is decided entirely by the states of its four corners, which
:mod:`core.occupancy` derives from the vertex columns.  Each corner is one of
four things -- empty, solid with air above (so it carries roof), solid with
solid above (so the building continues), or empty with solid above (so it
carries the soffit under an arch) -- which makes ``4^4 = 256`` structural
classes, all of them reachable because the four corners are four independent
columns.

Geometry follows the quarter-cell decomposition.  Split the unit square into
four quarters, one per corner, and a quarter is inside the building exactly when
its corner is.  Then:

* **Wall** runs along the boundary between a solid quarter and an empty one,
  which is always the segment from an edge midpoint to the cell centre.  So
  walls live *inside* cells and cross a cell edge only at its midpoint, where
  both cells agree -- they weld with no socket negotiation at all.
* **Roof** covers a quarter whose corner has air above.  The corner is the
  ridge, and the edge midpoints and cell centre sit at eave height.  Those are
  precisely the points shared with neighbours, and they are fixed, so the roof
  surface is continuous across the whole town by construction.
* **A step** stands where a roofed quarter meets one that continues upward,
  between eave height and the top of the level.
* **Soffit** closes a quarter whose corner is empty here but solid above -- the
  underside of an arch or a tunnel.  It is the same quarter, flat, at the top of
  the cell, facing down.  Roof and soffit are the only two horizontal surfaces
  a cell boundary can need, and both belong to the cell *below* it, which is why
  a tile never has to look downward at all.

The consequence the whole design is for: one solid vertex with empty neighbours
gets exactly one solid quarter in each cell around it, and those quarters' walls
join into a closed loop enclosing the vertex.  One click, one small room.

What this leaves the solver is variant choice rather than structure -- which is
also how the game works.  The block field says what the buildings *are*; WFC
picks which of the matching tiles to place.  Windows are deliberately set in the
middle of a wall panel, away from both ends, so a variant never has to agree
with its neighbour and the choice stays free.

Geometry lives in the unit cube ``[0,1]^3`` and is mapped onto each irregular
quad prism by :mod:`core.deform`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .lattice import CellLattice
from .occupancy import (
    CORNER_AIR,
    CORNER_BODY,
    CORNER_ROOF,
    CORNER_UNDER,
    GROUND_SOCKET,
    RIM_SOCKET,
    SKY_SOCKET,
    SOLID_STATES,
    Occupancy,
    all_keys,
    canonical_states,
    format_states,
    pack_key,
    rotate_states,
    rotation_classes,
    sockets_for_states,
    unpack_key,
)
from .tileset import Tile, TileMesh, Tileset

# The socket vocabulary lives in :mod:`core.occupancy` rather than here,
# because it belongs to the model rather than to this particular tileset: a
# hand-modelled tile derives its sockets from the same functions and welds to
# these without either side knowing about the other.
GROUND = GROUND_SOCKET
SKY = SKY_SOCKET
RIM = RIM_SOCKET

# -- materials ----------------------------------------------------------------

MAT_WALL = 0
MAT_ROOF = 1
MAT_GROUND = 2
MAT_WINDOW = 3
#: The underside of an arch.  Its own slot rather than wall, because it is the
#: one surface of a building nobody sees from outside and everybody sees from
#: under, and because keeping it distinct is what lets "wall" go on meaning
#: exactly the upright panels that run from an edge midpoint to the centre.
MAT_SOFFIT = 4
MATERIAL_NAMES = (
    "TWFC Wall",
    "TWFC Roof",
    "TWFC Ground",
    "TWFC Window",
    "TWFC Soffit",
)

# -- proportions --------------------------------------------------------------

GROUND_THICKNESS = 0.08
EAVE = 0.62
RIDGE = 1.0
WINDOW_INSET = 0.05

CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
CENTRE = (0.5, 0.5)

Point = Tuple[float, float]


def midpoint(d: int) -> Point:
    ax, ay = CORNERS[d]
    bx, by = CORNERS[(d + 1) % 4]
    return ((ax + bx) * 0.5, (ay + by) * 0.5)


MIDPOINTS = tuple(midpoint(d) for d in range(4))


class _MeshBuilder:
    __slots__ = ("verts", "faces", "materials", "rim_sides", "_index")

    def __init__(self) -> None:
        self.verts: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, ...]] = []
        self.materials: List[int] = []
        self.rim_sides: List[int] = []
        self._index: Dict[Tuple[int, int, int], int] = {}

    def vertex(self, x: float, y: float, z: float) -> int:
        # Quantise before de-duplicating: float equality is not an equivalence
        # relation once arithmetic is involved.
        key = (round(x * 1e6), round(y * 1e6), round(z * 1e6))
        found = self._index.get(key)
        if found is None:
            found = len(self.verts)
            self._index[key] = found
            self.verts.append((x, y, z))
        return found

    def face(
        self,
        points: Sequence[Tuple[float, float, float]],
        material: int,
        rim_side: int = -1,
    ) -> None:
        indices = tuple(self.vertex(*p) for p in points)
        if len(set(indices)) < 3:
            return  # degenerate; skip rather than emit a sliver
        self.faces.append(indices)
        self.materials.append(material)
        self.rim_sides.append(rim_side)

    def build(self) -> TileMesh:
        return TileMesh(
            verts=tuple(self.verts),
            faces=tuple(self.faces),
            materials=tuple(self.materials),
            rim_sides=tuple(self.rim_sides) if any(s >= 0 for s in self.rim_sides) else (),
        )


def _panel(
    mb: _MeshBuilder,
    p0: Point,
    p1: Point,
    z0: float,
    z1: float,
    window: bool = False,
) -> None:
    """A vertical wall from ``p0`` to ``p1``, facing right of ``p0 -> p1``.

    Which way round the two points go is the whole of the normal convention:
    the outward face is on the right of the travel direction, matching how the
    lattice winds a quad's edges.  Callers pass them so that outward means away
    from the solid side.
    """
    if z1 - z0 < 1e-9:
        return
    ax, ay = p0
    bx, by = p1
    if not window:
        mb.face(((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)), MAT_WALL)
        return

    # A recessed pane framed by an inset ring: four quads joining the panel's
    # own corners to the opening's.  The obvious alternatives both break the
    # mesh.  Four quads that each span the panel's full width leave the
    # opening's rim only half covered, and a 3x3 grid fixes that but splits the
    # panel's *outer* edges at the column breaks -- so a windowed panel would no
    # longer meet the plain one stacked above it, or the plain one a neighbour
    # chose instead.  A ring keeps the outer boundary whole, which is what lets
    # the variant stay a free choice.
    #
    # The opening also stops well short of both ends -- one is a cell edge
    # midpoint, the other the cell centre -- so a neighbour picking differently
    # never leaves half a window behind.
    u0, u1 = 0.32, 0.68
    v0 = z0 + (z1 - z0) * 0.30
    v1 = z0 + (z1 - z0) * 0.72
    inset = WINDOW_INSET
    nx, ny = -(by - ay), (bx - ax)

    def at(u: float, z: float, depth: float = 0.0) -> Tuple[float, float, float]:
        return (
            ax + (bx - ax) * u + nx * depth,
            ay + (by - ay) * u + ny * depth,
            z,
        )

    outer = ((0.0, z0), (1.0, z0), (1.0, z1), (0.0, z1))
    inner = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    for i in range(4):
        j = (i + 1) % 4
        mb.face((at(*outer[i]), at(*outer[j]), at(*inner[j]), at(*inner[i])), MAT_WALL)
    # Reveal all the way round, then the pane pushed back into the cell.
    mb.face((at(u0, v0), at(u1, v0), at(u1, v0, inset), at(u0, v0, inset)), MAT_WALL)
    mb.face((at(u0, v1, inset), at(u1, v1, inset), at(u1, v1), at(u0, v1)), MAT_WALL)
    mb.face((at(u0, v0, inset), at(u0, v1, inset), at(u0, v1), at(u0, v0)), MAT_WALL)
    mb.face((at(u1, v0), at(u1, v1), at(u1, v1, inset), at(u1, v0, inset)), MAT_WALL)
    mb.face(
        (
            at(u0, v0, inset),
            at(u1, v0, inset),
            at(u1, v1, inset),
            at(u0, v1, inset),
        ),
        MAT_WINDOW,
    )


def _top_of(state: int) -> float:
    """How high a quarter's wall reaches: full storey, or eave under a roof."""
    return RIDGE if state == CORNER_BODY else EAVE


def _wall_run(
    mb: _MeshBuilder,
    p0: Point,
    p1: Point,
    z0: float,
    z1: float,
    window: bool = False,
) -> None:
    """A wall, split at eave height so it meets everything else edge to edge.

    Three panels can meet along the vertical line at a cell centre -- two walls
    and a step, say -- and they need not be the same height, which leaves the
    tallest one carrying an edge the others only half cover.  That is a
    T-junction rather than a hole, but it is still a non-manifold edge a Blender
    user would find.

    Splitting every wall at eave fixes it outright, because the panels meeting
    at a centre are even in number *within each band*: below eave they are the
    solid/empty boundary of the quarters, above it the body/non-body one, and
    going once round a cycle crosses any boundary an even number of times.

    The window goes in the lower band, which is the one that always exists.
    """
    if z1 - z0 < 1e-9:
        return
    if z0 < EAVE < z1:
        _panel(mb, p0, p1, z0, EAVE, window)
        _panel(mb, p0, p1, EAVE, z1)
        return
    _panel(mb, p0, p1, z0, z1, window)


def cell_mesh(states: Sequence[int], ground: bool = False, window: bool = False) -> TileMesh:
    """The geometry for one set of corner states.

    Everything here is local to the cell, and every point it shares with a
    neighbour -- edge midpoints and grid corners -- sits at a height fixed by
    the corner states alone.  That is what makes the surfaces continuous
    without any agreement between cells.
    """
    mb = _MeshBuilder()
    floor = GROUND_THICKNESS if ground else 0.0

    if ground:
        # Terrain covers the whole cell, built or not, so the island reads as
        # one surface.  A skirt gives the coast its thickness, so each side
        # carries one -- but tagged with the side it belongs to, because a
        # skirt on an *interior* edge is a wall buried in the slab, back to
        # back with the neighbouring cell's own.  The assembler drops those;
        # see TileMesh.rim_sides.
        mb.face([(x, y, floor) for x, y in CORNERS], MAT_GROUND)
        for d in range(4):
            ax, ay = CORNERS[d]
            bx, by = CORNERS[(d + 1) % 4]
            mb.face(
                ((ax, ay, 0.0), (bx, by, 0.0), (bx, by, floor), (ax, ay, floor)),
                MAT_GROUND,
                rim_side=d,
            )

    for d in range(4):
        here = states[d]
        nxt = states[(d + 1) % 4]
        mid = MIDPOINTS[d]

        # A corner that only carries soffit counts as empty for walls: the
        # building it belongs to is in the cell above, not this one.
        solid_here = here in SOLID_STATES
        solid_next = nxt in SOLID_STATES

        if solid_here != solid_next:
            # Wall: outward points away from whichever side is solid.
            if solid_here:
                _wall_run(mb, mid, CENTRE, floor, _top_of(here), window)
            else:
                _wall_run(mb, CENTRE, mid, floor, _top_of(nxt), window)
        elif solid_here and here != nxt:
            # Both solid but at different heights: a step from eave to the top
            # of the storey, facing the roofed side.
            if here == CORNER_BODY:
                _wall_run(mb, mid, CENTRE, EAVE, RIDGE)
            else:
                _wall_run(mb, CENTRE, mid, EAVE, RIDGE)

    for d in range(4):
        if states[d] != CORNER_ROOF:
            continue
        cx, cy = CORNERS[d]
        mx, my = MIDPOINTS[d]
        px, py = MIDPOINTS[(d - 1) % 4]
        apex = (cx, cy, RIDGE)
        mb.face((apex, (mx, my, EAVE), (CENTRE[0], CENTRE[1], EAVE)), MAT_ROOF)
        mb.face((apex, (CENTRE[0], CENTRE[1], EAVE), (px, py, EAVE)), MAT_ROOF)

    for d in range(4):
        if states[d] != CORNER_UNDER:
            continue
        # The quarter again, flat at the top of the cell and wound the other way
        # so it faces down.  Its whole boundary is met: the two inner edges by
        # the wall that separates this corner from a solid neighbour, in this
        # cell or the one above, and the two outer ones by the same soffit in
        # the cell across the grid edge -- which is the same vertex column, so
        # it is always in the same state.
        cx, cy = CORNERS[d]
        mx, my = MIDPOINTS[d]
        px, py = MIDPOINTS[(d - 1) % 4]
        mb.face(
            (
                (cx, cy, RIDGE),
                (px, py, RIDGE),
                (CENTRE[0], CENTRE[1], RIDGE),
                (mx, my, RIDGE),
            ),
            MAT_SOFFIT,
        )

    return mb.build()


def has_wall(states: Sequence[int]) -> bool:
    """Does solid meet empty anywhere inside this cell?  Windows go on these."""
    return any(
        (states[d] in SOLID_STATES) != (states[(d + 1) % 4] in SOLID_STATES)
        for d in range(4)
    )


def has_step(states: Sequence[int]) -> bool:
    """Does a roofed quarter meet one that carries on upward?

    Steps are wall too, but only the strip between eave and the top of the
    storey, so they never take a window.
    """
    return any(
        states[d] in SOLID_STATES
        and states[(d + 1) % 4] in SOLID_STATES
        and states[d] != states[(d + 1) % 4]
        for d in range(4)
    )


def key_tag(key: int) -> str:
    return "key%d" % key


def state_tile(
    states: Sequence[int],
    ground: bool = False,
    window: bool = False,
    weight: float = 1.0,
    mesh: Optional[TileMesh] = None,
    name: Optional[str] = None,
) -> Tile:
    """One tile realising a set of corner states, expanded over its rotations.

    Authored as a *rotation class*, not a concrete orientation: the sockets and
    the mesh are those of the canonical form, and the tileset's own rotation
    machinery covers the other three.  That is the difference between 70 meshes
    and 256 -- and it only works because :func:`~core.occupancy.mask_socket`
    survives rotation, including for the corner sets that are unchanged by a
    half turn.
    """
    sides, up, down = sockets_for_states(states, ground=ground)
    tags = {key_tag(pack_key(states)), "ground" if ground else "body"}
    if all(state == CORNER_AIR for state in states):
        # An empty cell is what lets a column stop, and the solver needs it
        # tagged so inactive faces can be forced to it.  Emptiness has to be
        # tested state by state rather than through solid_mask: a cell of four
        # soffit corners has no solid mask either, but it is the ceiling of a
        # tunnel and is very much not nothing.
        tags.add("air")
    return Tile(
        name=name
        or "%s%s%s" % (format_states(states), "g" if ground else "", "w" if window else ""),
        sides=sides,
        up=up,
        down=down,
        weight=weight,
        mesh=cell_mesh(states, ground=ground, window=window) if mesh is None else mesh,
        tags=frozenset(tags),
    )


def build_tileset(window_share: float = 0.45) -> Tileset:
    """Every structural class, at ground level and above, with window variants.

    Only the 70 rotation classes are authored; the tileset expands each over
    the orientations it actually has, which comes to the same 256 modules a
    concrete enumeration would give.
    """
    share = min(1.0, max(0.0, window_share))
    tiles: List[Tile] = []

    for states in rotation_classes():
        variants: List[Tuple[bool, float]] = [(False, 1.0)]
        if has_wall(states):
            variants = [(False, 1.0 - share), (True, share)]
        variants = [(window, weight) for window, weight in variants if weight > 0.0]
        if not variants:
            variants = [(False, 1.0)]

        for ground in (False, True):
            for window, weight in variants:
                tiles.append(state_tile(states, ground=ground, window=window, weight=weight))

    return Tileset(tiles, ground=GROUND, sky=SKY, rim=RIM)


def key_module_masks(tileset: Tileset) -> Dict[Tuple[int, bool], int]:
    """``(key, is_ground) -> bitmask of the modules that realise it``.

    A tile's tag carries the *canonical* corner states it was authored in, so a
    module's actual states are that canonical form turned by the module's own
    rotation.  Works for any tileset that tags its tiles this way, hand-modelled
    or procedural.
    """
    lookup: Dict[Tuple[int, bool], int] = {}
    for module in tileset.modules:
        tags = tileset.tiles[module.tile].tags
        canonical = next((int(t[3:]) for t in tags if t.startswith("key")), None)
        if canonical is None:
            continue
        states = rotate_states(unpack_key(canonical), module.rotation)
        entry = (pack_key(states), "ground" in tags)
        lookup[entry] = lookup.get(entry, 0) | (1 << module.index)
    return lookup


def is_occupancy_keyed(tileset: Tileset) -> bool:
    """Does this tileset speak the corner-state model at all?

    A scanned collection whose tiles declare no corner states is an ordinary
    WFC tileset with its own socket vocabulary, and the occupancy field means
    nothing to it.
    """
    return any(
        any(tag.startswith("key") for tag in tile.tags) for tile in tileset.tiles
    )


def missing_keys(tileset: Tileset) -> List[Tuple[int, bool]]:
    """``(key, is_ground)`` combinations no module covers.

    What a tileset author needs to know: a cell the occupancy field asks for
    one of these has an empty domain, which the solver reports as a
    contradiction rather than as the missing tile it actually is.
    """
    lookup = key_module_masks(tileset)
    return [
        (key, ground)
        for key in all_keys()
        for ground in (True, False)
        if not lookup.get((key, ground))
    ]


def missing_shapes(tileset: Tileset) -> List[Tuple[str, bool]]:
    """The same gaps, grouped into the shapes somebody would actually model.

    Reporting all four orientations of one unmodelled shape separately would
    make a tileset look three tiles further from finished than it is.
    """
    seen = set()
    out: List[Tuple[str, bool]] = []
    for key, ground in missing_keys(tileset):
        canonical, _ = canonical_states(unpack_key(key))
        entry = (format_states(canonical), ground)
        if entry in seen:
            continue
        seen.add(entry)
        out.append(entry)
    return out


def initial_domains(
    lattice: CellLattice,
    tileset: Tileset,
    occupancy: Optional[Occupancy] = None,
    active_faces: Optional[Sequence[bool]] = None,
) -> List[int]:
    """Boundary conditions, with each cell pinned to what the field says it is.

    With an occupancy field the structure is already decided, so this narrows
    every cell to the modules matching its corner states and leaves the solver
    to choose among variants.  Without one the domains stay open and the socket
    rules alone decide, which still produces valid buildings -- just arbitrary
    ones.
    """
    from .wfc import build_initial_domains

    domains = build_initial_domains(
        lattice,
        tileset,
        active_faces=active_faces,
    )
    if occupancy is None:
        return domains

    lookup = key_module_masks(tileset)
    for cell in range(lattice.num_cells):
        face, level = lattice.unpack(cell)
        allowed = lookup.get((occupancy.cell_key(face, level), level == 0), 0)
        domains[cell] &= allowed
    return domains
