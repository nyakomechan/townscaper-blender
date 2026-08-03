"""A procedural tileset, so the add-on produces a town with nothing authored.

The scheme is deliberately small but the constraints are real rather than
decorative:

* ``plot`` is the only thing that may meet the ground, and it opens to air
  above, so empty ground is legitimate.
* ``body`` presents a floor socket both up and down, so a building column
  cannot simply stop -- something has to continue it.
* ``roof`` presents air upward, so it is the only way to terminate a column,
  and the sky boundary forces every column to reach one.

Together those make "every building is capped, nothing floats" a consequence
of the socket rules instead of a post-process.

Geometry lives in the unit cube ``[0,1]^3``.  Local side ``d`` is the cube face
spanned by cube corners ``d`` and ``d+1`` of ``(0,0), (1,0), (1,1), (0,1)`` --
the same order the lattice uses for a quad's edges, so a wall lands exactly on
the cell boundary and welds to its neighbour.

Roof surfaces stay continuous across cells because their shared edge profile is
fixed: corners always sit at eave height and only the edge midpoint rises.  A
height that depended on the corner's *other* neighbours could not agree, since
each cell around a grid vertex sees a different pair of edges.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .lattice import CellLattice
from .sockets import HSocket, VSocket
from .tileset import Tile, TileMesh, Tileset, air_tile

# -- sockets ------------------------------------------------------------------

H_AIR = HSocket(0)
H_WALL = HSocket(1)
H_ROOF = HSocket(2)

V_AIR = VSocket(0)
V_FLOOR = VSocket(1)
#: Distinct from ``V_FLOOR`` on purpose.  When the ground and a building's
#: floor shared a socket, ``plot`` could serve as a roof terrace -- and since
#: the top level is the most constrained one it gets collapsed first, so a plot
#: chosen up there forced a solid tower all the way down to level 0.  Buildings
#: filled every column no matter what the weights said.
V_GROUND = VSocket(2)

#: What sits below level 0.  Only ground-level tiles match it.
GROUND = V_GROUND
#: What sits above the top level.
SKY = V_AIR
#: What lies beyond an edge of the base grid.
RIM = H_AIR

# -- materials ----------------------------------------------------------------

MAT_WALL = 0
MAT_ROOF = 1
MAT_GROUND = 2
MAT_WINDOW = 3
MATERIAL_NAMES = ("TWFC Wall", "TWFC Roof", "TWFC Ground", "TWFC Window")

# -- proportions --------------------------------------------------------------

PLOT_THICKNESS = 0.10
PLOT_INSET = 0.06
EAVE = 0.25
RIDGE_RISE = 0.50
WINDOW_INSET = 0.06

CUBE_CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def _canonical_masks() -> List[int]:
    """One representative per rotation class of the 4-bit side mask.

    Enumerating all 16 would be wrong, not merely wasteful: mask ``1000`` at
    rotation 1 is the same module as mask ``0100`` at rotation 0, so both tiles
    existing would double that shape's weight.
    """
    seen = set()
    out: List[int] = []
    for mask in range(16):
        if mask in seen:
            continue
        out.append(mask)
        for r in range(4):
            seen.add(_rotate_mask(mask, r))
    return out


def _rotate_mask(mask: int, steps: int) -> int:
    return ((mask << steps) | (mask >> (4 - steps))) & 0b1111


def _sides(mask: int, present: HSocket) -> Tuple[HSocket, HSocket, HSocket, HSocket]:
    """``present`` on the sides the mask sets, air elsewhere."""
    return tuple(present if mask >> d & 1 else H_AIR for d in range(4))  # type: ignore[return-value]


class _MeshBuilder:
    __slots__ = ("verts", "faces", "materials", "_index")

    def __init__(self) -> None:
        self.verts: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, ...]] = []
        self.materials: List[int] = []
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

    def face(self, points: Sequence[Tuple[float, float, float]], material: int) -> None:
        indices = tuple(self.vertex(*p) for p in points)
        if len(set(indices)) < 3:
            return  # degenerate; skip rather than emit a sliver
        self.faces.append(indices)
        self.materials.append(material)

    def build(self) -> TileMesh:
        return TileMesh(
            verts=tuple(self.verts),
            faces=tuple(self.faces),
            materials=tuple(self.materials),
        )


def _wall(mb: _MeshBuilder, side: int, z0: float, z1: float, window: bool) -> None:
    """An outward-facing wall on cube face ``side`` between two heights."""
    ax, ay = CUBE_CORNERS[side]
    bx, by = CUBE_CORNERS[(side + 1) % 4]
    if not window:
        mb.face(((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)), MAT_WALL)
        return

    # Frame of four quads around a recessed pane.  Winding follows the wall's,
    # so normals keep pointing out of the cell.
    u0, u1 = 0.28, 0.72
    v0 = z0 + (z1 - z0) * 0.28
    v1 = z0 + (z1 - z0) * 0.72

    def at(u: float, z: float, inset: float = 0.0) -> Tuple[float, float, float]:
        x = ax + (bx - ax) * u
        y = ay + (by - ay) * u
        # Inset runs along the wall's inward normal, which is the left of a->b.
        nx, ny = -(by - ay), (bx - ax)
        return (x + nx * inset, y + ny * inset, z)

    mb.face((at(0.0, z0), at(1.0, z0), at(1.0, v0), at(0.0, v0)), MAT_WALL)
    mb.face((at(0.0, v1), at(1.0, v1), at(1.0, z1), at(0.0, z1)), MAT_WALL)
    mb.face((at(0.0, v0), at(u0, v0), at(u0, v1), at(0.0, v1)), MAT_WALL)
    mb.face((at(u1, v0), at(1.0, v0), at(1.0, v1), at(u1, v1)), MAT_WALL)
    # Reveal, then the pane itself, pushed back into the cell.
    mb.face((at(u0, v0), at(u1, v0), at(u1, v0, WINDOW_INSET), at(u0, v0, WINDOW_INSET)), MAT_WALL)
    mb.face((at(u0, v1, WINDOW_INSET), at(u1, v1, WINDOW_INSET), at(u1, v1), at(u0, v1)), MAT_WALL)
    mb.face((at(u0, v0, WINDOW_INSET), at(u0, v1, WINDOW_INSET), at(u0, v1), at(u0, v0)), MAT_WALL)
    mb.face((at(u1, v0), at(u1, v1), at(u1, v1, WINDOW_INSET), at(u1, v0, WINDOW_INSET)), MAT_WALL)
    mb.face(
        (
            at(u0, v0, WINDOW_INSET),
            at(u1, v0, WINDOW_INSET),
            at(u1, v1, WINDOW_INSET),
            at(u0, v1, WINDOW_INSET),
        ),
        MAT_WINDOW,
    )


def _body_mesh(mask: int, window: bool) -> TileMesh:
    mb = _MeshBuilder()
    for d in range(4):
        if mask >> d & 1:
            continue  # the building continues this way; nothing to see
        _wall(mb, d, 0.0, 1.0, window)
    return mb.build()


def _base_mesh(mask: int, window: bool) -> TileMesh:
    """A building's ground floor: the same walls, on a plinth skirt."""
    mb = _MeshBuilder()
    t = PLOT_THICKNESS * 0.6
    for d in range(4):
        ax, ay = CUBE_CORNERS[d]
        bx, by = CUBE_CORNERS[(d + 1) % 4]
        mb.face(((ax, ay, 0.0), (bx, by, 0.0), (bx, by, t), (ax, ay, t)), MAT_GROUND)
        if mask >> d & 1:
            continue
        _wall(mb, d, t, 1.0, window)
    return mb.build()


def _roof_mesh(mask: int) -> TileMesh:
    mb = _MeshBuilder()
    for d in range(4):
        if not (mask >> d & 1):
            _wall(mb, d, 0.0, EAVE, window=False)

    ridge = EAVE + RIDGE_RISE
    center = (0.5, 0.5, ridge)
    for d in range(4):
        ax, ay = CUBE_CORNERS[d]
        bx, by = CUBE_CORNERS[(d + 1) % 4]
        mid_z = ridge if mask >> d & 1 else EAVE
        mid = ((ax + bx) * 0.5, (ay + by) * 0.5, mid_z)
        mb.face(((ax, ay, EAVE), mid, center), MAT_ROOF)
        mb.face((mid, (bx, by, EAVE), center), MAT_ROOF)

    # No gable infill is needed: on an exposed side the midpoint stays at eave
    # height, so the roof edge meets the wall top exactly, and on a continuing
    # side the raised midpoint is matched by the neighbouring roof cell.
    return mb.build()


def _plot_mesh() -> TileMesh:
    mb = _MeshBuilder()
    i = PLOT_INSET
    t = PLOT_THICKNESS
    corners = [
        (i, i),
        (1.0 - i, i),
        (1.0 - i, 1.0 - i),
        (i, 1.0 - i),
    ]
    mb.face([(x, y, t) for x, y in corners], MAT_GROUND)
    for d in range(4):
        ax, ay = corners[d]
        bx, by = corners[(d + 1) % 4]
        mb.face(((ax, ay, 0.0), (bx, by, 0.0), (bx, by, t), (ax, ay, t)), MAT_GROUND)
    return mb.build()


def _spread_weight(mask: int, cohesion: float) -> float:
    """Weight for a side mask, falling off with how many sides continue.

    Without this the town fuses into one slab.  A wall socket on side ``d``
    *forces* the neighbour to be a building too, so a mask with four walls
    conscripts four cells, each of which is then likely to conscript more.
    Making wide masks exponentially rarer keeps buildings as distinct
    footprints; ``cohesion`` is how strongly they still want to clump.
    """
    return cohesion ** bin(mask).count("1")


def build_tileset(
    roof_eagerness: float = 0.8,
    window_share: float = 0.55,
    cohesion: float = 0.45,
) -> Tileset:
    """The default tileset.

    Note what the weights here do *not* control: how tall buildings are, or how
    many plots are built on.  A column is settled from the top down, because
    the sky boundary makes the top level the most constrained cell and the
    solver takes the most-constrained cell first.  So the only free choice in a
    column is "air or roof?", repeated downward until a roof lands; everything
    below a roof is then forced to be building.  A body-versus-roof weight
    never gets consulted, which is why an earlier ``mean_height`` parameter
    here did precisely nothing.

    Height and density come from the per-face caps in :func:`height_field`
    instead, which also gives them spatial coherence -- towns have tall
    districts, not independently random towers.

    ``roof_eagerness`` is how readily a building reaches its cap rather than
    stopping a level or two short; ``cohesion`` is how much building footprints
    want to clump into blocks.
    """
    eager = min(0.99, max(0.01, roof_eagerness))

    body_total = 1.0
    roof_total = 1.0
    air_weight = roof_total * (1.0 - eager) / eager

    masks = _canonical_masks()
    spread = {mask: _spread_weight(mask, cohesion) for mask in masks}
    spread_sum = sum(spread.values())

    tiles: List[Tile] = [air_tile(weight=air_weight)]

    tiles.append(
        Tile(
            name="plot",
            sides=(H_AIR, H_AIR, H_AIR, H_AIR),
            up=V_AIR,
            down=V_GROUND,
            weight=1.0,
            mesh=_plot_mesh(),
            rotations=(0,),
            tags=frozenset({"plot", "ground"}),
        )
    )

    for mask in masks:
        share = spread[mask] / spread_sum
        for window in (False, True):
            variant = window_share if window else (1.0 - window_share)
            if variant <= 0.0:
                continue
            # base: a building's ground floor.  Separate from body only in its
            # down socket, which is what keeps buildings anchored to the ground
            # instead of floating.
            tiles.append(
                Tile(
                    name="base%d%s" % (mask, "w" if window else ""),
                    sides=_sides(mask, H_WALL),
                    up=V_FLOOR,
                    down=V_GROUND,
                    weight=body_total * share * variant,
                    mesh=_base_mesh(mask, window),
                    tags=frozenset({"body", "ground"}),
                )
            )
            tiles.append(
                Tile(
                    name="body%d%s" % (mask, "w" if window else ""),
                    sides=_sides(mask, H_WALL),
                    up=V_FLOOR,
                    down=V_FLOOR,
                    weight=body_total * share * variant,
                    mesh=_body_mesh(mask, window),
                    tags=frozenset({"body"}),
                )
            )
        tiles.append(
            Tile(
                name="roof%d" % mask,
                sides=_sides(mask, H_ROOF),
                up=V_AIR,
                down=V_FLOOR,
                weight=roof_total * share,
                mesh=_roof_mesh(mask),
                tags=frozenset({"roof"}),
            )
        )

    return Tileset(tiles, ground=GROUND, sky=SKY, rim=RIM)


def height_field(
    lattice: CellLattice,
    seed: int = 0,
    density: float = 0.55,
    mean_height: float = 3.0,
    variation: float = 1.0,
    smoothing: int = 4,
) -> List[int]:
    """A per-face cap on how high the town may build.  ``0`` means an empty plot.

    This is where density and height actually live, since the socket weights
    cannot express either (see :func:`build_tileset`).  The field is smoothed
    across the grid rather than drawn per face independently, so the town gets
    tall districts and open squares instead of salt-and-pepper towers.

    Faces are assigned by *rank*, so ``density`` is the exact share of built
    plots whatever shape the underlying noise happens to take.
    """
    from .rng import as_rng

    rng = as_rng(seed).sub("heightfield")
    faces = lattice.num_faces
    values = [rng.random() for _ in range(faces)]

    for _ in range(max(0, smoothing)):
        nxt = []
        for f in range(faces):
            total = values[f]
            count = 1
            for link in lattice.lateral[f]:
                if link is not None:
                    total += values[link[0]]
                    count += 1
            nxt.append(total / count)
        values = nxt

    order = sorted(range(faces), key=lambda f: values[f])
    empty_count = int(round(faces * (1.0 - min(1.0, max(0.0, density)))))
    top = lattice.levels - 1

    caps = [0] * faces
    built = order[empty_count:]
    span = max(1, len(built) - 1)
    for rank, f in enumerate(built):
        # Rank maps onto a height band centred on mean_height.
        t = (rank / span) - 0.5
        height = mean_height + t * variation * mean_height * 2.0
        caps[f] = min(top, max(1, int(round(height))))
    return caps


def initial_domains(
    lattice: CellLattice,
    tileset: Tileset,
    active_faces: Optional[Sequence[bool]] = None,
    max_level: Optional[Sequence[int]] = None,
) -> List[int]:
    """Boundary conditions for the built-in tileset."""
    from .wfc import build_initial_domains

    return build_initial_domains(
        lattice,
        tileset,
        active_faces=active_faces,
        max_level=max_level,
    )
