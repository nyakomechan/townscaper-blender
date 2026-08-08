"""Tiles, their rotations, and the compiled adjacency tables the solver uses.

On an irregular grid a tile has no fixed orientation, so **rotation is part of
a module's identity**: the solver chooses among ``(tile, rotation)`` pairs, the
same approach DeBroglie and Kleineberg's WFC take.  A module's socket on the
cell's local direction ``d`` is the tile's socket on side ``(d - r) % 4``.

Adjacency is compiled to bitmasks up front.  The naive shape would be
``allowed[module][direction]``, which is what a regular grid needs -- but there
the neighbour's back-direction is ``(d + 2) % 4``, and here it is not.  The
table is therefore indexed by *both* directions: ``allowed[m][d][d']``.
Building it by comparing every module against every other would be
``M^2 * 16`` compatibility tests, so it is built once per distinct socket
instead and then materialised per module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .sockets import (
    AIR_H,
    AIR_V,
    HSocket,
    VSocket,
    format_h,
    format_v,
    h_compatible,
    parse_h,
    parse_v,
    rotate_v,
    v_compatible,
)

ALL_ROTATIONS = (0, 1, 2, 3)

#: Bumped when a file an older version wrote would be *misread* rather than
#: merely come up short.  Version 2 packs corner-state keys base 4 instead of
#: base 3, because the model grew a fourth state for the underside of an arch --
#: so a version 1 file's ``keyN`` tags name entirely different shapes, and
#: loading one silently would put the wrong geometry everywhere.
FORMAT_VERSION = 2


@dataclass(frozen=True)
class TileMesh:
    """Geometry authored in the unit cube ``[0,1]^3``.

    The mesh builder maps this onto each irregular quad prism, so anything
    outside the cube will poke through its neighbours.

    ``rim_sides`` marks faces that only exist where the town does not carry on:
    entry ``k`` is the local side that gates face ``k``, or ``-1`` for a face
    that is always drawn.  The terrain skirt is the one thing that needs it --
    it gives the island its thickness at the coast, and inside the island it
    would be a wall buried in the slab, back to back with the neighbouring
    cell's.  A tile that leaves this empty is drawn whole, which is every
    hand-authored tile and every tile loaded from an older JSON.
    """

    verts: Tuple[Tuple[float, float, float], ...] = ()
    faces: Tuple[Tuple[int, ...], ...] = ()
    materials: Tuple[int, ...] = ()
    rim_sides: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.materials and len(self.materials) != len(self.faces):
            raise ValueError("materials must be one per face")
        if self.rim_sides and len(self.rim_sides) != len(self.faces):
            raise ValueError("rim_sides must be one per face")

    @property
    def is_empty(self) -> bool:
        return not self.faces


@dataclass
class Tile:
    """One authored piece, before rotations are expanded."""

    name: str
    sides: Tuple[HSocket, HSocket, HSocket, HSocket]
    up: VSocket = AIR_V
    down: VSocket = AIR_V
    weight: float = 1.0
    mesh: Optional[TileMesh] = None
    rotations: Tuple[int, ...] = ALL_ROTATIONS
    tags: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if len(self.sides) != 4:
            raise ValueError("tile %r needs exactly 4 side sockets" % self.name)
        self.sides = tuple(self.sides)  # type: ignore[assignment]
        if self.weight <= 0.0:
            raise ValueError("tile %r has non-positive weight" % self.name)

    @property
    def is_air(self) -> bool:
        return "air" in self.tags


@dataclass(frozen=True)
class Module:
    """A tile at a specific rotation -- what the solver actually places."""

    index: int
    tile: int
    rotation: int
    sides: Tuple[HSocket, HSocket, HSocket, HSocket]
    up: VSocket
    down: VSocket
    weight: float
    name: str


def _rotate_tile(tile: Tile, r: int) -> Tuple[Tuple[HSocket, ...], VSocket, VSocket]:
    sides = tuple(tile.sides[(d - r) % 4] for d in range(4))
    return sides, rotate_v(tile.up, r), rotate_v(tile.down, r)


class Tileset:
    """Tiles expanded into modules, with adjacency compiled to bitmasks."""

    __slots__ = (
        "tiles",
        "modules",
        "weights",
        "lateral",
        "up_allowed",
        "down_allowed",
        "full_mask",
        "air_mask",
        "ground",
        "sky",
        "rim",
    )

    def __init__(
        self,
        tiles: Sequence[Tile],
        ground: VSocket = AIR_V,
        sky: VSocket = AIR_V,
        rim: HSocket = AIR_H,
    ) -> None:
        if not tiles:
            raise ValueError("a tileset needs at least one tile")
        # What the lattice's outside presents: below level 0, above the top
        # level, and beyond an edge of the base grid.  These belong to the
        # tileset because they are part of its socket vocabulary -- a solver
        # guessing "air" would silently wipe out any tileset that expects to
        # meet solid ground.
        self.ground = ground
        self.sky = sky
        self.rim = rim
        self.tiles: List[Tile] = list(tiles)
        self.modules: List[Module] = []

        for ti, tile in enumerate(self.tiles):
            seen: Dict[Tuple, int] = {}
            kept: List[Tuple[int, Tuple]] = []
            for r in sorted(set(tile.rotations)):
                if not 0 <= r <= 3:
                    raise ValueError("rotation %d out of range on tile %r" % (r, tile.name))
                sides, up, down = _rotate_tile(tile, r)
                signature = (sides, up, down)
                if signature in seen:
                    # This rotation is indistinguishable from one already kept,
                    # so placing both would just double the tile's weight.
                    continue
                seen[signature] = r
                kept.append((r, signature))

            # A tile's weight is its total, split across the rotations it keeps.
            # Otherwise a 4-fold-asymmetric tile would be four times as likely
            # as a symmetric one at the same nominal weight, and authoring a
            # tileset would mean reasoning about symmetry classes.
            share = tile.weight / len(kept)
            for r, (sides, up, down) in kept:
                self.modules.append(
                    Module(
                        index=len(self.modules),
                        tile=ti,
                        rotation=r,
                        sides=sides,  # type: ignore[arg-type]
                        up=up,
                        down=down,
                        weight=share,
                        name="%s@%d" % (tile.name, r),
                    )
                )

        self.weights = [m.weight for m in self.modules]
        self.full_mask = (1 << len(self.modules)) - 1
        self.air_mask = 0
        for m in self.modules:
            if self.tiles[m.tile].is_air:
                self.air_mask |= 1 << m.index

        self._compile()

    # -- compilation --------------------------------------------------------

    def _compile(self) -> None:
        modules = self.modules
        count = len(modules)

        # Group modules by the socket they present on each local direction, so
        # compatibility is decided once per distinct socket instead of per pair.
        by_side: List[Dict[HSocket, int]] = [{} for _ in range(4)]
        for m in modules:
            for d in range(4):
                slot = by_side[d]
                slot[m.sides[d]] = slot.get(m.sides[d], 0) | (1 << m.index)

        h_allow: Dict[Tuple[HSocket, int], int] = {}
        for d in range(4):
            for socket in {m.sides[d] for m in modules}:
                for dd in range(4):
                    key = (socket, dd)
                    if key in h_allow:
                        continue
                    mask = 0
                    for other, bits in by_side[dd].items():
                        if h_compatible(socket, other):
                            mask |= bits
                    h_allow[key] = mask

        # Flat table: (m * 4 + d) * 4 + d'
        self.lateral: List[int] = [0] * (count * 16)
        for m in modules:
            base = m.index * 16
            for d in range(4):
                socket = m.sides[d]
                for dd in range(4):
                    self.lateral[base + d * 4 + dd] = h_allow[(socket, dd)]

        by_down: Dict[VSocket, int] = {}
        by_up: Dict[VSocket, int] = {}
        for m in modules:
            by_down[m.down] = by_down.get(m.down, 0) | (1 << m.index)
            by_up[m.up] = by_up.get(m.up, 0) | (1 << m.index)

        up_cache: Dict[VSocket, int] = {}
        down_cache: Dict[VSocket, int] = {}
        self.up_allowed: List[int] = [0] * count
        self.down_allowed: List[int] = [0] * count
        for m in modules:
            if m.up not in up_cache:
                mask = 0
                for socket, bits in by_down.items():
                    if v_compatible(m.up, socket):
                        mask |= bits
                up_cache[m.up] = mask
            if m.down not in down_cache:
                mask = 0
                for socket, bits in by_up.items():
                    if v_compatible(socket, m.down):
                        mask |= bits
                down_cache[m.down] = mask
            self.up_allowed[m.index] = up_cache[m.up]
            self.down_allowed[m.index] = down_cache[m.down]

    # -- queries ------------------------------------------------------------

    @property
    def num_modules(self) -> int:
        return len(self.modules)

    def allowed_lateral(self, module: int, direction: int, back: int) -> int:
        return self.lateral[module * 16 + direction * 4 + back]

    def module(self, index: int) -> Module:
        return self.modules[index]

    def tile_of(self, module: int) -> Tile:
        return self.tiles[self.modules[module].tile]

    def modules_with_tag(self, tag: str) -> int:
        mask = 0
        for m in self.modules:
            if tag in self.tiles[m.tile].tags:
                mask |= 1 << m.index
        return mask

    def mask_to_names(self, mask: int) -> List[str]:
        return [m.name for m in self.modules if mask >> m.index & 1]

    def validate(self) -> List[str]:
        """Modules that can never be placed, and other authoring dead ends.

        An unsatisfiable tileset is an authoring bug.  Surfacing it here beats
        letting the solver retry forever and report "contradiction".
        """
        problems: List[str] = []
        for m in self.modules:
            for d in range(4):
                # The lattice's outer rim is a legitimate partner, so a socket
                # that only ever meets the rim is not a dead end.
                if h_compatible(m.sides[d], self.rim):
                    continue
                if not any(self.allowed_lateral(m.index, d, dd) for dd in range(4)):
                    problems.append(
                        "module %s has no partner on side %d (socket %s)"
                        % (m.name, d, format_h(m.sides[d]))
                    )
                    break
            if not self.up_allowed[m.index] and not v_compatible(m.up, self.sky):
                problems.append(
                    "module %s has nothing that can sit on it (up socket %s)"
                    % (m.name, format_v(m.up))
                )
            if not self.down_allowed[m.index] and not v_compatible(self.ground, m.down):
                problems.append(
                    "module %s has nothing it can sit on (down socket %s)"
                    % (m.name, format_v(m.down))
                )
        return problems

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "ground": format_v(self.ground),
            "sky": format_v(self.sky),
            "rim": format_h(self.rim),
            "tiles": [tile_to_dict(t) for t in self.tiles],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Tileset":
        version = int(data.get("version", 1))
        if version != FORMAT_VERSION:
            raise ValueError(
                "tileset file is format version %d, this add-on reads %d. Its "
                "corner-state keys are packed to a different base, so its tiles "
                "would be silently mistaken for other shapes rather than simply "
                "not recognised. Export it again from the version that wrote it."
                % (version, FORMAT_VERSION)
            )
        tiles = [tile_from_dict(entry) for entry in data.get("tiles", [])]
        return cls(
            tiles,
            ground=parse_v(data.get("ground", "v0i")),
            sky=parse_v(data.get("sky", "v0i")),
            rim=parse_h(data.get("rim", "0s")),
        )


def tile_to_dict(tile: Tile) -> dict:
    out = {
        "name": tile.name,
        "sides": [format_h(s) for s in tile.sides],
        "up": format_v(tile.up),
        "down": format_v(tile.down),
        "weight": tile.weight,
    }
    if tile.rotations != ALL_ROTATIONS:
        out["rotations"] = list(tile.rotations)
    if tile.tags:
        out["tags"] = sorted(tile.tags)
    if tile.mesh is not None and not tile.mesh.is_empty:
        out["mesh"] = {
            "verts": [list(v) for v in tile.mesh.verts],
            "faces": [list(f) for f in tile.mesh.faces],
            "materials": list(tile.mesh.materials),
        }
        if any(side >= 0 for side in tile.mesh.rim_sides):
            out["mesh"]["rim_sides"] = list(tile.mesh.rim_sides)
    return out


def tile_from_dict(data: dict) -> Tile:
    sides = data.get("sides")
    if not sides or len(sides) != 4:
        raise ValueError("tile %r needs 4 sides" % data.get("name"))
    mesh = None
    raw_mesh = data.get("mesh")
    if raw_mesh:
        mesh = TileMesh(
            verts=tuple(tuple(v) for v in raw_mesh.get("verts", ())),
            faces=tuple(tuple(f) for f in raw_mesh.get("faces", ())),
            materials=tuple(raw_mesh.get("materials", ())),
            rim_sides=tuple(raw_mesh.get("rim_sides", ())),
        )
    return Tile(
        name=data.get("name", "tile"),
        sides=tuple(parse_h(s) for s in sides),  # type: ignore[arg-type]
        up=parse_v(data.get("up", "v0i")),
        down=parse_v(data.get("down", "v0i")),
        weight=float(data.get("weight", 1.0)),
        mesh=mesh,
        rotations=tuple(data.get("rotations", ALL_ROTATIONS)),
        tags=frozenset(data.get("tags", ())),
    )


def air_tile(name: str = "air", weight: float = 1.0) -> Tile:
    """The empty tile every tileset needs, so cells can legitimately hold nothing."""
    return Tile(
        name=name,
        sides=(AIR_H, AIR_H, AIR_H, AIR_H),
        up=AIR_V,
        down=AIR_V,
        weight=weight,
        mesh=TileMesh(),
        rotations=(0,),
        tags=frozenset({"air"}),
    )
