"""Map unit-cube tile geometry onto the irregular quad prisms of a solved town.

The mapping is bilinear in XY and *linear* in Z.  Z is deliberately not scaled
by cell size: doing so would make storey heights differ from column to column
and nothing would line up across the town.

Seams weld exactly.  Two neighbouring cells build their shared wall from the
same four grid points, and both evaluate the same bilinear parametrisation over
them, so the vertices land on identical coordinates and the welding pass below
merges them.

Output is flat scalar arrays, ready to hand straight to ``foreach_set``.
Blender's ``Mesh.from_pydata`` already calls ``foreach_set`` internally -- the
only thing it adds is flattening nested tuples -- so emitting flat data here
skips that entirely.  ``bmesh`` is the wrong tool for bulk construction: it is
for topological editing, and its per-element Python objects are far slower.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .lattice import CellLattice
from .tileset import Tileset

#: Coordinates are welded on a grid this fine.  Quantising first matters:
#: float tolerance comparisons are not transitive, so they cannot define the
#: equivalence classes a weld needs.
WELD_SCALE = 1e5


def rotate_uv(u: float, v: float, rotation: int) -> Tuple[float, float]:
    """Turn unit-square coordinates by ``rotation`` quarter turns.

    Matches the module convention in :mod:`core.tileset`: tile-local side ``k``
    ends up on cell-local direction ``(k + rotation) % 4``.
    """
    r = rotation & 3
    if r == 0:
        return (u, v)
    if r == 1:
        return (1.0 - v, u)
    if r == 2:
        return (1.0 - u, 1.0 - v)
    return (v, 1.0 - u)


def trilinear(
    corners: Sequence[Tuple[float, float, float]],
    u: float,
    v: float,
    w: float,
) -> Tuple[float, float, float]:
    """Place a unit-cube point inside a prism given its 8 corners.

    ``corners`` is the bottom quad followed by the top quad, in local edge
    order -- exactly what :meth:`core.lattice.CellLattice.corner_positions`
    returns.
    """
    a = (1.0 - u) * (1.0 - v)
    b = u * (1.0 - v)
    c = u * v
    d = (1.0 - u) * v

    b0, b1, b2, b3, t0, t1, t2, t3 = corners
    lx = a * b0[0] + b * b1[0] + c * b2[0] + d * b3[0]
    ly = a * b0[1] + b * b1[1] + c * b2[1] + d * b3[1]
    lz = a * b0[2] + b * b1[2] + c * b2[2] + d * b3[2]
    hx = a * t0[0] + b * t1[0] + c * t2[0] + d * t3[0]
    hy = a * t0[1] + b * t1[1] + c * t2[1] + d * t3[1]
    hz = a * t0[2] + b * t1[2] + c * t2[2] + d * t3[2]

    return (
        lx + (hx - lx) * w,
        ly + (hy - ly) * w,
        lz + (hz - lz) * w,
    )


@dataclass
class MeshArrays:
    """Flat mesh data in the shape ``foreach_set`` wants."""

    coords: List[float] = field(default_factory=list)
    loop_verts: List[int] = field(default_factory=list)
    loop_starts: List[int] = field(default_factory=list)
    loop_totals: List[int] = field(default_factory=list)
    materials: List[int] = field(default_factory=list)

    @property
    def num_vertices(self) -> int:
        return len(self.coords) // 3

    @property
    def num_faces(self) -> int:
        return len(self.loop_starts)

    @property
    def num_loops(self) -> int:
        return len(self.loop_verts)

    @property
    def is_empty(self) -> bool:
        return not self.loop_starts

    def vertex(self, index: int) -> Tuple[float, float, float]:
        base = index * 3
        return (self.coords[base], self.coords[base + 1], self.coords[base + 2])

    def face(self, index: int) -> List[int]:
        start = self.loop_starts[index]
        return self.loop_verts[start : start + self.loop_totals[index]]

    def check(self) -> List[str]:
        problems: List[str] = []
        if len(self.loop_starts) != len(self.loop_totals):
            problems.append("loop_starts and loop_totals disagree")
        if len(self.loop_starts) != len(self.materials):
            problems.append("materials are not one per face")
        expected = 0
        for i, (start, total) in enumerate(zip(self.loop_starts, self.loop_totals)):
            if start != expected:
                problems.append("face %d starts at %d, expected %d" % (i, start, expected))
            if total < 3:
                problems.append("face %d has %d loops" % (i, total))
            expected += total
        if expected != len(self.loop_verts):
            problems.append(
                "loops total %d but loop_verts has %d" % (expected, len(self.loop_verts))
            )
        count = self.num_vertices
        for i, v in enumerate(self.loop_verts):
            if not 0 <= v < count:
                problems.append("loop %d references vertex %d of %d" % (i, v, count))
                break
        return problems


class _Welder:
    """Assigns vertex indices, merging coincident points."""

    __slots__ = ("coords", "_index")

    def __init__(self) -> None:
        self.coords: List[float] = []
        self._index: Dict[Tuple[int, int, int], int] = {}

    def add(self, point: Tuple[float, float, float]) -> int:
        key = (
            round(point[0] * WELD_SCALE),
            round(point[1] * WELD_SCALE),
            round(point[2] * WELD_SCALE),
        )
        found = self._index.get(key)
        if found is None:
            found = len(self.coords) // 3
            self._index[key] = found
            self.coords.extend(point)
        return found


def assemble(
    lattice: CellLattice,
    tileset: Tileset,
    result: Sequence[int],
    cells: Optional[Sequence[int]] = None,
    weld: bool = True,
) -> MeshArrays:
    """Build the whole town mesh from a solved assignment.

    ``result`` is one module index per cell, as returned by
    :func:`core.wfc.solve`.
    """
    if len(result) != lattice.num_cells:
        raise ValueError("result must cover every cell")

    arrays = MeshArrays()
    welder = _Welder() if weld else None
    coords = arrays.coords

    for cell in lattice.cells() if cells is None else cells:
        module = tileset.modules[result[cell]]
        mesh = tileset.tiles[module.tile].mesh
        if mesh is None or mesh.is_empty:
            continue

        rotation = module.rotation
        # The tile is authored as a rotation class, so its own side ``side`` is
        # the cell's direction ``side + rotation``.  A neighbour there means the
        # town carries on, and a rim-gated face would be interior.
        kept = (
            [
                index
                for index, side in enumerate(mesh.rim_sides)
                if side < 0 or lattice.neighbor(cell, (side + rotation) % 4) is None
            ]
            if mesh.rim_sides
            else range(len(mesh.faces))
        )
        if not kept:
            continue

        # Place only the vertices the kept faces actually use.  Mapping the
        # whole tile would strand the ones a dropped face brought with it --
        # the skirt's lower ring, which nothing else touches.
        corners = lattice.corner_positions(cell)
        remap: Dict[int, int] = {}
        for index in kept:
            for i in mesh.faces[index]:
                if i in remap:
                    continue
                u, v, w = mesh.verts[i]
                ru, rv = rotate_uv(u, v, rotation)
                point = trilinear(corners, ru, rv, w)
                if welder is not None:
                    remap[i] = welder.add(point)
                else:
                    remap[i] = len(coords) // 3
                    coords.extend(point)

        for index in kept:
            face = mesh.faces[index]
            arrays.loop_starts.append(len(arrays.loop_verts))
            arrays.loop_totals.append(len(face))
            arrays.loop_verts.extend(remap[i] for i in face)
            arrays.materials.append(mesh.materials[index] if mesh.materials else 0)

    if welder is not None:
        arrays.coords = welder.coords
    return arrays


def grid_mesh_arrays(lattice: CellLattice, level: int = 0) -> MeshArrays:
    """Just the flat base grid, for previewing it before solving."""
    arrays = MeshArrays()
    mesh = lattice.mesh
    z = level * lattice.level_height
    for v in range(mesh.num_vertices):
        arrays.coords.extend((mesh.vx[v], mesh.vy[v], z))
    for face in range(mesh.num_faces):
        corners = lattice.face_corners[face]
        arrays.loop_starts.append(len(arrays.loop_verts))
        arrays.loop_totals.append(len(corners))
        arrays.loop_verts.extend(corners)
        arrays.materials.append(0)
    return arrays
