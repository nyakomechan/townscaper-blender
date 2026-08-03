"""The 3D cell lattice the solver runs on: quad prisms stacked over the grid.

A cell is one quad face extruded between two consecutive height levels.  Each
cell has six neighbours -- four through the quad's edges, plus up and down.

The one thing that makes this different from a regular voxel grid, and the
thing every downstream stage has to respect: **there is no global compass.**
Cell ``c`` reaches ``c'`` through its own local edge index ``d``, and ``c'``
reaches back through some ``d'`` that is a property of that particular
adjacency, not ``(d + 2) % 4``.  Directions are per-face, so a module's
rotation is part of its identity (see :mod:`core.tileset`).

Local edge 0 of every face is pinned to the half-edge whose origin has the
lowest vertex id.  Without a deterministic choice the whole rotation frame
reshuffles when a grid is rebuilt, and the same seed stops producing the same
town -- which users reasonably assume it will.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Tuple

from .halfedge import BOUNDARY, HalfEdgeMesh

#: Lateral directions are 0-3 (the face's own edge indices); 4 is up, 5 is down.
DIR_UP = 4
DIR_DOWN = 5
NUM_DIRS = 6
LATERAL_DIRS = (0, 1, 2, 3)

OPPOSITE_VERTICAL = {DIR_UP: DIR_DOWN, DIR_DOWN: DIR_UP}


class CellLattice:
    """Quad prisms over a base grid, plus the neighbour graph joining them."""

    __slots__ = (
        "mesh",
        "levels",
        "level_height",
        "face_half_edges",
        "face_corners",
        "lateral",
        "_num_cells",
    )

    def __init__(
        self,
        mesh: HalfEdgeMesh,
        levels: int = 6,
        level_height: float = 1.0,
    ) -> None:
        if levels < 1:
            raise ValueError("levels must be at least 1")
        if not mesh.finalized:
            raise ValueError("lattice needs a finalized mesh")
        self.mesh = mesh
        self.levels = levels
        self.level_height = level_height

        self.face_half_edges: List[List[int]] = []
        self.face_corners: List[List[int]] = []
        for f in range(mesh.num_faces):
            hes = mesh.face_half_edges(f)
            if len(hes) != 4:
                raise ValueError("face %d is not a quad" % f)
            # Rotate so edge 0 is the one leaving the lowest-numbered vertex.
            start = min(range(4), key=lambda i: mesh.he_origin[hes[i]])
            ordered = hes[start:] + hes[:start]
            self.face_half_edges.append(ordered)
            self.face_corners.append([mesh.he_origin[h] for h in ordered])

        index_in_face = {}
        for f, hes in enumerate(self.face_half_edges):
            for d, h in enumerate(hes):
                index_in_face[h] = (f, d)

        self.lateral: List[List[Optional[Tuple[int, int]]]] = []
        for f, hes in enumerate(self.face_half_edges):
            row: List[Optional[Tuple[int, int]]] = []
            for h in hes:
                twin = mesh.he_twin[h]
                if mesh.he_face[twin] == BOUNDARY:
                    row.append(None)
                else:
                    row.append(index_in_face[twin])
            self.lateral.append(row)

        self._num_cells = mesh.num_faces * levels

    # -- indexing -----------------------------------------------------------

    @property
    def num_cells(self) -> int:
        return self._num_cells

    @property
    def num_faces(self) -> int:
        return self.mesh.num_faces

    def cell(self, face: int, level: int) -> int:
        return face * self.levels + level

    def unpack(self, cell: int) -> Tuple[int, int]:
        return divmod(cell, self.levels)

    def face_of(self, cell: int) -> int:
        return cell // self.levels

    def level_of(self, cell: int) -> int:
        return cell % self.levels

    def cells(self) -> Iterator[int]:
        return iter(range(self._num_cells))

    def column(self, face: int) -> List[int]:
        base = face * self.levels
        return list(range(base, base + self.levels))

    # -- adjacency ----------------------------------------------------------

    def neighbor(self, cell: int, direction: int) -> Optional[Tuple[int, int]]:
        """``(neighbour_cell, direction_back)``, or ``None`` at the lattice edge."""
        face, level = divmod(cell, self.levels)
        if direction < 4:
            link = self.lateral[face][direction]
            if link is None:
                return None
            other_face, back = link
            return (other_face * self.levels + level, back)
        if direction == DIR_UP:
            if level + 1 >= self.levels:
                return None
            return (cell + 1, DIR_DOWN)
        if direction == DIR_DOWN:
            if level == 0:
                return None
            return (cell - 1, DIR_UP)
        raise ValueError("direction %d out of range" % direction)

    def neighbors(self, cell: int) -> List[Optional[Tuple[int, int]]]:
        return [self.neighbor(cell, d) for d in range(NUM_DIRS)]

    def build_neighbor_table(self) -> List[Optional[Tuple[int, int]]]:
        """Flat ``cell * NUM_DIRS + direction`` table, for the solver's hot loop."""
        table: List[Optional[Tuple[int, int]]] = []
        for cell in range(self._num_cells):
            for d in range(NUM_DIRS):
                table.append(self.neighbor(cell, d))
        return table

    def is_boundary_face(self, face: int) -> bool:
        return any(link is None for link in self.lateral[face])

    def boundary_faces(self) -> List[int]:
        return [f for f in range(self.mesh.num_faces) if self.is_boundary_face(f)]

    # -- geometry -----------------------------------------------------------

    def corner_positions(self, cell: int) -> List[Tuple[float, float, float]]:
        """The prism's 8 corners: bottom 0-3 then top 4-7, in local edge order.

        Z is a plain multiple of ``level_height`` and is never scaled by cell
        size -- otherwise storey heights would drift from column to column and
        nothing would line up across the town.
        """
        face, level = divmod(cell, self.levels)
        corners = self.face_corners[face]
        z0 = level * self.level_height
        z1 = z0 + self.level_height
        vx, vy = self.mesh.vx, self.mesh.vy
        out = [(vx[v], vy[v], z0) for v in corners]
        out.extend((vx[v], vy[v], z1) for v in corners)
        return out

    def face_center(self, face: int) -> Tuple[float, float]:
        return self.mesh.face_centroid(face)

    def check(self) -> List[str]:
        """Adjacency must be symmetric, or sockets will silently mismatch."""
        problems: List[str] = []
        for cell in range(self._num_cells):
            for d in range(NUM_DIRS):
                link = self.neighbor(cell, d)
                if link is None:
                    continue
                other, back = link
                mirror = self.neighbor(other, back)
                if mirror is None:
                    problems.append(
                        "cell %d dir %d -> cell %d dir %d has no way back" % (cell, d, other, back)
                    )
                elif mirror != (cell, d):
                    problems.append(
                        "cell %d dir %d -> %s, but back gives %s" % (cell, d, link, mirror)
                    )
        return problems


def active_face_mask(lattice: CellLattice, faces: Optional[Sequence[int]]) -> List[bool]:
    """``True`` per face for the faces the town may occupy.  ``None`` means all."""
    mask = [faces is None] * lattice.num_faces
    if faces is not None:
        for f in faces:
            mask[f] = True
    return mask
