"""The painted occupancy field as geometry -- and as the thing you click on.

Painting is blind without a picture, and a marker at each painted vertex would
be worse than nothing: the field lives on grid *vertices*, and what a filled
vertex produces is the quarter of each cell around it -- a diamond straddling
the vertex, not a block sitting on it.  Those two pictures look nothing alike,
and the whole reason the occupancy sits on vertices is the shape of the first
one.  So this draws the real footprint, one quarter-prism per filled block.

It is also the editing surface, which is the more interesting half.  Every face
here separates a block that exists from a cell that does not, and there are
only three ways that happens:

* an inner wall, between this quarter and the neighbouring vertex's quarter in
  the same cell,
* a cap on top, where the level above is empty,
* a cap underneath, where the level below is empty.

So a face names exactly one empty neighbour, and clicking it can only mean one
thing -- fill that neighbour, or remove the block the face belongs to.  Both
are reported per face in :class:`Preview` for the brush to look up after a ray
hit, which is the whole of turning a click into an edit.

The fourth possible side, across a grid *edge*, never appears: the quarters on
either side of a grid edge belong to the same vertex column, so they are always
equally solid and there is nothing between them.  Nor is it ever on the grid
boundary, since the shoreline never fills.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from .deform import MeshArrays, _Welder

#: Column meaning "no opinion", matching the add-on's stored sentinel.  Such a
#: vertex contributes nothing: the preview shows what has been decided.
AUTO = -1

#: Material slot for solid massing, and for a vertex explicitly emptied.  An
#: emptied vertex is a decision and has to be visible as one; drawing nothing
#: would make it indistinguishable from a vertex nobody has touched.
MAT_SOLID = 0
MAT_EMPTY = 1

#: How far off the ground an emptied vertex's plate floats, in storeys.  Only
#: enough to clear the terrain it would otherwise fight with.
EMPTY_LIFT = 0.03

#: Stands in for "there is no block here" in a face's owner or target.
NONE = -1


@dataclass
class Preview:
    """Massing, plus what each face means to a click."""

    arrays: MeshArrays = field(default_factory=MeshArrays)
    #: The block this face belongs to -- what a remove-click takes away.
    owner_vertex: List[int] = field(default_factory=list)
    owner_level: List[int] = field(default_factory=list)
    #: The empty cell on the other side -- what an add-click fills.
    target_vertex: List[int] = field(default_factory=list)
    target_level: List[int] = field(default_factory=list)

    def face_count(self) -> int:
        return self.arrays.num_faces

    def check(self) -> List[str]:
        problems = self.arrays.check()
        for name in ("owner_vertex", "owner_level", "target_vertex", "target_level"):
            if len(getattr(self, name)) != self.arrays.num_faces:
                problems.append("%s is not one per face" % name)
        return problems


def preview_arrays(
    positions: Sequence[Tuple[float, float]],
    faces: Sequence[Sequence[int]],
    columns: Sequence[int],
    level_height: float = 1.0,
) -> Preview:
    """Massing for the painted columns of a grid.

    ``positions`` and ``faces`` describe the flat base grid -- exactly what the
    grid object in the scene already holds, which is why this takes plain
    sequences rather than a :class:`~core.lattice.CellLattice`.  Rebuilding the
    lattice would mean regrowing the grid on every brush stroke.

    One face per storey rather than one per run of them: a merged wall would be
    cheaper, but then a click on it would not name a single block, and naming a
    single block is the point.
    """
    preview = Preview()
    arrays = preview.arrays
    welder = _Welder()
    count = len(columns)

    def quad(ring, material, owner, target) -> None:
        arrays.loop_starts.append(len(arrays.loop_verts))
        arrays.loop_totals.append(len(ring))
        arrays.loop_verts.extend(welder.add(point) for point in ring)
        arrays.materials.append(material)
        preview.owner_vertex.append(owner[0])
        preview.owner_level.append(owner[1])
        preview.target_vertex.append(target[0])
        preview.target_level.append(target[1])

    for face in faces:
        size = len(face)
        if size < 3:
            continue
        centre = (
            sum(positions[v][0] for v in face) / size,
            sum(positions[v][1] for v in face) / size,
        )
        for corner, vertex in enumerate(face):
            mask = columns[vertex] if vertex < count else AUTO
            if mask < 0:
                continue

            here = positions[vertex]
            after = face[(corner + 1) % size]
            before = face[(corner - 1) % size]
            # Counter-clockwise, matching the grid face it is cut from, so the
            # caps come out facing up and the walls facing outward.
            ring = (
                here,
                ((here[0] + positions[after][0]) * 0.5, (here[1] + positions[after][1]) * 0.5),
                centre,
                ((here[0] + positions[before][0]) * 0.5, (here[1] + positions[before][1]) * 0.5),
            )

            if mask == 0:
                lift = EMPTY_LIFT * level_height
                quad(
                    [(x, y, lift) for x, y in ring],
                    MAT_EMPTY,
                    (NONE, NONE),
                    (vertex, 0),
                )
                continue

            for level in range(mask.bit_length()):
                if not mask >> level & 1:
                    continue
                owner = (vertex, level)
                low = level * level_height
                high = low + level_height

                if not mask >> (level + 1) & 1:
                    quad([(x, y, high) for x, y in ring], MAT_SOLID, owner,
                         (vertex, level + 1))
                if level == 0 or not mask >> (level - 1) & 1:
                    # At level 0 the cap is buried in the terrain, and there is
                    # nothing below the ground to fill, so it names no target.
                    below = (vertex, level - 1) if level else (NONE, NONE)
                    quad([(x, y, low) for x, y in reversed(ring)], MAT_SOLID, owner, below)

                # The two walls inside this cell, each facing a different
                # neighbouring vertex.  Ring point 0 is the vertex itself and
                # point 2 the cell centre, so segments 1->2 and 2->3 are those.
                for start, neighbour in ((1, after), (2, before)):
                    other = columns[neighbour] if neighbour < count else AUTO
                    if max(0, other) >> level & 1:
                        continue
                    lo, hi = ring[start], ring[start + 1]
                    quad(
                        [
                            (lo[0], lo[1], low),
                            (hi[0], hi[1], low),
                            (hi[0], hi[1], high),
                            (lo[0], lo[1], high),
                        ],
                        MAT_SOLID,
                        owner,
                        (neighbour, level),
                    )

    arrays.coords = welder.coords
    return preview
