"""A massing preview of the hand-painted occupancy field.

Painting is blind without one, and a marker at each painted vertex would be
worse than nothing: the field lives on grid *vertices*, and what a filled vertex
produces is the quarter of each cell around it -- a diamond straddling the
vertex, not a block sitting on it.  Those two pictures look nothing alike, and
the whole reason the occupancy sits on vertices is the shape of the first one.

So this draws the real footprint.  For each solid vertex, and each cell touching
it, the quarter running ``vertex -> edge midpoint -> cell centre -> edge
midpoint`` is extruded to that vertex's height.

Two facts from :mod:`core.occupancy` keep it to one pass with no bookkeeping:

* The two quarters either side of a grid *edge* both belong to the vertex on
  that edge, so they are always equally solid and the wall between them is
  never needed.  Only the two quarters inside a cell belong to different
  vertices, so those are the only walls that can exist -- one per cell corner,
  drawn only over the height by which this vertex outranks its neighbour.  That
  is what makes a row of painted vertices read as one massed building with
  steps in it rather than as separate towers.
* The shoreline never fills, so a solid vertex is always interior, so every
  edge around it has a cell on both sides.  There is no open side to close and
  no boundary case to write.

Deliberately not the solved town: an Auto vertex counts as empty here even when
the generator is about to fill it.  The preview answers "what have I decided",
which is the question in front of you while painting.  Generate Town answers
the other one, and takes about a second.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from .deform import MeshArrays, _Welder

#: Height meaning "no opinion", matching the add-on's stored sentinel.  A
#: vertex at this value contributes nothing at all.
AUTO = -1

#: Material slot for solid massing, and for a vertex explicitly emptied.  An
#: emptied vertex is a decision and has to be visible as one; drawing nothing
#: would make it indistinguishable from a vertex nobody has touched.
MAT_SOLID = 0
MAT_EMPTY = 1

#: How far off the ground an emptied vertex's plate floats, in storeys.  Only
#: enough to clear the terrain it would otherwise fight with.
EMPTY_LIFT = 0.03


def preview_arrays(
    positions: Sequence[Tuple[float, float]],
    faces: Sequence[Sequence[int]],
    heights: Sequence[int],
    level_height: float = 1.0,
) -> MeshArrays:
    """Massing for the painted vertices of a grid.

    ``positions`` and ``faces`` describe the flat base grid -- exactly what the
    grid object in the scene already holds, which is why this takes plain
    sequences rather than a :class:`~core.lattice.CellLattice`.  Rebuilding the
    lattice would mean regrowing the grid on every brush stroke.
    """
    arrays = MeshArrays()
    welder = _Welder()
    count = len(heights)

    def quad(ring: Sequence[Tuple[float, float, float]], material: int) -> None:
        arrays.loop_starts.append(len(arrays.loop_verts))
        arrays.loop_totals.append(len(ring))
        arrays.loop_verts.extend(welder.add(point) for point in ring)
        arrays.materials.append(material)

    for face in faces:
        size = len(face)
        if size < 3:
            continue
        centre = (
            sum(positions[v][0] for v in face) / size,
            sum(positions[v][1] for v in face) / size,
        )
        for corner, vertex in enumerate(face):
            height = heights[vertex] if vertex < count else AUTO
            if height < 0:
                continue

            here = positions[vertex]
            after = positions[face[(corner + 1) % size]]
            before = positions[face[(corner - 1) % size]]
            # Counter-clockwise, matching the grid face it is cut from, so the
            # caps come out facing up and the walls facing outward.
            ring = (
                here,
                ((here[0] + after[0]) * 0.5, (here[1] + after[1]) * 0.5),
                centre,
                ((here[0] + before[0]) * 0.5, (here[1] + before[1]) * 0.5),
            )

            if height == 0:
                lift = EMPTY_LIFT * level_height
                quad([(x, y, lift) for x, y in ring], MAT_EMPTY)
                continue

            top = height * level_height
            quad([(x, y, top) for x, y in ring], MAT_SOLID)
            quad([(x, y, 0.0) for x, y in reversed(ring)], MAT_SOLID)

            # The two walls inside this cell, each held down by the neighbour
            # sharing it.  Ring point 0 is the vertex itself and point 2 the
            # cell centre, so segments 1->2 and 2->3 are exactly those two.
            for start, neighbour in ((1, face[(corner + 1) % size]), (2, face[(corner - 1) % size])):
                other = heights[neighbour] if neighbour < count else AUTO
                base = max(0, other) * level_height
                if base >= top:
                    continue
                lo = ring[start]
                hi = ring[start + 1]
                quad(
                    [
                        (lo[0], lo[1], base),
                        (hi[0], hi[1], base),
                        (hi[0], hi[1], top),
                        (lo[0], lo[1], top),
                    ],
                    MAT_SOLID,
                )

    arrays.coords = welder.coords
    return arrays
