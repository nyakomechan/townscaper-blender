"""Where a hand-edited occupancy field lives, and how it stays honest.

The field is per grid *vertex*, and the grid object's vertex indices already
are the core mesh's vertex ids: :func:`~core.deform.grid_mesh_arrays` writes
coordinates straight through in core order, and ``validate()`` finds nothing to
remove in a plain quad grid.  No mapping table exists because none is needed,
which is the whole reason the field can be an ordinary mesh attribute rather
than a side table keyed by position.

Two attributes, both on the POINT domain of the grid mesh:

``twfc_height``
    :data:`AUTO` (-1) means *leave this vertex to the generator*; ``>= 0`` is an
    explicit height in storeys.  The sentinel is what makes "not painted"
    distinguishable from "painted empty", and that one distinction is what lets
    a hand-placed square survive somebody dragging Density afterwards.  It is
    also why there is no separate paint/procedural mode to switch between: an
    unpainted grid behaves exactly as it did before this module existed.

``twfc_buildable``
    False on the shoreline, which never fills -- an invariant of
    :class:`~core.occupancy.Occupancy` rather than a convention.  Written once
    at grid build time from the half-edge mesh, which knows its boundary loops
    exactly; rediscovering them from a Blender mesh afterwards is guesswork by
    comparison.

A painted field only means anything for the grid it was painted on, so the grid
*object* also carries :data:`GRID_KEY`, a fingerprint of the settings that feed
grid generation.  ``ops_solve`` regrows the grid from those settings on every
solve, so a matching fingerprint is precisely the guarantee that vertex *i* is
still the same vertex.  When it does not match and there is paint to lose, the
answer is to stop rather than to guess -- see :func:`painted_heights`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import bpy

from ..core.halfedge import HalfEdgeMesh

#: Per-vertex height attribute, in storeys.
HEIGHT = "twfc_height"
#: Per-vertex "this vertex may be filled" attribute.
BUILDABLE = "twfc_buildable"
#: Grid fingerprint, stored on the *object* rather than the mesh so that
#: swapping the mesh datablock cannot leave a stale key attached to it.
GRID_KEY = "twfc_grid_key"

#: Height meaning "no opinion -- let the generator decide".
AUTO = -1

#: Settings every grid method reads.  Kept in sync with
#: :func:`~adapters.pipeline.build_grid` by hand; the test suite checks it.
COMMON_PROPS = (
    "grid_method",
    "seed",
    "rings",
    "edge",
    "irregularity",
    "uniformity",
    "plot_variety",
    "relax_square",
)
#: Settings only one method reads.  Listing them per method rather than all at
#: once matters: dragging Spread while Triangle Pairing is selected changes no
#: vertex, and invalidating somebody's paint over it would be a lie.
METHOD_PROPS = {
    "TRIPAIR": ("coast",),
    "FRONT": ("density_shape", "relax_tutte"),
}


class StaleGrid(ValueError):
    """The painted field belongs to a grid these settings no longer produce."""


# -- fingerprint -------------------------------------------------------------


def grid_key(settings) -> str:
    """A short string that changes exactly when the grid's vertices would."""
    method = getattr(settings, "grid_method", "TRIPAIR")
    names = COMMON_PROPS + METHOD_PROPS.get(method, ())
    parts = []
    for name in names:
        value = getattr(settings, name, None)
        # Blender hands back a float for FloatProperty even when the UI showed
        # a round number, so format rather than repr: "1" and "1.0" must not be
        # two different grids.
        parts.append("%.6g" % value if isinstance(value, float) else str(value))
    return "|".join(parts)


def grid_object(settings) -> Optional[bpy.types.Object]:
    obj = bpy.data.objects.get(settings.grid_name)
    if obj is None or obj.type != "MESH" or obj.data is None:
        return None
    return obj


def is_stale(obj: Optional[bpy.types.Object], settings) -> bool:
    """Was this grid object built from settings other than the current ones?"""
    if obj is None:
        return False
    return obj.get(GRID_KEY, "") != grid_key(settings)


# -- attribute access --------------------------------------------------------


def _attribute(mesh, name: str, data_type: str):
    """The POINT attribute ``name``, or ``None``.

    A same-named attribute on the wrong domain or of the wrong type is somebody
    else's, not a broken one of ours, so it reads as absent rather than being
    silently replaced.
    """
    attr = mesh.attributes.get(name)
    if attr is None or attr.domain != "POINT" or attr.data_type != data_type:
        return None
    return attr


def _ensure(mesh, name: str, data_type: str):
    attr = _attribute(mesh, name, data_type)
    if attr is not None:
        return attr
    existing = mesh.attributes.get(name)
    if existing is not None:
        mesh.attributes.remove(existing)
    return mesh.attributes.new(name, data_type, "POINT")


def read_heights(mesh) -> Optional[List[int]]:
    """Explicit heights per vertex, or ``None`` if this grid has no field."""
    attr = _attribute(mesh, HEIGHT, "INT")
    if attr is None:
        return None
    values = [0] * len(mesh.vertices)
    attr.data.foreach_get("value", values)
    return values


def write_heights(mesh, heights: Sequence[int]) -> None:
    attr = _ensure(mesh, HEIGHT, "INT")
    attr.data.foreach_set("value", list(heights))
    mesh.update()


def read_buildable(mesh) -> Optional[List[bool]]:
    attr = _attribute(mesh, BUILDABLE, "BOOLEAN")
    if attr is None:
        return None
    values = [False] * len(mesh.vertices)
    attr.data.foreach_get("value", values)
    return [bool(v) for v in values]


def init_grid(mesh, source: HalfEdgeMesh, carry: Optional[Sequence[int]] = None) -> None:
    """Attach both attributes to a freshly built grid datablock.

    ``carry`` is a field from the grid this one replaces.  Regenerating with
    unchanged settings rebuilds an identical grid, and losing a morning of
    painting to a habitual click on Generate Grid would be indefensible -- so
    the caller checks the fingerprint and hands the old field back through here.
    """
    count = len(mesh.vertices)
    shore = set(source.boundary_vertices())
    buildable = _ensure(mesh, BUILDABLE, "BOOLEAN")
    buildable.data.foreach_set("value", [v not in shore for v in range(count)])

    heights = [AUTO] * count
    if carry is not None and len(carry) == count:
        heights = [AUTO if v in shore else int(h) for v, h in enumerate(carry)]
    write_heights(mesh, heights)


# -- what the solver asks for ------------------------------------------------


def painted_heights(settings) -> Optional[List[int]]:
    """The hand-edited field for the grid these settings describe.

    ``None`` when there is nothing to apply, which covers every case that
    existed before painting did: no grid object, a grid built by an older
    version, or a grid nobody has painted on.

    Raises :class:`StaleGrid` when the grid object was built from different
    settings *and* carries paint.  Applying it would put buildings at arbitrary
    vertices, and dropping it silently would throw away work, so neither is on
    offer.
    """
    obj = grid_object(settings)
    if obj is None:
        return None
    heights = read_heights(obj.data)
    if heights is None or not any(h >= 0 for h in heights):
        return None
    if is_stale(obj, settings):
        raise StaleGrid(
            "%s was built from different grid settings, and %d of its vertices "
            "are painted. Regenerate the grid, or undo the setting you changed"
            % (obj.name, sum(1 for h in heights if h >= 0))
        )
    return heights


def count_painted(heights: Optional[Sequence[int]]) -> int:
    return sum(1 for h in heights if h >= 0) if heights else 0


# -- editing -----------------------------------------------------------------

#: What a paint stroke or a selection does to the vertices it covers.
MODE_ITEMS = [
    ("SET", "Set", "Set the columns to the height below"),
    ("ADD", "Raise", "One storey taller, taking the vertex out of Auto"),
    ("SUB", "Lower", "One storey shorter"),
    ("CLEAR", "Empty", "Explicitly nothing here, whatever the density says"),
    ("AUTO", "Auto", "Hand the vertices back to the generator"),
]


def apply(
    heights: List[int],
    buildable: Optional[Sequence[bool]],
    vertices: Sequence[int],
    mode: str,
    height: int,
    levels: int,
) -> int:
    """Edit ``heights`` in place; return how many entries actually changed.

    Deliberately a plain list operation with no ``bpy`` in sight, so both input
    paths -- an edit-mode selection and a modal brush stroke -- go through one
    tested implementation and cannot drift apart.

    ``ADD`` and ``SUB`` step by one storey and read :data:`AUTO` as zero.  There
    is no better answer available: what the generator would have put at an Auto
    vertex depends on settings this call does not have, and asking for it would
    mean regenerating the whole field on every click.  Raising an untouched
    vertex therefore takes it out of Auto at one storey, which is also what
    clicking bare ground in Townscaper does.
    """
    changed = 0
    for vertex in vertices:
        if vertex < 0 or vertex >= len(heights):
            continue
        if buildable is not None and not buildable[vertex]:
            # The shoreline, which Occupancy would clamp to 0 anyway.  Skipping
            # it here rather than writing a value that later evaporates keeps
            # the attribute and the solve agreeing about what is painted.
            continue
        old = heights[vertex]
        if mode == "AUTO":
            new = AUTO
        else:
            if mode == "SET":
                new = height
            elif mode == "ADD":
                new = max(0, old) + 1
            elif mode == "SUB":
                new = max(0, old) - 1
            elif mode == "CLEAR":
                new = 0
            else:
                raise ValueError("unknown paint mode %r" % mode)
            new = max(0, min(levels, new))
        if new != old:
            heights[vertex] = new
            changed += 1
    return changed
