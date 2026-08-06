"""Operators that edit the occupancy field by hand.

Painting is an *edit of the field*, never of the geometry: nothing here touches
the town mesh, and the town is rebuilt from the field by the ordinary Generate
Town path.  That is what keeps hand-editing and the generator from being two
competing sources of truth.

Editing is safe by construction, which is worth knowing before reading the
code looking for validation that is not there.  A cell's shape follows from the
four vertex columns at its corners, and two cells sharing an edge read the same
two columns -- so consistency is a property of the field rather than something
an edit could break.  The only rule is the shoreline, and
:func:`~adapters.occupancy_store.apply` skips it.

The edit-mode operator is the one that does the work.  Blender's box, circle
and lasso selection are a better vertex-picking UI than anything this add-on
could write, and going through the selection means undo, repeat and the F9
adjust panel all arrive for free.
"""

# NOTE: deliberately no ``from __future__ import annotations`` here.  Blender
# declares properties as class annotations and reads them back from
# ``__annotations__`` at registration; under PEP 563 every one of them would be
# the *string* "IntProperty(...)" instead of the property object, and
# register_class silently skips anything that is not a property.  The add-on
# would install cleanly and come up with an entirely empty panel.
import bpy
from bpy.types import Operator

from ..core import occupancy_preview
from ..core.frontgrow import GrowthError
from . import build, occupancy_store, pipeline
from .props import settings

#: The massing preview object.  A separate object rather than an overlay drawn
#: with the ``gpu`` module: it survives a redraw handler being lost, it can be
#: hidden and framed like anything else, and it costs no new drawing code.
PREVIEW_NAME = "TWFC Occupancy"
PREVIEW_COLORS = (
    ("TWFC Paint", (0.94, 0.58, 0.16, 1.0)),
    ("TWFC Paint Empty", (0.29, 0.33, 0.39, 1.0)),
)


def refresh_preview(context, cfg, heights=None) -> None:
    """Rebuild the massing preview, or take it away when there is nothing to show.

    ``heights`` is passed in by the edit-mode operator, which has just written
    values into a bmesh that the mesh datablock has not seen: reading the
    attribute here would show the state before the click.  Positions and
    topology are read from the datablock either way, and are right in both
    modes because painting never moves a vertex.
    """
    grid = occupancy_store.grid_object(cfg)
    if grid is not None and heights is None:
        heights = occupancy_store.read_heights(grid.data)
    if grid is None or not getattr(cfg, "show_paint_preview", True) or not heights:
        remove_preview()
        return
    if not any(height >= 0 for height in heights):
        remove_preview()
        return

    mesh = grid.data
    arrays = occupancy_preview.preview_arrays(
        [(vertex.co.x, vertex.co.y) for vertex in mesh.vertices],
        [tuple(polygon.vertices) for polygon in mesh.polygons],
        heights,
        cfg.level_height,
    )
    materials = [build.ensure_material(name, color) for name, color in PREVIEW_COLORS]
    obj = build.replace_object(
        context, PREVIEW_NAME, build.build_mesh(PREVIEW_NAME, arrays, materials)
    )
    # Not selected and not made active: this runs from inside a paint operator,
    # and stealing the selection would take the grid out from under the brush.
    obj.matrix_world = grid.matrix_world.copy()
    obj.hide_render = True
    obj.hide_viewport = False


def hide_preview(context) -> None:
    """Get the preview out of the way once the real town is standing in it."""
    obj = bpy.data.objects.get(PREVIEW_NAME)
    if obj is not None:
        obj.hide_viewport = True


def remove_preview() -> None:
    obj = bpy.data.objects.get(PREVIEW_NAME)
    if obj is None:
        return
    mesh = obj.data if obj.type == "MESH" else None
    bpy.data.objects.remove(obj)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _shoreline(bm):
    """The grid's boundary vertices, read straight off the topology.

    Deliberately not the ``twfc_buildable`` attribute, even though that is what
    it records: bmesh only grew a ``layers.bool`` accessor after 4.2, so reading
    it here would work on one supported Blender and raise on the other.  The
    boundary of a quad grid is exactly the vertices touching an edge with fewer
    than two faces, which every version can answer, and which cannot go stale.
    """
    return {
        vert.index
        for vert in bm.verts
        if any(len(edge.link_faces) < 2 for edge in vert.link_edges)
    }


def _grid_in_edit_mode(context):
    """The grid object, if that is what is currently open in edit mode."""
    obj = context.edit_object
    if obj is None or obj.type != "MESH":
        return None
    if obj.name != settings(context).grid_name:
        return None
    return obj


class TWFC_OT_paint_selected(Operator):
    bl_idname = "twfc.paint_selected"
    bl_label = "Paint Selected"
    bl_description = "Set the occupancy of the selected grid vertices"
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=occupancy_store.MODE_ITEMS,
        default="SET",
    )
    height: bpy.props.IntProperty(
        name="Height",
        description="Storeys, for Set",
        default=3,
        min=0,
        soft_max=16,
    )

    @classmethod
    def poll(cls, context):
        return _grid_in_edit_mode(context) is not None

    def execute(self, context):
        import bmesh

        cfg = settings(context)
        obj = _grid_in_edit_mode(context)
        mesh = obj.data
        bm = bmesh.from_edit_mesh(mesh)

        layer = bm.verts.layers.int.get(occupancy_store.HEIGHT)
        if layer is None:
            # Creating it here would fill every vertex with 0, and 0 means
            # "explicitly empty" rather than "unpainted" -- so a missing layer
            # is a grid from before this feature, not a grid to repair.
            self.report({"ERROR"}, "This grid has no occupancy field. Generate Grid first")
            return {"CANCELLED"}

        count = len(bm.verts)
        shore = _shoreline(bm)
        heights = [occupancy_store.AUTO] * count
        buildable = [index not in shore for index in range(count)]
        for vert in bm.verts:
            heights[vert.index] = vert[layer]
        selected = [vert.index for vert in bm.verts if vert.select]

        if not selected:
            self.report({"WARNING"}, "Nothing selected")
            return {"CANCELLED"}

        changed = occupancy_store.apply(
            heights, buildable, selected, self.mode, self.height, cfg.levels
        )
        if changed:
            for vert in bm.verts:
                vert[layer] = heights[vert.index]
            bmesh.update_edit_mesh(mesh)
            refresh_preview(context, cfg, heights)

        shore = sum(1 for index in selected if not buildable[index])
        report = "%d vertices changed" % changed
        if shore:
            report += ", %d on the shoreline left alone" % shore
        self.report({"INFO"}, report)
        return {"FINISHED"}


class TWFC_OT_edit_grid(Operator):
    bl_idname = "twfc.edit_grid"
    bl_label = "Edit the Grid"
    bl_description = "Open the grid in edit mode, ready to select vertices to paint"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return (
            context.mode == "OBJECT"
            and occupancy_store.grid_object(settings(context)) is not None
        )

    def execute(self, context):
        obj = occupancy_store.grid_object(settings(context))
        build.select_only(context, obj)
        bpy.ops.object.mode_set(mode="EDIT")
        context.tool_settings.mesh_select_mode = (True, False, False)
        # Whatever was selected last time is not what anyone means to paint now.
        bpy.ops.mesh.select_all(action="DESELECT")
        return {"FINISHED"}


class TWFC_OT_bake_occupancy(Operator):
    bl_idname = "twfc.bake_occupancy"
    bl_label = "Bake"
    bl_description = (
        "Write the generated field onto the grid, so a generated town can be "
        "edited by hand rather than started from nothing"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return occupancy_store.grid_object(settings(context)) is not None

    def execute(self, context):
        cfg = settings(context)
        obj = occupancy_store.grid_object(cfg)
        if occupancy_store.is_stale(obj, cfg):
            self.report({"ERROR"}, "The grid is older than these settings. Generate Grid first")
            return {"CANCELLED"}

        try:
            # Regrown rather than read back off the object: the field needs the
            # grid's vertex adjacency to smooth over, and the object carries
            # positions only.  Generation is deterministic, so this is the same
            # grid the object already shows.
            grid, _ = pipeline.build_grid(cfg)
        except GrowthError as exc:
            self.report({"ERROR"}, "Grid generation failed: %s" % exc)
            return {"CANCELLED"}

        field = pipeline.build_occupancy(pipeline.build_lattice(grid, cfg), cfg)
        mesh = obj.data
        if len(field.height) != len(mesh.vertices):
            self.report({"ERROR"}, "The grid object does not match these settings")
            return {"CANCELLED"}

        buildable = occupancy_store.read_buildable(mesh)
        heights = [
            height if buildable is None or buildable[vertex] else occupancy_store.AUTO
            for vertex, height in enumerate(field.height)
        ]
        occupancy_store.write_heights(mesh, heights)
        refresh_preview(context, cfg, heights)
        self.report(
            {"INFO"}, "%d vertices now set by hand" % occupancy_store.count_painted(heights)
        )
        return {"FINISHED"}


class TWFC_OT_clear_occupancy(Operator):
    bl_idname = "twfc.clear_occupancy"
    bl_label = "Clear"
    bl_description = "Hand every vertex back to the generator"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return occupancy_store.grid_object(settings(context)) is not None

    def execute(self, context):
        cfg = settings(context)
        obj = occupancy_store.grid_object(cfg)
        mesh = obj.data
        painted = occupancy_store.count_painted(occupancy_store.read_heights(mesh))
        occupancy_store.write_heights(mesh, [occupancy_store.AUTO] * len(mesh.vertices))
        remove_preview()
        self.report({"INFO"}, "%d vertices handed back" % painted)
        return {"FINISHED"}


CLASSES = (
    TWFC_OT_paint_selected,
    TWFC_OT_edit_grid,
    TWFC_OT_bake_occupancy,
    TWFC_OT_clear_occupancy,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
