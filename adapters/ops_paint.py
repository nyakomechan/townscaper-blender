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

There are two ways in and one way through.  The edit-mode operator hands the
vertex picking to Blender: box, circle and lasso select are a better tool than
anything written here, and going through the selection means undo, repeat and
the F9 adjust panel all arrive for free.  The modal brush is for the other half
of the job -- laying out a shape by dragging over it -- and does nothing more
than turn a mouse position into a vertex index.  Both then call
:func:`~adapters.occupancy_store.apply`, so what a click *means* is defined
once.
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


def vertex_under_cursor(grid, region, rv3d, coord):
    """The grid vertex nearest to what the mouse is over, or ``None``.

    Split out of the modal operator because it is the only part of the brush
    that can be wrong without being obvious, and this way it can be checked
    against vertices projected back to the screen.
    """
    from bpy_extras import view3d_utils

    if region is None or rv3d is None:
        return None
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)

    inverse = grid.matrix_world.inverted()
    hit, location, _, index = grid.ray_cast(inverse @ origin, inverse.to_3x3() @ direction)
    mesh = grid.data
    if not hit or index < 0 or index >= len(mesh.polygons):
        return None
    # A cell belongs to whichever of its four corners the hit lands nearest,
    # which is exactly the quarter of that cell the corner would fill.
    return min(
        mesh.polygons[index].vertices,
        key=lambda v: (mesh.vertices[v].co - location).length_squared,
    )


#: Digits that set the brush height outright.
DIGITS = {
    "ZERO": 0, "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4,
    "FIVE": 5, "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9,
}
TALLER = {"EQUAL", "NUMPAD_PLUS", "UP_ARROW"}
SHORTER = {"MINUS", "NUMPAD_MINUS", "DOWN_ARROW"}
#: The wheel only reaches the brush with Ctrl down.  Taking it outright would
#: cost the viewport its zoom, which is not a trade any brush should make.
WHEEL = {"WHEELUPMOUSE": 1, "WHEELDOWNMOUSE": -1}


class TWFC_OT_paint_occupancy(Operator):
    bl_idname = "twfc.paint_occupancy"
    bl_label = "Paint"
    bl_description = "Drag over the grid to place buildings; Esc or right-click to stop"
    # No UNDO: a session covers many strokes, and collapsing them into one
    # undo step would make a long paint impossible to walk back through.  Each
    # stroke pushes its own instead.
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT" or context.area is None or context.area.type != "VIEW_3D":
            return False
        return occupancy_store.grid_object(settings(context)) is not None

    def invoke(self, context, event):
        cfg = self._cfg = settings(context)
        self._grid = occupancy_store.grid_object(cfg)
        if occupancy_store.is_stale(self._grid, cfg):
            # Every stroke would be thrown away by the next Generate Grid, so
            # starting at all is worse than refusing.
            self.report({"ERROR"}, "The grid is older than these settings. Generate Grid first")
            return {"CANCELLED"}

        mesh = self._grid.data
        self._heights = occupancy_store.read_heights(mesh)
        if self._heights is None:
            self.report({"ERROR"}, "This grid has no occupancy field. Generate Grid first")
            return {"CANCELLED"}
        self._buildable = occupancy_store.read_buildable(mesh)
        self._levels = cfg.levels
        self._height = min(cfg.paint_height, cfg.levels)
        self._mode = None
        self._touched = set()
        self._changed = 0
        self._dirty = False

        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("PAINT_BRUSH")
        self._show(context)
        return {"RUNNING_MODAL"}

    # -- the loop -----------------------------------------------------------

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._end(context)

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                # Ctrl empties and Shift returns the vertex to the generator,
                # decided once at press so a stroke keeps its meaning even if
                # the key is let go halfway across.
                self._mode = "AUTO" if event.shift else ("CLEAR" if event.ctrl else "SET")
                self._touched = set()
                self._paint(context, event)
            elif event.value == "RELEASE" and self._mode is not None:
                self._mode = None
                self._push()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE" and self._mode is not None:
            self._paint(context, event)
            return {"RUNNING_MODAL"}

        if event.value == "PRESS":
            step = WHEEL.get(event.type, 0) if event.ctrl else 0
            if event.type in DIGITS:
                self._height = min(DIGITS[event.type], self._levels)
            elif event.type in TALLER:
                step = 1
            elif event.type in SHORTER:
                step = -1
            elif not step:
                return {"PASS_THROUGH"}
            if step:
                self._height = max(0, min(self._levels, self._height + step))
            self._show(context)
            return {"RUNNING_MODAL"}

        # Everything else -- orbit, zoom, pan -- belongs to the viewport.
        return {"PASS_THROUGH"}

    def _paint(self, context, event):
        vertex = vertex_under_cursor(
            self._grid,
            context.region,
            context.region_data,
            (event.mouse_region_x, event.mouse_region_y),
        )
        if vertex is None or vertex in self._touched:
            # Once per vertex per stroke, so dragging back over your own line
            # does not stack storeys up under the cursor.
            return
        self._touched.add(vertex)
        moved = occupancy_store.apply(
            self._heights, self._buildable, [vertex], self._mode, self._height, self._levels
        )
        if not moved:
            return
        self._changed += moved
        self._dirty = True
        occupancy_store.write_heights(self._grid.data, self._heights)
        refresh_preview(context, self._cfg, self._heights)

    def _push(self):
        """One undo step per stroke, and none for a stroke that drew nothing."""
        if self._dirty:
            self._dirty = False
            bpy.ops.ed.undo_push(message="Paint Occupancy")

    # -- chrome --------------------------------------------------------------

    def _show(self, context):
        context.workspace.status_text_set(
            "Paint: %d storeys  |  digits, +/- or Ctrl+wheel  |  Ctrl empty  |  "
            "Shift auto  |  Esc to stop" % self._height
        )

    def _end(self, context):
        context.workspace.status_text_set(None)
        context.window.cursor_modal_restore()
        self._cfg.paint_height = self._height
        refresh_preview(context, self._cfg, self._heights)
        self._push()
        self.report({"INFO"}, "%d vertices changed" % self._changed)
        return {"FINISHED"}

    def cancel(self, context):
        context.workspace.status_text_set(None)
        context.window.cursor_modal_restore()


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
        if field.num_vertices != len(mesh.vertices):
            self.report({"ERROR"}, "The grid object does not match these settings")
            return {"CANCELLED"}

        buildable = occupancy_store.read_buildable(mesh)
        heights = [
            field.height(vertex)
            if buildable is None or buildable[vertex]
            else occupancy_store.AUTO
            for vertex in range(field.num_vertices)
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
    TWFC_OT_paint_occupancy,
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
