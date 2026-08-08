"""Operator that grows and relaxes the base grid.

Grid generation and relaxation together land well under a second at the sizes
the UI allows, so this stays a plain blocking ``execute`` wrapped in the
window manager's progress cursor.  The town solve is the one that gets a modal
path, in :mod:`.ops_solve`.
"""

# NOTE: deliberately no ``from __future__ import annotations`` here.  Blender
# declares properties as class annotations and reads them back from
# ``__annotations__`` at registration; under PEP 563 every one of them would be
# the *string* "IntProperty(...)" instead of the property object, and
# register_class silently skips anything that is not a property.  The add-on
# would install cleanly and come up with an entirely empty panel.
import bpy
from bpy.types import Operator

from ..core.deform import grid_mesh_arrays
from ..core.frontgrow import GrowthError
from ..core.lattice import CellLattice
from . import build, occupancy_store, ops_paint, pipeline
from .props import settings


class TWFC_OT_generate_grid(Operator):
    bl_idname = "twfc.generate_grid"
    bl_label = "Generate Grid"
    bl_description = "Grow an irregular quad grid by advancing front and relax it"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cfg = settings(context)
        wm = context.window_manager
        wm.progress_begin(0, 2)
        try:
            mesh, stats = pipeline.build_grid(cfg)
        except GrowthError as exc:
            wm.progress_end()
            self.report({"ERROR"}, "Grid generation failed: %s" % exc)
            return {"CANCELLED"}
        wm.progress_update(1)

        lattice = CellLattice(mesh, levels=1, level_height=cfg.level_height)
        arrays = grid_mesh_arrays(lattice)

        # Read any painted field off the outgoing grid *first*: replace_object
        # frees the datablock it lives on.  Same settings means an identical
        # grid, so the field still describes it vertex for vertex; different
        # settings and it is meaningless and goes.
        previous = occupancy_store.grid_object(cfg)
        carry = (
            occupancy_store.read_columns(previous.data)
            if previous is not None and not occupancy_store.is_stale(previous, cfg)
            else None
        )

        datablock = build.build_mesh(cfg.grid_name, arrays)
        occupancy_store.init_grid(datablock, mesh, carry)
        obj = build.replace_object(context, cfg.grid_name, datablock)
        obj[occupancy_store.GRID_KEY] = occupancy_store.grid_key(cfg)
        build.select_only(context, obj)
        ops_paint.refresh_preview(context, cfg)
        wm.progress_end()

        report = pipeline.describe_grid(stats)
        kept = occupancy_store.count_painted(carry)
        if kept:
            report += ", %d painted kept" % kept
        cfg.last_report = report
        if stats["inverted"]:
            # Should be impossible: Tutte guarantees a fold-free embedding and
            # the square pass has a flip guard.  Say so loudly if it happens.
            self.report(
                {"WARNING"},
                "%s, but %d cells are inverted" % (report, stats["inverted"]),
            )
        else:
            self.report({"INFO"}, report)
        return {"FINISHED"}


class TWFC_OT_randomize_seed(Operator):
    bl_idname = "twfc.randomize_seed"
    bl_label = "Randomize"
    bl_description = "Pick a new seed"
    bl_options = {"REGISTER", "UNDO"}

    target: bpy.props.EnumProperty(
        items=[("GRID", "Grid", ""), ("TOWN", "Town", "")],
        default="GRID",
        options={"HIDDEN"},
    )

    def execute(self, context):
        import random

        cfg = settings(context)
        value = random.randint(0, 2**31 - 1)
        if self.target == "GRID":
            cfg.seed = value
        else:
            cfg.town_seed = value
        return {"FINISHED"}


CLASSES = (TWFC_OT_generate_grid, TWFC_OT_randomize_seed)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
