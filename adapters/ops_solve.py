"""Operators that solve a town and build its mesh.

Both the blocking and the modal path drive the *same* ``Solver.run()``
generator, a chunk at a time.  That is why the solver was written as a
generator in the first place: retrofitting a modal operator onto a blocking
solver means duplicating the loop.

The blocking path is the default because the whole pipeline lands around a
second at typical settings, where a progress cursor is the idiomatic answer
and a modal operator is ceremony.  The modal path is there for large lattices
and for anyone who wants ESC to work.
"""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core import builtin_tiles
from ..core.deform import assemble
from ..core.frontgrow import GrowthError
from ..core.wfc import SolveFailure, Solver
from . import build, occupancy_store, ops_paint, pipeline, socket_scan
from .props import settings


def _resolve_tileset(context, cfg):
    """Built-in tiles, or a scan of the user's collection."""
    if cfg.tileset_source == "COLLECTION":
        if cfg.tile_collection is None:
            raise socket_scan.ScanError("no tile collection selected")
        from ..core.builtin_tiles import GROUND, RIM, SKY

        tileset = socket_scan.scan_collection(
            context, cfg.tile_collection, ground=GROUND, sky=SKY, rim=RIM
        )
        materials = socket_scan.collection_materials(cfg.tile_collection)
        return tileset, materials

    tileset = pipeline.builtin_tileset(cfg)
    materials = [
        build.ensure_material(name, color) for name, color in pipeline.MATERIAL_COLORS
    ]
    return tileset, materials


def _prepare(context, cfg):
    """Grow the grid, build the lattice, and set up a solver."""
    mesh, stats = pipeline.build_grid(cfg)
    lattice = pipeline.build_lattice(mesh, cfg)
    tileset, materials = _resolve_tileset(context, cfg)

    # The occupancy field is the town's design: which vertex columns are inside
    # a building.  It applies to any tileset whose tiles declare corner states,
    # which the built-in one always does and a scanned collection does when its
    # objects are named or tagged for it.  A collection that declares none is an
    # ordinary WFC tileset with its own vocabulary, and is left to the solver.
    #
    # The grid is regrown from the settings on every solve, so a field somebody
    # painted onto the grid object is only meaningful while those settings are
    # unchanged.  ``painted_columns`` raises rather than guess when they are
    # not, and the callers below turn that into an operator error.
    field = None
    painted = None
    if builtin_tiles.is_occupancy_keyed(tileset):
        painted = occupancy_store.painted_columns(cfg)
        field = pipeline.build_occupancy(lattice, cfg, painted)
    domains = pipeline.initial_domains(lattice, tileset, cfg, field)
    if field is not None:
        stats = dict(
            stats,
            painted=occupancy_store.count_painted(painted),
            painted_only=bool(getattr(cfg, "painted_only", False)),
            **field.stats(),
        )
    solver = Solver(
        lattice,
        tileset,
        seed=cfg.town_seed,
        initial=domains,
        attempts=cfg.attempts,
    )
    return solver, lattice, tileset, materials, stats


def _finish(context, cfg, solver, lattice, tileset, materials, stats) -> str:
    arrays = assemble(lattice, tileset, solver.result)
    datablock = build.build_mesh(cfg.town_name, arrays, materials)
    obj = build.replace_object(context, cfg.town_name, datablock, cfg.shade_smooth)
    build.select_only(context, obj)
    # The painted massing and the town it produced occupy the same space, so
    # only one of them can usefully be on screen.  Painting again brings it back.
    ops_paint.hide_preview(context)

    report = "%s; town %d faces" % (pipeline.describe_grid(stats), arrays.num_faces)
    if stats.get("painted_only"):
        # A bare town is a legitimate thing to ask for, but it looks exactly
        # like a bug, so the report says which one this is.
        report += ", from %d painted vertices only" % stats.get("painted", 0)
        if not stats.get("painted"):
            report += " -- nothing is painted"
    elif stats.get("painted"):
        report += ", %d painted" % stats["painted"]
    if solver.attempt_used:
        report += " (after %d restarts)" % solver.attempt_used
    cfg.last_report = report
    return report


class TWFC_OT_generate_town(Operator):
    bl_idname = "twfc.generate_town"
    bl_label = "Generate Town"
    bl_description = "Grow the grid, solve the town and build its mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cfg = settings(context)
        if cfg.use_modal:
            return bpy.ops.twfc.generate_town_modal("INVOKE_DEFAULT")

        wm = context.window_manager
        try:
            solver, lattice, tileset, materials, stats = _prepare(context, cfg)
        except (GrowthError, socket_scan.ScanError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        wm.progress_begin(0, 100)
        try:
            for progress in solver.run():
                wm.progress_update(int(progress.fraction * 100))
        except SolveFailure as exc:
            wm.progress_end()
            self.report({"ERROR"}, "%s -- see the system console for details" % exc)
            print("[Townscaper WFC] solve failed:\n%s" % exc.report)
            return {"CANCELLED"}
        finally:
            wm.progress_end()

        self.report({"INFO"}, _finish(context, cfg, solver, lattice, tileset, materials, stats))
        return {"FINISHED"}


class TWFC_OT_generate_town_modal(Operator):
    bl_idname = "twfc.generate_town_modal"
    bl_label = "Generate Town (Background)"
    bl_description = "Solve a slice per timer tick; press ESC to cancel"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None

    def invoke(self, context, event):
        cfg = settings(context)
        try:
            state = _prepare(context, cfg)
        except (GrowthError, socket_scan.ScanError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self._solver, self._lattice, self._tileset, self._materials, self._stats = state
        self._steps = self._solver.run()
        self._cfg = cfg

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        context.workspace.status_text_set("Townscaper WFC: solving, ESC to cancel")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.report({"INFO"}, "Cancelled")
            return self._end(context, {"CANCELLED"})

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        try:
            progress = next(self._steps)
        except StopIteration:
            report = _finish(
                context,
                self._cfg,
                self._solver,
                self._lattice,
                self._tileset,
                self._materials,
                self._stats,
            )
            self.report({"INFO"}, report)
            return self._end(context, {"FINISHED"})
        except SolveFailure as exc:
            self.report({"ERROR"}, "%s -- see the system console for details" % exc)
            print("[Townscaper WFC] solve failed:\n%s" % exc.report)
            return self._end(context, {"CANCELLED"})

        context.workspace.status_text_set(
            "Townscaper WFC: %d%%  (ESC to cancel)" % int(progress.fraction * 100)
        )
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._end(context, {"CANCELLED"})

    def _end(self, context, status):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        context.workspace.status_text_set(None)
        return status


CLASSES = (TWFC_OT_generate_town, TWFC_OT_generate_town_modal)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
