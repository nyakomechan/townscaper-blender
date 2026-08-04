"""Sidebar panels in the 3D view."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from .props import settings

CATEGORY = "Townscaper WFC"


class _Base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


class TWFC_PT_grid(_Base, Panel):
    bl_idname = "TWFC_PT_grid"
    bl_label = "Grid"

    def draw(self, context):
        cfg = settings(context)
        layout = self.layout
        layout.prop(cfg, "grid_method", expand=True)

        row = layout.row(align=True)
        row.prop(cfg, "seed")
        row.operator("twfc.randomize_seed", text="", icon="FILE_REFRESH").target = "GRID"

        column = layout.column(align=True)
        column.prop(cfg, "rings")
        column.prop(cfg, "edge")
        if cfg.grid_method == "TRIPAIR":
            column.prop(cfg, "coast", slider=True)
        else:
            column.prop(cfg, "density_shape")
        column.prop(cfg, "irregularity", slider=True)
        column.prop(cfg, "uniformity", slider=True)
        column.prop(cfg, "plot_variety", slider=True)

        layout.operator("twfc.generate_grid", icon="MESH_GRID")


class TWFC_PT_grid_relax(_Base, Panel):
    bl_idname = "TWFC_PT_grid_relax"
    bl_parent_id = "TWFC_PT_grid"
    bl_label = "Relaxation"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        cfg = settings(context)
        column = self.layout.column(align=True)
        # Triangle pairing starts from a lattice that is already fold-free, so
        # it skips Tutte entirely and the step count would be a lie.
        tutte = column.row()
        tutte.enabled = cfg.grid_method == "FRONT"
        tutte.prop(cfg, "relax_tutte")
        column.prop(cfg, "relax_square")


class TWFC_PT_tileset(_Base, Panel):
    bl_idname = "TWFC_PT_tileset"
    bl_label = "Tileset"

    def draw(self, context):
        cfg = settings(context)
        layout = self.layout
        layout.prop(cfg, "tileset_source", expand=True)

        if cfg.tileset_source == "BUILTIN":
            column = layout.column(align=True)
            column.prop(cfg, "window_share", slider=True)
            column.label(text="Shape comes from the occupancy field", icon="INFO")
        else:
            layout.prop(cfg, "tile_collection")
            row = layout.row(align=True)
            row.operator("twfc.scan_tileset", icon="VIEWZOOM")
            row.operator("twfc.add_tile_cube", text="", icon="MESH_CUBE")

        layout.separator()
        layout.prop(cfg, "tileset_path", text="")
        row = layout.row(align=True)
        row.operator("twfc.export_tileset", icon="EXPORT")
        row.operator("twfc.import_tileset", icon="IMPORT")


class TWFC_PT_tile_object(_Base, Panel):
    bl_idname = "TWFC_PT_tile_object"
    bl_parent_id = "TWFC_PT_tileset"
    bl_label = "Active Tile"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def draw(self, context):
        tile = context.active_object.twfc_tile
        layout = self.layout
        layout.label(text=context.active_object.name, icon="MESH_DATA")

        column = layout.column(align=True)
        column.prop(tile, "corner_states")
        column.prop(tile, "level")
        if not tile.corner_states.strip():
            # Naming a mesh "wall_RAAA" is enough; say so rather than making
            # people fill the field in twice.
            column.label(text="Blank: read from the object name", icon="INFO")

        layout.separator()
        column = layout.column(align=True)
        column.prop(tile, "weight")
        column.prop(tile, "rotations")
        column.prop(tile, "tags")
        column.prop(tile, "exclude")

        layout.separator()
        layout.prop(tile, "override_sockets")
        overrides = layout.column(align=True)
        overrides.enabled = tile.override_sockets
        overrides.prop(tile, "sides")
        overrides.prop(tile, "up")
        overrides.prop(tile, "down")
        if tile.override_sockets:
            # Geometry tells you two tiles weld, never that they should meet.
            overrides.label(text="Blank fields keep the scanned socket", icon="INFO")


class TWFC_PT_town(_Base, Panel):
    bl_idname = "TWFC_PT_town"
    bl_label = "Town"

    def draw(self, context):
        cfg = settings(context)
        layout = self.layout

        row = layout.row(align=True)
        row.prop(cfg, "town_seed")
        row.operator("twfc.randomize_seed", text="", icon="FILE_REFRESH").target = "TOWN"

        column = layout.column(align=True)
        column.prop(cfg, "levels")
        column.prop(cfg, "level_height")

        if cfg.tileset_source == "BUILTIN":
            box = layout.box()
            box.label(text="Occupancy", icon="VERTEXSEL")
            column = box.column(align=True)
            column.prop(cfg, "build_density", slider=True)
            column.prop(cfg, "mean_height")
            column.prop(cfg, "height_variation", slider=True)
            column.prop(cfg, "height_smoothing")

        layout.prop(cfg, "attempts")
        layout.operator("twfc.generate_town", icon="HOME")


class TWFC_PT_output(_Base, Panel):
    bl_idname = "TWFC_PT_output"
    bl_label = "Output"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        cfg = settings(context)
        column = self.layout.column(align=True)
        column.prop(cfg, "grid_name")
        column.prop(cfg, "town_name")
        column.separator()
        column.prop(cfg, "shade_smooth")
        column.prop(cfg, "use_modal")

        if cfg.last_report:
            box = self.layout.box()
            box.label(text=cfg.last_report, icon="INFO")


CLASSES = (
    TWFC_PT_grid,
    TWFC_PT_grid_relax,
    TWFC_PT_tileset,
    TWFC_PT_tile_object,
    TWFC_PT_town,
    TWFC_PT_output,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
