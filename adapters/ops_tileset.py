"""Operators for inspecting and exchanging tilesets."""

from __future__ import annotations

import json
import os

import bpy
from bpy.types import Operator

from ..core.tileset import Tileset
from . import pipeline, socket_scan
from .props import settings


class TWFC_OT_scan_tileset(Operator):
    bl_idname = "twfc.scan_tileset"
    bl_label = "Scan Sockets"
    bl_description = "Derive sockets from the tile collection and report what was found"
    bl_options = {"REGISTER"}

    def execute(self, context):
        cfg = settings(context)
        if cfg.tile_collection is None:
            self.report({"ERROR"}, "No tile collection selected")
            return {"CANCELLED"}

        from ..core.builtin_tiles import GROUND, RIM, SKY

        try:
            tileset = socket_scan.scan_collection(
                context, cfg.tile_collection, ground=GROUND, sky=SKY, rim=RIM
            )
        except socket_scan.ScanError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        problems = tileset.validate()
        summary = socket_scan.describe(tileset)
        cfg.last_report = summary

        print("[Townscaper WFC] scanned %s" % cfg.tile_collection.name)
        for tile in tileset.tiles:
            print(
                "  %-24s sides=%s up=%s down=%s w=%.3g"
                % (
                    tile.name,
                    ",".join(str(s) for s in tile.sides),
                    tile.up,
                    tile.down,
                    tile.weight,
                )
            )
        for problem in problems:
            print("  ! %s" % problem)

        if problems:
            # A tileset that cannot be satisfied is an authoring bug, so say so
            # now rather than letting the solver grind through restarts.
            self.report(
                {"WARNING"},
                "%s -- see the system console for the dead ends" % summary,
            )
        else:
            self.report({"INFO"}, summary)
        return {"FINISHED"}


class TWFC_OT_export_tileset(Operator):
    bl_idname = "twfc.export_tileset"
    bl_label = "Export JSON"
    bl_description = "Write the current tileset, sockets and all, to a JSON file"
    bl_options = {"REGISTER"}

    def execute(self, context):
        cfg = settings(context)
        path = bpy.path.abspath(cfg.tileset_path)
        if not path:
            self.report({"ERROR"}, "No tileset file path set")
            return {"CANCELLED"}

        try:
            if cfg.tileset_source == "COLLECTION":
                if cfg.tile_collection is None:
                    raise socket_scan.ScanError("No tile collection selected")
                from ..core.builtin_tiles import GROUND, RIM, SKY

                tileset = socket_scan.scan_collection(
                    context, cfg.tile_collection, ground=GROUND, sky=SKY, rim=RIM
                )
            else:
                tileset = pipeline.builtin_tileset(cfg)
        except socket_scan.ScanError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        directory = os.path.dirname(path)
        if directory and not os.path.isdir(directory):
            self.report({"ERROR"}, "Directory does not exist: %s" % directory)
            return {"CANCELLED"}

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(tileset.to_dict(), handle, indent=1)
        self.report({"INFO"}, "Wrote %s" % path)
        return {"FINISHED"}


class TWFC_OT_import_tileset(Operator):
    bl_idname = "twfc.import_tileset"
    bl_label = "Import JSON"
    bl_description = "Load a tileset from JSON and report what it contains"
    bl_options = {"REGISTER"}

    def execute(self, context):
        cfg = settings(context)
        path = bpy.path.abspath(cfg.tileset_path)
        if not os.path.isfile(path):
            self.report({"ERROR"}, "No such file: %s" % path)
            return {"CANCELLED"}

        try:
            with open(path, encoding="utf-8") as handle:
                tileset = Tileset.from_dict(json.load(handle))
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, "Could not read tileset: %s" % exc)
            return {"CANCELLED"}

        summary = socket_scan.describe(tileset)
        cfg.last_report = summary
        self.report({"INFO"}, "Loaded %s: %s" % (os.path.basename(path), summary))
        return {"FINISHED"}


class TWFC_OT_add_tile_cube(Operator):
    bl_idname = "twfc.add_tile_cube"
    bl_label = "Add Tile Guide"
    bl_description = "Add a wireframe unit cube to model tiles inside"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        mesh = bpy.data.meshes.new("TWFC Tile Guide")
        corners = [
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        mesh.from_pydata(corners, edges, [])
        mesh.update()

        obj = bpy.data.objects.new("TWFC Tile Guide", mesh)
        obj.display_type = "WIRE"
        obj.hide_render = True
        context.scene.collection.objects.link(obj)
        self.report({"INFO"}, "Model tiles inside this cube")
        return {"FINISHED"}


CLASSES = (
    TWFC_OT_scan_tileset,
    TWFC_OT_export_tileset,
    TWFC_OT_import_tileset,
    TWFC_OT_add_tile_cube,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
