"""Build a tileset from objects modelled in a Blender collection.

Each object is read in its own local space and must live inside the unit cube
from (0,0,0) to (1,1,1).  Sockets are derived from the cross-section on each
cube face by :mod:`core.profile`.

Derived sockets are recomputed on every scan and never cached on the object.
A stale hash left behind after someone nudges a vertex is a silent bug that is
miserable to track down, and recomputing costs milliseconds.  What *is*
persisted is the authored data: weights, allowed rotations, tags, and manual
socket overrides.

That override channel matters more than it looks.  Profile hashing tells you
two tiles weld; it says nothing about whether they *should* meet.  "No roof
directly under a wall" is a semantic rule with no geometric signature, and
tileset authoring time goes mostly into rules like it.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import bpy

from ..core.profile import SocketRegistry, out_of_bounds, scan_tile
from ..core.sockets import AIR_H, AIR_V, HSocket, VSocket, parse_h, parse_v
from ..core.tileset import ALL_ROTATIONS, Tile, TileMesh, Tileset
from . import build

ROTATION_SETS = {
    "ALL": ALL_ROTATIONS,
    "NONE": (0,),
    "HALF": (0, 2),
}


class ScanError(RuntimeError):
    """The collection cannot be turned into a tileset."""


def _tile_settings(obj: bpy.types.Object):
    return getattr(obj, "twfc_tile", None)


def _parse_overrides(
    settings,
) -> Tuple[Optional[List[HSocket]], Optional[VSocket], Optional[VSocket]]:
    sides = None
    if settings.sides.strip():
        parts = [p.strip() for p in settings.sides.split(",") if p.strip()]
        if len(parts) != 4:
            raise ScanError("side override needs 4 comma separated sockets, got %d" % len(parts))
        sides = [parse_h(p) for p in parts]
    up = parse_v(settings.up.strip()) if settings.up.strip() else None
    down = parse_v(settings.down.strip()) if settings.down.strip() else None
    return sides, up, down


def scan_collection(
    context,
    collection: bpy.types.Collection,
    ground: VSocket = AIR_V,
    sky: VSocket = AIR_V,
    rim: HSocket = AIR_H,
    include_air: bool = True,
) -> Tileset:
    """Read every mesh object in ``collection`` into a :class:`Tileset`."""
    objects = list(build.iter_mesh_objects(collection))
    if not objects:
        raise ScanError("collection %r has no mesh objects" % collection.name)

    registry = SocketRegistry()
    tiles: List[Tile] = []

    if include_air:
        from ..core.tileset import air_tile

        tiles.append(air_tile())

    # Sorted by name so socket ids come out the same on every scan; the
    # registry hands them out in first-seen order.
    for obj in sorted(objects, key=lambda o: o.name):
        settings = _tile_settings(obj)
        if settings is not None and settings.exclude:
            continue

        verts, faces, materials = build.evaluated_mesh(context, obj)
        if not faces:
            continue

        stray = out_of_bounds(verts)
        if stray is not None:
            raise ScanError(
                "tile %r has geometry outside the unit cube at (%.3f, %.3f, %.3f); "
                "it would poke into the neighbouring cell" % ((obj.name,) + stray)
            )

        sides, up, down = scan_tile(verts, faces, registry)

        weight = 1.0
        rotations = ALL_ROTATIONS
        tags = frozenset()
        if settings is not None:
            weight = max(1e-3, settings.weight)
            rotations = ROTATION_SETS.get(settings.rotations, ALL_ROTATIONS)
            tags = frozenset(t.strip() for t in settings.tags.split(",") if t.strip())
            if settings.override_sockets:
                over_sides, over_up, over_down = _parse_overrides(settings)
                if over_sides is not None:
                    sides = over_sides
                if over_up is not None:
                    up = over_up
                if over_down is not None:
                    down = over_down

        tiles.append(
            Tile(
                name=obj.name,
                sides=tuple(sides),
                up=up,
                down=down,
                weight=weight,
                mesh=TileMesh(
                    verts=tuple(tuple(v) for v in verts),
                    faces=tuple(tuple(f) for f in faces),
                    materials=tuple(materials),
                ),
                rotations=rotations,
                tags=tags,
            )
        )

    if len(tiles) <= (1 if include_air else 0):
        raise ScanError("collection %r produced no usable tiles" % collection.name)

    return Tileset(tiles, ground=ground, sky=sky, rim=rim)


def collection_materials(collection: bpy.types.Collection) -> List[bpy.types.Material]:
    """Material slots gathered across the collection, in a stable order.

    Tile meshes carry per-face material *indices* into their own object's
    slots, so the merged town needs one slot list those indices still address.
    """
    seen: List[bpy.types.Material] = []
    for obj in sorted(build.iter_mesh_objects(collection), key=lambda o: o.name):
        for slot in obj.material_slots:
            if slot.material is not None and slot.material not in seen:
                seen.append(slot.material)
    return seen


def describe(tileset: Tileset) -> str:
    problems = tileset.validate()
    text = "%d tiles, %d modules" % (len(tileset.tiles), tileset.num_modules)
    if problems:
        text += "; %d dead ends" % len(problems)
    return text
