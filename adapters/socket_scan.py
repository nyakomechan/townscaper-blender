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

from ..core.builtin_tiles import is_occupancy_keyed, key_tag, missing_shapes
from ..core.occupancy import (
    CORNER_AIR,
    CORNER_BODY,
    find_states,
    format_states,
    pack_key,
    parse_states,
    sockets_for_states,
    solid_mask,
)
from ..core.profile import SocketRegistry, out_of_bounds, scan_tile
from ..core.sockets import AIR_H, AIR_V, HSocket, VSocket, parse_h, parse_v
from ..core.tileset import ALL_ROTATIONS, Tile, TileMesh, Tileset
from . import build

ROTATION_SETS = {
    "ALL": ALL_ROTATIONS,
    "NONE": (0,),
    "HALF": (0, 2),
}

#: Which levels a tile is emitted for, as ``is_ground`` flags.  ``BOTH`` is the
#: default because the two differ only in what they meet below: unless a tile
#: carries its own foundation there is nothing to model twice, and that halves
#: the number of objects a collection needs.
LEVEL_SETS = {
    "BOTH": (False, True),
    "UPPER": (False,),
    "GROUND": (True,),
}


class ScanError(RuntimeError):
    """The collection cannot be turned into a tileset."""


def _tile_settings(obj: bpy.types.Object):
    return getattr(obj, "twfc_tile", None)


def corner_states_of(obj: bpy.types.Object, settings) -> Optional[Tuple[int, ...]]:
    """The corner states this tile is built around, or ``None``.

    Declared explicitly if the field is filled in; otherwise read out of the
    object's name, so naming a mesh ``wall_RAAA`` is enough and nobody has to
    type twenty-odd strings twice.
    """
    if settings is not None and settings.corner_states.strip():
        try:
            return parse_states(settings.corner_states)
        except ValueError as exc:
            raise ScanError("tile %r: %s" % (obj.name, exc)) from exc
    return find_states(obj.name)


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


def _apply_overrides(settings, sides, up, down):
    """Manual sockets win over anything derived, states or geometry alike."""
    over_sides, over_up, over_down = _parse_overrides(settings)
    return (
        over_sides if over_sides is not None else sides,
        over_up if over_up is not None else up,
        over_down if over_down is not None else down,
    )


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

        weight = 1.0
        rotations = ALL_ROTATIONS
        tags = set()
        if settings is not None:
            weight = max(1e-3, settings.weight)
            rotations = ROTATION_SETS.get(settings.rotations, ALL_ROTATIONS)
            tags = {t.strip() for t in settings.tags.split(",") if t.strip()}

        mesh = TileMesh(
            verts=tuple(tuple(v) for v in verts),
            faces=tuple(tuple(f) for f in faces),
            materials=tuple(materials),
        )
        states = corner_states_of(obj, settings)

        if states is None:
            sides, up, down = scan_tile(verts, faces, registry)
            if settings is not None and settings.override_sockets:
                sides, up, down = _apply_overrides(settings, sides, up, down)
            tiles.append(
                Tile(
                    name=obj.name,
                    sides=tuple(sides),
                    up=up,
                    down=down,
                    weight=weight,
                    mesh=mesh,
                    rotations=rotations,
                    tags=frozenset(tags),
                )
            )
            continue

        # Declared corner states replace the scan outright.  Hashing the
        # geometry would give sockets that are self-consistent but speak a
        # private vocabulary, and the whole point of declaring states is to
        # join the one the occupancy field already uses.
        #
        # The tile is kept exactly as modelled, states and mesh together, and
        # the tileset expands it over its rotations -- so one mesh covers up to
        # four of the 256 orientations.  The tag records the states as modelled,
        # which is what lets a module's own states be read back as "the tag,
        # turned by the module's rotation".
        levels = LEVEL_SETS.get(getattr(settings, "level", "BOTH") if settings else "BOTH")
        for at_ground in levels:
            sides, up, down = sockets_for_states(states, ground=at_ground)
            if settings is not None and settings.override_sockets:
                sides, up, down = _apply_overrides(settings, sides, up, down)
            entry = set(tags)
            entry.add(key_tag(pack_key(states)))
            entry.add("ground" if at_ground else "body")
            if solid_mask(states) == 0:
                entry.add("air")
            tiles.append(
                Tile(
                    name="%s%s" % (obj.name, ".ground" if at_ground else ""),
                    sides=tuple(sides),
                    up=up,
                    down=down,
                    weight=weight,
                    mesh=mesh,
                    rotations=rotations,
                    tags=frozenset(entry),
                )
            )

    if len(tiles) <= (1 if include_air else 0):
        raise ScanError("collection %r produced no usable tiles" % collection.name)

    tiles = _complete_empty_classes(tiles)
    return Tileset(tiles, ground=ground, sky=sky, rim=rim)


#: The two corner-state classes with no geometry: nothing there at all, and the
#: inside of a building where every corner carries on upward.
EMPTY_CLASSES = ((CORNER_AIR,) * 4, (CORNER_BODY,) * 4)


def _complete_empty_classes(tiles: List[Tile]) -> List[Tile]:
    """Supply the corner-state classes that cannot be modelled.

    Two of the 70 shapes draw nothing -- open air, and a cell deep inside a
    building -- so there is no object anyone could put in the collection to
    stand for them.  The solver still needs them: without the empty one a
    column can never stop, and without the solid one a wide building has a hole
    in the middle of every storey.  They are only added where the author has
    not supplied their own.
    """
    keyed = [t for t in tiles if any(tag.startswith("key") for tag in t.tags)]
    if not keyed:
        return tiles

    have = {
        (next(int(tag[3:]) for tag in t.tags if tag.startswith("key")), "ground" in t.tags)
        for t in keyed
    }
    # A collection in corner-state mode supersedes the generic air tile, whose
    # sockets happen to match but which carries no key for the field to find.
    out = [t for t in tiles if t.name != "air" or any(tag.startswith("key") for tag in t.tags)]
    for states in EMPTY_CLASSES:
        for at_ground in (False, True):
            if (pack_key(states), at_ground) in have:
                continue
            sides, up, down = sockets_for_states(states, ground=at_ground)
            tags = {key_tag(pack_key(states)), "ground" if at_ground else "body"}
            if solid_mask(states) == 0:
                tags.add("air")
            out.append(
                Tile(
                    name="%s%s" % (format_states(states), "g" if at_ground else ""),
                    sides=sides,
                    up=up,
                    down=down,
                    weight=1.0,
                    mesh=TileMesh(),
                    rotations=(0,),
                    tags=frozenset(tags),
                )
            )
    return out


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
    if is_occupancy_keyed(tileset):
        gaps = missing_shapes(tileset)
        text += "; occupancy mode"
        if gaps:
            names = ", ".join(
                "%s%s" % (shape, " (ground)" if ground else "") for shape, ground in gaps[:4]
            )
            text += ", %d shapes still to model: %s%s" % (
                len(gaps),
                names,
                ", ..." if len(gaps) > 4 else "",
            )
        else:
            text += ", all 70 shapes covered"
    return text
