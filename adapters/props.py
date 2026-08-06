"""Scene and object settings.

Two storage styles, used for different things:

* Registered ``PropertyGroup`` for anything a human authors -- typed UI,
  validation and undo integration come free.
* Plain ID properties for derived values, which survive the add-on being
  disabled and can be poked at from the console.

Derived socket hashes are deliberately *not* persisted anywhere.  Recomputing
them at bake time costs milliseconds, whereas a stale cached hash after someone
nudges a vertex is a silent and extremely annoying class of bug.
"""

# NOTE: deliberately no ``from __future__ import annotations`` here.  Blender
# declares properties as class annotations and reads them back from
# ``__annotations__`` at registration; under PEP 563 every one of them would be
# the *string* "IntProperty(...)" instead of the property object, and
# register_class silently skips anything that is not a property.  The add-on
# would install cleanly and come up with an entirely empty panel.
import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Object, PropertyGroup, Scene


def _preview_toggled(self, context):
    """Build or drop the painted-massing preview as the checkbox moves.

    Imported here rather than at module scope because ``ops_paint`` imports
    this module for :func:`settings`; at import time the cycle would not close.
    """
    from . import ops_paint

    ops_paint.refresh_preview(context, self)


class TWFC_TileSettings(PropertyGroup):
    """Per-object overrides for a user-authored tile."""

    weight: FloatProperty(
        name="Weight",
        description="How often this tile is picked, relative to the others",
        default=1.0,
        min=0.001,
        soft_max=20.0,
    )
    exclude: BoolProperty(
        name="Exclude",
        description="Keep this object out of the tileset",
        default=False,
    )
    rotations: EnumProperty(
        name="Rotations",
        description="Which quarter turns of this tile the solver may place",
        items=[
            ("ALL", "All", "Every 90 degree rotation"),
            ("NONE", "None", "Only as modelled"),
            ("HALF", "Half turns", "As modelled and rotated 180 degrees"),
        ],
        default="ALL",
    )
    corner_states: StringProperty(
        name="Corners",
        description=(
            "Which of the four corners this tile is built around, as four "
            "letters in local corner order: A empty, R solid with roof on top, "
            "B solid and continuing upward. e.g. RAAA. Setting this puts the "
            "tile under the occupancy field, and its sockets come from the "
            "states rather than from scanned geometry. Left blank, the scanner "
            "looks for four such letters in the object name"
        ),
        default="",
    )
    level: EnumProperty(
        name="Storey",
        description="Which storeys this tile may be placed on",
        items=[
            (
                "BOTH",
                "Both",
                "One mesh serving level 0 and the storeys above. They differ "
                "only in what they meet below, so unless the tile has its own "
                "foundation or terrain there is nothing to model twice",
            ),
            ("UPPER", "Upper Only", "Storeys above the ground"),
            ("GROUND", "Ground Only", "Level 0, where the tile meets the terrain"),
        ],
        default="BOTH",
    )
    override_sockets: BoolProperty(
        name="Override Sockets",
        description="Use the sockets typed below instead of the ones scanned from geometry",
        default=False,
    )
    sides: StringProperty(
        name="Sides",
        description="Four side sockets, comma separated, e.g. 1s,0s,1,1f",
        default="",
    )
    up: StringProperty(name="Up", default="")
    down: StringProperty(name="Down", default="")
    tags: StringProperty(
        name="Tags",
        description="Comma separated tags, e.g. air, ground",
        default="",
    )


class TWFC_Settings(PropertyGroup):
    """Everything the generator needs, stored on the scene."""

    # -- base grid ---------------------------------------------------------
    grid_method: EnumProperty(
        name="Method",
        description="How the base grid is built",
        items=[
            (
                "TRIPAIR",
                "Triangle Pairing",
                "Pair up triangles of a hex lattice, then subdivide every face. "
                "Far more even plot sizes, and it holds that evenness as the "
                "grid grows",
            ),
            (
                "FRONT",
                "Front Growth",
                "Grow the grid outward one closed ring at a time. Keeps more "
                "vertices at valence 4, but the cells spread out in size the "
                "wider the grid gets",
            ),
        ],
        default="TRIPAIR",
    )
    seed: IntProperty(
        name="Seed",
        description="Same seed, same town",
        default=1,
        min=0,
    )
    rings: IntProperty(
        name="Rings",
        description="Radius of the grid, in cells from the centre outward",
        default=8,
        min=1,
        max=40,
    )
    coast: FloatProperty(
        name="Coastline",
        description=(
            "How far the outline departs from the bare hexagon the lattice "
            "hands over: it rounds off first, then picks up a wobble. Triangle "
            "Pairing only"
        ),
        default=0.35,
        min=0.0,
        max=1.0,
    )
    edge: FloatProperty(
        name="Cell Size",
        description="Target edge length of a grid cell",
        default=1.0,
        min=0.01,
        soft_max=10.0,
        subtype="DISTANCE",
    )
    density_shape: FloatProperty(
        name="Spread",
        description="Ring circumference scale; below 1 makes a tighter, denser grid",
        default=1.0,
        min=0.3,
        max=2.5,
    )
    irregularity: FloatProperty(
        name="Irregularity",
        description=(
            "Share of valence 3 and 5 vertices. Higher is more organic, but "
            "irregular vertices are what stop cells relaxing square. Under "
            "Triangle Pairing this is how many triangles are left unpaired, "
            "each of which becomes three cells meeting at a point"
        ),
        default=0.35,
        min=0.0,
        max=1.0,
    )
    uniformity: FloatProperty(
        name="Even Cells",
        description=(
            "Trade square cells against equal-sized ones. Squaring cells and "
            "evening their areas genuinely compete on an irregular grid: at 0 "
            "the largest plot is around 20x the smallest, at 1 around 2x, but "
            "cells get less square along the way"
        ),
        default=0.5,
        min=0.0,
        max=1.0,
    )
    plot_variety: FloatProperty(
        name="Plot Variety",
        description=(
            "Subdivide cells to mix in smaller plots. Refinement runs along "
            "whole chords of the grid, which is the only shape a conforming "
            "quad refinement can take -- a lone face split into four is "
            "impossible, since a quad mesh boundary is always even. Unlike "
            "Even Cells this costs no squareness, but it does not level out "
            "cell areas either"
        ),
        default=0.0,
        min=0.0,
        max=1.0,
    )
    relax_tutte: IntProperty(
        name="Tutte Steps",
        description="Barycentric relaxation steps; this is what guarantees no folded cells",
        default=300,
        min=0,
        max=5000,
    )
    relax_square: IntProperty(
        name="Square Steps",
        description="Best-fit-square relaxation steps",
        default=150,
        min=0,
        max=2000,
    )

    # -- town --------------------------------------------------------------
    levels: IntProperty(
        name="Levels",
        description="How many storeys tall the lattice is",
        default=8,
        min=1,
        # 31 rather than 32 because a hand-painted column is stored as a bitmask
        # in a signed 32-bit mesh attribute, and -1 has to stay unambiguously
        # "not painted".  Bit 31 would make a full column read as the sentinel.
        max=31,
    )
    level_height: FloatProperty(
        name="Storey Height",
        default=1.0,
        min=0.01,
        soft_max=5.0,
        subtype="DISTANCE",
    )
    town_seed: IntProperty(
        name="Town Seed",
        description="Reroll the buildings without regrowing the grid",
        default=1,
        min=0,
    )
    painted_only: BoolProperty(
        name="Painted Only",
        description=(
            "Build only what has been painted. The generator is not consulted "
            "at all, so Density and the height settings below do nothing and a "
            "vertex left on Auto comes out as open ground"
        ),
        default=False,
    )
    build_density: FloatProperty(
        name="Density",
        description=(
            "Share of grid vertices that are inside a building. A filled "
            "vertex claims the quarter of each cell around it, so this touches "
            "rather more cells than its own number suggests"
        ),
        default=0.35,
        min=0.0,
        max=1.0,
    )
    mean_height: FloatProperty(
        name="Mean Height",
        description="Average height of a filled vertex column, in storeys",
        default=3.0,
        min=1.0,
        soft_max=16.0,
    )
    height_variation: FloatProperty(
        name="Height Variation",
        default=1.0,
        min=0.0,
        max=2.0,
    )
    height_smoothing: IntProperty(
        name="District Size",
        description=(
            "How far the occupancy field is smoothed before vertices are "
            "chosen; larger makes broader districts rather than scattered "
            "single buildings"
        ),
        default=4,
        min=0,
        max=20,
    )
    window_share: FloatProperty(
        name="Windows",
        description=(
            "Share of wall panels that get a window. This is the one thing "
            "the solver still chooses freely, since the occupancy field "
            "decides everything structural"
        ),
        default=0.45,
        min=0.0,
        max=1.0,
    )
    paint_mode: EnumProperty(
        name="Brush",
        description="What a click in the viewport does",
        items=[
            (
                "BLOCK",
                "Block",
                "Build on whichever face of the massing you click, one storey "
                "at a time, and Ctrl-click to take one away. Clicking a wall "
                "half way up a column is how a tunnel or an arch gets made",
            ),
            (
                "COLUMN",
                "Column",
                "Set the whole column under the cursor to Height, closing any "
                "holes in it. Quicker for laying out a district",
            ),
        ],
        default="BLOCK",
    )
    paint_height: IntProperty(
        name="Height",
        description=(
            "Storeys written by Set. Painting overrides the density and height "
            "settings for the vertices it touches and leaves the rest to them"
        ),
        default=3,
        min=0,
        soft_max=16,
    )
    show_paint_preview: BoolProperty(
        name="Preview",
        description=(
            "Keep a massing preview of the painted vertices in the scene. It "
            "shows what you have decided, not what the generator will add"
        ),
        default=True,
        update=_preview_toggled,
    )
    attempts: IntProperty(
        name="Attempts",
        description="How many times to restart on a contradiction before giving up",
        default=6,
        min=1,
        max=50,
    )

    # -- tileset -----------------------------------------------------------
    tileset_source: EnumProperty(
        name="Tiles",
        items=[
            ("BUILTIN", "Built-in", "The procedural tileset shipped with the add-on"),
            ("COLLECTION", "Collection", "Tiles modelled in a collection, sockets scanned"),
        ],
        default="BUILTIN",
    )
    tile_collection: PointerProperty(
        name="Tile Collection",
        type=bpy.types.Collection,
        description="Tiles modelled in the unit cube from (0,0,0) to (1,1,1)",
    )
    tileset_path: StringProperty(
        name="Tileset File",
        subtype="FILE_PATH",
        default="//tileset.json",
    )

    # -- output ------------------------------------------------------------
    grid_name: StringProperty(name="Grid Object", default="TWFC Grid")
    town_name: StringProperty(name="Town Object", default="TWFC Town")
    use_modal: BoolProperty(
        name="Run in Background",
        description="Solve a slice per timer tick so the UI stays responsive and ESC cancels",
        default=False,
    )
    shade_smooth: BoolProperty(name="Shade Smooth", default=False)

    # -- last run ----------------------------------------------------------
    last_report: StringProperty(name="Last Report", default="")


CLASSES = (TWFC_TileSettings, TWFC_Settings)


def settings(context) -> TWFC_Settings:
    return context.scene.twfc


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    Scene.twfc = PointerProperty(type=TWFC_Settings)
    Object.twfc_tile = PointerProperty(type=TWFC_TileSettings)


def unregister() -> None:
    del Object.twfc_tile
    del Scene.twfc
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
