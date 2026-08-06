# Verifying the add-on in Blender — handover

Everything in this repository was written and tested **without Blender ever
being available**. `core/` is genuinely covered — 870 tests on a bare Python —
but `adapters/`, the whole `bpy` layer, has only ever run against a stubbed
`bpy` module in `tests/test_addon.py`. That stub proves the modules import,
the classes register and unregister, and every property the UI draws exists.
It proves nothing about whether Blender's real API accepts the calls.

This document is the checklist for closing that gap.

- Branch: `claude/blender-wfc-townscaper-zvnvwn`
- Design notes and the algorithms: [`../README.md`](../README.md)
- Shape reference for tileset authoring: [`shapes.svg`](shapes.svg)

Run `python -m pytest tests/ -q` and `ruff check .` first. Both should be
clean before you start; if they are not, fix that before blaming Blender.

---

## 1. Install

The same tree installs two ways. **Test both** — they use different package
names (`bl_ext.<repo>.townscaper_wfc` versus the folder name), and an absolute
intra-package import would work in one and fail in the other.

```bash
zip -r townscaper_wfc.zip . -x '.git/*' -x '__pycache__/*' -x 'tests/*'
```

- **Blender 4.2+**: Edit ▸ Preferences ▸ Get Extensions ▸ ▾ ▸ *Install from
  Disk*. Reads `blender_manifest.toml`.
- **Blender 4.1 and earlier**: Edit ▸ Preferences ▸ Add-ons ▸ *Install*. Reads
  `bl_info`, ignores the manifest.

Then sidebar (<kbd>N</kbd>) ▸ **Townscaper WFC**.

**Open the system console before anything else** (Window ▸ Toggle System
Console on Windows; launch Blender from a terminal on Linux/macOS). Most of
what can go wrong prints a traceback there and nothing in the UI.

---

## 2. The two failure modes to expect

### Properties that silently do not register

This already happened once. `adapters/props.py` had `from __future__ import
annotations`, and under PEP 563 every class annotation becomes a *string* — so
Blender, which reads properties straight out of `__annotations__`, found none
of the 30 settings. The add-on installed cleanly, registered without error, and
would have raised on the first `layout.prop`.

It is fixed, with a comment at the top of the file saying why, and two
regression tests (`test_property_modules_do_not_postpone_annotations` and
`test_registered_properties_survive_as_objects`). Mentioned because it is the
*shape* of bug to expect here: **installs fine, panel is empty or throws on
draw**. If you see that, look at property registration before anything else.

### API calls that moved

The mesh is built through the low-level datablock API in `adapters/build.py`
rather than `bmesh` or `from_pydata`. Fast, but the most version-sensitive code
in the add-on. In rough order of how likely I think they are to bite:

| call | file | concern |
|---|---|---|
| `mesh.polygons.foreach_set("loop_total", …)` | `build.py:51` | I believe `loop_total` became read-only somewhere in the 4.x series, derived from the next `loop_start`. If it raises, the fix is either to drop that line or to swap the whole block for `mesh.from_pydata(verts, [], faces)` — slower, but correct and a two-line change. **Check this first: it would break Generate Town completely.** |
| ~~`mesh.polygons.foreach_set("use_smooth", …)`~~ | `build.py` | **Confirmed and fixed.** It was a silent no-op from 4.1 on, exactly as suspected, and the default was the wrong way round on top of that: 4.1 moved shading into a `sharp_face` attribute, a freshly built mesh has none, and an absent one reads as *smooth* — so every town came out fully smoothed and the checkbox did nothing in either position. `build.set_shading` now calls `Mesh.shade_smooth()` / `Mesh.shade_flat()` on 4.1 and later and falls back to `use_smooth` before that. |
| ~~`bm.verts.layers.bool`~~ | `ops_paint.py` | **Confirmed and fixed.** The accessor does not exist on 4.2 — `AttributeError: 'BMLayerAccessVert' object has no attribute 'bool'` — though `layers.int` is there on both. The shoreline is now read from the topology instead (a vertex touching an edge with fewer than two faces), which every version can answer and which cannot go stale against the attribute. |
| `mesh.attributes.new(name, "INT", "POINT")` | `occupancy_store.py` | The painted field's storage. Verified on 4.2 and 4.5, in both object and edit mode. |
| `evaluated_get` / `to_mesh` / `to_mesh_clear` | `build.py:139` | Only used by tileset scanning. If it misbehaves, tile modifiers are the likely trigger. |
| `nodes.get("Principled BSDF")` | `build.py:80` | Node lookup by English name. Already guarded with `if principled is not None`, so a localised Blender should degrade to flat `diffuse_color` rather than crash — worth confirming that is what happens. |
| manifest `tags = ["Add Mesh", "Geometry Nodes"]` | `blender_manifest.toml` | Extension tags come from a fixed vocabulary. A rejected tag fails the install with a validation message. |

`bl_info` claims `(2, 93, 0)`. Nobody has tested anything like that far back;
if you only have a recent Blender, note in your report which version you used
and treat the floor as unverified rather than raising it silently.

---

## 3. Checklist

Work top to bottom. The numbers are what this repo produces at the shipped
defaults, computed outside Blender — if Blender disagrees, that is a finding.

### 3.1 Registration

- [ ] Add-on enables with no traceback in the console.
- [ ] Sidebar tab **Townscaper WFC** appears, with panels **Grid**,
      **Relaxation** (collapsed, nested under Grid), **Tileset**, **Town**,
      **Output**.
- [ ] Every panel draws without error. **Active Tile** only appears with a mesh
      object selected.
- [ ] Disable and re-enable the add-on. Nothing left registered, no duplicate
      panels, no error on the second enable.

### 3.2 Generate Grid

Defaults: method Triangle Pairing, seed 1, rings 8, coastline 0.35, cell size
1.0, irregularity 0.35, even cells 0.5, plot variety 0.

- [ ] **Generate Grid** produces an object `TWFC Grid`.
- [ ] It has **745 faces and 793 vertices**.
- [ ] The report line reads
      `745 cells, 78% regular, squareness 0.85, area spread 1.9x`.
- [ ] All faces are quads, none inverted, the outline is a rounded blob rather
      than a hexagon.
- [ ] Press it twice. The object is *reused* — same transform, same selection —
      not duplicated as `TWFC Grid.001`.
- [ ] Switch Method to **Front Growth**. The `Coastline` slider is replaced by
      `Spread`, and under Relaxation `Tutte Steps` becomes editable (it is
      greyed out for Triangle Pairing, which skips that pass).
- [ ] `Plot Variety` at 0.4 visibly mixes in smaller cells.

### 3.3 Generate Town

Defaults: levels 8, storey height 1.0, town seed 1, density 0.35, mean height
3.0, variation 1.0, district size 4, windows 0.45, attempts 6.

- [ ] **Generate Town** produces `TWFC Town` with **13887 faces and 13230
      vertices**, no restarts reported. Blender's own count must match, not
      merely come close: `validate()` deleting faces on the way in is a bug
      that has happened, and it takes the material assignment with it.
- [ ] Four material slots — TWFC Wall / Roof / Ground / Window — all four in
      use, assigned per face rather than all on slot 0. At the defaults that
      is **10158 wall, 1942 roof, 839 ground, 948 window**, and a face's
      material should match what it plainly is: no window glass on a roof
      slope.
- [ ] Buildings sit on the ground, roofs cap them, nothing floats.
- [ ] **Walls run through the middles of grid cells, not along the grid
      lines.** This is the whole point of the corner-occupancy model; if walls
      sit on cell edges something is very wrong.
- [ ] Terrain covers the island continuously, built and unbuilt cells alike.
- [ ] Change `Town Seed` only. Buildings reroll, the grid does not move.
- [ ] `Density` 0.1 → sparse, 0.8 → dense and fused. `Mean Height` visibly
      changes storey counts.
- [ ] Tick **Run in Background** under Output. The solve runs modally, the
      status bar shows a percentage, <kbd>Esc</kbd> cancels cleanly with no
      half-built object left behind.
- [ ] Tick **Shade Smooth**. Check it actually shades smooth — see the
      `use_smooth` row above.
- [ ] Push `Rings` to 16 and `Levels` to 12 and confirm it stays usable rather
      than appearing to hang.

### 3.4 Mesh quality

Enter edit mode on `TWFC Town`, select all, and use Select ▸ All by Trait ▸
Non Manifold.

The model is surfaces, not solids, so some of this is expected. What to expect
at the defaults, measured:

- [ ] **636 edges used once**, and only two kinds: 542 wall edges at the
      terrain surface (z = 0.08), where a wall meets the ground it stands on,
      and 94 at z = 0, the open bottom of the coast skirt — one per boundary
      edge of the base grid. A free edge anywhere else, especially between two
      cells' walls or roofs, is a real bug: the geometry is designed so those
      weld exactly, and the test suite asserts it on the assembled arrays.
- [ ] **15 edges shared by more than two faces**, all of them *vertical* wall
      edges spanning one storey. That is two buildings meeting corner to
      corner at a cell centre or edge midpoint, which the occupancy field
      allows and a surface model cannot represent any other way. A *horizontal*
      one, or one carrying terrain, is not this: it means coincident faces
      reached the datablock.
- [ ] Normals point outward (overlay ▸ Face Orientation: no red).

### 3.5 Tileset authoring — the part with no coverage at all

Everything above runs on the built-in procedural tileset. This section is the
user-authored path, which is newer and less exercised.

- [ ] **Add Tile Guide** drops in a wireframe unit cube.
- [ ] Model one box inside it, put it in a collection, select the collection in
      the Tileset panel, press **Scan Sockets**. The report gives a tile and
      module count without error.
- [ ] Now the corner-state path. Name an object `tile_RAAA` — see
      [`shapes.svg`](shapes.svg) for what the letters mean — and rescan. The
      report should say `occupancy mode` and list the shapes still missing.
- [ ] Fill in the *Corners* field on a tile and confirm it overrides the name.
- [ ] Model all 22 shapes (the two that draw nothing are supplied
      automatically) and confirm the report says **all 24 shapes covered**, then
      generate a town from the collection and check it is driven by the
      occupancy field — same wall-inside-the-cell behaviour as the built-in set.
- [ ] **Export JSON** then **Import JSON** and confirm the tileset round-trips.

### 3.6 Solve failures

- [ ] Deliberately break a tileset (delete a shape from a corner-state
      collection) and confirm the failure is *reported* with a cell reference
      and a console dump, not a silent hang or a bare exception.

### 3.7 Manual editing

Covered end to end by two scripts, both passing on 4.2.12 and 4.5.4: 57
headless checks for the field, the preview, staleness, Painted Only and
tunnels, and 13 in a real window for the brush's picking -- including every
visible preview face projected to the screen and raycast back to itself, 300
of 300. What is left for a human is the
part no script can reach, because Blender's Python API cannot synthesise mouse
events — **the modal brush's event handling has never been driven by an actual
mouse.**

- [ ] **Paint**, then drag. Each vertex should take the brush height once per
      stroke, so dragging back over your own line does not stack storeys.
- [ ] During a stroke: <kbd>Ctrl</kbd> empties, <kbd>Shift</kbd> returns to
      Auto, and the modifier is read at the *press*, so letting go halfway does
      not change what the stroke is doing.
- [ ] Orbit, pan and zoom while the brush is running. The wheel must still
      zoom; only <kbd>Ctrl</kbd>-wheel should change the height.
- [ ] <kbd>Esc</kbd> and right-click both stop it, and the cursor goes back to
      normal. If the cursor stays a brush, `cursor_modal_restore` was missed on
      some path.
- [ ] Undo after several strokes: one step per stroke, and none for a stroke
      that changed nothing.
- [ ] **Edit the Grid**, box-select a handful of vertices, press **Set**. The
      massing preview should appear in the same click, as the diamond footprint
      around each vertex rather than a block on each cell.
- [ ] **Raise** and **Lower** on a selection that mixes painted and Auto
      vertices. Auto counts as zero, so Raise takes an untouched vertex to one
      storey — deliberate, but confirm it reads that way in use.
- [ ] Paint, **Generate Town**, and confirm the town matches the preview's
      silhouette and the preview gets out of the way.
- [ ] Tick **Painted Only** and confirm the four settings below it grey out
      rather than disappear — the panel must not change height, or nothing
      says *what* the checkbox switched off.
- [ ] In *Block* mode, click a wall half way up a column and confirm the block
      lands on the near side of the face, not inside the column.
- [ ] <kbd>Ctrl</kbd>-click a wall to knock a hole through a building, then
      **Generate Town** and look under it. The arch should have a flat
      underside in the *TWFC Soffit* material and no hole to see through.
- [ ] Click the air between two towers to bridge them. The first click has
      nothing to land on unless a face of one tower is under the cursor.

The two hazards are both about the field outliving the grid it describes:

- [ ] Paint, change **Rings**, press **Generate Town**. It must stop with the
      grid-settings error, not build a town with buildings in the wrong places.
- [ ] Paint, press **Generate Grid** again *without* changing anything. The
      report should end `, N painted kept`.

---

## 4. Diagnostics

Blender's Python console, with the add-on enabled:

```python
import bpy
cfg = bpy.context.scene.twfc

# If this raises AttributeError, properties did not register -- see 2.1.
print(cfg.rings, cfg.grid_method, cfg.build_density)

# Drive the operators directly, with the traceback going to the console.
bpy.ops.twfc.generate_grid()
bpy.ops.twfc.generate_town()

obj = bpy.data.objects["TWFC Town"]
print(len(obj.data.vertices), len(obj.data.polygons))
print([m.name for m in obj.data.materials])
```

The `core` package needs no Blender, so you can exercise the whole generator
inside Blender's own interpreter to separate "the algorithm is wrong" from
"the `bpy` call is wrong":

```python
import sys
sys.path.insert(0, "/path/to/townscaper-blender")
from core import tripair, occupancy, builtin_tiles
from core.lattice import CellLattice
from core.relax import square_relax, normalize
from core.wfc import Solver
from core.deform import assemble

# share is what the Irregularity slider maps to -- leaving it at the default
# 1.0 gives a different (and slightly smaller) grid than the add-on's.
mesh = tripair.generate(rings=8, seed=1, coast=0.35,
                        share=tripair.share_for_irregularity(0.35))
square_relax(mesh, iters=150, size_pull=0.5, area_pull=0.6, target_edge=1.0)
normalize(mesh, 1.0)
print(mesh.num_faces, mesh.check_all())          # 745, []

lat = CellLattice(mesh, levels=8)
ts = builtin_tiles.build_tileset(window_share=0.45)
field = occupancy.generate(lat, seed=1, density=0.35, mean_height=3.0)
result = Solver(lat, ts, seed=1,
                initial=builtin_tiles.initial_domains(lat, ts, field)).solve()
print(assemble(lat, ts, result).num_faces)       # 13887
```

If those match and the add-on still misbehaves, the fault is in `adapters/`.

Finding the package name, which differs between the two install routes:

```python
import addon_utils
print([m.__name__ for m in addon_utils.modules() if "townscaper" in m.__name__.lower()])
```

---

## 5. Reporting back

For each finding, the useful thing is: **Blender version and OS, which install
route, exact steps, the full console traceback**, and where the numbers
diverged from section 3. A screenshot of a wrong-looking town is worth having
too — several of the checks above are visual and cannot be asserted from
Python.

If nothing is wrong, say so explicitly and note the Blender version, so the
next person knows what has actually been covered rather than assuming.

Fixes belong on `claude/blender-wfc-townscaper-zvnvwn`. If a `bpy` call has to
change, add or adjust a stubbed test in `tests/test_addon.py` alongside it —
the stub cannot catch API drift, but it can pin down the shape of the call so
the next change does not quietly undo the fix.
