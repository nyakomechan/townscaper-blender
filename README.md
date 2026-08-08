# Townscaper WFC

A Blender add-on that grows Townscaper-like towns: an irregular all-quad grid,
then buildings placed on it with wave function collapse. Two grid generators
are included — triangle pairing on a hex lattice, and ring-formulation
advancing-front growth.

| base grid | solved town |
|---|---|
| ![grid](docs/grid.svg) | ![town](docs/town.svg) |

Both rendered by `core` alone, with no Blender involved.

## What it does

1. **Builds an irregular quad grid**, by one of two methods. Interior vertices
   land strictly in valence 3–5 either way.
2. **Relaxes it** with a closed-form best-fit-square pass, for the Townscaper
   look.
3. **Stacks it into a lattice** of quad prisms, `levels` storeys tall.
4. **Fills vertex columns** — the occupancy field, which is what a building
   actually *is*. A filled vertex is inside a building; walls close around it.
5. **Solves the town** with WFC over `(tile, rotation)` modules, choosing
   variants within the shape the field already fixed.
6. **Builds one mesh**, mapping unit-cube tile geometry onto each irregular
   prism.

## Installing

The same folder installs both ways. Zip the repository, then:

- **Blender 4.2 and later** — Edit ▸ Preferences ▸ Get Extensions ▸ ▾ ▸
  *Install from Disk*. Blender reads `blender_manifest.toml`.
- **Blender 4.1 and earlier** — Edit ▸ Preferences ▸ Add-ons ▸ *Install*.
  Blender reads `bl_info` and ignores the manifest.

Then open the 3D view sidebar (<kbd>N</kbd>) and pick the **Townscaper WFC** tab.

> **The `bpy` layer is unverified.** `core/` is covered by 870 tests on a bare
> Python, but `adapters/` has only ever run against a stubbed `bpy`, never
> inside Blender. [`docs/blender-check.md`](docs/blender-check.md) is the
> checklist for closing that gap, with the numbers to expect and the API calls
> most likely to have moved.

## Using it

**Grid** builds the base grid. `Method` picks between triangle pairing (the
default) and front growth; `Rings` is the town's radius; `Coastline` is how far
the outline leaves the bare hexagon the lattice hands over; `Irregularity`
trades regularity against organic shape; `Even Cells` trades square cells
against equal-sized ones; and `Plot Variety` subdivides the roomier cells to
mix in smaller plots. All of these are covered below.

**Tileset** switches between the built-in procedural tiles and your own
collection.

**Town** solves and builds. `Town Seed` rerolls buildings without regrowing the
grid. Under *Occupancy*, `Density` is the share of grid **vertices** that are
inside a building — not the share of cells, since a filled vertex claims the
quarter of each cell around it. `Mean Height` is how tall those columns get,
and `District Size` controls how broadly the field is smoothed, so larger
values give distinct tall and low quarters rather than salt-and-pepper towers.

Generation runs in about a second at default settings, so it blocks with a
progress cursor. Tick **Run in Background** under Output for a modal solve you
can cancel with <kbd>Esc</kbd>.

### Placing buildings by hand

**Paint** starts a brush, in one of two modes.

*Block* is the default and works the way the game does: click a face of the
massing and a block appears on the near side of it, <kbd>Ctrl</kbd>-click and
the block behind it goes away. Clicking a wall half way up a column is how a
tunnel gets made, and clicking the air between two towers is how they get a
bridge. Clicking bare ground starts a column where there is nothing yet.

*Column* is quicker for laying out a district: drag to set whole columns to
`Height`, <kbd>Ctrl</kbd>-drag to empty them, <kbd>Shift</kbd>-drag to hand
them back to the generator, digits or <kbd>+</kbd>/<kbd>−</kbd> or
<kbd>Ctrl</kbd>-wheel to change the height.

<kbd>Esc</kbd> stops either. Orbit and zoom keep working throughout, and each
stroke is its own undo step.

For anything laid out rather than drawn, **Edit the Grid** opens the grid in
edit mode instead: select vertices with box, circle or lasso select and press
**Set**, **Raise**, **Lower**, **Empty** or **Auto**.

The massing preview updates as you go, and it is not an illustration — it is
the surface the Block brush clicks on. It shows the quarter-cell footprint each
painted vertex actually produces, a diamond straddling the vertex, which is not
the shape a marker on the vertex would suggest. Every face of it separates a
block that exists from a cell that does not, which is exactly what makes a
click on it unambiguous.

Painting overrides the generator *per vertex* rather than replacing it, so a
square you clear stays cleared while `Density` still decides everywhere else.
Press **Bake** to make a generated town explicit and edit it from there;
**Clear** hands the whole field back.

To place every building yourself, tick **Painted Only** at the top of
*Occupancy*. The generator is then not consulted at all, the settings under it
grey out, and a vertex left on Auto comes out as open ground. It reaches the
same town as `Density` 0 — the difference is that it says so, and gives you
your density back when you untick it.

The field is stored on the grid mesh as a `twfc_column` attribute, one bitmask
per vertex — visible in the Spreadsheet editor, saved in the .blend, and
carried across a regenerate as long as the grid settings have not moved. If
they have, the solve stops rather than apply the field to a grid it no longer
describes.

### Authoring your own tiles

Model each tile inside the unit cube from `(0,0,0)` to `(1,1,1)` — the **Add
Tile Guide** button drops in a wireframe cube to work in. Put them in one
collection, select it, and press **Scan Sockets**.

There are two ways to author a set, and they are genuinely different.

**Corner-state tiles**, which get the Townscaper behaviour. Tell each tile
which of the four corners it is built around and it joins the occupancy field:
click a vertex and your walls close around it, exactly as the built-in ones do.
State it as four letters in local corner order — `A` empty, `R` solid with roof
on top, `B` solid and carrying on upward, `U` empty with solid above (the
underside of an arch) — either in the *Corners* field or just in the object's
name, so a mesh called `wall_RAAA` needs no settings at all.
Sockets then come from the states rather than from the geometry, which is what
lets your tiles and the built-in ones speak the same language.

There are 70 such shapes, two of which draw nothing and are supplied for you,
so **a complete set is 68 meshes**:

![the 70 shapes](docs/shapes.svg)

The 46 shapes containing a `U` exist only so that columns can have air under
them. A set that leaves them out is perfectly usable — it simply cannot build
arches, and **Scan Sockets** reports exactly which shapes are missing rather
than failing later.

One mesh covers up to four of the 256 orientations, because the scanner hands
the tile to the tileset's rotation machinery. And by default one mesh serves
both the ground storey and the ones above — they differ only in what they meet
below, so unless your tile carries its own foundation there is nothing to model
twice. *Storey* on the tile overrides that when it does.

Press **Scan Sockets** and the report says how many of the 24 are still
missing, by name. A gap is worth knowing about: a cell the field asks for a
shape you have not modelled has no tile to place, and the solver reports that
as a contradiction rather than as the missing mesh it actually is.

**Free-form tiles**, for anything that is not a building. Leave the corner
states blank and the add-on reads the cross-section your tile presents on each
cube face and derives sockets from that, so tiles that physically weld are the
ones the solver will place next to each other. Such a collection is an ordinary
WFC tileset with its own vocabulary; the occupancy field does not apply to it,
and the solver decides everything from the sockets alone. The two styles can be
mixed in one collection.

Per-tile settings live in the sidebar under *Active Tile*: corner states,
storey, weight, allowed rotations, tags, and manual socket overrides.

Three things to know:

- **Geometry cannot tell you what *should* meet.** Profile hashing proves two
  tiles weld; "no roof directly under a wall" has no geometric signature.
  That is what the override and tag fields are for, and it is where free-form
  tileset authoring time actually goes.
- **Sockets are never cached.** They are rederived on every scan. A stale hash
  left behind after you nudge a vertex would be a silent and miserable bug;
  rescanning costs milliseconds.
- **Manual overrides beat both**, states and scanned geometry alike.

## Without Blender

The `core` package imports no `bpy` at all, so the whole generator and solver
run on a bare Python install:

```bash
python -m pytest tests/ -q

# base grid, with the valence histogram and cell area spread printed
python -m core.svg --seed 3 --rings 10 --uniformity 0.5 -o grid.svg

# the other generator, and the bare hexagon it starts from
python -m core.svg --method front --seed 3 --rings 10 -o front.svg
python -m core.svg --seed 3 --rings 10 --coast 0 -o hexagon.svg

# mix in smaller plots by subdividing along grid chords
python -m core.svg --seed 3 --rings 10 --plot-variety 0.3 -o varied.svg

# solve a town and render it isometrically
python -m core.svg --town --seed 3 --rings 9 --levels 8 -o town.svg

# a denser town, with more windows
python -m core.svg --town --seed 5 --rings 9 --build-density 0.6 --windows 0.7 -o dense.svg
```

## How it works

### The grid, method 1: triangle pairing

The default, and the construction Townscaper itself uses. Four stages, of
which only the middle two are interesting:

1. **Triangulate** a hexagonal patch of the regular triangular lattice.
2. **Pair** adjacent triangles into quads. The matching does not have to be
   perfect; whatever is left over stays a triangle.
3. **Subdivide**: an `n`-gon becomes `n` quads around its centroid.
4. **Relax** toward squares.

Stage 3 is what makes the result all-quad *regardless* of how stage 2 went,
which is exactly why stage 2 can be a plain random matching with no
completeness requirement. A leftover triangle is not a defect — it becomes
three cells meeting at a valence-3 point, which is the characteristic
Townscaper Y-junction. `Irregularity` is precisely how many pairings to undo.

Valence is the whole difficulty. After stage 3 a vertex's valence depends only
on what it was before:

| vertex | valence after subdivision |
|---|---|
| original lattice | unchanged (one midpoint per incident edge) |
| edge midpoint | 4 interior, 3 on the boundary |
| face centroid | 3 for a leftover triangle, 4 for a quad |

So midpoints and centroids can never break the `[3, 5]` bound, and the only
vertices that can are original lattice ones. An interior lattice vertex starts
at valence 6 and each pairing across one of its edges drops it by one; at most
three of its six triangles can pair off across it, so the range is `[3, 6]`.
Valence 6 is the single failure case, and it means something very specific:

> A vertex keeps valence 6 exactly when **none** of its six incident edges was
> paired across — which forces every one of its six triangles to have been
> paired across its *opposite* edge instead.

That characterisation is what makes the repair pass correct. Undoing one of
those pairings restores an edge that does not touch the vertex, so the
vertex's own valence is untouched, and the two triangles it frees are adjacent
across an edge that does. A plain random matching leaves valence 6 on ~0.7% of
interior vertices; preferring edges whose endpoints still have a high valence
takes that to 0.1%, and the repair clears the rest. The tests check that an
unrepaired matching really does violate the bound, so the repair is not
guarding a hypothetical.

**No Tutte pass here.** The lattice already hands over an embedding that is
fold-free and nearly uniform; running Tutte would pin the outline to a circle
and throw away the one thing this construction is good at.

`Coastline` reshapes the hexagon the lattice gives, rounding it toward an
equal-area disk first and then adding a low-frequency wobble. The rounding half
is deliberately the smaller effect, because there is not much of it to have: a
hexagon and a disk of the same area differ by only ~9% in radius. Carving
leaves debris — detached islands, ears hanging off by one edge, and pinch
vertices where two fans touch at a point — so a prune pass runs until the patch
is a clean disk again. A pinch is not cosmetic: `finalize()` rejects it
outright, since the vertex would need two outgoing boundary half-edges.

### The grid, method 2: ring-formulation advancing front

Classical paving (Blacker & Stephenson; White & Kinney) glues one element at a
time onto the front, which is where its two well-known failure modes come from:
the front reaches a state where every vertex sits at maximum valence and no
legal move exists, and repeated growth in one region spirals into a "swiss
roll" of near-zero-area elements.

This implementation closes the **entire front in one pass** instead. Every
front vertex is then a fresh vertex from the previous ring, so the front never
accumulates near-saturated valences and there is no deadlock state to reach;
and growth is concentric, so there is no spiral.

The valence bound is structural, not a cleanup pass. A front vertex carries
`p`, the faces already incident to it, and the ring adds `k` more, closing it
at valence `p + k`. Legal ops are filtered so `p + k` lands in `[3, 5]`:

| op | faces added | front Δn |
|---|---|---|
| close | 1 | −2 |
| row | 2 | 0 |
| fan | 3 | +2 |
| dfan | 4 | +4 |

`Δn` is always even, so boundary parity looks after itself — as it must, since
`B = 4F − 2·E_interior` makes the boundary of any quad mesh even. The invariant
worth watching instead is the discrete Gauss–Bonnet index,
`Σ_interior(4 − val) + Σ_boundary(3 − val) = 4`, which holds for any
quad-meshed disk and is asserted in the tests.

A corollary of that identity constrains the design: an all-valence-4 interior
forces a combinatorially rectangular patch, so **a round organic blob requires
scattered valence-3/5 vertices**. Their share is also the hard ceiling on how
square the relaxed cells can get — five quads meeting at a valence-5 vertex
have to split 360° five ways. Around 10% irregular measures at ~0.89 mean
squareness; 2.6% reaches ~0.94 but reads as visibly gridded.

### Buildings live on vertices, not cells

This is the thing that makes it look like Townscaper rather than like a voxel
town, and it is worth being precise about. **Occupancy is a property of the base
grid's vertices**, not of its faces: a vertex column is filled to some height,
and a cell's geometry follows from the states of its four corners.

Split each cell into four quarters, one per corner, and call a quarter solid
when its corner is. Then take a single filled vertex with every neighbour
empty. In every cell touching it exactly one quarter is solid, and the boundary
of that quarter inside the cell is an L running from one edge midpoint, through
the cell centre, to the next. Glue those L's across the cells around the vertex
and they close into a **loop of wall enclosing it** — a small room, from one
click.

Face-based occupancy cannot do that. It puts walls on cell edges, so the
smallest building is a whole cell and the walls land on the grid instead of
inside it. Two more properties fall out of the same argument, and the tileset
leans on both:

- **Walls cross a cell edge only at its midpoint.** Inside a cell a wall runs
  from an edge midpoint to the centre; both cells sharing an edge agree on the
  midpoint, so walls weld with no socket negotiation at all.
- **Two cells sharing an edge never disagree.** The edge's two grid vertices
  are the same two vertices for both. Consistency is a property of the field,
  not something the solver has to enforce.

A column is a bitmask, one bit per level, so it can have gaps in it — that is
what an arch, a bridge or a tunnel is. Allowing them costs exactly one corner
state, and the reason is worth spelling out. The boundary between a cell and the
one above it carries a surface in two cases rather than one: solid below and air
above is a **roof**, air below and solid above is a **soffit**. Both are drawn
by the *lower* of the two cells, so a corner only ever has to know what is here
and what is above, never what is below. Four states, not eight:

| corner state | meaning | geometry |
|---|---|---|
| air | not inside a building | nothing |
| roof | solid, air above | pitched roof, ridge on the grid vertex |
| body | solid, solid above | interior, carries on upward |
| under | air, solid above | the flat underside of an arch |

Four states on four corners is `4⁴ = 256` structural classes, and every one is
reachable because the four corners are four independent columns. The tileset
enumerates all of them at both ground and upper level, plus window variants,
which is 290 modules — small enough that a 6800-cell town solves in about
0.2 seconds.

The roof surface is continuous across the whole town by construction rather
than by agreement: the ridge sits on the grid vertex and the eave height at the
edge midpoints and cell centre is fixed, and those are precisely the points
shared with neighbours.

**One vertex on the grid boundary can never fill.** A solid shoreline vertex
would need wall along a cell's *outer* edge, where there is no neighbouring cell
to weld to and no side socket that could describe it. `Occupancy` enforces that
as an invariant of the type, so the solver can never be handed a field with no
solution.

### What this leaves WFC to do

Structure, in this model, is decided by the field — so the solver picks
*variants*, which is also how the game works. The block field says what the
buildings are; WFC chooses among the tiles that realise it. Right now that is
the window on each wall panel; the sockets and the tileset are general enough
for roof styles, materials or trim to join it.

The tileset is still self-consistent without a field. Vertical sockets carry
the exact set of solid corners rather than a plain solid/empty flag, so a tower
can only stack where the solid regions actually line up, and running the solver
with open domains still produces valid buildings — just arbitrary ones.

### 70 shapes, 256 orientations, and a socket that had to learn to turn

The 256 classes are 70 shapes under rotation, and a tile is authored as a
rotation class so nobody models the same wall four times. That only works if a
tile's sockets turn with it, and the vertical one could not.

A vertical socket is a base plus a rotation index, or "invariant" for a profile
unchanged by every quarter turn. Neither describes a profile that repeats every
*half* turn — the corner set `0b0101`, say. Turn such a tile by two and it is
the shape it started as, but the index has advanced from 0 to 2 and the socket
refuses a join that welds perfectly well. It is a completeness bug rather than
a soundness one — nothing invalid is ever allowed — and it was in the
geometry-scanning path too, where two-fold symmetry is common in exactly the
tiles people author by hand.

The fix is two extra phase classes for period-2 profiles, which is enough
because such a profile has exactly two orientations and a quarter turn swaps
them. `mask_socket` then satisfies `rotate_v(socket(m), k) == socket(rotate(m,
k))` for all 16 masks and all four turns, which the tests assert directly. With
that, the built-in tileset drops from 81 authored tiles to 24 and expands to
the same 290 modules.

### Which method to use

Triangle pairing is the default. The two are close at small sizes and part
company as the grid grows, because front growth hands Tutte a topology and lets
it find the geometry, and **Tutte compresses toward the centre harder the wider
the patch gets**. The lattice starts uniform, so triangle pairing is flat.
Four seeds each, otherwise at the shipped defaults:

| method | cells | squareness | area spread |
|---|---|---|---|
| triangle pairing | 164 | 0.852 | 10.4% |
| triangle pairing | 965 | 0.847 | 11.8% |
| triangle pairing | 1772 | 0.845 | 12.2% |
| front growth | 119 | 0.874 | 14.2% |
| front growth | 627 | 0.818 | 24.8% |
| front growth | 1155 | 0.811 | 31.1% |

Squareness at a *given* size is close to a tie, and front growth is not simply
worse: it keeps 96% of interior vertices at valence 4 against 79% here, and
valence is the hard ceiling on squareness. If you want a grid that reads as
regular, that is the one to pick. If you want even plot sizes at town scale,
or the Y-junctions that make Townscaper look like Townscaper, take the default.

### Even cells versus square cells

These genuinely compete on an irregular grid, and the `Even Cells` dial is
where you choose. Measured over three seeds at 11 rings:

| Even Cells | area spread | largest / smallest | squareness |
|---|---|---|---|
| 0.0 | 54% | 21x | 0.88 |
| 0.5 *(default)* | 24% | 3.9x | 0.79 |
| 1.0 | 14% | 2.2x | 0.76 |

The reason there is a trade-off at all is worth knowing, because it is not
obvious: **pure shape matching does not merely fail to even out cell areas, it
actively creates the unevenness.** Started from a perfectly uniform layout, it
pulls the grid into a radial gradient of roughly 0.43x area at the centre
against 1.26x at the rim, and settles there however long it runs — 5000
iterations lands in the same place as 1000.

So the area term is a separate force rather than another averaged target, and
that distinction is what makes it work. Averaged targets dilute: a vertex takes
the *mean* of what its incident faces ask for, so a long-wavelength error where
every face pulls the same way largely cancels itself out. Forces add.

### Plot variety: why refinement has to be a chord

`Plot Variety` subdivides cells, and it is a *different* control from `Even
Cells`: it costs no squareness at all (measured 0.89 → 0.91 → 0.92 as it goes
up) but it does not level out cell areas either. The two are separate dials for
separate jobs.

The obvious implementation — pick the big faces and split each into four —
turns out to be impossible, not merely awkward. A quad face whose edges carry
an odd number of hanging nodes cannot be filled with quads at all, since the
boundary of any quad mesh is even (`B = 4F − 2·E_interior`). Requiring every
face to have an *even* number of subdivided edges is exactly the cycle-space
condition on the dual graph, so the conforming refinements of a quad mesh are
precisely its dual cycles: **chords**.

Restricting further to chords that run straight through each face (in by edge
`i`, out by `i+2`) buys the property everything downstream depends on:

- every new vertex has valence 4, and
- **no existing vertex changes valence at all.**

So the 3–5 bound survives by construction, with nothing to repair afterwards. A
chord that turned a corner would add 1 to an original corner and could push a
valence-5 vertex to 6, which is why turning is not allowed.

Chords may cross each other; a face two of them pass through is quartered
rather than halved, and that mix of untouched, halved and quartered cells is
what gives plots their variety. At `1.0` every edge is subdivided, which is
exactly Conway ortho subdivision — every cell quartered, so uniformly smaller
rather than varied.

### Relaxation

Tutte first: pin the boundary to a convex polygon and iterate every interior
vertex to the mean of its neighbours. That fixed point *is* Tutte's barycentric
embedding, so the result is guaranteed crossing-free. Then blend in the
closed-form best-fit square — with corners as complex numbers in
counter-clockwise order,

```
c = (z₀+z₁+z₂+z₃)/4
w = Σₖ zₖ·(−i)ᵏ / 4
targetₖ = c + w·iᵏ
```

which is the exact least-squares square over all translations, rotations and
uniform scales. Winding is load-bearing: feed it a clockwise square and the fit
collapses to a single point. Shape matching is not a convex combination, so it
can fold what Tutte laid out cleanly — hence a signed-area flip guard that
rejects and halves any step that inverts a face.

### WFC on an irregular grid

There is **no global compass**. Cell `c` reaches `c'` through its own local edge
`d`, and `c'` reaches back through a `d'` that is a property of that particular
adjacency, not `(d + 2) % 4`. Two consequences:

- Rotation is part of a module's identity: the solver picks among
  `(tile, rotation)` pairs, and a module's socket on local direction `d` is the
  tile's socket on side `(d − r) % 4`.
- The adjacency table is indexed by **both** directions, `allowed[m][d][d']`.
  The obvious `allowed[m][d]` is silently wrong here.

Local edge 0 of each face is pinned to the half-edge leaving the lowest vertex
id. Without a deterministic choice, the rotation frame reshuffles whenever the
grid is rebuilt and the same seed stops producing the same town.

Domains are `int` bitmasks. Propagation is a plain OR over the domain with a
memo — support counting (AC-4) would need millions of counter entries to speed
up a step that measures under a second. The cheap win is elsewhere: a lazy
minimum-entropy heap, which re-files stale entries rather than dropping them so
every undecided cell stays reachable after a backtrack.

Contradictions back off one decision and then restart with a new seed. An
unsatisfiable tileset is an *authoring* bug, so it is reported with the
offending cell rather than retried forever.

### Three things that had to be learned by running it

All worth knowing if you extend the tileset.

**Boundary sockets belong to the tileset, not the solver.** What lies below
level 0, above the top level, and beyond the grid's rim are part of a tileset's
socket vocabulary. A solver that assumed "air" disagreed with any tileset
expecting solid ground and silently collapsed every town to nothing.

**Socket weights cannot control building height or density.** A column is
settled top-down, because the sky boundary makes the top level the most
constrained cell and the solver takes the most-constrained cell first. The only
free choice is "air or roof?", repeated downward until a roof lands; everything
below is then forced to be building. A body-versus-roof weight never gets
consulted. That is a large part of why shape belongs in the occupancy field
rather than in the tileset's weights — and having it there makes it spatially
coherent and paintable, which is what *Manual Edit* above turned out to be:
storage, an input path and a preview, with nothing to add to the solver and no
validation to write. Two cells sharing an edge read the same two vertex
columns, so a hand-edited field cannot be inconsistent, and the shoreline rule
means it cannot be unsolvable either.

**A variant is only free if it does not change the tile's outline.** The window
is the one thing the solver still chooses, and it stays a free choice only
because the opening stops short of both ends of its wall panel *and* because
the frame is built as an inset ring. Framing it with four full-width quads
leaves the opening's rim half-covered; a 3×3 grid fixes that but splits the
panel's outer edges at the column breaks, so a windowed panel stops meeting the
plain one stacked above it or the one a neighbour picked. A ring keeps the
outline identical to a plain panel's, and the mesh welds shut whatever the
solver chooses. The tests assert exactly that, on the assembled town: the only
edges used once are where a wall meets the terrain it stands on.

## Layout

```
__init__.py            bl_info + register; the only file that must see bpy
blender_manifest.toml  Blender 4.2+ extension metadata
core/                  pure stdlib, no bpy — the whole algorithm, unit tested
  halfedge.py            planar map; rejects inconsistent winding on add_face
  occupancy.py           the corner-state model: field, sockets, 70 shapes
  tripair.py             triangle pairing + ortho subdivision (the default)
  frontgrow.py           ring-formulation advancing front
  relax.py               Tutte + best-fit-square + area force + flip guard
  refine.py              chord insertion, for mixed plot sizes
  lattice.py             quad prisms and their neighbour graph
  sockets.py             the s/f and rotation-index conventions
  tileset.py             rotation expansion, adjacency compilation
  wfc.py                 the solver
  profile.py             sockets derived from tile cross-sections
  deform.py              unit cube → irregular prism, into flat arrays
  builtin_tiles.py       the procedural tileset, keyed off corner states
  occupancy_preview.py   quarter-cell massing for the hand-painted field
  svg.py                 previews without Blender
adapters/              everything that touches bpy
  occupancy_store.py     the painted field: mesh attributes and a grid fingerprint
  ops_paint.py           editing that field, and the preview object
tests/                 pytest; excluded from the shipped zip
tilesets/default.json  the built-in tileset, exported
docs/shapes_sheet.py   regenerates docs/shapes.svg, the modelling reference
docs/blender-check.md  what to verify in Blender, and what to expect
```

Every internal import is relative and preferences use `__package__`, because
the package is named `bl_ext.<repo>.townscaper_wfc` as an extension and
`<folder>` as a legacy add-on. An absolute `import core` would pass under
pytest and break as an extension; a test asserts against it.

## If a generator ever misbehaves

Neither has in testing, and both `generate()` functions validate their own
output and reseed on failure rather than handing a broken mesh downstream where
it would surface as a baffling tileset or relaxation bug.

- Front growth: 60 seeds × 10 rings, zero invariant violations.
- Triangle pairing: 80 configurations across sizes 2–14, coastlines 0–1 and
  four seeds each, zero violations. The repair pass is the part most likely to
  need attention if something does go wrong; `pair_triangles(..., repair=False)`
  isolates it, and the test suite uses exactly that to check the bound really
  is violated without it.

Both validate topology, interior valence and the Gauss–Bonnet index before
returning. Since these are theorems rather than heuristics, a failure means a
construction bug, not an unlucky seed.

## Licence

GPL-3.0-or-later.
