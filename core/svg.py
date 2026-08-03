"""SVG dump of a base grid, for eyeballing the generator without Blender.

Run as a module::

    python -m core.svg --seed 3 --rings 10 -o grid.svg

Interior vertices are tinted by valence so irregularities are visible at a
glance: valence 3 blue, 4 unmarked, 5 red.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .halfedge import HalfEdgeMesh

VALENCE_COLORS = {3: "#3b7dd8", 5: "#d8433b"}


def mesh_to_svg(
    mesh: HalfEdgeMesh,
    size: int = 900,
    margin: int = 20,
    show_valence: bool = True,
    title: Optional[str] = None,
) -> str:
    minx, miny, maxx, maxy = mesh.bounds()
    span = max(maxx - minx, maxy - miny) or 1.0
    scale = (size - 2 * margin) / span
    off_x = margin - minx * scale
    height = maxy - miny

    def px(v: int) -> str:
        # Flip Y so the SVG matches the maths orientation rather than mirroring it.
        x = mesh.vx[v] * scale + off_x
        y = (height - (mesh.vy[v] - miny)) * scale + margin
        return "%.2f,%.2f" % (x, y)

    parts: List[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d">' % (size, size, size, size),
        '<rect width="100%%" height="100%%" fill="#f6f4ef"/>',
        '<g fill="#e6e0d4" stroke="#4a4a4a" stroke-width="1" stroke-linejoin="round">',
    ]
    for f in range(mesh.num_faces):
        pts = " ".join(px(v) for v in mesh.face_vertices(f))
        parts.append('<polygon points="%s"/>' % pts)
    parts.append("</g>")

    if show_valence:
        on_boundary = set(mesh.boundary_vertices())
        parts.append("<g>")
        for v in range(mesh.num_vertices):
            if v in on_boundary:
                continue
            color = VALENCE_COLORS.get(mesh.valence(v))
            if color is None:
                continue
            x, y = px(v).split(",")
            parts.append('<circle cx="%s" cy="%s" r="3.5" fill="%s"/>' % (x, y, color))
        parts.append("</g>")

    if title:
        parts.append(
            '<text x="%d" y="%d" font-family="monospace" font-size="14" '
            'fill="#333">%s</text>' % (margin, size - margin // 2, title)
        )
    parts.append("</svg>")
    return "\n".join(parts)


#: Base colours per material slot, matching the add-on's defaults.
MATERIAL_COLORS = (
    (0.86, 0.82, 0.74),  # wall
    (0.55, 0.24, 0.20),  # roof
    (0.62, 0.66, 0.52),  # ground
    (0.18, 0.28, 0.36),  # window
)

_ISO_COS = 0.8660254037844387  # cos(30 degrees)
_ISO_SIN = 0.5


def town_to_svg(
    arrays,
    size: int = 1000,
    margin: int = 24,
    title: Optional[str] = None,
) -> str:
    """Isometric painter's-algorithm render of an assembled town.

    Enough to check the generator's output without opening Blender: whether
    buildings sit on the ground, whether roofs cap them, whether walls line up.
    """
    faces = []
    for index in range(arrays.num_faces):
        corners = [arrays.vertex(i) for i in arrays.face(index)]
        depth = sum(p[0] + p[1] + p[2] for p in corners) / len(corners)
        faces.append((depth, index, corners))
    faces.sort(key=lambda item: item[0])

    projected = [
        [((p[0] - p[1]) * _ISO_COS, (p[0] + p[1]) * _ISO_SIN - p[2]) for p in corners]
        for _, _, corners in faces
    ]
    if not projected:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d"/>' % (size, size)

    xs = [p[0] for poly in projected for p in poly]
    ys = [p[1] for poly in projected for p in poly]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    scale = (size - 2 * margin) / span
    off_x = margin - min(xs) * scale
    off_y = margin - min(ys) * scale

    parts: List[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d">' % (size, size, size, size),
        '<rect width="100%%" height="100%%" fill="#eef1f4"/>',
    ]
    for (_, index, corners), poly in zip(faces, projected):
        slot = arrays.materials[index] if arrays.materials else 0
        base = MATERIAL_COLORS[slot % len(MATERIAL_COLORS)]
        shade = _lambert(corners)
        color = "#%02x%02x%02x" % tuple(
            max(0, min(255, int(channel * shade * 255))) for channel in base
        )
        points = " ".join("%.2f,%.2f" % (x * scale + off_x, y * scale + off_y) for x, y in poly)
        parts.append('<polygon points="%s" fill="%s"/>' % (points, color))

    if title:
        parts.append(
            '<text x="%d" y="%d" font-family="monospace" font-size="15" '
            'fill="#333">%s</text>' % (margin, size - margin // 2, title)
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _lambert(corners: List[tuple]) -> float:
    """Flat shading factor from the face normal, with a fixed key light."""
    if len(corners) < 3:
        return 1.0
    ax, ay, az = corners[0]
    bx, by, bz = corners[1]
    cx, cy, cz = corners[2]
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = (nx * nx + ny * ny + nz * nz) ** 0.5
    if length < 1e-12:
        return 1.0
    # Light from the upper front-left, and shade both sides equally so a
    # back-facing polygon does not come out black.
    dot = abs((nx * -0.4 + ny * -0.5 + nz * 0.77) / length)
    return 0.55 + 0.45 * dot


def describe(mesh: HalfEdgeMesh) -> str:
    hist = dict(sorted(mesh.valence_histogram().items()))
    interior = sum(hist.values())
    regular = hist.get(4, 0)
    share = (100.0 * regular / interior) if interior else 0.0
    return (
        "vertices=%d faces=%d boundary=%d\n"
        "interior valence histogram: %s  (valence-4 share %.1f%%)\n"
        "Gauss-Bonnet index: %d (must be 4)"
        % (
            mesh.num_vertices,
            mesh.num_faces,
            len(mesh.boundary_vertices()),
            hist,
            share,
            mesh.gauss_bonnet(),
        )
    )


def main(argv: Optional[List[str]] = None) -> int:
    from . import tripair
    from .frontgrow import generate, weights_for_irregularity
    from .relax import (
        area_stats,
        normalize,
        pulls_for_uniformity,
        relax,
        square_relax,
        squareness,
    )

    ap = argparse.ArgumentParser(description="Dump a generated base grid as SVG.")
    ap.add_argument("--method", choices=("tripair", "front"), default="tripair",
                    help="tripair pairs triangles of a hex lattice; front grows rings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rings", type=int, default=8)
    ap.add_argument("--coast", type=float, default=0.35,
                    help="tripair only: how far the outline leaves the bare hexagon")
    ap.add_argument("--irregularity", type=float, default=0.35,
                    help="share of valence 3 and 5 vertices")
    ap.add_argument("--density", type=float, default=1.0,
                    help="front only: ring circumference scale")
    ap.add_argument("--no-relax", action="store_true")
    ap.add_argument("--tutte-iters", type=int, default=300)
    ap.add_argument("--square-iters", type=int, default=200)
    ap.add_argument("--uniformity", type=float, default=0.5,
                    help="0 favours square cells, 1 favours equal areas")
    ap.add_argument("--plot-variety", type=float, default=0.0,
                    help="fraction of grid chords to subdivide along, for mixed plot sizes")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--town", action="store_true", help="solve a town and render it isometrically")
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--town-seed", type=int, default=None)
    ap.add_argument("--build-density", type=float, default=0.35,
                    help="share of grid vertices that are inside a building")
    ap.add_argument("--windows", type=float, default=0.45,
                    help="share of wall panels that get a window")
    ap.add_argument("--mean-height", type=float, default=3.0)
    ap.add_argument("-o", "--out", default="grid.svg")
    args = ap.parse_args(argv)

    size_pull, area_pull = pulls_for_uniformity(args.uniformity)
    if args.method == "tripair":
        mesh = tripair.generate(
            rings=args.rings,
            seed=args.seed,
            share=tripair.share_for_irregularity(args.irregularity),
            coast=args.coast,
        )
        if not args.no_relax:
            # Tutte is skipped: the lattice embedding is already fold-free, and
            # pinning the boundary to a circle would erase the coastline.
            square_relax(mesh, iters=args.square_iters, size_pull=size_pull,
                         area_pull=area_pull, target_edge=1.0)
            normalize(mesh, 1.0)
    else:
        mesh = generate(
            rings=args.rings,
            seed=args.seed,
            density=args.density,
            valence_weights=weights_for_irregularity(args.irregularity),
        )
        if not args.no_relax:
            relax(
                mesh,
                tutte_iters=args.tutte_iters,
                square_iters=args.square_iters,
                uniformity=args.uniformity,
            )

    if args.plot_variety > 0.0:
        from .refine import refine

        plain = mesh.num_faces
        mesh = refine(mesh, amount=args.plot_variety, seed=args.seed, mode="widest")
        square_relax(
            mesh,
            iters=args.square_iters,
            size_pull=size_pull,
            area_pull=area_pull,
            target_edge=1.0,
        )
        normalize(mesh, 1.0)
        print("plot variety: %d cells split into %d" % (plain, mesh.num_faces))

    print(describe(mesh))
    print("inverted faces: %d" % len(mesh.check_geometry()))
    mean_sq, min_sq = squareness(mesh)
    print("squareness: mean %.3f  min %.3f" % (mean_sq, min_sq))
    _, area_cv, area_ratio = area_stats(mesh)
    print("cell area: spread %.1f%%  largest/smallest %.1fx" % (area_cv * 100.0, area_ratio))

    if args.town:
        svg = _render_town(mesh, args)
    else:
        title = "%s seed=%d rings=%d faces=%d" % (
            args.method,
            args.seed,
            args.rings,
            mesh.num_faces,
        )
        svg = mesh_to_svg(mesh, size=args.size, title=title)

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(svg)
    print("wrote %s" % args.out)
    return 0


def _render_town(mesh: HalfEdgeMesh, args) -> str:
    from . import occupancy
    from .builtin_tiles import build_tileset, initial_domains
    from .deform import assemble
    from .lattice import CellLattice
    from .wfc import Solver

    town_seed = args.seed if args.town_seed is None else args.town_seed
    lattice = CellLattice(mesh, levels=args.levels)
    tileset = build_tileset(window_share=args.windows)
    field = occupancy.generate(
        lattice,
        seed=town_seed,
        density=args.build_density,
        mean_height=args.mean_height,
    )
    solver = Solver(
        lattice,
        tileset,
        seed=town_seed,
        initial=initial_domains(lattice, tileset, occupancy=field),
    )
    result = solver.solve()
    arrays = assemble(lattice, tileset, result)
    stats = field.stats()
    print(
        "town: %d cells, %d modules, %d faces, %d restarts"
        % (lattice.num_cells, tileset.num_modules, arrays.num_faces, solver.attempt_used)
    )
    print(
        "occupancy: %d/%d vertices filled (%.0f%%), mean height %.1f, %d cells built on"
        % (
            stats["solid_vertices"],
            mesh.num_vertices,
            stats["vertex_share"] * 100.0,
            stats["mean_height"],
            stats["built_faces"],
        )
    )
    title = "seed=%d town=%d rings=%d levels=%d faces=%d" % (
        args.seed,
        town_seed,
        args.rings,
        args.levels,
        arrays.num_faces,
    )
    return town_to_svg(arrays, size=args.size, title=title)


if __name__ == "__main__":
    sys.exit(main())
