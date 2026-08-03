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
    off_y = margin - miny * scale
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
    from .frontgrow import generate
    from .relax import relax, squareness

    ap = argparse.ArgumentParser(description="Dump a generated base grid as SVG.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rings", type=int, default=8)
    ap.add_argument("--density", type=float, default=1.0, help="ring circumference scale")
    ap.add_argument("--no-relax", action="store_true")
    ap.add_argument("--tutte-iters", type=int, default=300)
    ap.add_argument("--square-iters", type=int, default=120)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("-o", "--out", default="grid.svg")
    args = ap.parse_args(argv)

    mesh = generate(rings=args.rings, seed=args.seed, density=args.density)
    if not args.no_relax:
        relax(mesh, tutte_iters=args.tutte_iters, square_iters=args.square_iters)

    print(describe(mesh))
    print("inverted faces: %d" % len(mesh.check_geometry()))
    mean_sq, min_sq = squareness(mesh)
    print("squareness: mean %.3f  min %.3f" % (mean_sq, min_sq))

    title = "seed=%d rings=%d faces=%d" % (args.seed, args.rings, mesh.num_faces)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(mesh_to_svg(mesh, size=args.size, title=title))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
