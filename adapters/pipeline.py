"""Glue between the scene settings and the pure-Python core.

Kept separate from the operators so the operators stay thin and the parameter
translation is in one readable place.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..core import builtin_tiles, occupancy, tripair
from ..core.frontgrow import generate, weights_for_irregularity
from ..core.halfedge import HalfEdgeMesh
from ..core.lattice import CellLattice
from ..core.occupancy import Occupancy
from ..core.refine import refine
from ..core.relax import (
    area_stats,
    normalize,
    pulls_for_uniformity,
    relax,
    square_relax,
    squareness,
)
from ..core.tileset import Tileset

MATERIAL_COLORS = (
    ("TWFC Wall", (0.86, 0.82, 0.74, 1.0)),
    ("TWFC Roof", (0.55, 0.24, 0.20, 1.0)),
    ("TWFC Ground", (0.62, 0.66, 0.52, 1.0)),
    ("TWFC Window", (0.18, 0.28, 0.36, 1.0)),
    ("TWFC Soffit", (0.68, 0.64, 0.57, 1.0)),
)


def build_grid(settings) -> Tuple[HalfEdgeMesh, dict]:
    """Build and relax the base grid.  Returns the mesh and a stats dict."""
    size_pull, area_pull = pulls_for_uniformity(settings.uniformity)

    if getattr(settings, "grid_method", "TRIPAIR") == "TRIPAIR":
        mesh = tripair.generate(
            rings=settings.rings,
            seed=settings.seed,
            edge=settings.edge,
            share=tripair.share_for_irregularity(settings.irregularity),
            coast=getattr(settings, "coast", 0.35),
        )
        # No Tutte here.  The lattice already hands over a fold-free, nearly
        # uniform embedding, and pinning the boundary to a circle would throw
        # away the coastline along with it.
        square_relax(
            mesh,
            iters=settings.relax_square,
            size_pull=size_pull,
            area_pull=area_pull,
            target_edge=settings.edge,
        )
        normalize(mesh, edge=settings.edge)
    else:
        mesh = generate(
            rings=settings.rings,
            seed=settings.seed,
            edge=settings.edge,
            density=settings.density_shape,
            valence_weights=weights_for_irregularity(settings.irregularity),
        )
        relax(
            mesh,
            tutte_iters=settings.relax_tutte,
            square_iters=settings.relax_square,
            uniformity=settings.uniformity,
            edge=settings.edge,
        )

    variety = getattr(settings, "plot_variety", 0.0)
    plain_faces = mesh.num_faces
    if variety > 0.0:
        mesh = refine(mesh, amount=variety, seed=settings.seed, mode="widest")
        # Only the square pass here: re-running Tutte would throw away the
        # layout just relaxed and start over from a circle.  The new vertices
        # sit on existing edges and at face centroids, so nothing is folded to
        # begin with and the flip guard covers the rest.
        square_relax(
            mesh,
            iters=settings.relax_square,
            size_pull=size_pull,
            area_pull=area_pull,
            target_edge=settings.edge,
        )
        normalize(mesh, edge=settings.edge)

    mean, worst = squareness(mesh)
    _, area_cv, area_ratio = area_stats(mesh)
    histogram = mesh.valence_histogram()
    interior = sum(histogram.values()) or 1
    return mesh, {
        "faces": mesh.num_faces,
        "vertices": mesh.num_vertices,
        "split_faces": mesh.num_faces - plain_faces,
        "squareness": mean,
        "worst_squareness": worst,
        "area_cv": area_cv,
        "area_ratio": area_ratio,
        "regular_share": histogram.get(4, 0) / interior,
        "inverted": len(mesh.check_geometry()),
    }


def build_lattice(mesh: HalfEdgeMesh, settings) -> CellLattice:
    return CellLattice(mesh, levels=settings.levels, level_height=settings.level_height)


def builtin_tileset(settings) -> Tileset:
    return builtin_tiles.build_tileset(window_share=settings.window_share)


def build_occupancy(
    lattice: CellLattice,
    settings,
    painted: Optional[Sequence[int]] = None,
) -> Occupancy:
    """Which vertex columns are inside a building -- the town's actual design.

    ``painted`` is the hand-edited field: an explicit height per vertex, or -1
    to leave that vertex to the generator.  It is laid *over* the procedural
    field rather than replacing it, which is what makes the two coexist -- a
    square somebody cleared stays cleared while Density still decides the rest
    of the town.  Nothing here has to check the result, because every write
    goes through ``set_height`` and clamping the shoreline and the storey
    ceiling is that method's job.

    Under ``painted_only`` the generator is not run at all and the field starts
    empty, so a vertex left on Auto comes out as ground.  Setting Density to 0
    would reach the same town, but not the same way round: it makes the
    generator produce nothing rather than saying not to ask it, and it costs
    you the density you had set to go back to.
    """
    if getattr(settings, "painted_only", False):
        field = Occupancy(lattice)
    else:
        field = occupancy.generate(
            lattice,
            seed=settings.town_seed,
            density=settings.build_density,
            mean_height=settings.mean_height,
            variation=settings.height_variation,
            smoothing=settings.height_smoothing,
        )
    if painted is None:
        return field
    if len(painted) != field.num_vertices:
        raise ValueError(
            "the painted field has %d entries, this grid has %d vertices"
            % (len(painted), field.num_vertices)
        )
    for vertex, height in enumerate(painted):
        if height >= 0:
            field.set_height(vertex, height)
    return field


def initial_domains(
    lattice: CellLattice,
    tileset: Tileset,
    settings,
    field: Optional[Occupancy] = None,
) -> List[int]:
    """Domains with the boundary conditions and, if there is one, the field.

    The same call serves both tileset sources: pinning is keyed off the tiles'
    own corner-state tags, so a hand-modelled collection that declares them
    gets exactly the behaviour the built-in tiles do.
    """
    return builtin_tiles.initial_domains(lattice, tileset, occupancy=field)


def describe_grid(stats: dict) -> str:
    return (
        "%d cells%s, %.0f%% regular, squareness %.2f, area spread %.1fx"
        % (
            stats["faces"],
            " (+%d split)" % stats["split_faces"] if stats.get("split_faces") else "",
            stats["regular_share"] * 100.0,
            stats["squareness"],
            stats["area_ratio"],
        )
    )
