"""Glue between the scene settings and the pure-Python core.

Kept separate from the operators so the operators stay thin and the parameter
translation is in one readable place.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..core import builtin_tiles
from ..core.frontgrow import generate, weights_for_irregularity
from ..core.halfedge import HalfEdgeMesh
from ..core.lattice import CellLattice
from ..core.relax import area_stats, relax, squareness
from ..core.tileset import Tileset

MATERIAL_COLORS = (
    ("TWFC Wall", (0.86, 0.82, 0.74, 1.0)),
    ("TWFC Roof", (0.55, 0.24, 0.20, 1.0)),
    ("TWFC Ground", (0.62, 0.66, 0.52, 1.0)),
    ("TWFC Window", (0.18, 0.28, 0.36, 1.0)),
)


def build_grid(settings) -> Tuple[HalfEdgeMesh, dict]:
    """Grow and relax the base grid.  Returns the mesh and a stats dict."""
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
    mean, worst = squareness(mesh)
    _, area_cv, area_ratio = area_stats(mesh)
    histogram = mesh.valence_histogram()
    interior = sum(histogram.values()) or 1
    return mesh, {
        "faces": mesh.num_faces,
        "vertices": mesh.num_vertices,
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
    return builtin_tiles.build_tileset(
        roof_eagerness=settings.roof_eagerness,
        window_share=settings.window_share,
        cohesion=settings.cohesion,
    )


def height_caps(lattice: CellLattice, settings) -> List[int]:
    return builtin_tiles.height_field(
        lattice,
        seed=settings.town_seed,
        density=settings.build_density,
        mean_height=settings.mean_height,
        variation=settings.height_variation,
        smoothing=settings.height_smoothing,
    )


def initial_domains(
    lattice: CellLattice,
    tileset: Tileset,
    settings,
    caps: Optional[Sequence[int]] = None,
) -> List[int]:
    from ..core.wfc import build_initial_domains

    return build_initial_domains(lattice, tileset, max_level=caps)


def describe_grid(stats: dict) -> str:
    return (
        "%d cells, %.0f%% regular, squareness %.2f, area spread %.1fx"
        % (
            stats["faces"],
            stats["regular_share"] * 100.0,
            stats["squareness"],
            stats["area_ratio"],
        )
    )
