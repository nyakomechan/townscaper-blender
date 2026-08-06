"""The town at the shipped defaults, pinned face for face.

The corner-state model gained a fourth state so that a column can have air
under it -- tunnels and arches.  Every existing town is built from columns that
start at the ground, and for those the new model must be *exactly* the old one:
``above_mask`` and ``body_mask`` coincide when a column is solid from level 0
up, so the sockets, the keys and the geometry all have to come out unchanged.

That is a claim about numbers, so it is pinned as numbers.  These were measured
on the commit before the fourth state existed.  A change here means either a
deliberate change to the built-in tiles -- in which case update the table and
say so in the message -- or that the generalisation leaked into the ordinary
case, which is the bug this file exists to catch.
"""

import collections

import pytest

from core import builtin_tiles, occupancy, tripair
from core.deform import assemble
from core.lattice import CellLattice
from core.relax import normalize, square_relax
from core.wfc import Solver

#: seed -> (faces, vertices, loops, {material: faces})
EXPECTED = {
    1: (13887, 13230, 53606, {0: 10158, 1: 1942, 2: 839, 3: 948}),
    2: (13584, 12865, 52350, {0: 9822, 1: 1986, 2: 860, 3: 916}),
    3: (13889, 13144, 53586, {0: 10156, 1: 1970, 2: 849, 3: 914}),
}


def shipped_town(seed):
    """The whole pipeline on the defaults ``adapters/props.py`` declares."""
    mesh = tripair.generate(
        rings=8,
        seed=seed,
        edge=1.0,
        share=tripair.share_for_irregularity(0.35),
        coast=0.35,
    )
    square_relax(mesh, iters=150, target_edge=1.0)
    normalize(mesh, edge=1.0)

    lattice = CellLattice(mesh, levels=8, level_height=1.0)
    tileset = builtin_tiles.build_tileset(window_share=0.45)
    field = occupancy.generate(
        lattice, seed=seed, density=0.35, mean_height=3.0, variation=1.0, smoothing=4
    )
    solver = Solver(
        lattice,
        tileset,
        seed=seed,
        initial=builtin_tiles.initial_domains(lattice, tileset, occupancy=field),
        attempts=6,
    )
    for _ in solver.run():
        pass
    return assemble(lattice, tileset, solver.result)


@pytest.mark.parametrize("seed", sorted(EXPECTED))
def test_the_shipped_town_is_unchanged(seed):
    faces, vertices, loops, materials = EXPECTED[seed]
    arrays = shipped_town(seed)
    assert (arrays.num_faces, arrays.num_vertices, arrays.num_loops) == (
        faces,
        vertices,
        loops,
    )
    assert dict(collections.Counter(arrays.materials)) == materials


def test_a_ground_up_column_never_reaches_for_the_new_state():
    """The state that makes tunnels possible must not appear without one.

    ``occupancy.generate`` fills from the ground, so every corner is one of the
    three states that existed before, and the keys it asks the tileset for are
    the same 81.
    """
    mesh = tripair.generate(rings=5, seed=1, edge=1.0)
    square_relax(mesh, iters=50, target_edge=1.0)
    lattice = CellLattice(mesh, levels=6, level_height=1.0)
    field = occupancy.generate(lattice, seed=1, density=0.5, mean_height=3.0)

    seen = set()
    for face in range(lattice.num_faces):
        for level in range(lattice.levels):
            seen.update(field.corner_states(face, level))
    assert occupancy.CORNER_UNDER not in seen
