"""Everything that touches ``bpy``.

The split is load-bearing rather than stylistic: :mod:`core` stays importable
on a bare Python install, so the grid generator, the WFC solver and the mesh
assembly can all be unit tested with no Blender anywhere.  Nothing in this
package may be imported from ``core``.

Registration order matters -- properties first, since the panels reference
them.
"""

from __future__ import annotations

from . import ops_grid, ops_paint, ops_solve, ops_tileset, props, ui

MODULES = (props, ops_grid, ops_paint, ops_solve, ops_tileset, ui)


def register() -> None:
    for module in MODULES:
        module.register()


def unregister() -> None:
    for module in reversed(MODULES):
        module.unregister()
