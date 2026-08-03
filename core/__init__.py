"""Pure-Python core for the Townscaper-style town generator.

Nothing in this package may import ``bpy``.  The whole point of the split is
that the interesting algorithms -- grid generation, relaxation, and the WFC
solver -- can be exercised by pytest without Blender anywhere in sight.

Submodules import each other relatively (``from .halfedge import ...``) so the
package works both as ``core`` under pytest and as
``bl_ext.<repo>.<id>.core`` when installed as a Blender extension.
"""
