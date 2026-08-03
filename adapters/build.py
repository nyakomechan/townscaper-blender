"""Push assembled mesh arrays into Blender datablocks.

All the geometry maths lives in :mod:`core.deform`, which has no ``bpy``
dependency and is unit tested.  What is left here is the datablock plumbing.

Vertices go in through ``foreach_set`` on flat sequences.  ``from_pydata``
would work too -- it calls ``foreach_set`` under the hood -- but it first
flattens nested tuples, and the core already emits flat arrays.  ``bmesh`` is
avoided entirely: it exists for topological editing, and its per-element
Python objects are much slower for bulk construction.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import bpy

from ..core.deform import MeshArrays

try:  # Bundled with blender.org builds, but not part of the documented API.
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def _buffer(values: Sequence[float], dtype: str):
    """A sequence ``foreach_set`` can consume, using numpy when it is there."""
    if _np is None:
        return values
    return _np.asarray(values, dtype=dtype)


def build_mesh(name: str, arrays: MeshArrays) -> bpy.types.Mesh:
    """Create a mesh datablock from flat arrays."""
    problems = arrays.check()
    if problems:
        raise ValueError("malformed mesh arrays: %s" % "; ".join(problems[:3]))

    mesh = bpy.data.meshes.new(name)
    if arrays.is_empty:
        return mesh

    mesh.vertices.add(arrays.num_vertices)
    mesh.loops.add(arrays.num_loops)
    mesh.polygons.add(arrays.num_faces)

    mesh.vertices.foreach_set("co", _buffer(arrays.coords, "f4"))
    mesh.loops.foreach_set("vertex_index", _buffer(arrays.loop_verts, "i4"))
    mesh.polygons.foreach_set("loop_start", _buffer(arrays.loop_starts, "i4"))
    mesh.polygons.foreach_set("loop_total", _buffer(arrays.loop_totals, "i4"))

    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)
    return mesh


def apply_materials(
    mesh: bpy.types.Mesh,
    arrays: MeshArrays,
    materials: Sequence[bpy.types.Material],
) -> None:
    """Attach material slots and assign the per-face indices."""
    if not materials:
        return
    for material in materials:
        mesh.materials.append(material)
    if arrays.num_faces:
        limit = len(materials) - 1
        indices = [min(limit, max(0, i)) for i in arrays.materials]
        mesh.polygons.foreach_set("material_index", _buffer(indices, "i4"))


def ensure_material(name: str, color: Tuple[float, float, float, float]) -> bpy.types.Material:
    """Fetch or create a simple principled material."""
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        principled = material.node_tree.nodes.get("Principled BSDF")
        if principled is not None:
            principled.inputs["Base Color"].default_value = color
            if "Roughness" in principled.inputs:
                principled.inputs["Roughness"].default_value = 0.75
    material.diffuse_color = color
    return material


def replace_object(
    context,
    name: str,
    mesh: bpy.types.Mesh,
    shade_smooth: bool = False,
) -> bpy.types.Object:
    """Create ``name``, or swap the mesh of the existing object of that name.

    Reusing the object keeps the user's transform, modifiers and selection
    across a regenerate, which is the whole point of iterating on a seed.
    """
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type != "MESH":
        obj = None

    if obj is None:
        obj = bpy.data.objects.new(name, mesh)
        context.scene.collection.objects.link(obj)
    else:
        old = obj.data
        obj.data = mesh
        if old is not None and old.users == 0:
            bpy.data.meshes.remove(old)

    mesh.name = name
    if shade_smooth and mesh.polygons:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
    return obj


def select_only(context, obj: bpy.types.Object) -> None:
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def iter_mesh_objects(collection: Optional[bpy.types.Collection]) -> Iterable[bpy.types.Object]:
    if collection is None:
        return []
    return [obj for obj in collection.all_objects if obj.type == "MESH"]


def evaluated_mesh(context, obj: bpy.types.Object) -> Tuple[List[Tuple[float, float, float]], List[List[int]], List[int]]:
    """Read an object's evaluated geometry in its own local space.

    Modifiers are applied first, so a tile built with a mirror or array reads
    the same way the viewport shows it.
    """
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        verts = [tuple(v.co) for v in mesh.vertices]
        faces = [list(p.vertices) for p in mesh.polygons]
        materials = [p.material_index for p in mesh.polygons]
    finally:
        evaluated.to_mesh_clear()
    return verts, faces, materials
