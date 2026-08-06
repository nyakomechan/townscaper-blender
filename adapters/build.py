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


def build_mesh(
    name: str,
    arrays: MeshArrays,
    materials: Sequence[bpy.types.Material] = (),
    face_ints: Optional[dict] = None,
) -> bpy.types.Mesh:
    """Create a mesh datablock from flat arrays.

    Materials and any per-face attributes are assigned here rather than by the
    caller afterwards, because ``validate()`` may drop faces and there is no way
    to recover which ones once it has -- see :func:`apply_materials`.
    """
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

    apply_materials(mesh, arrays, materials)
    apply_face_ints(mesh, arrays, face_ints)

    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)
    return mesh


def apply_face_ints(
    mesh: bpy.types.Mesh,
    arrays: MeshArrays,
    face_ints: Optional[dict],
) -> None:
    """Attach per-face integer attributes, before ``validate()``.

    Exactly the same rule as :func:`apply_materials`, and for exactly the same
    reason: ``validate()`` removes faces from the middle of the array and
    ``foreach_set`` silently keeps the front of an over-long sequence, so an
    attribute written afterwards would be quietly off by however many faces it
    dropped.  These attributes are how a click on the massing finds the block
    it hit, so being off by a few would be worse than not having them.
    """
    if not face_ints or not arrays.num_faces:
        return
    if len(mesh.polygons) != arrays.num_faces:
        raise ValueError(
            "face attributes must be assigned before validate(): mesh has %d "
            "faces, arrays have %d" % (len(mesh.polygons), arrays.num_faces)
        )
    for name, values in face_ints.items():
        if len(values) != arrays.num_faces:
            raise ValueError(
                "face attribute %r has %d values for %d faces"
                % (name, len(values), arrays.num_faces)
            )
        attribute = mesh.attributes.new(name, "INT", "FACE")
        attribute.data.foreach_set("value", list(values))


def apply_materials(
    mesh: bpy.types.Mesh,
    arrays: MeshArrays,
    materials: Sequence[bpy.types.Material],
) -> None:
    """Attach material slots and assign the per-face indices.

    **Call this before ``validate()``, never after.**  ``validate()`` removes
    faces it does not like -- coincident ones, above all -- and it removes
    them from the middle of the array, so afterwards face *i* of the mesh is
    no longer face *i* of ``arrays``.  Assigning then puts every material past
    the first removal on the wrong face, and ``foreach_set`` does not object:
    handed a sequence longer than the collection it silently keeps the front
    of it.  Assigned beforehand, the indices are ordinary face attributes and
    ``validate()`` carries them along with whatever it keeps.

    The length check below is what makes that ordering a rule rather than a
    convention.  It cannot fire from inside :func:`build_mesh`; it is there so
    that a future caller who reverses the order finds out immediately.
    """
    if not materials or not arrays.num_faces:
        return
    if len(mesh.polygons) != arrays.num_faces:
        raise ValueError(
            "materials must be assigned before validate(): mesh has %d faces, "
            "arrays have %d" % (len(mesh.polygons), arrays.num_faces)
        )
    limit = len(materials) - 1
    for material in materials:
        mesh.materials.append(material)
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


def set_shading(mesh: bpy.types.Mesh, smooth: bool) -> None:
    """Shade every face flat or smooth, on either side of the 4.1 move.

    4.1 put face shading in a ``sharp_face`` boolean attribute and left
    ``polygon.use_smooth`` as a read-only view of its negation, so
    ``foreach_set("use_smooth", ...)`` became a silent no-op there: the
    checkbox did nothing in either position.

    Flat has to be written out rather than left to the default, which is why
    this runs unconditionally.  A mesh built from scratch carries no
    ``sharp_face`` attribute at all, and an *absent* attribute reads as
    smooth -- so on 4.1 and later the untouched default is the wrong one, and
    a town nobody asked to smooth came out fully smoothed.
    """
    if not mesh.polygons:
        return
    if hasattr(mesh, "shade_smooth"):  # 4.1 and later
        if smooth:
            mesh.shade_smooth()
        else:
            mesh.shade_flat()
    else:  # 4.0 and earlier, where use_smooth is the real storage
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
    mesh.update()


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
    set_shading(mesh, shade_smooth)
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
