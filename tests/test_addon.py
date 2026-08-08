"""Load the add-on with a stubbed ``bpy`` and check its packaging.

Blender is not available here, but most of what breaks an add-on breaks at
import time -- a mistyped module path, a missing name, a class that fails to
register.  A small ``bpy`` stub catches all of those.

The package is loaded under a synthetic name on purpose.  Blender names it
``bl_ext.<repo>.townscaper_wfc`` as an extension and just ``<folder>`` as a
legacy add-on, so any absolute intra-package import would pass under pytest and
break in one of those two.  Loading it under a third, arbitrary name proves the
imports really are relative.
"""

import ast
import importlib.util
import sys
import tomllib
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "twfc_under_test"


# -- a bpy good enough to import against ------------------------------------


def _make_bpy():
    bpy = types.ModuleType("bpy")

    class _Prop:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def _prop_factory(*_args, **kwargs):
        return _Prop(**kwargs)

    props = types.ModuleType("bpy.props")
    for name in (
        "BoolProperty", "EnumProperty", "FloatProperty", "IntProperty",
        "PointerProperty", "StringProperty", "CollectionProperty",
        "FloatVectorProperty",
    ):
        setattr(props, name, _prop_factory)

    types_mod = types.ModuleType("bpy.types")
    for name in (
        "PropertyGroup", "Operator", "Panel", "Scene", "Object", "Collection",
        "Material", "Mesh", "AddonPreferences", "WindowManager",
    ):
        setattr(types_mod, name, type(name, (), {}))

    registered = []

    utils = types.ModuleType("bpy.utils")
    utils.register_class = registered.append
    utils.unregister_class = lambda cls: registered.remove(cls)

    path = types.ModuleType("bpy.path")
    path.abspath = lambda p: p

    data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda n: None, get=lambda n: None, remove=lambda m: None),
        objects=types.SimpleNamespace(new=lambda n, m: None, get=lambda n: None),
        materials=types.SimpleNamespace(new=lambda n: None, get=lambda n: None),
    )

    ops = types.SimpleNamespace(twfc=types.SimpleNamespace())

    bpy.props = props
    bpy.types = types_mod
    bpy.utils = utils
    bpy.path = path
    bpy.data = data
    bpy.ops = ops
    bpy._registered = registered
    return bpy, props, types_mod, utils, path


@pytest.fixture
def addon(monkeypatch):
    bpy, props, types_mod, utils, path = _make_bpy()
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "bpy.props", props)
    monkeypatch.setitem(sys.modules, "bpy.types", types_mod)
    monkeypatch.setitem(sys.modules, "bpy.utils", utils)
    monkeypatch.setitem(sys.modules, "bpy.path", path)

    spec = importlib.util.spec_from_file_location(
        PACKAGE, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, PACKAGE, module)
    spec.loader.exec_module(module)
    yield module
    for name in list(sys.modules):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            del sys.modules[name]


# -- import and registration ------------------------------------------------


def test_the_addon_imports(addon):
    assert addon.bl_info["name"] == "Townscaper WFC"
    assert callable(addon.register)
    assert callable(addon.unregister)


def test_register_and_unregister_round_trip(addon):
    import bpy

    addon.register()
    assert bpy._registered, "nothing registered"
    count = len(bpy._registered)
    addon.unregister()
    assert not bpy._registered, "%d classes left registered" % len(bpy._registered)
    assert count > 8


def test_every_adapter_module_loads(addon):
    for name in (
        "props", "build", "pipeline", "ops_grid", "ops_paint", "ops_solve",
        "ops_tileset", "ui", "socket_scan", "occupancy_store",
    ):
        importlib.import_module("%s.adapters.%s" % (PACKAGE, name))


def test_operators_have_unique_idnames(addon):
    from importlib import import_module

    seen = set()
    for name in ("ops_grid", "ops_paint", "ops_solve", "ops_tileset"):
        module = import_module("%s.adapters.%s" % (PACKAGE, name))
        for cls in module.CLASSES:
            assert cls.bl_idname.startswith("twfc.")
            assert cls.bl_idname not in seen
            seen.add(cls.bl_idname)


def test_panels_share_one_category(addon):
    from importlib import import_module

    ui = import_module("%s.adapters.ui" % PACKAGE)
    for cls in ui.CLASSES:
        assert cls.bl_category == "Townscaper WFC"
        assert cls.bl_space_type == "VIEW_3D"


def test_panel_parents_exist(addon):
    from importlib import import_module

    ui = import_module("%s.adapters.ui" % PACKAGE)
    ids = {cls.bl_idname for cls in ui.CLASSES}
    for cls in ui.CLASSES:
        parent = getattr(cls, "bl_parent_id", None)
        if parent:
            assert parent in ids


# -- the core/adapter split -------------------------------------------------


def _core_sources():
    return sorted((ROOT / "core").glob("*.py"))


def test_core_never_imports_bpy():
    """The split is what lets the solver be tested without Blender."""
    offenders = []
    for path in _core_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[0] in {"bpy", "bmesh", "mathutils"} for a in node.names):
                    offenders.append(path.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in {"bpy", "bmesh", "mathutils"}:
                    offenders.append(path.name)
    assert offenders == []


def test_core_uses_only_the_standard_library():
    """No numpy in core, or the test suite stops running on a bare Python."""
    allowed = {
        "math", "random", "hashlib", "heapq", "json", "argparse", "sys", "os",
        "typing", "dataclasses", "collections", "itertools", "functools",
        "__future__",
    }
    for path in _core_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for name in names:
                assert name in allowed, "%s imports %s" % (path.name, name)


def test_adapters_import_core_relatively():
    """An absolute `import core` passes here and breaks as an extension."""
    for path in sorted((ROOT / "adapters").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in {"core", "adapters"}:
                    assert node.level > 0, "%s imports %s absolutely" % (path.name, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in {"core", "adapters"}


def test_preferences_would_use_package_not_name():
    """__name__ differs from __package__ for an extension; only the latter works."""
    for path in sorted((ROOT / "adapters").glob("*.py")) + [ROOT / "__init__.py"]:
        source = path.read_text(encoding="utf-8")
        assert "addons[__name__]" not in source


# -- the PEP 563 trap -------------------------------------------------------


def _declares_properties(tree):
    """Class-body annotations whose annotation is a call, i.e. bpy properties."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
                    if isinstance(stmt.annotation, ast.Call):
                        yield node.name, stmt.target.id


def test_property_modules_do_not_postpone_annotations():
    """``from __future__ import annotations`` silently empties the whole UI.

    Blender declares properties as class annotations and reads them straight
    back out of ``__annotations__`` at registration.  Under PEP 563 every one
    of them is the *string* ``"IntProperty(...)"`` rather than the property
    object, and ``register_class`` skips whatever is not a property -- so the
    add-on installs cleanly, registers without error, and comes up with panels
    that raise on the first ``layout.prop``.  Nothing else catches this.
    """
    for path in sorted((ROOT / "adapters").glob("*.py")) + [ROOT / "__init__.py"]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        declared = list(_declares_properties(tree))
        if not declared:
            continue
        postponed = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        assert not postponed, "%s declares %d properties (%s, ...) but postpones annotations" % (
            path.name,
            len(declared),
            declared[0][1],
        )


def test_registered_properties_survive_as_objects(addon):
    """The runtime half of the check above, on the classes actually registered."""
    from importlib import import_module

    props = import_module("%s.adapters.props" % PACKAGE)
    for cls in props.CLASSES:
        annotations = getattr(cls, "__annotations__", {})
        assert annotations, "%s registers no properties at all" % cls.__name__
        strings = [name for name, value in annotations.items() if isinstance(value, str)]
        assert strings == [], "%s: %s would not register" % (cls.__name__, strings)


def test_every_setting_the_ui_draws_actually_exists(addon):
    """A panel naming a property that is not declared raises at draw time."""
    from importlib import import_module

    props = import_module("%s.adapters.props" % PACKAGE)
    declared = set(props.TWFC_Settings.__annotations__)
    declared |= set(props.TWFC_TileSettings.__annotations__)

    tree = ast.parse((ROOT / "adapters" / "ui.py").read_text(encoding="utf-8"))
    drawn = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "prop" and len(node.args) >= 2:
            name = node.args[1]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                drawn.add(name.value)
    assert drawn, "found no layout.prop() calls to check"
    assert drawn <= declared, "ui.py draws undeclared settings: %s" % sorted(drawn - declared)


# -- packaging --------------------------------------------------------------


def test_manifest_has_every_required_key():
    with open(ROOT / "blender_manifest.toml", "rb") as handle:
        manifest = tomllib.load(handle)
    required = {
        "schema_version", "id", "version", "name", "tagline", "maintainer",
        "type", "license", "blender_version_min",
    }
    assert required <= set(manifest)
    assert manifest["type"] == "add-on"


def test_no_manifest_key_is_empty():
    """The schema rejects a present-but-empty key; omit optional ones instead."""
    with open(ROOT / "blender_manifest.toml", "rb") as handle:
        manifest = tomllib.load(handle)
    for key, value in manifest.items():
        if key == "build":
            continue
        assert value != "" and value != [], "%s is empty" % key


def test_manifest_licence_is_an_spdx_list():
    with open(ROOT / "blender_manifest.toml", "rb") as handle:
        manifest = tomllib.load(handle)
    assert isinstance(manifest["license"], list)
    assert all(entry.startswith("SPDX:") for entry in manifest["license"])


def test_build_excludes_the_test_suite():
    with open(ROOT / "blender_manifest.toml", "rb") as handle:
        manifest = tomllib.load(handle)
    patterns = manifest["build"]["paths_exclude_pattern"]
    assert "/tests/" in patterns
    assert "__pycache__/" in patterns


def test_manifest_and_bl_info_agree_on_the_version():
    with open(ROOT / "blender_manifest.toml", "rb") as handle:
        manifest = tomllib.load(handle)
    source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    bl_info = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "bl_info":
            bl_info = ast.literal_eval(node.value)
    assert bl_info is not None
    assert ".".join(str(p) for p in bl_info["version"]) == manifest["version"]


def test_legacy_bl_info_is_present_for_old_blender():
    """4.2+ reads the manifest and ignores this; 4.1 and older need it."""
    source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    assert "bl_info" in source
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "bl_info":
            info = ast.literal_eval(node.value)
            assert info["blender"] < (4, 2, 0)
            return
    pytest.fail("bl_info not found")


# -- shading, which moved house in 4.1 --------------------------------------


class _FakePolygons(list):
    def __init__(self, count):
        super().__init__(range(count))
        self.foreach_set_calls = []

    def foreach_set(self, name, values):
        self.foreach_set_calls.append((name, list(values)))


class _ModernMesh:
    """4.1 and later: shading is a ``sharp_face`` attribute behind these two."""

    def __init__(self, faces=4):
        self.polygons = _FakePolygons(faces)
        self.shaded = []
        self.updated = 0

    def shade_smooth(self):
        self.shaded.append("smooth")

    def shade_flat(self):
        self.shaded.append("flat")

    def update(self):
        self.updated += 1


class _LegacyMesh:
    """4.0 and earlier, where ``use_smooth`` really is the storage."""

    def __init__(self, faces=4):
        self.polygons = _FakePolygons(faces)
        self.updated = 0

    def update(self):
        self.updated += 1


@pytest.fixture
def builder(addon):
    return importlib.import_module("%s.adapters.build" % PACKAGE)


# -- materials, which must be assigned before validate() --------------------


class _FakeMaterialMesh:
    """Just enough mesh to watch ``apply_materials`` write material indices."""

    def __init__(self, faces):
        self.polygons = _FakePolygons(faces)
        self.materials = []


class _FakeArrays:
    def __init__(self, materials):
        self.materials = list(materials)
        self.num_faces = len(self.materials)


def _assigned(mesh):
    """The material indices written, as plain ints -- numpy may be in the way."""
    (name, values), = mesh.polygons.foreach_set_calls
    assert name == "material_index"
    return [int(v) for v in values]


def test_materials_land_on_the_faces_they_belong_to(builder):
    mesh = _FakeMaterialMesh(4)
    builder.apply_materials(mesh, _FakeArrays([0, 3, 1, 2]), ["w", "r", "g", "n"])
    assert mesh.materials == ["w", "r", "g", "n"]
    assert _assigned(mesh) == [0, 3, 1, 2]


def test_assigning_materials_after_validate_is_refused(builder):
    """The bug this guard exists for.

    ``validate()`` drops faces from the middle of the array, so afterwards
    face *i* of the mesh is not face *i* of the arrays -- and ``foreach_set``
    accepts the over-long sequence without complaint, quietly shifting every
    material past the first removal onto the wrong face.
    """
    mesh = _FakeMaterialMesh(2)  # validate() took one away
    with pytest.raises(ValueError, match="before validate"):
        builder.apply_materials(mesh, _FakeArrays([0, 1, 2]), ["w", "r", "g"])
    assert mesh.polygons.foreach_set_calls == []


def test_material_indices_are_clamped_to_the_slots_that_exist(builder):
    mesh = _FakeMaterialMesh(3)
    builder.apply_materials(mesh, _FakeArrays([-1, 0, 9]), ["w", "r"])
    assert _assigned(mesh) == [0, 0, 1]


def test_no_materials_leaves_the_mesh_alone(builder):
    mesh = _FakeMaterialMesh(3)
    builder.apply_materials(mesh, _FakeArrays([0, 1, 0]), [])
    assert mesh.materials == []
    assert mesh.polygons.foreach_set_calls == []


@pytest.mark.parametrize("smooth,wanted", [(True, "smooth"), (False, "flat")])
def test_shading_is_written_out_in_both_positions(builder, smooth, wanted):
    """Neither position of the checkbox may be left to the default.

    A mesh built from scratch has no ``sharp_face`` attribute, and an absent
    one reads as *smooth* -- so flat has to be asked for as deliberately as
    smooth.  Leaving it out shipped fully smoothed towns.
    """
    mesh = _ModernMesh()
    builder.set_shading(mesh, smooth)
    assert mesh.shaded == [wanted]
    assert mesh.polygons.foreach_set_calls == [], "use_smooth is a no-op from 4.1 on"


@pytest.mark.parametrize("smooth", [True, False])
def test_shading_falls_back_to_use_smooth_before_4_1(builder, smooth):
    mesh = _LegacyMesh()
    builder.set_shading(mesh, smooth)
    assert mesh.polygons.foreach_set_calls == [("use_smooth", [smooth] * 4)]
    assert mesh.updated == 1


def test_shading_leaves_an_empty_mesh_alone(builder):
    mesh = _ModernMesh(faces=0)
    builder.set_shading(mesh, True)
    assert mesh.shaded == []
    assert mesh.updated == 0


# -- the pipeline, driven by the settings the UI actually declares ----------


def _settings_from_defaults(props, **overrides):
    """A stand-in scene settings object built from the declared defaults.

    Reading the defaults off the ``PropertyGroup`` rather than hard-coding them
    means these tests exercise what a fresh scene really hands the pipeline,
    and a default that the pipeline cannot cope with fails here.
    """
    values = {}
    for name, prop in props.TWFC_Settings.__annotations__.items():
        values[name] = prop.kwargs.get("default")
    values.update(overrides)
    return types.SimpleNamespace(**values)


@pytest.fixture
def pipeline(addon):
    return importlib.import_module("%s.adapters.pipeline" % PACKAGE)


@pytest.fixture
def defaults(addon):
    return importlib.import_module("%s.adapters.props" % PACKAGE)


@pytest.mark.parametrize("method", ["TRIPAIR", "FRONT"])
def test_build_grid_runs_on_the_shipped_defaults(pipeline, defaults, method):
    cfg = _settings_from_defaults(defaults, grid_method=method, rings=5)
    mesh, stats = pipeline.build_grid(cfg)
    assert mesh.check_all() == []
    assert stats["faces"] == mesh.num_faces
    assert stats["inverted"] == 0
    assert 0.0 < stats["squareness"] <= 1.0
    assert stats["split_faces"] == 0  # plot_variety defaults to off


@pytest.mark.parametrize("method", ["TRIPAIR", "FRONT"])
def test_build_grid_honours_plot_variety(pipeline, defaults, method):
    cfg = _settings_from_defaults(
        defaults, grid_method=method, rings=5, plot_variety=0.4
    )
    mesh, stats = pipeline.build_grid(cfg)
    assert mesh.check_all() == []
    assert stats["split_faces"] > 0


def test_build_grid_defaults_to_triangle_pairing(pipeline, defaults):
    """An old scene, saved before the setting existed, must still generate."""
    cfg = _settings_from_defaults(defaults, rings=5)
    del cfg.grid_method
    mesh, _ = pipeline.build_grid(cfg)
    assert mesh.check_all() == []


def test_the_two_methods_give_different_grids(pipeline, defaults):
    a, _ = pipeline.build_grid(_settings_from_defaults(defaults, grid_method="TRIPAIR", rings=5))
    b, _ = pipeline.build_grid(_settings_from_defaults(defaults, grid_method="FRONT", rings=5))
    assert a.num_faces != b.num_faces


def test_triangle_pairing_beats_front_growth_on_even_cells(pipeline, defaults):
    """The measurement behind making it the default.

    Squareness is a near tie at these sizes and is deliberately not asserted:
    front growth keeps 96% of its vertices at valence 4 against 79% here, and
    valence is what caps squareness.  Even cell areas are the real difference.
    """
    _, pair = pipeline.build_grid(
        _settings_from_defaults(defaults, grid_method="TRIPAIR", rings=6)
    )
    _, front = pipeline.build_grid(
        _settings_from_defaults(defaults, grid_method="FRONT", rings=8)
    )
    assert pair["area_cv"] < front["area_cv"]
    assert pair["area_ratio"] < front["area_ratio"]


def test_triangle_pairing_holds_its_quality_as_the_grid_grows(pipeline, defaults):
    """Where the two methods really part company.

    Front growth hands Tutte a topology and lets it find the geometry, and
    Tutte compresses toward the centre harder the wider the patch gets -- its
    area spread runs 14% at 119 cells to 31% at 1155.  The lattice starts
    uniform, so this method is flat: 10% at 164 cells, 12% at 1772.
    """
    small = pipeline.build_grid(
        _settings_from_defaults(defaults, grid_method="TRIPAIR", rings=4)
    )[1]
    large = pipeline.build_grid(
        _settings_from_defaults(defaults, grid_method="TRIPAIR", rings=10)
    )[1]
    assert large["faces"] > 5 * small["faces"]
    assert large["area_cv"] < small["area_cv"] * 1.5
    assert large["squareness"] > small["squareness"] - 0.05


def test_a_town_solves_on_a_triangle_paired_grid(pipeline, defaults):
    cfg = _settings_from_defaults(defaults, grid_method="TRIPAIR", rings=4, levels=5)
    mesh, _ = pipeline.build_grid(cfg)
    lattice = pipeline.build_lattice(mesh, cfg)
    tileset = pipeline.builtin_tileset(cfg)
    field = pipeline.build_occupancy(lattice, cfg)
    domains = pipeline.initial_domains(lattice, tileset, cfg, field)

    solver_module = importlib.import_module("%s.core.wfc" % PACKAGE)
    solver = solver_module.Solver(
        lattice, tileset, seed=cfg.town_seed, initial=domains, attempts=cfg.attempts
    )
    result = solver.solve()
    assert len(result) == lattice.num_cells


# -- hand-modelled tiles under the occupancy field --------------------------


class _FakeTileSettings:
    def __init__(self, corner_states="", level="BOTH", **kwargs):
        self.corner_states = corner_states
        self.level = level
        self.weight = kwargs.get("weight", 1.0)
        self.rotations = kwargs.get("rotations", "ALL")
        self.tags = kwargs.get("tags", "")
        self.exclude = kwargs.get("exclude", False)
        self.override_sockets = False
        self.sides = self.up = self.down = ""


class _FakeObject:
    """Just enough of a Blender object for the scanner."""

    def __init__(self, name, verts, faces, settings=None):
        self.name = name
        self.twfc_tile = settings if settings is not None else _FakeTileSettings()
        self._mesh = (verts, faces, [0] * len(faces))
        self.material_slots = []


def _hand_modelled_collection(addon):
    """One object per shape a person would actually model.

    The two silent classes are left out on purpose: they draw nothing, so no
    object could stand for them and the scanner has to supply them itself.
    Each object serves both storeys, which is the default.
    """
    core_occupancy = importlib.import_module("%s.core.occupancy" % PACKAGE)
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)

    objects = []
    for states in core_occupancy.rotation_classes():
        mesh = builtin.cell_mesh(states, ground=False)
        if mesh.is_empty:
            continue
        objects.append(
            _FakeObject(
                "tile_%s" % core_occupancy.format_states(states),
                list(mesh.verts),
                [list(f) for f in mesh.faces],
            )
        )
    return objects


@pytest.fixture
def scanner(addon, monkeypatch):
    scan = importlib.import_module("%s.adapters.socket_scan" % PACKAGE)
    build_mod = importlib.import_module("%s.adapters.build" % PACKAGE)

    def fake_iter(collection):
        return list(collection)

    def fake_evaluated(context, obj):
        return obj._mesh

    monkeypatch.setattr(build_mod, "iter_mesh_objects", fake_iter)
    monkeypatch.setattr(build_mod, "evaluated_mesh", fake_evaluated)
    return scan


def test_the_modelled_shapes_cover_every_orientation(addon, scanner):
    """The payoff: one mesh per shape, the tileset supplies the rest."""
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)
    objects = _hand_modelled_collection(addon)
    assert len(objects) == 68  # one mesh per shape that has any geometry

    tileset = scanner.scan_collection(
        None, objects, ground=builtin.GROUND, sky=builtin.SKY, rim=builtin.RIM
    )
    assert builtin.is_occupancy_keyed(tileset)
    assert builtin.missing_shapes(tileset) == []
    assert builtin.missing_keys(tileset) == []
    assert tileset.validate() == []


def test_the_scanner_supplies_the_two_shapes_nobody_can_model(addon, scanner):
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)
    core_occupancy = importlib.import_module("%s.core.occupancy" % PACKAGE)

    tileset = scanner.scan_collection(
        None,
        _hand_modelled_collection(addon),
        ground=builtin.GROUND,
        sky=builtin.SKY,
        rim=builtin.RIM,
    )
    supplied = {
        core_occupancy.format_states((core_occupancy.CORNER_AIR,) * 4),
        core_occupancy.format_states((core_occupancy.CORNER_BODY,) * 4),
    }
    names = {t.name for t in tileset.tiles}
    assert supplied <= names
    assert {n + "g" for n in supplied} <= names


def test_one_object_can_serve_both_storeys(addon, scanner):
    """The default, and what keeps the count at 22 objects rather than 44."""
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    obj = _FakeObject("tile_RAAA", verts, [[0, 1, 2, 3]])
    tileset = scanner.scan_collection(None, [obj])
    from_object = [t for t in tileset.tiles if t.name.startswith("tile_RAAA")]
    assert {t.name for t in from_object} == {"tile_RAAA", "tile_RAAA.ground"}
    assert {"ground" in t.tags for t in from_object} == {True, False}
    # one mesh, shared
    assert from_object[0].mesh.faces == from_object[1].mesh.faces


def test_a_tile_can_be_restricted_to_one_storey(addon, scanner):
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    for level, expected in (("UPPER", {False}), ("GROUND", {True})):
        obj = _FakeObject(
            "tile_RAAA", verts, [[0, 1, 2, 3]], _FakeTileSettings(level=level)
        )
        tileset = scanner.scan_collection(None, [obj])
        made = [t for t in tileset.tiles if t.name.startswith("tile_RAAA")]
        assert len(made) == 1
        assert {"ground" in t.tags for t in made} == expected


def test_a_tile_takes_its_states_from_its_name(addon, scanner):
    core_occupancy = importlib.import_module("%s.core.occupancy" % PACKAGE)
    obj = _FakeObject("wall_RAAA", [(0.0, 0.0, 0.0)], [])
    states = scanner.corner_states_of(obj, obj.twfc_tile)
    assert states == core_occupancy.parse_states("RAAA")


def test_an_explicit_field_beats_the_name(addon, scanner):
    core_occupancy = importlib.import_module("%s.core.occupancy" % PACKAGE)
    obj = _FakeObject("wall_RAAA", [], [], _FakeTileSettings(corner_states="BBAA"))
    assert scanner.corner_states_of(obj, obj.twfc_tile) == core_occupancy.parse_states("BBAA")


def test_a_malformed_states_field_is_rejected_by_name(addon, scanner):
    obj = _FakeObject("tile", [], [], _FakeTileSettings(corner_states="nope"))
    with pytest.raises(scanner.ScanError, match="tile"):
        scanner.corner_states_of(obj, obj.twfc_tile)


def test_a_collection_declaring_no_states_stays_an_ordinary_tileset(addon, scanner):
    """Nothing changes for a tileset that never opts in."""
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    objects = [_FakeObject("plain_wall", verts, [[0, 1, 2, 3]])]
    tileset = scanner.scan_collection(None, objects)
    assert not builtin.is_occupancy_keyed(tileset)


def test_a_hand_modelled_town_solves_from_the_field(addon, scanner, pipeline, defaults):
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)
    wfc = importlib.import_module("%s.core.wfc" % PACKAGE)

    cfg = _settings_from_defaults(defaults, rings=4, levels=5)
    tileset = scanner.scan_collection(
        None,
        _hand_modelled_collection(addon),
        ground=builtin.GROUND,
        sky=builtin.SKY,
        rim=builtin.RIM,
    )
    mesh, _ = pipeline.build_grid(cfg)
    lattice = pipeline.build_lattice(mesh, cfg)
    field = pipeline.build_occupancy(lattice, cfg)
    domains = pipeline.initial_domains(lattice, tileset, cfg, field)
    assert all(domains), "the field asked for a shape the collection does not have"

    solver = wfc.Solver(lattice, tileset, seed=cfg.town_seed, initial=domains, attempts=1)
    result = solver.solve()
    assert len(result) == lattice.num_cells
    assert solver.attempt_used == 0


def test_a_gap_in_the_collection_is_reported_rather_than_hidden(addon, scanner):
    builtin = importlib.import_module("%s.core.builtin_tiles" % PACKAGE)
    objects = [o for o in _hand_modelled_collection(addon) if o.name != "tile_RAAA"]
    tileset = scanner.scan_collection(
        None, objects, ground=builtin.GROUND, sky=builtin.SKY, rim=builtin.RIM
    )
    gaps = builtin.missing_shapes(tileset)
    assert gaps, "a missing shape went unnoticed"
    assert "RAAA" in {shape for shape, _ in gaps}
    assert "still to model" in scanner.describe(tileset)


# -- the hand-edited occupancy field ----------------------------------------


@pytest.fixture
def store(addon):
    return importlib.import_module("%s.adapters.occupancy_store" % PACKAGE)


class _FakeGridMesh:
    """Just enough Mesh for the attribute reads: named POINT attributes and a
    vertex count to size the buffer from."""

    class _Attribute:
        def __init__(self, values):
            self.data_type = "INT"
            self.domain = "POINT"
            self.data = self
            self._values = list(values)

        def foreach_get(self, _name, sequence):
            sequence[:] = self._values

    def __init__(self, count, attributes):
        self.vertices = [None] * count
        self.attributes = {
            name: self._Attribute(values) for name, values in attributes.items()
        }


def _paint_lattice(levels=6):
    from core.halfedge import quad_grid
    from core.lattice import CellLattice

    return CellLattice(quad_grid(6, 6), levels=levels)


def _moved(value):
    return value + 1 if isinstance(value, int) else value + 0.1


#: Everything ``pipeline.build_grid`` reads whichever method is selected.
GRID_SETTINGS = (
    "grid_method", "seed", "rings", "edge", "irregularity",
    "uniformity", "plot_variety", "relax_square",
)


def test_the_grid_key_answers_to_every_setting_the_grid_is_built_from(store, defaults):
    """A key that missed one would hand a stale field to the solver in silence."""
    key = store.grid_key(_settings_from_defaults(defaults))
    for name in GRID_SETTINGS:
        value = getattr(_settings_from_defaults(defaults), name)
        moved = "FRONT" if name == "grid_method" else _moved(value)
        assert store.grid_key(_settings_from_defaults(defaults, **{name: moved})) != key, name


def test_the_grid_key_ignores_settings_that_move_no_vertex(store, defaults):
    """Storeys and density change the town, not the grid.  Invalidating paint
    over them would make the feature unusable."""
    key = store.grid_key(_settings_from_defaults(defaults))
    for name in ("levels", "level_height", "town_seed", "build_density", "window_share"):
        value = _moved(getattr(_settings_from_defaults(defaults), name))
        assert store.grid_key(_settings_from_defaults(defaults, **{name: value})) == key, name


def test_the_grid_key_ignores_the_other_methods_settings(store, defaults):
    """Spread does nothing under Triangle Pairing, and Coastline nothing under
    Front Growth -- so neither may cost anyone their paint."""
    for method, mine, theirs in (
        ("TRIPAIR", "coast", "density_shape"),
        ("FRONT", "density_shape", "coast"),
    ):
        base = store.grid_key(_settings_from_defaults(defaults, grid_method=method))
        same = _settings_from_defaults(defaults, grid_method=method, **{theirs: 1.9})
        different = _settings_from_defaults(defaults, grid_method=method, **{mine: 0.9})
        assert store.grid_key(same) == base, theirs
        assert store.grid_key(different) != base, mine


def test_painting_fills_from_the_ground_to_the_height_it_is_given(store):
    columns = [store.AUTO] * 4
    assert store.apply(columns, None, [1, 2], "SET", 5, 8) == 2
    assert columns == [store.AUTO, 0b11111, 0b11111, store.AUTO]


def test_painting_leaves_the_shoreline_alone(store):
    """Occupancy clamps it to 0 regardless, so writing it would only make the
    attribute disagree with the town it produces."""
    heights = [store.AUTO] * 3
    assert store.apply(heights, [True, False, True], [0, 1, 2], "SET", 4, 8) == 2
    assert heights[1] == store.AUTO


def test_raising_takes_an_auto_vertex_out_of_auto_at_one_storey(store):
    heights = [store.AUTO]
    store.apply(heights, None, [0], "ADD", 7, 8)
    assert heights == [1]


def test_lowering_stops_at_the_ground_rather_than_at_auto(store):
    heights = [1]
    store.apply(heights, None, [0], "SUB", 0, 8)
    assert heights == [0]
    assert store.apply(heights, None, [0], "SUB", 0, 8) == 0


def test_painting_clamps_to_the_storey_ceiling(store):
    columns = [0]
    store.apply(columns, None, [0], "SET", 99, 8)
    assert columns == [0b11111111]


def test_auto_is_the_only_way_back_to_the_generator(store):
    """Empty and Auto have to stay distinct, which is the whole point of the
    sentinel: one says "nothing here", the other says "you decide"."""
    heights = [0b1111]
    store.apply(heights, None, [0], "CLEAR", 0, 8)
    assert heights == [0]
    assert store.count_painted(heights) == 1
    store.apply(heights, None, [0], "AUTO", 0, 8)
    assert heights == [store.AUTO]
    assert store.count_painted(heights) == 0


def test_apply_counts_only_the_vertices_it_moved(store):
    columns = [0b111, 0b111]
    assert store.apply(columns, None, [0, 1], "SET", 3, 8) == 0


def test_raising_and_lowering_leave_a_hole_where_it_is(store):
    """Whole-column edits work on the top of the stack.  Reaching into the
    middle is what the Block brush is for, and if Raise closed a tunnel on the
    way past it would be impossible to make a taller arch."""
    columns = [0b1101]
    store.apply(columns, None, [0], "ADD", 0, 8)
    assert columns == [0b11101]
    store.apply(columns, None, [0], "SUB", 0, 8)
    store.apply(columns, None, [0], "SUB", 0, 8)
    assert columns == [0b0101]


def test_a_block_can_be_put_anywhere_up_the_column(store):
    columns = [store.AUTO]
    assert store.set_block(columns, None, 0, 3, True, 8)
    assert columns == [0b1000]  # and the vertex is no longer Auto
    assert store.set_block(columns, None, 0, 0, True, 8)
    assert columns == [0b1001]


def test_taking_a_block_out_of_the_middle_is_how_a_tunnel_is_made(store):
    columns = [0b1111]
    assert store.set_block(columns, None, 0, 0, False, 8)
    assert columns == [0b1110]
    assert store.set_block(columns, None, 0, 2, False, 8)
    assert columns == [0b1010]


def test_a_block_that_changes_nothing_reports_nothing(store):
    columns = [0b101]
    assert not store.set_block(columns, None, 0, 0, True, 8)
    assert not store.set_block(columns, None, 0, 1, False, 8)


def test_a_block_off_the_lattice_or_on_the_shoreline_is_refused(store):
    columns = [0, 0]
    assert not store.set_block(columns, None, 0, 8, True, 8)
    assert not store.set_block(columns, None, 0, -1, True, 8)
    assert not store.set_block(columns, [False, True], 0, 0, True, 8)
    assert columns == [0, 0]


def test_a_grid_painted_before_columns_were_masks_is_converted(store):
    """The shipped format held a storey count.  A height of 3 and a mask of 3
    are different columns, so the two cannot share an attribute name and the
    old one has to be read as what it was."""
    mesh = _FakeGridMesh(4, {store.LEGACY_HEIGHT: [-1, 0, 3, 5]})
    assert store.read_columns(mesh) == [store.AUTO, 0, 0b111, 0b11111]


def test_the_new_attribute_wins_when_both_are_present(store):
    mesh = _FakeGridMesh(2, {store.COLUMN: [0b101, -1], store.LEGACY_HEIGHT: [9, 9]})
    assert store.read_columns(mesh) == [0b101, store.AUTO]


def test_a_grid_with_no_field_at_all_reads_as_none(store):
    assert store.read_columns(_FakeGridMesh(3, {})) is None


def test_apply_ignores_vertices_that_are_not_on_this_grid(store):
    heights = [store.AUTO]
    assert store.apply(heights, None, [-1, 5], "SET", 2, 8) == 0


def test_an_unpainted_grid_generates_exactly_what_it_always_did(pipeline, defaults):
    """The sentinel has to be inert, or every scene saved before painting
    existed would come back a different town."""
    lat = _paint_lattice()
    cfg = _settings_from_defaults(defaults)
    plain = pipeline.build_occupancy(lat, cfg)
    auto = pipeline.build_occupancy(lat, cfg, [-1] * lat.mesh.num_vertices)
    assert auto.column == plain.column


def test_paint_overrides_only_the_vertices_it_names(pipeline, defaults):
    lat = _paint_lattice()
    cfg = _settings_from_defaults(defaults)
    plain = pipeline.build_occupancy(lat, cfg)
    target = lat.mesh.interior_vertices()[0]
    painted = [-1] * lat.mesh.num_vertices
    painted[target] = 0b1101  # a column with a hole in it

    field = pipeline.build_occupancy(lat, cfg, painted)
    assert field.column[target] == 0b1101
    assert [c for v, c in enumerate(field.column) if v != target] == [
        c for v, c in enumerate(plain.column) if v != target
    ]


def test_paint_cannot_fill_the_shoreline(pipeline, defaults):
    lat = _paint_lattice()
    shore = lat.mesh.boundary_vertices()[0]
    painted = [-1] * lat.mesh.num_vertices
    painted[shore] = 4
    field = pipeline.build_occupancy(lat, _settings_from_defaults(defaults), painted)
    assert field.height(shore) == 0


def test_paint_is_clamped_to_the_storey_count(pipeline, defaults):
    """Lowering Levels must not invalidate paint, so the attribute keeps the
    taller value and the clamp happens here."""
    lat = _paint_lattice(levels=3)
    target = lat.mesh.interior_vertices()[0]
    painted = [-1] * lat.mesh.num_vertices
    painted[target] = 0b111101  # reaches above a three-storey lattice
    field = pipeline.build_occupancy(lat, _settings_from_defaults(defaults, levels=3), painted)
    assert field.column[target] == 0b101


def test_the_overlay_refuses_a_field_of_the_wrong_size(pipeline, defaults):
    """The fingerprint should have caught this already; it is the second net."""
    lat = _paint_lattice()
    with pytest.raises(ValueError, match="vertices"):
        pipeline.build_occupancy(lat, _settings_from_defaults(defaults), [-1] * 3)


def test_painted_only_leaves_the_generator_out_entirely(pipeline, defaults):
    lat = _paint_lattice()
    target = lat.mesh.interior_vertices()[0]
    painted = [-1] * lat.mesh.num_vertices
    painted[target] = 0b1000  # one block, three storeys up, hanging on nothing

    field = pipeline.build_occupancy(
        lat, _settings_from_defaults(defaults, painted_only=True), painted
    )
    assert field.solid_vertices() == [target]
    assert field.column[target] == 0b1000


def test_painted_only_with_nothing_painted_gives_a_bare_town(pipeline, defaults):
    """A legitimate thing to ask for, and the operator's report says so rather
    than letting it read as a failed solve."""
    lat = _paint_lattice()
    cfg = _settings_from_defaults(defaults, painted_only=True)
    assert pipeline.build_occupancy(lat, cfg).solid_vertices() == []


def test_painted_only_ignores_the_settings_it_greys_out(pipeline, defaults):
    lat = _paint_lattice()
    fields = [
        pipeline.build_occupancy(
            lat,
            _settings_from_defaults(
                defaults, painted_only=True, build_density=density, mean_height=height
            ),
        ).column
        for density, height in ((0.9, 8.0), (0.1, 1.0))
    ]
    assert fields[0] == fields[1]


def test_a_scene_saved_before_painted_only_existed_still_generates(pipeline, defaults):
    cfg = _settings_from_defaults(defaults)
    del cfg.painted_only
    assert pipeline.build_occupancy(_paint_lattice(), cfg).solid_vertices()


def test_the_addon_module_survives_without_blender():
    """Importing outside Blender must not explode; only register() may."""
    sys.modules.pop("bpy", None)
    spec = importlib.util.spec_from_file_location(
        "twfc_no_bpy", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["twfc_no_bpy"] = module
    try:
        spec.loader.exec_module(module)
        assert module.bpy is None
        with pytest.raises(RuntimeError, match="Blender"):
            module.register()
    finally:
        for name in list(sys.modules):
            if name == "twfc_no_bpy" or name.startswith("twfc_no_bpy."):
                del sys.modules[name]
