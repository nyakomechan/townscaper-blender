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
    for name in ("props", "build", "pipeline", "ops_grid", "ops_solve", "ops_tileset", "ui", "socket_scan"):
        importlib.import_module("%s.adapters.%s" % (PACKAGE, name))


def test_operators_have_unique_idnames(addon):
    from importlib import import_module

    seen = set()
    for name in ("ops_grid", "ops_solve", "ops_tileset"):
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
