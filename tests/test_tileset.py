import json

import pytest

from core.sockets import (
    AIR_H,
    AIR_V,
    FLIPPED,
    NORMAL,
    HSocket,
    VSocket,
    h_compatible,
    v_compatible,
)
from core.tileset import Tile, TileMesh, Tileset, air_tile, tile_from_dict, tile_to_dict

WALL = HSocket(1)
ROOF = HSocket(2)
FLOOR = VSocket(1)


def tile(name, sides, up=AIR_V, down=AIR_V, weight=1.0, rotations=(0, 1, 2, 3), tags=()):
    return Tile(
        name=name,
        sides=sides,
        up=up,
        down=down,
        weight=weight,
        rotations=rotations,
        tags=frozenset(tags),
    )


# -- tiles ------------------------------------------------------------------


def test_tile_needs_four_sides():
    with pytest.raises(ValueError, match="4 side"):
        Tile(name="x", sides=(AIR_H, AIR_H, AIR_H))


def test_tile_weight_must_be_positive():
    with pytest.raises(ValueError, match="weight"):
        tile("x", (AIR_H,) * 4, weight=0.0)


def test_tileset_needs_a_tile():
    with pytest.raises(ValueError):
        Tileset([])


def test_tile_mesh_materials_must_match_faces():
    with pytest.raises(ValueError, match="one per face"):
        TileMesh(verts=((0, 0, 0),), faces=((0, 0, 0),), materials=(1, 2))


def test_empty_mesh_reports_itself_empty():
    assert TileMesh().is_empty


# -- rotation expansion -----------------------------------------------------


def test_fully_symmetric_tile_collapses_to_one_module():
    ts = Tileset([tile("block", (WALL,) * 4, up=FLOOR, down=FLOOR)])
    assert ts.num_modules == 1


def test_two_fold_symmetric_tile_keeps_two_modules():
    ts = Tileset([tile("bar", (WALL, AIR_H, WALL, AIR_H))])
    assert ts.num_modules == 2


def test_asymmetric_tile_keeps_all_four():
    ts = Tileset([tile("corner", (WALL, AIR_H, AIR_H, AIR_H))])
    assert ts.num_modules == 4


def test_rotation_maps_side_d_to_tile_side_d_minus_r():
    ts = Tileset([tile("corner", (WALL, AIR_H, AIR_H, AIR_H))])
    for m in ts.modules:
        for d in range(4):
            assert m.sides[d] == ts.tiles[m.tile].sides[(d - m.rotation) % 4]


def test_rotation_turns_the_vertical_socket_too():
    ts = Tileset([tile("vane", (WALL, AIR_H, AIR_H, AIR_H), up=VSocket(3, 0))])
    ups = {m.rotation: m.up for m in ts.modules}
    assert ups[0] == VSocket(3, 0)
    assert ups[1] == VSocket(3, 1)
    assert ups[3] == VSocket(3, 3)


def test_restricted_rotations_are_honoured():
    ts = Tileset([tile("corner", (WALL, AIR_H, AIR_H, AIR_H), rotations=(0, 2))])
    assert sorted(m.rotation for m in ts.modules) == [0, 2]


def test_out_of_range_rotation_is_rejected():
    with pytest.raises(ValueError, match="rotation"):
        Tileset([tile("x", (AIR_H,) * 4, rotations=(0, 7))])


# -- weights ----------------------------------------------------------------


def test_tile_weight_is_split_across_its_rotations():
    """Otherwise symmetry alone would change how likely a tile is."""
    ts = Tileset(
        [
            tile("sym", (WALL,) * 4, weight=4.0),
            tile("asym", (WALL, AIR_H, AIR_H, AIR_H), weight=4.0),
        ]
    )
    totals = {}
    for m in ts.modules:
        totals[ts.tiles[m.tile].name] = totals.get(ts.tiles[m.tile].name, 0.0) + m.weight
    assert totals["sym"] == pytest.approx(4.0)
    assert totals["asym"] == pytest.approx(4.0)


def test_every_module_of_a_tile_gets_an_equal_share():
    ts = Tileset([tile("asym", (WALL, AIR_H, AIR_H, AIR_H), weight=3.0)])
    assert all(m.weight == pytest.approx(0.75) for m in ts.modules)


def test_weights_list_matches_the_modules():
    ts = Tileset([air_tile(), tile("corner", (WALL, AIR_H, AIR_H, AIR_H))])
    assert ts.weights == [m.weight for m in ts.modules]


# -- adjacency tables -------------------------------------------------------


def simple_set() -> Tileset:
    return Tileset(
        [
            air_tile(),
            tile("block", (WALL,) * 4, up=FLOOR, down=FLOOR, tags=("solid",)),
            tile("corner", (WALL, WALL, AIR_H, AIR_H), up=FLOOR, down=FLOOR),
        ]
    )


def test_lateral_table_agrees_with_socket_compatibility():
    ts = simple_set()
    for m in ts.modules:
        for d in range(4):
            for dd in range(4):
                mask = ts.allowed_lateral(m.index, d, dd)
                for other in ts.modules:
                    expected = h_compatible(m.sides[d], other.sides[dd])
                    assert bool(mask >> other.index & 1) == expected


def test_lateral_table_is_symmetric_across_the_pair():
    """A may sit against B exactly when B may sit against A."""
    ts = simple_set()
    for a in ts.modules:
        for b in ts.modules:
            for d in range(4):
                for dd in range(4):
                    ab = bool(ts.allowed_lateral(a.index, d, dd) >> b.index & 1)
                    ba = bool(ts.allowed_lateral(b.index, dd, d) >> a.index & 1)
                    assert ab == ba


def test_vertical_tables_agree_with_socket_compatibility():
    ts = simple_set()
    for m in ts.modules:
        for other in ts.modules:
            assert bool(ts.up_allowed[m.index] >> other.index & 1) == v_compatible(
                m.up, other.down
            )
            assert bool(ts.down_allowed[m.index] >> other.index & 1) == v_compatible(
                other.up, m.down
            )


def test_up_and_down_tables_are_consistent():
    ts = simple_set()
    for a in ts.modules:
        for b in ts.modules:
            a_carries_b = bool(ts.up_allowed[a.index] >> b.index & 1)
            b_sits_on_a = bool(ts.down_allowed[b.index] >> a.index & 1)
            assert a_carries_b == b_sits_on_a


def test_full_mask_covers_every_module():
    ts = simple_set()
    assert ts.full_mask.bit_count() == ts.num_modules


def test_air_mask_picks_out_the_air_tiles():
    ts = simple_set()
    assert ts.air_mask.bit_count() == 1
    assert ts.tile_of(ts.air_mask.bit_length() - 1).is_air


def test_modules_with_tag():
    ts = simple_set()
    mask = ts.modules_with_tag("solid")
    assert mask.bit_count() == 1
    assert ts.mask_to_names(mask) == ["block@0"]


# -- validation -------------------------------------------------------------


def test_validate_accepts_a_coherent_tileset():
    assert simple_set().validate() == []


def test_validate_flags_a_module_nothing_can_mate_with():
    ts = Tileset([air_tile(), tile("orphan", (HSocket(9, NORMAL),) * 4)])
    problems = ts.validate()
    assert any("orphan" in p and "side" in p for p in problems)


def test_validate_flags_a_module_nothing_can_sit_on():
    ts = Tileset([air_tile(), tile("floater", (AIR_H,) * 4, down=VSocket(9))])
    assert any("floater" in p and "sit on" in p for p in ts.validate())


def test_validate_accepts_sockets_that_only_meet_the_boundary():
    """A ground socket is presented by the lattice, not by any module."""
    ground = VSocket(2)
    ts = Tileset(
        [air_tile(), tile("slab", (AIR_H,) * 4, up=AIR_V, down=ground)],
        ground=ground,
    )
    assert ts.validate() == []


# -- boundary sockets travel with the tileset -------------------------------


def test_boundary_sockets_default_to_air():
    ts = simple_set()
    assert ts.ground == AIR_V and ts.sky == AIR_V and ts.rim == AIR_H


def test_boundary_sockets_are_kept():
    ts = Tileset([air_tile()], ground=VSocket(5), sky=VSocket(6), rim=HSocket(7))
    assert (ts.ground, ts.sky, ts.rim) == (VSocket(5), VSocket(6), HSocket(7))


# -- serialization ----------------------------------------------------------


def test_tile_dict_round_trips():
    original = Tile(
        name="fancy",
        sides=(WALL, ROOF, AIR_H, HSocket(4, FLIPPED)),
        up=VSocket(2, 1),
        down=FLOOR,
        weight=2.5,
        rotations=(0, 2),
        tags=frozenset({"body", "test"}),
        mesh=TileMesh(verts=((0.0, 0.0, 0.0),), faces=((0, 0, 0),), materials=(1,)),
    )
    restored = tile_from_dict(tile_to_dict(original))
    assert restored.name == original.name
    assert restored.sides == original.sides
    assert restored.up == original.up
    assert restored.down == original.down
    assert restored.weight == original.weight
    assert restored.rotations == original.rotations
    assert restored.tags == original.tags
    assert restored.mesh == original.mesh


def test_tileset_round_trips_through_json():
    ts = Tileset(
        [air_tile(), tile("block", (WALL,) * 4, up=FLOOR, down=FLOOR)],
        ground=FLOOR,
        sky=AIR_V,
        rim=AIR_H,
    )
    restored = Tileset.from_dict(json.loads(json.dumps(ts.to_dict())))
    assert restored.num_modules == ts.num_modules
    assert restored.ground == ts.ground
    assert restored.sky == ts.sky
    assert restored.rim == ts.rim
    assert [m.name for m in restored.modules] == [m.name for m in ts.modules]
    assert restored.lateral == ts.lateral


def test_tile_from_dict_rejects_a_bad_side_count():
    with pytest.raises(ValueError, match="4 sides"):
        tile_from_dict({"name": "x", "sides": ["0s", "0s"]})


def test_air_tile_is_tagged_and_unrotated():
    t = air_tile()
    assert t.is_air
    assert t.rotations == (0,)
    assert t.mesh is not None and t.mesh.is_empty
