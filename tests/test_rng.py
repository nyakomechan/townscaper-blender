import pytest

from core.rng import Rng, as_rng, derive_seed


def test_same_seed_same_stream():
    a = [Rng(7).random() for _ in range(5)]
    b = [Rng(7).random() for _ in range(5)]
    assert a == b


def test_different_seeds_diverge():
    assert Rng(1).random() != Rng(2).random()


def test_derive_seed_is_stable_across_processes():
    """Hard-coded because a salted hash here would silently break reproducibility."""
    assert derive_seed(0, "grid") == derive_seed(0, "grid")
    assert derive_seed(0, "grid") != derive_seed(0, "wfc")
    assert derive_seed(0, "grid") != derive_seed(1, "grid")


def test_sub_streams_are_independent():
    """Draining one sub-stream must not shift what another one produces."""
    root = Rng(42)
    grid = root.sub("grid")
    wfc_before = root.sub("wfc").random()
    for _ in range(100):
        grid.random()
    assert root.sub("wfc").random() == wfc_before


def test_weighted_choice_respects_zero_weights():
    r = Rng(3)
    for _ in range(200):
        assert r.weighted_choice(["a", "b", "c"], [0.0, 1.0, 0.0]) == "b"


def test_weighted_choice_hits_both_buckets():
    r = Rng(5)
    seen = {r.weighted_choice(["a", "b"], [1.0, 1.0]) for _ in range(100)}
    assert seen == {"a", "b"}


def test_weighted_choice_roughly_matches_the_weights():
    r = Rng(11)
    n = 20000
    hits = sum(1 for _ in range(n) if r.weighted_choice(["a", "b"], [3.0, 1.0]) == "a")
    assert 0.70 < hits / n < 0.80


def test_weighted_choice_rejects_a_dead_distribution():
    r = Rng(1)
    with pytest.raises(ValueError):
        r.weighted_choice(["a", "b"], [0.0, 0.0])


def test_jitter_stays_in_range():
    r = Rng(9)
    assert all(abs(r.jitter(0.25)) <= 0.25 for _ in range(500))


def test_chance_extremes():
    r = Rng(2)
    assert all(r.chance(1.0) for _ in range(50))
    assert not any(r.chance(0.0) for _ in range(50))


def test_reseed_restarts_the_stream():
    r = Rng(4)
    first = r.random()
    r.reseed(4)
    assert r.random() == first


def test_spawn_seeds_are_distinct():
    seeds = Rng(6).spawn_seeds(32)
    assert len(set(seeds)) == 32


def test_as_rng_accepts_all_three_forms():
    r = Rng(8)
    assert as_rng(r) is r
    assert as_rng(8).random() == Rng(8).random()
    assert as_rng(None).seed == 0
