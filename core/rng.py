"""Seeded randomness with reproducible, independent sub-streams.

Every stochastic stage of the pipeline (grid growth, relaxation jitter, WFC
observation) pulls from its own named sub-stream derived from one master seed.
That way adding a call in one stage does not shift the numbers every other
stage sees, and "same seed produces the same town" stays true as the code
evolves.
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, Sequence, TypeVar

T = TypeVar("T")

_MASK64 = (1 << 64) - 1


def derive_seed(seed: int, name: str) -> int:
    """Mix ``seed`` with ``name`` into a new 64-bit seed.

    Uses blake2b rather than :func:`hash` because Python string hashing is
    salted per process, which would silently break reproducibility across runs.
    """
    payload = b"%d\x00%s" % (int(seed) & _MASK64, name.encode("utf-8"))
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


class Rng:
    """Thin wrapper over :class:`random.Random` with named sub-streams."""

    __slots__ = ("seed", "_r")

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed) & _MASK64
        self._r = random.Random(self.seed)

    def sub(self, name: str) -> "Rng":
        """A fresh generator whose stream depends on ``self.seed`` and ``name``."""
        return Rng(derive_seed(self.seed, name))

    def reseed(self, seed: int) -> None:
        self.seed = int(seed) & _MASK64
        self._r.seed(self.seed)

    # -- primitives ---------------------------------------------------------

    def random(self) -> float:
        return self._r.random()

    def uniform(self, a: float, b: float) -> float:
        return self._r.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        """Inclusive on both ends, matching :meth:`random.Random.randint`."""
        return self._r.randint(a, b)

    def choice(self, seq: Sequence[T]) -> T:
        return self._r.choice(seq)

    def shuffle(self, seq: list) -> None:
        self._r.shuffle(seq)

    def chance(self, p: float) -> bool:
        return self._r.random() < p

    def weighted_choice(self, items: Sequence[T], weights: Sequence[float]) -> T:
        """Pick one of ``items`` with probability proportional to ``weights``.

        Raises :class:`ValueError` if the weights do not sum to something
        positive -- silently returning the last item would mask tileset bugs.
        """
        total = 0.0
        for w in weights:
            if w > 0.0:
                total += w
        if total <= 0.0:
            raise ValueError("weighted_choice needs at least one positive weight")
        r = self._r.random() * total
        upto = 0.0
        for item, w in zip(items, weights):
            if w <= 0.0:
                continue
            upto += w
            if r < upto:
                return item
        # Only reachable through floating-point drift on the final bucket.
        for item, w in zip(reversed(items), reversed(weights)):
            if w > 0.0:
                return item
        raise ValueError("weighted_choice needs at least one positive weight")

    def sample_indices(self, n: int, k: int) -> list:
        return self._r.sample(range(n), k)

    def jitter(self, scale: float) -> float:
        """Symmetric noise in ``[-scale, +scale]``."""
        return (self._r.random() * 2.0 - 1.0) * scale

    def spawn_seeds(self, count: int) -> list:
        """``count`` independent seeds, for retry loops."""
        return [self._r.getrandbits(64) for _ in range(count)]


def as_rng(source: "int | Rng | None") -> Rng:
    """Accept a seed, an :class:`Rng`, or ``None`` and always return an Rng."""
    if isinstance(source, Rng):
        return source
    if source is None:
        return Rng(0)
    return Rng(int(source))


def iter_weighted(items: Iterable[T], weights: Iterable[float]):
    """Yield ``(item, weight)`` pairs skipping non-positive weights."""
    for item, w in zip(items, weights):
        if w > 0.0:
            yield item, w
