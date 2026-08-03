"""Wave Function Collapse over the irregular cell lattice.

Domains are Python ints used as bitmasks, which keeps the whole solver in the
standard library and makes intersection a single ``&``.

Three choices worth knowing about:

* **Propagation is a plain OR over the domain**, not AC-4 support counting.
  Support counting would need a ``cells x modules x directions`` counter array
  -- millions of entries at realistic sizes -- plus a good chunk of fiddly
  removal-driven code, to speed up a step that measures under a second.  The
  cheap win is memoising the OR: early on, most cells share the identical full
  domain, so the expensive wide ORs are computed once and reused.

* **Selection uses a lazy heap.**  A linear scan for the minimum-entropy cell
  is a surprisingly large share of runtime; a heap that tolerates stale entries
  removes it.  Entries are re-pushed rather than dropped when they go stale,
  so every undecided cell stays represented even after a backtrack grows a
  domain again.

* **Contradictions back off one decision, then restart.**  Deep backtracking
  buys little here, and a tileset that cannot be satisfied is an *authoring*
  bug: :meth:`Solver.solve` reports the offending cell and sockets rather than
  retrying forever.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

from .lattice import DIR_DOWN, DIR_UP, NUM_DIRS, CellLattice
from .rng import Rng, as_rng
from .sockets import AIR_H, AIR_V, HSocket, VSocket, h_compatible, v_compatible
from .tileset import Tileset


class Contradiction(Exception):
    """A cell ran out of options during propagation."""

    def __init__(self, cell: int, source: int, direction: int) -> None:
        super().__init__(
            "cell %d was emptied by cell %d through direction %d" % (cell, source, direction)
        )
        self.cell = cell
        self.source = source
        self.direction = direction


class SolveFailure(RuntimeError):
    """Every attempt hit a contradiction."""

    def __init__(self, message: str, cell: int = -1, report: str = "") -> None:
        super().__init__(message)
        self.cell = cell
        self.report = report


@dataclass
class Progress:
    """Handed to callers between chunks so a UI can show something."""

    decided: int
    total: int
    attempt: int

    @property
    def fraction(self) -> float:
        return self.decided / self.total if self.total else 1.0


def build_initial_domains(
    lattice: CellLattice,
    tileset: Tileset,
    active_faces: Optional[Sequence[bool]] = None,
    ground: Optional[VSocket] = None,
    sky: Optional[VSocket] = None,
    rim: Optional[HSocket] = None,
    max_level: Optional[Sequence[int]] = None,
) -> List[int]:
    """Domains with the boundary conditions already applied.

    Every lattice edge is treated as a face against a virtual outside: the
    bottom of level 0 meets ``ground``, the top of the last level meets ``sky``,
    and a quad edge with no neighbouring face meets ``rim``.  Expressing all
    three as ordinary socket matches keeps the solver itself free of special
    cases.

    The sockets default to the tileset's own, which is almost always what you
    want -- overriding them with a vocabulary the tiles do not speak wipes out
    whole levels without any error.
    """
    ground = tileset.ground if ground is None else ground
    sky = tileset.sky if sky is None else sky
    rim = tileset.rim if rim is None else rim
    modules = tileset.modules
    full = tileset.full_mask

    ground_ok = 0
    sky_ok = 0
    for m in modules:
        if v_compatible(ground, m.down):
            ground_ok |= 1 << m.index
        if v_compatible(m.up, sky):
            sky_ok |= 1 << m.index

    rim_ok = [0] * 4
    for m in modules:
        for d in range(4):
            if h_compatible(m.sides[d], rim):
                rim_ok[d] |= 1 << m.index

    air = tileset.air_mask
    top = lattice.levels - 1
    domains: List[int] = []
    for cell in range(lattice.num_cells):
        face, level = lattice.unpack(cell)
        if active_faces is not None and not active_faces[face]:
            domains.append(air)
            continue
        if max_level is not None and level > max_level[face]:
            domains.append(air)
            continue
        mask = full
        if level == 0:
            mask &= ground_ok
        if level == top:
            mask &= sky_ok
        for d in range(4):
            if lattice.lateral[face][d] is None:
                mask &= rim_ok[d]
        domains.append(mask)
    return domains


class Solver:
    """Runs WFC over a lattice.  Drive it with :meth:`solve` or :meth:`run`."""

    def __init__(
        self,
        lattice: CellLattice,
        tileset: Tileset,
        seed: int = 0,
        initial: Optional[Sequence[int]] = None,
        attempts: int = 6,
    ) -> None:
        self.lattice = lattice
        self.tileset = tileset
        self.base_rng = as_rng(seed)
        self.attempts = max(1, attempts)
        self.neighbors = lattice.build_neighbor_table()
        self.initial: List[int] = (
            list(initial)
            if initial is not None
            else build_initial_domains(lattice, tileset)
        )
        if len(self.initial) != lattice.num_cells:
            raise ValueError("initial domains must cover every cell")
        self.result: Optional[List[int]] = None
        self.attempt_used = 0

        # Sampling noise, drawn once so that a cell's tie-breaking rank is
        # stable across an attempt rather than jittering every push.
        self._noise: List[float] = []
        self.domains: List[int] = []
        self._heap: List[Tuple[float, int]] = []
        self._undecided = 0
        self._rng = self.base_rng

    # -- driving ------------------------------------------------------------

    def solve(self) -> List[int]:
        """Run to completion.  Raises :class:`SolveFailure` if it cannot."""
        for _ in self.run():
            pass
        assert self.result is not None
        return self.result

    def run(self, chunk: int = 64) -> Iterator[Progress]:
        """Generator form: yields a :class:`Progress` every ``chunk`` collapses.

        The blocking operator drains this and the modal one pumps it a slice
        per timer tick, so both share exactly one implementation.
        """
        last_error: Optional[Exception] = None
        failing_cell = -1
        for attempt in range(self.attempts):
            self.attempt_used = attempt
            self._rng = (
                self.base_rng if attempt == 0 else self.base_rng.sub("attempt%d" % attempt)
            ).sub("wfc")
            self._reset()
            since_yield = 0
            try:
                while self._undecided:
                    cell = self._pick_cell()
                    if cell is None:
                        break
                    self._collapse(cell)
                    since_yield += 1
                    if since_yield >= chunk:
                        since_yield = 0
                        yield Progress(
                            self.lattice.num_cells - self._undecided,
                            self.lattice.num_cells,
                            attempt,
                        )
            except Contradiction as exc:
                last_error = exc
                failing_cell = exc.cell
                continue
            self.result = [d.bit_length() - 1 for d in self.domains]
            yield Progress(self.lattice.num_cells, self.lattice.num_cells, attempt)
            return

        raise SolveFailure(
            "no solution after %d attempts (%s)" % (self.attempts, last_error),
            cell=failing_cell,
            report=self.diagnose(failing_cell),
        )

    # -- internals ----------------------------------------------------------

    def _reset(self) -> None:
        self.domains = list(self.initial)
        self._noise = [self._rng.random() for _ in range(self.lattice.num_cells)]
        self._heap = []
        self._undecided = 0
        for cell, mask in enumerate(self.domains):
            if mask == 0:
                raise SolveFailure(
                    "cell %d has no options before solving; the boundary rules "
                    "and the tileset disagree" % cell,
                    cell=cell,
                    report=self.diagnose(cell),
                )
            if mask.bit_count() > 1:
                self._undecided += 1
                heapq.heappush(self._heap, (self._key(cell, mask), cell))
        # Seeded constraints can already imply plenty; settle them first.
        self._propagate(range(self.lattice.num_cells))

    def _key(self, cell: int, mask: int) -> float:
        # Option count with a small stable jitter.  Weights steer the choice of
        # module at collapse time, which is what shapes the output; using them
        # here too would mean recomputing Shannon entropy on every shrink.
        return mask.bit_count() + self._noise[cell] * 0.5

    def _pick_cell(self) -> Optional[int]:
        heap = self._heap
        domains = self.domains
        while heap:
            key, cell = heapq.heappop(heap)
            mask = domains[cell]
            count = mask.bit_count()
            if count <= 1:
                continue
            current = self._key(cell, mask)
            if current != key:
                # Stale after a shrink or a backtrack: re-file it rather than
                # drop it, so the cell stays reachable.
                heapq.heappush(heap, (current, cell))
                continue
            return cell
        return None

    def _collapse(self, cell: int) -> None:
        snapshot = list(self.domains)
        undecided = self._undecided
        mask = self.domains[cell]
        banned = 0

        while True:
            choices = mask & ~banned
            if choices == 0:
                raise Contradiction(cell, cell, -1)
            pick = self._weighted_pick(choices)
            self.domains[cell] = 1 << pick
            self._undecided -= 1
            try:
                self._propagate((cell,))
                return
            except Contradiction:
                # Back off exactly one decision and try another module here.
                # Anything deeper is better served by a fresh attempt.
                self.domains[:] = snapshot
                self._undecided = undecided
                banned |= 1 << pick

    def _weighted_pick(self, mask: int) -> int:
        weights = self.tileset.weights
        total = 0.0
        bits = mask
        while bits:
            low = bits & -bits
            total += weights[low.bit_length() - 1]
            bits ^= low
        threshold = self._rng.random() * total
        bits = mask
        last = -1
        while bits:
            low = bits & -bits
            index = low.bit_length() - 1
            last = index
            threshold -= weights[index]
            if threshold <= 0.0:
                return index
            bits ^= low
        return last

    def _propagate(self, seeds) -> None:
        domains = self.domains
        neighbors = self.neighbors
        lateral = self.tileset.lateral
        up_allowed = self.tileset.up_allowed
        down_allowed = self.tileset.down_allowed
        heap = self._heap
        memo: dict = {}

        stack = list(seeds)
        while stack:
            cell = stack.pop()
            source = domains[cell]
            base = cell * NUM_DIRS
            for direction in range(NUM_DIRS):
                link = neighbors[base + direction]
                if link is None:
                    continue
                other, back = link
                target = domains[other]
                if target == 0:
                    raise Contradiction(other, cell, direction)

                key = (source, direction, back)
                allowed = memo.get(key)
                if allowed is None:
                    allowed = 0
                    bits = source
                    if direction < 4:
                        offset = direction * 4 + back
                        while bits:
                            low = bits & -bits
                            allowed |= lateral[(low.bit_length() - 1) * 16 + offset]
                            bits ^= low
                    elif direction == DIR_UP:
                        while bits:
                            low = bits & -bits
                            allowed |= up_allowed[low.bit_length() - 1]
                            bits ^= low
                    else:
                        while bits:
                            low = bits & -bits
                            allowed |= down_allowed[low.bit_length() - 1]
                            bits ^= low
                    memo[key] = allowed

                if target & ~allowed:
                    reduced = target & allowed
                    if reduced == 0:
                        raise Contradiction(other, cell, direction)
                    domains[other] = reduced
                    if reduced.bit_count() == 1 and target.bit_count() > 1:
                        self._undecided -= 1
                    else:
                        heapq.heappush(heap, (self._key(other, reduced), other))
                    stack.append(other)

    # -- diagnostics --------------------------------------------------------

    def diagnose(self, cell: int) -> str:
        """Human-readable account of why ``cell`` is stuck."""
        if cell < 0 or cell >= self.lattice.num_cells:
            return "no failing cell recorded"
        face, level = self.lattice.unpack(cell)
        lines = ["cell %d (face %d, level %d)" % (cell, face, level)]
        lines.append(
            "  allowed before solving: %d of %d modules"
            % (self.initial[cell].bit_count(), self.tileset.num_modules)
        )
        names = self.tileset.mask_to_names(self.initial[cell])
        if names:
            lines.append("  e.g. %s" % ", ".join(names[:8]))
        for direction in range(NUM_DIRS):
            link = self.neighbors[cell * NUM_DIRS + direction]
            if link is None:
                lines.append("  dir %d: lattice edge" % direction)
                continue
            other, back = link
            if self.domains:
                count = self.domains[other].bit_count()
            else:
                count = self.initial[other].bit_count()
            lines.append("  dir %d: cell %d (back %d), %d options" % (direction, other, back, count))
        return "\n".join(lines)


def entropy_of(mask: int, weights: Sequence[float]) -> float:
    """Weighted Shannon entropy of a domain.  Used by tests and diagnostics."""
    total = 0.0
    acc = 0.0
    bits = mask
    while bits:
        low = bits & -bits
        w = weights[low.bit_length() - 1]
        total += w
        acc += w * math.log(w) if w > 0.0 else 0.0
        bits ^= low
    if total <= 0.0:
        return 0.0
    return math.log(total) - acc / total


def solve(
    lattice: CellLattice,
    tileset: Tileset,
    seed: int = 0,
    initial: Optional[Sequence[int]] = None,
    attempts: int = 6,
) -> List[int]:
    """Convenience wrapper: one module index per cell."""
    return Solver(lattice, tileset, seed=seed, initial=initial, attempts=attempts).solve()
