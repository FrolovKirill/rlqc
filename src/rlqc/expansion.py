"""Random equivalent circuits, with independent reproducible streams per sample."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite, pi, remainder, tau

import numpy as np

from .circuits import random_circuit, restore, schedule, to_circuit, unpack
from .identities import BASIC
from .matching import bind, near
from .rules import _concrete, moves, reduce_ops, rewrite


@dataclass(frozen=True)
class ExpansionOptions:
    """Configure a random walk over equivalent circuits.

    extended includes all templates, even cancellations. KAK is opt-in. Set split_angle=None to
    draw a continuous split in radians. auto_prune affects batch boundaries
    and reported metrics only, never the state between individual moves.
    """

    extended: bool = False
    split_angle: float | None = pi
    auto_prune: bool = True
    shift_angle: float | None = None
    target_phase: float = 0.0
    include_kak: bool = False

    def __post_init__(self):
        if any(
            not isfinite(a)
            for a in (self.split_angle, self.shift_angle, self.target_phase)
            if a is not None
        ):
            raise ValueError("Angles must be finite")
        if self.include_kak and not self.extended:
            raise ValueError("KAK requires extended=True")

    def output(self, width, ops):
        return reduce_ops(width, ops) if self.auto_prune else ops


_DEFAULT = ExpansionOptions()


# Index short patterns in encounter order, then instantiate only the sampled
# substitution using the same equations as find_moves.
_BASIC_PATTERNS = {
    tuple(g.kind for g in src): (src, dst, name)
    for eq in BASIC
    for src, dst, name in eq.orientations()
    if src
}


def _sample_basic(width, ops, rng, angle):
    groups = defaultdict(list)
    wires = [[] for _ in range(width)]
    for i, op in enumerate(ops):
        if (
            op.kind != "cz"
            and not near(op.angle, angle)
            and not near(op.angle, 0)
            and not near(angle, 0)
        ):
            group = groups[(op.kind,)]
            group.append(((i,), (op.q,), True))
            if not near(2 * remainder(angle, tau), op.angle):
                group.append(((i,), (op.q,), False))
        for q in op.wires:
            wires[q].append(i)

    neighbors = {}
    for q, wire in enumerate(wires):
        for i, j in pairwise(wire):
            a, b = ops[i], ops[j]
            if a.kind == "cz":
                neighbors[i, q, 1] = j
            if b.kind == "cz":
                neighbors[j, q, -1] = i
            if a.kind != "cz" and b.kind != "cz":
                if a.kind == b.kind == "px" and not near(a.phase, b.phase):
                    continue
                groups[_BASIC_PATTERNS[a.kind, b.kind][2]].append(((i, j), (q,), True))

    for (cz, q, direction), i in neighbors.items():
        op = ops[i]
        if op.kind == "cz" or (op.kind == "px" and not near(op.angle, pi)):
            continue
        other = 2 * ops[cz].q + 1 - q
        ids = (cz, i) if direction == 1 else (i, cz)
        label = _BASIC_PATTERNS[tuple(ops[k].kind for k in ids)][2]
        groups[label].append((ids, (q, other), True))
        if op.kind == "px":
            k = neighbors.get((cz, other, direction))
            if k is not None and ops[k].kind == "rz" and near(ops[k].angle, pi):
                ids = (*ids, k) if direction == 1 else (k, *ids)
                groups[label].append((ids, (q, other), True))
    if not groups:
        return None
    group = list(groups.values())[rng.integers(len(groups))]
    ids, mapping, first = group[rng.integers(len(group))]
    src, dst, name = _BASIC_PATTERNS[tuple(ops[i].kind for i in ids)]
    env = {}
    if not bind(src, ids, ops, env):
        raise ValueError(f"Invalid basic match for {name}")
    if len(ids) == 1:
        env["x"] = angle if first else env["t"] - remainder(angle, tau)
    return _concrete(
        ops, name, ids, dst, mapping, env, angle=angle if len(ids) == 1 else pi, pi_first=first
    )


def _step(width, ops, rng, options):
    # Uniform rule, then uniform match. Numerous insertion sites should
    # not make insertions more likely than other families.
    angle = options.split_angle
    if angle is None:
        angle = rng.uniform(-pi, pi)
    if not options.extended:
        move = _sample_basic(width, ops, rng, angle)
        return (move, rewrite(ops, move)) if move is not None else (None, ops)
    groups = defaultdict(list)
    for move in moves(
        width,
        ops,
        extended=options.extended,
        split_angle=angle,
        shift_angle=options.shift_angle,
        target_phase=options.target_phase,
        include_kak=options.include_kak,
    ):
        groups[move.identity].append(move)
    if not groups:
        return None, ops
    group = list(groups.values())[rng.integers(len(groups))]
    move = group[rng.integers(len(group))]
    return move, rewrite(ops, move)


def expansion(circuit, *, seed=None, options=_DEFAULT):
    """One random rewrite. A circuit without applicable rules returns move=None."""
    width, ops = unpack(circuit)
    move, result = _step(width, ops, np.random.default_rng(seed), options)
    return move, restore(circuit, width, result)


def _expand(width, ops, iterations, rng, options, history=None):
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    for _ in range(iterations):
        move, ops = _step(width, ops, rng, options)
        if history is not None:
            _, depth = schedule(width, options.output(width, ops))
            history.append(depth)
        if move is None:
            if history is not None:
                history.extend([depth] * (iterations - len(history)))
            break
    return options.output(width, ops)


def full_expansion(circuit, iterations=10, *, seed=None, options=_DEFAULT):
    """Return the final circuit and depths after each step.

    Intermediate pruning is for measurement only and never feeds the next step.
    """
    width, ops = unpack(circuit)
    depths = []
    result = _expand(width, ops, iterations, np.random.default_rng(seed), options, depths)
    return restore(circuit, width, result), np.asarray(depths, dtype=int)


def _sample(args):
    qubits, length, iterations, seed, options = args
    rng = np.random.default_rng(seed)
    width, ops = unpack(random_circuit(qubits, length, seed=rng))
    return _expand(width, options.output(width, ops), iterations, rng, options)


def prepare_circuits(
    number=100, length=100, iterations=10, *, qubits=12, seed=None, workers=1, options=_DEFAULT
):
    """Generate a batch. No intermediate pruning, plotting or global RNG."""
    if number < 0 or workers < 1 or qubits < 1 or length < 0 or iterations < 0:
        raise ValueError("Invalid batch parameters")
    seeds = np.random.SeedSequence(seed).spawn(number)
    jobs = [(qubits, length, iterations, child, options) for child in seeds]
    if workers == 1:
        return [to_circuit(qubits, _sample(job)) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [to_circuit(qubits, ops) for ops in pool.map(_sample, jobs)]
