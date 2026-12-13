"""Match contiguous subwords on wires, allowing independent interleaved gates."""

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import pi, remainder, tau

from .circuits import Op
from .identities import H

TOL = 1e-12


def near(a, b):
    return abs(remainder(a - b, tau)) <= TOL


class Index:
    def __init__(self, width, ops):
        self.ops = ops
        self.wires = [[] for _ in range(width)]
        for i, op in enumerate(ops):
            for q in op.wires:
                self.wires[q].append(i)
        self.positions = [{i: k for k, i in enumerate(w)} for w in self.wires]
        self.words = ["".join(ops[i].kind[0] for i in w) for w in self.wires]
        self.tokens = [tuple(_token(ops[i]) for i in w) for w in self.wires]

    def key(self, edit):
        """Changed wire words, independent of interleaving and CZ argument order."""
        updated = {q: [] for gate in self.ops[edit.first : edit.stop] for q in gate.wires}
        for gate in edit.replacement:
            token = _token(gate)
            for q in gate.wires:
                updated.setdefault(q, []).append(token)
        changes = []
        for q in sorted(updated):
            wire, old = self.wires[q], self.tokens[q]
            a = bisect_left(wire, edit.first)
            b = bisect_left(wire, edit.stop)
            new = old[:a] + tuple(updated[q]) + old[b:]
            if new != old:
                changes.append((q, new))
        return tuple(changes)

    def mappings(self, arity):
        for q in range(len(self.wires)):
            if arity == 1:
                yield (q,)
            elif arity == 2:
                for other in (q - 1, q + 1):
                    if 0 <= other < len(self.wires):
                        yield q, other
            elif 0 < q < len(self.wires) - 1:
                yield q, q - 1, q + 1
                yield q, q + 1, q - 1

    def gaps(self):
        """One insertion per edge and gap, modulo unrelated gates and CZ runs."""
        for q in range(len(self.wires) - 1):
            yield 0, q
        for i, op in enumerate(self.ops):
            for q in range(max(0, op.q - 1), min(len(self.wires) - 1, op.wires[-1] + 1)):
                if op.kind != "cz" or q != op.q:
                    yield i + 1, q


def _token(op):
    if op.kind == "cz":
        return ("cz", op.q)
    return (op.kind, op.angle % tau, op.phase % tau)


def _starts(word, pattern):
    i = word.find(pattern)
    while i != -1:
        yield i
        i = word.find(pattern, i + 1)


@lru_cache(maxsize=128)
def _plan(pattern):
    # All catalog patterns are stars. Each secondary role shares either
    # a CZ with role zero (unique alignment), or no gate (independent Z).
    plan = []
    for role in range(1 + max(q for g in pattern for q in g.roles)):
        slots = tuple(i for i, g in enumerate(pattern) if role in g.roles)
        word = "".join(pattern[i].kind[0] for i in slots)
        link = next((k for k, i in enumerate(slots) if pattern[i].kind == "cz"), None)
        plan.append((slots, word, link))
    return plan


def matches(index, pattern, mapping):
    """Yield instruction indices in template order, independent of Qiskit ordering."""
    (slots, word, _), *others = _plan(pattern)
    q = mapping[0]
    for start in _starts(index.words[q], word):
        ids = [None] * len(pattern)
        for k, i in enumerate(slots):
            ids[i] = index.wires[q][start + k]
        extra = []
        for wire, (positions, sub, link) in zip(mapping[1:], others):
            if link is None:
                extra.append(_starts(index.words[wire], sub))
                continue
            pos = index.positions[wire].get(ids[positions[link]], -1) - link
            if pos < 0 or not index.words[wire].startswith(sub, pos):
                break
            extra.append((pos,))
        else:
            for starts in product(*extra):
                ok = True
                for wire, (positions, _, _), pos in zip(mapping[1:], others, starts):
                    for k, i in enumerate(positions):
                        actual = index.wires[wire][pos + k]
                        if pattern[i].kind == "cz" and ids[i] != actual:
                            ok = False
                            break
                        ids[i] = actual
                if ok:
                    yield tuple(ids)


# Expressions in a pattern are constants, symbols, or sums/differences of
# two symbols. Bind the one unknown from a matched gate, modulo 2*pi.
@lru_cache(maxsize=128)
def _terms(expr):
    return tuple(
        (part.lstrip("-"), -1 if part.startswith("-") else 1)
        for part in expr.replace("-", "+-").split("+")
        if part
    )


def value(expr, env):
    if not isinstance(expr, str):
        return expr
    return sum(sign * env[key] for key, sign in _terms(expr))


def _bind(expr, actual, env):
    if not isinstance(expr, str):
        return near(expr, actual)
    if expr in env:
        return near(env[expr], actual)
    unknown = None
    for key, sign in _terms(expr):
        if key in env:
            actual -= sign * env[key]
        else:
            if unknown:
                raise ValueError(f"Underdetermined expression {expr}")
            unknown = key, sign
    if unknown:
        key, sign = unknown
        env[key] = remainder(actual * sign, tau)
        return True
    return near(actual, 0)


def bind(pattern, ids, ops, env):
    for gate, i in zip(pattern, ids):
        if gate.kind == "cz":
            continue
        op = ops[i]
        angle = op.angle
        if gate.kind == "px":
            axis = op.phase
            # PX(f+pi,t) = PX(f,-t). Canonicalize signed quarter turns
            # before binding their otherwise free phase.
            if gate.angle in (H, -H) and near(angle, -gate.angle):
                axis += pi
                angle = -angle
            if not _bind(gate.phase, axis, env):
                if not _bind(gate.phase, axis + pi, env):
                    return False
                angle = -angle
        if not _bind(gate.angle, angle, env):
            return False
    return True


def instantiate(pattern, env, mapping, ops, ids):
    czs = {}
    for i in ids:
        if ops[i].kind == "cz":
            czs[ops[i].q] = ops[i]
    out = []
    for gate in pattern:
        if gate.kind == "cz":
            q = min(mapping[r] for r in gate.roles)
            out.append(czs.get(q, Op("cz", q)))
        else:
            angle = remainder(value(gate.angle, env), tau)
            if not near(angle, 0):
                out.append(
                    Op(
                        gate.kind,
                        mapping[gate.roles[0]],
                        angle,
                        remainder(value(gate.phase, env), tau),
                    )
                )
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Patch:
    first: int
    stop: int
    replacement: tuple[Op, ...]

    def apply(self, ops):
        return ops[: self.first] + list(self.replacement) + ops[self.stop :]


def patch(ops, ids, out):
    """Reject matches with an intervening dependency path back to the block."""
    lo, hi = min(ids), max(ids)
    if hi - lo + 1 == len(ids):
        return Patch(lo, hi + 1, out)
    touched = set()
    tail = set()
    before, after = [], []
    chosen = set(ids)
    for i in range(lo, hi + 1):
        op = ops[i]
        if i in chosen:
            if not tail.isdisjoint(op.wires):
                return None
            touched.update(op.wires)
        elif touched.isdisjoint(op.wires):
            before.append(op)
        else:
            after.append(op)
            touched.update(op.wires)
            tail.update(op.wires)
    return Patch(lo, hi + 1, tuple(before) + out + tuple(after))
