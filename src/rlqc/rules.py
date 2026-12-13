"""Apply one explicit direction of an undirected circuit identity."""

from dataclasses import dataclass, field, replace
from math import isfinite, pi, remainder, tau

from .circuits import Op, restore, to_matrix, unpack
from .identities import BASIC, FAMILY, IDENTITIES, UNORIENTED_SITES, H
from .matching import Index, Patch, bind, instantiate, matches, near, patch
from .synthesis import SYNTHESIZERS


def _can_merge(left: Op, right: Op) -> bool:
    return (
        left.kind == right.kind
        and left.q == right.q
        and (left.kind != "px" or near(left.phase, right.phase))
    )


def _merge(left, right):
    if left.kind == "cz":
        return []
    angle = remainder(left.angle + right.angle, tau)
    return [] if near(angle, 0) else [replace(left, angle=angle)]


def reduce_ops(width: int, ops: list[Op]) -> list[Op]:
    """Stack per wire. Removing a pair immediately exposes earlier neighbors."""
    wires = [[] for _ in range(width)]
    result = []
    for op in ops:
        if op.kind != "cz" and near(op.angle, 0):
            continue
        stack = wires[op.q]
        if stack and all(wires[q] and wires[q][-1] == stack[-1] for q in op.wires):
            i = stack[-1]
            if _can_merge(result[i], op):
                merged = _merge(result[i], op)
                if merged:
                    result[i] = merged[0]
                else:
                    for q in op.wires:
                        wires[q].pop()
                    result[i] = None
                continue
        for q in op.wires:
            wires[q].append(len(result))
        result.append(op)
    return [op for op in result if op is not None]


def pruning(circuit):
    """Apply all three shortening rules to a fixed point."""
    width, ops = unpack(circuit)
    return restore(circuit, width, reduce_ops(width, ops))


@dataclass(frozen=True, slots=True)
class Move:
    """Indices refer to the unpacked input. pi_first places the chosen split angle first.

    For insert_cz_pair, first is an insertion gap and wire is the smaller endpoint.
    """

    name: str
    first: int
    second: int | None = None
    correction: int | None = None
    pi_first: bool = True
    angle: float = pi
    wire: int | None = None

    _patch: Patch | None = field(default=None, compare=False, repr=False)

    @property
    def identity(self):
        return FAMILY.get(self.name, self.name)


@dataclass(frozen=True, slots=True)
class BoundIdentity:
    """A concrete pair. Retains the preimage even for many-to-one synthesis."""

    name: str
    width: int
    sides: tuple[tuple[Op, ...], tuple[Op, ...]]

    def apply(self, circuit):
        import numpy as np

        width, ops = unpack(circuit)
        if width == self.width:
            actual = to_matrix(width, ops)
            for side, other in (self.sides, self.sides[::-1]):
                if np.array_equal(actual, to_matrix(width, side)):
                    return restore(circuit, width, other)
        raise ValueError("Circuit does not match either side of this bound identity")


def _shift_patterns(src):
    # Zero rotations are absent from the actual circuit. The middle pulse
    # remains mandatory, but either or both outer pulses can be absent.
    yield src, {}
    yield src[1:], {"x": 0.0}
    yield src[:-1], {"y": 0.0}
    yield src[1:-1], {"x": 0.0, "y": 0.0}


def _patch_for(ops, name, ids, out):
    # Preserve unrelated instructions in order so seeded walks stay reproducible.
    first, last = min(ids), max(ids)
    if name in ("double_px", "double_rz"):
        return Patch(first, last + 1, out + tuple(ops[first + 1 : last]))
    if name == "px_rz" and len(out) == 2:
        return Patch(first, last + 1, (out[0], *ops[first + 1 : last], out[1]))
    if name in ("rz_cz", "px_pi_cz"):
        cz = next(i for i in ids if ops[i].kind == "cz")
        # The matched local gates are immediately adjacent to the CZ on
        # their own wires. Slide those gates to the CZ, never vice versa.
        if name == "px_pi_cz" and out[0].kind == "rz":
            out = out[1], out[0], out[2]
        before = tuple(ops[k] for k in range(first, cz) if k not in ids)
        after = tuple(ops[k] for k in range(cz + 1, last + 1) if k not in ids)
        return Patch(first, last + 1, before + out + after)
    return patch(ops, ids, out)


def _concrete(ops, name, ids, dst, mapping, env, *, angle=pi, pi_first=True):
    """Materialize one instance of a matched template in circuit coordinates."""
    if not ids:
        pos = env["gap"]
        out = instantiate(dst, env, mapping, ops, ids)
        return Move(name, pos, wire=mapping[0], _patch=Patch(pos, pos, out))
    first, last = min(ids), max(ids)
    correction = None
    if name == "px_pi_cz" and len(ids) == 3:
        correction = next(i for i in ids if ops[i].kind == "rz")
        first, last = sorted(i for i in ids if i != correction)
    if name == "triple_cz" and len(ids) == 3:
        correction = ids[1]  # independent Z on the other wire
    out = instantiate(dst, env, mapping, ops, ids)
    edit = _patch_for(ops, name, ids, out)
    if edit is None:
        return None
    wire = mapping[0] if len(mapping) > 1 and FAMILY[name] not in UNORIENTED_SITES else None
    return Move(
        name, first, None if first == last else last, correction, pi_first, angle, wire, edit
    )


def _choices(name, forward, env, split_angle, shift_angle, target_phase):
    """Resolve free parameters that cannot be inferred from the input side."""
    if name in ("single_px", "single_rz"):
        if near(split_angle, 0) or near(env["t"], split_angle) or near(env["t"], 0):
            return
        yield {**env, "x": split_angle}, split_angle, True
        if not near(2 * remainder(split_angle, tau), env["t"]):
            yield {**env, "x": env["t"] - remainder(split_angle, tau)}, split_angle, False
        return
    if name == "shift_px":
        # Input offsets were bound at d=0. The reverse match shifts from
        # the right endpoint to the left, so bind the unshifted endpoints.
        d = shift_angle if shift_angle is not None else env["x" if forward else "y"]
        if near(d, 0):
            return
        if forward:
            env["d"] = d
        else:
            env["x"] += d
            env["y"] -= d
        yield env, d if forward else -d, True
        return
    if name == "transfer_px":
        env.setdefault("p", target_phase)
        yield env, env["p"], True
        return
    yield env, env.get("s", pi), True


def _missing_pulse(index, q, ids, zeros, axis):
    """Prefer matching a real endpoint to assuming an implicit zero there."""
    for key, i, offset in (("x", ids[0], -1), ("y", ids[-1], 1)):
        if key not in zeros:
            continue
        pos = index.positions[q][i] + offset
        if 0 <= pos < len(index.wires[q]):
            gate = index.ops[index.wires[q][pos]]
            if gate.kind == "px" and (near(gate.phase, axis) or near(gate.phase, axis + pi)):
                return False
    return True


def _bindings(eq, index):
    for src, dst, name in eq.orientations():
        if not src:
            for pos, q in index.gaps():
                yield name, src == eq.left, (), dst, (q, q + 1), {"gap": pos}
            continue
        variants = _shift_patterns(src) if name == "shift_px" else ((src, {}),)
        for pattern, zeros in variants:
            roles = 1 + max(q for g in pattern for q in g.roles)
            for mapping in index.mappings(roles):
                if name == "double_c" and mapping[0] > mapping[1]:
                    continue
                for ids in matches(index, pattern, mapping):
                    for sign in (H, -H) if eq.signed else (None,):
                        env = {"h": H, "d": 0.0, **zeros}
                        if sign is not None:
                            env["s"] = sign
                        if not bind(pattern, ids, index.ops, env):
                            continue
                        if zeros and not _missing_pulse(
                            index, mapping[0], ids, zeros, env["f"]
                        ):
                            continue
                        yield name, src == eq.left, ids, dst, mapping, env


def _instances(eq, index, split_angle, shift_angle, target_phase):
    for name, forward, ids, dst, mapping, env in _bindings(eq, index):
        for values, angle, first in _choices(
            name, forward, env, split_angle, shift_angle, target_phase
        ):
            move = _concrete(
                index.ops, name, ids, dst, mapping, values, angle=angle, pi_first=first
            )
            if move is not None:
                yield move


def moves(
    width,
    ops,
    *,
    split_angle=pi,
    extended=True,
    shift_angle=None,
    target_phase=0.0,
    include_kak=False,
    only=None,
):
    if not all(isfinite(a) for a in (split_angle, target_phase)) or (
        shift_angle is not None and not isfinite(shift_angle)
    ):
        raise ValueError("Angles must be finite")
    if include_kak and not extended:
        raise ValueError("KAK requires extended=True")
    index = Index(width, ops)
    result = []
    seen = set()
    for eq in IDENTITIES if extended else BASIC:
        if only and eq.name != only:
            continue
        for move in _instances(eq, index, split_angle, shift_angle, target_phase):
            if not extended and move.name == "insert_cz_pair":
                continue
            key = index.key(move._patch)
            if key and key not in seen:
                seen.add(key)
                result.append(move)
    if extended:
        for name, blocks in SYNTHESIZERS.items():
            if (only and name != only) or (name == "kak" and not include_kak):
                continue
            for ids, out in blocks(index):
                edit = patch(ops, ids, out)
                key = index.key(edit) if edit else ()
                if key and key not in seen:
                    seen.add(key)
                    result.append(Move(name, ids[0], ids[-1], _patch=edit))
    return result


def find_moves(
    circuit,
    *,
    split_angle=pi,
    extended=True,
    shift_angle=None,
    target_phase=0.0,
    include_kak=False,
):
    """Match either side. By default shift into either endpoint, and skip expensive KAK."""
    return moves(
        *unpack(circuit),
        split_angle=split_angle,
        extended=extended,
        shift_angle=shift_angle,
        target_phase=target_phase,
        include_kak=include_kak,
    )


def rewrite(ops, move):
    """Internal fast path for a freshly matched move."""
    return move._patch.apply(ops)


def _resolve(width, ops, move):
    options = {}
    if move.name in ("single_rz", "single_px"):
        options["split_angle"] = move.angle
    if move.name == "shift_px":
        options["shift_angle"] = move.angle
    if move.name == "transfer_px":
        options["target_phase"] = move.angle
    for candidate in moves(
        width, ops, only=move.identity, include_kak=move.name == "kak", **options
    ):
        if move == candidate and (move._patch is None or move._patch == candidate._patch):
            return rewrite(ops, candidate)
    raise ValueError("Move is not applicable to this circuit")


def bind_identity(circuit, move):
    """Freeze this substitution, including all free angles, for use either way."""
    width, ops = unpack(circuit)
    out = _resolve(width, ops, move)
    return BoundIdentity(move.identity, width, (tuple(ops), tuple(out)))


def apply_move(circuit, move):
    """Perform only the requested move. Call pruning separately if desired."""
    if isinstance(move, BoundIdentity):
        return move.apply(circuit)
    width, ops = unpack(circuit)
    return restore(circuit, width, _resolve(width, ops, move))
