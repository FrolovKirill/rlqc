"""Build concrete equalities for one- and two-wire unitary synthesis."""

from cmath import exp
from functools import lru_cache
from heapq import merge
from itertools import groupby
from math import cos, pi, remainder, sin, tau

import numpy as np

from .analytic import local_block, one_active, two_cz
from .circuits import Op, restore, unpack
from .matching import near


def local_blocks(index):
    for wire in index.wires:
        for local, group in groupby(wire, key=lambda i: index.ops[i].kind != "cz"):
            if not local:
                continue
            ids = tuple(group)
            block = [index.ops[i] for i in ids]
            if len(block) > 2 or (
                len(block) == 2
                and all(g.kind == "px" for g in block)
                and not near(block[0].phase, block[1].phase)
            ):
                yield ids, tuple(local_block(block))


@lru_cache(maxsize=1)
def _decomposer():
    from qiskit.circuit.library import CZGate
    from qiskit.synthesis import TwoQubitBasisDecomposer

    return TwoQubitBasisDecomposer(CZGate(), euler_basis="U")


def _matrix(block, q):
    """Shared 4x4 evaluator for verification and KAK, in Qiskit bit order."""
    result = np.eye(4, dtype=complex)
    for op in block:
        if op.kind == "cz":
            result[3] *= -1
            continue
        if op.kind == "rz":
            z, w = exp(-0.5j * op.angle), 0j
        else:
            z, w = cos(op.angle / 2), 1j * exp(1j * op.phase) * sin(op.angle / 2)
        a, b = -w.conjugate(), z.conjugate()
        if op.q == q:
            gate = ((z, w, 0, 0), (a, b, 0, 0), (0, 0, z, w), (0, 0, a, b))
        else:
            gate = ((z, 0, w, 0), (0, z, 0, w), (a, 0, b, 0), (0, a, 0, b))
        result = np.asarray(gate) @ result
    return result


def _kak(matrix, q):
    circuit = _decomposer()(matrix, approximate=False)
    out = []
    for instruction in circuit.data:
        gate = instruction.operation
        first = circuit.find_bit(instruction.qubits[0]).index
        if gate.name == "cz":
            out.append(Op("cz", q, reverse=bool(first)))
        elif gate.name == "u":
            # U(t,a,b) = RZ(a+b) then PX(pi/2-a,t), modulo global phase.
            t, a, b = gate.params
            if not near(a + b, 0):
                out.append(Op("rz", q + first, remainder(a + b, tau)))
            if not near(t, 0):
                out.append(Op("px", q + first, t, remainder(pi / 2 - a, tau)))
        else:
            raise ValueError(f"Unexpected basis operation {gate.name}")
    return tuple(out)


def _verified(matrix, out, q):
    candidate = _matrix(out, q)
    overlap = np.vdot(matrix, candidate)
    return (
        abs(overlap) > 0
        and np.max(np.abs(matrix * (overlap / abs(overlap)) - candidate)) <= 1e-11
    )


def _method(block):
    active = {op.q for op in block if op.kind == "px"}
    if len(active) <= 1:
        return "one_active"
    return "two_cz" if sum(op.kind == "cz" for op in block) == 2 else "kak"


def _synthesize(block, q, method="auto"):
    """Input is a CZ-bounded block on the adjacent pair (q,q+1)."""
    selected = _method(block) if method == "auto" else method
    matrix = _matrix(block, q)
    if selected == "one_active":
        target = next((op.q for op in block if op.kind == "px"), q)
        out = one_active(block, q, target)
    elif selected == "two_cz":
        if sum(op.kind == "cz" for op in block) != 2:
            raise ValueError("two_cz requires exactly two CZ gates")
        out = two_cz(block, q)
    elif selected == "kak":
        out = _kak(matrix, q)
    else:
        raise ValueError(f"Unknown synthesis method: {method}")
    if _verified(matrix, out, q):
        return out
    if method == "auto" and selected != "kak":
        out = _kak(matrix, q)
        if _verified(matrix, out, q):
            return out
    # Numerical decomposition may silently round a near-special angle.
    return None


def resynthesize_two_qubit(circuit, *, method="auto"):
    """Synthesize an isolated pair, preserving the input type and any outer local gates.

    Methods: auto, one_active, two_cz, kak. This returns a verified candidate
    even if it costs more local gates. find_moves applies the improvement filter.
    """
    width, ops = unpack(circuit)
    if width != 2:
        raise ValueError("Expected exactly two qubits")
    positions = [i for i, g in enumerate(ops) if g.kind == "cz"]
    first, stop = (positions[0], positions[-1] + 1) if positions else (0, len(ops))
    out = _synthesize(ops[first:stop], 0, method)
    if out is None:
        raise ArithmeticError("Two-qubit synthesis did not pass operator verification")
    return restore(circuit, 2, [*ops[:first], *out, *ops[stop:]])


def two_qubit_windows(index):
    """Maximal two-wire runs bounded by CZs. External CZs split the run."""
    for q in range(len(index.wires) - 1):
        ids = []
        for i in merge(index.wires[q], index.wires[q + 1]):
            if ids and ids[-1] == i:
                continue
            op = index.ops[i]
            if op.kind == "cz" and op.q != q:
                ids.append(None)
            else:
                ids.append(i)
        for local, group in groupby(ids, key=lambda i: i is not None):
            if not local:
                continue
            run = list(group)
            positions = [k for k, i in enumerate(run) if index.ops[i].kind == "cz"]
            if len(positions) < 2:
                continue
            selected = tuple(run[positions[0] : positions[-1] + 1])
            block = [index.ops[i] for i in selected]
            yield selected, block, q, len(positions)


def kak_blocks(index):
    """Keep the existing action name, using full KAK only as needed."""
    for ids, block, q, ncz in two_qubit_windows(index):
        out = _synthesize(block, q)
        if out is not None and (sum(g.kind == "cz" for g in out), len(out)) < (ncz, len(block)):
            yield ids, out


SYNTHESIZERS = {"fuse_local": local_blocks, "kak": kak_blocks}
RESYNTHESIS = tuple(SYNTHESIZERS)
