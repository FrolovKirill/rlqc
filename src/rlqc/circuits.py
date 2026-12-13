"""Numeric RZ/PX and nearest-neighbor CZ circuits, modulo global phase."""

from dataclasses import dataclass
from math import isfinite, pi, tau
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CZGate, RZGate


class PX(Gate):
    """Phased X rotation equivalent to U(rotation, pi/2 - phase, phase - pi/2)."""

    def __init__(self, phase, rotation):
        super().__init__("px", 1, [phase, rotation])

    @property
    def phase(self):
        return self.params[0]

    @property
    def rotation(self):
        return self.params[1]

    def _define(self):
        qc = QuantumCircuit(1)
        qc.u(self.rotation, pi / 2 - self.phase, self.phase - pi / 2, 0)
        self.definition = qc


def random_circuit(qubits=5, gates=20, *, seed=None) -> QuantumCircuit:
    """Generate exactly gates instructions. seed may also be a NumPy generator."""
    if qubits < 1 or gates < 0:
        raise ValueError("Expected qubits >= 1 and gates >= 0")
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(qubits)
    for _ in range(gates):
        q = int(rng.integers(qubits))
        if qubits > 1 and rng.random() < 0.5:
            neighbor = 1 if q == 0 else q - 1
            if 0 < q < qubits - 1 and rng.random() < 0.5:
                neighbor = q + 1
            qc.cz(q, neighbor)
        elif rng.random() < 0.5:
            qc.append(PX(*rng.uniform(0, tau, 2)), [q])
        else:
            qc.rz(rng.uniform(0, tau), q)
    return qc


@dataclass(frozen=True, slots=True)
class Op:
    """q is the smaller index for CZ. reverse preserves Qiskit's operand order."""

    kind: Literal["rz", "px", "cz"]
    q: int
    angle: float = 0.0
    phase: float = 0.0
    reverse: bool = False

    @property
    def wires(self):
        return (self.q, self.q + 1) if self.kind == "cz" else (self.q,)


def schedule(width: int, ops: list[Op]) -> tuple[list[int], int]:
    """Earliest available layer on all wires touched by each operation."""
    free = [0] * width
    layers = []
    for op in ops:
        layer = max(free[q] for q in op.wires)
        layers.append(layer)
        for q in op.wires:
            free[q] = layer + 1
    return layers, max(free, default=0)


def _from_qiskit(qc: QuantumCircuit) -> list[Op]:
    if qc.parameters:
        raise ValueError("Bind all circuit parameters first")
    ops = []
    for instruction in qc.data:
        gate = instruction.operation
        q = qc.find_bit(instruction.qubits[0]).index if instruction.qubits else None
        if isinstance(gate, CZGate) and gate.ctrl_state == 1:
            other = qc.find_bit(instruction.qubits[1]).index
            if abs(q - other) != 1:
                raise ValueError("CZ requires adjacent qubits")
            ops.append(Op("cz", min(q, other), reverse=q > other))
        elif isinstance(gate, (PX, RZGate)):
            params = [float(p) for p in gate.params]
            if not all(map(isfinite, params)):
                raise ValueError("Gate parameters must be finite")
            if params[-1] != 0:
                ops.append(
                    Op(gate.name, q, params[-1], params[0] if isinstance(gate, PX) else 0)
                )
        else:
            raise ValueError(f"Unsupported operation: {gate.name}")
    return ops


def _from_matrix(matrix: np.ndarray) -> list[Op]:
    if matrix.ndim != 3 or matrix.shape[2] != 5:
        raise ValueError("Expected shape (qubits, depth, 5)")
    if matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all():
        raise ValueError("Expected finite real numbers")
    ops = []
    # Iterate occupied cells in time order. The second wire of CZ is implicit.
    last_busy = [-1] * matrix.shape[0]
    for t, q in zip(*matrix.any(axis=2).T.nonzero()):
        q = int(q)
        rz, phase, angle, cz, reverse = map(float, matrix[q, t])
        if last_busy[q] == t:
            raise ValueError("Overlapping gates on a CZ wire")
        if sum((bool(rz), bool(phase or angle), bool(cz), bool(reverse))) != 1:
            raise ValueError("Multiple gates in one cell")
        if cz or reverse:
            if q + 1 >= matrix.shape[0] or (cz or reverse) != 1:
                raise ValueError("Invalid CZ marker")
            ops.append(Op("cz", q, reverse=bool(reverse)))
            last_busy[q + 1] = t
        elif rz:
            ops.append(Op("rz", q, rz))
        elif angle:
            ops.append(Op("px", q, angle, phase))
    return ops


def unpack(circuit: QuantumCircuit | np.ndarray) -> tuple[int, list[Op]]:
    if isinstance(circuit, QuantumCircuit):
        return circuit.num_qubits, _from_qiskit(circuit)
    if isinstance(circuit, np.ndarray):
        ops = _from_matrix(circuit)
        return circuit.shape[0], ops
    raise TypeError("Expected QuantumCircuit or numpy.ndarray")


def to_matrix(width: int, ops: list[Op]) -> np.ndarray:
    layers, depth = schedule(width, ops)
    result = np.zeros((width, depth, 5))
    for op, t in zip(ops, layers):
        cell = result[op.q, t]
        if op.kind == "cz":
            cell[3 + op.reverse] = 1
        elif op.kind == "rz":
            cell[0] = op.angle
        else:
            cell[1:3] = op.phase, op.angle
    return result


def to_circuit(width: int, ops: list[Op]) -> QuantumCircuit:
    qc = QuantumCircuit(width)
    for op in ops:
        if op.kind == "cz":
            qc.cz(*op.wires[::-1] if op.reverse else op.wires)
        elif op.kind == "rz":
            qc.rz(op.angle, op.q)
        else:
            qc.append(PX(op.phase, op.angle), [op.q])
    return qc


def restore(original, width: int, ops: list[Op]):
    if isinstance(original, QuantumCircuit):
        return to_circuit(width, ops)
    return to_matrix(width, ops)


def circuit_to_matrix(qc: QuantumCircuit) -> np.ndarray:
    return to_matrix(qc.num_qubits, _from_qiskit(qc))


def matrix_to_circuit(matrix: np.ndarray) -> QuantumCircuit:
    ops = _from_matrix(matrix)
    return to_circuit(matrix.shape[0], ops)


def simplify(matrix: np.ndarray) -> np.ndarray:
    """Compact idle layers without changing the order on any wire."""
    return to_matrix(*unpack(matrix))
