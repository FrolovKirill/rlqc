"""Compare two different rewrites of the same five-gate circuit."""

from math import pi

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import PX, apply_move, find_moves


def example():
    h = pi / 2
    circuit = QuantumCircuit(2)
    circuit.cz(0, 1)
    circuit.append(PX(0, h), [0])
    circuit.cz(0, 1)
    circuit.append(PX(h, h), [0])
    circuit.cz(0, 1)
    return circuit


def report(label, circuit):
    cz = circuit.count_ops().get("cz", 0)
    print(f"{label:<12} {cz:>3} {circuit.size():>6} {circuit.depth():>6}")


def main():
    circuit = example()
    original = Operator(circuit)
    moves = find_moves(circuit)
    print(f"{len(moves)} candidates across {len({m.identity for m in moves})} families")
    print(f"{'Circuit':<12} {'CZ':>3} {'Gates':>6} {'Depth':>6}")
    report("original", circuit)
    for name in ("quarter_cz", "triple_cz"):
        move = next(m for m in moves if m.identity == name and m.first == 0)
        result = apply_move(circuit, move)
        assert original.equiv(Operator(result))
        report(name, result)


if __name__ == "__main__":
    main()
