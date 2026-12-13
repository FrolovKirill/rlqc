"""Commute an RZ past a CZ, then cancel the adjacent pair with pruning."""

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import apply_move, find_moves, pruning

circuit = QuantumCircuit(2)
circuit.cz(0, 1)
circuit.rz(0.4, 0)
circuit.cz(0, 1)

print("Before", circuit.depth(), "layers,", circuit.size(), "gates")
move = next(m for m in find_moves(circuit) if m.name == "rz_cz")
result = pruning(apply_move(circuit, move))
print("After", result.depth(), "layers,", result.size(), "gates")
assert Operator(circuit).equiv(Operator(result))
assert result.size() == 1
