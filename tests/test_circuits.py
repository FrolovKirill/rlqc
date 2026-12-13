from math import pi

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

from rlqc import PX, circuit_to_matrix, matrix_to_circuit, random_circuit, simplify


def test_original_px_convention_and_binding():
    phase = Parameter("p")
    circuit = QuantumCircuit(1)
    circuit.append(PX(phase, 1.1), [0])
    with pytest.raises(ValueError, match="Bind"):
        circuit_to_matrix(circuit)
    bound = circuit.assign_parameters({phase: 0.4})
    expected = QuantumCircuit(1)
    expected.u(1.1, pi / 2 - 0.4, 0.4 - pi / 2, 0)
    assert Operator(bound).equiv(Operator(expected))
    assert Operator(matrix_to_circuit(circuit_to_matrix(bound))).equiv(Operator(expected))


def test_zero_phase_negative_angles_and_cancelling_channels():
    circuit = QuantumCircuit(2)
    circuit.append(PX(0, -0.2), [0])
    circuit.append(PX(0.9, -0.9), [0])
    circuit.rz(0.7, 0)
    circuit.cz(1, 0)
    circuit.rz(-1, 0)
    circuit.rz(1, 1)
    matrix = circuit_to_matrix(circuit)
    assert matrix.shape == (2, 5, 5)
    assert matrix[0, 3, 4] == 1
    assert Operator(circuit).equiv(Operator(matrix_to_circuit(matrix)))


def test_empty_and_zero_rotations():
    circuit = QuantumCircuit(2)
    circuit.rz(0, 0)
    circuit.append(PX(1, 0), [1])
    matrix = circuit_to_matrix(circuit)
    assert matrix.shape == (2, 0, 5)
    assert matrix_to_circuit(matrix) == QuantumCircuit(2)


def test_register_indices_and_idle_layers():
    a, b = QuantumRegister(2), QuantumRegister(2)
    circuit = QuantumCircuit(a, b)
    circuit.cz(b[0], a[1])
    circuit.cz(a[0], a[1])
    circuit.cz(b[0], b[1])
    m = circuit_to_matrix(circuit)
    assert m[1, 0, 4] == m[0, 1, 3] == m[2, 1, 3] == 1
    padded = np.insert(m, 1, 0, axis=1)
    before = padded.copy()
    np.testing.assert_array_equal(simplify(padded), m)
    np.testing.assert_array_equal(padded, before)
    assert Operator(circuit).equiv(Operator(matrix_to_circuit(m)))


def test_reject_unrepresentable_circuits():
    c = QuantumCircuit(3)
    c.cz(0, 2)
    with pytest.raises(ValueError, match="adjacent"):
        circuit_to_matrix(c)
    c = QuantumCircuit(1)
    c.h(0)
    with pytest.raises(ValueError, match="Unsupported"):
        circuit_to_matrix(c)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((1, 2, 4)),
        np.array([[[0, 0, 0, 1, 0]]]),
        np.array([[[0, 0, 0, 0, 1]], [[1, 0, 0, 0, 0]]]),
        np.array([[[0, 0, 0, 1, 1]], [[0, 0, 0, 0, 0]]]),
        np.array([[[1, 0, 1, 0, 0]]]),
        np.array([[[0, 0, np.nan, 0, 0]]]),
    ],
)
def test_invalid_tensor(bad):
    with pytest.raises(ValueError):
        matrix_to_circuit(bad)


@pytest.mark.parametrize("width", range(1, 6))
def test_round_trip(width):
    c = random_circuit(width, 30, seed=width)
    assert c.size() == 30
    m = circuit_to_matrix(c)
    assert m.shape == (width, c.depth(), 5)
    assert Operator(c).equiv(Operator(matrix_to_circuit(m)), atol=1e-10, rtol=1e-10)
