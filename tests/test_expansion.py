import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import (
    circuit_to_matrix,
    expansion,
    full_expansion,
    matrix_to_circuit,
    prepare_circuits,
    random_circuit,
)


def test_no_moves_and_nondefault_iterations():
    c = QuantumCircuit(2)
    c.cz(1, 0)
    assert expansion(c) == (None, c)
    out, depths = full_expansion(c, 7)
    assert out == c
    np.testing.assert_array_equal(depths, np.ones(7))
    assert full_expansion(c, 0)[1].shape == (0,)
    with pytest.raises(ValueError):
        full_expansion(c, -1)


def test_long_chain_does_not_change_operator():
    c = random_circuit(4, 35, seed=87)
    for source in [c, circuit_to_matrix(c)]:
        out, depths = full_expansion(source, 500, seed=15)
        if isinstance(out, np.ndarray):
            out = matrix_to_circuit(out)
        assert depths.shape == (500,)
        assert depths[-1] == out.depth()
        assert Operator(c).equiv(Operator(out), atol=1e-10, rtol=1e-10)


def test_batch_honors_iterations_and_parallel_seed():
    options = {"number": 4, "length": 20, "qubits": 3, "seed": 13}
    initial = prepare_circuits(iterations=0, **options)
    serial = prepare_circuits(iterations=23, **options)
    parallel = prepare_circuits(iterations=23, workers=2, **options)
    assert serial == parallel
    assert serial != initial
    assert serial != prepare_circuits(iterations=10, **options)
    assert len(serial) == 4
    for a, b in zip(initial, serial):
        assert Operator(a).equiv(Operator(b), atol=1e-10, rtol=1e-10)
