from math import pi

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import (
    PX,
    apply_move,
    circuit_to_matrix,
    find_moves,
    matrix_to_circuit,
    resynthesize_two_qubit,
)
from rlqc.circuits import unpack
from rlqc.synthesis import _matrix


def check(source, out, count=None):
    assert Operator(source).equiv(Operator(out), atol=1e-10, rtol=1e-10)
    if count is not None:
        assert out.count_ops().get("cz", 0) == count


def compare(source, method):
    baseline = resynthesize_two_qubit(source, method="kak")
    check(source, baseline)
    result = resynthesize_two_qubit(source, method=method)
    check(source, result, baseline.count_ops().get("cz", 0))
    return result


@pytest.mark.parametrize("active", [0, 1])
def test_one_active_random_chains(active):
    rng = np.random.default_rng(324)
    for n in [2, 3, 4, 5, 17, 101]:
        c = QuantumCircuit(2)
        c.cz(1, 0)
        for _ in range(n - 1):
            c.append(PX(*rng.uniform(-pi, pi, 2)), [active])
            c.rz(rng.uniform(-pi, pi), active)
            c.rz(rng.uniform(-pi, pi), 1 - active)
            c.cz(0, 1)
        out = compare(c, "one_active")
        assert out.count_ops().get("cz", 0) <= 2
        assert out == resynthesize_two_qubit(c)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 2000, 2001])
def test_relative_phase_on_passive_wire(n):
    c = QuantumCircuit(2)
    for _ in range(n):
        c.cz(1, 0)
    check(c, resynthesize_two_qubit(c, method="one_active"), n % 2)


@pytest.mark.parametrize(
    "theta,count",
    [
        (0, 0),
        (pi, 0),
        (2 * pi, 0),
        (pi / 2, 1),
        (-pi / 2, 1),
        (pi + 1e-8, 2),
        (pi / 2 + 1e-8, 2),
        (-0.27, 2),
    ],
)
@pytest.mark.parametrize("flip", [False, True])
def test_two_cz_effective_diagonal_or_flip(theta, count, flip):
    for q in [0, 1]:
        c = QuantumCircuit(2)
        c.cz(0, 1)
        # Both wires contain PX. Only the product on one wire is monomial.
        c.append(PX(0.2, 0.64), [q])
        c.append(PX(0.2, (pi if flip else 0) - 0.64), [q])
        c.rz(-0.51, q)
        c.rz(0.43, 1 - q)
        c.append(PX(0.71, theta), [1 - q])
        c.cz(1, 0)
        out = resynthesize_two_qubit(c, method="two_cz")
        check(c, out, count)
        assert out == resynthesize_two_qubit(c)
        if not flip:
            simple = QuantumCircuit(2)
            simple.cz(0, 1)
            simple.append(PX(0.71, theta), [1 - q])
            simple.rz(-0.51, q)
            simple.cz(1, 0)
            check(simple, resynthesize_two_qubit(simple, method="one_active"), count)


def test_both_wires_mix_and_outer_gates_survive():
    rng = np.random.default_rng(11)
    for _ in range(20):
        c = QuantumCircuit(2)
        c.rz(0.25, 0)
        c.cz(1, 0)
        for _ in range(3):
            for q in (0, 1):
                c.rz(rng.uniform(-pi, pi), q)
                c.append(PX(*rng.uniform(-pi, pi, 2)), [q])
        c.cz(0, 1)
        c.append(PX(0.3, 0.42), [1])
        out = compare(c, "two_cz")
        assert out.count_ops()["cz"] == 2
        assert out.size() <= 8
        assert out.data[0] == c.data[0] and out.data[-1] == c.data[-1]
        matrix = resynthesize_two_qubit(circuit_to_matrix(c))
        check(c, matrix_to_circuit(matrix), 2)
        np.testing.assert_allclose(_matrix(unpack(c)[1], 0), Operator(c).data, atol=1e-12)


def test_auto_selects_analytic_on_offset_pair(monkeypatch):
    def fail(*args):
        pytest.fail("Unexpected KAK call")

    monkeypatch.setattr("rlqc.synthesis._kak", fail)
    for active in [1, 2]:
        c = QuantumCircuit(5)
        c.cz(2, 1)
        for x in (0.3, 0.6, 0.9):
            c.append(PX(x, x + 0.1), [1])
            c.rz(x, 4)
            if active == 2:
                c.append(PX(x, -x), [2])
                c.rz(-x, 0)
            else:
                c.cz(1, 2)
        c.cz(2, 1)
        [m] = [m for m in find_moves(c, include_kak=True) if m.name == "kak"]
        check(c, apply_move(c, m), 2)


def test_full_kak_fallback_and_invalid_methods():
    c = QuantumCircuit(2)
    for i in range(4):
        c.cz(0, 1)
        if i != 3:
            c.append(PX(0.71 * i, 0.32 + i), [0])
            c.append(PX(0.18 * i, 0.34 + i), [1])
    out = resynthesize_two_qubit(c)
    check(c, out)
    assert out == resynthesize_two_qubit(c, method="kak")
    for method in ["two_cz", "one_active", "other"]:
        with pytest.raises(ValueError):
            resynthesize_two_qubit(c, method=method)
    with pytest.raises(ValueError):
        resynthesize_two_qubit(QuantumCircuit(3))
