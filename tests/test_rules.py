from math import pi, tau

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import (
    PX,
    Move,
    apply_move,
    circuit_to_matrix,
    find_moves,
    matrix_to_circuit,
    pruning,
    random_circuit,
)


def equivalent(a, b):
    return Operator(a).equiv(Operator(b), atol=1e-10, rtol=1e-10)


def test_prune_cascade_and_ignore_disjoint_gates():
    c = QuantumCircuit(3)
    c.cz(0, 1)
    c.rz(0.4, 1)
    c.append(PX(0.2, 0.7), [0])
    c.rz(0.7, 2)
    c.append(PX(0.2 + tau, -0.7), [0])
    c.rz(-0.4, 1)
    c.cz(1, 0)
    result = pruning(c)
    assert result.size() == 1
    assert equivalent(c, result)
    assert pruning(result) == result
    assert c.size() == 7


@pytest.mark.parametrize("angle", [pi / 2, pi + 0.003])
def test_general_px_is_a_barrier(angle):
    c = QuantumCircuit(2)
    c.cz(0, 1)
    c.append(PX(0, angle), [1])
    c.cz(0, 1)
    assert {m.name for m in find_moves(c, extended=False)} == {"single_px"}
    assert "px_pi_cz" not in {m.name for m in find_moves(c)}
    assert pruning(c).size() == 3
    only_px = QuantumCircuit(2)
    only_px.append(PX(0, angle), [1])
    assert not equivalent(c, only_px)


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_px_crossing_both_directions_and_correction(q, before, reverse):
    c = QuantumCircuit(2)
    if before:
        c.cz(int(reverse), int(not reverse))
    c.append(PX(-0.7, -pi), [q])
    c.rz(3 * pi, 1 - q)
    if not before:
        c.cz(int(reverse), int(not reverse))
    options = [m for m in find_moves(c) if m.name == "px_pi_cz"]
    assert len(options) == 2
    for m in options:
        out = apply_move(c, m)
        assert equivalent(c, out)
        assert out.size() == (4 if m.correction is None else 2)


def test_cz_crossing_across_idle_layers_preserves_opposite_wire():
    c = QuantumCircuit(3)
    c.append(PX(0.3, pi), [1])
    c.append(PX(0.6, 1), [2])
    c.rz(0.3, 2)
    c.cz(2, 1)
    c.cz(0, 1)
    for m in find_moves(c):
        assert equivalent(c, apply_move(c, m))
    assert any(m.name == "px_pi_cz" for m in find_moves(c))
    with pytest.raises(ValueError):
        apply_move(c, Move("double_c", 3, 4))


def test_rz_crossing_exposes_cz_cancellation():
    c = QuantumCircuit(2)
    c.cz(0, 1)
    c.rz(pi, 1)
    c.cz(1, 0)
    options = [move for move in find_moves(c) if move.name == "rz_cz"]
    assert len(options) == 2
    for move in options:
        result = pruning(apply_move(c, move))
        assert result.size() == result.depth() == 1
        assert equivalent(c, result)


def test_every_rule_on_matrices_and_circuits():
    names = set()
    for seed in range(6):
        c = random_circuit(3, 12, seed=seed)
        c.append(PX(0, pi), [1])
        c.append(PX(0, -1), [1])
        c.rz(0.6, 1)
        c.rz(1.3, 1)
        c.cz(1, 2)
        c.cz(2, 1)
        c.append(PX(0.2, 0.7), [1])
        c.cz(1, 2)
        c.append(PX(0.2, 0.9), [1])
        c.cz(2, 1)
        m = circuit_to_matrix(c)
        before = m.copy()
        for source in (m, c):
            for move in find_moves(source):
                names.add(move.name)
                out = apply_move(source, move)
                assert equivalent(c, matrix_to_circuit(out) if source is m else out), move
        np.testing.assert_array_equal(m, before)
        assert equivalent(c, matrix_to_circuit(pruning(m)))
        np.testing.assert_array_equal(pruning(pruning(m)), pruning(m))
    assert names == {
        "double_c",
        "single_rz",
        "double_rz",
        "single_px",
        "double_px",
        "px_rz",
        "rz_cz",
        "px_pi_cz",
        "insert_cz_pair",
        "swap_cz",
        "fold_cz",
        "unfold_cz",
        "transfer_px",
        "shift_px",
        "spread_cz",
        "fuse_local",
    }
