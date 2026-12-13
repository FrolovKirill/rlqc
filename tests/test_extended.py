"""Check explicit actions independently of any pruning policy."""

from math import pi, tau

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import (
    PX,
    ExpansionOptions,
    Move,
    apply_move,
    circuit_to_matrix,
    expansion,
    find_moves,
    full_expansion,
    matrix_to_circuit,
    prepare_circuits,
    pruning,
    random_circuit,
)


def select(circuit, name, **kwargs):
    return [m for m in find_moves(circuit, **kwargs) if m.name == name]


def check(before, after):
    assert Operator(before).equiv(Operator(after), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", ["single_rz", "single_px"])
@pytest.mark.parametrize("part", [0.1, -1.7, 2 * tau + 0.4, pi / 2])
def test_continuous_splits(name, part):
    c = QuantumCircuit(1)
    if name == "single_px":
        c.append(PX(0.73, pi), [0])
    else:
        c.rz(pi, 0)
    for source in (c, circuit_to_matrix(c)):
        options = select(source, name, split_angle=part)
        # Two orders of two identical halves give a single substitution.
        assert len(options) == (1 if part == pi / 2 else 2)
        for move in options:
            out = apply_move(source, move)
            if isinstance(out, np.ndarray):
                out = matrix_to_circuit(out)
            assert out.size() == 2
            assert out.data[int(not move.pi_first)].operation.params[-1] == pytest.approx(
                (part + pi) % tau - pi
            )
            check(c, out)
            check(c, pruning(out))


def test_bad_splits():
    c = QuantumCircuit(1)
    c.rz(0.7, 0)
    for part in (0, tau, 0.7, 0.7 - tau):
        assert not select(c, "single_rz", split_angle=part)
    for part in (float("nan"), float("inf"), 0, 0.7):
        with pytest.raises(ValueError):
            apply_move(c, Move("single_rz", 0, angle=part))


def test_pair_in_empty_circuit_and_triple_on_existing_edge():
    empty = QuantumCircuit(3)
    assert not find_moves(QuantumCircuit(1))
    assert select(empty, "insert_cz_pair") == [
        Move("insert_cz_pair", 0, wire=q) for q in (0, 1)
    ]
    for source in [empty, circuit_to_matrix(empty)]:
        pair = apply_move(source, Move("insert_cz_pair", 0, wire=1))
        if isinstance(pair, np.ndarray):
            pair = matrix_to_circuit(pair)
        assert pair.count_ops() == {"cz": 2}
        check(empty, pair)
        assert apply_move(pair, select(pair, "double_c")[0]).size() == 0
    c = QuantumCircuit(2)
    c.cz(1, 0)
    moves = select(c, "insert_cz_pair")
    assert len(moves) == 1
    triple = apply_move(c, moves[0])
    assert triple.count_ops() == {"cz": 3}
    assert pruning(triple).size() == 1
    check(c, triple)
    for wire in (-1, 1):
        with pytest.raises(ValueError):
            apply_move(c, Move("insert_cz_pair", 0, wire=wire))


def test_gaps_follow_both_wires_only():
    c = QuantumCircuit(4)
    c.rz(0.7, 3)
    c.rz(0.8, 0)
    c.cz(1, 2)
    c.cz(0, 1)
    c.append(PX(0.1, 0.2), [1])
    options = [m for m in select(c, "insert_cz_pair") if m.wire == 0]
    assert [m.first for m in options] == [0, 2, 3, 5]
    for m in options:
        out = apply_move(c, m)
        assert out.size() == c.size() + 2
        check(c, out)


@pytest.mark.parametrize("reverse", [False, True])
def test_swap_across_busy_outer_wires(reverse):
    c = QuantumCircuit(3)
    q = 2 if reverse else 0
    c.cz(q, 1)
    c.append(PX(-0.5, 0.9), [q])
    c.append(PX(0.4, -0.7), [2 - q])
    c.cz(1, 2 - q)
    [move] = select(c, "swap_cz")
    out = apply_move(c, move)
    check(c, out)
    assert [out.find_bit(b).index for b in out.data[1].qubits] == [1, 2 - q]
    assert [out.find_bit(b).index for b in out.data[2].qubits] == [q, 1]


def test_swap_then_explicit_cancellation():
    c = QuantumCircuit(3)
    c.cz(0, 1)
    c.cz(1, 2)
    c.cz(1, 0)
    assert not find_moves(c, extended=False)
    for move in select(c, "swap_cz"):
        swapped = apply_move(c, move)
        assert swapped.size() == 3
        [cancel] = select(swapped, "double_c")
        out = apply_move(swapped, cancel)
        check(c, out)
        assert out.size() == 1


@pytest.mark.parametrize("wire", [0, 1])
def test_spread_then_fold(wire):
    c = QuantumCircuit(2)
    c.cz(1, 0)
    spread = apply_move(c, Move("spread_cz", 0, wire=wire))
    assert pruning(spread).count_ops() == {"cz": 3, "px": 4}
    check(c, spread)
    [move] = select(spread, "fold_cz")
    folded = apply_move(spread, move)
    assert folded.size() == 5
    check(spread, folded)
    assert pruning(folded) == c


@pytest.mark.parametrize(
    "delta,blocked,expect",
    [(0, False, True), (pi, False, True), (0.02, False, False), (0, True, False)],
)
def test_fold_guards(delta, blocked, expect):
    c = QuantumCircuit(3)
    c.cz(0, 1)
    c.append(PX(0.31, 0.11), [1])
    c.rz(0.2, 0 if blocked else 2)
    c.cz(1, 0)
    c.append(PX(0.31 + delta, -1.34), [1])
    c.cz(0, 1)
    options = select(c, "fold_cz")
    assert bool(options) == expect
    for move in options:
        out = apply_move(c, move)
        assert out.count_ops()["cz"] == 1
        check(c, out)


def test_fuse_blocks_and_singular_angles():
    for seed in range(20):
        c = random_circuit(1, 10, seed=seed)
        [move] = select(c, "fuse_local")
        out = apply_move(c, move)
        assert out.size() <= 2
        check(c, out)
    for angle in [pi, 0.6]:
        c = QuantumCircuit(2)
        c.append(PX(0.7, angle), [0])
        c.rz(0.8, 1)
        c.append(PX(0.7 + pi, angle), [0])
        # The two axes are opposite. The sum template recognizes -angle
        # and the identical local synthesis result is deduplicated.
        [move] = select(c, "double_px")
        assert not select(c, "fuse_local")
        out = apply_move(c, move)
        assert out.size() == 1
        check(c, out)
    c = QuantumCircuit(1)
    c.rz(0.7, 0)
    c.append(PX(0.9, pi), [0])
    c.rz(0.3, 0)
    [move] = select(c, "fuse_local")
    out = apply_move(c, move)
    assert out.size() == 1
    check(c, out)


def test_explicit_mode_never_prunes_and_is_replayable():
    opts = ExpansionOptions(extended=True, auto_prune=False, split_angle=None)
    c = QuantumCircuit(2)
    pair, trace = full_expansion(c, 1, options=opts, seed=21)
    assert trace.tolist() == [2]
    assert pair.size() == 2
    assert full_expansion(pair, 0, options=opts)[0] == pair
    single = QuantumCircuit(1)
    single.rz(pi, 0)
    move, split = expansion(single, seed=23, options=opts)
    assert 0 < abs(move.angle) < pi and split.size() == 2
    assert split == apply_move(single, move)
    initial = random_circuit(4, 25, seed=77)
    out, depths = full_expansion(initial, 250, seed=32, options=opts)
    assert depths[-1] == out.depth()
    check(initial, out)
    args = {
        "number": 3,
        "length": 15,
        "iterations": 30,
        "qubits": 3,
        "seed": 5,
        "options": opts,
    }
    assert prepare_circuits(**args) == prepare_circuits(**args, workers=2)
