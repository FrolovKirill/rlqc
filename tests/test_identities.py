from dataclasses import replace
from math import pi

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from rlqc import (
    IDENTITIES,
    PX,
    RESYNTHESIS,
    ExpansionOptions,
    apply_move,
    bind_identity,
    circuit_to_matrix,
    find_moves,
    full_expansion,
    matrix_to_circuit,
)
from rlqc.circuits import to_circuit
from rlqc.identities import unique_identities
from rlqc.matching import instantiate

H = pi / 2


def qc(c):
    return matrix_to_circuit(c) if isinstance(c, np.ndarray) else c


def equivalent(c, d):
    assert Operator(qc(c)).equiv(Operator(qc(d)), atol=1e-10, rtol=1e-10)


def same_word(c, d):
    a, b = (circuit_to_matrix(qc(x)) for x in (c, d))
    # The physical CZ is symmetric and carries no parameter.
    if a.shape != b.shape:
        return False
    return np.allclose(a[:, :, :3], b[:, :, :3], atol=1e-11, rtol=0) and np.array_equal(
        a[:, :, 3:].sum(axis=2), b[:, :, 3:].sum(axis=2)
    )


def test_catalog_is_undirected():
    flipped = [replace(t, left=t.right, right=t.left, name="duplicate") for t in IDENTITIES]
    assert unique_identities([*IDENTITIES, *flipped]) == IDENTITIES
    assert len({t.name for t in IDENTITIES}) == len(IDENTITIES) == 14
    assert set(RESYNTHESIS) == {"fuse_local", "kak"}


@pytest.mark.parametrize("eq", IDENTITIES, ids=lambda e: e.name)
@pytest.mark.parametrize("as_matrix", [False, True])
def test_both_directions_from_scratch(eq, as_matrix):
    # Derive no reverse move from history. The opposite side must be
    # recognized independently, including after Qiskit reschedules it.
    for sign in [-1, 1]:
        params = {
            "h": H,
            "s": sign * H,
            "t": 1.1,
            "x": 0.31,
            "y": -0.2,
            "g": 0.49,
            "f": 0.3,
            "d": 0.14,
            "p": 0.44,
        }
        wires = (1, 1 + sign, 1 - sign)
        for src, dst, name in eq.orientations():
            a, b = [
                to_circuit(3, instantiate(word, params, wires, [], [])) for word in (src, dst)
            ]
            equivalent(a, b)
            source = circuit_to_matrix(a) if as_matrix else a
            matched = [
                m
                for m in find_moves(
                    source,
                    split_angle=params["x"],
                    target_phase=params["p"],
                    shift_angle=params["d"],
                )
                if m.identity == eq.name and m.name == name
            ]
            targets = [apply_move(source, m) for m in matched]
            for actual in targets:
                equivalent(a, actual)
            assert any(same_word(target, b) for target in targets), (eq.name, src, matched)


def test_quarter_triple_and_wrong_angles():
    for offset in (0, 0.0001):
        c = QuantumCircuit(2)
        c.cz(1, 0)
        c.append(PX(0.35, H + offset), [0])
        c.cz(0, 1)
        c.append(PX(0.35 - H, H), [0])
        c.cz(1, 0)
        ms = find_moves(c)
        triples = [m for m in ms if m.name == "triple_cz"]
        quarters = [m for m in ms if m.name == "quarter_cz" and m.first == 0]
        if offset:
            assert not triples and not quarters
            continue
        assert len(quarters) == 2
        for m in quarters:
            out = apply_move(c, m)
            assert out.count_ops()["cz"] == 2
            equivalent(c, out)
        [m] = triples
        out = apply_move(c, m)
        assert out.count_ops() == {"rz": 2, "px": 1}
        assert out.depth() == 2
        equivalent(c, out)
        [inverse] = [v for v in find_moves(out) if v.identity == m.identity]
        assert same_word(c, apply_move(out, inverse))


def test_shift_full_and_empty_endpoints():
    c = QuantumCircuit(2)
    c.cz(0, 1)
    c.append(PX(0.42, 0.6), [0])
    c.cz(0, 1)
    d = 0.27
    options = [m for m in find_moves(c, shift_angle=d) if m.name == "shift_px"]
    assert sorted(m.angle for m in options) == [-d, d]
    for move in options:
        out = apply_move(c, move)
        equivalent(c, out)
        assert out.size() == 5
        assert out.data[0].operation.rotation == pytest.approx(-move.angle)
        assert out.data[-1].operation.rotation == pytest.approx(move.angle)
        assert any(
            same_word(c, apply_move(out, m))
            for m in find_moves(out, shift_angle=d)
            if m.name == "shift_px"
        )


def test_transfer_and_blocker_on_other_wire():
    c = QuantumCircuit(4)
    c.cz(1, 2)
    c.append(PX(-0.21, -0.82), [2])
    c.append(PX(0.62, 0.73), [3])
    c.cz(2, 1)
    [move] = [m for m in find_moves(c, target_phase=0.56) if m.name == "transfer_px"]
    out = apply_move(c, move)
    equivalent(c, out)
    assert any(
        g.operation.name == "px"
        and g.operation.params == [0.56, -0.82]
        and g.qubits == (out.qubits[1],)
        for g in out.data
    )
    assert any(
        same_word(c, apply_move(out, m)) for m in find_moves(out) if m.name == "transfer_px"
    )
    blocked = QuantumCircuit(3)
    blocked.cz(1, 2)
    blocked.append(PX(0.21, H), [2])
    blocked.cz(0, 1)
    blocked.cz(2, 1)
    assert not {m.name for m in find_moves(blocked, include_kak=True)} & {
        "quarter_cz",
        "transfer_px",
        "kak",
    }


def test_mirror_changes_edge_order():
    c = QuantumCircuit(3)
    for i, t in enumerate([0.12, 0.73, -0.21]):
        c.cz(1, 2 * (i % 2))
        c.append(PX(0.8, t), [1])
    c.cz(1, 2)
    [move] = [m for m in find_moves(c) if m.name == "mirror_cz"]
    out = apply_move(c, move)
    assert set(out.data[0].qubits) == {out.qubits[1], out.qubits[2]}
    equivalent(c, out)


@pytest.mark.parametrize("matrix", [True, False])
@pytest.mark.parametrize("name", RESYNTHESIS)
def test_synthesis_witness_is_reversible(matrix, name):
    c = QuantumCircuit(4)
    if name == "kak":
        for i in range(5):
            c.cz(1, 2)
            if i < 4:
                c.append(PX(0.15 * i, 0.19 + i), [1])
                c.rz(0.3, 3)
    else:
        for i in range(4):
            c.append(PX(0.15 * i, 0.19 + i), [1])
    source = circuit_to_matrix(c) if matrix else c
    [move] = [m for m in find_moves(source, include_kak=True) if m.name == name]
    pair = bind_identity(source, move)
    out = apply_move(source, pair)
    if name == "kak":
        assert qc(out).count_ops().get("cz", 0) <= 2
        assert qc(out).count_ops().get("rz", 0) >= 4
    else:
        assert qc(out).size() <= 2
    equivalent(c, out)
    assert same_word(c, apply_move(out, pair))
    with pytest.raises(ValueError):
        apply_move(QuantumCircuit(4), pair)


def test_random_chains_with_new_parameters():
    c = QuantumCircuit(3)
    c.cz(0, 1)
    c.append(PX(0.4, H), [1])
    c.cz(1, 0)
    options = ExpansionOptions(
        extended=True,
        auto_prune=False,
        include_kak=True,
        split_angle=None,
        shift_angle=0.8,
        target_phase=-0.9,
    )
    out, depth = full_expansion(c, 20, seed=44, options=options)
    assert out.depth() == depth[-1]
    equivalent(c, out)


def test_deduplicate_equivalent_sites_with_idle_wire():
    c = QuantumCircuit(3)
    c.cz(0, 1)
    c.rz(0.5, 2)
    c.cz(1, 0)
    c.cz(0, 1)
    [cancel] = [m for m in find_moves(c) if m.name == "double_c"]
    assert apply_move(c, cancel).size() == 2


def test_both_signs_of_continuous_shift_at_one_site():
    c = QuantumCircuit(2)
    for t in (0.2, 0.45):
        c.append(PX(0.8, t), [0])
        c.cz(1, 0)
    c.append(PX(0.8, -0.7), [0])
    shifts = [m for m in find_moves(c, shift_angle=0.1) if m.name == "shift_px"]
    assert sorted(m.angle for m in shifts) == [-0.1, 0.1]
    for move in shifts:
        out = apply_move(c, move)
        equivalent(c, out)
        assert out.data[0].operation.rotation == pytest.approx(0.2 - move.angle)
        assert out.data[4].operation.rotation == pytest.approx(-0.7 + move.angle)


def test_kak_on_two_active_wires_is_opt_in():
    c = QuantumCircuit(2)
    c.cz(0, 1)
    for i in range(4):
        c.append(PX(0.34 * i, 0.6 + i), [0])
        c.append(PX(0.12 * i, 0.2 - i), [1])
        c.cz(1, 0)
    assert not any(m.name == "kak" for m in find_moves(c))
    [move] = [m for m in find_moves(c, include_kak=True) if m.name == "kak"]
    out = apply_move(c, move)
    assert out.count_ops()["cz"] <= 3
    equivalent(c, out)
    with pytest.raises(ValueError):
        find_moves(c, extended=False, include_kak=True)


def test_bind_opposite_rotations_even_if_they_cancel_completely():
    c = QuantumCircuit(1)
    c.rz(0.23, 0)
    c.rz(-0.23, 0)
    [merge] = [m for m in find_moves(c) if m.identity == "rz_sum" and m.name == "double_rz"]
    pair = bind_identity(c, merge)
    empty = pair.apply(c)
    assert empty.size() == 0
    assert pair.apply(empty) == c
