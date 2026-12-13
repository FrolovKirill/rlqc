"""Compare verified analytical synthesis with full KAK on identical two-wire windows."""

from argparse import ArgumentParser
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import numpy as np
import qiskit
from qiskit.quantum_info import Operator

from rlqc import prepare_circuits
from rlqc.circuits import to_circuit, unpack
from rlqc.matching import Index
from rlqc.synthesis import _method, _synthesize, two_qubit_windows


def collect(count, steps, seed):
    circuits = prepare_circuits(count, 100, steps, qubits=12, seed=seed)
    return [
        (block, q) for c in circuits for _, block, q, _ in two_qubit_windows(Index(*unpack(c)))
    ]


def cz_count(block):
    return sum(g.kind == "cz" for g in block)


def operator(block, q):
    return Operator(to_circuit(2, [replace(op, q=op.q - q) for op in block]))


def validate(windows):
    # Independent validation and warm-up. Both timed paths still evaluate
    # their input/output matrices and check equivalence on every call.
    for block, q in windows:
        original = operator(block, q)
        counts = []
        # Force the applicable analytical method so a fallback cannot hide a failure.
        for method in dict.fromkeys((_method(block), "auto", "kak")):
            out = _synthesize(block, q, method)
            if out is None or not original.equiv(operator(out, q), atol=1e-10, rtol=1e-10):
                raise RuntimeError(f"Failed operator check: {method}, {block}")
            counts.append(cz_count(out))
        if len(set(counts)) != 1:
            raise RuntimeError(f"CZ counts differ: {counts}, {block}")


def measure(windows, method, repeats):
    times = {method: [], "kak": []}
    for i in range(repeats):
        for mode in ("kak", method) if i % 2 else (method, "kak"):
            start = perf_counter_ns()
            for block, q in windows:
                if _synthesize(block, q, mode) is None:
                    raise RuntimeError(f"Unverified result: {mode}")
            times[mode].append((perf_counter_ns() - start) / 1000 / len(windows))
    analytical, baseline = median(times[method]), median(times["kak"])
    print(
        f"{method:12} {len(windows):5} {analytical:10.2f} {baseline:10.2f} {baseline / analytical:8.2f}x"
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--number", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 500])
    args = parser.parse_args()
    if args.number < 1 or args.repeats < 1 or min(args.steps) < 0:
        parser.error("Expected positive number/repeats and nonnegative steps")
    print(
        f"Qiskit {qiskit.__version__}, NumPy {np.__version__}, seed={args.seed}, "
        f"{args.number} circuits, median of {args.repeats} runs (us/window)"
    )
    for steps in args.steps:
        windows = collect(args.number, steps, args.seed)
        validate(windows)
        print(f"steps={steps}, fallback={sum(_method(b) == 'kak' for b, _ in windows)}")
        print("method           n  candidate   full KAK   speedup")
        for method in ("one_active", "two_cz", "auto"):
            subset = (
                windows
                if method == "auto"
                else [(b, q) for b, q in windows if _method(b) == method]
            )
            if subset:
                measure(subset, method, args.repeats)


if __name__ == "__main__":
    main()
