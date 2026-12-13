"""Measure the effect of expansion on the same batch of starting circuits."""

from argparse import ArgumentParser
from statistics import mean

from qiskit.quantum_info import random_statevector

from rlqc import prepare_circuits


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--number", type=int, default=100)
    parser.add_argument("--qubits", type=int, default=12)
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--verify", action="store_true", help="Check one random input state per pair"
    )
    args = parser.parse_args()
    if args.number < 1:
        parser.error("--number must be positive")
    initial = None
    for steps in (0, args.iterations):
        circuits = prepare_circuits(
            args.number,
            args.length,
            steps,
            qubits=args.qubits,
            seed=args.seed,
            workers=args.workers,
        )
        if initial is None:
            initial = circuits
        depth = mean(c.depth() for c in circuits)
        size = mean(c.size() for c in circuits)
        print(f"steps={steps}  mean depth={depth:.2f}  mean size={size:.2f}")

    if args.verify:
        for i, (a, b) in enumerate(zip(initial, circuits)):
            state = random_statevector(2**args.qubits, seed=1000 + i)
            if not state.evolve(a).equiv(state.evolve(b), rtol=1e-9, atol=1e-10):
                raise ValueError(f"Statevector mismatch for circuit {i}")
        print(f"Statevector checks passed for {len(circuits)} pairs")


if __name__ == "__main__":
    main()
