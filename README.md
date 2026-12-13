# rlqc

I started this side project in 2024, put it aside for a couple of years, and recently decided to finish it.

I want to see if a reinforcement learning agent can shorten quantum circuits more than simple search heuristics can. So far, I've written the code to find and apply rewrites on circuits built from RZ, PX and CZ gates. I haven't trained an agent yet.

## Five gates, 20 possible moves

![Three CZ gates interleaved with two PX rotations become two parallel RZ gates followed by one PX. Depth drops from five to two.](assets/triple-cz.svg)

The purple dots mark CZ gates. The two PX gates rotate by π/2 around perpendicular axes. With default settings, `find_moves` returns 20 candidates across six rule families. Here are two ways to reduce the CZ count in a single step.

| Move | CZ gates | Total gates | Depth |
|---|---:|---:|---:|
| Original circuit | 3 | 5 | 5 |
| `quarter_cz` on the first two CZ gates | 2 | 7 | 6 |
| `triple_cz` on all three, shown above | 0 | 3 | 2 |

Both moves preserve the circuit's unitary up to global phase. The first saves a CZ at the cost of an extra layer. In a larger circuit, a move can also expose a cancellation on a neighboring wire. A policy has to decide which trade-offs are worth taking.

## Try it

From the project root, install the locked dependencies with [uv](https://docs.astral.sh/uv/). The package requires Python 3.11 or newer.

```sh
uv sync --locked --python 3.12
uv run python examples/compare_moves.py
```

The [example](examples/compare_moves.py) builds the circuit above, applies each move independently and checks both results with Qiskit. To try a single move from the project root, run `uv run python` and paste the following snippet.

```python
from qiskit.quantum_info import Operator

from examples.compare_moves import example
from rlqc import apply_move, find_moves

circuit = example()
move = next(m for m in find_moves(circuit) if m.identity == "triple_cz")
shorter = apply_move(circuit, move)

assert Operator(circuit).equiv(Operator(shorter))
print(shorter.draw(output="text"))
```

## What can a policy control?

- **Where to act.** `find_moves(circuit)` matches both sides of 14 identities. Some moves deliberately grow the circuit, such as inserting a pair of CZ gates.
- **Which angles to use.** Supply `split_angle`, `shift_angle` or `target_phase` to explore continuous choices when splitting or redistributing rotations.
- **When to simplify.** `apply_move` performs one substitution. Call `pruning` separately to merge rotations and cancel adjacent CZ pairs.
- **When to resynthesize a block.** Single-qubit runs can be reduced to at most two gates. Pass `include_kak=True` to `find_moves` to also consider two-qubit resynthesis.

Inputs use numeric angles in radians and nearest-neighbor CZ gates on a line. Bind parameters and remove measurements first. The argument order is `PX(phase, rotation)`, equivalent to Qiskit's `U(rotation, π/2 − phase, phase − π/2)`.

## Two-qubit benchmark

`resynthesize_two_qubit(circuit, method="auto")` tries an analytical construction when at most one wire carries PX rotations or when the block contains exactly two CZ gates. Other blocks go through Qiskit's full KAK decomposition. Every candidate undergoes a 4 × 4 operator check.

```sh
uv run python examples/benchmark_synthesis.py --number 100 --seed 42 --steps 0 500 --repeats 21
```

The benchmark generates 100 circuits with 12 qubits and 100 gates each. It compares automatic selection and forced KAK on identical two-qubit blocks, before and after random rewrites. The generator uses its default subset of rules and prunes both batches.

| Input | Analytical blocks | Auto (µs/block) | Full KAK (µs/block) | Speedup |
|---|---:|---:|---:|---:|
| After initial pruning | 387 / 420 | 19.34 | 39.34 | 2.03× |
| After 500 random steps | 343 / 373 | 21.61 | 42.86 | 1.98× |

Both methods returned equivalent operators and the same CZ count on all 793 blocks. Times are medians of 21 passes on macOS arm64 with Python 3.12.12, Qiskit 2.6.3 and NumPy 2.5.5. They include synthesis and verification, excluding circuit generation and block selection. The speedup measures local resynthesis only.

## More experiments

```sh
# Commute an RZ through a CZ, then cancel the exposed pair.
uv run python examples/one_move.py

# Generate equivalent circuit pairs and compare their outputs on sampled states.
uv run python examples/batch.py --workers 2 --verify

# Run the tests and style checks.
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

## Background

- [Fösel et al., *Quantum circuit optimization with deep reinforcement learning*](https://arxiv.org/abs/2103.07585) motivated the choice of local rewrites as actions for a policy.
- The `px_rz` and `px_pi_cz` identities follow the [PhasedX exchange rules in Google Research's rl4circopt](https://github.com/google-research/google-research/blob/1d49f2c0d5506a6e11115726164d42f6b7b7b95a/rl4circopt/rules.py#L374-L527). In `rlqc`, the phase comes first in `PX(phase, rotation)`.
- [Shende, Bullock and Markov](https://arxiv.org/abs/quant-ph/0308045) discuss how to recognize two-qubit operators that require fewer entangling gates.
- The benchmark uses Qiskit's [TwoQubitBasisDecomposer](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.synthesis.TwoQubitBasisDecomposer) with CZ as the entangling gate and approximation disabled.

## License

[MIT](LICENSE)
