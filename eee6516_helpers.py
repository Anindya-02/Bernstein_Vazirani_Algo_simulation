# EEE 6516 midterm assignment: helper functions (do not edit).
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.

"""Helpers for the EEE 6516 midterm simulation assignment.

Tested with Python 3.12.7, Qiskit 2.5.2, Qiskit Aer 0.17.2, NumPy 2.5.3.

Textbook qubit order (course decision N-1): qubit 0 is the LEFTMOST bit.
Qiskit prints bit strings the other way round (clbit 0 is the rightmost
character); every function below returns textbook order.
"""

import platform
import numpy as np
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# Gates that receive noise. Any other gate is first rewritten
# (transpiled) into these, so every gate in the run is noisy.
ONE_QUBIT_GATES = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
                   "rx", "ry", "rz", "p", "u", "sx"]
TWO_QUBIT_GATES = ["cx", "cy", "cz", "swap"]


# ------------------------------------------------------------ bit order
def to_textbook(counts):
    """Qiskit counts -> counts keyed in textbook order (clbit 0 left).

    Spaces between classical registers are removed first, so the result
    lists clbit 0, 1, 2, ... from left to right.
    """
    out = {}
    for key, n in counts.items():
        tb = key.replace(" ", "")[::-1]
        out[tb] = out.get(tb, 0) + n
    return dict(sorted(out.items()))


def marginal(tb_counts, positions):
    """Counts of the bits at `positions` (textbook-order indices)."""
    out = {}
    for key, n in tb_counts.items():
        sub = "".join(key[i] for i in positions)
        out[sub] = out.get(sub, 0) + n
    return dict(sorted(out.items()))


def probabilities(tb_counts):
    """Counts -> relative frequencies (same keys)."""
    total = sum(tb_counts.values())
    return {k: v / total for k, v in tb_counts.items()}


# ------------------------------------------------------------ statistics
def expectation_from_counts(tb_counts, positions):
    """Estimate of <Z x Z x ...> on the bits at `positions`.

    Each shot contributes +1 if those bits have even parity, else -1.
    Returns (estimate, number of shots).
    """
    total, s = 0, 0
    for key, n in tb_counts.items():
        parity = sum(int(key[i]) for i in positions) % 2
        s += n * (1 - 2 * parity)
        total += n
    return s / total, total


def se_probability(p, shots):
    """Standard error of a frequency estimate of probability p."""
    return float(np.sqrt(p * (1 - p) / shots))


def se_expectation(e, shots):
    """Standard error of an estimate of a +/-1-valued mean e."""
    return float(np.sqrt(max(1 - e * e, 0.0) / shots))


def se_sum(*ses):
    """Standard error of a sum (or difference) of independent estimates."""
    return float(np.sqrt(sum(s * s for s in ses)))


def z_score(estimate, exact, se):
    """(estimate - exact) / se; |z| below about 3 counts as agreement."""
    if se == 0:
        return 0.0 if estimate == exact else float("inf")
    return (estimate - exact) / se


# ------------------------------------------------------------ noise
def depolarizing_noise_model(p):
    """Depolarising noise with error rate p on every gate.

    After each one-qubit gate, the qubit is replaced by a completely
    random state with probability p; after each two-qubit gate, the
    pair is. Measurement itself is ideal. p = 0 means no noise.
    """
    if not 0 <= p <= 1:
        raise ValueError("error rate p must lie in [0, 1]")
    nm = NoiseModel(basis_gates=ONE_QUBIT_GATES + TWO_QUBIT_GATES)
    if p > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p, 1),
                                       ONE_QUBIT_GATES)
        nm.add_all_qubit_quantum_error(depolarizing_error(p, 2),
                                       TWO_QUBIT_GATES)
    return nm


def make_simulator(p=0.0, seed=None, method="automatic"):
    """AerSimulator with the course noise model at error rate p."""
    return AerSimulator(noise_model=depolarizing_noise_model(p),
                        seed_simulator=seed, method=method)


def run_counts(qc, shots, seed, p=0.0):
    """Run a measured circuit; return counts in textbook order.

    The circuit is transpiled without optimisation, so the gates you
    wrote are the gates that are simulated (and that receive noise).
    """
    sim = make_simulator(p, seed)
    tqc = transpile(qc, sim, optimization_level=0, seed_transpiler=0)
    raw = sim.run(tqc, shots=shots).result().get_counts()
    return to_textbook(raw)


def exact_probabilities(qc, p=0.0):
    """Exact outcome probabilities (no shot noise) at error rate p.

    `qc` has no measurements and no classically controlled gates. All
    its qubits are 'measured' in the computational basis; keys are in
    textbook order. Uses a density-matrix simulation.
    """
    work = qc.copy()
    work.save_probabilities_dict()
    sim = make_simulator(p, seed=0, method="density_matrix")
    tqc = transpile(work, sim, optimization_level=0, seed_transpiler=0)
    res = sim.run(tqc, shots=1).result().data()["probabilities"]
    n = qc.num_qubits
    out = {}
    for k, v in res.items():
        idx = int(k, 16) if isinstance(k, str) else int(k)
        if v > 1e-12:
            out[format(idx, f"0{n}b")[::-1]] = float(v)
    return dict(sorted(out.items()))


# ------------------------------------------------------------ reproducibility
def print_environment(seed=None):
    """Print Python and package versions (and the seed) for the report."""
    print(f"Python      {platform.python_version()}")
    print(f"Qiskit      {qiskit.__version__}")
    print(f"Qiskit Aer  {qiskit_aer.__version__}")
    print(f"NumPy       {np.__version__}")
    if seed is not None:
        print(f"seed        {seed}")


if __name__ == "__main__":       # quick self-test
    print_environment(seed=6516)
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    print("exact, p = 0   :", exact_probabilities(bell))
    print("exact, p = 0.05:", exact_probabilities(bell, 0.05))
    m = bell.copy()
    m.measure_all()
    c = run_counts(m, 4000, seed=6516)
    e, n = expectation_from_counts(c, [0, 1])
    print("counts         :", c)
    print(f"<ZZ> = {e:.4f} +/- {se_expectation(e, n):.4f}")
