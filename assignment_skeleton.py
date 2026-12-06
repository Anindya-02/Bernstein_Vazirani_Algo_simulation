# EEE 6516 midterm assignment: skeleton (replace every TODO).
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.

"""Your midterm simulation study. Run with:  python assignment_skeleton.py

Keep eee6516_helpers.py in the same folder. One command must regenerate
every number and figure in your report. Use textbook qubit order
(qubit 0 leftmost) for every bit string you report.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import eee6516_helpers as hp

# ---- 1. Personal parameters (copy exactly from the issued table) ----
STUDENT_ID = "0426062337"
FAMILY = "B"
PARAMS = {"s":"11110", "c":1}
SHOTS = 2000
SEED = 32606
P_ERR = 0.03

N_input = 5
N_qb = 6
Target = 5
s = PARAMS["s"]
c = PARAMS["c"]

def oracle(s,c):
    s_bits = str(s)
    c = int(c)
    oracle = QuantumCircuit(N_qb, name="U_f")
    for qubit, bit in enumerate(s_bits):
        if bit == "1":
            oracle.cx(qubit, Target)
    if c == 1:
        oracle.x(Target)
    return oracle

def build_circuit(s,c, measure=False):
    if measure:
        qc = QuantumCircuit(N_qb, N_input)
    else:
        qc = QuantumCircuit(N_qb)

    qc.x(Target)
    qc.h(Target)
    for q in range(N_input):
        qc.h(q)

    qc.compose(oracle(s, c), qubits=range(N_qb), inplace=True)

    for q in range(N_input):
        qc.h(q)

    if measure:
        for q in range(N_input):
            qc.measure(q, q)
    return qc


def predictions():
    result = {
        "hidden_string_textbook_order": s,
        "offset": c,
        "ideal_quantum_output": s,
        "ideal_probability_of_s": 1.0,
        "ideal_probability_of_any_other_input_string": 0.0,
        "quantum_queries_for_s_only": 1,
        "quantum_queries_for_both_s_and_c": 2,
        "deterministic_classical_queries_for_s_and_c": N_input + 1
    }

    print("\nTASK 1 — analytic predictions")

    for key, value in result.items():
        print(f"{key}: {value}")
    print(
        "Reason: c contributes only the global phase (-1)^c in the "
        "phase-kickback circuit. Classically, query 00000 to obtain c, "
        "then query the five unit vectors to obtain each s_i."
    )
    return result


def exact_check():
    print("\nTASK 2 — exact oracle truth-table verification")

    oracle_query = oracle(s, c)
    truth_rows = []

    for x_int in range(2 ** N_input):
        x_text = format(x_int, f"0{N_input}b")
        qc = QuantumCircuit(N_qb)

        for q, bit in enumerate(x_text):
            if bit == "1":
                qc.x(q)

        qc.compose(oracle_query, qubits=range(N_qb), inplace=True)

        sv = Statevector.from_instruction(qc)
        probs = sv.probabilities()
        basis_index = int(np.argmax(probs))

        obs_y = (basis_index >> Target) & 1
        exp_y = (sum(int(s[i]) * int(x_text[i]) for i in range(N_input)) % 2) ^ c

        truth_rows.append((x_text, obs_y, exp_y))
        assert obs_y == exp_y, (f"Oracle mismatch for x={x_text}: got {obs_y}, "f"expected {exp_y}")

    print("All 32 computational-basis inputs match f(x) = s.x XOR c.")
    print(" x      simulated y    expected f(x)")
    for x_text, obs_y, exp_y in truth_rows:
        print(f" {x_text}  {obs_y}  {exp_y}")

    full_qc = build_circuit(s,c,measure=False)
    actual_sv = Statevector.from_instruction(full_qc)

    expected_data = np.zeros(2 ** N_qb, dtype=complex)
    input_index = sum(int(s[q]) << q for q in range(N_input))
    global_phase = (-1) ** c
    expected_data[input_index] = global_phase / np.sqrt(2)
    expected_data[input_index | (1 << Target)] = -global_phase / np.sqrt(2)
    expected_sv = Statevector(expected_data)

    overlap = abs(np.vdot(expected_sv.data, actual_sv.data))
    assert np.isclose(overlap, 1.0, atol=1e-10), (f"Statevector mismatch: overlap magnitude is {overlap}")

    exact_all = hp.exact_probabilities(full_qc, p=0.0)
    print("\nFull-circuit exact probabilities (textbook order q0...q5):")
    for bitstring, probability in exact_all.items():
        print(f"  {bitstring}: {probability:.6f}")

    print(f"\nStatevector check passed; |overlap| = {overlap:.12f}.")
    print(f"Input register is |{s}>; ancilla remains |->.")
    print(f"The global phase is (-1)^c = {global_phase}.")
    return truth_rows, exact_all, overlap


def sampled_run():
    print("\nTASK 3(i) — ideal sampled run")
    qc = build_circuit(s,c,measure=True)
    counts = hp.run_counts(qc, SHOTS, SEED, 0)

    print(f"shots = {SHOTS}, seed = {SEED}, gate error rate = 0")
    print("Counts in textbook order:")
    for bitstring, count in counts.items():
        print(f"  {bitstring}: {count}")

    success = int(sum(n for bits, n in counts.items() if bits == s))
    print(f"Count for s={s}: {success}/{SHOTS}")
    return counts

def classical_bv_with_offset(s_bits, c_bit, n_bits):
    queries = 0

    def f_oracle(x_bits):
        nonlocal queries
        queries += 1
        dot_val = sum(int(s_bits[i]) * int(x_bits[i]) for i in range(n_bits)) % 2
        return dot_val ^ int(c_bit)

    # First query: recover the offset c
    c_recovered = f_oracle("0" * n_bits)
    # Next n queries: recover each bit of s
    s_recovered_bits = []

    for i in range(n_bits):
        unit_vec = "".join( "1" if j == i else "0"for j in range(n_bits))
        s_i = f_oracle(unit_vec) ^ c_recovered
        s_recovered_bits.append(str(s_i))
    return "".join(s_recovered_bits), c_recovered, queries

def query_comparison():
    print("\nTASK 3(ii) — classical vs quantum query comparison")

    # Classical deterministic algorithm
    classical_s, classical_c, classical_queries = (classical_bv_with_offset(s, c, N_input))
    # Quantum algorithm
    quantum_queries_s = 1
    quantum_queries_sc = 2

    print("\nClassical algorithm:")
    print(f"  Recovered hidden string: {classical_s}")
    print(f"  Recovered offset: {classical_c}")
    print(f"  Oracle queries: {classical_queries}")

    print("\nQuantum algorithm:")
    print(f"  Recovered hidden string: {s}")
    print(f"  Oracle queries for s only: {quantum_queries_s}")
    print(f"  Oracle queries for both s and c: {quantum_queries_sc}")

    print("\nQuery comparison:")
    print(f"  Classical queries: {classical_queries}")
    print(f"  Quantum queries (s only): {quantum_queries_s}")
    print(f"  Classical-to-quantum query ratio: " f"{classical_queries / quantum_queries_s:.1f}")

    assert classical_s == s
    assert classical_c == c
    assert classical_queries == N_input + 1

    return classical_queries, quantum_queries_s, quantum_queries_sc

def write_csv(filename, header, rows):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def error_against_shots():
    print("\nTASK 3(iii) — noisy sampling statistics")

    qc_exact = build_circuit(s, c, measure=False)
    all_probs = hp.exact_probabilities(qc_exact, p=P_ERR)
    exact_success = float(sum(prob for bits, prob in all_probs.items() if bits[:N_input] == s))
    exact_error = 1.0 - exact_success

    print(f"Gate depolarizing error rate p = {P_ERR}")
    print(f"Exact probability P(read s) = {exact_success:.10f}")
    print(f"Exact error probability     = {exact_error:.10f}")

    qc_meas = build_circuit(s, c, measure=True)
    qc_meas.draw()
    shot_values = [100, 1000, 10000]
    rows = []
    estimates = []
    ses_exact = []

    for offset, shots in enumerate(shot_values, start=1):
        seed = SEED + offset
        counts = hp.run_counts(qc_meas, shots, seed, P_ERR)
        successes = int(sum(n for bits, n in counts.items() if bits == s))
        estimate = successes / shots
        se_exact = hp.se_probability(exact_success, shots)
        z_val = hp.z_score(estimate, exact_success, se_exact)

        error_estimate = 1.0 - estimate
        rows.append((
            shots, seed, successes, estimate, se_exact,
            error_estimate, se_exact, z_val,
        ))
        estimates.append(estimate)
        ses_exact.append(se_exact)

        print(
            f"N={shots:5d}, seed={seed}: "
            f"P_hat(read s)={estimate:.6f} +/- {se_exact:.6f}; "
            f"error_hat={error_estimate:.6f} +/- {se_exact:.6f}; "
            f"z={z_val:+.3f}"
        )

    write_csv(
        "task3_sampling_statistics.csv",
        [ "shots", "seed", "success_count", "p_hat_success", "se_success", "error_hat", "se_error", "z_score",],
        rows,
    )

    abs_errors = [ max(abs(est - exact_success), 1e-12)for est in estimates]
    se_values = ses_exact

    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.6,
        "lines.markersize": 6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "savefig.dpi": 600,
    }):

        fig, ax = plt.subplots(figsize=(7.0, 4.8))

        ax.loglog(shot_values,abs_errors,marker="o",linestyle="-",
            label=r"Absolute estimation error: $|\hat{P}(s)-P_{\mathrm{exact}}(s)|$")

        ax.loglog(shot_values, se_values, marker="s", linestyle="--",
            label=r"Standard error: $\mathrm{SE}(\hat{P})$")

        ax.set_xlabel("Number of shots, $N$")
        ax.set_ylabel("Error / Standard error")
        ax.set_title("Sampling Error versus Number of Shots")
        ax.set_xticks(shot_values)
        ax.set_xticklabels([str(n) for n in shot_values])

        ax.grid(True,which="major",linestyle="-", linewidth=0.6,alpha=0.5)
        ax.grid(True,which="minor",linestyle=":",linewidth=0.4,alpha=0.35)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig("task3_error_against_shots.png",dpi=600,bbox_inches="tight")
        plt.close(fig)

    print("Saved task3_sampling_statistics.csv")
    print("Saved task3_error_against_shots.png")
    return exact_success, rows


def noise_study():
    print("\nTASK 4 — exact success probability versus gate error rate")

    comparison_strings = {"11110 (weight 4)": "11110", "10000 (weight 1)": "10000",}
    error_rates = [0.0, P_ERR / 2.0, P_ERR, 2.0 * P_ERR]
    results = {label: [] for label in comparison_strings}
    rows = []

    for label, s_bits in comparison_strings.items():

        for rate in error_rates:
            qc = build_circuit(s_bits, c, measure=False)
            all_probs = hp.exact_probabilities(qc, p=rate)
            probability = float(sum(prob for bits, prob in all_probs.items() if bits[:N_input] == s_bits))
            results[label].append(probability)
            rows.append((label, s_bits, sum(int(b) for b in s_bits), c, rate, probability))
            print(
                f"s={s_bits}, weight={sum(int(b) for b in s_bits)}, "
                f"p={rate:.5f}: P(read s)={probability:.10f}"
            )
    
    write_csv("task4_noise_study.csv", ["label", "s", "hamming_weight", "c", "gate_error_rate","exact_probability_read_s"],rows,)

    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "savefig.dpi": 600,
    }):

        fig, ax = plt.subplots(figsize=(7.0, 4.8))

        for label, probabilities in results.items():
            ax.plot(error_rates,probabilities,marker="o", markersize=6, linewidth=1.8,linestyle="-",label=label )

        ax.set_xlabel("Depolarizing error rate per gate")
        ax.set_ylabel("Exact probability")
        ax.set_title("Success Probability vs Error Rate")
        ax.set_ylim(0, 1.02)
        #ax.set_xlim(min(error_rates), max(error_rates))
        ax.set_xticks(error_rates)
        ax.set_xticklabels([f"{rate:.4f}" for rate in error_rates])
        ax.grid(True, which="major", linestyle="-",linewidth=0.6,alpha=0.5 )
        ax.grid( True, which="minor", linestyle=":",linewidth=0.4, alpha=0.3)
        ax.legend(frameon=False,loc="best")
        fig.tight_layout()
        fig.savefig( "task4_oracle_weight_comparison.png", dpi=600, bbox_inches="tight" )
        plt.close(fig)
        
    print("\nOracle gate-count comparison:")
    print("  s=11110: 4 CNOT + 1 X = 5 oracle gates")
    print("  s=10000: 1 CNOT + 1 X = 2 oracle gates")
    print(
        "The weight-4 oracle has three additional noisy two-qubit CNOT "
        "gates. The X offset gate is common to both circuits, as are the "
        "state-preparation and final Hadamard gates."
    )
    print("Saved task4_noise_study.csv")
    print("Saved task4_oracle_weight_comparison.png")
    return results


def main():
    hp.print_environment(seed=SEED)
    print("student", STUDENT_ID, "family", FAMILY, PARAMS)

    predictions()
    exact_check()
    sampled_run()
    query_comparison()
    error_against_shots()
    noise_study()

    print("\nAll tasks completed.")
    print("Generated files:")
    print("  task3_sampling_statistics.csv")
    print("  task3_error_against_shots.png")
    print("  task4_noise_study.csv")
    print("  task4_oracle_weight_comparison.png")


if __name__ == "__main__":
    main()