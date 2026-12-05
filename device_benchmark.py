# Benchmark the two proposed steps under four devices' noise, gate by gate. The full circuits are far
# too large to simulate with noise, so this uses a toy instance: 3-bit position registers on a fixed
# grid with unit modes (21-23 qubits). Each circuit is compiled to the device's connectivity (with its
# routing SWAPs) and simulated in Qiskit Aer, with a depolarizing error after every native gate, idle
# errors on every waiting qubit in every layer, and readout errors. The same instance under the coarse
# model of noisy_convergence.py (a failed multi-controlled gate depolarizes all its qubits; no routing
# or idle errors) checks that model.
#
#   python3.12 device_benchmark.py              # recompute (about an hour, four simulations at a time) and print
#   python3.12 device_benchmark.py --print-only # print the saved results

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error

from circuit_costs import circuit_natives
from covariance_methods import METHODS
from noisy_convergence import DEVICES as ERROR_RATES
from walk import D, N, SINGLE_RANDOM_PAIR, make_walk, sample_circuit


DATA = Path(__file__).parent / "data" / "device_benchmark.npy"

# The toy walk: 3-bit position registers starting at their centre, modes v_1 = (1, 1) and v_2 = (0, 1) in
# grid cells (the single random pair's scaled and rounded modes are the same)
BITS = 3
TOY_MODES = np.array([[1, 1], [0, 1]])
WALKS = {"coin_sum": None, "single_pair": SINGLE_RANDOM_PAIR[:2]}

# Noisy shots per device and method (each takes Aer 5 to 30 seconds), shots of the exact sampler for
# the ideal distribution, and simulations run at once with their threads each
SHOTS = 64
IDEAL_SHOTS = 2_000_000
PROCESSES, THREADS = 4, 4

# Every device is compiled to CZ, SX, X and virtual RZ gates (one native two-qubit gate per CZ) on its
# connectivity: all-to-all for the trapped ions, heavy-hex for IBM and a square grid for Google. Idle
# errors (device_circuit) come in units of time: IBM's one-qubit gates take one 24 ns unit and its CZ
# three (68 ns, rounded to 72); Willow's one-qubit gates one 21 ns unit (25 ns, rounded down) and its
# CZ two (42 ns).
# Sources: IBM Heron T1 190 us, CZ 68 ns and SX 24 ns from Heron r2 papers (ibm_marrakesh, ibm_fez), T2
# 250 us from Heron r3 (ibm_aachen). Google Willow T1 68 us, T2 (CPMG) 89 us and CZ 42 ns from the
# Willow paper; its one-qubit gate time is not published, so about 25 ns is assumed. Helios memory error
# 6e-4 per qubit per depth-1 layer from its data sheet, charged here once per layer of two-qubit gates,
# however sparse; none is published for IonQ / Oxford Ionics' prototype, so Helios's is assumed.
DEVICES = {
    "Quantinuum Helios": dict(coupling=None, memory=6e-4),
    "IBM Heron r3": dict(coupling=CouplingMap.from_heavy_hex(5), unit=24e-9, units=3, t1=190e-6, t2=250e-6),
    "Google Willow": dict(coupling=CouplingMap.from_grid(6, 6), unit=21e-9, units=2, t1=68e-6, t2=89e-6),
    "IonQ / Oxford Ionics": dict(coupling=None, memory=6e-4),
}


# ---------------------------------------------------------------------------
# The toy walk and its exact distribution
# ---------------------------------------------------------------------------

# The toy circuit, and the qubits that are measured: the history coins, then the position registers
def toy_circuit(random_pairs):
    start = np.full(D, 1 << (BITS - 1))
    qc, _, prep, _ = make_walk(BITS, start, TOY_MODES, random_pairs=random_pairs)
    measured = [qc.find_bit(q).index for q in [*prep, *[q for register in qc.qregs[:D] for q in register]]]
    return qc, measured


# Each outcome (the measured bits, least significant first) as an integer
def outcomes(bits):
    return (bits * (1 << np.arange(len(bits)))[:, None]).sum(axis=0)


# The summed step of every possible outcome, in grid cells: the final position minus the history's last
# position, which the coins fix, wrapped into the 3-bit register's signed range
def outcome_steps():
    values = np.arange(1 << (N * D + D * BITS))
    coins = (values[:, None] >> np.arange(N * D)) & 1
    signs = 1 - 2 * coins.reshape(-1, N, D)
    last = (1 << (BITS - 1)) + (signs @ TOY_MODES).sum(axis=1)
    final = np.stack([(values >> (N * D + p * BITS)) & ((1 << BITS) - 1) for p in range(D)], axis=1)
    return (final - last + (1 << (BITS - 1))) % (1 << BITS) - (1 << (BITS - 1))


# A Monte Carlo estimate of every noiseless outcome probability, from the exact sampler
def ideal_distribution(qc, measured, seed):
    bits = sample_circuit(qc, IDEAL_SHOTS, seed)[measured]
    return np.bincount(outcomes(bits), minlength=1 << len(measured)) / IDEAL_SHOTS


# ---------------------------------------------------------------------------
# Device noise, gate by gate
# ---------------------------------------------------------------------------

# A compact patch of a device's connectivity: the `size` qubits nearest its centre. Routing within it
# keeps the simulated state small (Aer simulates only the qubits a circuit uses).
def patch(coupling, size):
    distances = coupling.distance_matrix
    centre = int(np.argmin(distances.max(axis=1)))
    nodes = [int(q) for q in np.argsort(distances[centre], kind="stable")[:size]]
    return coupling.reduce(nodes)


# The idle error of one qubit that waits for `units` units: thermal relaxation over that time,
# twirled into a Pauli channel, p_X = p_Y = (1 - e^{-t/T_1})/4 and p_Z = (1 - e^{-t/T_2})/2 - p_X, for
# superconducting qubits; for trapped ions, dephasing with the memory error once per unit (a layer
# of two-qubit gates), p_Z = (1 - (1 - 2m)^{units})/2. Returns the error and its probability.
def idle_error(device, units):
    if "memory" in device:
        p_z = (1 - (1 - 2 * device["memory"]) ** units) / 2
        return pauli_error([("Z", p_z), ("I", 1 - p_z)]), p_z
    t = units * device["unit"]
    p_x = (1 - np.exp(-t / device["t1"])) / 4
    p_z = (1 - np.exp(-t / device["t2"])) / 2 - p_x
    return pauli_error([("X", p_x), ("Y", p_x), ("Z", p_z), ("I", 1 - 2 * p_x - p_z)]), 2 * p_x + p_z


# Compile the toy circuit to a device (on a patch with one spare qubit), then rebuild it with idle
# errors: each active qubit counts the units it waits (a layer of one-qubit gates lasts one unit and a
# layer with a two-qubit gate `units` units; for trapped ions only layers of two-qubit gates count),
# and the error for all of them is applied just before its next gate, or before it is measured. Nothing
# acts on the qubit meanwhile, so this is exact, and it keeps Aer's work small. Aer's noise model adds
# a depolarizing error after every native gate (\lambda_1 = 2 r_1, \lambda_2 = 4 r_2 / 3).
# Returns the circuit, measuring the history coins and positions, its noise model, the probability
# that a shot has no error (readout included), and the compiled circuit's size.
def device_circuit(qc, measured, name, seed):
    r1, r2, readout = ERROR_RATES[name]
    device = DEVICES[name]
    coupling = None if device["coupling"] is None else patch(device["coupling"], qc.num_qubits + 1)
    compiled = transpile(qc, coupling_map=coupling, basis_gates=["cz", "sx", "x", "rz"], optimization_level=2,
                         seed_transpiler=seed)
    physical = compiled.layout.final_index_layout() if compiled.layout else list(range(qc.num_qubits))
    dag = circuit_to_dag(compiled)
    active = sorted({compiled.find_bit(q).index for node in dag.op_nodes() for q in node.qargs})

    # Apply a qubit's accumulated idle error and reset its count
    noisy = QuantumCircuit(compiled.num_qubits)
    waited = dict.fromkeys(active, 0)
    clean = 1.
    def flush(q):
        nonlocal clean
        if waited[q]:
            error, probability = idle_error(device, waited[q])
            noisy.append(error.to_instruction(), [q])
            clean *= 1 - probability
            waited[q] = 0

    # Rebuild layer by layer
    gates = {1: 0, 2: 0}
    for layer in dag.layers():
        widths = set()
        busy = set()
        for node in layer["graph"].op_nodes():
            qubits = [compiled.find_bit(q).index for q in node.qargs]
            for q in qubits:
                flush(q)
            noisy.append(node.op, qubits)
            busy.update(qubits)
            if node.op.name != "rz":
                widths.add(len(qubits))
                gates[len(qubits)] += 1

        # This layer's idle units for the qubits it leaves waiting
        if "memory" in device:
            units = 1 if 2 in widths else 0
        else:
            units = device["units"] if 2 in widths else 1 if widths else 0
        for q in active:
            if q not in busy:
                waited[q] += units

    # Measure the history coins and the positions; readout errors are added to the results
    for q in active:
        flush(q)
    noisy.add_register(ClassicalRegister(len(measured)))
    noisy.measure([physical[q] for q in measured], range(len(measured)))

    # Gate errors. A depolarizing channel with \lambda acts as a non-identity Pauli with probability
    # \lambda (1 - 4^{-n}).
    noise = NoiseModel(basis_gates=["cz", "sx", "x", "rz"])
    noise.add_all_qubit_quantum_error(depolarizing_error(2 * r1, 1), ["sx", "x"])
    noise.add_all_qubit_quantum_error(depolarizing_error(4 * r2 / 3, 2), ["cz"])
    clean *= (1 - 2 * r1 * 3 / 4) ** gates[1] * (1 - 4 * r2 / 3 * 15 / 16) ** gates[2] * (1 - readout) ** len(measured)

    counts = dict(two_qubit=gates[2], one_qubit=gates[1], depth=compiled.depth(), active=len(active))
    return noisy, noise, clean, counts


# Noisy outcomes from Aer, with each measured bit flipped with the readout error
def run_device(noisy, noise, name, shots, seed):
    readout = ERROR_RATES[name][2]
    simulator = AerSimulator(method="statevector", noise_model=noise, precision="single", max_parallel_shots=1,
                             max_parallel_threads=THREADS, seed_simulator=seed)
    memory = simulator.run(noisy, shots=shots, memory=True).result().get_memory()
    values = np.array([int(bits, 2) for bits in memory])
    flips = np.random.default_rng([seed, 3]).random((shots, noisy.num_clbits)) < readout
    return values ^ (flips * (1 << np.arange(noisy.num_clbits))).sum(axis=1)


# The coarse model of noisy_convergence.py on the same circuit: each multi-controlled gate fails with
# probability 1 - (1 - \lambda_1)^{n_1} (1 - \lambda_2)^{n_2} and then depolarizes its qubits
def run_coarse(qc, measured, name, shots, seed):
    r1, r2, readout = ERROR_RATES[name]
    natives = circuit_natives(qc)
    failures = 1 - (1 - 2 * r1) ** natives[:, 0] * (1 - 4 * r2 / 3) ** natives[:, 1]
    bits = sample_circuit(qc, shots, seed, failures)[measured]
    bits ^= np.random.default_rng([seed, 2]).random(bits.shape) < readout
    return outcomes(bits)


# ---------------------------------------------------------------------------
# Scores against the ideal distribution
# ---------------------------------------------------------------------------

# Linear cross-entropy fidelity: 1 for the ideal distribution, 0 for uniformly random outcomes
def xeb_fidelity(samples, ideal):
    uniform = 1 / len(ideal)
    return (ideal[samples].mean() - uniform) / ((ideal ** 2).sum() - uniform)


# Sliced Kolmogorov-Smirnov and Wasserstein-1 distances between the steps of the sampled outcomes and
# the ideal step distribution, averaged over 48 directions
def step_distances(samples, ideal, steps, n_directions=48):
    angles = np.linspace(0, np.pi, n_directions, endpoint=False)
    sample_weights = np.bincount(samples, minlength=len(ideal)) / len(samples)
    ks, w1 = [], []
    for angle in angles:
        # The two CDFs at each distinct projected value; many outcomes share a step
        values, group = np.unique(np.round(steps @ np.array([np.cos(angle), np.sin(angle)]), 9), return_inverse=True)
        gap = np.cumsum(np.bincount(group, sample_weights - ideal, minlength=len(values)))
        ks.append(np.abs(gap).max())
        w1.append((np.abs(gap[:-1]) * np.diff(values)).sum())
    return np.mean(ks), np.mean(w1)


# Every score of one set of outcomes
def scores(samples, ideal, steps):
    return np.array([xeb_fidelity(samples, ideal), *step_distances(samples, ideal, steps)])


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

# One method on one device: its scores under Aer and under the coarse model, the probability of an
# error-free shot, and the compiled circuit's size
def benchmark_one(task):
    key, name = task
    k, d = list(WALKS).index(key), list(DEVICES).index(name)
    qc, measured = toy_circuit(WALKS[key])
    ideal, steps = ideal_distribution(qc, measured, 500 + k), outcome_steps()

    start = time.time()
    noisy, noise, clean, counts = device_circuit(qc, measured, name, 700 + d)
    samples = run_device(noisy, noise, name, SHOTS, 800 + 10 * k + d)
    coarse = run_coarse(qc, measured, name, 100_000, 900 + 10 * k + d)
    result = (scores(samples, ideal, steps), scores(coarse, ideal, steps), clean, counts)
    print(f"{METHODS[key][0]}, {name}: {counts}, P(error-free) {clean:.2e}, Aer {result[0].round(3)}, "
          f"coarse {result[1].round(3)} ({time.time() - start:.0f} s)", flush=True)
    return task, result


def run():
    steps = outcome_steps()
    results = {}

    # The scores of SHOTS exact samples: what a perfect device would get
    for k, (key, random_pairs) in enumerate(WALKS.items()):
        qc, measured = toy_circuit(random_pairs)
        ideal = ideal_distribution(qc, measured, 500 + k)
        rng = np.random.default_rng(600 + k)
        perfect = np.array([scores(rng.choice(len(ideal), SHOTS, p=ideal), ideal, steps) for _ in range(32)])
        results[key, "perfect"] = (perfect.mean(axis=0), perfect.std(axis=0, ddof=1))

    # Every method on every device, the pair sum (the larger circuit) first
    tasks = [(key, name) for key in WALKS for name in DEVICES]
    with Pool(PROCESSES) as pool:
        for task, result in pool.imap_unordered(benchmark_one, tasks):
            results[task] = result

    DATA.parent.mkdir(exist_ok=True)
    np.save(DATA, results, allow_pickle=True)


# A table on the terminal
def report():
    results = np.load(DATA, allow_pickle=True).item()
    print(f"{'':22s}{'method':20s}{'2Q gates':>9s}{'depth':>7s}{'P(no error)':>12s}"
          f"{'XEB fidelity':>14s}{'step KS':>9s}{'step W1':>9s}   coarse model: XEB, KS, W1")
    for key in WALKS:
        mean, sd = results[key, "perfect"]
        print(f"{'Perfect device':22s}{METHODS[key][0][:19]:20s}{'':28s}{mean[0]:14.3f}{mean[1]:9.3f}{mean[2]:9.3f}")
        for name in DEVICES:
            aer, coarse, clean, counts = results[key, name]
            print(f"{name:22s}{METHODS[key][0][:19]:20s}{counts['two_qubit']:9d}{counts['depth']:7d}{clean:12.1e}"
                  f"{aer[0]:14.3f}{aer[1]:9.3f}{aer[2]:9.3f}   {coarse[0]:.3f}, {coarse[1]:.3f}, {coarse[2]:.3f}")


if __name__ == "__main__":
    if "--print-only" not in sys.argv:
        run()
    report()
