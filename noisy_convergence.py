# How fast do repeated steps of the two proposed methods, the coin sum and the single random pair,
# become Gaussian under an approximate block-noise model? (noisy_convergence.pdf) Native gate
# counts set each instruction's failure probability; a failure depolarizes that whole instruction.
# This is not gate-by-gate native noise. Every measured bit reads wrong with probability p.
# Device-inspired rates are also evaluated (printed, and saved to data/hardware_noise.npz).
#
#   python3.12 noisy_convergence.py              # recompute (about 10 minutes) and plot
#   python3.12 noisy_convergence.py --plot-only  # redraw from data/noisy_convergence.npz

import sys
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

import numpy as np
from matplotlib import pyplot as plt

import plot_style as style
from circuit_costs import circuit_natives
from clt_convergence import whitened_steps
from covariance_methods import METHODS
from walk import (D, LOCAL_GRID, MODES, N, QUANTUM_AMR_BITS, SINGLE_RANDOM_PAIR, disagreements,
                  make_walk, quantum_amr_modes, read, sample_circuit, scaled_modes)


DATA = Path(__file__).parent / "data" / "noisy_convergence.npz"
HARDWARE = Path(__file__).parent / "data" / "hardware_noise.npz"

# The depolarizing strengths p, the numbers of summed steps L, and the shots per walk
NOISE = np.array([0, 1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5])
STEPS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 16])
SHOTS = 100_000

# Each method's random-pair setting (None for the coin sum) and seed
WALKS = {
    "coin_sum": (None, 30),
    "single_pair": (SINGLE_RANDOM_PAIR, 70),
}

# Half-relaxation: the number of summed steps after which the distance to the Gaussian has fallen to
# half of the method's noiseless single-step distance. (1 / e would be np.exp(-1).)
RELAXATION = .5

# Published error rates of each device: the average infidelities r_1 and r_2 of its one- and
# two-qubit gates, from randomized benchmarking, and its readout (SPAM) error. A depolarizing
# channel on d dimensions with probability \lambda has r = \lambda (d - 1) / d, so
# \lambda_1 = 2 r_1 and \lambda_2 = 4 r_2 / 3.
DEVICES = {
    # Helios product data sheet v1.01 (January 2026), typical values
    "Quantinuum Helios": (3e-5, 8e-4, 3e-4),
    # Two-qubit: IBM's best layered error per gate, 0.23% on ibm_boston (QDC 2025 and its Q4 2025
    # update). One-qubit and readout: third-party snapshots of IBM's dashboards (median SX error of
    # Heron r2 ibm_kingston, median readout of Heron r3), so treat them as approximate.
    "IBM Heron r3": (2.3e-4, 2.3e-3, 1.3e-2),
    # Willow spec sheet (December 2024), the error-correction chip with CZ gates
    "Google Willow": (3.5e-4, 3.3e-3, 7.7e-3),
    # Two-qubit: 8.4e-5 from IonQ's October 2025 99.99% result (Oxford Ionics' electronic qubit control,
    # an R&D prototype). One-qubit: Oxford Ionics' 2024 99.9992%. Readout: not published with it, so
    # assumed the same as Helios's.
    "IonQ / Oxford Ionics": (8e-6, 8.4e-5, 3e-4),
}


# ---------------------------------------------------------------------------
# The noisy circuits
# ---------------------------------------------------------------------------

# The walk with L steps of one method, with each instruction's native gates. Each branch refines its
# grid as quantum AMR does on the 9-bit register, and the position registers get ceil(log2 L) more
# bits, so the sum of L steps never wraps around and can be read from them, without record registers.
def noisy_circuit(random_pairs, steps):
    spacing = LOCAL_GRID[2]
    levels, grid_modes = quantum_amr_modes(MODES, spacing, QUANTUM_AMR_BITS, random_pairs)
    bits = QUANTUM_AMR_BITS + int(np.ceil(np.log2(steps)))
    start = np.full(D, 1 << (bits - 1))
    step_modes = None if random_pairs is None else scaled_modes(MODES, spacing, levels, random_pairs[2])
    qc, _, prep, _ = make_walk(bits, start, grid_modes, steps, 0, None if random_pairs is None else random_pairs[:2],
                               step_modes)

    # The measured qubits: the history coins and the position registers
    measured = [qc.find_bit(q).index for q in [*prep, *[q for register in qc.qregs[:D] for q in register]]]
    return qc, prep, levels, grid_modes, start, circuit_natives(qc), measured


# Whitened summed steps (clt_convergence.whitened_steps) of a walk under gate depolarizing
# probabilities \lambda_1 and \lambda_2 and readout error `readout`. An instruction compiled to n_1 one-
# and n_2 two-qubit gates fails with probability 1 - (1 - \lambda_1)^{n_1} (1 - \lambda_2)^{n_2}, and then
# depolarizes all of its qubits: an error inside it is not followed gate by gate.
def noisy_steps(walk, random_pairs, steps, one, two, readout, seed):
    qc, prep, levels, grid_modes, start, natives, measured_qubits = walk
    failures = 1 - (1 - one) ** natives[:, 0] * (1 - two) ** natives[:, 1]
    bits = sample_circuit(qc, SHOTS, seed, failures)

    # Readout errors on every measured qubit
    if readout:
        flips = np.random.default_rng([seed, 2]).random((len(measured_qubits), SHOTS)) < readout
        bits[measured_qubits] ^= flips

    # Decode the history from the measured coins on each shot's grid, as walk.run_walk does, and the
    # summed step from the final position
    signs = 1 - 2 * bits[[qc.find_bit(q).index for q in prep]].T.reshape(-1, N, D).astype(int)
    g = disagreements(signs)
    history = start + np.cumsum(np.einsum("stm,smp->stp", signs, grid_modes[g]), axis=1)
    step = read(bits, qc, qc.qregs[:D]) - history[:, -1]

    # whitened_steps counts the history from the 9-bit register's centre
    history += (1 << (QUANTUM_AMR_BITS - 1)) - start
    return whitened_steps(random_pairs, history, step, LOCAL_GRID[2] / 2.0 ** levels[g], steps)


# Probability that a shot has no error at all, gate or readout
def error_free(walk, one, two, readout):
    natives, measured_qubits = walk[5], walk[6]
    return (1 - one) ** natives[:, 0].sum() * (1 - two) ** natives[:, 1].sum() * (1 - readout) ** len(measured_qubits)


# Bootstrap estimates of the sliced Kolmogorov-Smirnov distance to Normal(0, I): the mean over 48
# directions of the largest gap between the projected sample's empirical CDF and the Gaussian CDF.
# The Wasserstein distance of clt_convergence.py grows with how far a ruined shot lands, so a tenth
# of a per cent of them can dominate it; this distance is bounded by 1, and ruined shots move it by
# at most their fraction.
def sliced_ks(samples, seed, n_bootstrap=48, sample_size=8192, n_directions=48):
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, np.pi, n_directions, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    # The Gaussian CDF, interpolated from a table, and the empirical CDF just after and before each value
    grid = np.linspace(-8, 8, 16_001)
    table = np.array([NormalDist().cdf(x) for x in grid])
    after = np.arange(1, sample_size + 1)[:, None] / sample_size
    before = after - 1 / sample_size

    distances = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        resample = samples[rng.integers(len(samples), size=sample_size)]
        cdf = np.interp(np.sort(resample @ directions.T, axis=0), grid, table)
        distances[i] = np.maximum(after - cdf, cdf - before).max(axis=0).mean()

    return distances


# The substeps L_{1/2} at which each bootstrap curve of distances against STEPS, shape (steps,
# bootstraps), first falls to the threshold, interpolated in log-log; NaN where it never does
def half_relaxation(distances, threshold):
    reached = np.full(distances.shape[1], np.nan)
    for b, curve in enumerate(distances.T):
        below = np.flatnonzero(curve <= threshold)
        if not len(below):
            continue
        j = below[0]
        if j == 0:
            reached[b] = STEPS[0]
            continue
        x, y = np.log(STEPS[j - 1:j + 1]), np.log(curve[j - 1:j + 1])
        reached[b] = np.exp(x[0] + (np.log(threshold) - y[0]) * (x[1] - x[0]) / (y[1] - y[0]))

    return reached


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

# One method at one L: its distances at every noise level, shape (noise, bootstraps), and its
# native gate totals (one-qubit, two-qubit, measured qubits)
def sweep_one(task):
    key, steps = task
    random_pairs, seed = WALKS[key]
    walk = noisy_circuit(random_pairs, steps)

    distances = np.array([sliced_ks(noisy_steps(walk, random_pairs, steps, p, p, p, seed + steps), seed + 1000 + steps)
                          for p in NOISE])
    return distances, np.array([*walk[5].sum(axis=0), len(walk[6])])


# Every method, L and noise level, four walks at a time (each holds its circuit in memory)
def run_noise_sweep():
    tasks = [(key, int(steps)) for key in WALKS for steps in STEPS]
    with Pool(4) as pool:
        results = pool.map(sweep_one, tasks)

    # Distances, shape (noise, steps, bootstraps), and native gates, shape (steps, 3), per method
    saved = {}
    for k, key in enumerate(WALKS):
        chunk = results[k * len(STEPS):(k + 1) * len(STEPS)]
        saved[key] = np.stack([distances for distances, _ in chunk], axis=1)
        saved[f"{key}_natives"] = np.array([natives for _, natives in chunk])

    # The estimator's own floor: the distance it reports for exact Gaussian samples
    gaussian = np.random.default_rng(20261127).standard_normal((SHOTS, D))
    saved["floor"] = sliced_ks(gaussian, 20261128)

    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **saved)


# The largest swept p at which a method still half-relaxes within L = 16
def tolerated_noise(distances):
    threshold = RELAXATION * distances[0, 0].mean()
    reaches = [np.mean(~np.isnan(half_relaxation(distances[i], threshold))) >= .5 for i in range(len(NOISE))]
    return NOISE[np.flatnonzero(reaches).max()]


# One step (L = 1) of each method under each device's noise model: the expected number of gate
# errors per shot, the probability of an error-free shot, the distance to the Gaussian, and the
# uniform depolarizing strength with the same error-free probability, against the largest p the sweep tolerates
def run_hardware():
    with np.load(DATA) as saved:
        tolerated = {key: tolerated_noise(saved[key]) for key in WALKS}

    results = {}
    for key, (random_pairs, seed) in WALKS.items():
        walk = noisy_circuit(random_pairs, 1)
        one_qubit, two_qubit = walk[5].sum(axis=0)
        for name, (r1, r2, readout) in DEVICES.items():
            one, two = 2 * r1, 4 * r2 / 3
            uniform = 1 - np.exp((one_qubit * np.log1p(-one) + two_qubit * np.log1p(-two)) / (one_qubit + two_qubit))
            distance = sliced_ks(noisy_steps(walk, random_pairs, 1, one, two, readout, seed + 1), seed + 1001).mean()
            results[key, name] = (one * one_qubit + two * two_qubit, error_free(walk, one, two, readout), distance,
                                  uniform, uniform / tolerated[key])

    # A table on the terminal
    print(f"{'':22s}{'method':20s}{'errors/step':>12s}{'P(error-free)':>15s}{'KS distance':>13s}"
          f"{'uniform p':>11s}{'x tolerated':>13s}")
    for (key, name), (errors, clean, distance, uniform, factor) in results.items():
        print(f"{name:22s}{METHODS[key][0][:19]:20s}{errors:12.1f}{clean:15.1e}{distance:13.3f}{uniform:11.1e}"
              f"{factor:13.0f}")
    print("Tolerated uniform p (half-relaxation within L = 16): "
          + ", ".join(f"{METHODS[key][0]} {tolerated[key]:.0e}" for key in WALKS))

    np.savez_compressed(HARDWARE, devices=list(DEVICES), methods=list(WALKS),
                        results=np.array([[results[key, name] for name in DEVICES] for key in WALKS]),
                        tolerated=np.array([tolerated[key] for key in WALKS]))


def run():
    run_noise_sweep()
    run_hardware()


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

# Noise levels drawn as curves, light to dark as the noise grows, the noiseless walk in grey-green
SHOWN_NOISE = {
    0: (style.COLORS["SAGE"], "o", "Noiseless"),
    1e-8: (style.COLORS["GOLD"], "s", r"$p=10^{-8}$"),
    1e-7: (style.COLORS["SALMON"], "^", r"$p=10^{-7}$"),
    1e-6: (style.COLORS["RUST"], "D", r"$p=10^{-6}$"),
    1e-5: (style.COLORS["BURGUNDY"], "v", r"$p=10^{-5}$"),
}


# Distance against L for one method at the shown noise levels, with the half-relaxation threshold
# and the estimator's floor labelled where they are drawn
def plot_distances(ax, key, distances, floor):
    for p, (color, marker, label) in SHOWN_NOISE.items():
        values = distances[np.flatnonzero(NOISE == p)[0]]
        ax.errorbar(STEPS, values.mean(axis=1), yerr=values.std(axis=1, ddof=1), color=color, marker=marker, ms=4.5,
                    capsize=2.5, lw=1.5, label=label)

    # Reference lines
    threshold = RELAXATION * distances[0, 0].mean()
    ax.axhline(threshold, ls="--", color=style.MUTED, lw=1.0)
    ax.text(1.05, threshold / 1.06, "Half of one\nnoiseless step", ha="left", va="top", fontsize=10, color=style.MUTED)
    ax.axhline(floor, ls=":", color=style.INK, lw=1.0)
    ax.text(16, floor * 1.06, "Estimator floor", ha="right", va="bottom", fontsize=10, color=style.INK)

    # Axes
    ax.set_title(METHODS[key][0], fontsize=12, loc="left")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_yscale("log")
    ax.set_xlabel("Number of summed steps, $L$")


# The smallest distance any L <= 16 reaches, relative to the method's noiseless single-step
# distance, against p. Below the dashed line the method half-relaxes; its half-relaxation L_{1/2}
# hardly changes with p until the line is crossed (about 2.6 summed steps).
def plot_best_distance(ax, saved):
    for key, marker in zip(WALKS, "os"):
        label, color = METHODS[key]
        distances = saved[key]
        # Choose one L per noise level by its mean distance, then show that L's bootstrap SD.
        # Taking the minimum separately in every bootstrap selects favourable fluctuations.
        best_steps = distances.mean(axis=-1).argmin(axis=1)
        best = distances[np.arange(len(distances)), best_steps] / distances[0, 0].mean()
        ax.errorbar(NOISE, best.mean(axis=1), yerr=best.std(axis=1, ddof=1), color=color, marker=marker, ms=5,
                    capsize=2.5, lw=1.6, label=label)
    ax.axhline(RELAXATION, ls="--", color=style.MUTED, lw=1.0)
    ax.text(1.4e-5, RELAXATION * 1.06, "Half-relaxation", ha="right", va="bottom", fontsize=10, color=style.MUTED)

    # Axes: p = 0 on a short linear stretch before the logarithmic decades
    ax.set_title(r"Best distance for any $L\le16$", fontsize=12, loc="left")
    ax.set_xscale("symlog", linthresh=1e-8, linscale=.35)
    ax.set_xlim(0, 1.6e-5)
    ax.set_xticks([0, 1e-8, 1e-7, 1e-6, 1e-5], ["0", "$10^{-8}$", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$"])
    ax.set_yscale("log")
    ax.set_xlabel("Native-gate rate parameter, $p$ (block model)")
    ax.set_ylabel("Relative to one noiseless step")
    ax.legend(frameon=False, loc="upper left", fontsize=10.5)


def plot():
    with np.load(DATA) as saved:
        saved = {key: saved[key] for key in saved.files}

    # The two distance panels share their y axis
    style.apply(font_scale=1.1)
    fig = plt.figure(figsize=(13.2, 4.2))
    first = fig.add_subplot(1, 3, 1)
    axes = [first, fig.add_subplot(1, 3, 2, sharey=first), fig.add_subplot(1, 3, 3)]
    for ax, key in zip(axes[:2], WALKS):
        plot_distances(ax, key, saved[key], saved["floor"].mean())
    axes[0].set_ylabel("Sliced Kolmogorov--Smirnov distance")
    plot_best_distance(axes[2], saved)

    # One legend for the noise levels
    style.legend_below(axes[0], ncol=len(SHOWN_NOISE),
                       title=r"Quantum AMR; approximate block noise, readout-flip probability $p$; "
                             r"mean $\pm$ 1 bootstrap SD")

    style.save(fig, "noisy_convergence.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
