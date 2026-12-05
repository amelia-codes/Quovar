# How should quantum AMR be set, and what does it buy? (amr/quantum_amr_settings.pdf)
#
# Quantum AMR gives each branch of the history, grouped by the counter g, the finest grid on which
# its walk fits. Its settings are the register width n (bits per coordinate), the rule that decides
# whether a branch's walk fits a refinement, and the refinement ratio r. The exact rule requires every
# position of the walk, up to the final \bm\xi^{(N)} + \bm\Delta^{(N+1)}, to fit
# (walk.quantum_amr_modes). The older rule lets the path fill a share of the register's 2^n cells,
# and a final position outside the register wraps around and gives a wrong sample. The exact rule
# leaves nothing to tune, so the rule sweep is only printed.
#
# The control is uniform refinement: every branch on one grid, the finest on which all of them fit,
# with no counter. Quantum AMR and uniform refinement are compared as the register widens, by qubits
# and by CX gates (Qiskit's V-chain, as in noisy_convergence.py), and quantum AMR's refinement ratio
# is varied at n = 9. Each is scored for both proposed steps on the main distribution and 300 random
# walk distributions drawn as in walk_distributions.py. At n = 8, 5 distributions (pair sum) and 1
# (single random pair) do not fit the base grid and are left out.
#
#   python3.12 quantum_amr_settings.py              # recompute (about 2 minutes) and plot
#   python3.12 quantum_amr_settings.py --plot-only  # redraw from data/quantum_amr_settings.npz

import itertools
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

import plot_style as style
from circuit_costs import circuit_natives
from covariance_methods import METHODS
from walk import (D, GAMMA2, ISO_VAR, LOCAL_GRID, MODES, N, PAIRS, QUANTUM_AMR_BITS, SINGLE_RANDOM_PAIR,
                  all_histories, disagreements, make_walk, quantum_amr_modes, random_pair_covariance, scaled_modes)
from walk_distributions import random_modes


DATA = Path(__file__).parent / "data" / "quantum_amr_settings.npz"
STEPS = {"coin_sum": None, "single_pair": SINGLE_RANDOM_PAIR}
SPACING = LOCAL_GRID[2]
DISTRIBUTIONS = 300

# The chosen settings, and the values each sweep tries
CHOSEN_BITS, CHOSEN_RATIO = QUANTUM_AMR_BITS, 2.
BITS_SWEEP = [8, 9, 10, 11, 12]
FILLS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
RATIOS = [2., 2 ** .5, 2 ** .25, 2 ** .125]


# The control, uniform refinement: quantum AMR's grids with every branch on the coarsest of them,
# which is the finest grid on which all of them fit
def uniform_modes(modes, spacing, bits, random_pairs=None, ratio=CHOSEN_RATIO, fill=None):
    levels, _ = quantum_amr_modes(modes, spacing, bits, random_pairs, ratio=ratio, fill=fill)
    levels = np.broadcast_to(levels.min(axis=0), levels.shape)
    return levels, np.rint(modes[None] * ratio ** levels[:, None] / spacing).astype(int)


# Mean per-history covariance error (as in walk_distributions.py) and the exact probability of a
# wrong sample, for one step and one setting. NaN if the walk does not fit the base grid.
def scored(modes, random_pairs, bits, ratio=CHOSEN_RATIO, fill=None, uniform=False):
    try:
        levels, grid_modes = (uniform_modes if uniform else quantum_amr_modes)(modes, SPACING, bits, random_pairs,
                                                                               ratio=ratio, fill=fill)
    except ValueError:
        return np.nan, np.nan
    step_modes = None if random_pairs is None else scaled_modes(modes, SPACING, levels, random_pairs[2], ratio)
    signs, histories = all_histories(modes)
    g = disagreements(signs)

    # The steps each branch can take, with their probabilities: lazy coins on every pair (pair sum)
    # or one pair with a sign (single random pair), then the isotropic step
    q = GAMMA2 / (N * (N - 1))
    coins = np.array(list(itertools.product((-1, 0, 1), repeat=len(PAIRS))))
    coins_p = np.prod(np.where(coins == 0, 1 - q, q / 2), axis=1)
    iso = np.array(list(itertools.product((-1, 0, 1), repeat=D)))
    iso_p = np.prod(np.where(iso == 0, 1 - ISO_VAR, ISO_VAR / 2), axis=1)

    errors, wrong = [], 0.
    for s, k, history in zip(signs, g, histories):
        lattice = np.cumsum(s @ grid_modes[k], axis=0)
        if random_pairs is None:
            covariance = GAMMA2 * np.cov(lattice.T) + ISO_VAR * np.eye(D)
            steps, p = coins @ np.array([lattice[a] - lattice[b] for a, b in PAIRS]), coins_p
        else:
            covariance = random_pair_covariance(s, step_modes[k], random_pairs)
            scaled = np.cumsum(s @ step_modes[k], axis=0)
            differences = np.array([scaled[a] - scaled[b] for a, b in PAIRS])
            steps, p = np.concatenate((differences, -differences)), np.full(2 * len(PAIRS), .5 / len(PAIRS))

        # Covariance error in physical units, on the branch's grid
        cells = np.diag(SPACING / ratio ** levels[k])
        target = GAMMA2 * np.cov(history.T)
        errors.append(np.linalg.norm(cells @ covariance @ cells - target) / np.linalg.norm(target))

        # Final positions outside the register, which starts at its centre
        final_position = lattice[-1] + steps[:, None] + iso[None]
        outside = np.any((final_position >= 1 << (bits - 1)) | (final_position < -(1 << (bits - 1))), axis=-1)
        wrong += (p[:, None] * iso_p[None] * outside).sum() / len(signs)

    return np.mean(errors), wrong


# Qubits and CX gates of one step's walk on the main distribution, each of shape (grid, step, width)
# with grid 0 quantum AMR and 1 uniform refinement, and quantum AMR's CX gates at each refinement
# ratio, shape (step, ratio). A uniform walk has one grid, so make_walk gives it no counter.
def costs():
    def walk(random_pairs, bits, uniform=False, ratio=CHOSEN_RATIO):
        levels, grid_modes = (uniform_modes if uniform else quantum_amr_modes)(MODES, SPACING, bits, random_pairs,
                                                                               ratio=ratio)
        step_modes = None if random_pairs is None else scaled_modes(MODES, SPACING, levels, random_pairs[2], ratio)
        if uniform:
            grid_modes, step_modes = grid_modes[0], None if step_modes is None else step_modes[0]
        qc = make_walk(bits, np.full(D, 1 << (bits - 1)), grid_modes, 1, 0,
                       None if random_pairs is None else random_pairs[:2], step_modes)[0]
        return qc.num_qubits, circuit_natives(qc)[:, 1].sum()

    sizes = np.array([[[walk(random_pairs, bits, uniform) for bits in BITS_SWEEP] for random_pairs in STEPS.values()]
                      for uniform in (False, True)])
    ratio_cx = np.array([[walk(random_pairs, CHOSEN_BITS, ratio=ratio)[1] for ratio in RATIOS]
                         for random_pairs in STEPS.values()])
    return sizes[..., 0], sizes[..., 1], ratio_cx


def run():
    rng = np.random.default_rng(20261126)
    distributions = [MODES] + [random_modes(rng.uniform(0, 180), np.exp(rng.uniform(0, np.log(30))),
                                            2.0 ** rng.uniform(-8, 1), rng) for _ in range(DISTRIBUTIONS)]

    # Each sweep, shape (setting, step, distribution, [error, wrong]); the width sweep has one for
    # quantum AMR and one for uniform refinement, and the exact rule at n = 9 is the last entry of the
    # rule sweep
    def sweep(settings):
        return np.array([[[scored(modes, random_pairs, **setting) for modes in distributions]
                          for random_pairs in STEPS.values()] for setting in settings])

    bits = np.array([sweep([{"bits": bits, "uniform": uniform} for bits in BITS_SWEEP]) for uniform in (False, True)])
    rules = sweep([{"bits": CHOSEN_BITS, "fill": fill} for fill in FILLS] + [{"bits": CHOSEN_BITS}])
    ratios = sweep([{"bits": CHOSEN_BITS, "ratio": ratio} for ratio in RATIOS])
    qubits, cx, ratio_cx = costs()

    for name, values, labels in (("quantum AMR, bits", bits[0], BITS_SWEEP), ("uniform, bits", bits[1], BITS_SWEEP),
                                 ("rule", rules, FILLS + ["exact"]), ("ratio", ratios, np.round(RATIOS, 3))):
        for label, setting in zip(labels, values):
            print(f"{name} {label}: error " + ", ".join(f"{100 * np.nanmean(v[:, 0]):.2f}%" for v in setting)
                  + "; wrong " + ", ".join(f"{100 * np.nanmean(v[:, 1]):.2f}%" for v in setting)
                  + f"; do not fit {np.isnan(setting[..., 0]).sum(axis=1).tolist()}", flush=True)
    print("qubits", qubits.tolist(), "CX", cx.tolist(), "CX by ratio", ratio_cx.tolist())

    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, bits=bits, rules=rules, ratios=ratios, qubits=qubits, cx=cx, ratio_cx=ratio_cx)


# ---------------------------------------------------------------------------
# Figure, one row: quantum AMR's and uniform refinement's error against qubits and against CX gates
# as the register widens, and quantum AMR's error against its refinement ratio. Points are means over
# the main and 300 random distributions, error bars one sample SD across them; the proposed setting
# is ringed.
# ---------------------------------------------------------------------------

# Each trace's label, colour and marker, by step and grid (0 quantum AMR, 1 uniform refinement):
# quantum AMR in the step's colour, uniform refinement in salmon (pair sum) and gold (single random pair)
TRACES = {
    ("coin_sum", 0): (f"{METHODS['coin_sum'][0]}, quantum AMR", METHODS["coin_sum"][1], "o"),
    ("coin_sum", 1): (f"{METHODS['coin_sum'][0]}, uniform refinement", style.COLORS["SALMON"], "^"),
    ("single_pair", 0): (f"{METHODS['single_pair'][0]}, quantum AMR", METHODS["single_pair"][1], "s"),
    ("single_pair", 1): (f"{METHODS['single_pair'][0]}, uniform refinement", style.COLORS["GOLD"], "D"),
}
RING = dict(marker="o", ms=14, mfc="none", mec=style.MUTED, mew=1., ls="none", zorder=0)


def mean_sd(errors):
    data = 100 * errors
    return np.nanmean(data, axis=-1), np.nanstd(data, axis=-1, ddof=1)


def plot():
    with np.load(DATA) as saved:
        saved = {key: saved[key] for key in saved.files}

    # The two register-width panels share their logarithmic y axis
    style.apply(font_scale=1.1)
    fig = plt.figure(figsize=(13.2, 4.2))
    first = fig.add_subplot(1, 3, 1)
    axes = [first, fig.add_subplot(1, 3, 2, sharey=first), fig.add_subplot(1, 3, 3)]
    chosen = BITS_SWEEP.index(CHOSEN_BITS)

    # Error against qubits and CX gates, n = 8 to 12 from left to right. Traces with equal qubit
    # counts would hide each other, so each is nudged sideways.
    for (k, step), grid in itertools.product(enumerate(STEPS), (0, 1)):
        label, color, marker = TRACES[step, grid]
        mean, sd = mean_sd(saved["bits"][grid, :, k, :, 0])
        for ax, x in ((axes[0], saved["qubits"][grid, k] + (2 * k + grid - 1.5) * .15), (axes[1], saved["cx"][grid, k])):
            ax.errorbar(x, mean, yerr=sd, color=color, marker=marker, ms=5, lw=1.4, capsize=2.5)
            if grid == 0:
                ax.plot(x[chosen], mean[chosen], **RING)
    axes[0].set(xlabel="Qubits", ylabel=r"Covariance error (\%)", yscale="log")
    axes[0].set_xticks(range(saved["qubits"].min(), saved["qubits"].max() + 1, 2))
    axes[1].set(xlabel="CX gates per step (thousands)", xscale="log")
    axes[1].set_xticks([2e4, 5e4, 1e5, 2e5], ["20", "50", "100", "200"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_yticks([.1, .2, .5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[1].tick_params(labelleft=False)

    # Quantum AMR's refinement ratio at n = 9
    for k, step in enumerate(STEPS):
        label, color, marker = TRACES[step, 0]
        mean, sd = mean_sd(saved["ratios"][:, k, :, 0])
        x = np.arange(len(RATIOS)) + (k - .5) * .1
        axes[2].errorbar(x, mean, yerr=sd, color=color, marker=marker, ms=5, lw=1.4, capsize=2.5)
        axes[2].plot(x[0], mean[0], **RING)
    axes[2].set_xticks(range(len(RATIOS)), [r"$2$", r"$2^{1/2}$", r"$2^{1/4}$", r"$2^{1/8}$"])
    axes[2].set(xlabel=r"Quantum AMR's refinement ratio, $r$ ($n=9$)", ylabel=r"Covariance error (\%)")
    axes[2].set_ylim(bottom=0)

    handles = [Line2D([0], [0], color=color, marker=marker, ms=5, lw=1.4, label=label)
               for label, color, marker in TRACES.values()]
    handles.append(Line2D([0], [0], label=r"Proposed setting ($n=9$, $r=2$)", **RING))
    style.legend_below(axes[1], ncol=3, handles=handles,
                       title=f"Means $\\pm$ 1 SD over {DISTRIBUTIONS + 1} walk distributions, exact fit rule; "
                             r"left and middle: $n=8$ to $12$ bits per coordinate, CX gates of the main distribution")
    style.save(fig, "amr/quantum_amr_settings.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
