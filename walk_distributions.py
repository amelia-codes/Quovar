# Do the two proposed steps hold up on other walk distributions? (walk_distributions.pdf)
#
# The walk's two displacement modes set its distribution, and so the shape of the history's
# covariance: the orientation of its long axis, its elongation (long-axis over short-axis standard
# deviation) and its size. 3,000 random distributions vary all three, each with randomly chosen
# modes. Both steps run with quantum AMR on the fixed local grid and are scored exactly on every one
# of the 64 histories, against the same target as covariance_methods.py.
#
#   python3.12 walk_distributions.py              # recompute (about 30 s) and plot
#   python3.12 walk_distributions.py --plot-only  # redraw from data/walk_distributions.npz

import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import plot_style as style
from covariance_methods import METHODS
from walk import (D, GAMMA2, LOCAL_GRID, MODES, SINGLE_RANDOM_PAIR, XI0, all_histories, disagreements,
                  quantum_amr_modes, quantum_amr_step_covariances, random_pair_covariance, scaled_modes)


DATA = Path(__file__).parent / "data" / "walk_distributions.npz"
STEPS = ["coin_sum", "single_pair"]
DISTRIBUTIONS = 3000

# The ranges: orientation in degrees, elongation, and size relative to the main distribution's long
# axis, up to 2 (any larger may not fit the local grid at some angles). The figure bins each one.
RANGES = {"angle": (0, 180), "elongation": (1, 30), "size": (2.0 ** -8, 2)}
BINS = {"angle": np.linspace(0, 180, 13), "elongation": np.geomspace(1, 30, 9), "size": 2.0 ** np.arange(-8, 2)}


# Relative step-covariance error of both steps with quantum AMR, refining a base grid of this
# spacing around the start, on each of the 64 histories, shape (2, 64). The coin sum's covariance is
# exact; the single random pair's is
#   2 \widehat\Sigma(\tilde{\bm\xi}) + \nu I_d
# on the branch's grid refined for its own step, from the modes scaled by \gamma / \sqrt2 and
# rounded (walk.py)
def errors(modes, spacing=LOCAL_GRID[2]):
    base = (XI0, np.eye(D), spacing)
    levels, _ = quantum_amr_modes(modes, spacing, random_pairs=SINGLE_RANDOM_PAIR)
    step_modes = scaled_modes(modes, spacing, levels, SINGLE_RANDOM_PAIR[2])
    signs, histories = all_histories(modes)
    g = disagreements(signs)

    # Each step's covariance in physical units, on each branch's own grid
    cells = spacing / 2.0 ** levels[g]
    single = np.array([random_pair_covariance(s, step_modes[k], SINGLE_RANDOM_PAIR) for s, k in zip(signs, g)])
    covariances = [quantum_amr_step_covariances(base, modes), cells[:, :, None] * single * cells[:, None, :]]

    target = GAMMA2 * np.array([np.cov(history.T) for history in histories])
    norm = np.linalg.norm(target, axis=(1, 2))
    return np.array([np.linalg.norm(c - target, axis=(1, 2)) / norm for c in covariances])


def rotation(degrees):
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


# Modes for a distribution whose covariance C has its long axis at `angle` degrees, this
# elongation, and this size relative to the main distribution's long axis: the rows of Q C^{1/2},
# for a random rotation or reflection Q, so that \sum_\ell \mathbf v_\ell \mathbf v_\ell^\top = C
def random_modes(angle, elongation, size, rng):
    long_axis = np.sqrt(np.linalg.eigvalsh(MODES.T @ MODES)[1])
    root = rotation(angle) @ np.diag([1, 1 / elongation]) @ rotation(angle).T
    q = rotation(rng.uniform(0, 360)) @ np.diag([1, rng.choice([-1, 1])])
    return size * long_axis * q @ root


# Each distribution's orientation is uniform, and its elongation and size log-uniform, over RANGES
def run():
    rng = np.random.default_rng(20261125)
    angle = rng.uniform(*RANGES["angle"], DISTRIBUTIONS)
    elongation, size = (np.exp(rng.uniform(*np.log(RANGES[key]), DISTRIBUTIONS)) for key in ("elongation", "size"))
    properties = np.stack((angle, elongation, size), axis=1)
    results = np.array([errors(random_modes(*p, rng)) for p in properties])

    means = 100 * results.mean(axis=-1)
    for k, step in enumerate(STEPS):
        print(f"{METHODS[step][0]}: mean error {np.median(means[:, k]):.2f}% (median distribution), "
              f"{np.percentile(means[:, k], 95):.2f}% (95th percentile), {means[:, k].max():.2f}% (worst)")

    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, properties=properties, errors=results)


# ---------------------------------------------------------------------------
# Figure: each step's mean error against each property, binned, and the fraction of distributions
# below each error. Error bars are one sample SD across the distributions in a bin.
# ---------------------------------------------------------------------------

def plot():
    with np.load(DATA) as saved:
        properties, means = saved["properties"], 100 * saved["errors"].mean(axis=-1)

    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    panels = [
        ("angle", "Orientation of the long axis ($^\\circ$)", False),
        ("elongation", "Elongation (long/short axis SD)", True),
        ("size", "Size of the long axis (relative to main)", True),
    ]

    # Each property, binned: the mean error of the distributions in each bin, the two steps
    # slightly apart, on one shared scale
    top = 0.
    for ax, (column, (key, xlabel, log)) in zip(axes.flat, enumerate(panels)):
        edges = BINS[key]
        centers = np.sqrt(edges[1:] * edges[:-1]) if log else (edges[1:] + edges[:-1]) / 2
        which = np.digitize(properties[:, column], edges[1:-1])
        for k, step in enumerate(STEPS):
            values = [means[which == b, k] for b in range(len(centers))]
            shift = (k - .5) * .12 * np.diff(np.log(edges)).mean() if log else (k - .5) * .12 * np.diff(edges).mean()
            x = centers * np.exp(shift) if log else centers + shift
            mean, sd = np.array([v.mean() for v in values]), np.array([v.std(ddof=1) for v in values])
            ax.errorbar(x, mean, yerr=sd, color=METHODS[step][1], marker="o", ms=4.5, lw=1.4, capsize=2.5)
            top = max(top, (mean + sd).max())
        ax.set(xlabel=xlabel, ylabel=r"Mean covariance error (\%)")
    for ax in axes.flat[:3]:
        ax.set_ylim(0, 1.08 * top)
    axes[0, 0].set_xticks(np.arange(0, 181, 45))
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_xticks(2.0 ** np.arange(-8, 2, 2), [f"$2^{{{p}}}$" for p in range(-8, 2, 2)])

    # All distributions: the fraction whose mean error is at most each value
    ax = axes[1, 1]
    for k, step in enumerate(STEPS):
        ax.plot(np.sort(means[:, k]), np.arange(1, len(means) + 1) / len(means), color=METHODS[step][1], lw=1.4)
    ax.set(xlabel=r"Mean covariance error (\%)", ylabel="Fraction of distributions", xlim=(0, None), ylim=(0, 1.02))

    style.legend_below(axes[1, 0], ncol=2, title=f"Both with quantum AMR, on {DISTRIBUTIONS:,} random walk distributions",
                       handles=[Line2D([0], [0], color=METHODS[step][1], marker="o", ms=4.5, lw=1.4,
                                       label=METHODS[step][0]) for step in STEPS])
    style.save(fig, "walk_distributions.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
