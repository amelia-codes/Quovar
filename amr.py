# Both proposed steps with quantum AMR on seven data geometries (amr/amr_covariance_error.pdf), scored
# per history as in covariance_methods.py (walk_distributions.errors), and the seven data geometries
# with the grids quantum AMR gives each (amr/amr_data_geometries.pdf, drawn with TikZ).
#
# Three more experiments on the coin sum tune classical AMR, scored by the error of its covariance
# averaged over the 64 histories. They have no figure; their results are saved to data/amr.npz, and
# with --classical-amr (plot_style.CLASSICAL_AMR) each geometry's are printed:
#   1. Fixed grids, classical AMR windows chosen from 8 to 1,000 pilot histories, quantum AMR
#      (each branch refines the local grid inside the circuit, with no pilot), and hybrid AMR
#      (each branch refines a classical AMR window)
#   2. Classical AMR window widths (\kappa) and axis choices, from the same 1,000-history samples
#   3. Thresholds (\tau) for rebuilding a classical AMR window when the walk narrows or broadens
#
#   python3.12 amr.py              # recompute (about 15 s) and plot
#   python3.12 amr.py --plot-only  # redraw from data/amr.npz

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import plot_style as style
from covariance_methods import METHODS
from walk import (BITS, D, GAMMA2, ISO_VAR, MODES, N, PAIRS, QUANTUM_AMR_BITS, XI0, all_histories, amr_window,
                  disagreements, fits_grid, pilot_histories, quantum_amr_modes, quantum_amr_step_covariances)
from walk_distributions import errors as step_errors


DATA = Path(__file__).parent / "data" / "amr.npz"

# The seven data geometries: (name, preparatory modes, physical width of the pilot grid and of the
# fixed local grid)
CASES = [
    ("tilted", MODES, 0.08),
    ("axis-aligned", np.diag([0.0020, 0.0015]), 0.08),
    ("anti-tilted", MODES * np.array([1, -1]), 0.08),
    ("isotropic", np.diag([0.0015, 0.0015]), 0.08),
    ("broader", 4 * MODES, 0.32),

    # The fixed local grid already represents these two almost exactly
    ("grid-aligned", np.diag([0.0025, 0.00125]), 0.08),
    ("isotropic-exact", np.diag([0.0025, 0.0025]), 0.08),
]

# Each repetition draws a new sample of pilot histories from a pool of 20,000
PILOT_POOL = 20_000
PILOT_SAMPLES = [8, 16, 32, 64, 128, 512, 1000]
REPS = 80

# Window widths (in standard deviations), axis choices, and the relative width changes
# that trigger a rebuild
WIDTHS = [16, 24, 32]
AXES_LABELS = ["Axis-aligned", "Rotated square", "Rotated rectangular"]
THRESHOLDS = np.array([.10, .25, .50])


# ---------------------------------------------------------------------------
# Exact step covariance on a grid. Every error here is exact rather than estimated from
# samples; test_walk.py checks that sampled circuits agree with it.
# ---------------------------------------------------------------------------

# Covariance of one coin-sum step on a grid (centre, V, \bm\delta), averaged over all histories.
# A +-1 walk has expected history covariance
#   \mathbb E[\widehat\Sigma_N] = \frac{N+1}{6} \sum_{\ell=1}^{d} \mathbf v_\ell \mathbf v_\ell^\top,
# so the step has covariance
#   B (\gamma^2 \mathbb E[\widehat\Sigma_N] + \nu I_d) B^\top, \quad B = V \operatorname{diag}(\bm\delta),
# where the grid rounds the modes \mathbf v_\ell first; its centre does not matter.
def step_covariance(modes, grid):
    center, axes, spacing = grid
    grid_modes = np.rint(modes @ axes / spacing).astype(int)
    basis = axes @ np.diag(spacing)

    lattice = GAMMA2 * ((N + 1) / 6) * (grid_modes.T @ grid_modes)
    lattice += ISO_VAR * np.eye(D)
    return basis @ lattice @ basis.T


# Relative error against the same step without any grid rounding, \gamma^2 \mathbb E[\widehat\Sigma_N]
# with the exact modes
def covariance_error(modes, grid):
    target = GAMMA2 * ((N + 1) / 6) * (modes.T @ modes)
    return np.linalg.norm(step_covariance(modes, grid) - target) / np.linalg.norm(target)


# The error when each branch refines the base grid inside the circuit: quantum AMR from the local
# grid, or hybrid AMR from a classical AMR window. The 64 branches are equally likely. NaN if the
# walk does not fit the base grid even unrefined.
def refined_error(modes, grid):
    try:
        covariance = quantum_amr_step_covariances(grid, modes).mean(axis=0)
    except ValueError:
        return np.nan

    target = GAMMA2 * ((N + 1) / 6) * (modes.T @ modes)
    return np.linalg.norm(covariance - target) / np.linalg.norm(target)


# The error of a window, widened when needed to fit the walk. Width and axis sweeps use
# this same safety rule, so their requested widths are lower bounds on the actual span.
def checked_error(modes, grid):
    center, axes, spacing = grid
    while not fits_grid(modes, (center, axes, spacing)):
        spacing = 2 * spacing
    return covariance_error(modes, (center, axes, spacing))


# ---------------------------------------------------------------------------
# The three experiments, for one data geometry
# ---------------------------------------------------------------------------

# Experiments 1 and 2: classical and hybrid AMR windows from growing numbers of pilot histories,
# and, for the 1,000-history samples, three classical window widths and three axis choices
def pilot_sample_errors(modes, pool, rng):
    classical = np.empty((len(PILOT_SAMPLES), REPS))
    hybrid = np.empty((len(PILOT_SAMPLES), REPS))
    widths = np.empty((len(WIDTHS), REPS))
    axes_choices = np.empty((len(AXES_LABELS), REPS))

    for b, samples in enumerate(PILOT_SAMPLES):
        for r in range(REPS):
            sample = pool[rng.choice(PILOT_POOL, samples, replace=False)]

            # 1: the default window, alone (classical AMR) and refined in the circuit (hybrid AMR)
            window = amr_window(sample, modes=modes)
            classical[b, r] = covariance_error(modes, window)
            hybrid[b, r] = refined_error(modes, window)

            if samples == 1000:
                center, axes, spacing = window
                spreads = np.sqrt(np.linalg.eigvalsh(np.cov(sample.reshape(-1, D).T)))
                # 2: wider windows
                for w, sds in enumerate(WIDTHS):
                    grid = (center, axes, spreads * sds / (1 << BITS))
                    widths[w, r] = checked_error(modes, grid)

                # 2: axis-aligned, rotated with square cells, and the default rotated rectangular cells
                axis_aligned = sample.reshape(-1, D).std(axis=0, ddof=1) * 16 / (1 << BITS)
                for a, grid in enumerate([(center, np.eye(D), axis_aligned),
                                          (center, axes, np.full(D, spacing.max())),
                                          window]):
                    axes_choices[a, r] = checked_error(modes, grid)

    return classical, hybrid, widths, axes_choices


# Experiment 3: the walk narrows (scales[0]) or broadens (scales[1]). Rebuild the classical AMR
# window only if some width changes by more than the threshold, then widen it until the walk fits.
def rebuild_errors(modes, pool, scales, rng):
    rebuilt = np.empty((2, len(THRESHOLDS), REPS))

    for s in range(2):
        for r, scale in enumerate(scales[s]):
            # Histories before and after the change; scaling about XI0 gives the measured law
            # of the rescaled walk
            before = pool[rng.choice(PILOT_POOL, 1000, replace=False)]
            after = pool[rng.choice(PILOT_POOL, 1000, replace=False)]
            after = XI0 + scale * (after - XI0)
            new_modes = scale * modes

            # How much each window width would change
            current, proposed = amr_window(before, modes=modes), amr_window(after, modes=new_modes)
            ratio = proposed[2] / current[2]

            for t, threshold in enumerate(THRESHOLDS):
                rebuild = np.any(ratio < 1 - threshold) if s == 0 else np.any(ratio > 1 + threshold)
                center, axes, spacing = proposed if rebuild else current
                while not fits_grid(new_modes, (center, axes, spacing)):
                    spacing = 2 * spacing
                rebuilt[s, t, r] = covariance_error(new_modes, (center, axes, spacing))

    return rebuilt


def run():
    # Separate random streams for experiments 1 and 2 and for experiment 3
    rng = np.random.default_rng(20261114)
    rng_change = np.random.default_rng(20261122)
    scales = np.stack((rng_change.uniform(.45, .95, REPS), rng_change.uniform(1.05, 1.85, REPS)))

    fixed = np.empty((len(CASES), 2))
    quantum = np.empty(len(CASES))
    classical = np.empty((len(CASES), len(PILOT_SAMPLES), REPS))
    hybrid = np.empty((len(CASES), len(PILOT_SAMPLES), REPS))
    widths = np.empty((len(CASES), len(WIDTHS), REPS))
    axes_choices = np.empty((len(CASES), len(AXES_LABELS), REPS))
    rebuilt = np.empty((len(CASES), 2, len(THRESHOLDS), REPS))
    proposed = np.empty((len(CASES), 2, 64))
    full_grid = (np.full(D, .5), np.eye(D), np.full(D, 1 / (1 << BITS)))

    # Each data geometry's pilot walk is sampled once and shared by all three experiments
    for c, (name, modes, width) in enumerate(CASES):
        pool = pilot_histories(modes, width, PILOT_POOL, seed=300 + c)

        local_grid = (XI0, np.eye(D), np.full(D, width / (1 << BITS)))
        proposed[c] = step_errors(modes, local_grid[2])
        fixed[c] = [covariance_error(modes, full_grid), covariance_error(modes, local_grid)]
        quantum[c] = refined_error(modes, local_grid)
        classical[c], hybrid[c], widths[c], axes_choices[c] = pilot_sample_errors(modes, pool, rng)
        rebuilt[c] = rebuild_errors(modes, pool, scales, rng_change)
        if style.CLASSICAL_AMR:
            print(f"{name}: classical AMR {np.mean(classical[c, -1]):.3%}, quantum AMR {quantum[c]:.3%}, "
                  f"hybrid AMR {np.mean(hybrid[c, -1]):.3%}", flush=True)
        else:
            print(f"{name}: with quantum AMR, pair sum {proposed[c, 0].mean():.2%}, "
                  f"single random pair {proposed[c, 1].mean():.2%}", flush=True)

    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, proposed=proposed, fixed=fixed, classical=classical, quantum=quantum, hybrid=hybrid,
                        widths=widths, axes_choices=axes_choices, rebuilt=rebuilt)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

NAMES = [case[0] for case in CASES]


# Both proposed steps with quantum AMR on each distribution: means and one sample SD over the 64
# histories
def plot_proposed_steps(proposed):
    series = [(METHODS[key][0], proposed[:, k].mean(axis=-1), proposed[:, k].std(axis=-1, ddof=1), METHODS[key][1])
              for k, key in enumerate(("coin_sum", "single_pair"))]
    style.grouped_bars(NAMES, series, r"Covariance error (\%; mean $\pm$ 1 SD)", "amr/amr_covariance_error.pdf",
                       height=4.6, title="Both with quantum AMR; SD over the 64 histories")


# ---------------------------------------------------------------------------
# The seven data geometries and quantum AMR's grids on each (amr_data_geometries.pdf), drawn with
# TikZ in the style of the co-author's original sketch. Each panel is the geometry's fixed local
# grid, 2^8 cells a side and centred on the start. Every grid quantum AMR gives the coin sum, one
# per value of the counter g, is shaded over the 2^9 cells its registers span, so finer grids nest
# inside coarser ones. Every grid draws a line every DRAW_STRIDE of its cells (64: the fixed local
# grid shows 4 cells a side, a quantum AMR grid 8). The dots are positions measured from the
# coin-sum circuit; the isotropic-exact panel shows instead the 2 SD contour of their distribution.
# ---------------------------------------------------------------------------

DRAW_SHOTS = 300
DRAW_STRIDE = 64
PANEL_CM, GAP_CM = 2.3, .26

DRAWING = r"""\documentclass[border=1pt]{standalone}
\usepackage{tikz}
\definecolor{ink}{HTML}{31312B}
\definecolor{frame}{HTML}{52514E}
\definecolor{datablue}{HTML}{378ADD}
\definecolor{gridgreen}{HTML}{639922}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,
  coarse/.style={draw=ink,draw opacity=.23,line width=.43pt},
  fine/.style={draw=ink,draw opacity=.46,line width=.22pt}]
%s
\end{tikzpicture}
\end{document}
"""


# Positions the coin-sum circuit measures with quantum AMR, in cells of the fixed local grid from
# the start: a uniformly random history, its pair coins R_ab and isotropic coins e on its own grid
def circuit_positions(modes, spacing, shots, rng):
    levels, grid_modes = quantum_amr_modes(modes, spacing)
    signs, _ = all_histories(modes)
    branch = rng.integers(len(signs), size=shots)
    g = disagreements(signs)[branch]
    history = np.cumsum(np.einsum("snl,slp->snp", signs[branch], grid_modes[g]), axis=1)

    q = GAMMA2 / (N * (N - 1))
    coins = rng.choice([-1, 0, 1], p=[q / 2, 1 - q, q / 2], size=(shots, len(PAIRS)))
    iso = rng.choice([-1, 0, 1], p=[ISO_VAR / 2, 1 - ISO_VAR, ISO_VAR / 2], size=(shots, D))
    step = sum(coins[:, [k]] * (history[:, a] - history[:, b]) for k, (a, b) in enumerate(PAIRS)) + iso
    return (history[:, -1] + step) / 2.0 ** levels[g]


def plot_data_geometries():
    rng = np.random.default_rng(20261125)
    half = 1 << (BITS - 1)
    scale = PANEL_CM / (2 * half)
    lines = []

    for i, (name, modes, width) in enumerate(CASES):
        x0 = i * (PANEL_CM + GAP_CM)
        point = lambda x, y: f"({x0 + (x + half) * scale:.4f},{(y + half) * scale:.4f})"
        levels, _ = quantum_amr_modes(modes, np.full(D, width / (1 << BITS)))
        grids = sorted({tuple(level) for level in levels})

        # Each grid's extent (half its register's 2^9 cells, in fixed-grid cells) and line spacing
        extents = [np.minimum(2.0 ** (QUANTUM_AMR_BITS - 1) / 2.0 ** np.array(g), half) for g in grids]
        strides = [DRAW_STRIDE / 2.0 ** np.array(g) for g in grids]
        for extent in extents:
            lines.append(rf"\fill[datablue,fill opacity=.18] {point(-extent[0], -extent[1])} rectangle "
                         rf"{point(extent[0], extent[1])};")

        # The fixed local grid, then every quantum AMR grid's lines, each drawn once over the
        # longest extent it has in any grid
        for c in np.arange(-half + DRAW_STRIDE, half, DRAW_STRIDE):
            lines.append(rf"\draw[coarse] {point(c, -half)} -- {point(c, half)} {point(-half, c)} -- {point(half, c)};")
        for axis in range(D):
            reach = {}
            for extent, stride in zip(extents, strides):
                for c in np.arange(-extent[axis], extent[axis] + stride[axis] / 2, stride[axis]):
                    reach[round(c, 6)] = max(reach.get(round(c, 6), 0), extent[1 - axis])
            for c, r in sorted(reach.items()):
                ends = (point(c, -r), point(c, r)) if axis == 0 else (point(-r, c), point(r, c))
                lines.append(rf"\draw[fine] {ends[0]} -- {ends[1]};")

        # The measured positions, or for isotropic-exact the 2 SD contour of their distribution
        positions = circuit_positions(modes, np.full(D, width / (1 << BITS)), DRAW_SHOTS, rng)
        if name == "isotropic-exact":
            covariance = np.cov(circuit_positions(modes, np.full(D, width / (1 << BITS)), 200_000, rng).T)
            values, vectors = np.linalg.eigh(covariance)
            angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
            lines.append(rf"\draw[gridgreen,line width=.7pt,dash pattern=on 1.6pt off 1.1pt,rotate around={{{angle:.2f}:{point(0, 0)}}}] "
                         rf"{point(0, 0)} ellipse ({2 * np.sqrt(values[1]) * scale:.4f} and {2 * np.sqrt(values[0]) * scale:.4f});")
        else:
            lines.append(r"\fill[datablue,fill opacity=.75] " + " ".join(
                f"{point(x, y)} circle (.022)" for x, y in positions) + ";")

        # The frame and the title: the name, and how many grids quantum AMR uses
        lines.append(rf"\draw[frame,line width=.43pt] {point(-half, -half)} rectangle {point(half, half)};")
        count = f"{len(grids)} grid" + ("s" if len(grids) > 1 else "")
        lines.append(rf"\node[anchor=south,align=center,font=\small,inner sep=2pt] at ({x0 + PANEL_CM / 2:.4f},{PANEL_CM:.4f}) "
                     rf"{{{name}\\{count}}};")

    with tempfile.TemporaryDirectory(prefix="quovar-geometries-") as build:
        document = Path(build) / "amr_data_geometries.tex"
        document.write_text(DRAWING % "\n".join(lines))
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", document.name],
                                cwd=build, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"could not compile amr_data_geometries.tex:\n{result.stdout[-3000:]}")
        output = style.FIGURES / "amr" / "amr_data_geometries.pdf"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(document.with_suffix(".pdf").read_bytes())


def plot():
    with np.load(DATA) as saved:
        proposed = 100 * saved["proposed"]

    plot_proposed_steps(proposed)
    plot_data_geometries()


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
