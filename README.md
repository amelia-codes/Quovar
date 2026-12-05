# Quovar

Quovar builds coherent random-walk steps whose covariance follows the walk's
own history, and studies how quantum adaptive mesh refinement (quantum AMR),
which refines each branch's register grid inside the circuit, changes their
accuracy. There are two proposed steps: the
**pair sum** (the coin sum below; QCLT in earlier versions) and the
**single random pair**. Both read the history straight from the walk's own
coins, so neither needs a measurement or classical computation between steps.
The examples use two coordinates, three history samples and 8-bit position
registers: 33 logical qubits for the coin sum and 31 for the single random
pair, plus 4 with quantum AMR (a 2-qubit counter and one more bit per position
register). Every circuit is coherent: nothing is measured or prepared again
until every qubit is measured at the end.

## Run it

Use Python 3.12 with the packages in `requirements.txt`. The figures need LaTeX
with Computer Modern fonts. Run from the repository root.

```bash
python3.12 generate_paper_figures.py              # recompute the main experiments, then plot
python3.12 generate_paper_figures.py --plot-only  # redraw from the saved data
python3.12 generate_paper_figures.py --classical-amr  # also show classical and hybrid AMR
python3.12 -m unittest                            # check the circuits and measurement laws
```

Each experiment module also runs on its own, for example `python3.12 amr.py`.
The additional studies run separately:

```bash
python3.12 random_pairs.py --plot-only          # number of random pairs per step
python3.12 walk_distributions.py --plot-only    # 3,000 walk distributions
python3.12 quantum_amr_settings.py --plot-only  # register width and refinement choices
python3.12 device_benchmark.py --print-only    # saved gate-by-gate device simulations
```

Omit `--plot-only` or `--print-only` to recompute an additional study. The device
benchmark takes about an hour; the other additional studies take a few minutes.
Results go to `data/` (NumPy arrays) and `figures/` (PDF figures and LaTeX
tables), with AMR comparisons and refinement plots in `figures/amr/`.
Generated data and PDFs are not kept in git; the figure guide and method
figures' LaTeX sources in `figures/methods/` are tracked.

## Read the code in this order

| File | Contents |
| --- | --- |
| [`walk.py`](walk.py) | The setting, integer adders, the walk circuit with either proposed step, its exact sampler, quantum AMR's refinement of any base grid, and the pilot walk and window of the optional classical AMR |
| [`covariance_methods.py`](covariance_methods.py) | The next-step methods on the fixed local grid and with quantum AMR at 384 shots, the readout-budget sweep, and the error table |
| [`clt_convergence.py`](clt_convergence.py) | Repeated steps of both proposed methods, with quantum AMR, converging to a Gaussian |
| [`noisy_convergence.py`](noisy_convergence.py) | Convergence under approximate instruction-block noise, with failure probabilities calculated from native-gate counts; also four device-inspired rate settings |
| [`device_benchmark.py`](device_benchmark.py) | One step of a toy instance compiled for each of the four devices and simulated with their gate, idle and readout errors (about an hour; not run by `generate_paper_figures.py`) |
| [`amr.py`](amr.py) | Both proposed steps with quantum AMR on seven data geometries, and a drawing of each with quantum AMR's grids; also the coin sum on every grid and classical AMR's settings, saved but not drawn |
| [`circuit_costs.py`](circuit_costs.py) | Explicit circuits for the readout methods, the qubit-count table, and shared native-gate counts for the noise and AMR studies |
| [`random_pairs.py`](random_pairs.py), [`walk_distributions.py`](walk_distributions.py), [`quantum_amr_settings.py`](quantum_amr_settings.py) | Additional studies of pair count, walk distributions and refinement choices |
| [`plot_style.py`](plot_style.py) | Shared fonts, colours, legend placement, and the `--classical-amr` switch |
| [`circuit_diagrams.py`](circuit_diagrams.py), [`figures/methods/`](figures/methods/README.md) | Pseudocode, a flowchart, the circuit and its subcircuits for every method, as LaTeX drawings to `\input` into your own floats |
| [`test_walk.py`](test_walk.py), [`test_covariance_methods.py`](test_covariance_methods.py), [`test_noise.py`](test_noise.py) | Circuit measurement laws, grid bounds, block-noise sampling and comparison statistics |

## The walk

The notation follows the paper. The walker starts at $\xi^{(0)}$ and takes
N = 3 preparatory steps in d = 2 coordinates; its positions
$\xi^{(1)},\ldots,\xi^{(N)}$ are the history, with sample covariance
$\hat\Sigma_N$. Each pair of history samples contributes
$R_{ab}(\xi^{(a)}-\xi^{(b)})$, where the lazy coin $R_{ab}$ is $-1$, $0$ or $+1$
with probabilities $q/2$, $1-q$ and $q/2$. Since

$$
\sum_{a<b}(\xi^{(a)}-\xi^{(b)})(\xi^{(a)}-\xi^{(b)})^T=N(N-1)\hat\Sigma_N,
$$

choosing $q=\gamma^2/[N(N-1)]$ gives step covariance $\gamma^2\hat\Sigma_N$, with
$\gamma^2=2.38^2/d$. A small independent $\pm1$ step of variance $\nu$ per
coordinate keeps the covariance positive definite.

The single random pair instead adds one pair difference, chosen uniformly,
with a Rademacher sign $R$. A uniformly chosen pair difference has covariance
$2\hat\Sigma_N$ on average, so the step needs a scale of $\gamma/\sqrt2$.
A probability can't supply it, because $\gamma^2/2>1$ for $d=2$, so the circuit
scales the displacement modes by $\gamma/\sqrt2$ and rounds them to the grid.
Its covariance is $\gamma^2\hat\Sigma_N$ up to that rounding. With $K\ge2$
lazy draws, each moving with probability $\gamma^2/(2K)$, no scaling is needed
and the covariance is exact.

The preparatory sign coins determine the whole history, so both circuits add
pair differences straight from those coins and never store the history. The
single random pair adds each history increment once, controlled on a flag that
is set when the increment lies inside the drawn pair.
This compression relies on the history being generated by known coins; it does
not apply to an arbitrary unknown quantum history.

Every gate is a fresh coin (H or RY on $|0\rangle$, or a state preparation of
the pair index on fresh qubits) or a controlled X, possibly with open controls,
which only permutes basis states. Measuring the circuit is therefore equivalent to
drawing the coins at random and applying the gates to bits, which is how
`walk.sample_circuit` simulates it exactly. The same fact means the walk has no
interference and offers no quantum speedup over classical sampling.

## Grids

Every method runs on the fixed local grid, 256 cells across 0.08 around the
start, and with quantum AMR, which refines that grid inside the circuit.

Quantum AMR needs no pilot run and no measurement. With two coins per step, a
branch's path length in each coordinate depends only on how many of its N
preparatory steps have disagreeing coins. A 2-qubit counter holds that number.
Each coordinate then uses the finest power-of-two refinement of the fixed local
grid at which every branch with that count keeps its history, and every final
position its step can reach, inside the position register. The mode constants
for every refinement are compiled in, and adders controlled on the counter's
bits select them. The position registers have 9 bits instead of 8, so the walk
needs 4 more qubits, and it is still sampled exactly. The tests check, shot by
shot, that no final position wraps around the register.

The rule bounds the final position because an earlier one did not: letting the
history fill half of an 8-bit register wrapped the final position around in
about 12% of coin-sum and 15% of single-random-pair samples, each a wrong
sample. Each step has its own rule (`walk.quantum_amr_modes`), since the single
random pair reaches less far than the coin sum. On the main distribution both
get exactly the grids the old rule gave.

Most of quantum AMR's gain comes from refining at all. On the tilted data geometry
every branch fits two levels finer than the local grid, and that fixed
refinement alone gives 2.8% mean error per history. Refining each branch
separately lowers this to 2.4%. The refinement table depends on the known modes.

Quantum AMR is the default wherever one grid is shown: the method table, the
readout-budget sweep and the convergence experiments
(`covariance_methods.MAIN_GRID`).

On the seven data geometries (`amr.py`), both steps with quantum AMR
stay between 2.1% and 2.5% mean error per history for the coin sum and 1.3% and
2.3% for the single random pair, except on the two the local grid already
represents exactly, where the coin sum is almost exact (0.01% or less) and the
single random pair, whose scaled modes are rounded, is at 0.4%.

### Classical and hybrid AMR (`--classical-amr`)

The experiments also compute two more grids, which every figure, table and
method drawing leaves out unless `--classical-amr` is given:

```bash
python3.12 generate_paper_figures.py --plot-only --classical-amr
```

| Grid | Pilot run | In-circuit refinement |
| --- | --- | --- |
| Classical AMR | Yes | No |
| Hybrid AMR | Yes | Yes, of the classical AMR window |

Classical AMR measures histories from a coarse 6-bit pilot circuit, then
chooses the next circuit's grid: centred on their mean, aligned with their
principal axes, initially spanning 16 standard deviations. The window widens
by factors of two until every rounded history and every final position of
both proposed steps fits. The known preparatory modes supply these bounds.
The choice is classical and happens between circuits. Hybrid AMR refines a
classical AMR window the way quantum AMR refines the local grid, along the
window's axes. Both use the same 40 windows, each chosen from 1,000 pilot
histories. `amr.py` also scores the coin sum on every kind of grid on the seven
data geometries, and its error, averaged over them, for every classical AMR
setting: the number of pilot histories (for classical and hybrid AMR), the
window's width $\kappa$ and axes, and the threshold $\tau$ for rebuilding it.
These results are saved to `data/amr.npz` but not drawn. Window-width and axis
sweeps apply the same safety widening before scoring each choice. These
experiments score the coin sum's covariance averaged over the 64 histories,
not per history.

On the main distribution, classical AMR alone improves the single random pair
but increases the coin sum's covariance error (15.35% against 8.38% on the
fixed local grid). This comparison includes the window widening needed to
keep final positions inside the register. Hybrid AMR is no better than quantum
AMR for the coin sum (2.43% against 2.38%) and slightly better for the single random pair
(1.75% against 2.20%), but needs a pilot run and a new circuit for every
window. On the seven data geometries, the classical and hybrid results are recorded separately
in `data/amr.npz`; their error is measured after averaging the covariance over
histories.

With the flag, the drawings in `figures/methods/` show classical AMR as an
optional, dashed stage after the readout. In the paper, define
`\qvClassicalAMR` in the preamble to get the same (see
[`figures/methods/README.md`](figures/methods/README.md)).

## The comparison methods

All are scored by the relative error of their next-step covariance against
the same continuous-history target, on all 64 histories, on the fixed local
grid and with quantum AMR. Every method is a quantum circuit, in `walk.py` or
`circuit_costs.py`.

| Method | What it does |
| --- | --- |
| Pair sum | The coin-sum step |
| Cauchy–Schwarz upper bound | Measured variances; every correlation set to +1 |
| Cauchy–Schwarz upper/lower average | Measured variances; correlations set to 0 (the diagonal covariance) |
| Single random pair | One uniformly chosen pair difference with a Rademacher sign, from modes scaled by $\gamma/\sqrt2$ and rounded |
| SWAP test | Signed-distance overlap of the centred columns, plus measured variances |
| Hadamard test | Signed real overlap of the centred columns, plus measured variances |
| Amplitude estimation | Canonical phase estimation of the pair-product means; 381 oracle calls |
| Covariance matrix preparation + readout | The state $S/\operatorname{tr}S$ (Gordon et al. 2022), read out with finite shots, plus a measured trace |

The two Cauchy–Schwarz readouts are still computed, saved and tested, but are
left out of every figure and table (`covariance_methods.SHOWN`).

On each grid the history is rounded onto that grid (each branch's own, with
quantum AMR), the method works in its units, and its step is mapped back to
physical coordinates. A readout with quantum AMR reads the history from the
walk's refined register.

The table shows every method with quantum AMR, and `covariance_methods_amr.pdf`
every method on the fixed local grid and with quantum AMR. Quantum AMR
improves every method on the fixed grid. With it, the single random pair has
the lowest mean error (2.20% against the coin sum's 2.38%), but its error varies
more between histories, and on the fixed grid its rounded modes make it worse
than the coin sum (11.80% against 8.38%).

The coin sum and the single random pair output a step. They are scored by the
exact covariance of that step, which the tests check against their circuits,
shot by shot for the single random pair. Repeated single-random-pair steps
start further from Gaussian than coin-sum steps and catch up by about 10
summed steps.

### Noise

`noisy_convergence.py` uses an approximate block-noise model. An instruction
with $n_1$ one-qubit and $n_2$ two-qubit native gates fails with probability
$1-(1-p)^{n_1+n_2}$; a failure depolarizes all of that instruction's qubits.
Each measured bit also flips with probability $p$. Native counts assume
borrowed-qubit V-chain synthesis for multi-controlled X gates ($12k-22$ CX
for $k\ge4$ controls), giving about 100,000 CX gates per coin-sum step with
quantum AMR and 75,000 per single-random-pair step. The bit sampler is exact
for this block model. Depolarizing the whole instruction is an approximation
to errors within its native decomposition, which can contain interference
and borrowed qubits. `test_noise.py` checks the block model against a density
matrix calculation.

The distance is the sliced Kolmogorov–Smirnov distance, not the Wasserstein
distance of `clt_convergence.py`: the latter grows with how far a ruined shot
lands, so a small number of distant outcomes can dominate it. In the block
model, noise does not slow the early convergence. Both methods halve their single-step distance after
about 2.6 summed steps at every $p$ up to $10^{-7}$ ($2\times10^{-7}$ for the single
random pair). But each extra step adds gates and so errors, so the distance has a
minimum: at $L=16$ without noise, $L=10$ at $p=10^{-8}$, $L=4$ at $p=10^{-7}$
and $L\le2$ above $10^{-6}$. Above about $2\times10^{-7}$ the distance never
halves.

Under the published error rates of Quantinuum Helios, IBM Heron r3, Google
Willow and IonQ/Oxford Ionics' 99.99% prototype gates, one step has from 10
(single random pair, IonQ/Oxford Ionics) to 520 (coin sum, Google Willow)
expected gate errors (all-to-all connectivity and no idle errors assumed, so the
superconducting devices are optimistic), and its output is as far from Gaussian
as at $p=10^{-5}$. Their equivalent uniform $p$ is 300 to 24,000 times what
the methods tolerate in the block model. These are model comparisons rather
than measured hardware tolerances. The rate assumptions are listed in
`noisy_convergence.DEVICES`.

`device_benchmark.py` compares gate-by-gate simulation with the block model on
a toy instance small enough to simulate in full: 3-bit registers on the fixed grid, 23 qubits and 849 CX for
the pair sum and 21 qubits and 589 CX for the single random pair, more than 100
times smaller than the real step. It compiles one step to each device's native
gates, routes it on IBM's heavy-hex and Google's square lattice, and simulates
64 shots in Qiskit Aer with depolarizing gate errors, idle errors (T1 and T2 on
the superconducting devices, Helios' memory error on both ion devices) and
readout errors. It reports linear XEB fidelity and sliced KS and Wasserstein
distances of the steps, together with a perfect-device reference at the same
64-shot budget. Its reference probabilities are estimated from two million
noiseless samples. The device results depend on the assumed gate, memory and
readout rates and on the chosen compilation; they describe these simulated
models rather than measurements of the named devices.

The six readout methods output covariance entries, not a step. Each gets
384 shots (or oracle calls), split over its circuits, and measures everything
it uses: no variance, norm or trace is supplied. Cauchy–Schwarz, SWAP and
Hadamard measure the two variances with the pair-product circuit, which
estimates the mean of the pair products
$(\xi^{(i)}-\xi^{(j)})_k(\xi^{(i)}-\xi^{(j)})_l/2$; covariance preparation
measures its trace with one, and amplitude estimation runs it as its state
preparation. The estimate then feeds an
ideal Gaussian step loader, which a real device would also have to implement.
Equal shot counts are not equal gate counts or run times.

The qubit table reports the width of a complete walk for the direct-step
methods and the width of an isolated measurement circuit for each readout.
The latter's full step-generation cost also includes history access, grid
selection and Gaussian loading. These stage widths describe different tasks;
an end-to-end resource comparison must account for that additional work.

All error bars and bands show mean ± one sample standard deviation (`ddof=1`)
across histories, repetitions or (with `--classical-amr`) windows, not standard errors. A lower whisker
can extend below zero for skewed errors; the method bar charts have linear
axes that clip it at zero, and logarithmic axes clip it at the visible axis
boundary. Each covariance method uses the same colour in all plots.

## Caveats

- The readout methods' measurement laws are sampled directly; the tests check
  them against the explicit circuits in `circuit_costs.py`.
- The readout circuits are compiled from the history they read, the usual
  data-loading assumption: a readout needs many shots on one fixed history.
  The coin sum and the single random pair instead add the pair differences
  straight from the walk's own coins.
- A walk with $L$ steps uses $23+10L$ working qubits for the coin sum and
  $24+7L$ for the single random pair, and quantum AMR adds a 2-qubit counter
  and one bit per position register. The position register holds one step;
  the convergence experiment sums up to 16 steps from the same history, so it
  also uses two 16-bit record registers to read the summed step: 219 and 172
  qubits at $L=16$. The 33- and 31-qubit counts apply to one step without
  records or quantum AMR.
- Quantum AMR is better than the fixed local grid on all seven data geometries.

## Documents

The December 3, 2026 code audit reproduced every saved covariance-comparison
array exactly from its original source. It corrected classical AMR windows
that could wrap the final position, noise plots that overstated the simulated
model, bootstrap selection of a different best step count in every resample,
and missing open-control gate costs in the device comparison. The main
quantum-AMR covariance errors are unchanged. The regression tests cover these
cases as well as the circuit measurement laws.

The [literature review](docs/LITERATURE_REVIEW.md) maps claims to references.
The [qubit audit](docs/QUBIT_AUDIT.md) and the
[audit of the earlier framework](docs/README_FOR_CLAUDE.md) record what the
earlier, larger MCMC code did and did not show; that code is in the git history.
