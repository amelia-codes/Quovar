# Method figures

One folder per covariance method, each holding the same four kinds of drawing; a `quantum_amr/`
folder with the pseudocode and flowchart of the grid both proposed methods use; a `classical_amr/`
folder with the paper's drawings of classical AMR; and `readout_comparison.tex`, the paper's table of
the readouts it compares against:

| File | Contents |
| --- | --- |
| `pseudocode.tex` | The method as an `algorithmic` listing (for a `figure*`; quantum AMR's fits a `figure`) |
| `algorithm_flowchart.tex` | A conceptual flowchart in plain language: what goes in, what each stage does (in the colours of the circuit's stages), what runs on the quantum computer, and what comes out; about square, for a `figure` |
| `main_circuit.tex` | The circuit the method runs, at the level of its stages (for a `figure*`) |
| `subcircuits/NN_*.tex` | The stages drawn gate by gate (for a `figure`) |
| `registers.tex` | A table of the method's qubit registers: what each holds and its width as a formula in $d$, $N$, $n_P$ (and $n_\phi$), with the total; for the readouts, grouped by circuit, with the widest (for a `table`) |

| Folder | Method | Subcircuits |
| --- | --- | --- |
| `pair_sum/` | Pair sum, with a fixed grid or quantum AMR | Initialization, history preparation, pair coins, pair shift, isotropic shift, readout, controlled increment, quantum AMR counter, quantum AMR shift |
| `single_pair/` | Single random pair, with the coin sum's grids | Pair selection, selected-pair shift |
| `swap_test/` | SWAP test | State preparation, variance circuit, uniform superposition, value rotation |
| `hadamard_test/` | Hadamard test | Amplitude encoding |
| `amplitude_estimation/` | Amplitude estimation | Grover operator |
| `covariance_preparation/` | Covariance matrix preparation + readout | Trace circuit |
| `quantum_amr/` | Quantum AMR, for both proposed methods (pseudocode and flowchart only) | None; the circuits are `pair_sum/` subcircuits 08 and 09 |
| `classical_amr/` | Classical AMR's window update (`pseudocode.tex`, for a `figure*`) and its grid moving between runs, without and with the samples (`grid_update.tex`, `grid_update_samples.tex`) | None |

`readout_comparison.tex` is only a `tabular`, for a `table*`: it needs no packages and has no
rendered PDF. Neither have the `registers.tex` tables, which fit a single column (and stretch to a
`table*`); their rules are booktabs' when the document loads `booktabs` and `\hline` otherwise,
and their rows use `\qvRegister`, `\qvGroup` and `\qvTotal` from `style.tex`. The register
formulas match the circuits in `walk.py` and `circuit_costs.py`.

The two proposed methods' main circuits mark **optional quantum AMR** with a dashed box:
the counter $g$, computed by $U_{\mathrm{count}}$ after the history coins are flipped,
selects each branch's refined grid for the history and pair shifts. On a fixed grid,
omit the counter register and counting gate and use the base-grid displacements.

### Classical AMR (off by default)

The drawings show only the fixed grid and quantum AMR unless the document defines
`\qvClassicalAMR`:

```tex
\newcommand\qvClassicalAMR{}   % in the preamble: also draw classical AMR
```

With it, the coin sum's pseudocode adds the classical AMR window, and the quantum AMR flowchart a
dashed, optional window update between runs. The two main circuits and the readout subcircuit add classical AMR as an
optional stage after the readout, in a dashed box marked in italics (the `qv optional` style in
`style.tex`, with `\gategroup`). Classical AMR together with quantum AMR is hybrid AMR. The rendered
fallback PDFs follow `circuit_diagrams.py --classical-amr` (or `generate_paper_figures.py
--classical-amr`), which re-renders them all whenever the setting changes.

Several methods share building blocks, drawn once where they first appear. The pair-product
circuit, a uniform superposition over ordered pairs of history samples and an ancilla rotation
(drawn in `swap_test/`), measures the variances for SWAP and Hadamard and the trace for
covariance preparation, and is the state preparation $A$ in amplitude estimation. Amplitude
encoding is drawn in `hadamard_test/`. The single random pair uses the coin sum's initialization,
history preparation, isotropic shift and grids.

## Using a figure in the paper

Each file is only the drawing: the `quantikz`, `tikzpicture` or `algorithmic`, with no float,
caption or label. Put it in your own float:

```tex
\begin{figure*}
  \centering
  \input{figures/methods/pair_sum/main_circuit}
  \caption{...}
  \label{fig:pair-sum-circuit}
\end{figure*}
```

The top of each file says which float it is sized for and suggests a caption and label. A drawing
wider than its float shrinks to the line width, and one taller than 80% of the text height shrinks
to that, so it also fits in a `minipage` beside another one. A file adds no spaces around its
drawing, so it can also go straight into `\subfigure` or an `\hbox`.

`\usepackage` only works in the preamble, so a file cannot load its own packages. Instead each
file needs only `graphicx` and loads the shared `style.tex` itself (TikZ libraries, colours and
shapes). It is drawn natively when its packages are loaded, and otherwise includes its own
pre-rendered `rendered/<name>.pdf`, which looks the same:

| Figure | Drawn natively with |
| --- | --- |
| Circuits | `quantikz` |
| Flowcharts | `tikz` and `amsmath` |
| Pseudocode | `algpseudocode` and `amsmath` |

So upload the whole `figures/methods/` folder, `rendered/` folders included. Everything
`style.tex` defines is local to the float it is first loaded in and is loaded again in the next
one, so the files work in any order and inside any group. It loads its TikZ libraries with
`\qvUseTikzLibrary`, which a drawing can also use for one that only it needs (the grid drawings load
`bending` this way): a library loaded in the preamble reaches every figure.

## Building

`python3.12 circuit_diagrams.py`, which `generate_paper_figures.py` also runs, compiles every file
into its `rendered/` PDF. It then `\input`s each of them into its float in a two-column revtex
test paper twice: once with the packages above and once with `graphicx` alone. Any LaTeX error,
overfull line or clashing label stops the build. The `.tex` files are kept in git; the `rendered/` PDFs are not.

## Notation

The paper's notation, with a few symbols of its own for the circuits:

| Symbol | Meaning |
| --- | --- |
| $\boldsymbol\xi^{(1)},\dots,\boldsymbol\xi^{(N)}$, $X_N$ | The history samples ($N=3$), in grid units, and their matrix |
| $\boldsymbol\xi^{(0)}$ | The start, before the history |
| $d$ | Coordinates ($d=2$); $k,l$ index them |
| $\widehat{\boldsymbol\mu}_N$, $\widehat\Sigma_N$ | The history's sample mean and covariance |
| $\widetilde\Sigma$, $\tilde\tau$, $\widetilde\rho$ | A readout's finite-shot estimates of $\widehat\Sigma_N$, its trace, and $\widehat\Sigma_N/\operatorname{tr}\widehat\Sigma_N$ |
| $\gamma^2=2.38^2/d$ | The step covariance's scale |
| $R_{ab}=u_{ab}(1-2s_{ab})$ | The lazy pair sign, from the move bit $u_{ab}$ (1 with probability $q=\gamma^2/[N(N-1)]$) and sign bit $s_{ab}$ |
| $\nu$, $e_k$ | The isotropic step's variance (0.1 grid cells) and its $\pm1$ coins |
| $(A,B)$, $R=1-2s$, $\tilde{\mathbf v}_\ell$, $f$ | The single random pair's uniformly chosen pair, Rademacher sign, modes scaled by $\gamma/\sqrt2$ and rounded, and flag |
| $\mathbf v_\ell$, $c_{i,\ell}$ | The preparatory displacement modes and the history coins: $\boldsymbol\xi^{(i)}=\boldsymbol\xi^{(i-1)}+\sum_\ell c_{i,\ell}\mathbf v_\ell$ |
| $n$, $g$ | Bits per coordinate ($n=8$; with quantum AMR the position registers have $n+1$), and the quantum AMR counter. The paper and the register tables call $n$ $n_P$, the qubits per parameter |
| $W_r=(\bar{\boldsymbol x}_r,V_r,\boldsymbol\delta_r)$ | Classical AMR round $r$'s window: centre, axes and spacings |
| $B$ | A readout's shot budget, split evenly over its circuits |
| $v_{ij}$, $[\mathrm{lo},\mathrm{hi}]$ | Pair products, such as $(\boldsymbol\xi^{(i)}-\boldsymbol\xi^{(j)})_k(\boldsymbol\xi^{(i)}-\boldsymbol\xi^{(j)})_l/2$, and their range |
| $n_\phi$, $M=2^{n_\phi}$ | Amplitude estimation's phase qubits and phase states |
