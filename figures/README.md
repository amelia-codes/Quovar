# Figures

PDFs and result tables are generated and not kept in git. The guide and `methods/` sources are
tracked. AMR comparisons and refinement plots are grouped in `amr/`. Every figure shows quantum AMR
(9-bit position registers, refined so that the step's final position always fits) unless it says
otherwise.

```bash
python3.12 generate_paper_figures.py              # recompute the main experiments, then draw
python3.12 generate_paper_figures.py --plot-only  # redraw from data/
```

| File | Shows | Made by |
| --- | --- | --- |
| `covariance_method_errors.tex` | Every method's covariance error with quantum AMR, as a table | `covariance_methods.py` |
| `amr/covariance_methods_amr.pdf` | Every method on the fixed local grid and with quantum AMR | `covariance_methods.py` |
| `step_generation.pdf` | The readouts' error against their shot budget, with both proposed steps for reference | `covariance_methods.py` |
| `clt_convergence.pdf` | Repeated steps of both proposed methods converging to a Gaussian | `clt_convergence.py` |
| `noisy_convergence.pdf` | Convergence under approximate instruction-block noise, with failure probabilities set by native-gate counts | `noisy_convergence.py` |
| `amr/amr_covariance_error.pdf` | Both proposed steps on the seven data geometries | `amr.py` |
| `amr/amr_data_geometries.pdf` | The seven data geometries: positions measured from the coin-sum circuit on quantum AMR's nested grids (drawn with TikZ, every grid's lines every 64 cells) | `amr.py` |
| `amr/quantum_amr_settings.pdf` | Register width, uniform versus branch-dependent refinement, and refinement ratio | `quantum_amr_settings.py` (additional study) |
| `method_costs.tex` | Logical qubits of every method | `circuit_costs.py` |
| `methods/` | Pseudocode, flowcharts and circuits of every method, classical AMR's drawings and the readout comparison table (LaTeX, kept in git) | Hand-written; `circuit_diagrams.py` renders and tests them |

With `--classical-amr`, the figures, tables and drawings add classical and hybrid AMR.
The general pair-sum and single-pair circuits mark quantum AMR with a dashed optional box.
