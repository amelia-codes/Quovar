# Recompute the main experiments, then draw their figures, diagrams and tables into figures/.
# Additional studies (random_pairs, walk_distributions, quantum_amr_settings and device_benchmark)
# run separately; see README.md.
#
#   python3.12 generate_paper_figures.py              # recompute (about 15 minutes) and plot
#   python3.12 generate_paper_figures.py --plot-only  # redraw from the saved data/

import sys

import amr
import circuit_costs
import circuit_diagrams
import clt_convergence
import covariance_methods
import noisy_convergence


if __name__ == "__main__":
    for experiment in (covariance_methods, clt_convergence, noisy_convergence, amr):
        if "--plot-only" not in sys.argv:
            experiment.run()
        experiment.plot()

    circuit_costs.write_table()
    circuit_diagrams.plot()
