"""Independent checks of the block-noise sampler and noise-comparison statistics."""

import unittest
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix
from qiskit_aer.noise import depolarizing_error

import device_benchmark
import noisy_convergence
from walk import sample_circuit


class NoiseTests(unittest.TestCase):
    def test_block_noise_matches_density_matrix(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.ry(.7, 1)
        qc.ccx(0, 1, 2)
        qc.cx(1, 2, ctrl_state=0)
        failures = np.array([.05, .1, .2, .15])
        exact = DensityMatrix.from_label("000")
        for instruction, probability in zip(qc.data, failures):
            qubits = [qc.find_bit(q).index for q in instruction.qubits]
            exact = exact.evolve(instruction.operation, qubits)
            channel = depolarizing_error(probability, len(qubits)).to_quantumchannel()
            exact = exact.evolve(channel, qubits)
        bits = sample_circuit(qc, 100_000, 12, failures)
        values = (bits * (1 << np.arange(3))[:, None]).sum(axis=0)
        observed = np.bincount(values, minlength=8) / len(values)
        self.assertLess(np.abs(observed - exact.probabilities()).sum(), .015)

    def test_coarse_model_charges_open_control_gates(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1, ctrl_state=0)
        name = "Quantinuum Helios"
        r1, r2, _ = device_benchmark.ERROR_RATES[name]
        expected = 1 - (1 - 2 * r1) ** 2 * (1 - 4 * r2 / 3)
        with patch.object(device_benchmark, "sample_circuit", return_value=np.zeros((2, 8), bool)) as sample:
            device_benchmark.run_coarse(qc, [0, 1], name, 8, 42)
            self.assertAlmostEqual(sample.call_args.args[3][0], expected)

    def test_best_distance_uses_one_step_count_per_noise_level(self):
        # Both step counts have mean 0.5. Choosing anew per bootstrap would report 0.1.
        distances = np.ones((len(noisy_convergence.NOISE), len(noisy_convergence.STEPS), 2))
        distances[:, 0] = [.1, .9]
        distances[:, 1] = [.9, .1]
        fig, ax = plt.subplots()
        try:
            noisy_convergence.plot_best_distance(ax, {key: distances for key in noisy_convergence.WALKS})
            np.testing.assert_allclose(ax.lines[0].get_ydata(), 1.)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
