# Active vs. Task-Inactive Parameter Subspace Analysis

In the two-layer ring-CNOT ansatz ($V_\ell = \bigotimes_{q=0}^{n-1} R_z(\theta_{\ell,q,2})R_y(\theta_{\ell,q,1})$ followed by the sequential CNOT ring $0 \to 1 \to \dots \to (n-1) \to 0$ and single-qubit $Z_0$ readout), backward Pauli conjugation gives:

$$U_{\mathrm{CNOT}}^\dagger Z_0 U_{\mathrm{CNOT}} = \bigotimes_{q=1}^{n-1} Z_q.$$

All $n$ final-layer $R_z$ rotations ($25\%$ of the $4n$ parameters) commute with $U_{\mathrm{CNOT}}^\dagger Z_0 U_{\mathrm{CNOT}}$, carry zero ideal gradient, and leave $\langle Z_0\rangle$ invariant even though they affect the full $n$-qubit state.

## Heron r2 Checkpoints (`results/ibm_fez_heron_r2/checkpoints/full_v2`, 14 cells x 9 methods = 126 evals)

Leaving the $n$ final-layer $R_z$ angles unquantized (or setting them to $0$) changes $\langle Z_0\rangle$ by at most $2.086 \times 10^{-6}$ (unquantized) and $1.907 \times 10^{-6}$ (zeroed) across all 126 evaluations ($\chi \le 16$ MPO-MPS, `complex64`).

| Method | Mean Full $\gamma_{\mathrm{loc}}$ ($4n$) | Mean Active $\gamma_{\mathrm{loc}}^{\mathrm{act}}$ ($3n$) | Ratio |
| :--- | :---: | :---: | :---: |
| `Circular-PTQ` | `0.473139` | `0.312513` | `0.6605` |
| `Euclidean-PTQ` | `0.690709` | `0.544274` | `0.7880` |
| `Prior-CKM-PTQ` | `0.594295` | `0.451128` | `0.7591` |
| `STE-QAT-11` | `0.496160` | `0.345260` | `0.6959` |
| `Bhattacharjee-StochQAT` | `0.659162` | `0.477595` | `0.7245` |
| `NI-QAT` | `0.527445` | `0.337390` | `0.6397` |
| `SinReQ-tau0` | `0.085543` | `0.083595` | `0.9772` |
| `T-CQ` | `0.046172` | `0.033928` | `0.7348` |
| `T-CQ-Relax` | `0.000764` | `0.000546` | `0.7139` |

On the $3n$ task-active subspace alone, `T-CQ` remains `9.21x` lower than `Circular-PTQ` and `10.18x` lower than `STE-QAT-11`.

## Four-Qubit 10-Seed Statevector Suite ($K=8$, 180 runs)

Maximum observable change when leaving the 4 final-layer $R_z$ angles unquantized: $4.768 \times 10^{-7}$.

| Dataset | Method | Full $\gamma_{\mathrm{loc}}$ (16 angles) | Active $\gamma_{\mathrm{loc}}^{\mathrm{act}}$ (12 angles) | Ratio |
| :--- | :--- | :---: | :---: | :---: |
| `two_moons` | `Circular-PTQ` | `0.114924 +/- 0.069759` | `0.078816 +/- 0.039971` | `0.6858` |
| `two_moons` | `STE-QAT` | `0.176393 +/- 0.052041` | `0.130468 +/- 0.026150` | `0.7396` |
| `two_moons` | `STE-QAT-11` | `0.173807 +/- 0.065955` | `0.125256 +/- 0.058039` | `0.7207` |
| `two_moons` | `SinReQ-tau0` | `0.036389 +/- 0.043752` | `0.034996 +/- 0.040155` | `0.9617` |
| `two_moons` | `T-CQ` | `0.011265 +/- 0.026027` | `0.011531 +/- 0.027001` | `1.0236` |
| `two_moons` | `T-CQ-Relax` | `0.000183 +/- 0.000427` | `0.000186 +/- 0.000441` | `1.0208` |
| `iris` | `Circular-PTQ` | `0.141271 +/- 0.056543` | `0.098976 +/- 0.052782` | `0.7006` |
| `iris` | `STE-QAT` | `0.216654 +/- 0.022730` | `0.181682 +/- 0.025491` | `0.8386` |
| `iris` | `STE-QAT-11` | `0.179310 +/- 0.052956` | `0.149597 +/- 0.044214` | `0.8343` |
| `iris` | `SinReQ-tau0` | `0.031749 +/- 0.032403` | `0.031709 +/- 0.032318` | `0.9987` |
| `iris` | `T-CQ` | `0.006038 +/- 0.003981` | `0.005900 +/- 0.004016` | `0.9770` |
| `iris` | `T-CQ-Relax` | `0.000095 +/- 0.000062` | `0.000092 +/- 0.000063` | `0.9755` |
| `mnist_3_6` | `Circular-PTQ` | `0.153708 +/- 0.025619` | `0.092444 +/- 0.028494` | `0.6014` |
| `mnist_3_6` | `STE-QAT` | `0.186658 +/- 0.043712` | `0.159811 +/- 0.028463` | `0.8562` |
| `mnist_3_6` | `STE-QAT-11` | `0.139004 +/- 0.056112` | `0.092798 +/- 0.039356` | `0.6676` |
| `mnist_3_6` | `SinReQ-tau0` | `0.028912 +/- 0.042508` | `0.028493 +/- 0.041751` | `0.9855` |
| `mnist_3_6` | `T-CQ` | `0.002405 +/- 0.001982` | `0.002385 +/- 0.001985` | `0.9917` |
| `mnist_3_6` | `T-CQ-Relax` | `0.000038 +/- 0.000031` | `0.000038 +/- 0.000031` | `0.9882` |

`T-CQ` remains `6.83x`, `16.78x`, and `38.77x` lower than `Circular-PTQ` (`10.86x`, `25.36x`, and `38.91x` lower than `STE-QAT-11`) on the 12 task-active parameters alone.
