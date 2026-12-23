# IBM Heron r2 QPU Scalability & Ablation Execution Plan

**Target Hardware:** IBM Heron r2 (`156` qubits; e.g., `ibm_fez`, `ibm_marrakesh`, `ibm_kingston`; native basis `['cz', 'sx', 'rz', 'x', 'measure']`)  
**Dry-Run Verification Twins:** `FakeFez`, `FakeMarrakesh` (`qiskit_ibm_runtime.fake_provider`, `0.52.1`)  
**Runner Script:** [`run_heron_r2_qpu.py`](file:///C:/Users/ECE/Documents/qam/qiskit_verification/run_heron_r2_qpu.py)  
**Target Account Tier:** IBM Quantum Free Open Plan (**`10` QPU minutes = `600` QPU seconds / month**, standalone `SamplerV2` batch jobs; no `Session` required)

---

## 1. Verified Heron r2 (`FakeFez` / `FakeMarrakesh`) Topology & Routing Profile

Direct transpilation checks (`optimization_level=3, seed_transpiler=42`) on 156-qubit Heron r2 (`FakeFez` median `cz` error `0.3903%`, readout `0.7568%`; `FakeMarrakesh` median `cz` error `0.3295%`, readout `0.9521%`) expose **three native zero-SWAP heavy-hex cycles** (`n = 12, 20, 24`) contrasting sharply against SWAP-heavy widths (`n = 8, 10, 16, 30`):

| Logical Qubits $n$ | Trainable Angles $N=4n$ | Classical Training Engine | Heron r2 Depth (`opt=3`) | Routed `cz` Gates | `sx` Gates | Topology Regime on 156q Heron r2 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`4`** | `16` | Exact Statevector / MPO-MPS | `54` | `22` | `54` | Baseline 4-qubit anchor |
| **`8`** | `32` | Exact Statevector / MPO-MPS | `102` | `40` | `95` | SWAP-routed (low-medium overhead) |
| **`10`** | `40` | Exact Statevector / MPO-MPS | `134` | `55` | `127` | SWAP-routed (medium overhead) |
| **`12`** | `48` | Exact Statevector / MPO-MPS | **`80`** | **`24`** | `73` | **Native 12-qubit cycle (0 SWAPs)** |
| **`16`** | `64` | Exact SVD-free MPO-MPS ($\chi=16$) | `241` | `107` | `232` | **SWAP-heavy bottleneck** |
| **`20`** | `80` | Exact SVD-free MPO-MPS ($\chi=16$) | **`128`** | **`40`** | `121` | **Native 20-qubit cycle (0 SWAPs)** |
| **`24`** | `96` | Exact SVD-free MPO-MPS ($\chi=16$) | **`152`** | **`48`** | `145` | **Native 24-qubit cycle (0 SWAPs)** |
| **`30`** | `120` | Exact SVD-free MPO-MPS ($\chi=16$) | `474` | `218` | `483` | **Stress-test ceiling (full Breast Cancer 30 raw features)** |

---

## 2. Classical Pre-Training Strategy (0 QPU Seconds Used)

1. **Zero QPU Training:** Never consume Open Plan QPU minutes for gradient loops. All training (`Continuous`, `Circular-PTQ`, `Euclidean-PTQ`, `STE-QAT-11`, `SinReQ-tau0`, `T-CQ`, `T-CQ-Relax`) executes locally before QPU submission.
2. **Exact SVD-Free MPO-MPS Engine for $n \in \{4 \dots 30\}$:**
   - Because each circular CNOT ring $0 \to 1 \to \dots \to (n-1) \to 0$ is an exact bond-dimension-4 Matrix Product Operator (carrying the forward CNOT bit $c$ and wrap-around parity bit $w$), the $L_{\mathrm{layers}}=2$ variational circuit forms an **exact Matrix Product State of bond dimension $\chi \le 16$** for *any* $n$, with zero SVD truncation and exact PyTorch autograd (`max |z_MPS - z_Statevector| <= 1.86e-7` verified at $n=4, 8, 12$, and `1.1s` per batch at $n=30$).
   - Exact pure-state Fubini-Study overlaps $\langle\psi(x;\bm\theta)|\psi(x;\bm\phi)\rangle$ are likewise computed via exact `O(n \chi^3)` MPS inner-product contraction so noiseless $\gamma_{\mathrm{map}}$ and $\gamma_{\mathrm{ref}}$ are known across all $n \in \{4 \dots 30\}$ prior to hardware runs.
   - *(Note on $n=16..30$ optimization: mini-batch or full-batch Adam over `100` epochs uses warm-starts from `Continuous` at $t_{\mathrm{h}} \in \{40, 60, 80\}$.)*

---

## 3. Realistic Datasets & Feature Mapping

| Dataset | Raw Features | Split (`60/15/25`) | Feature Encoding Across Qubits |
| :--- | :---: | :---: | :--- |
| **Breast Cancer Wisconsin** | `30` | `340 / 86 / 143` | Strict train-fold `StandardScaler` $\to$ `PCA-n` for $n \le 24$; **all `30` standardized raw features directly (0 PCA compression!) at $n=30$** $\to$ `MinMax[0, \pi]` |
| **UCI Optical Digits 3-vs-8** | `64` | `213 / 54 / 90` | `/16.0` $\to$ strict train-fold `PCA-n` (`n <= 24`) $\to$ `MinMax[0, \pi]` |
| **MNIST 3-vs-6** (`mnist_784`) | `784` | `360 / 90 / 150` | `/255.0` $\to$ strict train-fold `PCA-n` (`n <= 24`) $\to$ `MinMax[0, \pi]` |

---

## 4. QPU Experimental Matrix & Open-Plan Budget (`<= 360 s` / `600 s`)

Every circuit runs via `qiskit_ibm_runtime.SamplerV2` (`1,024` shots/circuit, grouped into ~200-circuit ISA PUB batches). At ~`0.32 s` total QPU+compilation wall time per `1,024`-shot circuit on Heron r2, the entire 3-stage campaign consumes **`~312 QPU seconds` (`~5.2` minutes)**, leaving a **`~4.8` minute reserve** on the monthly 10-minute Open Plan quota.

### Stage 1: Multi-Qubit Scalability Sweep (`K = 8`, Core Comparison)
- **Qubits:** $n \in \{4, 8, 12, 16, 20, 24\}$ on **MNIST 3-vs-6** (`15` stratified test samples, `seed=42`, plus `T-CQ (raw)` on `n \in \{8, 12, 20\}` for empirical hardware shock) + $n \in \{4, 12, 20, 30\}$ on **Breast Cancer** (`15` stratified test samples, `seed=42`; note `n=30` uses all 30 raw features with zero PCA).
- **Deployed Checkpoints (`4`):** `Continuous`, `Circular-PTQ`, `STE-QAT-11`, `T-CQ` (note `T-CQ-Relax` deploys the exact same quantized circuit as `T-CQ`).
- **Stage 1 Circuit Count:** `360 + 45` (MNIST) + `240` (Breast Cancer) = **`645` circuits**.

### Stage 2: Hardware Resolution & Method Ablation (`n=12` Native Cycle vs. `n=16` SWAP-Heavy)
- **Dataset:** **UCI Optical Digits 3-vs-8** (`15` stratified test samples, `seed=42`).
- **Ablation Factors:**
  - **Codebook Resolution $K \in \{4, 8, 16\}$** at native `n=12` (`24` CZ): `Circular-PTQ`, `Euclidean-PTQ`, `STE-QAT-11`, `SinReQ-tau0`, `T-CQ` (`3 * 5 * 15 = 225` deployed circuits).
  - **Raw vs. Deployed Local Hardware Shock** at `n=12` and `n=16` (`K=8`, `15` samples × `T-CQ` + `STE-QAT-11` raw = `60` circuits, plus `30` paired deployed circuits at `n=16` since `n=12` deployed circuits are already in the `K`-ablation above) = **`90` shock-pair circuits**.
- **Stage 2 Circuit Count:** **`315` circuits**.

### Stage 3: Pre-Circuit `T-CQ` + Post-Circuit Readout Mitigation (`2x2` Confusion Matrix)
- For each unique transpiled readout physical qubit `phys_q0` across $n \in \{4, 8, 12, 16, 20, 24, 30\}$, append `2` single-qubit calibration circuits (`|0>` and `|1>` state preparation + measurement on `phys_q0`, `1,024` shots) = **`<= 14` circuits (`< 5 s` QPU time)**.
- Invert the $2\times 2$ readout confusion matrix $M_{\mathrm{ro}}$ on every measured $\langle Z_0\rangle_{\mathrm{QPU}}$ to report **both Raw QPU and Readout-Mitigated QPU** accuracy, flip rate, and observable MAE in `heron_r2_results/heron_r2_summary.csv`.

**Total Budget:** `645 + 315 + <=14 = <=974` ISA circuits × `1,024` shots (`~312 s` QPU time, safely below the `600 s` monthly Open Plan limit). *(A `--budget-mode compact` flag also provides a smaller quick-run sweep.)*

---

## 5. Step-by-Step Execution Commands (Once You Have the API Key)

```powershell
# 0. Activate environment
cd .
..\.venv\Scripts\Activate.ps1

# 1. Pre-train & cache all classical checkpoints + MPO-MPS noiseless metrics (0 QPU seconds)
python -u run_heron_r2_qpu.py --prepare-checkpoints --budget-mode full

# 2. Dry-run transpilation, QPU-time check, and FakeFez noisy MPS check (0 QPU seconds)
python -u run_heron_r2_qpu.py --dry-run --backend FakeFez --budget-mode full

# 3. Set your IBM Quantum API token (never hardcode in scripts or git)
$env:IBM_QUANTUM_TOKEN = "<YOUR_IBM_QUANTUM_API_KEY>"
# Optional if using a specific IBM Cloud CRN instance:
# $env:IBM_QUANTUM_INSTANCE = "<YOUR_CRN_OR_CHANNEL>"

# 4. Submit live Heron r2 QPU jobs (batches of <=200 circuits, saves job_ids immediately to live_jobs.json)
python -u run_heron_r2_qpu.py --live --backend ibm_fez --budget-mode full

# 5. Retrieve completed job results, apply 2x2 readout mitigation, and export CSV/JSON summaries
python -u run_heron_r2_qpu.py --collect
```

---

## 6. Hypotheses & Metrics Collected for the Paper
1. **Scalability of Accuracy & Flip Rate ($n = 4 \to 30$):** Compare `T-CQ`, `STE-QAT-11`, `Circular-PTQ`, and `Continuous` on raw and readout-mitigated QPU accuracy vs. noiseless expectations.
2. **Native Heavy-Hex Cycle vs. SWAP-Heavy Drops on Real Heron r2:** Verify whether physical QPU observable MAE $|\langle Z_0\rangle_{\mathrm{QPU}} - \langle Z_0\rangle_{\mathrm{ideal}}|$ peaks sharply at SWAP-heavy $n=16$ (`107` CZ) and $n=30$ (`218` CZ) while dropping at native cycles $n=12$ (`24` CZ), $n=20$ (`40` CZ), and $n=24$ (`48` CZ).
3. **Coarse-Grid $K=4$ Collapse & Empirical Hardware Shock:** Confirm `Euclidean-PTQ` collapse at $K=4$ on real `n=12` hardware and verify `T-CQ`'s lower hardware local observable shock $|\langle Z_0\rangle_{\mathrm{QPU}}^{\mathrm{raw}} - \langle Z_0\rangle_{\mathrm{QPU}}^{\mathrm{dep}}|$ relative to `Circular-PTQ` and `STE-QAT-11`.
4. **Pre-Circuit Quantization + Post-Circuit Readout Mitigation:** Quantify additive error reduction from combining `T-CQ` with $2\times 2$ confusion-matrix readout mitigation (validating Section 2.2).
