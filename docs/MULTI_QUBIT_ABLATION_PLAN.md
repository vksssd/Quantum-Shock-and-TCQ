# Multi-Qubit Ablation & 27-Qubit `FakeKolkataV2` Hardware-Emulation Plan

**Target Implementation:** `src/run_multi_qubit_ablation.py`  
**Per-Task Cache Directory:** `results/simulation\multi_qubit_cache\`  
**Required Outputs:**  
- `results/simulation\multi_qubit_summary.json`  
- `results/simulation\multi_qubit_noiseless_per_seed.csv`  
- `results/simulation\multi_qubit_hardware_per_seed.csv`  
- `results/simulation\multi_qubit_routing_stats.csv`

---

## 1. Measured Host & Backend Constraints

Every runtime, worker-count, and simulation-mode choice in this plan is grounded in direct measurements on this execution host:

- **Host Compute & Memory:** `24` logical CPU threads, `16.82 GB` total RAM, **`~1.85–2.0 GB` available RAM** (critical OOM ceiling).
- **Software Environment:** Python 3.14, PyTorch, `qiskit==2.6.3`, `qiskit-aer==0.18.4`, `qiskit-ibm-runtime` fake providers.
- **Target Hardware Backend (`FakeKolkataV2`):** `27`-qubit IBM heavy-hex Falcon topology (`56` directed coupling edges; native basis gates `['cx', 'id', 'measure', 'reset', 'rz', 'sx', 'x', 'delay']`; median calibration metrics: `CX` error `0.754%`, `SX` error `0.020%`, readout error `0.960%`, $T_1 = 111.5\,\mu\text{s}$, $T_2 = 82.7\,\mu\text{s}$), substantially richer and more realistic than the `5`-qubit linear `FakeManilaV2` used in Appendix B (`CX` median `1.14%`, readout `2.19%`). (`FakeBrisbane` `127`-qubit `ecr`-basis backend is reserved out of scope to keep native gate sets directly comparable to `FakeManilaV2` `rz, sx, x, cx`.)

---

## 2. Qubit Sweep, Circuit Scaling & Fast Memory-Safe Simulator

### 2.1 Circuit Architecture Across $n$
Generalize the `4`-qubit classifier from Sec. 8.1 (`eq:circuit_layer`) cleanly with **no zero-padded feature wires**:
- **Core Qubit Sweep:** $n \in \{4, 6, 8, 10, 12\}$ ($N = 4n \in \{16, 24, 32, 40, 48\}$ trainable parameters).
- **Mandatory Step-1 Timing & RAM Probe ($n \in \{10, 12, 14\}$):** Run a 1-seed (`seed=42`) probe before launching the multi-seed sweep to measure actual peak RSS (must stay `< 1.2 GB`) and wall-clock time. Extend to $n=14$ ($N=56$ angles) as a 1-seed (`seed=42`) scalability probe (or full sweep if probe fits safely in budget).
- **Encoding Layer:** $U_{\mathrm{enc}}(x) = \bigotimes_{q=0}^{n-1} R_y(x_q)$ applied to $|0\rangle^{\otimes n}$, encoding all $n$ strict train-fold `PCA-n` features directly onto wires $0, \dots, n-1$.
- **Variational Layers ($L_{\mathrm{layers}} = 2$):** For $\ell \in \{0, 1\}$, apply $\bigotimes_{q=0}^{n-1} R_z(\theta_{\ell,q,2}) R_y(\theta_{\ell,q,1})$ followed by the circular CNOT ring $0 \to 1 \to \dots \to (n-1) \to 0$.
- **Readout & Optimization:** $s_{\bm\theta}(x) = \langle Z_0 \rangle$, prediction $\hat{y} = \operatorname{sgn}_+(s_{\bm\theta}(x))$, full-batch MSE loss, Adam (`lr = 0.05`, `100` epochs), matched parameter initialization $\theta_0 \sim \operatorname{Unif}[-\pi, \pi)^{4n}$ per `(n, seed)`, and codebook resolution **$K = 8$** ($\mathcal{C}_8$, spacing $\Delta_\theta = \pi/4$).

### 2.2 Measured PyTorch Acceleration & Exact Warm-Start Optimizations
To keep `5`-seed training across $n \in \{4, 6, 8, 10, 12\}$ inside `~12–14 min` and `< 1.0 GB` peak RSS without changing a single mathematical gradient:
1. **Precompute Constant Input State $|\psi_{\mathrm{enc}}(X)\rangle$:** Since $U_{\mathrm{enc}}(X)$ is independent of $\bm\theta$, compute `(B, 2^n)` `complex64` states once per `(dataset, n, seed)` (`11.8 MB` at $n=12, B=360$).
2. **Fused Block-Kronecker Single-Qubit Unitary + Single-Gather CNOT Ring:** Partition wires into left/right halves $n_L = \lfloor n/2 \rfloor$, $n_R = n - n_L$ ($d_L = 2^{n_L}, d_R = 2^{n_R}$). Form $U_L = \bigotimes_{q=0}^{n_L-1} U_{\ell,q}$ and $U_R = \bigotimes_{q=n_L}^{n-1} U_{\ell,q}$ (only $64\times 64$ at $n=12$) and apply $\psi \mapsto U_L \psi U_R^{\mathsf{T}}$ (note: `.t()`, non-conjugate transpose) followed by **one** precomputed `2^n`-element permutation gather `psi[:, ring_perm]` for the entire $n$-CNOT circular ring.
   - *Measured 1-epoch fwd+bwd timing (`B=304`, `torch_threads=4`):* **`4.8 ms`** (`n=8`, `221 MB` RSS), **`9.1 ms`** (`n=10`, `238 MB` RSS), **`46.6 ms`** (`n=12`, `306 MB` RSS), **`265.3 ms`** (`n=14` with `micro_batch=152`, `403 MB` RSS).
   - *Mandatory Cross-Check:* Assert $|\langle Z_0\rangle_{\text{block}} - \langle Z_0\rangle_{\text{Aer}}|$ and $|\gamma_{\text{block}} - \gamma_{\text{Aer}}| < 10^{-5}$ on every `n` before caching!
3. **Exact `Continuous` Adam Warm-Start Checkpointing:** All `11` `T-CQ` schedules have $\lambda_t = 0$ for $t < t_{\mathrm{h}} \in \{40, 60, 80\}$ (`tau in {0.4, 0.6, 0.8}`), and `3` `STE-QAT-11` runs (`lr=0.05, tau in {0.4, 0.6, 0.8}`) likewise match `Continuous` prior to $t_{\mathrm{h}}$. Saving `Continuous` `(theta, optimizer.state_dict())` at `ep in {39, 59, 79}` eliminates `840 / 3,000` (`28%`) redundant epochs with bit-for-bit identical Adam states (`2,160` active epochs per `(ds, n, seed)`).
4. **Micro-Batch Gradient Accumulation for $n \ge 14$ (or if `B * 2^n > 1.6e6`):** Accumulate `sum((zc - yc)**2) / B` across chunks (exact full-batch MSE gradient) so autograd peak RSS stays `< 450 MB` per worker.

---

## 3. High-Dimensional Real Datasets (Strict Train-Fold `PCA-n`)

All three datasets have raw dimensionality $d_{\mathrm{raw}} \ge 30 > 14$, ensuring every qubit wire encodes genuine variance with zero padding. Every split uses stratified `60% / 15% / 25%` partitioning (`seed` then `seed + 10000`) and fits `PCA(n_components=n, svd_solver="full")` plus `MinMax[0, \pi]` **strictly on the training fold** (applying transforms without clipping to val/test):

| Dataset | Raw Dim $d_{\mathrm{raw}}$ | Total Samples | Split (Train / Val / Test) | Preprocessing Pipeline | PCA Cum. Variance (`n=4` $\to$ `n=12` [`n=14`]) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Breast Cancer Wisconsin** | `30` | `569` | `340 / 86 / 143` | `StandardScaler(train)` $\to$ `PCA-n(train)` $\to$ `MinMax[0, \pi](train)` | `79.2%` $\to$ `97.0%` [`98.3%`] |
| **UCI Optical Digits 3-vs-8** | `64` | `357` | `213 / 54 / 90` | `/16.0` $\to$ `PCA-n(train)` $\to$ `MinMax[0, \pi](train)` | `52.2%` $\to$ `81.0%` [`84.4%`] |
| **MNIST 3-vs-6** (`mnist_784`) | `784` | `600` (`300+300`) | `360 / 90 / 150` | `/255.0` $\to$ `PCA-n(train)` $\to$ `MinMax[0, \pi](train)` | `37.4%` $\to$ `59.0%` [`62.1%`] |

- **Matched Seed Set:** Use the first **`5` matched seeds** from `SEEDS`: `[42, 123, 7, 99, 2024]`. (Provides $383$ held-out test evaluations per seed = $1,915$ per method/qubit count, $3\times$ finer MNIST test granularity than the main paper's `50`-sample fold, while keeping total runtime inside ~`20–25 min`.)

---

## 4. 27-Qubit `FakeKolkataV2` Heavy-Hex Hardware Emulation Protocol

### 4.1 Full-Backend Transpilation & Subgraph Isolation (Zero Idle-Qubit Blowup)
1. **Unconstrained 27-Qubit Routing Audit (`multi_qubit_routing_stats.csv`):** For each $n \in \{4, 6, 8, 10, 12[, 14]\}$, transpile the $n$-qubit template onto the full 27-qubit `FakeKolkataV2` (`optimization_level=1`, `seed_transpiler=42`) to record authentic routed circuit depth, `CX` count, SWAP `CX` overhead (`cx - 2*n`), `SX` count, `RZ` count, and touched physical qubits.
   - *Verified `FakeKolkataV2` routing profile (`opt=1`, `seed=42`):*
     - `n=4`: `depth=35`, `cx=17`, `touched=4` (`[22,24,25,26]`)
     - `n=6`: `depth=54`, `cx=37`, `touched=6` (`[21,22,23,24,25,26]`)
     - `n=8`: `depth=53`, `cx=40`, **`touched=12`** (SabreSwap bridges across the heavy-hex 12-cycle)
     - `n=10`: `depth=71`, `cx=63`, **`touched=14`**
     - **`n=12`: `depth=37`, `cx=24`, `touched=12` (0 SWAPs!)** — circular CNOT ring embeds natively onto `FakeKolkataV2`'s 12-qubit heavy-hex plaquette!
     - `n=14`: `depth=72`, `cx=54`, `touched=15`
2. **Mapped Connected $n$-Qubit Physical Subgraph & `NoiseModel` Extraction:**
   - Because unconstrained `n=8` touches `12` physical qubits ($4^{12}$ density matrix = **`268.4 MB` per matrix** vs **`1.05 MB`** at $n=8$!), extract a verified connected $n$-qubit physical subgraph `phys_n` from `FakeKolkataV2` for hardware simulation:
     - `n=4`: `[22, 24, 25, 26]` (`med_cx=0.66%`, `med_ro=0.70%`)
     - `n=6`: `[21, 22, 23, 24, 25, 26]` (`med_cx=0.56%`, `med_ro=0.70%`)
     - `n=8`: `[12, 13, 14, 16, 19, 22, 24, 25]` (`sub_cx=54, depth=66`, `med_cx=0.70%`, `med_ro=0.99%`)
     - `n=10`: `[10, 12, 13, 14, 16, 19, 22, 23, 24, 25]` (`sub_cx=70, depth=82`, `med_cx=0.70%`, `med_ro=0.99%`)
     - `n=12`: `[12, 13, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25]` (`sub_cx=24, depth=37`, `med_cx=0.70%`, `med_ro=0.79%`)
     - `n=14` (probe): `[10, 11, 12, 13, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25]` (`sub_cx=42, depth=59`, `med_cx=0.72%`, `med_ro=0.97%`)
   - Build a matching $n$-qubit `Target` preserving exact `FakeKolkataV2` gate durations/errors on `phys_n`, transpile (`optimization_level=1, seed_transpiler=42`), map `phys_n[i] -> i` (`0..n-1`), and slice `NoiseModel.from_backend(FakeKolkataV2())` (`_local_quantum_errors` for `sx, cx, id, x, reset` + `_local_readout_errors`) onto `0..n-1`. Track `final_index_layout()[0]` for $Z_0$ readout.

### 4.2 Exact Density-Matrix & Shot-Based Aer Execution Tiers
- **Exact Mixed-State Bures Angle $\gamma_{\mathrm{B,loc}}, \gamma_{\mathrm{B,ref}}$ (`n in {4, 6, 8}`):**
  Run `AerSimulator(method="density_matrix", noise_model=sub_nm)` across all `5` seeds $\times$ `3` datasets $\times$ `9` methods (`<= 1.05 MB` per DM, `~0.005–0.04 s/circ`, `~2 min` total). Verify Prop. 1, Thm. 1, and Cor. 1 mixed-state inequalities (`100%` pass expected).
- **Noisy Shot-Based `FakeKolkataV2` Inference (`shots = 1024`, `n in {4, 6, 8, 10, 12}` [+ probe `14`]):**
  - For $n \in \{4, 6, 8, 10\}$, use `AerSimulator(method="density_matrix", noise_model=sub_nm)` to sample `1024` noisy shots directly from the exact mixed diagonal (`~0.005 s/circ` @ `n=8`; `~0.04–0.07 s/circ` @ `n=10` with `max_parallel_experiments=8`, `max_parallel_threads=16`).
  - For $n = 12$ (and probe $n=14$), use `AerSimulator(method="statevector", noise_model=sub_nm, max_parallel_experiments=24, max_parallel_threads=24, fusion_enable=True)` (`~0.26 s/circ` measured on `n=12` for `1024` shots).
  - **Probe-Gated Time-Budget Rule (Target `~20–25 min` total):**
    - Run `all 8` unique deployed parameter vectors (`T-CQ-Relax` shares `T-CQ`'s deployed circuit!) across `5` seeds at $n \in \{4, 6, 8\}$.
    - Using Step 1 probe timings for `n=10` and `n=12`: if full 8-method `5`-seed `1024`-shot evaluation at `n=10, 12` exceeds the `25 min` ceiling (expected for `n=12`, where `8*1915*0.26s = 66 min`), evaluate `1024`-shot `FakeKolkataV2` at `n=10` and `n=12` on the **4 headline deployed endpoints (`Continuous`, `Circular-PTQ`, `STE-QAT-11`, `T-CQ` [`T-CQ-Relax` identical deployed circuit])** across `3` or `5` matched seeds (whichever fits within `~25–28 min` total wall clock!), plus the `1`-seed (`seed=42`) `n=14` probe. Deduplicate identical deployed `theta` vectors per `(ds, n, seed)`.

---

## 5. Methods Compared ($K=8$, Phase-Zero Codebook $\mathcal{C}_8$)

Evaluate all **9 methods** from Appendix B (`table_ext_real_k8.tex`) at $K=8$:
1. **`Continuous`** (unconstrained baseline $\bm\theta_{\mathrm{ref}}$)
2. **`Circular-PTQ`** ($\widehat Q(\bm\theta_{\mathrm{ref}})$ via $d_{S^1}$)
3. **`Euclidean-PTQ`** (unwrapped rounding on $[-\pi,\pi)$)
4. **`STE-QAT`** (1 schedule: `lr=0.05`, $\tau=0.0$)
5. **`STE-QAT-11`** (equal-compute 11-schedule grid `STE_QAT_11_GRID`)
6. **`SinReQ-tau0`** (6-schedule immediate periodic regularization, $\tau=0$)
7. **`Bhattacharjee-StochQAT`** (annealed circular-Boltzmann stochastic STE-QAT)
8. **`T-CQ`** (11-schedule delayed periodic hardening `TCQ_GRID`)
9. **`T-CQ-Relax`** (Lemma 1 fixed-target circular relaxation $S=3, \alpha=0.5$; identical deployed circuit to `T-CQ`)

---

## 6. Memory Safety Rules & Caching Protocol

Under `~1.85–2.0 GB` available RAM, `run_multi_qubit_ablation.py` MUST enforce:
1. **BLAS Thread Cap Before Imports:** Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` at the top of the script to prevent Windows DLL commit-memory blowup (`0xC0000005`).
2. **Worker Cap by Qubit Count:**
   - $n \in \{4, 6, 8\}$: `max_workers <= 4`, `torch_threads = 2` (peak total RSS `< 0.9 GB`).
   - $n \in \{10, 12\}$: **`max_workers <= 2` or `3`**, `torch_threads = 4` (peak total RSS `<= 0.95 GB`, leaving `>= 0.9 GB` headroom).
   - $n = 14$ probe: **`max_workers = 1`**, `torch_threads = 8`, `micro_batch <= 152` (peak RSS `~0.41 GB`).
   - Run Aer shot evaluation in the main process (or sequentially across cached results) with `Aer` OpenMP threads freed (`max_parallel_threads=24`), while PyTorch workers are shut down so PyTorch and Aer never compete for RAM simultaneously!
3. **Explicit Memory Reclamation & Batching:** Call `del` on intermediate statevectors/DMs and run `gc.collect()` after every `(n, seed)` task; run `AerSimulator(method="statevector")` cross-checks in chunks of `<= 32` circuits and discard raw statevectors immediately after computing `z0` and pairwise $d_{\mathrm{FS}}$.
4. **Atomic Per-`(n, seed)` Disk Caching:** Write `results/multi_qubit_cache/nq_{n}_seed_{seed}.json` atomically after each `(n, seed)` completes so re-runs skip finished tasks without loss.

---

## 7. Statistical Protocol & Testable Hypotheses

### 7.1 Statistical Reporting
- Aggregate mean $\pm$ sample SD (`ddof=1`) across matched seeds for every `(n, dataset, method)`.
- Compute paired within-seed differences (`T-CQ` minus baseline) with two-sided 95% paired $t$-intervals ($df = n_{\mathrm{seeds}} - 1$; $t_{0.975, 4} = 2.776$ for 5 seeds) and Win/Tie/Loss (`W/T/L`) counts for test accuracy, $\gamma_{\mathrm{map}}$, $\gamma_{\mathrm{ref}}$, $\gamma_{\mathrm{B,loc}}$, and noisy shot accuracy.
- Verify `100%` of pure-state (Prop. 1, Thm. 1, Cor. 1, Minkowski) and mixed-state (`n in {4,6,8}` Prop. 1, Thm. 1, Cor. 1) inequalities, plus PyTorch-vs-Aer statevector agreement (`< 10^{-5}`).

### 7.2 Primary Scientific Hypotheses
- **H1 (Local Shock Scaling vs. Prop. 2 Saturation):** While Proposition 2's worst-case bound saturates at $\pi^2/4 \approx 2.467$ for all $n \ge 4$ at $K=8$, `T-CQ` will sustain $5\times$–$20\times$ lower $\gamma_{\mathrm{map}}(n)$ than `Circular-PTQ` and `STE-QAT-11` across all $n \in \{4, 6, 8, 10, 12\}$ without saturating toward $\pi^2/4$.
- **H2 (Unwrapped Chart-Cut Divergence with Dimension):** `Euclidean-PTQ`'s $\gamma_{\mathrm{map}}(n)$ and accuracy degradation will stay consistently worse than `Circular-PTQ` and `T-CQ` as parameter count $N = 4n$ scales from $16$ to $48$.
- **H3 (PCA Representation Gain vs. Landscape Optimization Drift):** Increasing $n$ from `4` to `10–12` raises cumulative explained variance (`UCI Digits`: `52.2% -> 81.0%`; `MNIST`: `37.4% -> 59.0%`), testing whether `Continuous` and `T-CQ` accuracy improves with richer quantum feature representation or plateaus due to two-layer optimizer drift $\gamma_{\mathrm{drift}}(n)$.
- **H4 (Non-Monotone Heavy-Hex Routing Overhead):** On 27-qubit `FakeKolkataV2`, noisy-vs-noiseless accuracy drop $\Delta\mathrm{Acc}(n)$ will track routed physical `CX` depth rather than monotonically following $n$—peaking at high-SWAP topologies ($n=8, 10$) and improving/stabilizing at the native 12-cycle embedding ($n=12$, `24` CX, `0` SWAPs).
- **H5 (Hardware Mixed-State Stability):** Across $n \in \{4, 6, 8\}$, `T-CQ` will preserve an order-of-magnitude reduction in `FakeKolkataV2` Bures shock $\gamma_{\mathrm{B,loc}}(n)$ relative to `Circular-PTQ` and `STE-QAT-11`, and maintain competitive or higher noisy shot accuracy under realistic 27-qubit heavy-hex decoherence.
