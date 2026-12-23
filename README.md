# Quantum Shock and Train-Time Constrained Quantization

Code, simulation outputs, hardware emulation logs, saved checkpoints, IBM Heron r2 (`ibm_fez`) execution data, and LaTeX manuscript sources for:

> **Quantum Shock and Train-Time Constrained Quantization: A Geometric Study of Finite-Resolution Variational Quantum Circuits**  
> Vinayak Kumar Singh, Jyotsna Rani, and Ganesh Prasad  
> Department of Electronics and Communication Engineering, NIT Silchar; Department of Electronics and Electrical Engineering, IIT Guwahati

## Layout

- `src/` - Experiment, emulation, hardware submission, and plotting scripts matching Appendix A.4 of the paper.
- `tests/` - Numerical consistency tests (`test_reproducibility.py`).
- `data_cache/` - Balanced MNIST 3-vs-6 cache (`mnist_784_3_6.npz`).
- `results/simulation/` - Four-qubit, extended real-dataset, finite-shot, `FakeManilaV2`, and `FakeKolkataV2` CSV/JSON outputs.
- `results/ibm_fez_heron_r2/` - Pass 1 and Pass 2 `ibm_fez` CSV/JSON records, job manifests (`live_jobs.json`, `v2_jobs.json`), routing summaries, and saved checkpoints (`checkpoints/full/`, `checkpoints/full_v2/`).
- `results/ACTIVE_SUBSPACE_SUMMARY.md` - Summary of the task-active ($3n$) vs. final-layer $R_z$ ($n$) subspace ablation.
- `paper/` - `Quantum_Shock_TCQ_QST.tex`, compiled `Quantum_Shock_TCQ_QST.pdf`, `references.bib`, `sections/`, `tables/`, and `figures/`.
- `docs/` - Execution notes for the multi-qubit and Heron r2 runs.

## IBM Heron r2 (`ibm_fez`) Jobs

All 2,008 ISA circuits (2,056,192 shots at 1,024 shots/circuit, `optimization_level=3`, `seed_transpiler=42`) ran via `SamplerV2` on 2026-12-06:

- **Pass 1 (12 jobs, 1,531 circuits, 09:22-09:39 UTC):** `dcaiifo6hquc73a7ihr0`, `dcaiig247qes73bl54b0`, `dcaikaco36ts73d46fqg`, `dcaikao6hquc73a7ik30`, `dcaimko6hquc73a7in0g`, `dcaink4o36ts73d46jsg`, `dcainkkaia7s73erdvk0`, `dcaio24aia7s73ere03g`, `dcaiobo6hquc73a7ipdg`, `dcaip14o36ts73d46lg0`, `dcaip1ko36ts73d46li0`, `dcaip2co36ts73d46lj0`
- **Pass 2 (3 jobs, 477 circuits, 10:19-10:22 UTC):** `dcajd8247qes73bl65sg`, `dcajd8kaia7s73ereq70`, `dcajd9247qes73bl65u0`

## Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Live hardware scripts authenticate using environment variables (`IBM_QUANTUM_TOKEN`, optional `IBM_QUANTUM_INSTANCE`). No credentials are included.

To rebuild the manuscript PDF from `paper/`:

```bash
pdflatex Quantum_Shock_TCQ_QST.tex
bibtex Quantum_Shock_TCQ_QST
pdflatex Quantum_Shock_TCQ_QST.tex
pdflatex Quantum_Shock_TCQ_QST.tex
```

## License

MIT License. See `LICENSE` and `CITATION.cff`.
