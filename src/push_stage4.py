"""Push Stage 4 Extended Comparative (Euclidean-PTQ + SinReQ-tau0 across all 10 Stage-1 cells)
and Full Multi-Qubit Empirical Shock (T-CQ raw + STE-QAT-11 raw across n=4..30) to ibm_fez."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from run_heron_r2_qpu import (
    CKPT_DIR,
    HERON_DIR,
    SEED,
    SHOTS,
    build_readout_cal_circuits,
    build_vqc_circuit,
    stratified_subset_indices,
)

STAGE4_JOBS: List[Tuple[str, str, int, int, List[str], List[str]]] = [
    ("stage4_comp", "mnist_3_6", 4, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "mnist_3_6", 8, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["STE-QAT-11"]),
    ("stage4_comp", "mnist_3_6", 12, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["STE-QAT-11"]),
    ("stage4_comp", "mnist_3_6", 16, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "mnist_3_6", 20, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["STE-QAT-11"]),
    ("stage4_comp", "mnist_3_6", 24, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "breast_cancer", 4, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "breast_cancer", 12, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "breast_cancer", 20, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
    ("stage4_comp", "breast_cancer", 30, 8, ["Euclidean-PTQ", "SinReQ-tau0"], ["T-CQ", "STE-QAT-11"]),
]


def push_stage4(backend_name: str = "ibm_fez", max_batch: int = 195) -> None:
    cdir = CKPT_DIR / "full"
    submitted_path = HERON_DIR / "submitted_cells.json"
    submitted: List[str] = json.loads(submitted_path.read_text(encoding="utf-8")) if submitted_path.exists() else []
    jobs_path = HERON_DIR / "live_jobs.json"
    jobs_record: List[Dict[str, Any]] = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path.exists() else []
    meta_path = HERON_DIR / "live_meta.json"
    all_meta: List[Dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    cal_q0s_path = HERON_DIR / "calibrated_phys_q0s.json"
    calibrated_q0s: List[int] = json.loads(cal_q0s_path.read_text(encoding="utf-8")) if cal_q0s_path.exists() else []

    ready = []
    for stage, ds, n, K, deps, raws in STAGE4_JOBS:
        jkey = f"{stage}:{ds}:n{n}:K{K}"
        if jkey in submitted:
            continue
        if (cdir / f"{ds}_n{n}_K{K}.npz").exists():
            ready.append((stage, ds, n, K, deps, raws, jkey))

    if not ready:
        print("[stage4] Already submitted.", flush=True)
        return

    token = os.environ["IBM_QUANTUM_TOKEN"]
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    svc = QiskitRuntimeService(token=token, instance=instance) if instance else QiskitRuntimeService(token=token)
    bk = svc.backend(backend_name)

    rem_s = float(svc.usage().get("usage_remaining_seconds", 600))
    print(f"[stage4] Remaining quota reported by account: {rem_s:.1f}s", flush=True)

    layout_cache: Dict[int, List[int]] = {}
    for _, ds, n, K, _, _, _ in ready:
        if n in layout_cache:
            continue
        tmpl = build_vqc_circuit(np.zeros(n), np.zeros((2, n, 2)))
        tr_tmpl = transpile(tmpl, backend=bk, optimization_level=3, seed_transpiler=SEED)
        layout_cache[n] = tr_tmpl.layout.initial_index_layout(filter_ancillas=True)

    new_isa: List[QuantumCircuit] = []
    new_meta: List[Dict[str, Any]] = []
    n_samples = 15

    for stage, ds, n, K, dep_ms, raw_ms, _ in ready:
        ckpt = np.load(cdir / f"{ds}_n{n}_K{K}.npz")
        X_te, y_te = ckpt["X_test"], ckpt["y_test"]
        sel = stratified_subset_indices(y_te, n_samples, SEED)
        for m in dep_ms:
            th_dep = ckpt[f"{m}__dep"]
            ideal_scores = ckpt[f"{m}__ideal_scores"]
            for idx in sel:
                qc = build_vqc_circuit(X_te[idx], th_dep)
                isa = transpile(qc, backend=bk, initial_layout=layout_cache[n], optimization_level=3, seed_transpiler=SEED)
                meas_ops = [inst for inst in isa.data if inst.operation.name == "measure"]
                pq0 = int(isa.find_bit(meas_ops[0].qubits[0]).index)
                new_isa.append(isa)
                new_meta.append({
                    "stage": stage, "kind": "dep", "dataset": ds, "n": n, "K": K,
                    "method": m, "sample_idx": int(idx), "y_true": float(y_te[idx]),
                    "ideal_z0": float(ideal_scores[idx]), "phys_q0": pq0,
                })
        for m in raw_ms:
            th_raw = ckpt[f"{m}__raw"]
            raw_ideal = ckpt[f"{m}__raw_ideal_scores"]
            for idx in sel:
                qc = build_vqc_circuit(X_te[idx], th_raw)
                isa = transpile(qc, backend=bk, initial_layout=layout_cache[n], optimization_level=3, seed_transpiler=SEED)
                meas_ops = [inst for inst in isa.data if inst.operation.name == "measure"]
                pq0 = int(isa.find_bit(meas_ops[0].qubits[0]).index)
                new_isa.append(isa)
                new_meta.append({
                    "stage": stage, "kind": "raw", "dataset": ds, "n": n, "K": K,
                    "method": m, "sample_idx": int(idx), "y_true": float(y_te[idx]),
                    "ideal_z0": float(raw_ideal[idx]), "phys_q0": pq0,
                })

    needed_q0s = sorted({m["phys_q0"] for m in new_meta if m["phys_q0"] not in calibrated_q0s})
    for pq0 in needed_q0s:
        for state_bit, cal_qc in enumerate(build_readout_cal_circuits(pq0, bk.num_qubits)):
            isa_cal = transpile(cal_qc, backend=bk, optimization_level=0)
            new_isa.append(isa_cal)
            new_meta.append({
                "stage": "stage3_cal", "kind": f"cal_{state_bit}", "dataset": "cal",
                "n": 1, "K": 0, "method": "cal", "sample_idx": state_bit,
                "y_true": 1.0 if state_bit == 0 else -1.0,
                "ideal_z0": 1.0 if state_bit == 0 else -1.0,
                "phys_q0": pq0,
            })
        calibrated_q0s.append(pq0)

    est_s = len(new_isa) * 0.30
    print(f"[stage4] Submitting {len(new_isa)} ISA circuits (~{est_s:.1f}s est, {len(needed_q0s)} new cal q0s) to {bk.name}...", flush=True)
    if est_s > rem_s - 40.0:
        raise RuntimeError(f"Estimated Stage 4 {est_s:.1f}s leaves <40s safety margin from {rem_s:.1f}s.")

    sampler = SamplerV2(mode=bk)
    base_offset = len(all_meta)
    pending_meta = list(all_meta) + new_meta

    for start in range(0, len(new_isa), max_batch):
        chunk = new_isa[start : start + max_batch]
        job = sampler.run(chunk, shots=SHOTS)
        rec = {
            "job_id": job.job_id(),
            "start": base_offset + start,
            "end": base_offset + start + len(chunk),
            "backend": bk.name,
            "cells": [r[-1] for r in ready],
        }
        jobs_record.append(rec)
        meta_path.write_text(json.dumps(pending_meta[: base_offset + start + len(chunk)], indent=2), encoding="utf-8")
        jobs_path.write_text(json.dumps(jobs_record, indent=2), encoding="utf-8")
        print(f"[submitted] job_id={rec['job_id']} global_idx=[{rec['start']}:{rec['end']}]", flush=True)

    meta_path.write_text(json.dumps(pending_meta, indent=2), encoding="utf-8")
    cal_q0s_path.write_text(json.dumps(calibrated_q0s, indent=2), encoding="utf-8")
    submitted.extend([r[-1] for r in ready])
    submitted_path.write_text(json.dumps(submitted, indent=2), encoding="utf-8")
    print(f"[stage4] Complete. Total ISA circuits in live_meta: {len(pending_meta)}", flush=True)


if __name__ == "__main__":
    push_stage4()
