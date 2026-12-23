"""Incrementally push ready Heron r2 QPU batches while remaining checkpoints train."""

from __future__ import annotations

import json
import os
from pathlib import Path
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

FULL_JOBS: List[Tuple[str, str, int, int, List[str], List[str]]] = (
    [("stage1", "mnist_3_6", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], ["T-CQ"] if n in (8, 12, 20) else []) for n in (4, 8, 12, 16, 20, 24)]
    + [("stage1", "breast_cancer", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], []) for n in (4, 12, 20, 30)]
    + [("stage2", "digits_3_8", 12, k, ["Circular-PTQ", "Euclidean-PTQ", "STE-QAT-11", "SinReQ-tau0", "T-CQ"], ["T-CQ", "STE-QAT-11"] if k == 8 else []) for k in (4, 8, 16)]
    + [("stage2", "digits_3_8", 16, 8, ["T-CQ", "STE-QAT-11"], ["T-CQ", "STE-QAT-11"])]
)


def _job_key(job: Tuple[str, str, int, int, List[str], List[str]]) -> str:
    stage, ds, n, K, _, _ = job
    return f"{stage}:{ds}:n{n}:K{K}"


def push_ready(backend_name: str = "ibm_fez", max_batch: int = 195) -> None:
    HERON_DIR.mkdir(parents=True, exist_ok=True)
    cdir = CKPT_DIR / "full"

    submitted_path = HERON_DIR / "submitted_cells.json"
    submitted: List[str] = json.loads(submitted_path.read_text(encoding="utf-8")) if submitted_path.exists() else []
    jobs_path = HERON_DIR / "live_jobs.json"
    jobs_record: List[Dict[str, Any]] = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path.exists() else []
    meta_path = HERON_DIR / "live_meta.json"
    all_meta: List[Dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    cal_q0s_path = HERON_DIR / "calibrated_phys_q0s.json"
    calibrated_q0s: List[int] = json.loads(cal_q0s_path.read_text(encoding="utf-8")) if cal_q0s_path.exists() else []
    routing_path = HERON_DIR / "live_routing_summary.json"
    routing_summary: Dict[str, Any] = json.loads(routing_path.read_text(encoding="utf-8")) if routing_path.exists() else {}

    ready_jobs: List[Tuple[str, str, int, int, List[str], List[str]]] = []
    for job in FULL_JOBS:
        jkey = _job_key(job)
        if jkey in submitted:
            continue
        _, ds, n, K, _, _ = job
        ck = cdir / f"{ds}_n{n}_K{K}.npz"
        mt = cdir / f"{ds}_n{n}_K{K}.json"
        if ck.exists() and mt.exists():
            ready_jobs.append(job)

    if not ready_jobs:
        print(f"[push] No new completed checkpoints to submit. Already submitted: {len(submitted)}/{len(FULL_JOBS)} jobs.", flush=True)
        return

    token = os.environ["IBM_QUANTUM_TOKEN"]
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    svc = QiskitRuntimeService(token=token, instance=instance) if instance else QiskitRuntimeService(token=token)
    usage = svc.usage()
    rem_s = float(usage.get("usage_remaining_seconds", 600))
    print(f"[push] Connected. Remaining QPU quota: {rem_s:.1f}s. Ready cells ({len(ready_jobs)}): {[_job_key(j) for j in ready_jobs]}", flush=True)

    bk = svc.backend(backend_name)
    layout_cache: Dict[int, List[int]] = {}
    phys_q0_map: Dict[int, int] = {}

    for _, ds, n, K, _, _ in ready_jobs:
        if n in layout_cache:
            continue
        tmpl = build_vqc_circuit(np.zeros(n), np.zeros((2, n, 2)))
        tr_tmpl = transpile(tmpl, backend=bk, optimization_level=3, seed_transpiler=SEED)
        lay = tr_tmpl.layout.initial_index_layout(filter_ancillas=True)
        meas_ops = [inst for inst in tr_tmpl.data if inst.operation.name == "measure"]
        pq0 = int(tr_tmpl.find_bit(meas_ops[0].qubits[0]).index)
        layout_cache[n] = lay
        phys_q0_map[n] = pq0
        ops = tr_tmpl.count_ops()
        routing_summary[str(n)] = {"depth": tr_tmpl.depth(), "cz": int(ops.get("cz", 0)), "sx": int(ops.get("sx", 0)), "phys_q0": pq0}
    routing_path.write_text(json.dumps(routing_summary, indent=2), encoding="utf-8")

    new_isa: List[QuantumCircuit] = []
    new_meta: List[Dict[str, Any]] = []
    n_samples = 15

    for stage, ds, n, K, dep_ms, raw_ms in ready_jobs:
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

    est_s = len(new_isa) * 0.32
    print(f"[push] Submitting {len(new_isa)} new ISA circuits (est ~{est_s:.1f}s) to {bk.name}...", flush=True)
    if est_s > max(rem_s - 20.0, 0.0) and est_s > rem_s:
        raise RuntimeError(f"Estimated {est_s:.1f}s exceeds remaining quota {rem_s:.1f}s.")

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
            "cells": [_job_key(j) for j in ready_jobs],
        }
        jobs_record.append(rec)
        meta_path.write_text(json.dumps(pending_meta[: base_offset + start + len(chunk)], indent=2), encoding="utf-8")
        jobs_path.write_text(json.dumps(jobs_record, indent=2), encoding="utf-8")
        print(f"[submitted] job_id={rec['job_id']} global_idx=[{rec['start']}:{rec['end']}]", flush=True)

    meta_path.write_text(json.dumps(pending_meta, indent=2), encoding="utf-8")
    cal_q0s_path.write_text(json.dumps(calibrated_q0s, indent=2), encoding="utf-8")
    submitted.extend([_job_key(j) for j in ready_jobs])
    submitted_path.write_text(json.dumps(submitted, indent=2), encoding="utf-8")
    print(f"[push] Done. Submitted cells: {len(submitted)}/{len(FULL_JOBS)}", flush=True)


if __name__ == "__main__":
    push_ready()
