"""Submit v2 bug-fixed checkpoints (changed dep/raw) + missing baselines (Bhattacharjee-StochQAT, NI-QAT)
within remaining Open Plan QPU quota, then collect & merge into unified verified v2 QPU tables."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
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
    _z0_from_counts,
    build_readout_cal_circuits,
    build_vqc_circuit,
    stratified_subset_indices,
)

CHANGED_DEP: List[Tuple[str, int, int, str]] = [
    ("mnist_3_6", 4, 8, "STE-QAT-11"),
    ("mnist_3_6", 8, 8, "STE-QAT-11"),
    ("mnist_3_6", 24, 8, "Continuous"),
    ("mnist_3_6", 24, 8, "Circular-PTQ"),
    ("mnist_3_6", 24, 8, "Euclidean-PTQ"),
    ("breast_cancer", 4, 8, "T-CQ"),
    ("breast_cancer", 30, 8, "Continuous"),
    ("breast_cancer", 30, 8, "Circular-PTQ"),
    ("breast_cancer", 30, 8, "Euclidean-PTQ"),
    ("breast_cancer", 30, 8, "STE-QAT-11"),
    ("digits_3_8", 16, 8, "STE-QAT-11"),
]

CHANGED_RAW: List[Tuple[str, int, int, str]] = [
    ("mnist_3_6", 4, 8, "STE-QAT-11"),
    ("mnist_3_6", 8, 8, "STE-QAT-11"),
    ("mnist_3_6", 12, 8, "STE-QAT-11"),
    ("mnist_3_6", 16, 8, "STE-QAT-11"),
    ("mnist_3_6", 20, 8, "STE-QAT-11"),
    ("mnist_3_6", 24, 8, "T-CQ"),
    ("mnist_3_6", 24, 8, "STE-QAT-11"),
    ("breast_cancer", 4, 8, "T-CQ"),
    ("breast_cancer", 4, 8, "STE-QAT-11"),
    ("breast_cancer", 30, 8, "STE-QAT-11"),
]

NEW_BASELINES_DEP: List[Tuple[str, int, int, str]] = [
    ("digits_3_8", 12, 4, "Bhattacharjee-StochQAT"),
    ("digits_3_8", 12, 4, "NI-QAT"),
    ("digits_3_8", 12, 8, "Bhattacharjee-StochQAT"),
    ("digits_3_8", 12, 8, "NI-QAT"),
    ("digits_3_8", 12, 16, "Bhattacharjee-StochQAT"),
    ("digits_3_8", 12, 16, "NI-QAT"),
    ("mnist_3_6", 24, 8, "Bhattacharjee-StochQAT"),
    ("mnist_3_6", 24, 8, "NI-QAT"),
    ("breast_cancer", 20, 8, "Bhattacharjee-StochQAT"),
    ("breast_cancer", 20, 8, "NI-QAT"),
]


def _stage_tag(ds: str, n: int, K: int, m: str) -> str:
    if ds == "digits_3_8":
        return "stage2"
    if m in ("Euclidean-PTQ", "SinReQ-tau0"):
        return "stage4_comp"
    if m in ("Bhattacharjee-StochQAT", "NI-QAT"):
        return "stage5_baselines"
    return "stage1"


def submit_v2(backend_name: str = "ibm_fez", max_batch: int = 195) -> None:
    v2_jobs_path = HERON_DIR / "v2_jobs.json"
    if v2_jobs_path.exists():
        print("[v2] v2_jobs.json already exists; skipping duplicate submission.", flush=True)
        return

    cdir = CKPT_DIR / "full_v2"
    token = os.environ["IBM_QUANTUM_TOKEN"]
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    svc = QiskitRuntimeService(token=token, instance=instance) if instance else QiskitRuntimeService(token=token)
    rem_s = float(svc.usage().get("usage_remaining_seconds", 0))
    print(f"[v2] Remaining Open Plan quota: {rem_s:.1f}s", flush=True)
    bk = svc.backend(backend_name)

    all_items = (
        [("dep", *x) for x in CHANGED_DEP]
        + [("raw", *x) for x in CHANGED_RAW]
        + [("dep", *x) for x in NEW_BASELINES_DEP]
    )
    unique_ns = sorted({n for _, _, n, _, _ in all_items})

    layout_cache: Dict[int, List[int]] = {}
    for n in unique_ns:
        tmpl = build_vqc_circuit(np.zeros(n), np.zeros((2, n, 2)))
        tr_tmpl = transpile(tmpl, backend=bk, optimization_level=3, seed_transpiler=SEED)
        layout_cache[n] = tr_tmpl.layout.initial_index_layout(filter_ancillas=True)

    isa_circs: List[QuantumCircuit] = []
    meta_rows: List[Dict[str, Any]] = []
    n_samples = 15

    ckpt_cache: Dict[Tuple[str, int, int], Any] = {}
    for kind, ds, n, K, m in all_items:
        ckey = (ds, n, K)
        if ckey not in ckpt_cache:
            ckpt_cache[ckey] = np.load(cdir / f"{ds}_n{n}_K{K}.npz")
        ckpt = ckpt_cache[ckey]
        X_te, y_te = ckpt["X_test"], ckpt["y_test"]
        sel = stratified_subset_indices(y_te, n_samples, SEED)
        th = ckpt[f"{m}__{kind}"]
        ideal_arr = ckpt[f"{m}__ideal_scores"] if kind == "dep" else ckpt[f"{m}__raw_ideal_scores"]
        st = _stage_tag(ds, n, K, m)
        for idx in sel:
            qc = build_vqc_circuit(X_te[idx], th)
            isa = transpile(qc, backend=bk, initial_layout=layout_cache[n], optimization_level=3, seed_transpiler=SEED)
            meas_ops = [inst for inst in isa.data if inst.operation.name == "measure"]
            pq0 = int(isa.find_bit(meas_ops[0].qubits[0]).index)
            isa_circs.append(isa)
            meta_rows.append({
                "stage": st, "kind": kind, "dataset": ds, "n": n, "K": K,
                "method": m, "sample_idx": int(idx), "y_true": float(y_te[idx]),
                "ideal_z0": float(ideal_arr[idx]), "phys_q0": pq0,
            })

    unique_q0s = sorted({r["phys_q0"] for r in meta_rows})
    for pq0 in unique_q0s:
        for state_bit, cal_qc in enumerate(build_readout_cal_circuits(pq0, bk.num_qubits)):
            isa_cal = transpile(cal_qc, backend=bk, optimization_level=0)
            isa_circs.append(isa_cal)
            meta_rows.append({
                "stage": "stage3_cal_v2", "kind": f"cal_{state_bit}", "dataset": "cal",
                "n": 1, "K": 0, "method": "cal", "sample_idx": state_bit,
                "y_true": 1.0 if state_bit == 0 else -1.0,
                "ideal_z0": 1.0 if state_bit == 0 else -1.0,
                "phys_q0": pq0,
            })

    est_s = len(isa_circs) * 0.295
    print(f"[v2] Submitting {len(isa_circs)} ISA circuits ({len(unique_q0s)} cal q0s, est ~{est_s:.1f}s <= {rem_s:.1f}s) to {bk.name}...", flush=True)
    if est_s > rem_s:
        raise RuntimeError(f"Estimated {est_s:.1f}s exceeds remaining {rem_s:.1f}s.")

    (HERON_DIR / "v2_meta.json").write_text(json.dumps(meta_rows, indent=2), encoding="utf-8")
    sampler = SamplerV2(mode=bk)
    jobs_rec: List[Dict[str, Any]] = []
    for start in range(0, len(isa_circs), max_batch):
        chunk = isa_circs[start : start + max_batch]
        job = sampler.run(chunk, shots=SHOTS)
        rec = {"job_id": job.job_id(), "start": start, "end": start + len(chunk), "backend": bk.name}
        jobs_rec.append(rec)
        v2_jobs_path.write_text(json.dumps(jobs_rec, indent=2), encoding="utf-8")
        print(f"[v2-submitted] job_id={rec['job_id']} idx=[{rec['start']}:{rec['end']}]", flush=True)


def collect_and_merge_v2() -> None:
    token = os.environ["IBM_QUANTUM_TOKEN"]
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    svc = QiskitRuntimeService(token=token, instance=instance) if instance else QiskitRuntimeService(token=token)
    v2_jobs = json.loads((HERON_DIR / "v2_jobs.json").read_text(encoding="utf-8"))
    v2_meta = json.loads((HERON_DIR / "v2_meta.json").read_text(encoding="utf-8"))

    for rec in v2_jobs:
        j = svc.job(rec["job_id"])
        print(f"[v2-waiting] {rec['job_id']} status={j.status()}", flush=True)
        res = j.result()
        for off, idx in enumerate(range(rec["start"], rec["end"])):
            v2_meta[idx]["qpu_z0"] = _z0_from_counts(res[off].data.c.get_counts())

    cal_v2: Dict[int, Dict[int, float]] = {}
    for r in v2_meta:
        if r["stage"] == "stage3_cal_v2":
            cal_v2.setdefault(r["phys_q0"], {})[r["sample_idx"]] = r["qpu_z0"]

    for r in v2_meta:
        if r["stage"] == "stage3_cal_v2":
            r["qpu_z0_mitigated"] = r["qpu_z0"]
            continue
        pq0 = r["phys_q0"]
        a = max((cal_v2[pq0][0] - cal_v2[pq0][1]) / 2.0, 1e-3)
        b = (cal_v2[pq0][0] + cal_v2[pq0][1]) / 2.0
        r["qpu_z0_mitigated"] = float(np.clip((r["qpu_z0"] - b) / a, -1.0, 1.0))

    v1_rows = json.loads((HERON_DIR / "heron_r2_results.json").read_text(encoding="utf-8"))
    v2_lookup: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for r in v2_meta:
        if r["stage"] == "stage3_cal_v2":
            continue
        k = (r["dataset"], r["n"], r["K"], r["method"], r["kind"], r["sample_idx"])
        v2_lookup[k] = r

    merged_rows: List[Dict[str, Any]] = []
    seen_keys = set()
    for r in v1_rows:
        if r["stage"] == "stage3_cal":
            continue
        k = (r["dataset"], r["n"], r["K"], r["method"], r["kind"], r["sample_idx"])
        seen_keys.add(k)
        if k in v2_lookup:
            row = dict(v2_lookup[k])
            row["source_pass"] = "v2_rerun"
        else:
            row = dict(r)
            row["source_pass"] = "v1_verified_identical"
        merged_rows.append(row)

    for r in v2_meta:
        if r["stage"] == "stage3_cal_v2":
            continue
        k = (r["dataset"], r["n"], r["K"], r["method"], r["kind"], r["sample_idx"])
        if k not in seen_keys:
            row = dict(r)
            row["source_pass"] = "v2_new_baseline"
            merged_rows.append(row)

    out_csv = HERON_DIR / "v2_heron_r2_per_circuit.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(merged_rows[0].keys()))
        w.writeheader()
        w.writerows(merged_rows)

    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in merged_rows:
        grouped[(row["dataset"], row["n"], row["K"], row["method"], row["kind"])].append(row)

    summary_rows: List[Dict[str, Any]] = []
    for (ds, n, K, m, kind), rows in sorted(grouped.items()):
        y_t = np.array([r["y_true"] for r in rows])
        z_id = np.array([r["ideal_z0"] for r in rows])
        z_raw = np.array([r["qpu_z0"] for r in rows])
        z_mit = np.array([r["qpu_z0_mitigated"] for r in rows])
        pred_id = np.where(z_id >= 0.0, 1.0, -1.0)
        pred_raw = np.where(z_raw >= 0.0, 1.0, -1.0)
        pred_mit = np.where(z_mit >= 0.0, 1.0, -1.0)
        denom = max(float(np.sum(z_id ** 2)), 1e-12)
        slope = float(np.sum(z_id * z_mit) / denom)
        corr = float(np.corrcoef(z_id, z_mit)[0, 1]) if np.std(z_id) > 1e-8 and np.std(z_mit) > 1e-8 else float("nan")
        summary_rows.append({
            "dataset": ds, "n": n, "K": K, "method": m, "kind": kind,
            "n_samples": len(rows),
            "source_pass": rows[0]["source_pass"],
            "ideal_acc": float(np.mean(pred_id == y_t)),
            "qpu_raw_acc": float(np.mean(pred_raw == y_t)),
            "qpu_mit_acc": float(np.mean(pred_mit == y_t)),
            "qpu_raw_mae": float(np.mean(np.abs(z_raw - z_id))),
            "qpu_mit_mae": float(np.mean(np.abs(z_mit - z_id))),
            "qpu_resid_mae": float(np.mean(np.abs(z_mit - slope * z_id))),
            "qpu_slope": slope,
            "qpu_corr": corr,
            "qpu_mit_flip": float(np.mean(pred_mit != pred_id)),
        })

    sum_csv = HERON_DIR / "v2_heron_r2_summary.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    pair_map: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in merged_rows:
        pair_map[(r["dataset"], r["n"], r["K"], r["method"], r["sample_idx"])][r["kind"]] = r
    shock_groups: Dict[Tuple[Any, ...], List[Tuple[float, float, float]]] = defaultdict(list)
    for (ds, n, K, m, _), d in pair_map.items():
        if "raw" in d and "dep" in d:
            shock_groups[(ds, n, K, m)].append((
                abs(d["raw"]["ideal_z0"] - d["dep"]["ideal_z0"]),
                abs(d["raw"]["qpu_z0"] - d["dep"]["qpu_z0"]),
                abs(d["raw"]["qpu_z0_mitigated"] - d["dep"]["qpu_z0_mitigated"]),
            ))
    shock_rows = []
    for (ds, n, K, m), vals in sorted(shock_groups.items()):
        arr = np.array(vals)
        shock_rows.append({
            "dataset": ds, "n": n, "K": K, "method": m, "n_pairs": len(vals),
            "ideal_local_shock": float(arr[:, 0].mean()),
            "qpu_raw_local_shock": float(arr[:, 1].mean()),
            "qpu_mit_local_shock": float(arr[:, 2].mean()),
        })
    shock_csv = HERON_DIR / "v2_heron_r2_shock_summary.csv"
    with open(shock_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(shock_rows[0].keys()))
        w.writeheader()
        w.writerows(shock_rows)

    print(f"[v2-collected] Merged {len(merged_rows)} circuit rows -> {sum_csv} and {shock_csv}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--submit", action="store_true")
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.submit:
        submit_v2()
    if args.collect:
        collect_and_merge_v2()


if __name__ == "__main__":
    main()
