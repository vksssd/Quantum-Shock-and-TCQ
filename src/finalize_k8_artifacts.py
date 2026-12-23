"""Generate missing K=8 per-seed JSON/CSV artifacts using winning schedules recorded in noiseless_per_seed.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from aer_hardware import HardwareEmulator, compute_bures_shock_and_verify, get_fake_backend
from aer_noiseless import (
    aer_fubini_study_shock,
    aer_finite_shot_eval,
    aer_statevector_eval,
    check_corollary2,
    verify_pytorch_vs_aer,
)
from datasets import SEEDS, load_dataset
from run_all import DATASETS, RESULTS_DIR, _write_csv
from vqc_core import (
    eval_scores_and_acc,
    init_theta,
    phase_zero_codebook,
    prior_fitted_ckm_codebook,
    qgt_greedy_ptq,
    quantize_circular_numerical,
    quantize_euclidean_unwrapped,
    train_continuous,
    train_noise_injection_qat,
    train_ste_qat,
    train_tcq_single,
)


def _json_default(obj: Any):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    noiseless_path = RESULTS_DIR / "noiseless_per_seed.json"
    with open(noiseless_path, "r", encoding="utf-8") as f:
        records_noiseless = json.load(f)

    _write_csv(RESULTS_DIR / "noiseless_per_seed.csv", records_noiseless)
    print(f"Wrote noiseless_per_seed.csv ({len(records_noiseless)} rows)", flush=True)

    lookup: Dict[tuple, dict] = {
        (r["K"], r["dataset"], r["seed"], r["method"]): r for r in records_noiseless
    }

    backend, backend_name = get_fake_backend()
    hw_emu = HardwareEmulator(backend=backend, backend_name=backend_name, seed_transpiler=42)
    print(f"Using backend: {backend_name}", flush=True)

    finite_shot_records: List[Dict[str, Any]] = []
    hw_dm_records: List[Dict[str, Any]] = []
    hw_shot_records: List[Dict[str, Any]] = []
    cb = phase_zero_codebook(8)

    for ds in DATASETS:
        print(f"Processing K=8 Aer + Hardware for dataset={ds}...", flush=True)
        for seed in SEEDS:
            split = load_dataset(ds, seed)
            X_tr, y_tr = split.X_train, split.y_train
            X_va, y_va = split.X_val, split.y_val
            X_te, y_te = split.X_test, split.y_test
            theta0 = init_theta(seed)

            res_cont = train_continuous(X_tr, y_tr, X_va, y_va, theta0)
            theta_ref = res_cont.deployed_theta

            dep_cptq = quantize_circular_numerical(theta_ref, cb)
            res_ste = train_ste_qat(X_tr, y_tr, X_va, y_va, theta0, 8)

            tcq_sched = lookup[(8, ds, seed, "T-CQ")]["tcq_schedule"]
            res_tcq = train_tcq_single(
                X_tr, y_tr, X_va, y_va, theta0, 8, tcq_sched[0], tcq_sched[1], tcq_sched[2]
            )
            _, acc_tcq, _ = eval_scores_and_acc(X_te, y_te, res_tcq.deployed_theta)
            assert abs(acc_tcq - lookup[(8, ds, seed, "T-CQ")]["test_acc"]) < 1e-12

            ste11_sched = lookup[(8, ds, seed, "STE-QAT-11")]["ste11_schedule"]
            res_ste11 = train_ste_qat(
                X_tr, y_tr, X_va, y_va, theta0, 8, lr=ste11_sched[0], tau_ste=ste11_sched[1]
            )
            _, acc_ste11, _ = eval_scores_and_acc(X_te, y_te, res_ste11.deployed_theta)
            assert abs(acc_ste11 - lookup[(8, ds, seed, "STE-QAT-11")]["test_acc"]) < 1e-12

            dep_euc = quantize_euclidean_unwrapped(theta_ref, cb)
            dep_qgt = qgt_greedy_ptq(X_tr, theta_ref, cb, sweeps=2)
            res_noise = train_noise_injection_qat(X_tr, y_tr, X_va, y_va, theta0, 8, seed)

            methods_raw_dep = {
                "Continuous": (theta_ref, theta_ref),
                "Circular-PTQ": (theta_ref, dep_cptq),
                "STE-QAT": (res_ste.raw_theta, res_ste.deployed_theta),
                "T-CQ": (res_tcq.raw_theta, res_tcq.deployed_theta),
                "Euclidean-PTQ": (theta_ref, dep_euc),
                "STE-QAT-11": (res_ste11.raw_theta, res_ste11.deployed_theta),
                "Noise-QAT": (res_noise.raw_theta, res_noise.deployed_theta),
                "QGT-Greedy-PTQ": (theta_ref, dep_qgt),
            }

            sv_ref, z_ref_aer = aer_statevector_eval(X_te, theta_ref)
            aer_sv_cache = {"Continuous": (sv_ref, z_ref_aer)}
            for m_name, (_, th_dep) in methods_raw_dep.items():
                if m_name != "Continuous":
                    aer_sv_cache[m_name] = aer_statevector_eval(X_te, th_dep)

            for m_name in ("Continuous", "Circular-PTQ", "STE-QAT", "T-CQ", "STE-QAT-11"):
                _, th_dep = methods_raw_dep[m_name]
                sv_dep, _ = aer_sv_cache[m_name]
                gamma_ref_aer, _, _ = aer_fubini_study_shock(sv_ref, sv_dep)
                for shots in (256, 1024, 4096):
                    z_hat = aer_finite_shot_eval(X_te, th_dep, shots=shots, seed_sim=seed + shots)
                    cor2 = check_corollary2(z_ref_aer, z_hat, gamma=gamma_ref_aer, shots=shots)
                    preds_hat = np.where(z_hat >= 0.0, 1.0, -1.0)
                    finite_shot_records.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "method": m_name,
                            "test_acc_shots": float(np.mean(preds_hat == y_te)),
                            **cor2,
                        }
                    )

            dm_cache = {}
            shot_cache = {}

            def get_dm(th_vec: np.ndarray):
                kb = np.asarray(th_vec, dtype=np.float32).tobytes()
                if kb not in dm_cache:
                    dm_cache[kb] = hw_emu.run_density_matrix(X_te, th_vec)
                return dm_cache[kb]

            def get_hw_shots(th_vec: np.ndarray):
                kb = np.asarray(th_vec, dtype=np.float32).tobytes()
                if kb not in shot_cache:
                    shot_cache[kb] = hw_emu.run_shots(X_te, th_vec, shots=4096)
                return shot_cache[kb]

            dms_ref_hw, z_ref_hw = get_dm(theta_ref)
            for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                dms_raw_hw, z_raw_hw = get_dm(th_raw)
                dms_dep_hw, z_dep_hw = get_dm(th_dep)
                bures_loc = compute_bures_shock_and_verify(dms_raw_hw, z_raw_hw, dms_dep_hw, z_dep_hw)
                bures_ref = compute_bures_shock_and_verify(dms_ref_hw, z_ref_hw, dms_dep_hw, z_dep_hw)
                preds_hw_exact = np.where(z_dep_hw >= 0.0, 1.0, -1.0)
                _, z_dep_ideal = aer_sv_cache[m_name]
                preds_ideal = np.where(z_dep_ideal >= 0.0, 1.0, -1.0)

                hw_dm_records.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "method": m_name,
                        "hw_dm_acc": float(np.mean(preds_hw_exact == y_te)),
                        "hw_dm_flip_vs_ideal": float(np.mean(preds_hw_exact != preds_ideal)),
                        "hw_dm_obs_disp_mae": float(np.mean(np.abs(z_dep_hw - z_dep_ideal))),
                        "gamma_B_loc": bures_loc["gamma_b"],
                        "mean_infid_B_loc": bures_loc["mean_infid_b"],
                        "gamma_B_ref": bures_ref["gamma_b"],
                        "mean_infid_B_ref": bures_ref["mean_infid_b"],
                        "prop1_mixed_ok": bool(bures_loc["prop1_mixed_ok"] and bures_ref["prop1_mixed_ok"]),
                        "thm1_mixed_ok": bool(bures_loc["thm1_mixed_ok"] and bures_ref["thm1_mixed_ok"]),
                        "cor1_mixed_ok": bool(bures_loc["cor1_mixed_ok"] and bures_ref["cor1_mixed_ok"]),
                    }
                )

                z_hw_shots = get_hw_shots(th_dep)
                preds_hw_shots = np.where(z_hw_shots >= 0.0, 1.0, -1.0)
                hw_shot_records.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "method": m_name,
                        "shots": 4096,
                        "hw_shot_acc": float(np.mean(preds_hw_shots == y_te)),
                        "hw_shot_flip_vs_ideal": float(np.mean(preds_hw_shots != preds_ideal)),
                        "hw_shot_obs_disp_mae": float(np.mean(np.abs(z_hw_shots - z_dep_ideal))),
                        "hw_shot_obs_disp_rms": float(np.sqrt(np.mean((z_hw_shots - z_dep_ideal) ** 2))),
                    }
                )

    with open(RESULTS_DIR / "finite_shot_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(finite_shot_records, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "hardware_dm_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(hw_dm_records, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "hardware_shot_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(hw_shot_records, f, indent=2, default=_json_default)

    _write_csv(RESULTS_DIR / "hardware_dm_per_seed.csv", hw_dm_records)
    _write_csv(RESULTS_DIR / "hardware_shot_per_seed.csv", hw_shot_records)

    cor2_fails = [r for r in finite_shot_records if not r["rms_ok"]]
    euc_rows = [r for r in records_noiseless if r["method"] == "Euclidean-PTQ"]
    print(f"Done in {time.perf_counter() - t0:.1f}s!", flush=True)
    print(f"Cor 2 single-draw rms_ok=False count: {len(cor2_fails)} / {len(finite_shot_records)} (methods: {sorted({r['method'] for r in cor2_fails})})", flush=True)
    for K in (4, 8, 16):
        for ds in DATASETS:
            flips = [r["wrap_flip_frac_coords"] for r in euc_rows if r["K"] == K and r["dataset"] == ds]
            print(f"Euclidean-PTQ wrap_flip_frac_coords K={K} {ds}: mean={np.mean(flips):.4f} +/- {np.std(flips, ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    main()
