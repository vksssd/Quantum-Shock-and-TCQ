"""Main orchestration script for Qiskit Aer noiseless + FakeBackend verification suite."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy import stats

from aer_hardware import HardwareEmulator, compute_bures_shock_and_verify, get_fake_backend
from aer_noiseless import (
    aer_fubini_study_shock,
    aer_finite_shot_eval,
    aer_statevector_eval,
    check_corollary2,
    verify_pytorch_vs_aer,
    verify_theorems_pure,
)
from datasets import SEEDS, get_dataset_summary, load_dataset
from vqc_core import (
    circular_distance_np,
    circular_relaxation,
    compute_fubini_study_shock,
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
    train_ste_qat_11,
    train_tcq_grid,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATASETS = ("two_moons", "iris", "mnist_3_6")
K_LIST = (4, 8, 16)


def paired_t_ci(diffs: np.ndarray) -> Dict[str, float]:
    """Mean, sample SD (ddof=1), and two-sided 95% t-interval (df=n-1)."""
    n = len(diffs)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd / np.sqrt(n)
    return {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1))}


def run_suite() -> Dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    print("1) Checking dataset sources...", flush=True)
    ds_sources = get_dataset_summary()
    print("   Dataset sources:", ds_sources, flush=True)

    print("2) Initializing IBM FakeBackend HardwareEmulator...", flush=True)
    backend, backend_name = get_fake_backend()
    hw_emu = HardwareEmulator(backend=backend, backend_name=backend_name, seed_transpiler=42)
    print(f"   Selected backend: {backend_name} ({backend.num_qubits} qubits)", flush=True)

    cont_cache: Dict[Tuple[str, int], dict] = {}
    data_cache: Dict[Tuple[str, int], Any] = {}

    for ds in DATASETS:
        for seed in SEEDS:
            split = load_dataset(ds, seed)
            data_cache[(ds, seed)] = split
            theta0 = init_theta(seed)
            res_cont = train_continuous(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0
            )
            _, te_acc, te_mse = eval_scores_and_acc(
                split.X_test, split.y_test, res_cont.deployed_theta
            )
            cont_cache[(ds, seed)] = {
                "theta0": theta0,
                "res": res_cont,
                "test_acc": te_acc,
                "test_mse": te_mse,
            }

    print(f"   Continuous training done ({time.perf_counter() - t0:.1f}s).", flush=True)

    records_noiseless: List[Dict[str, Any]] = []
    aer_crosscheck_stats: List[Dict[str, Any]] = []
    finite_shot_records: List[Dict[str, Any]] = []
    hw_dm_records: List[Dict[str, Any]] = []
    hw_shot_records: List[Dict[str, Any]] = []
    relaxation_checks: List[Dict[str, Any]] = []

    for K in K_LIST:
        cb = phase_zero_codebook(K)
        print(f"3) Running K={K} across {len(DATASETS)} datasets x {len(SEEDS)} seeds...", flush=True)
        for ds in DATASETS:
            print(f"   [K={K}] dataset={ds}...", flush=True)
            for seed in SEEDS:
                split = data_cache[(ds, seed)]
                X_tr, y_tr = split.X_train, split.y_train
                X_te, y_te = split.X_test, split.y_test
                c_info = cont_cache[(ds, seed)]
                theta0 = c_info["theta0"]
                theta_ref = c_info["res"].deployed_theta

                methods_raw_dep: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                    "Continuous": (theta_ref, theta_ref),
                }

                dep_cptq = quantize_circular_numerical(theta_ref, cb)
                methods_raw_dep["Circular-PTQ"] = (theta_ref, dep_cptq)

                ckm_cb = prior_fitted_ckm_codebook(K, seed)
                dep_ckm = np.array(
                    [
                        quantize_circular_numerical(
                            np.array([theta_ref[i]]), ckm_cb[i]
                        )[0]
                        for i in range(len(theta_ref))
                    ],
                    dtype=np.float32,
                )
                methods_raw_dep["Prior-Fitted Coord. CKM"] = (theta_ref, dep_ckm)

                res_ste = train_ste_qat(
                    X_tr, y_tr, split.X_val, split.y_val, theta0, K
                )
                methods_raw_dep["STE-QAT"] = (res_ste.raw_theta, res_ste.deployed_theta)

                res_tcq = train_tcq_grid(
                    X_tr, y_tr, split.X_val, split.y_val, theta0, K
                )
                methods_raw_dep["T-CQ"] = (res_tcq.raw_theta, res_tcq.deployed_theta)

                dep_euc = quantize_euclidean_unwrapped(theta_ref, cb)
                methods_raw_dep["Euclidean-PTQ"] = (theta_ref, dep_euc)

                dep_qgt = qgt_greedy_ptq(X_tr, theta_ref, cb, sweeps=2)
                methods_raw_dep["QGT-Greedy-PTQ"] = (theta_ref, dep_qgt)

                res_ste11 = train_ste_qat_11(
                    X_tr, y_tr, split.X_val, split.y_val, theta0, K, base_ste_res=res_ste
                )
                methods_raw_dep["STE-QAT-11"] = (res_ste11.raw_theta, res_ste11.deployed_theta)

                res_noise = train_noise_injection_qat(
                    X_tr, y_tr, split.X_val, split.y_val, theta0, K, seed
                )
                methods_raw_dep["Noise-QAT"] = (res_noise.raw_theta, res_noise.deployed_theta)

                rel_ref = circular_relaxation(theta_ref, cb, alpha=0.5, steps=3)
                dep_rel_ref = quantize_circular_numerical(rel_ref, cb)
                relaxation_checks.append(
                    {
                        "K": K,
                        "dataset": ds,
                        "seed": seed,
                        "same_codeword_ref": bool(np.allclose(dep_rel_ref, dep_cptq, atol=1e-7)),
                        "ratio_dist_ref": float(
                            np.max(
                                circular_distance_np(rel_ref, dep_cptq)
                                / np.maximum(circular_distance_np(theta_ref, dep_cptq), 1e-12)
                            )
                        ),
                    }
                )

                z_ref_pt, _, _ = eval_scores_and_acc(X_te, y_te, theta_ref)
                for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                    z_dep_pt, acc_dep, mse_dep = eval_scores_and_acc(X_te, y_te, th_dep)
                    gamma_map, infid_map, _ = compute_fubini_study_shock(X_te, th_raw, th_dep)
                    gamma_ref, infid_ref, _ = compute_fubini_study_shock(X_te, theta_ref, th_dep)
                    gamma_drift, _, _ = compute_fubini_study_shock(X_te, theta_ref, th_raw)
                    mink_ok = np.sqrt(gamma_ref) <= (np.sqrt(gamma_drift) + np.sqrt(gamma_map) + 1e-7)
                    thm_chk = verify_theorems_pure(z_ref_pt, z_dep_pt, gamma_ref, infid_ref)

                    rec = {
                        "K": K,
                        "dataset": ds,
                        "seed": seed,
                        "method": m_name,
                        "test_acc": acc_dep,
                        "test_mse": mse_dep,
                        "gamma_map": gamma_map,
                        "gamma_ref": gamma_ref,
                        "gamma_drift": gamma_drift,
                        "minkowski_ok": bool(mink_ok),
                        "prop1_pure_ok": thm_chk["prop1_ok"],
                        "thm1_pure_ok": thm_chk["thm1_ok"],
                        "cor1_pure_ok": thm_chk["cor1_all_ok"],
                    }
                    if m_name == "Euclidean-PTQ":
                        rec["wrap_flip_frac_coords"] = float(
                            np.mean(np.abs(dep_euc - dep_cptq) > 1e-6)
                        )
                    if m_name == "T-CQ":
                        rec["tcq_schedule"] = list(res_tcq.schedule)
                    if m_name == "STE-QAT-11":
                        rec["ste11_schedule"] = [res_ste11.schedule[0], res_ste11.schedule[1]]
                    records_noiseless.append(rec)

                if K == 8:
                    sv_ref, z_ref_aer = aer_statevector_eval(X_te, theta_ref)
                    aer_sv_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                        "Continuous": (sv_ref, z_ref_aer)
                    }
                    for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                        if m_name != "Continuous":
                            aer_sv_cache[m_name] = aer_statevector_eval(X_te, th_dep)
                        chk = verify_pytorch_vs_aer(X_te, y_te, th_raw, th_dep)
                        aer_crosscheck_stats.append(
                            {"dataset": ds, "seed": seed, "method": m_name, **chk}
                        )

                    for m_name in ("Continuous", "Circular-PTQ", "STE-QAT", "T-CQ", "STE-QAT-11"):
                        _, th_dep = methods_raw_dep[m_name]
                        sv_dep, _ = aer_sv_cache[m_name]
                        gamma_ref_aer, _, _ = aer_fubini_study_shock(sv_ref, sv_dep)
                        for shots in (256, 1024, 4096):
                            z_hat = aer_finite_shot_eval(
                                X_te, th_dep, shots=shots, seed_sim=seed + shots
                            )
                            cor2 = check_corollary2(
                                z_ref_aer, z_hat, gamma=gamma_ref_aer, shots=shots
                            )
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

                    hw_methods = (
                        "Continuous",
                        "Circular-PTQ",
                        "STE-QAT",
                        "T-CQ",
                        "Euclidean-PTQ",
                        "STE-QAT-11",
                        "Noise-QAT",
                        "QGT-Greedy-PTQ",
                    )
                    dm_cache: Dict[bytes, Tuple[list, np.ndarray]] = {}
                    shot_cache: Dict[bytes, np.ndarray] = {}

                    def get_dm(th_vec: np.ndarray):
                        key_b = np.asarray(th_vec, dtype=np.float32).tobytes()
                        if key_b not in dm_cache:
                            dm_cache[key_b] = hw_emu.run_density_matrix(X_te, th_vec)
                        return dm_cache[key_b]

                    def get_hw_shots(th_vec: np.ndarray):
                        key_b = np.asarray(th_vec, dtype=np.float32).tobytes()
                        if key_b not in shot_cache:
                            shot_cache[key_b] = hw_emu.run_shots(X_te, th_vec, shots=4096)
                        return shot_cache[key_b]

                    dms_ref_hw, z_ref_hw = get_dm(theta_ref)

                    for m_name in hw_methods:
                        th_raw, th_dep = methods_raw_dep[m_name]
                        dms_raw_hw, z_raw_hw = get_dm(th_raw)
                        dms_dep_hw, z_dep_hw = get_dm(th_dep)

                        bures_loc = compute_bures_shock_and_verify(
                            dms_raw_hw, z_raw_hw, dms_dep_hw, z_dep_hw
                        )
                        bures_ref = compute_bures_shock_and_verify(
                            dms_ref_hw, z_ref_hw, dms_dep_hw, z_dep_hw
                        )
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

        print(f"   Finished K={K} ({time.perf_counter() - t0:.1f}s elapsed).", flush=True)

    agg_noiseless: Dict[str, Any] = {}
    for K in K_LIST:
        agg_noiseless[f"K={K}"] = {}
        for ds in DATASETS:
            agg_noiseless[f"K={K}"][ds] = {}
            sub_k_ds = [r for r in records_noiseless if r["K"] == K and r["dataset"] == ds]
            methods_present = sorted({r["method"] for r in sub_k_ds})
            for m in methods_present:
                sub = [r for r in sub_k_ds if r["method"] == m]
                agg_noiseless[f"K={K}"][ds][m] = {
                    "test_acc": mean_sd([r["test_acc"] for r in sub]),
                    "gamma_map": mean_sd([r["gamma_map"] for r in sub]),
                    "gamma_ref": mean_sd([r["gamma_ref"] for r in sub]),
                    "gamma_drift": mean_sd([r["gamma_drift"] for r in sub]),
                }

    paired_k8: Dict[str, Any] = {}
    for ds in DATASETS:
        paired_k8[ds] = {}
        tcq_rows = {r["seed"]: r for r in records_noiseless if r["K"] == 8 and r["dataset"] == ds and r["method"] == "T-CQ"}
        for base in ("Circular-PTQ", "STE-QAT", "STE-QAT-11", "Euclidean-PTQ"):
            base_rows = {r["seed"]: r for r in records_noiseless if r["K"] == 8 and r["dataset"] == ds and r["method"] == base}
            acc_d = np.array([tcq_rows[s]["test_acc"] - base_rows[s]["test_acc"] for s in SEEDS])
            gmap_d = np.array([tcq_rows[s]["gamma_map"] - base_rows[s]["gamma_map"] for s in SEEDS])
            gref_d = np.array([tcq_rows[s]["gamma_ref"] - base_rows[s]["gamma_ref"] for s in SEEDS])
            wtl = [
                int(np.sum(acc_d > 1e-12)),
                int(np.sum(np.abs(acc_d) <= 1e-12)),
                int(np.sum(acc_d < -1e-12)),
            ]
            paired_k8[ds][f"T-CQ_minus_{base}"] = {
                "acc_diff": paired_t_ci(acc_d),
                "acc_wtl": wtl,
                "gamma_map_diff": paired_t_ci(gmap_d),
                "gamma_ref_diff": paired_t_ci(gref_d),
            }

    agg_shots: Dict[str, Any] = {}
    for ds in DATASETS:
        agg_shots[ds] = {}
        for m in ("Continuous", "Circular-PTQ", "STE-QAT", "T-CQ", "STE-QAT-11"):
            agg_shots[ds][m] = {}
            for shots in (256, 1024, 4096):
                sub = [
                    r
                    for r in finite_shot_records
                    if r["dataset"] == ds and r["method"] == m and r["shots"] == shots
                ]
                agg_shots[ds][m][f"M={shots}"] = {
                    "test_acc_shots": mean_sd([r["test_acc_shots"] for r in sub]),
                    "emp_rms": mean_sd([r["emp_rms"] for r in sub]),
                    "cor2_rms_bound": mean_sd([r["cor2_rms_bound"] for r in sub]),
                    "flip_rate": mean_sd([r["flip_rate"] for r in sub]),
                    "all_rms_ok": all(r["rms_ok"] for r in sub),
                    "all_margin_ok": all(r["margin_ok"] for r in sub),
                }

    agg_hw: Dict[str, Any] = {}
    for ds in DATASETS:
        agg_hw[ds] = {}
        methods_hw = sorted({r["method"] for r in hw_dm_records if r["dataset"] == ds})
        for m in methods_hw:
            sub_dm = [r for r in hw_dm_records if r["dataset"] == ds and r["method"] == m]
            sub_sh = [r for r in hw_shot_records if r["dataset"] == ds and r["method"] == m]
            agg_hw[ds][m] = {
                "hw_dm_acc": mean_sd([r["hw_dm_acc"] for r in sub_dm]),
                "hw_dm_flip_vs_ideal": mean_sd([r["hw_dm_flip_vs_ideal"] for r in sub_dm]),
                "hw_dm_obs_disp_mae": mean_sd([r["hw_dm_obs_disp_mae"] for r in sub_dm]),
                "gamma_B_loc": mean_sd([r["gamma_B_loc"] for r in sub_dm]),
                "gamma_B_ref": mean_sd([r["gamma_B_ref"] for r in sub_dm]),
                "hw_shot_acc_4096": mean_sd([r["hw_shot_acc"] for r in sub_sh]),
                "hw_shot_flip_vs_ideal_4096": mean_sd([r["hw_shot_flip_vs_ideal"] for r in sub_sh]),
                "hw_shot_obs_disp_mae_4096": mean_sd([r["hw_shot_obs_disp_mae"] for r in sub_sh]),
                "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in sub_dm),
                "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in sub_dm),
                "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in sub_dm),
            }

    max_aer_z0_diff = max(
        max(r["max_z0_diff_a"], r["max_z0_diff_b"]) for r in aer_crosscheck_stats
    )
    max_aer_dfs_diff = max(r["max_dfs_diff"] for r in aer_crosscheck_stats)
    max_aer_gamma_diff = max(r["gamma_diff"] for r in aer_crosscheck_stats)

    summary = {
        "meta": {
            "dataset_sources": ds_sources,
            "backend_name": backend_name,
            "backend_num_qubits": int(backend.num_qubits),
            "seeds": SEEDS,
            "elapsed_seconds": time.perf_counter() - t0,
        },
        "verification_checks": {
            "max_pytorch_vs_aer_z0_diff": max_aer_z0_diff,
            "max_pytorch_vs_aer_dfs_diff": max_aer_dfs_diff,
            "max_pytorch_vs_aer_gamma_diff": max_aer_gamma_diff,
            "all_minkowski_pure_ok": all(r["minkowski_ok"] for r in records_noiseless),
            "all_prop1_pure_ok": all(r["prop1_pure_ok"] for r in records_noiseless),
            "all_thm1_pure_ok": all(r["thm1_pure_ok"] for r in records_noiseless),
            "all_cor1_pure_ok": all(r["cor1_pure_ok"] for r in records_noiseless),
            "all_cor2_rms_ok": all(r["rms_ok"] for r in finite_shot_records),
            "all_cor2_margin_ok": all(r["margin_ok"] for r in finite_shot_records),
            "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in hw_dm_records),
            "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in hw_dm_records),
            "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in hw_dm_records),
            "all_relaxation_lemma1_same_codeword": all(
                r["same_codeword_ref"] for r in relaxation_checks
            ),
            "max_relaxation_ratio_deviation_from_0.125": max(
                abs(r["ratio_dist_ref"] - 0.125) for r in relaxation_checks
            ),
        },
        "agg_noiseless": agg_noiseless,
        "paired_k8": paired_k8,
        "agg_finite_shots_k8": agg_shots,
        "agg_hardware_k8": agg_hw,
    }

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

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "noiseless_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(records_noiseless, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "finite_shot_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(finite_shot_records, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "hardware_dm_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(hw_dm_records, f, indent=2, default=_json_default)
    with open(RESULTS_DIR / "hardware_shot_per_seed.json", "w", encoding="utf-8") as f:
        json.dump(hw_shot_records, f, indent=2, default=_json_default)

    _write_csv(RESULTS_DIR / "noiseless_per_seed.csv", records_noiseless)
    _write_csv(RESULTS_DIR / "hardware_dm_per_seed.csv", hw_dm_records)
    _write_csv(RESULTS_DIR / "hardware_shot_per_seed.csv", hw_shot_records)

    print(f"All done in {time.perf_counter() - t0:.1f}s! Saved outputs in {RESULTS_DIR}")
    return summary


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    summary = run_suite()
    print("\n=== VERIFICATION CHECKS ===")
    print(json.dumps(summary["verification_checks"], indent=2))
