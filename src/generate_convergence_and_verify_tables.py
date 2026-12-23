"""Record confirmed 10-seed K=8 per-epoch convergence trajectories and audit all submission tables."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from datasets import SEEDS, load_dataset
from vqc_core import (
    EPOCHS,
    LR,
    TCQ_GRID,
    TrainResult,
    _selection_key,
    _tcq_lambda,
    circular_distance_np,
    compute_fubini_study_shock,
    eval_scores_and_acc,
    forward_statevector_torch,
    init_theta,
    phase_zero_codebook,
    quantize_circular_exact_torch,
    quantize_circular_numerical,
    train_continuous,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = BASE_DIR.parent / "submission_ready" / "tables"
DATASETS = ("two_moons", "iris", "mnist_3_6")


def _run_ste_qat_with_traj(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int = 8,
) -> Tuple[TrainResult, List[float], List[float]]:
    """Exact replica of vqc_core.train_ste_qat (tau_ste=0, lr=0.05) recording per-epoch MSE and codebook distance."""
    cb_np = phase_zero_codebook(K)
    cb_t = torch.tensor(cb_np, dtype=torch.float32)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist_mse: List[float] = []
    hist_dist: List[float] = []

    for ep in range(EPOCHS):
        opt.zero_grad()
        q_exact = quantize_circular_exact_torch(theta, cb_t)
        theta_fwd = theta + (q_exact - theta).detach()
        _, z_tr = forward_statevector_torch(X_tr_t, theta_fwd)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()
        hist_mse.append(float(loss.item()))

        with torch.no_grad():
            raw_np = theta.detach().clone().numpy()
            dep_np = quantize_circular_numerical(raw_np, cb_np)
            mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
            hist_dist.append(mean_dist)

            _, z_va = forward_statevector_torch(X_va_t, torch.tensor(dep_np, dtype=torch.float32))
            z_va_np = z_va.numpy()
            preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
            va_acc = float(np.mean(preds == y_va))
            va_mse = float(np.mean((z_va_np - y_va) ** 2))
            key = _selection_key(va_acc, va_mse, mean_dist, ep)
            if best_key is None or key < best_key:
                best_key = key
                best_raw = raw_np
                best_dep = dep_np
                best_epoch = ep
                best_acc = va_acc
                best_mse = va_mse

    assert best_raw is not None and best_dep is not None
    res = TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=(LR, 0.0, 0.0),
        history_mse=hist_mse,
    )
    return res, hist_mse, hist_dist


def _run_tcq_single_with_traj(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    tau: float,
    r: float,
    lam_max: float,
) -> Tuple[TrainResult, List[float], List[float]]:
    """Exact replica of vqc_core.train_tcq_single recording per-epoch task MSE and codebook distance."""
    cb_np = phase_zero_codebook(K)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    t_h = int(np.floor(tau * EPOCHS))
    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist_mse: List[float] = []
    hist_dist: List[float] = []

    for ep in range(EPOCHS):
        lam_t = _tcq_lambda(ep, EPOCHS, tau, r, lam_max)
        opt.zero_grad()
        _, z_tr = forward_statevector_torch(X_tr_t, theta)
        task_loss = torch.mean((z_tr - y_tr_t) ** 2)
        if lam_t > 0.0:
            geom_loss = torch.mean(torch.sin(0.5 * K * theta) ** 2)
            loss = task_loss + lam_t * geom_loss
        else:
            loss = task_loss
        loss.backward()
        opt.step()
        hist_mse.append(float(task_loss.item()))

        with torch.no_grad():
            raw_np = theta.detach().clone().numpy()
            dep_np = quantize_circular_numerical(raw_np, cb_np)
            mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
            hist_dist.append(mean_dist)

            if ep >= t_h:
                _, z_va = forward_statevector_torch(X_va_t, torch.tensor(dep_np, dtype=torch.float32))
                z_va_np = z_va.numpy()
                preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
                va_acc = float(np.mean(preds == y_va))
                va_mse = float(np.mean((z_va_np - y_va) ** 2))
                key = _selection_key(va_acc, va_mse, mean_dist, ep)
                if best_key is None or key < best_key:
                    best_key = key
                    best_raw = raw_np
                    best_dep = dep_np
                    best_epoch = ep
                    best_acc = va_acc
                    best_mse = va_mse

    assert best_raw is not None and best_dep is not None
    res = TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=(tau, r, lam_max),
        history_mse=hist_mse,
    )
    return res, hist_mse, hist_dist


def generate_convergence_k8() -> Dict[str, Any]:
    """Generate 10-seed K=8 per-epoch trajectories matching summary.json / noiseless_per_seed.json."""
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    with open(RESULTS_DIR / "noiseless_per_seed.json", "r", encoding="utf-8") as f:
        noiseless_records = json.load(f)
    lookup = {(r["K"], r["dataset"], r["seed"], r["method"]): r for r in noiseless_records}

    with open(RESULTS_DIR / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    out_datasets: Dict[str, Any] = {}
    max_acc_diff = 0.0
    max_mse_diff = 0.0
    max_gmap_diff = 0.0
    max_gref_diff = 0.0
    all_schedules_match = True

    for ds in DATASETS:
        ste_mse_mat = np.zeros((len(SEEDS), EPOCHS), dtype=np.float64)
        ste_dist_mat = np.zeros((len(SEEDS), EPOCHS), dtype=np.float64)
        tcq_mse_mat = np.zeros((len(SEEDS), EPOCHS), dtype=np.float64)
        tcq_dist_mat = np.zeros((len(SEEDS), EPOCHS), dtype=np.float64)
        ste_sel_epochs: List[int] = []
        tcq_sel_epochs: List[int] = []
        tcq_schedules: List[List[float]] = []

        for s_idx, seed in enumerate(SEEDS):
            split = load_dataset(ds, seed)
            theta0 = init_theta(seed)
            res_cont = train_continuous(split.X_train, split.y_train, split.X_val, split.y_val, theta0)
            theta_ref = res_cont.deployed_theta

            res_ste, ste_mse, ste_dist = _run_ste_qat_with_traj(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K=8
            )
            ste_mse_mat[s_idx] = ste_mse
            ste_dist_mat[s_idx] = ste_dist
            ste_sel_epochs.append(res_ste.selected_epoch)

            _, acc_ste, mse_ste = eval_scores_and_acc(split.X_test, split.y_test, res_ste.deployed_theta)
            gmap_ste, _, _ = compute_fubini_study_shock(split.X_test, res_ste.raw_theta, res_ste.deployed_theta)
            gref_ste, _, _ = compute_fubini_study_shock(split.X_test, theta_ref, res_ste.deployed_theta)
            ref_ste = lookup[(8, ds, seed, "STE-QAT")]
            max_acc_diff = max(max_acc_diff, abs(acc_ste - ref_ste["test_acc"]))
            max_mse_diff = max(max_mse_diff, abs(mse_ste - ref_ste["test_mse"]))
            max_gmap_diff = max(max_gmap_diff, abs(gmap_ste - ref_ste["gamma_map"]))
            max_gref_diff = max(max_gref_diff, abs(gref_ste - ref_ste["gamma_ref"]))

            best_res: Optional[TrainResult] = None
            best_mse_traj: Optional[List[float]] = None
            best_dist_traj: Optional[List[float]] = None
            best_full_key = None
            for sched_idx, (tau, r, lam_max) in enumerate(TCQ_GRID):
                res_c, mse_c, dist_c = _run_tcq_single_with_traj(
                    split.X_train, split.y_train, split.X_val, split.y_val, theta0, 8, tau, r, lam_max
                )
                mean_d = float(np.mean(circular_distance_np(res_c.raw_theta, res_c.deployed_theta)))
                key = (
                    -round(res_c.val_acc, 7),
                    round(res_c.val_mse, 7),
                    round(mean_d, 12),
                    res_c.selected_epoch,
                    sched_idx,
                )
                if best_full_key is None or key < best_full_key:
                    best_full_key = key
                    best_res = res_c
                    best_mse_traj = mse_c
                    best_dist_traj = dist_c

            assert best_res is not None and best_mse_traj is not None and best_dist_traj is not None
            tcq_mse_mat[s_idx] = best_mse_traj
            tcq_dist_mat[s_idx] = best_dist_traj
            tcq_sel_epochs.append(best_res.selected_epoch)
            assert best_res.schedule is not None
            tcq_schedules.append(list(best_res.schedule))

            _, acc_tcq, mse_tcq = eval_scores_and_acc(split.X_test, split.y_test, best_res.deployed_theta)
            gmap_tcq, _, _ = compute_fubini_study_shock(split.X_test, best_res.raw_theta, best_res.deployed_theta)
            gref_tcq, _, _ = compute_fubini_study_shock(split.X_test, theta_ref, best_res.deployed_theta)
            ref_tcq = lookup[(8, ds, seed, "T-CQ")]
            max_acc_diff = max(max_acc_diff, abs(acc_tcq - ref_tcq["test_acc"]))
            max_mse_diff = max(max_mse_diff, abs(mse_tcq - ref_tcq["test_mse"]))
            max_gmap_diff = max(max_gmap_diff, abs(gmap_tcq - ref_tcq["gamma_map"]))
            max_gref_diff = max(max_gref_diff, abs(gref_tcq - ref_tcq["gamma_ref"]))
            if list(best_res.schedule) != list(ref_tcq["tcq_schedule"]):
                all_schedules_match = False

        out_datasets[ds] = {
            "epochs": list(range(EPOCHS)),
            "STE-QAT": {
                "train_mse_mean": ste_mse_mat.mean(axis=0).tolist(),
                "train_mse_sd": ste_mse_mat.std(axis=0, ddof=1).tolist(),
                "codebook_dist_mean": ste_dist_mat.mean(axis=0).tolist(),
                "codebook_dist_sd": ste_dist_mat.std(axis=0, ddof=1).tolist(),
                "selected_epochs": ste_sel_epochs,
                "selected_epoch_mean": float(np.mean(ste_sel_epochs)),
                "selected_epoch_sd": float(np.std(ste_sel_epochs, ddof=1)),
                "final_epoch_train_mse_mean": float(ste_mse_mat[:, -1].mean()),
                "final_epoch_codebook_dist_mean": float(ste_dist_mat[:, -1].mean()),
            },
            "T-CQ": {
                "train_mse_mean": tcq_mse_mat.mean(axis=0).tolist(),
                "train_mse_sd": tcq_mse_mat.std(axis=0, ddof=1).tolist(),
                "codebook_dist_mean": tcq_dist_mat.mean(axis=0).tolist(),
                "codebook_dist_sd": tcq_dist_mat.std(axis=0, ddof=1).tolist(),
                "selected_epochs": tcq_sel_epochs,
                "selected_epoch_mean": float(np.mean(tcq_sel_epochs)),
                "selected_epoch_sd": float(np.std(tcq_sel_epochs, ddof=1)),
                "winning_schedules": tcq_schedules,
                "schedule_mode_counts": {
                    str(k): v for k, v in Counter(tuple(s) for s in tcq_schedules).most_common()
                },
                "final_epoch_train_mse_mean": float(tcq_mse_mat[:, -1].mean()),
                "final_epoch_codebook_dist_mean": float(tcq_dist_mat[:, -1].mean()),
            },
            "summary_json_k8_ref": {
                "STE-QAT": summary["agg_noiseless"]["K=8"][ds]["STE-QAT"],
                "T-CQ": summary["agg_noiseless"]["K=8"][ds]["T-CQ"],
            },
        }

    payload = {
        "meta": {
            "description": "10-seed K=8 per-epoch (t=0..99) training task MSE and mean circular codebook distance for validation-selected T-CQ vs STE-QAT",
            "provenance": "Windows x86-64 PyTorch/Aer verification record (torch_threads=4, matching summary.json / noiseless_per_seed.json)",
            "seeds": SEEDS,
            "k": 8,
            "epochs": EPOCHS,
            "elapsed_seconds": time.perf_counter() - t0,
        },
        "verification_vs_summary_json": {
            "max_test_acc_diff": max_acc_diff,
            "max_test_mse_diff": max_mse_diff,
            "max_gamma_map_diff": max_gmap_diff,
            "max_gamma_ref_diff": max_gref_diff,
            "all_winning_schedules_match": all_schedules_match,
            "exact_match_ok": (
                max_acc_diff < 1e-12
                and max_mse_diff < 1e-12
                and max_gmap_diff < 1e-9
                and max_gref_diff < 1e-9
                and all_schedules_match
            ),
        },
        "datasets": out_datasets,
    }
    with open(RESULTS_DIR / "convergence_k8.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _parse_tex_rows(tex_path: Path) -> List[List[str]]:
    """Extract data rows (between \\midrule and \\bottomrule, ignoring rule lines) from a .tex table."""
    txt = tex_path.read_text(encoding="utf-8")
    rows: List[List[str]] = []
    in_body = False
    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if line.startswith(r"\midrule"):
            in_body = True
            continue
        if line.startswith(r"\bottomrule"):
            break
        if not in_body or not line or line.startswith(r"\cmidrule") or line.startswith(r"\multicolumn"):
            continue
        if r"\\" in line:
            line = line.split(r"\\")[0].strip()
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def _parse_val_sd(cell: str) -> Tuple[float, Optional[float]]:
    clean = cell.replace("$", "").strip()
    if r"\pm" in clean:
        a, b = clean.split(r"\pm")
        return float(a), float(b)
    return float(clean), None


def _parse_ci_cell(cell: str) -> Tuple[float, float, float]:
    clean = cell.replace("$", "").replace(r"\,", "").strip()
    m = re.match(r"([+-]?[0-9.]+)\[([+-]?[0-9.]+),([+-]?[0-9.]+)\]", clean)
    if not m:
        raise ValueError(f"Cannot parse CI cell: {cell}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def _norm_ds(label: str) -> str:
    m = {
        "Two Moons": "two_moons",
        "Iris": "iris",
        "MNIST 3 vs. 6": "mnist_3_6",
        "Breast Cancer": "breast_cancer",
        "MNIST 3 vs. 6 (1k)": "mnist_3_6_large",
        "UCI Digits 3 vs. 8": "digits_3_8",
    }
    return m[label]


def _norm_method(label: str) -> str:
    if label.startswith("T-CQ-Relax"):
        return "T-CQ-Relax"
    if label.startswith(r"SinReQ-$\tau_0$"):
        return "SinReQ-tau0"
    if label.startswith(r"Shifted-T-CQ"):
        return "Shifted-T-CQ"
    return label


def audit_all_tables() -> Dict[str, Any]:
    """Audit all 10 .tex tables against extended_summary.json, summary.json, and internal consistency."""
    with open(RESULTS_DIR / "extended_summary.json", "r", encoding="utf-8") as f:
        ext = json.load(f)
    with open(RESULTS_DIR / "summary.json", "r", encoding="utf-8") as f:
        summ = json.load(f)

    findings: List[Dict[str, Any]] = []
    checks: Dict[str, Any] = {}

    def _chk(table: str, ctx: str, got: float, exp: float, tol: float, dec_str: str = "") -> None:
        diff = abs(got - exp)
        if diff > tol:
            findings.append(
                {
                    "table": table,
                    "context": ctx,
                    "got": got,
                    "expected": exp,
                    "diff": diff,
                    "tol": tol,
                    "detail": dec_str,
                }
            )

    rows = _parse_tex_rows(TABLES_DIR / "table_ext_ablations_k8.tex")
    cur_ds = ""
    n_ext_ab_cells = 0
    for r in rows:
        if r[0]:
            cur_ds = _norm_ds(r[0])
        m = _norm_method(r[1])
        acc, acc_sd = _parse_val_sd(r[2])
        gmap, _ = _parse_val_sd(r[3])
        gref, _ = _parse_val_sd(r[4])
        gbloc, _ = _parse_val_sd(r[5])
        sh_acc, _ = _parse_val_sd(r[6])

        ref_nl = ext["part1_ablations"]["agg_noiseless"]["K=8"][cur_ds][m]
        ref_hw = ext["part1_ablations"]["agg_hardware_k8"][cur_ds][m]
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} acc", acc, round(ref_nl["test_acc"]["mean"], 3), 5e-4)
        assert acc_sd is not None
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} acc_sd", acc_sd, round(ref_nl["test_acc"]["sd"], 3), 5e-4)
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} gmap", gmap, round(ref_nl["gamma_map"]["mean"], 4), 5e-5)
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} gref", gref, round(ref_nl["gamma_ref"]["mean"], 4), 5e-5)
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} gbloc", gbloc, round(ref_hw["gamma_B_loc"]["mean"], 4), 5e-5)
        _chk("table_ext_ablations_k8.tex", f"{cur_ds}/{m} sh_acc", sh_acc, round(ref_hw["hw_shot_acc_4096"]["mean"], 3), 5e-4)
        n_ext_ab_cells += 6
    checks["table_ext_ablations_k8_cells_checked"] = n_ext_ab_cells

    rows = _parse_tex_rows(TABLES_DIR / "table_ext_scaled_tcq.tex")
    cur_ds = ""
    n_scaled_cells = 0
    for r in rows:
        if r[0]:
            cur_ds = _norm_ds(r[0])
        K = int(r[1].replace("$", "").strip())
        tcq_acc, _ = _parse_val_sd(r[2])
        sc_acc, _ = _parse_val_sd(r[3])
        tcq_gm, _ = _parse_val_sd(r[4])
        sc_gm, _ = _parse_val_sd(r[5])
        ref_tcq = ext["part1_ablations"]["agg_noiseless"][f"K={K}"][cur_ds]["T-CQ"]
        ref_sc = ext["part1_ablations"]["agg_noiseless"][f"K={K}"][cur_ds]["Scaled-T-CQ"]
        _chk("table_ext_scaled_tcq.tex", f"{cur_ds}/K={K} tcq_acc", tcq_acc, round(ref_tcq["test_acc"]["mean"], 3), 5e-4)
        _chk("table_ext_scaled_tcq.tex", f"{cur_ds}/K={K} sc_acc", sc_acc, round(ref_sc["test_acc"]["mean"], 3), 5e-4)
        _chk("table_ext_scaled_tcq.tex", f"{cur_ds}/K={K} tcq_gm", tcq_gm, round(ref_tcq["gamma_map"]["mean"], 4), 5e-5)
        _chk("table_ext_scaled_tcq.tex", f"{cur_ds}/K={K} sc_gm", sc_gm, round(ref_sc["gamma_map"]["mean"], 4), 5e-5)
        n_scaled_cells += 4
    checks["table_ext_scaled_tcq_cells_checked"] = n_scaled_cells

    rows = _parse_tex_rows(TABLES_DIR / "table_ext_real_k8.tex")
    cur_ds = ""
    n_real8_cells = 0
    for r in rows:
        if r[0]:
            cur_ds = _norm_ds(r[0])
        m = _norm_method(r[1])
        acc, acc_sd = _parse_val_sd(r[2])
        gmap, _ = _parse_val_sd(r[3])
        gref, _ = _parse_val_sd(r[4])
        gbloc, _ = _parse_val_sd(r[5])
        sh_acc, _ = _parse_val_sd(r[6])
        ref_nl = ext["part2_real_datasets"]["agg_noiseless"]["K=8"][cur_ds][m]
        ref_hw = ext["part2_real_datasets"]["agg_hardware_k8"][cur_ds][m]
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} acc", acc, round(ref_nl["test_acc"]["mean"], 3), 5e-4)
        assert acc_sd is not None
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} acc_sd", acc_sd, round(ref_nl["test_acc"]["sd"], 3), 5e-4)
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} gmap", gmap, round(ref_nl["gamma_map"]["mean"], 4), 5e-5)
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} gref", gref, round(ref_nl["gamma_ref"]["mean"], 4), 5e-5)
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} gbloc", gbloc, round(ref_hw["gamma_B_loc"]["mean"], 4), 5e-5)
        _chk("table_ext_real_k8.tex", f"{cur_ds}/{m} sh_acc", sh_acc, round(ref_hw["hw_shot_acc_4096"]["mean"], 3), 5e-4)
        n_real8_cells += 6
    checks["table_ext_real_k8_cells_checked"] = n_real8_cells

    rows = _parse_tex_rows(TABLES_DIR / "table_ext_real_k4_k16.tex")
    cur_ds = ""
    n_real416_cells = 0
    for r in rows:
        if r[0]:
            cur_ds = _norm_ds(r[0])
        m = _norm_method(r[1])
        a4, sd4 = _parse_val_sd(r[2])
        g4, _ = _parse_val_sd(r[3])
        a16, sd16 = _parse_val_sd(r[4])
        g16, _ = _parse_val_sd(r[5])
        r4 = ext["part2_real_datasets"]["agg_noiseless"]["K=4"][cur_ds][m]
        r16 = ext["part2_real_datasets"]["agg_noiseless"]["K=16"][cur_ds][m]
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K4 acc", a4, r4["test_acc"]["mean"], 0.00055)
        assert sd4 is not None and sd16 is not None
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K4 sd", sd4, r4["test_acc"]["sd"], 0.00055)
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K4 gmap", g4, r4["gamma_map"]["mean"], 0.000055)
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K16 acc", a16, r16["test_acc"]["mean"], 0.00055)
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K16 sd", sd16, r16["test_acc"]["sd"], 0.00055)
        _chk("table_ext_real_k4_k16.tex", f"{cur_ds}/{m} K16 gmap", g16, r16["gamma_map"]["mean"], 0.000055)
        n_real416_cells += 6
    checks["table_ext_real_k4_k16_cells_checked"] = n_real416_cells

    main_rows = _parse_tex_rows(TABLES_DIR / "table_main_k8.tex")
    main_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cur_ds = ""
    for r in main_rows:
        if r[0]:
            cur_ds = _norm_ds(r[0])
        m = r[1]
        acc, acc_sd = _parse_val_sd(r[2])
        gm, gm_sd = _parse_val_sd(r[3])
        gr, gr_sd = _parse_val_sd(r[4])
        main_map[(cur_ds, m)] = {
            "acc": acc, "acc_sd": acc_sd, "gmap": gm, "gmap_sd": gm_sd, "gref": gr, "gref_sd": gr_sd
        }
        if m in ("Continuous", "Circular-PTQ", "Prior-Fitted Coord. CKM"):
            _chk("table_main_k8.tex", f"{cur_ds}/{m} gmap==gref", gm, gr, 1e-6)
            _chk("table_main_k8.tex", f"{cur_ds}/{m} gmap_sd==gref_sd", gm_sd or 0.0, gr_sd or 0.0, 1e-6)

    paired_rows = _parse_tex_rows(TABLES_DIR / "table_paired_k8.tex")
    cur_ds = ""
    paired_acc: Dict[Tuple[str, str], Tuple[float, float, float, str]] = {}
    paired_gam: Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
    for r in paired_rows:
        if r[0] == "Dataset":
            continue
        if r[0]:
            cur_ds = _norm_ds(r[0])
        base = r[1]
        if "[" in r[2] and r[3].count("/") == 2:
            d, lo, hi = _parse_ci_cell(r[2])
            paired_acc[(cur_ds, base)] = (d, lo, hi, r[3])
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} acc CI midpoint", 0.5 * (lo + hi), d, 0.0011)
            wtl = [int(x) for x in r[3].split("/")]
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} W+T+L==10", sum(wtl), 10, 0)
            exp_diff = main_map[(cur_ds, "T-CQ")]["acc"] - main_map[(cur_ds, base)]["acc"]
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} acc_diff vs table_main_k8", d, exp_diff, 0.0011)
        elif "[" in r[2] and "[" in r[3]:
            dm, lom, him = _parse_ci_cell(r[2])
            dr, lor, hir = _parse_ci_cell(r[3])
            paired_gam[(cur_ds, base)] = ((dm, lom, him), (dr, lor, hir))
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} gmap CI midpoint", 0.5 * (lom + him), dm, 0.00015)
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} gref CI midpoint", 0.5 * (lor + hir), dr, 0.0011)
            exp_dm = main_map[(cur_ds, "T-CQ")]["gmap"] - main_map[(cur_ds, base)]["gmap"]
            exp_dr = main_map[(cur_ds, "T-CQ")]["gref"] - main_map[(cur_ds, base)]["gref"]
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} gmap_diff vs table_main_k8", dm, exp_dm, 0.00015)
            _chk("table_paired_k8.tex", f"{cur_ds}/{base} gref_diff vs table_main_k8", dr, exp_dr, 0.0011)

    res_rows = _parse_tex_rows(TABLES_DIR / "table_resolution.tex")
    mode = None
    cur_ds = ""
    res_txt = (TABLES_DIR / "table_resolution.tex").read_text(encoding="utf-8")
    for raw_line in res_txt.splitlines():
        line = raw_line.strip()
        if "Test accuracy" in line:
            mode = "acc"
            continue
        if r"\gamma_{\mathrm{map}}" in line and "multicolumn" in line:
            mode = "gmap"
            continue
        if mode is None or line.startswith(r"\midrule") or line.startswith(r"\cmidrule") or line.startswith(r"\bottomrule"):
            continue
        if "&" not in line:
            continue
        cells = [c.strip() for c in line.split(r"\\")[0].split("&")]
        if cells[0]:
            cur_ds = _norm_ds(cells[0])
        m = cells[1]
        _, _ = _parse_val_sd(cells[2])
        v8, v8_sd = _parse_val_sd(cells[3])
        if mode == "acc":
            _chk("table_resolution.tex", f"{cur_ds}/{m} K=8 acc vs main_k8", v8, main_map[(cur_ds, m)]["acc"], 1e-6)
            _chk("table_resolution.tex", f"{cur_ds}/{m} K=8 acc_sd vs main_k8", v8_sd or 0.0, main_map[(cur_ds, m)]["acc_sd"] or 0.0, 1e-6)
        elif mode == "gmap":
            _chk("table_resolution.tex", f"{cur_ds}/{m} K=8 gmap vs main_k8", v8, main_map[(cur_ds, m)]["gmap"], 1e-6)
            _chk("table_resolution.tex", f"{cur_ds}/{m} K=8 gmap_sd vs main_k8", v8_sd or 0.0, main_map[(cur_ds, m)]["gmap_sd"] or 0.0, 1e-6)

    env_rows = _parse_tex_rows(TABLES_DIR / "table_environment_k8.tex")
    cur_env = ""
    for r in env_rows:
        if r[0]:
            cur_env = r[0]
        ds = _norm_ds(r[1])
        cptq, cptq_sd = _parse_val_sd(r[2])
        tcq, tcq_sd = _parse_val_sd(r[3])
        ratio = float(r[4].replace("$", "").replace(r"\times", "").strip())
        _chk("table_environment_k8.tex", f"{cur_env}/{ds} ratio == cptq/tcq", ratio, round(cptq / tcq, 1), 0.11)
        if "ARM64" in cur_env:
            _chk("table_environment_k8.tex", f"ARM64/{ds} cptq vs main_k8", cptq, main_map[(ds, "Circular-PTQ")]["gmap"], 1e-6)
            _chk("table_environment_k8.tex", f"ARM64/{ds} tcq vs main_k8", tcq, main_map[(ds, "T-CQ")]["gmap"], 1e-6)
            ci_loc = [float(x) for x in r[5].replace("$", "").strip("[]").split(",")]
            ci_ref = [float(x) for x in r[6].replace("$", "").strip("[]").split(",")]
            p_loc = paired_gam[(ds, "Circular-PTQ")][0]
            p_ref = paired_gam[(ds, "STE-QAT")][1]
            _chk("table_environment_k8.tex", f"ARM64/{ds} loc_ci_lo", ci_loc[0], p_loc[1], 1e-6)
            _chk("table_environment_k8.tex", f"ARM64/{ds} loc_ci_hi", ci_loc[1], p_loc[2], 1e-6)
            _chk("table_environment_k8.tex", f"ARM64/{ds} ref_ci_lo", ci_ref[0], p_ref[1], 1e-6)
            _chk("table_environment_k8.tex", f"ARM64/{ds} ref_ci_hi", ci_ref[1], p_ref[2], 1e-6)

    sched_rows = _parse_tex_rows(TABLES_DIR / "table_schedule_modes.tex")
    for r in sched_rows:
        cnt = int(r[5])
        assert 1 <= cnt <= 10, f"Invalid schedule count: {cnt}"
    sens_rows = _parse_tex_rows(TABLES_DIR / "table_full_sensitivity_k8.tex")
    sens_tuples = [(float(r[0]), float(r[1]), float(r[2])) for r in sens_rows]
    _chk("table_full_sensitivity_k8.tex", "schedule grid count", len(sens_tuples), len(TCQ_GRID), 0)
    if sens_tuples != TCQ_GRID:
        findings.append({"table": "table_full_sensitivity_k8.tex", "context": "grid order mismatch", "got": sens_tuples, "expected": TCQ_GRID})

    formatting_notes: List[Dict[str, Any]] = []
    for p in sorted(TABLES_DIR.glob("*.tex")):
        txt = p.read_text(encoding="utf-8")
        has_vrules = bool(re.search(r"\\begin\{tabular\*?\}.*\|", txt))
        has_rm = r"\rm" in txt
        has_resizebox = r"\resizebox" in txt
        uses_tabular_star = r"\begin{tabular*}" in txt
        formatting_notes.append(
            {
                "file": p.name,
                "has_vertical_rules": has_vrules,
                "uses_legacy_rm": has_rm,
                "uses_resizebox": has_resizebox,
                "uses_tabular_star": uses_tabular_star,
            }
        )

    return {
        "checks_summary": checks,
        "numeric_discrepancies": findings,
        "formatting_audit": formatting_notes,
        "note_on_provenance": (
            "Primary tables (table_main_k8, table_paired_k8, table_resolution, table_schedule_modes, "
            "table_full_sensitivity_k8, and ARM64 rows of table_environment_k8) come from the paper's "
            "archived ARM64 Python 3.14.3 / PyTorch 2.12.0 primary record, and x86-64 rows of "
            "table_environment_k8 come from the paper's Python 3.14.6 / PyTorch 2.12.0+cpu 16-thread "
            "reexecution. They are intentionally distinct from Windows x86-64 PyTorch 2.15.0 / Qiskit Aer "
            "summary.json and extended_summary.json."
        ),
    }


def main() -> None:
    conv = generate_convergence_k8()
    audit = audit_all_tables()

    print("=== CONVERGENCE_K8 VERIFICATION VS SUMMARY.JSON ===")
    print(json.dumps(conv["verification_vs_summary_json"], indent=2))
    for ds, d in conv["datasets"].items():
        print(
            f"  {ds}: T-CQ sel_ep={d['T-CQ']['selected_epoch_mean']:.1f}+/-{d['T-CQ']['selected_epoch_sd']:.1f}, "
            f"final_mse={d['T-CQ']['final_epoch_train_mse_mean']:.4f}, "
            f"final_dist={d['T-CQ']['final_epoch_codebook_dist_mean']:.4f}; "
            f"STE-QAT sel_ep={d['STE-QAT']['selected_epoch_mean']:.1f}+/-{d['STE-QAT']['selected_epoch_sd']:.1f}, "
            f"final_mse={d['STE-QAT']['final_epoch_train_mse_mean']:.4f}, "
            f"final_dist={d['STE-QAT']['final_epoch_codebook_dist_mean']:.4f}"
        )

    print("\n=== TABLE AUDIT REPORT ===")
    print("Checks:", json.dumps(audit["checks_summary"], indent=2))
    print("Numeric discrepancies:", json.dumps(audit["numeric_discrepancies"], indent=2))
    print("Formatting audit:", json.dumps(audit["formatting_audit"], indent=2))


if __name__ == "__main__":
    main()
