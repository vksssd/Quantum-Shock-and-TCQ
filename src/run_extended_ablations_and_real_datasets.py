"""Extended baselines, ablations, and real-dataset validations for T-CQ."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import torch
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from aer_hardware import HardwareEmulator, compute_bures_shock_and_verify, get_fake_backend
from aer_noiseless import aer_statevector_eval, verify_pytorch_vs_aer, verify_theorems_pure
from datasets import (
    SEEDS,
    SplitData,
    _load_mnist_3_6_pool,
    _minmax_pi_scale,
    _stratified_60_15_25,
    load_dataset,
)
from vqc_core import (
    EPOCHS,
    LR,
    N_PARAMS,
    TCQ_GRID,
    TrainResult,
    _selection_key,
    _tcq_lambda,
    circular_distance_np,
    circular_relaxation,
    compute_fubini_study_shock,
    eval_scores_and_acc,
    forward_statevector_torch,
    init_theta,
    phase_zero_codebook,
    quantize_circular_exact_torch,
    quantize_circular_numerical,
    quantize_euclidean_unwrapped,
    train_continuous,
    train_ste_qat,
    train_ste_qat_11,
    train_tcq_grid,
    wrap_angle_np,
    wrap_angle_torch,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
K_LIST = (4, 8, 16)
PART1_DATASETS = ("two_moons", "iris", "mnist_3_6")
PART2_DATASETS = ("breast_cancer", "mnist_3_6_large", "digits_3_8")


def shifted_codebook(K: int) -> np.ndarray:
    """Half-cell shifted uniform codebook C_K^{(pi/K)} in [-pi, pi)."""
    j = np.arange(K, dtype=np.float64)
    return wrap_angle_np(np.pi / K + 2.0 * np.pi * j / K)


def load_real_dataset(name: str, seed: int) -> SplitData:
    """Load real-world datasets with strict train-fold PCA-4 and [0, pi] scaling."""
    if name == "breast_cancer":
        bc = load_breast_cancer()
        X = np.asarray(bc.data, dtype=np.float32)
        y = np.where(bc.target == 0, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        scaler = StandardScaler()
        X_tr_std = scaler.fit_transform(X_tr)
        X_va_std = scaler.transform(X_va)
        X_te_std = scaler.transform(X_te)
        pca = PCA(n_components=4, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr_std)
        X_va_p = pca.transform(X_va_std)
        X_te_p = pca.transform(X_te_std)
        X_tr_s, X_va_s, X_te_s = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(
            X_tr_s.astype(np.float32),
            y_tr,
            X_va_s.astype(np.float32),
            y_va,
            X_te_s.astype(np.float32),
            y_te,
            "sklearn_breast_cancer_569_std_pca4",
        )

    if name == "mnist_3_6_large":
        X_3, X_6, src = _load_mnist_3_6_pool()
        rng = np.random.default_rng(seed)
        n_per_class = min(500, len(X_3), len(X_6))
        idx_3 = rng.choice(len(X_3), size=n_per_class, replace=False)
        idx_6 = rng.choice(len(X_6), size=n_per_class, replace=False)
        X_sub = np.vstack([X_3[idx_3], X_6[idx_6]]) / 255.0
        y_sub = np.concatenate(
            [
                np.full(n_per_class, -1.0, dtype=np.float32),
                np.full(n_per_class, 1.0, dtype=np.float32),
            ]
        )
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X_sub, y_sub, seed)
        pca = PCA(n_components=4, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr)
        X_va_p = pca.transform(X_va)
        X_te_p = pca.transform(X_te)
        X_tr_s, X_va_s, X_te_s = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(
            X_tr_s.astype(np.float32),
            y_tr,
            X_va_s.astype(np.float32),
            y_va,
            X_te_s.astype(np.float32),
            y_te,
            f"{src}_1000_pca4",
        )

    if name == "digits_3_8":
        dg = load_digits()
        mask = (dg.target == 3) | (dg.target == 8)
        X = np.asarray(dg.data[mask], dtype=np.float32) / 16.0
        y = np.where(dg.target[mask] == 3, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        pca = PCA(n_components=4, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr)
        X_va_p = pca.transform(X_va)
        X_te_p = pca.transform(X_te)
        X_tr_s, X_va_s, X_te_s = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(
            X_tr_s.astype(np.float32),
            y_tr,
            X_va_s.astype(np.float32),
            y_va,
            X_te_s.astype(np.float32),
            y_te,
            "sklearn_digits_3_vs_8_357_pca4",
        )

    raise ValueError(f"Unknown real dataset: {name}")


def _train_periodic_schedule(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    cb_np: np.ndarray,
    lam_schedule: List[float],
    t_h: int,
    phase_shift: float = 0.0,
    sched_tag: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> TrainResult:
    """Generic periodic-well QAT trainer supporting delayed ramp, constant SinReQ, and phase shift."""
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
    hist = []

    for ep in range(EPOCHS):
        lam_t = lam_schedule[ep]
        opt.zero_grad()
        _, z_tr = forward_statevector_torch(X_tr_t, theta)
        task_loss = torch.mean((z_tr - y_tr_t) ** 2)
        if lam_t > 0.0:
            geom_loss = torch.mean(torch.sin(0.5 * K * (theta - phase_shift)) ** 2)
            loss = task_loss + lam_t * geom_loss
        else:
            loss = task_loss
        loss.backward()
        opt.step()
        hist.append(float(task_loss.item()))

        if ep >= t_h:
            with torch.no_grad():
                raw_np = theta.detach().clone().numpy()
                dep_np = quantize_circular_numerical(raw_np, cb_np)
                _, z_va = forward_statevector_torch(
                    X_va_t, torch.tensor(dep_np, dtype=torch.float32)
                )
                z_va_np = z_va.numpy()
                preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
                va_acc = float(np.mean(preds == y_va))
                va_mse = float(np.mean((z_va_np - y_va) ** 2))
                mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
                key = _selection_key(va_acc, va_mse, mean_dist, ep)
                if best_key is None or key < best_key:
                    best_key = key
                    best_raw = raw_np
                    best_dep = dep_np
                    best_epoch = ep
                    best_acc = va_acc
                    best_mse = va_mse

    assert best_raw is not None and best_dep is not None
    return TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=sched_tag,
        history_mse=hist,
    )


def _select_best_candidate(candidates: List[TrainResult]) -> Tuple[TrainResult, int]:
    """Select best TrainResult using paper lexicographic key + candidate order tie-breaker."""
    best_res: Optional[TrainResult] = None
    best_idx = 0
    best_key = None
    for idx, res in enumerate(candidates):
        mean_dist = float(np.mean(circular_distance_np(res.raw_theta, res.deployed_theta)))
        key = (
            -round(res.val_acc, 7),
            round(res.val_mse, 7),
            round(mean_dist, 12),
            res.selected_epoch,
            idx,
        )
        if best_key is None or key < best_key:
            best_key = key
            best_res = res
            best_idx = idx
    assert best_res is not None
    return best_res, best_idx


def train_sinreq_tau0(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
) -> Tuple[TrainResult, str]:
    """SinReQ-tau0: 6-candidate immediate periodic QAT (3 tau=0 ramps + 3 constant weights)."""
    cb_np = phase_zero_codebook(K)
    candidates: List[TrainResult] = []
    tags: List[str] = []

    for lam_max in (0.1, 0.3, 0.6):
        sched = [_tcq_lambda(t, EPOCHS, 0.0, 5.0, lam_max) for t in range(EPOCHS)]
        candidates.append(
            _train_periodic_schedule(
                X_tr,
                y_tr,
                X_va,
                y_va,
                theta0,
                K,
                cb_np,
                sched,
                t_h=0,
                phase_shift=0.0,
                sched_tag=(0.0, 5.0, lam_max),
            )
        )
        tags.append(f"ramp(0.0,5.0,{lam_max})")

    for lam_const in (0.1, 0.3, 0.6):
        sched = [lam_const] * EPOCHS
        candidates.append(
            _train_periodic_schedule(
                X_tr,
                y_tr,
                X_va,
                y_va,
                theta0,
                K,
                cb_np,
                sched,
                t_h=0,
                phase_shift=0.0,
                sched_tag=(0.0, 0.0, lam_const),
            )
        )
        tags.append(f"const({lam_const})")

    best_res, best_idx = _select_best_candidate(candidates)
    return best_res, tags[best_idx]


def train_scaled_tcq(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
) -> TrainResult:
    """Scaled-T-CQ: curvature-normalized TCQ_GRID with lam_max(K) = lam_max^(8) * (8/K)^2."""
    cb_np = phase_zero_codebook(K)
    scale = (8.0 / float(K)) ** 2
    candidates: List[TrainResult] = []
    for tau, r, lam_max_8 in TCQ_GRID:
        lam_scaled = lam_max_8 * scale
        t_h = int(np.floor(tau * EPOCHS))
        sched = [_tcq_lambda(t, EPOCHS, tau, r, lam_scaled) for t in range(EPOCHS)]
        candidates.append(
            _train_periodic_schedule(
                X_tr,
                y_tr,
                X_va,
                y_va,
                theta0,
                K,
                cb_np,
                sched,
                t_h=t_h,
                phase_shift=0.0,
                sched_tag=(tau, r, lam_scaled),
            )
        )
    best_res, _ = _select_best_candidate(candidates)
    return best_res


def train_shifted_tcq(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
) -> TrainResult:
    """Shifted-T-CQ: 11-schedule TCQ_GRID with half-cell shift phi = pi/K."""
    cb_np = shifted_codebook(K)
    phi = float(np.pi / K)
    candidates: List[TrainResult] = []
    for tau, r, lam_max in TCQ_GRID:
        t_h = int(np.floor(tau * EPOCHS))
        sched = [_tcq_lambda(t, EPOCHS, tau, r, lam_max) for t in range(EPOCHS)]
        candidates.append(
            _train_periodic_schedule(
                X_tr,
                y_tr,
                X_va,
                y_va,
                theta0,
                K,
                cb_np,
                sched,
                t_h=t_h,
                phase_shift=phi,
                sched_tag=(tau, r, lam_max),
            )
        )
    best_res, _ = _select_best_candidate(candidates)
    return best_res


def train_bhattacharjee_stochqat(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    seed: int,
) -> TrainResult:
    """Bhattacharjee-StochQAT: annealed circular-Boltzmann stochastic STE-QAT on C_K."""
    cb_np = phase_zero_codebook(K)
    cb_t = torch.tensor(cb_np, dtype=torch.float32)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    delta_half_sq = float((np.pi / K) ** 2)
    gen = torch.Generator().manual_seed(seed + 70000 + 1000 * K)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist = []

    for ep in range(EPOCHS):
        T_t = 2.0 * ((0.05 / 2.0) ** (ep / float(EPOCHS - 1)))
        denom = T_t * delta_half_sq
        opt.zero_grad()
        with torch.no_grad():
            diff = wrap_angle_torch(theta.unsqueeze(-1) - cb_t.unsqueeze(0))
            logits = -(diff ** 2) / denom
            probs = torch.softmax(logits, dim=-1)
            j_tilde = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            q_sample = cb_t[j_tilde]
        theta_fwd = theta + (q_sample - theta).detach()
        _, z_tr = forward_statevector_torch(X_tr_t, theta_fwd)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()
        hist.append(float(loss.item()))

        with torch.no_grad():
            raw_np = theta.detach().clone().numpy()
            dep_np = quantize_circular_numerical(raw_np, cb_np)
            _, z_va = forward_statevector_torch(
                X_va_t, torch.tensor(dep_np, dtype=torch.float32)
            )
            z_va_np = z_va.numpy()
            preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
            va_acc = float(np.mean(preds == y_va))
            va_mse = float(np.mean((z_va_np - y_va) ** 2))
            mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
            key = _selection_key(va_acc, va_mse, mean_dist, ep)
            if best_key is None or key < best_key:
                best_key = key
                best_raw = raw_np
                best_dep = dep_np
                best_epoch = ep
                best_acc = va_acc
                best_mse = va_mse

    assert best_raw is not None and best_dep is not None
    return TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=(2.0, 0.05, float(K)),
        history_mse=hist,
    )


def _riemannian_kmeans_s1(theta_np: np.ndarray, K: int, max_iter: int = 100, tol: float = 1e-7) -> np.ndarray:
    """Algorithm 1 from theory.pdf: Farthest-first init + Riemannian K-Means on S^1."""
    th_w = wrap_angle_np(np.asarray(theta_np, dtype=np.float64))
    centers = np.zeros(K, dtype=np.float64)
    centers[0] = th_w[0]
    for k in range(1, K):
        dists_prev = np.abs(wrap_angle_np(th_w[:, None] - centers[:k][None, :]))
        min_d = np.min(dists_prev, axis=1)
        i_star = int(np.argmax(min_d))
        centers[k] = th_w[i_star]

    for _ in range(max_iter):
        dists = np.abs(wrap_angle_np(th_w[:, None] - centers[None, :]))
        assign = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for k in range(K):
            mask = assign == k
            if np.any(mask):
                s_sum = float(np.mean(np.sin(th_w[mask])))
                c_sum = float(np.mean(np.cos(th_w[mask])))
                if s_sum == 0.0 and c_sum == 0.0:
                    new_centers[k] = 0.0
                else:
                    new_centers[k] = float(np.arctan2(s_sum, c_sum))
        shift = float(np.max(np.abs(wrap_angle_np(new_centers - centers))))
        centers = new_centers
        if shift < tol:
            break
    return centers


def train_theory_riemannian_tcq(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
) -> Tuple[TrainResult, np.ndarray]:
    """Theory-Riemannian-TCQ (theory.pdf Algs. 1-2: tau=0.6, r=5, lam_max=0.2, beta=0.5)."""
    tau = 0.6
    r = 5.0
    lam_max = 0.2
    beta = 0.5
    t_h = int(np.floor(tau * EPOCHS))  # 60

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    C_learned: Optional[np.ndarray] = None
    C_t: Optional[torch.Tensor] = None

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist = []

    for ep in range(EPOCHS):
        if ep == t_h:
            with torch.no_grad():
                C_learned = _riemannian_kmeans_s1(theta.detach().numpy(), K)
                C_t = torch.tensor(C_learned, dtype=torch.float32)

        opt.zero_grad()
        _, z_tr = forward_statevector_torch(X_tr_t, theta)
        task_loss = torch.mean((z_tr - y_tr_t) ** 2)

        if ep >= t_h:
            assert C_t is not None and C_learned is not None
            lam_t = lam_max * (1.0 - np.exp(-r * (ep - t_h) / float((1.0 - tau) * EPOCHS)))
            diff_c = wrap_angle_torch(theta.unsqueeze(-1) - C_t.unsqueeze(0))
            min_sq = torch.min(diff_c ** 2, dim=-1).values
            geom_loss = torch.mean(min_sq)
            loss = task_loss + lam_t * geom_loss
        else:
            loss = task_loss

        loss.backward()
        opt.step()
        hist.append(float(task_loss.item()))

        if ep >= t_h:
            assert C_t is not None and C_learned is not None
            with torch.no_grad():
                c_star = quantize_circular_exact_torch(theta, C_t)
                arc = wrap_angle_torch(c_star - theta)
                theta.copy_(wrap_angle_torch(theta + beta * arc))

                raw_np = theta.detach().clone().numpy()
                dep_np = quantize_circular_numerical(raw_np, C_learned)
                _, z_va = forward_statevector_torch(
                    X_va_t, torch.tensor(dep_np, dtype=torch.float32)
                )
                z_va_np = z_va.numpy()
                preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
                va_acc = float(np.mean(preds == y_va))
                va_mse = float(np.mean((z_va_np - y_va) ** 2))
                mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
                key = _selection_key(va_acc, va_mse, mean_dist, ep)
                if best_key is None or key < best_key:
                    best_key = key
                    best_raw = raw_np
                    best_dep = dep_np
                    best_epoch = ep
                    best_acc = va_acc
                    best_mse = va_mse

    assert best_raw is not None and best_dep is not None and C_learned is not None
    return (
        TrainResult(
            raw_theta=best_raw,
            deployed_theta=best_dep,
            selected_epoch=best_epoch,
            val_acc=best_acc,
            val_mse=best_mse,
            schedule=(tau, r, lam_max),
            history_mse=hist,
        ),
        C_learned,
    )


def _evaluate_method_noiseless(
    part: str,
    K: int,
    ds: str,
    seed: int,
    m_name: str,
    th_raw: np.ndarray,
    th_dep: np.ndarray,
    theta_ref: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    z_ref_pt: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute noiseless PyTorch metrics, theorem checks, and Aer statevector cross-check."""
    z_dep_pt, acc_dep, mse_dep = eval_scores_and_acc(X_te, y_te, th_dep)
    gamma_map, infid_map, _ = compute_fubini_study_shock(X_te, th_raw, th_dep)
    gamma_ref, infid_ref, _ = compute_fubini_study_shock(X_te, theta_ref, th_dep)
    gamma_drift, _, _ = compute_fubini_study_shock(X_te, theta_ref, th_raw)
    mink_ok = bool(np.sqrt(gamma_ref) <= (np.sqrt(gamma_drift) + np.sqrt(gamma_map) + 1e-7))
    thm_chk = verify_theorems_pure(z_ref_pt, z_dep_pt, gamma_ref, infid_ref)

    aer_chk = verify_pytorch_vs_aer(X_te, y_te, th_raw, th_dep)

    rec: Dict[str, Any] = {
        "part": part,
        "K": K,
        "dataset": ds,
        "seed": seed,
        "method": m_name,
        "test_acc": acc_dep,
        "test_mse": mse_dep,
        "gamma_map": gamma_map,
        "gamma_ref": gamma_ref,
        "gamma_drift": gamma_drift,
        "minkowski_ok": mink_ok,
        "prop1_pure_ok": thm_chk["prop1_ok"],
        "thm1_pure_ok": thm_chk["thm1_ok"],
        "cor1_pure_ok": thm_chk["cor1_all_ok"],
    }
    if extra:
        rec.update(extra)

    aer_rec = {"part": part, "K": K, "dataset": ds, "seed": seed, "method": m_name, **aer_chk}
    return rec, aer_rec


def _run_hardware_k8(
    hw_emu: HardwareEmulator,
    part: str,
    ds: str,
    seed: int,
    X_te: np.ndarray,
    y_te: np.ndarray,
    theta_ref: np.ndarray,
    methods_raw_dep: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run FakeManilaV2 density-matrix and 4096-shot emulation at K=8 with parameter caching."""
    dm_cache: Dict[bytes, Tuple[list, np.ndarray]] = {}
    shot_cache: Dict[bytes, np.ndarray] = {}
    ideal_cache: Dict[bytes, np.ndarray] = {}

    def get_dm(th_vec: np.ndarray):
        key_b = np.asarray(th_vec, dtype=np.float32).tobytes()
        if key_b not in dm_cache:
            dm_cache[key_b] = hw_emu.run_density_matrix(X_te, th_vec)
        return dm_cache[key_b]

    def get_shots(th_vec: np.ndarray):
        key_b = np.asarray(th_vec, dtype=np.float32).tobytes()
        if key_b not in shot_cache:
            shot_cache[key_b] = hw_emu.run_shots(X_te, th_vec, shots=4096)
        return shot_cache[key_b]

    def get_ideal_z(th_vec: np.ndarray):
        key_b = np.asarray(th_vec, dtype=np.float32).tobytes()
        if key_b not in ideal_cache:
            _, z_ideal = aer_statevector_eval(X_te, th_vec)
            ideal_cache[key_b] = z_ideal
        return ideal_cache[key_b]

    dms_ref_hw, z_ref_hw = get_dm(theta_ref)
    dm_rows: List[Dict[str, Any]] = []
    shot_rows: List[Dict[str, Any]] = []

    for m_name, (th_raw, th_dep) in methods_raw_dep.items():
        dms_raw_hw, z_raw_hw = get_dm(th_raw)
        dms_dep_hw, z_dep_hw = get_dm(th_dep)

        bures_loc = compute_bures_shock_and_verify(dms_raw_hw, z_raw_hw, dms_dep_hw, z_dep_hw)
        bures_ref = compute_bures_shock_and_verify(dms_ref_hw, z_ref_hw, dms_dep_hw, z_dep_hw)

        z_dep_ideal = get_ideal_z(th_dep)
        preds_hw_exact = np.where(z_dep_hw >= 0.0, 1.0, -1.0)
        preds_ideal = np.where(z_dep_ideal >= 0.0, 1.0, -1.0)

        dm_rows.append(
            {
                "part": part,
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

        z_hw_shots = get_shots(th_dep)
        preds_hw_shots = np.where(z_hw_shots >= 0.0, 1.0, -1.0)
        shot_rows.append(
            {
                "part": part,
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

    return dm_rows, shot_rows


def _tcq_relax_pair(
    raw_tcq: np.ndarray, dep_tcq: np.ndarray, cb_np: np.ndarray, X_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Apply Lemma 1 circular relaxation (S=3, alpha=0.5) and compute exact diagnostics."""
    theta_rel = circular_relaxation(raw_tcq, cb_np, alpha=0.5, steps=3)
    dep_rel = quantize_circular_numerical(theta_rel, cb_np)
    d_raw = circular_distance_np(raw_tcq, dep_tcq)
    d_rel = circular_distance_np(theta_rel, dep_rel)
    nonzero_mask = d_raw > 1e-6
    if np.any(nonzero_mask):
        ratios = d_rel[nonzero_mask] / d_raw[nonzero_mask]
        max_ratio = float(np.max(ratios))
        mean_ratio = float(np.mean(ratios))
    else:
        max_ratio = 0.125
        mean_ratio = 0.125
    gamma_map_from_raw, _, _ = compute_fubini_study_shock(X_te, raw_tcq, dep_rel)
    extra = {
        "relax_same_as_tcq_dep": bool(np.allclose(dep_rel, dep_tcq, atol=1e-7)),
        "relax_max_ratio": max_ratio,
        "relax_mean_ratio": mean_ratio,
        "relax_gamma_map_from_raw": gamma_map_from_raw,
    }
    return theta_rel, dep_rel, extra


def _run_seed_worker(args: Tuple[int, Tuple[int, ...], int]) -> Dict[str, Any]:
    """Execute Part 1 (ablations) and Part 2 (real datasets) for one seed."""
    seed, k_list, torch_threads = args
    torch.set_num_threads(torch_threads)
    t_seed = time.perf_counter()

    backend, backend_name = get_fake_backend()
    hw_emu = HardwareEmulator(backend=backend, backend_name=backend_name, seed_transpiler=42)

    noiseless_rows: List[Dict[str, Any]] = []
    aer_rows: List[Dict[str, Any]] = []
    hw_dm_rows: List[Dict[str, Any]] = []
    hw_shot_rows: List[Dict[str, Any]] = []
    split_shapes: Dict[str, Any] = {}

    theta0 = init_theta(seed)

    for ds in PART1_DATASETS:
        split = load_dataset(ds, seed)
        split_shapes[ds] = {
            "n_train": int(len(split.X_train)),
            "n_val": int(len(split.X_val)),
            "n_test": int(len(split.X_test)),
            "source_info": split.source_info,
        }
        res_cont = train_continuous(
            split.X_train, split.y_train, split.X_val, split.y_val, theta0
        )
        theta_ref = res_cont.deployed_theta
        z_ref_pt, _, _ = eval_scores_and_acc(split.X_test, split.y_test, theta_ref)

        for K in k_list:
            cb = phase_zero_codebook(K)
            methods_raw_dep: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            extras: Dict[str, Dict[str, Any]] = {}

            methods_raw_dep["Continuous"] = (theta_ref, theta_ref)

            res_tcq = train_tcq_grid(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["T-CQ"] = (res_tcq.raw_theta, res_tcq.deployed_theta)
            extras["T-CQ"] = {"schedule": list(res_tcq.schedule)}

            res_sinreq, sinreq_tag = train_sinreq_tau0(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["SinReQ-tau0"] = (res_sinreq.raw_theta, res_sinreq.deployed_theta)
            extras["SinReQ-tau0"] = {"schedule_tag": sinreq_tag}

            if K == 8:
                methods_raw_dep["Scaled-T-CQ"] = (res_tcq.raw_theta, res_tcq.deployed_theta)
                extras["Scaled-T-CQ"] = {"schedule": list(res_tcq.schedule)}
            else:
                res_scaled = train_scaled_tcq(
                    split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
                )
                methods_raw_dep["Scaled-T-CQ"] = (res_scaled.raw_theta, res_scaled.deployed_theta)
                extras["Scaled-T-CQ"] = {"schedule": list(res_scaled.schedule)}

            res_bhatt = train_bhattacharjee_stochqat(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K, seed
            )
            methods_raw_dep["Bhattacharjee-StochQAT"] = (
                res_bhatt.raw_theta,
                res_bhatt.deployed_theta,
            )

            res_riem, C_learned = train_theory_riemannian_tcq(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["Theory-Riemannian-TCQ"] = (
                res_riem.raw_theta,
                res_riem.deployed_theta,
            )
            extras["Theory-Riemannian-TCQ"] = {
                "riem_mean_dist": float(
                    np.mean(circular_distance_np(res_riem.raw_theta, res_riem.deployed_theta))
                ),
                "riem_n_anchors": int(len(C_learned)),
            }

            th_rel, dep_rel, rel_extra = _tcq_relax_pair(
                res_tcq.raw_theta, res_tcq.deployed_theta, cb, split.X_test
            )
            methods_raw_dep["T-CQ-Relax"] = (th_rel, dep_rel)
            extras["T-CQ-Relax"] = rel_extra

            res_shift = train_shifted_tcq(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["Shifted-T-CQ"] = (res_shift.raw_theta, res_shift.deployed_theta)
            extras["Shifted-T-CQ"] = {"schedule": list(res_shift.schedule)}

            for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                rec, aer_rec = _evaluate_method_noiseless(
                    "ablations",
                    K,
                    ds,
                    seed,
                    m_name,
                    th_raw,
                    th_dep,
                    theta_ref,
                    split.X_test,
                    split.y_test,
                    z_ref_pt,
                    extras.get(m_name),
                )
                noiseless_rows.append(rec)
                aer_rows.append(aer_rec)

            if K == 8:
                dm_r, sh_r = _run_hardware_k8(
                    hw_emu,
                    "ablations",
                    ds,
                    seed,
                    split.X_test,
                    split.y_test,
                    theta_ref,
                    methods_raw_dep,
                )
                hw_dm_rows.extend(dm_r)
                hw_shot_rows.extend(sh_r)

    for ds in PART2_DATASETS:
        split = load_real_dataset(ds, seed)
        split_shapes[ds] = {
            "n_train": int(len(split.X_train)),
            "n_val": int(len(split.X_val)),
            "n_test": int(len(split.X_test)),
            "source_info": split.source_info,
        }
        res_cont = train_continuous(
            split.X_train, split.y_train, split.X_val, split.y_val, theta0
        )
        theta_ref = res_cont.deployed_theta
        z_ref_pt, _, _ = eval_scores_and_acc(split.X_test, split.y_test, theta_ref)

        for K in k_list:
            cb = phase_zero_codebook(K)
            methods_raw_dep = {}
            extras = {}

            methods_raw_dep["Continuous"] = (theta_ref, theta_ref)

            dep_cptq = quantize_circular_numerical(theta_ref, cb)
            methods_raw_dep["Circular-PTQ"] = (theta_ref, dep_cptq)

            dep_euc = quantize_euclidean_unwrapped(theta_ref, cb)
            methods_raw_dep["Euclidean-PTQ"] = (theta_ref, dep_euc)
            extras["Euclidean-PTQ"] = {
                "wrap_flip_frac_coords": float(np.mean(np.abs(dep_euc - dep_cptq) > 1e-6))
            }

            res_ste = train_ste_qat(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["STE-QAT"] = (res_ste.raw_theta, res_ste.deployed_theta)

            res_ste11 = train_ste_qat_11(
                split.X_train,
                split.y_train,
                split.X_val,
                split.y_val,
                theta0,
                K,
                base_ste_res=res_ste,
            )
            methods_raw_dep["STE-QAT-11"] = (res_ste11.raw_theta, res_ste11.deployed_theta)
            extras["STE-QAT-11"] = {
                "ste11_schedule": [res_ste11.schedule[0], res_ste11.schedule[1]]
            }

            res_sinreq, sinreq_tag = train_sinreq_tau0(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["SinReQ-tau0"] = (res_sinreq.raw_theta, res_sinreq.deployed_theta)
            extras["SinReQ-tau0"] = {"schedule_tag": sinreq_tag}

            res_bhatt = train_bhattacharjee_stochqat(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K, seed
            )
            methods_raw_dep["Bhattacharjee-StochQAT"] = (
                res_bhatt.raw_theta,
                res_bhatt.deployed_theta,
            )

            res_tcq = train_tcq_grid(
                split.X_train, split.y_train, split.X_val, split.y_val, theta0, K
            )
            methods_raw_dep["T-CQ"] = (res_tcq.raw_theta, res_tcq.deployed_theta)
            extras["T-CQ"] = {"schedule": list(res_tcq.schedule)}

            th_rel, dep_rel, rel_extra = _tcq_relax_pair(
                res_tcq.raw_theta, res_tcq.deployed_theta, cb, split.X_test
            )
            methods_raw_dep["T-CQ-Relax"] = (th_rel, dep_rel)
            extras["T-CQ-Relax"] = rel_extra

            for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                rec, aer_rec = _evaluate_method_noiseless(
                    "real_datasets",
                    K,
                    ds,
                    seed,
                    m_name,
                    th_raw,
                    th_dep,
                    theta_ref,
                    split.X_test,
                    split.y_test,
                    z_ref_pt,
                    extras.get(m_name),
                )
                noiseless_rows.append(rec)
                aer_rows.append(aer_rec)

            if K == 8:
                dm_r, sh_r = _run_hardware_k8(
                    hw_emu,
                    "real_datasets",
                    ds,
                    seed,
                    split.X_test,
                    split.y_test,
                    theta_ref,
                    methods_raw_dep,
                )
                hw_dm_rows.extend(dm_r)
                hw_shot_rows.extend(sh_r)

    return {
        "seed": seed,
        "elapsed": time.perf_counter() - t_seed,
        "backend_name": backend_name,
        "backend_num_qubits": int(backend.num_qubits),
        "split_shapes": split_shapes,
        "noiseless_rows": noiseless_rows,
        "aer_rows": aer_rows,
        "hw_dm_rows": hw_dm_rows,
        "hw_shot_rows": hw_shot_rows,
    }


def _mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd}


def _paired_t_ci(diffs: np.ndarray) -> Dict[str, float]:
    n = len(diffs)
    mean = float(np.mean(diffs))
    if n <= 1:
        return {"mean": mean, "sd": 0.0, "ci_low": mean, "ci_high": mean}
    sd = float(np.std(diffs, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd / np.sqrt(n)
    return {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}


def _aggregate_part(
    part: str,
    datasets: Tuple[str, ...],
    seeds: List[int],
    k_list: Tuple[int, ...],
    noiseless_rows: List[Dict[str, Any]],
    hw_dm_rows: List[Dict[str, Any]],
    hw_shot_rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Aggregate noiseless, paired K=8 diffs vs T-CQ, and K=8 hardware emulation."""
    agg_noiseless: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    for K in k_list:
        agg_noiseless[f"K={K}"] = {}
        for ds in datasets:
            agg_noiseless[f"K={K}"][ds] = {}
            sub_k_ds = [
                r
                for r in noiseless_rows
                if r["part"] == part and r["K"] == K and r["dataset"] == ds
            ]
            methods_present = sorted({r["method"] for r in sub_k_ds})
            for m in methods_present:
                sub = [r for r in sub_k_ds if r["method"] == m]
                stats_dict = {
                    "test_acc": _mean_sd([r["test_acc"] for r in sub]),
                    "test_mse": _mean_sd([r["test_mse"] for r in sub]),
                    "gamma_map": _mean_sd([r["gamma_map"] for r in sub]),
                    "gamma_ref": _mean_sd([r["gamma_ref"] for r in sub]),
                    "gamma_drift": _mean_sd([r["gamma_drift"] for r in sub]),
                }
                agg_noiseless[f"K={K}"][ds][m] = stats_dict
                flat_rows.append(
                    {
                        "part": part,
                        "K": K,
                        "dataset": ds,
                        "method": m,
                        "test_acc_mean": stats_dict["test_acc"]["mean"],
                        "test_acc_sd": stats_dict["test_acc"]["sd"],
                        "gamma_map_mean": stats_dict["gamma_map"]["mean"],
                        "gamma_map_sd": stats_dict["gamma_map"]["sd"],
                        "gamma_ref_mean": stats_dict["gamma_ref"]["mean"],
                        "gamma_ref_sd": stats_dict["gamma_ref"]["sd"],
                        "gamma_drift_mean": stats_dict["gamma_drift"]["mean"],
                        "gamma_drift_sd": stats_dict["gamma_drift"]["sd"],
                    }
                )

    paired: Dict[str, Any] = {}
    for K in k_list:
        paired[f"K={K}"] = {}
        for ds in datasets:
            paired[f"K={K}"][ds] = {}
            tcq_rows = {
                r["seed"]: r
                for r in noiseless_rows
                if r["part"] == part and r["K"] == K and r["dataset"] == ds and r["method"] == "T-CQ"
            }
            other_methods = sorted(
                {
                    r["method"]
                    for r in noiseless_rows
                    if r["part"] == part and r["K"] == K and r["dataset"] == ds and r["method"] != "T-CQ"
                }
            )
            for base in other_methods:
                base_rows = {
                    r["seed"]: r
                    for r in noiseless_rows
                    if r["part"] == part and r["K"] == K and r["dataset"] == ds and r["method"] == base
                }
                acc_d = np.array([tcq_rows[s]["test_acc"] - base_rows[s]["test_acc"] for s in seeds])
                gmap_d = np.array([tcq_rows[s]["gamma_map"] - base_rows[s]["gamma_map"] for s in seeds])
                gref_d = np.array([tcq_rows[s]["gamma_ref"] - base_rows[s]["gamma_ref"] for s in seeds])
                wtl = [
                    int(np.sum(acc_d > 1e-12)),
                    int(np.sum(np.abs(acc_d) <= 1e-12)),
                    int(np.sum(acc_d < -1e-12)),
                ]
                paired[f"K={K}"][ds][f"T-CQ_minus_{base}"] = {
                    "acc_diff": _paired_t_ci(acc_d),
                    "acc_wtl": wtl,
                    "gamma_map_diff": _paired_t_ci(gmap_d),
                    "gamma_ref_diff": _paired_t_ci(gref_d),
                }

    agg_hw: Dict[str, Any] = {}
    for ds in datasets:
        agg_hw[ds] = {}
        methods_hw = sorted(
            {r["method"] for r in hw_dm_rows if r["part"] == part and r["dataset"] == ds}
        )
        for m in methods_hw:
            sub_dm = [
                r
                for r in hw_dm_rows
                if r["part"] == part and r["dataset"] == ds and r["method"] == m
            ]
            sub_sh = [
                r
                for r in hw_shot_rows
                if r["part"] == part and r["dataset"] == ds and r["method"] == m
            ]
            agg_hw[ds][m] = {
                "hw_dm_acc": _mean_sd([r["hw_dm_acc"] for r in sub_dm]),
                "hw_dm_flip_vs_ideal": _mean_sd([r["hw_dm_flip_vs_ideal"] for r in sub_dm]),
                "hw_dm_obs_disp_mae": _mean_sd([r["hw_dm_obs_disp_mae"] for r in sub_dm]),
                "gamma_B_loc": _mean_sd([r["gamma_B_loc"] for r in sub_dm]),
                "gamma_B_ref": _mean_sd([r["gamma_B_ref"] for r in sub_dm]),
                "hw_shot_acc_4096": _mean_sd([r["hw_shot_acc"] for r in sub_sh]),
                "hw_shot_flip_vs_ideal_4096": _mean_sd([r["hw_shot_flip_vs_ideal"] for r in sub_sh]),
                "hw_shot_obs_disp_mae_4096": _mean_sd([r["hw_shot_obs_disp_mae"] for r in sub_sh]),
                "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in sub_dm),
                "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in sub_dm),
                "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in sub_dm),
            }

    return (
        {
            "agg_noiseless": agg_noiseless,
            "paired_vs_tcq": paired,
            "agg_hardware_k8": agg_hw,
        },
        flat_rows,
    )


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


def run_extended_suite(
    seeds: List[int],
    k_list: Tuple[int, ...],
    workers: int,
    torch_threads: int,
    output_prefix: str = "extended",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _load_mnist_3_6_pool()

    all_noiseless: List[Dict[str, Any]] = []
    all_aer: List[Dict[str, Any]] = []
    all_hw_dm: List[Dict[str, Any]] = []
    all_hw_shot: List[Dict[str, Any]] = []
    split_shapes: Dict[str, Any] = {}
    backend_name = ""
    backend_num_qubits = 0

    tasks = [(s, k_list, torch_threads) for s in seeds]
    if workers <= 1 or len(tasks) == 1:
        for task in tasks:
            res = _run_seed_worker(task)
            all_noiseless.extend(res["noiseless_rows"])
            all_aer.extend(res["aer_rows"])
            all_hw_dm.extend(res["hw_dm_rows"])
            all_hw_shot.extend(res["hw_shot_rows"])
            split_shapes = res["split_shapes"]
            backend_name = res["backend_name"]
            backend_num_qubits = res["backend_num_qubits"]
            print(f"Finished seed {res['seed']} in {res['elapsed']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_seed_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                all_noiseless.extend(res["noiseless_rows"])
                all_aer.extend(res["aer_rows"])
                all_hw_dm.extend(res["hw_dm_rows"])
                all_hw_shot.extend(res["hw_shot_rows"])
                split_shapes = res["split_shapes"]
                backend_name = res["backend_name"]
                backend_num_qubits = res["backend_num_qubits"]
                print(
                    f"Finished seed {res['seed']} in {res['elapsed']:.1f}s "
                    f"({time.perf_counter() - t0:.1f}s wall)",
                    flush=True,
                )

    all_noiseless.sort(key=lambda r: (r["part"], r["K"], r["dataset"], r["seed"], r["method"]))
    all_aer.sort(key=lambda r: (r["part"], r["K"], r["dataset"], r["seed"], r["method"]))
    all_hw_dm.sort(key=lambda r: (r["part"], r["dataset"], r["seed"], r["method"]))
    all_hw_shot.sort(key=lambda r: (r["part"], r["dataset"], r["seed"], r["method"]))

    part1_agg, flat1 = _aggregate_part(
        "ablations", PART1_DATASETS, seeds, k_list, all_noiseless, all_hw_dm, all_hw_shot
    )
    part2_agg, flat2 = _aggregate_part(
        "real_datasets", PART2_DATASETS, seeds, k_list, all_noiseless, all_hw_dm, all_hw_shot
    )

    relax_rows = [r for r in all_noiseless if r["method"] == "T-CQ-Relax"]
    relax_same_frac = float(np.mean([r["relax_same_as_tcq_dep"] for r in relax_rows]))
    relax_max_ratio = float(np.max([r["relax_max_ratio"] for r in relax_rows]))
    relax_mean_ratio = float(np.mean([r["relax_mean_ratio"] for r in relax_rows]))

    verification_checks = {
        "max_pytorch_vs_aer_z0_diff": max(
            max(r["max_z0_diff_a"], r["max_z0_diff_b"]) for r in all_aer
        ),
        "max_pytorch_vs_aer_dfs_diff": max(r["max_dfs_diff"] for r in all_aer),
        "max_pytorch_vs_aer_gamma_diff": max(r["gamma_diff"] for r in all_aer),
        "all_minkowski_pure_ok": all(r["minkowski_ok"] for r in all_noiseless),
        "all_prop1_pure_ok": all(r["prop1_pure_ok"] for r in all_noiseless),
        "all_thm1_pure_ok": all(r["thm1_pure_ok"] for r in all_noiseless),
        "all_cor1_pure_ok": all(r["cor1_pure_ok"] for r in all_noiseless),
        "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in all_hw_dm),
        "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in all_hw_dm),
        "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in all_hw_dm),
        "tcq_relax_same_codeword_fraction": relax_same_frac,
        "tcq_relax_max_dist_ratio": relax_max_ratio,
        "tcq_relax_mean_dist_ratio": relax_mean_ratio,
        "n_noiseless_records": len(all_noiseless),
        "n_aer_records": len(all_aer),
        "n_hw_dm_records": len(all_hw_dm),
        "n_hw_shot_records": len(all_hw_shot),
    }

    summary = {
        "meta": {
            "backend_name": backend_name,
            "backend_num_qubits": backend_num_qubits,
            "seeds": seeds,
            "k_list": list(k_list),
            "datasets_part1": list(PART1_DATASETS),
            "datasets_part2": list(PART2_DATASETS),
            "split_shapes": split_shapes,
            "preprocessing": {
                "breast_cancer": "60/15/25 stratified -> StandardScaler(train) -> PCA-4(train) -> MinMax[0,pi](train)",
                "mnist_3_6_large": "500+500 sampled from OpenML mnist_784 -> /255 -> 60/15/25 stratified -> PCA-4(train) -> MinMax[0,pi](train)",
                "digits_3_8": "sklearn load_digits 3 vs 8 (357 samples) -> /16 -> 60/15/25 stratified -> PCA-4(train) -> MinMax[0,pi](train)",
            },
            "elapsed_seconds": time.perf_counter() - t0,
        },
        "verification_checks": verification_checks,
        "part1_ablations": part1_agg,
        "part2_real_datasets": part2_agg,
    }

    with open(RESULTS_DIR / f"{output_prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    _write_csv(RESULTS_DIR / f"{output_prefix}_noiseless_per_seed.csv", all_noiseless)
    _write_csv(RESULTS_DIR / f"{output_prefix}_aer_crosscheck_per_seed.csv", all_aer)
    _write_csv(RESULTS_DIR / f"{output_prefix}_hardware_dm_per_seed.csv", all_hw_dm)
    _write_csv(RESULTS_DIR / f"{output_prefix}_hardware_shot_per_seed.csv", all_hw_shot)
    _write_csv(RESULTS_DIR / f"{output_prefix}_agg_summary.csv", flat1 + flat2)

    print(
        f"Done in {summary['meta']['elapsed_seconds']:.1f}s! "
        f"Saved {output_prefix}_summary.json and CSVs to {RESULTS_DIR}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Run 1 seed (42) at K=8 only")
    args = parser.parse_args()

    if args.smoke:
        summary = run_extended_suite(
            seeds=[42], k_list=(8,), workers=1, torch_threads=4, output_prefix="smoke_extended"
        )
    else:
        summary = run_extended_suite(
            seeds=list(SEEDS),
            k_list=K_LIST,
            workers=args.workers,
            torch_threads=args.torch_threads,
            output_prefix="extended",
        )
    print("\n=== VERIFICATION CHECKS ===")
    print(json.dumps(summary["verification_checks"], indent=2))


if __name__ == "__main__":
    main()
