"""Multi-qubit scaling ablation (n in {4, 6, 8, 10, 12}) and 27-qubit FakeKolkataV2 emulation."""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if os.environ.get("QAM_AER_SHOT_SUBPROCESS") != "1":
    for _env_var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_env_var, "1")
else:
    for _env_var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_env_var, "1")

import numpy as np
import torch
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, partial_trace
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
import qiskit_ibm_runtime.fake_provider as fp
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from aer_hardware import compute_bures_shock_and_verify
from aer_noiseless import aer_fubini_study_shock, verify_theorems_pure
from datasets import SplitData, _load_mnist_3_6_pool, _minmax_pi_scale, _stratified_60_15_25
from vqc_core import (
    EPOCHS,
    LR,
    STE_QAT_11_GRID,
    TCQ_GRID,
    TrainResult,
    _selection_key,
    _tcq_lambda,
    circular_distance_np,
    circular_relaxation,
    phase_zero_codebook,
    quantize_circular_exact_torch,
    quantize_circular_numerical,
    quantize_euclidean_unwrapped,
    wrap_angle_torch,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CACHE_DIR = RESULTS_DIR / "multi_qubit_cache"

QUBIT_LIST = (4, 6, 8, 10, 12)
DM_QUBIT_LIST = (4, 6, 8)
SEEDS_5 = [42, 123, 7, 99, 2024]
SEEDS_HW_HIGH_N = [42, 123, 7]
DATASETS = ("breast_cancer", "digits_3_8", "mnist_3_6_600")
K_FIXED = 8
HW_SHOTS = 1024
HEADLINE_METHODS = ("Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ", "T-CQ-Relax")

SUBGRAPHS: Dict[int, List[int]] = {
    4: [22, 24, 25, 26],
    6: [21, 22, 23, 24, 25, 26],
    8: [12, 13, 14, 16, 19, 22, 24, 25],
    10: [10, 12, 13, 14, 16, 19, 22, 23, 24, 25],
    12: [12, 13, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25],
    14: [10, 11, 12, 13, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25],
}


def load_dataset_pca_n(name: str, n: int, seed: int) -> Tuple[SplitData, float]:
    """Load real dataset with strict train-fold PCA-n and [0, pi] scaling."""
    if name == "breast_cancer":
        bc = load_breast_cancer()
        X = np.asarray(bc.data, dtype=np.float32)
        y = np.where(bc.target == 0, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        scaler = StandardScaler()
        X_tr_p_in = scaler.fit_transform(X_tr)
        X_va_p_in = scaler.transform(X_va)
        X_te_p_in = scaler.transform(X_te)
        src = f"sklearn_breast_cancer_569_std_pca{n}"
    elif name == "digits_3_8":
        dg = load_digits()
        mask = (dg.target == 3) | (dg.target == 8)
        X = np.asarray(dg.data[mask], dtype=np.float32) / 16.0
        y = np.where(dg.target[mask] == 3, -1.0, 1.0).astype(np.float32)
        X_tr_p_in, y_tr, X_va_p_in, y_va, X_te_p_in, y_te = _stratified_60_15_25(X, y, seed)
        src = f"sklearn_digits_3_vs_8_357_pca{n}"
    elif name == "mnist_3_6_600":
        X_3, X_6, src_pool = _load_mnist_3_6_pool()
        rng = np.random.default_rng(seed)
        n_per = min(300, len(X_3), len(X_6))
        idx_3 = rng.choice(len(X_3), size=n_per, replace=False)
        idx_6 = rng.choice(len(X_6), size=n_per, replace=False)
        X_sub = np.vstack([X_3[idx_3], X_6[idx_6]]) / 255.0
        y_sub = np.concatenate(
            [np.full(n_per, -1.0, dtype=np.float32), np.full(n_per, 1.0, dtype=np.float32)]
        )
        X_tr_p_in, y_tr, X_va_p_in, y_va, X_te_p_in, y_te = _stratified_60_15_25(X_sub, y_sub, seed)
        src = f"{src_pool}_600_pca{n}"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    pca = PCA(n_components=n, svd_solver="full", random_state=seed)
    X_tr_p = pca.fit_transform(X_tr_p_in)
    X_va_p = pca.transform(X_va_p_in)
    X_te_p = pca.transform(X_te_p_in)
    cum_var = float(np.sum(pca.explained_variance_ratio_))
    X_tr_s, X_va_s, X_te_s = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
    return (
        SplitData(
            X_tr_s.astype(np.float32),
            y_tr,
            X_va_s.astype(np.float32),
            y_va,
            X_te_s.astype(np.float32),
            y_te,
            src,
        ),
        cum_var,
    )


def make_ring_perm(n: int) -> torch.Tensor:
    """Inverse gather permutation for circular CNOT ring 0->1, ..., (n-1)->0."""
    idx = np.arange(1 << n, dtype=np.int64)
    bits = [(idx >> (n - 1 - q)) & 1 for q in range(n)]
    for c, t in reversed([(q, (q + 1) % n) for q in range(n)]):
        bits[t] = bits[t] ^ bits[c]
    old_idx = np.zeros_like(idx)
    for q in range(n):
        old_idx = (old_idx << 1) | bits[q]
    return torch.tensor(old_idx, dtype=torch.long)


def _single_qubit_ryrz(ry_a: torch.Tensor, rz_a: torch.Tensor) -> torch.Tensor:
    ca = torch.cos(0.5 * ry_a).to(torch.complex64)
    sa = torch.sin(0.5 * ry_a).to(torch.complex64)
    ep = torch.exp(0.5j * rz_a.to(torch.complex64))
    em = torch.exp(-0.5j * rz_a.to(torch.complex64))
    return torch.stack(
        [
            torch.stack([em * ca, -em * sa]),
            torch.stack([ep * sa, ep * ca]),
        ]
    )


def _kron_mats(mats: List[torch.Tensor]) -> torch.Tensor:
    u = mats[0]
    for m in mats[1:]:
        u = torch.kron(u, m)
    return u


def encode_inputs_torch(X_np: np.ndarray, n: int) -> torch.Tensor:
    """Precompute constant |psi_enc(X)> = bigotimes_q Ry(X_q)|0> of shape (B, 2^n)."""
    X = torch.tensor(X_np, dtype=torch.float32)
    B = X.shape[0]
    states = []
    for q in range(n):
        c = torch.cos(0.5 * X[:, q]).to(torch.complex64)
        s = torch.sin(0.5 * X[:, q]).to(torch.complex64)
        states.append(torch.stack([c, s], dim=-1))
    psi = states[0]
    for q in range(1, n):
        psi = torch.einsum("bi,bj->bij", psi, states[q]).reshape(B, -1)
    return psi


def forward_from_enc(
    psi_enc: torch.Tensor,
    theta: torch.Tensor,
    n: int,
    ring_perm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run 2-layer n-qubit VQC from precomputed |psi_enc> via U_L psi U_R^T + ring gather."""
    B = psi_enc.shape[0]
    n_L = n // 2
    d_L = 1 << n_L
    d_R = 1 << (n - n_L)
    th = theta.view(2, n, 2)
    p = psi_enc
    for l in range(2):
        U_L = _kron_mats([_single_qubit_ryrz(th[l, q, 0], th[l, q, 1]) for q in range(n_L)])
        U_R = _kron_mats([_single_qubit_ryrz(th[l, q, 0], th[l, q, 1]) for q in range(n_L, n)])
        p = p.view(B, d_L, d_R)
        p = torch.matmul(U_L, p)
        p = torch.matmul(p, U_R.t())
        p = p.reshape(B, 1 << n)[:, ring_perm]
    p_half = p.view(B, 2, 1 << (n - 1))
    p0 = torch.sum(p_half[:, 0].real ** 2 + p_half[:, 0].imag ** 2, dim=-1)
    p1 = torch.sum(p_half[:, 1].real ** 2 + p_half[:, 1].imag ** 2, dim=-1)
    return p, (p0 - p1).to(torch.float32)


def eval_from_enc(
    psi_enc_te: torch.Tensor, y_te: np.ndarray, theta_np: np.ndarray, n: int, ring_perm: torch.Tensor
) -> Tuple[torch.Tensor, np.ndarray, float, float]:
    with torch.no_grad():
        psi, z0 = forward_from_enc(psi_enc_te, torch.tensor(theta_np, dtype=torch.float32), n, ring_perm)
        scores = z0.numpy()
    preds = np.where(scores >= 0.0, 1.0, -1.0)
    acc = float(np.mean(preds == y_te))
    mse = float(np.mean((scores - y_te) ** 2))
    return psi, scores, acc, mse


def shock_from_states(psi_a: torch.Tensor, psi_b: torch.Tensor) -> Tuple[float, float, np.ndarray]:
    with torch.no_grad():
        ov = torch.sum(psi_a.to(torch.complex128).conj() * psi_b.to(torch.complex128), dim=-1)
        abs_ov = torch.clamp(torch.abs(ov), 0.0, 1.0)
        d_fs = torch.arccos(abs_ov).numpy()
        fid = (abs_ov ** 2).numpy()
    return float(np.mean(d_fs ** 2)), float(np.mean(1.0 - fid)), d_fs


def init_theta_nq(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=4 * n).astype(np.float32)


def train_continuous_with_ckpts(
    psi_tr: torch.Tensor,
    y_tr: np.ndarray,
    psi_va: torch.Tensor,
    y_va: np.ndarray,
    theta0: np.ndarray,
    n: int,
    ring_perm: torch.Tensor,
    ckpt_epochs: Tuple[int, ...] = (39, 59, 79),
) -> Tuple[TrainResult, Dict[int, Tuple[np.ndarray, Dict[str, Any]]]]:
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    best_key = None
    best_theta = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    ckpts: Dict[int, Tuple[np.ndarray, Dict[str, Any]]] = {}

    for ep in range(EPOCHS):
        opt.zero_grad()
        _, z_tr = forward_from_enc(psi_tr, theta, n, ring_perm)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()

        with torch.no_grad():
            _, z_va = forward_from_enc(psi_va, theta, n, ring_perm)
            z_va_np = z_va.numpy()
            preds = np.where(z_va_np >= 0.0, 1.0, -1.0)
            va_acc = float(np.mean(preds == y_va))
            va_mse = float(np.mean((z_va_np - y_va) ** 2))
            key = (-round(va_acc, 7), round(va_mse, 7), 0.0, ep)
            if best_key is None or key < best_key:
                best_key = key
                best_theta = theta.detach().clone().numpy()
                best_epoch = ep
                best_acc = va_acc
                best_mse = va_mse

        if ep in ckpt_epochs:
            ckpts[ep] = (theta.detach().clone().numpy(), copy.deepcopy(opt.state_dict()))

    assert best_theta is not None
    return (
        TrainResult(
            raw_theta=best_theta,
            deployed_theta=best_theta.copy(),
            selected_epoch=best_epoch,
            val_acc=best_acc,
            val_mse=best_mse,
        ),
        ckpts,
    )


def _select_best(candidates: List[TrainResult]) -> Tuple[TrainResult, int]:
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


def train_periodic_nq(
    psi_tr: torch.Tensor,
    y_tr: np.ndarray,
    psi_va: torch.Tensor,
    y_va: np.ndarray,
    theta0: np.ndarray,
    n: int,
    ring_perm: torch.Tensor,
    cb_np: np.ndarray,
    lam_schedule: List[float],
    t_h: int,
    sched_tag: Tuple[float, float, float],
    warm_ckpt: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None,
) -> TrainResult:
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    start_ep = 0
    if warm_ckpt is not None and t_h > 0:
        w_theta, w_opt = warm_ckpt
        theta = torch.nn.Parameter(torch.tensor(w_theta, dtype=torch.float32))
        opt = torch.optim.Adam([theta], lr=LR)
        opt.load_state_dict(copy.deepcopy(w_opt))
        start_ep = t_h
    else:
        theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
        opt = torch.optim.Adam([theta], lr=LR)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0

    for ep in range(start_ep, EPOCHS):
        lam_t = lam_schedule[ep]
        opt.zero_grad()
        _, z_tr = forward_from_enc(psi_tr, theta, n, ring_perm)
        task_loss = torch.mean((z_tr - y_tr_t) ** 2)
        if lam_t > 0.0:
            geom_loss = torch.mean(torch.sin(0.5 * K_FIXED * theta) ** 2)
            loss = task_loss + lam_t * geom_loss
        else:
            loss = task_loss
        loss.backward()
        opt.step()

        if ep >= t_h:
            with torch.no_grad():
                raw_np = theta.detach().clone().numpy()
                dep_np = quantize_circular_numerical(raw_np, cb_np)
                _, z_va = forward_from_enc(psi_va, torch.tensor(dep_np, dtype=torch.float32), n, ring_perm)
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
    )


def train_ste_nq(
    psi_tr: torch.Tensor,
    y_tr: np.ndarray,
    psi_va: torch.Tensor,
    y_va: np.ndarray,
    theta0: np.ndarray,
    n: int,
    ring_perm: torch.Tensor,
    cb_np: np.ndarray,
    lr: float = LR,
    tau_ste: float = 0.0,
    warm_ckpt: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None,
) -> TrainResult:
    cb_t = torch.tensor(cb_np, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    t_h = int(np.floor(tau_ste * EPOCHS))
    start_ep = 0
    if warm_ckpt is not None and t_h > 0 and abs(lr - LR) < 1e-12:
        w_theta, w_opt = warm_ckpt
        theta = torch.nn.Parameter(torch.tensor(w_theta, dtype=torch.float32))
        opt = torch.optim.Adam([theta], lr=lr)
        opt.load_state_dict(copy.deepcopy(w_opt))
        start_ep = t_h
    else:
        theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
        opt = torch.optim.Adam([theta], lr=lr)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0

    for ep in range(start_ep, EPOCHS):
        opt.zero_grad()
        if ep >= t_h:
            q_exact = quantize_circular_exact_torch(theta, cb_t)
            theta_fwd = theta + (q_exact - theta).detach()
        else:
            theta_fwd = theta
        _, z_tr = forward_from_enc(psi_tr, theta_fwd, n, ring_perm)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()

        if ep >= t_h:
            with torch.no_grad():
                raw_np = theta.detach().clone().numpy()
                dep_np = quantize_circular_numerical(raw_np, cb_np)
                _, z_va = forward_from_enc(psi_va, torch.tensor(dep_np, dtype=torch.float32), n, ring_perm)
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
        schedule=(lr, tau_ste, 0.0),
    )


def train_bhatt_nq(
    psi_tr: torch.Tensor,
    y_tr: np.ndarray,
    psi_va: torch.Tensor,
    y_va: np.ndarray,
    theta0: np.ndarray,
    n: int,
    ring_perm: torch.Tensor,
    cb_np: np.ndarray,
    seed: int,
) -> TrainResult:
    cb_t = torch.tensor(cb_np, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)
    delta_half_sq = float((np.pi / K_FIXED) ** 2)
    gen = torch.Generator().manual_seed(seed + 70000 + 1000 * K_FIXED)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0

    for ep in range(EPOCHS):
        T_t = 2.0 * ((0.05 / 2.0) ** (ep / float(EPOCHS - 1)))
        denom = T_t * delta_half_sq
        opt.zero_grad()
        with torch.no_grad():
            diff = wrap_angle_torch(theta.unsqueeze(-1) - cb_t.unsqueeze(0))
            probs = torch.softmax(-(diff ** 2) / denom, dim=-1)
            j_tilde = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            q_sample = cb_t[j_tilde]
        theta_fwd = theta + (q_sample - theta).detach()
        _, z_tr = forward_from_enc(psi_tr, theta_fwd, n, ring_perm)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()

        with torch.no_grad():
            raw_np = theta.detach().clone().numpy()
            dep_np = quantize_circular_numerical(raw_np, cb_np)
            _, z_va = forward_from_enc(psi_va, torch.tensor(dep_np, dtype=torch.float32), n, ring_perm)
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
    )


def build_nq_circuit(n: int, measure_z0: bool = False) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    x_vec = ParameterVector("x", n)
    th_vec = ParameterVector("th", 4 * n)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(x_vec[q], q)
    idx = 0
    for _ in range(2):
        for q in range(n):
            qc.ry(th_vec[idx], q)
            qc.rz(th_vec[idx + 1], q)
            idx += 2
        for q in range(n):
            qc.cx(q, (q + 1) % n)
    if measure_z0:
        cr = ClassicalRegister(1, "c")
        qc.add_register(cr)
        qc.measure(0, 0)
    return qc, x_vec, th_vec


def aer_sv_eval_chunked(
    X_np: np.ndarray, theta_np: np.ndarray, n: int, chunk_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Aer statevectors & <Z_0> in chunks (returning (B, 2^n) only when requested? No, return z0 & d_fs helper)."""
    qc_tpl, x_vec, th_vec = build_nq_circuit(n, measure_z0=False)
    qc_tpl.save_statevector()
    sim = AerSimulator(method="statevector")
    z0_op = SparsePauliOp("I" * (n - 1) + "Z")
    th_vals = np.asarray(theta_np, dtype=np.float64).tolist()

    sv_list: List[np.ndarray] = []
    z0s = np.zeros(len(X_np), dtype=np.float64)
    for start in range(0, len(X_np), chunk_size):
        sub_X = X_np[start : start + chunk_size]
        circs = []
        for row in sub_X:
            bind = {th_vec[i]: th_vals[i] for i in range(4 * n)}
            for q in range(n):
                bind[x_vec[q]] = float(row[q])
            circs.append(qc_tpl.assign_parameters(bind))
        res = sim.run(circs).result()
        for idx in range(len(sub_X)):
            sv = res.get_statevector(idx)
            sv_list.append(np.asarray(sv.data, dtype=np.complex128))
            z0s[start + idx] = float(np.real(sv.expectation_value(z0_op)))
    return np.vstack(sv_list), z0s


def verify_aer_crosscheck_nq(
    X_te: np.ndarray,
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    psi_a_pt: torch.Tensor,
    z_a_pt: np.ndarray,
    psi_b_pt: torch.Tensor,
    z_b_pt: np.ndarray,
    gamma_pt: float,
    dfs_pt: np.ndarray,
    n: int,
) -> Dict[str, float]:
    """Compare PyTorch block-Kronecker statevector & <Z_0> vs Aer statevector."""
    sub = min(len(X_te), 64 if n >= 12 else len(X_te))
    X_sub = X_te[:sub]
    sv_a, z_a_aer = aer_sv_eval_chunked(X_sub, theta_a, n, chunk_size=32)
    sv_b, z_b_aer = aer_sv_eval_chunked(X_sub, theta_b, n, chunk_size=32)
    gamma_aer, _, dfs_aer = aer_fubini_study_shock(sv_a, sv_b)
    gamma_pt_sub, _, dfs_pt_sub = shock_from_states(psi_a_pt[:sub], psi_b_pt[:sub])
    res = {
        "n_crosscheck_samples": int(sub),
        "max_z0_diff_a": float(np.max(np.abs(z_a_pt[:sub] - z_a_aer))),
        "max_z0_diff_b": float(np.max(np.abs(z_b_pt[:sub] - z_b_aer))),
        "max_dfs_diff": float(np.max(np.abs(dfs_pt_sub - dfs_aer))),
        "gamma_diff": float(abs(gamma_pt_sub - gamma_aer)),
    }
    del sv_a, sv_b
    return res


def extract_kolkata_subgraph_emulator_parts(n: int):
    """Build n-qubit connected coupling map, sliced NoiseModel, and transpiled DM/shot templates."""
    be = fp.FakeKolkataV2()
    phys = SUBGRAPHS[n]
    p2v = {p: i for i, p in enumerate(phys)}
    nm_full = NoiseModel.from_backend(be)
    sub_nm = NoiseModel(basis_gates=nm_full.basis_gates)
    for op_name, qdict in nm_full._local_quantum_errors.items():
        for qubits, err in qdict.items():
            if all(q in p2v for q in qubits):
                sub_nm.add_quantum_error(err, op_name, [p2v[q] for q in qubits])
    for qubits, err in nm_full._local_readout_errors.items():
        if all(q in p2v for q in qubits):
            sub_nm.add_readout_error(err, [p2v[q] for q in qubits])

    sub_cmap = be.coupling_map.reduce(phys)
    basis = ["cx", "id", "rz", "sx", "x"]

    qc_shot, x_s, th_s = build_nq_circuit(n, measure_z0=True)
    qc_shot_tr = transpile(qc_shot, coupling_map=sub_cmap, basis_gates=basis, optimization_level=1, seed_transpiler=42)

    qc_dm_tr = None
    x_d = th_d = z0_op = None
    if n <= 8:
        qc_dm, x_d, th_d = build_nq_circuit(n, measure_z0=False)
        qc_dm_tr = transpile(qc_dm, coupling_map=sub_cmap, basis_gates=basis, optimization_level=1, seed_transpiler=42)
        if qc_dm_tr.layout is not None:
            q0_phys = int(qc_dm_tr.layout.final_index_layout(filter_ancillas=True)[0])
        else:
            q0_phys = 0
        paulis = ["I"] * n
        paulis[n - 1 - q0_phys] = "Z"
        z0_op = SparsePauliOp("".join(paulis))
        qc_dm_tr.save_density_matrix()

    return {
        "sub_nm": sub_nm,
        "qc_shot_tr": qc_shot_tr,
        "x_s": x_s,
        "th_s": th_s,
        "qc_dm_tr": qc_dm_tr,
        "x_d": x_d,
        "th_d": th_d,
        "z0_op": z0_op,
    }


def compute_kolkata_routing_stats() -> List[Dict[str, Any]]:
    """Audit full-27q FakeKolkataV2 routing and connected n-qubit subgraph calibration stats."""
    be = fp.FakeKolkataV2()
    tgt = be.target
    rows: List[Dict[str, Any]] = []
    for n in (4, 6, 8, 10, 12, 14):
        qc, _, _ = build_nq_circuit(n, measure_z0=True)
        qc_full = transpile(qc, backend=be, optimization_level=1, seed_transpiler=42)
        ops_full = qc_full.count_ops()
        touched = sorted(
            {
                qc_full.find_bit(q).index
                for inst in qc_full.data
                if inst.operation.name not in ("barrier", "measure")
                for q in inst.qubits
            }
        )

        phys = SUBGRAPHS[n]
        sub_cmap = be.coupling_map.reduce(phys)
        qc_sub = transpile(qc, coupling_map=sub_cmap, basis_gates=["cx", "id", "rz", "sx", "x"], optimization_level=1, seed_transpiler=42)
        ops_sub = qc_sub.count_ops()

        phys_set = set(phys)
        cx_errs = []
        for qargs, props in tgt["cx"].items():
            if qargs[0] in phys_set and qargs[1] in phys_set and props is not None and props.error is not None:
                cx_errs.append(float(props.error))
        ro_errs = [
            float(tgt["measure"][(q,)].error)
            for q in phys
            if (q,) in tgt["measure"] and tgt["measure"][(q,)] is not None and tgt["measure"][(q,)].error is not None
        ]

        full_cx = int(ops_full.get("cx", 0))
        rows.append(
            {
                "n_qubits": n,
                "n_params": 4 * n,
                "ideal_cx": 2 * n,
                "full27_depth": int(qc_full.depth()),
                "full27_cx": full_cx,
                "full27_swap_cx_overhead": full_cx - 2 * n,
                "full27_sx": int(ops_full.get("sx", 0)),
                "full27_rz": int(ops_full.get("rz", 0)),
                "full27_touched_qubits": len(touched),
                "full27_touched_list": str(touched),
                "sub_phys_list": str(phys),
                "sub_depth": int(qc_sub.depth()),
                "sub_cx": int(ops_sub.get("cx", 0)),
                "sub_median_cx_err": float(np.median(cx_errs)),
                "sub_median_ro_err": float(np.median(ro_errs)),
            }
        )
    return rows


def _run_nq_seed_worker(args: Tuple[int, int, int]) -> Dict[str, Any]:
    n, seed, torch_threads = args
    cache_path = CACHE_DIR / f"nq_{n}_seed_{seed}.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    torch.set_num_threads(torch_threads)
    cb_np = phase_zero_codebook(K_FIXED)
    ring_perm = make_ring_perm(n)
    theta0 = init_theta_nq(seed, n)

    kol_parts = extract_kolkata_subgraph_emulator_parts(n) if n <= 8 else None
    dm_sim = AerSimulator(method="density_matrix", noise_model=kol_parts["sub_nm"]) if kol_parts else None
    shot_sim = (
        AerSimulator(method="density_matrix", noise_model=kol_parts["sub_nm"], seed_simulator=42)
        if kol_parts
        else None
    )

    noiseless_rows: List[Dict[str, Any]] = []
    aer_rows: List[Dict[str, Any]] = []
    hw_rows: List[Dict[str, Any]] = []
    deployed_thetas: Dict[str, Dict[str, List[float]]] = {}
    pca_vars: Dict[str, float] = {}

    for ds in DATASETS:
        split, cum_var = load_dataset_pca_n(ds, n, seed)
        pca_vars[ds] = cum_var
        psi_tr = encode_inputs_torch(split.X_train, n)
        psi_va = encode_inputs_torch(split.X_val, n)
        psi_te = encode_inputs_torch(split.X_test, n)

        res_cont, ckpts = train_continuous_with_ckpts(
            psi_tr, split.y_train, psi_va, split.y_val, theta0, n, ring_perm
        )
        theta_ref = res_cont.deployed_theta
        psi_ref_te, z_ref_pt, _, _ = eval_from_enc(psi_te, split.y_test, theta_ref, n, ring_perm)

        methods_raw_dep: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "Continuous": (theta_ref, theta_ref),
        }
        extras: Dict[str, Dict[str, Any]] = {}

        dep_cptq = quantize_circular_numerical(theta_ref, cb_np)
        methods_raw_dep["Circular-PTQ"] = (theta_ref, dep_cptq)

        dep_euc = quantize_euclidean_unwrapped(theta_ref, cb_np)
        methods_raw_dep["Euclidean-PTQ"] = (theta_ref, dep_euc)
        extras["Euclidean-PTQ"] = {"wrap_flip_frac_coords": float(np.mean(np.abs(dep_euc - dep_cptq) > 1e-6))}

        res_ste = train_ste_nq(
            psi_tr, split.y_train, psi_va, split.y_val, theta0, n, ring_perm, cb_np, lr=LR, tau_ste=0.0
        )
        methods_raw_dep["STE-QAT"] = (res_ste.raw_theta, res_ste.deployed_theta)

        ste11_cands: List[TrainResult] = []
        for lr_c, tau_c in STE_QAT_11_GRID:
            if abs(lr_c - LR) < 1e-12 and abs(tau_c) < 1e-12:
                ste11_cands.append(res_ste)
            else:
                warm = None
                if abs(lr_c - LR) < 1e-12 and tau_c > 0.0:
                    ep_idx = int(np.floor(tau_c * EPOCHS)) - 1
                    warm = ckpts.get(ep_idx)
                ste11_cands.append(
                    train_ste_nq(
                        psi_tr,
                        split.y_train,
                        psi_va,
                        split.y_val,
                        theta0,
                        n,
                        ring_perm,
                        cb_np,
                        lr=lr_c,
                        tau_ste=tau_c,
                        warm_ckpt=warm,
                    )
                )
        res_ste11, _ = _select_best(ste11_cands)
        methods_raw_dep["STE-QAT-11"] = (res_ste11.raw_theta, res_ste11.deployed_theta)

        sin_cands: List[TrainResult] = []
        for lam_max in (0.1, 0.3, 0.6):
            sched = [_tcq_lambda(t, EPOCHS, 0.0, 5.0, lam_max) for t in range(EPOCHS)]
            sin_cands.append(
                train_periodic_nq(
                    psi_tr, split.y_train, psi_va, split.y_val, theta0, n, ring_perm, cb_np, sched, 0, (0.0, 5.0, lam_max)
                )
            )
        for lam_c in (0.1, 0.3, 0.6):
            sin_cands.append(
                train_periodic_nq(
                    psi_tr, split.y_train, psi_va, split.y_val, theta0, n, ring_perm, cb_np, [lam_c] * EPOCHS, 0, (0.0, 0.0, lam_c)
                )
            )
        res_sin, _ = _select_best(sin_cands)
        methods_raw_dep["SinReQ-tau0"] = (res_sin.raw_theta, res_sin.deployed_theta)

        res_bhatt = train_bhatt_nq(
            psi_tr, split.y_train, psi_va, split.y_val, theta0, n, ring_perm, cb_np, seed
        )
        methods_raw_dep["Bhattacharjee-StochQAT"] = (res_bhatt.raw_theta, res_bhatt.deployed_theta)

        tcq_cands: List[TrainResult] = []
        for tau_c, r_c, lam_c in TCQ_GRID:
            t_h = int(np.floor(tau_c * EPOCHS))
            sched = [_tcq_lambda(t, EPOCHS, tau_c, r_c, lam_c) for t in range(EPOCHS)]
            tcq_cands.append(
                train_periodic_nq(
                    psi_tr,
                    split.y_train,
                    psi_va,
                    split.y_val,
                    theta0,
                    n,
                    ring_perm,
                    cb_np,
                    sched,
                    t_h,
                    (tau_c, r_c, lam_c),
                    warm_ckpt=ckpts.get(t_h - 1),
                )
            )
        res_tcq, _ = _select_best(tcq_cands)
        methods_raw_dep["T-CQ"] = (res_tcq.raw_theta, res_tcq.deployed_theta)

        th_rel = circular_relaxation(res_tcq.raw_theta, cb_np, alpha=0.5, steps=3)
        dep_rel = quantize_circular_numerical(th_rel, cb_np)
        d_raw = circular_distance_np(res_tcq.raw_theta, res_tcq.deployed_theta)
        d_rel = circular_distance_np(th_rel, dep_rel)
        nz = d_raw > 1e-6
        ratios = (d_rel[nz] / d_raw[nz]) if np.any(nz) else np.array([0.125])
        methods_raw_dep["T-CQ-Relax"] = (th_rel, dep_rel)
        extras["T-CQ-Relax"] = {
            "relax_same_as_tcq_dep": bool(np.allclose(dep_rel, res_tcq.deployed_theta, atol=1e-7)),
            "relax_max_ratio": float(np.max(ratios)),
            "relax_mean_ratio": float(np.mean(ratios)),
        }

        deployed_thetas[ds] = {
            m_h: np.asarray(methods_raw_dep[m_h][1], dtype=np.float32).tolist()
            for m_h in ("Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ")
        }

        ideal_z_cache: Dict[str, np.ndarray] = {}
        for m_name, (th_raw, th_dep) in methods_raw_dep.items():
            psi_raw, z_raw_pt, _, _ = eval_from_enc(psi_te, split.y_test, th_raw, n, ring_perm)
            psi_dep, z_dep_pt, acc_dep, mse_dep = eval_from_enc(psi_te, split.y_test, th_dep, n, ring_perm)
            ideal_z_cache[m_name] = z_dep_pt
            gamma_map, _, dfs_map = shock_from_states(psi_raw, psi_dep)
            gamma_ref, infid_ref, _ = shock_from_states(psi_ref_te, psi_dep)
            gamma_drift, _, _ = shock_from_states(psi_ref_te, psi_raw)
            mink_ok = bool(np.sqrt(gamma_ref) <= (np.sqrt(gamma_drift) + np.sqrt(gamma_map) + 1e-7))
            thm_chk = verify_theorems_pure(z_ref_pt, z_dep_pt, gamma_ref, infid_ref)

            rec: Dict[str, Any] = {
                "n_qubits": n,
                "n_params": 4 * n,
                "dataset": ds,
                "seed": seed,
                "method": m_name,
                "pca_cum_var": cum_var,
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
            if m_name in extras:
                rec.update(extras[m_name])
            noiseless_rows.append(rec)

            if m_name in ("Continuous", "Circular-PTQ", "T-CQ"):
                aer_chk = verify_aer_crosscheck_nq(
                    split.X_test, th_raw, th_dep, psi_raw, z_raw_pt, psi_dep, z_dep_pt, gamma_map, dfs_map, n
                )
                aer_rows.append({"n_qubits": n, "dataset": ds, "seed": seed, "method": m_name, **aer_chk})

        if n <= 8 and kol_parts is not None and dm_sim is not None and shot_sim is not None:
            dm_cache: Dict[bytes, Tuple[List[DensityMatrix], np.ndarray]] = {}
            sh_cache: Dict[bytes, np.ndarray] = {}

            def get_dm(th_vec: np.ndarray):
                kb = np.asarray(th_vec, dtype=np.float32).tobytes()
                if kb not in dm_cache:
                    th_l = np.asarray(th_vec, dtype=np.float64).tolist()
                    circs = []
                    for row in split.X_test:
                        b = {kol_parts["th_d"][i]: th_l[i] for i in range(4 * n)}
                        for q in range(n):
                            b[kol_parts["x_d"][q]] = float(row[q])
                        circs.append(kol_parts["qc_dm_tr"].assign_parameters(b))
                    res = dm_sim.run(circs).result()
                    dms: List[DensityMatrix] = []
                    z0s = np.zeros(len(split.X_test), dtype=np.float64)
                    for idx in range(len(split.X_test)):
                        dm_i = DensityMatrix(res.data(idx)["density_matrix"])
                        dms.append(dm_i)
                        z0s[idx] = float(np.real(dm_i.expectation_value(kol_parts["z0_op"])))
                    dm_cache[kb] = (dms, z0s)
                return dm_cache[kb]

            def get_shots(th_vec: np.ndarray):
                kb = np.asarray(th_vec, dtype=np.float32).tobytes()
                if kb not in sh_cache:
                    th_l = np.asarray(th_vec, dtype=np.float64).tolist()
                    circs = []
                    for row in split.X_test:
                        b = {kol_parts["th_s"][i]: th_l[i] for i in range(4 * n)}
                        for q in range(n):
                            b[kol_parts["x_s"][q]] = float(row[q])
                        circs.append(kol_parts["qc_shot_tr"].assign_parameters(b))
                    res = shot_sim.run(circs, shots=HW_SHOTS).result()
                    z_hat = np.zeros(len(split.X_test), dtype=np.float64)
                    for idx in range(len(split.X_test)):
                        cnt = res.get_counts(idx)
                        z_hat[idx] = (cnt.get("0", 0) - cnt.get("1", 0)) / float(HW_SHOTS)
                    sh_cache[kb] = z_hat
                return sh_cache[kb]

            dms_ref_hw, z_ref_hw = get_dm(theta_ref)
            for m_name, (th_raw, th_dep) in methods_raw_dep.items():
                dms_raw_hw, z_raw_hw = get_dm(th_raw)
                dms_dep_hw, z_dep_hw = get_dm(th_dep)
                b_loc = compute_bures_shock_and_verify(dms_raw_hw, z_raw_hw, dms_dep_hw, z_dep_hw)
                b_ref = compute_bures_shock_and_verify(dms_ref_hw, z_ref_hw, dms_dep_hw, z_dep_hw)

                z_ideal = ideal_z_cache[m_name]
                preds_ideal = np.where(z_ideal >= 0.0, 1.0, -1.0)
                preds_dm = np.where(z_dep_hw >= 0.0, 1.0, -1.0)
                z_sh = get_shots(th_dep)
                preds_sh = np.where(z_sh >= 0.0, 1.0, -1.0)

                hw_rows.append(
                    {
                        "n_qubits": n,
                        "dataset": ds,
                        "seed": seed,
                        "method": m_name,
                        "shots": HW_SHOTS,
                        "sim_mode": "density_matrix",
                        "hw_dm_acc": float(np.mean(preds_dm == split.y_test)),
                        "hw_dm_flip_vs_ideal": float(np.mean(preds_dm != preds_ideal)),
                        "hw_dm_obs_disp_mae": float(np.mean(np.abs(z_dep_hw - z_ideal))),
                        "gamma_B_loc": float(b_loc["gamma_b"]),
                        "gamma_B_ref": float(b_ref["gamma_b"]),
                        "prop1_mixed_ok": bool(b_loc["prop1_mixed_ok"] and b_ref["prop1_mixed_ok"]),
                        "thm1_mixed_ok": bool(b_loc["thm1_mixed_ok"] and b_ref["thm1_mixed_ok"]),
                        "cor1_mixed_ok": bool(b_loc["cor1_mixed_ok"] and b_ref["cor1_mixed_ok"]),
                        "hw_shot_acc": float(np.mean(preds_sh == split.y_test)),
                        "hw_shot_flip_vs_ideal": float(np.mean(preds_sh != preds_ideal)),
                        "hw_shot_obs_disp_mae": float(np.mean(np.abs(z_sh - z_ideal))),
                    }
                )
            dm_cache.clear()
            sh_cache.clear()

        del psi_tr, psi_va, psi_te, psi_ref_te
        gc.collect()

    out = {
        "n_qubits": n,
        "seed": seed,
        "elapsed": time.perf_counter() - t0,
        "pca_vars": pca_vars,
        "noiseless_rows": noiseless_rows,
        "aer_rows": aer_rows,
        "hw_rows": hw_rows,
        "deployed_thetas": deployed_thetas,
    }
    tmp_path = CACHE_DIR / f"nq_{n}_seed_{seed}.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp_path, cache_path)
    return out


def run_high_n_shot_phase() -> None:
    """Run multi-threaded Aer 1024-shot FakeKolkataV2 emulation for n in {10, 12}, 3 seeds, 4 headline endpoints."""
    for n in (10, 12):
        kol_parts = extract_kolkata_subgraph_emulator_parts(n)
        ring_perm = make_ring_perm(n)
        if n == 10:
            sim = AerSimulator(
                method="density_matrix",
                noise_model=kol_parts["sub_nm"],
                max_parallel_experiments=24,
                max_parallel_threads=24,
                seed_simulator=42,
            )
            sim_mode = "density_matrix"
        else:
            sim = AerSimulator(
                method="statevector",
                noise_model=kol_parts["sub_nm"],
                shot_branching_enable=True,
                max_parallel_experiments=32,
                max_parallel_threads=24,
                seed_simulator=42,
            )
            sim_mode = "statevector_shot_branching"

        for seed in SEEDS_HW_HIGH_N:
            hw_cache = CACHE_DIR / f"hw_nq_{n}_seed_{seed}.json"
            if hw_cache.exists():
                continue
            t0 = time.perf_counter()
            with open(CACHE_DIR / f"nq_{n}_seed_{seed}.json", "r", encoding="utf-8") as f:
                base = json.load(f)

            hw_rows: List[Dict[str, Any]] = []
            for ds in DATASETS:
                split, _ = load_dataset_pca_n(ds, n, seed)
                psi_te = encode_inputs_torch(split.X_test, n)
                th_dict = base["deployed_thetas"][ds]
                sh_cache: Dict[bytes, np.ndarray] = {}

                for m_name in HEADLINE_METHODS:
                    m_key = "T-CQ" if m_name == "T-CQ-Relax" else m_name
                    th_dep = np.asarray(th_dict[m_key], dtype=np.float32)
                    _, z_ideal, _, _ = eval_from_enc(psi_te, split.y_test, th_dep, n, ring_perm)
                    preds_ideal = np.where(z_ideal >= 0.0, 1.0, -1.0)

                    kb = th_dep.tobytes()
                    if kb not in sh_cache:
                        th_l = np.asarray(th_dep, dtype=np.float64).tolist()
                        circs = []
                        for row in split.X_test:
                            b = {kol_parts["th_s"][i]: th_l[i] for i in range(4 * n)}
                            for q in range(n):
                                b[kol_parts["x_s"][q]] = float(row[q])
                            circs.append(kol_parts["qc_shot_tr"].assign_parameters(b))
                        res = sim.run(circs, shots=HW_SHOTS).result()
                        z_hat = np.zeros(len(split.X_test), dtype=np.float64)
                        for idx in range(len(split.X_test)):
                            cnt = res.get_counts(idx)
                            z_hat[idx] = (cnt.get("0", 0) - cnt.get("1", 0)) / float(HW_SHOTS)
                        sh_cache[kb] = z_hat

                    z_sh = sh_cache[kb]
                    preds_sh = np.where(z_sh >= 0.0, 1.0, -1.0)
                    hw_rows.append(
                        {
                            "n_qubits": n,
                            "dataset": ds,
                            "seed": seed,
                            "method": m_name,
                            "shots": HW_SHOTS,
                            "sim_mode": sim_mode,
                            "hw_shot_acc": float(np.mean(preds_sh == split.y_test)),
                            "hw_shot_flip_vs_ideal": float(np.mean(preds_sh != preds_ideal)),
                            "hw_shot_obs_disp_mae": float(np.mean(np.abs(z_sh - z_ideal))),
                        }
                    )
                del psi_te
                gc.collect()

            tmp_p = CACHE_DIR / f"hw_nq_{n}_seed_{seed}.json.tmp"
            with open(tmp_p, "w", encoding="utf-8") as f:
                json.dump({"n_qubits": n, "seed": seed, "elapsed": time.perf_counter() - t0, "hw_rows": hw_rows}, f)
            os.replace(tmp_p, hw_cache)
            print(f"[HW-shots] Finished n={n} seed={seed} ({sim_mode}) in {time.perf_counter() - t0:.1f}s", flush=True)
        del sim
        gc.collect()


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hw-shots-only", action="store_true", help="Internal Phase B subprocess for n=10,12 Aer shots")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.hw_shots_only:
        run_high_n_shot_phase()
        return

    t0 = time.perf_counter()
    _load_mnist_3_6_pool()

    routing_rows = compute_kolkata_routing_stats()
    _write_csv(RESULTS_DIR / "multi_qubit_routing_stats.csv", routing_rows)
    print("Saved multi_qubit_routing_stats.csv", flush=True)

    all_noiseless: List[Dict[str, Any]] = []
    all_aer: List[Dict[str, Any]] = []
    all_hw: List[Dict[str, Any]] = []

    tiers = [
        ((4, 6, 8), 4, 2),
        ((10,), 3, 4),
        ((12,), 2, 6),
    ]
    for q_group, n_workers, t_threads in tiers:
        tasks = [(n, s, t_threads) for n in q_group for s in SEEDS_5]
        print(f"Running Phase A for n in {q_group} ({len(tasks)} tasks, workers={n_workers}, torch_threads={t_threads})...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_run_nq_seed_worker, t): t for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                all_noiseless.extend(res["noiseless_rows"])
                all_aer.extend(res["aer_rows"])
                all_hw.extend(res["hw_rows"])
                print(
                    f"  [Phase A] n={res['n_qubits']} seed={res['seed']} done in {res['elapsed']:.1f}s "
                    f"({time.perf_counter() - t0:.1f}s wall)",
                    flush=True,
                )

    print("Launching Phase B (n=10, 12 FakeKolkataV2 1024-shot emulation)...", flush=True)
    env_b = os.environ.copy()
    env_b["QAM_AER_SHOT_SUBPROCESS"] = "1"
    env_b.pop("OMP_NUM_THREADS", None)
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), "--hw-shots-only"],
        env=env_b,
        check=True,
    )

    for n in (10, 12):
        for seed in SEEDS_HW_HIGH_N:
            with open(CACHE_DIR / f"hw_nq_{n}_seed_{seed}.json", "r", encoding="utf-8") as f:
                all_hw.extend(json.load(f)["hw_rows"])

    all_noiseless.sort(key=lambda r: (r["n_qubits"], r["dataset"], r["seed"], r["method"]))
    all_aer.sort(key=lambda r: (r["n_qubits"], r["dataset"], r["seed"], r["method"]))
    all_hw.sort(key=lambda r: (r["n_qubits"], r["dataset"], r["seed"], r["method"]))

    _write_csv(RESULTS_DIR / "multi_qubit_noiseless_per_seed.csv", all_noiseless)
    _write_csv(RESULTS_DIR / "multi_qubit_hardware_per_seed.csv", all_hw)

    agg_noiseless: Dict[str, Any] = {}
    paired_vs_tcq: Dict[str, Any] = {}
    agg_hw: Dict[str, Any] = {}
    pca_summary: Dict[str, Any] = {}

    for n in QUBIT_LIST:
        nk = f"n={n}"
        agg_noiseless[nk] = {}
        paired_vs_tcq[nk] = {}
        agg_hw[nk] = {}
        pca_summary[nk] = {}
        for ds in DATASETS:
            sub_ds = [r for r in all_noiseless if r["n_qubits"] == n and r["dataset"] == ds]
            pca_summary[nk][ds] = _mean_sd([r["pca_cum_var"] for r in sub_ds if r["method"] == "Continuous"])
            agg_noiseless[nk][ds] = {}
            methods = sorted({r["method"] for r in sub_ds})
            for m in methods:
                sub = [r for r in sub_ds if r["method"] == m]
                agg_noiseless[nk][ds][m] = {
                    "test_acc": _mean_sd([r["test_acc"] for r in sub]),
                    "test_mse": _mean_sd([r["test_mse"] for r in sub]),
                    "gamma_map": _mean_sd([r["gamma_map"] for r in sub]),
                    "gamma_ref": _mean_sd([r["gamma_ref"] for r in sub]),
                    "gamma_drift": _mean_sd([r["gamma_drift"] for r in sub]),
                }

            paired_vs_tcq[nk][ds] = {}
            tcq_map = {r["seed"]: r for r in sub_ds if r["method"] == "T-CQ"}
            for base_m in [m for m in methods if m != "T-CQ"]:
                b_map = {r["seed"]: r for r in sub_ds if r["method"] == base_m}
                acc_d = np.array([tcq_map[s]["test_acc"] - b_map[s]["test_acc"] for s in SEEDS_5])
                gmap_d = np.array([tcq_map[s]["gamma_map"] - b_map[s]["gamma_map"] for s in SEEDS_5])
                gref_d = np.array([tcq_map[s]["gamma_ref"] - b_map[s]["gamma_ref"] for s in SEEDS_5])
                paired_vs_tcq[nk][ds][f"T-CQ_minus_{base_m}"] = {
                    "acc_diff": _paired_t_ci(acc_d),
                    "acc_wtl": [int(np.sum(acc_d > 1e-12)), int(np.sum(np.abs(acc_d) <= 1e-12)), int(np.sum(acc_d < -1e-12))],
                    "gamma_map_diff": _paired_t_ci(gmap_d),
                    "gamma_ref_diff": _paired_t_ci(gref_d),
                }

            agg_hw[nk][ds] = {}
            sub_hw_ds = [r for r in all_hw if r["n_qubits"] == n and r["dataset"] == ds]
            for m in sorted({r["method"] for r in sub_hw_ds}):
                sub_h = [r for r in sub_hw_ds if r["method"] == m]
                entry: Dict[str, Any] = {
                    "n_seeds": len(sub_h),
                    "sim_mode": sub_h[0]["sim_mode"],
                    "hw_shot_acc": _mean_sd([r["hw_shot_acc"] for r in sub_h]),
                    "hw_shot_flip_vs_ideal": _mean_sd([r["hw_shot_flip_vs_ideal"] for r in sub_h]),
                    "hw_shot_obs_disp_mae": _mean_sd([r["hw_shot_obs_disp_mae"] for r in sub_h]),
                }
                if "hw_dm_acc" in sub_h[0]:
                    entry.update(
                        {
                            "hw_dm_acc": _mean_sd([r["hw_dm_acc"] for r in sub_h]),
                            "hw_dm_flip_vs_ideal": _mean_sd([r["hw_dm_flip_vs_ideal"] for r in sub_h]),
                            "hw_dm_obs_disp_mae": _mean_sd([r["hw_dm_obs_disp_mae"] for r in sub_h]),
                            "gamma_B_loc": _mean_sd([r["gamma_B_loc"] for r in sub_h]),
                            "gamma_B_ref": _mean_sd([r["gamma_B_ref"] for r in sub_h]),
                            "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in sub_h),
                            "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in sub_h),
                            "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in sub_h),
                        }
                    )
                agg_hw[nk][ds][m] = entry

    relax_rows = [r for r in all_noiseless if r["method"] == "T-CQ-Relax"]
    dm_hw_rows = [r for r in all_hw if "prop1_mixed_ok" in r]
    verification_checks = {
        "max_pytorch_vs_aer_z0_diff": max(max(r["max_z0_diff_a"], r["max_z0_diff_b"]) for r in all_aer),
        "max_pytorch_vs_aer_dfs_diff": max(r["max_dfs_diff"] for r in all_aer),
        "max_pytorch_vs_aer_gamma_diff": max(r["gamma_diff"] for r in all_aer),
        "all_minkowski_pure_ok": all(r["minkowski_ok"] for r in all_noiseless),
        "all_prop1_pure_ok": all(r["prop1_pure_ok"] for r in all_noiseless),
        "all_thm1_pure_ok": all(r["thm1_pure_ok"] for r in all_noiseless),
        "all_cor1_pure_ok": all(r["cor1_pure_ok"] for r in all_noiseless),
        "all_prop1_mixed_ok": all(r["prop1_mixed_ok"] for r in dm_hw_rows),
        "all_thm1_mixed_ok": all(r["thm1_mixed_ok"] for r in dm_hw_rows),
        "all_cor1_mixed_ok": all(r["cor1_mixed_ok"] for r in dm_hw_rows),
        "tcq_relax_same_codeword_fraction": float(np.mean([r["relax_same_as_tcq_dep"] for r in relax_rows])),
        "tcq_relax_max_dist_ratio": float(np.max([r["relax_max_ratio"] for r in relax_rows])),
        "tcq_relax_mean_dist_ratio": float(np.mean([r["relax_mean_ratio"] for r in relax_rows])),
        "n_noiseless_records": len(all_noiseless),
        "n_aer_records": len(all_aer),
        "n_hw_dm_records": len(dm_hw_rows),
        "n_hw_shot_records": len(all_hw),
    }

    summary = {
        "meta": {
            "backend_name": "FakeKolkataV2",
            "backend_num_qubits": 27,
            "qubit_list": list(QUBIT_LIST),
            "dm_qubit_list": list(DM_QUBIT_LIST),
            "seeds_noiseless_and_dm": SEEDS_5,
            "seeds_hw_high_n": SEEDS_HW_HIGH_N,
            "k": K_FIXED,
            "shots": HW_SHOTS,
            "datasets": list(DATASETS),
            "headline_methods_high_n": list(HEADLINE_METHODS),
            "elapsed_seconds": time.perf_counter() - t0,
        },
        "verification_checks": verification_checks,
        "routing_stats": routing_rows,
        "pca_explained_variance": pca_summary,
        "agg_noiseless": agg_noiseless,
        "paired_vs_tcq": paired_vs_tcq,
        "agg_hardware": agg_hw,
    }
    with open(RESULTS_DIR / "multi_qubit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"All done in {summary['meta']['elapsed_seconds']:.1f}s! Verification checks:")
    print(json.dumps(verification_checks, indent=2))


if __name__ == "__main__":
    main()
