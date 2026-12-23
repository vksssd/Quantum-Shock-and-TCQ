"""Ready-to-run IBM Heron r2 QPU scalability & ablation runner.

Workflow:
  1. --prepare-checkpoints : Classically train/cache checkpoints (exact SVD-free MPO-MPS
                             for any n in {4..30}) and compute exact noiseless metrics.
  2. --dry-run             : Transpile all ISA circuits for FakeFez/FakeMarrakesh, report
                             routing stats + estimated Open Plan QPU seconds, and run a
                             noisy MPS verification pass.
  3. --live                : Submit batched SamplerV2 jobs to a live IBM Heron r2 backend
                             (e.g. ibm_fez, ibm_marrakesh), saving job IDs immediately for
                             crash-safe recovery.
  4. --collect             : Retrieve finished live jobs, apply optional 2x2 readout
                             mitigation, and compute QPU accuracy / flip / MAE / shock.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env, "1")

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeKingston, FakeMarrakesh
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from datasets import SplitData, _load_mnist_3_6_pool, _minmax_pi_scale, _stratified_60_15_25
from vqc_core import (
    EPOCHS,
    LR,
    STE_QAT_11_GRID,
    TCQ_GRID,
    _selection_key,
    _tcq_lambda,
    circular_distance_np,
    circular_relaxation,
    phase_zero_codebook,
    quantize_circular_exact_torch,
    quantize_circular_numerical,
    quantize_euclidean_unwrapped,
    wrap_angle_np,
    wrap_angle_torch,
)

BASE_DIR = Path(__file__).resolve().parent
HERON_DIR = BASE_DIR / "heron_r2_results"
CKPT_DIR = HERON_DIR / "checkpoints"
SHOTS = 1024
SEED = 42


_CNOT_MPO_CACHE: Dict[Tuple[torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_cnot_ring_mpos(cdtype: torch.dtype, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (cdtype, dev)
    if key in _CNOT_MPO_CACHE:
        return _CNOT_MPO_CACHE[key]
    M0 = torch.zeros((2, 2, 4), dtype=cdtype, device=dev)
    for b0 in (0, 1):
        for w in (0, 1):
            M0[b0 ^ w, b0, 2 * b0 + w] = 1.0

    Mq = torch.zeros((4, 2, 2, 4), dtype=cdtype, device=dev)
    for c_in in (0, 1):
        for w in (0, 1):
            for bq in (0, 1):
                bp = bq ^ c_in
                Mq[2 * c_in + w, bp, bq, 2 * bp + w] = 1.0

    Mn = torch.zeros((4, 2, 2), dtype=cdtype, device=dev)
    for c_in in (0, 1):
        for w in (0, 1):
            for bn in (0, 1):
                bp = bn ^ c_in
                if bp == w:
                    Mn[2 * c_in + w, bp, bn] = 1.0
    _CNOT_MPO_CACHE[key] = (M0, Mq, Mn)
    return M0, Mq, Mn


def _apply_cnot_ring_exact_mps(cores: List[torch.Tensor]) -> None:
    """Apply CNOT(0->1)...CNOT(n-2->n-1)CNOT(n-1->0) via exact bond-4 MPO (no SVD)."""
    B, n = cores[0].shape[0], len(cores)
    M0, Mq, Mn = _get_cnot_ring_mpos(cores[0].dtype, cores[0].device)

    C0 = cores[0]
    cores[0] = torch.einsum("blar,pao->blpro", C0, M0).reshape(
        B, C0.shape[1], 2, C0.shape[3] * 4
    )

    for q in range(1, n - 1):
        Cq = cores[q]
        rL, rR = Cq.shape[1], Cq.shape[3]
        cores[q] = torch.einsum("blar,mpao->blmpro", Cq, Mq).reshape(
            B, rL * 4, 2, rR * 4
        )

    Cn = cores[n - 1]
    cores[n - 1] = torch.einsum("blar,mpa->blmpr", Cn, Mn).reshape(
        B, Cn.shape[1] * 4, 2, Cn.shape[3]
    )


def build_mps_cores(X_enc: torch.Tensor, theta: torch.Tensor) -> List[torch.Tensor]:
    """Build exact MPS representation of U(x; theta)|0>^n for L-layer circular ring."""
    n = X_enc.shape[1]
    cdtype = torch.complex64
    hx = 0.5 * X_enc.to(torch.float32)
    c, s = torch.cos(hx).to(cdtype), torch.sin(hx).to(cdtype)
    cores = [
        torch.stack([c[:, q], s[:, q]], dim=-1).unsqueeze(1).unsqueeze(-1)
        for q in range(n)
    ]
    for ell in range(theta.shape[0]):
        for q in range(n):
            hy = 0.5 * theta[ell, q, 0]
            hz = 0.5 * theta[ell, q, 1]
            cy, sy = torch.cos(hy).to(cdtype), torch.sin(hy).to(cdtype)
            ezm = torch.exp(-1j * hz.to(cdtype))
            ezp = torch.exp(1j * hz.to(cdtype))
            U = torch.stack(
                [torch.stack([ezm * cy, -ezm * sy]), torch.stack([ezp * sy, ezp * cy])]
            )
            cores[q] = torch.einsum("pa,blar->blpr", U, cores[q])
        _apply_cnot_ring_exact_mps(cores)
    return cores


def mps_forward_z0(X_enc: torch.Tensor, theta: torch.Tensor, micro_batch: int = 128) -> torch.Tensor:
    """Exact <Z_0> expectation via O(chi^3) 2-step MPS contraction (autograd-compatible, arbitrary n)."""
    outs: List[torch.Tensor] = []
    B = X_enc.shape[0]
    for start in range(0, B, micro_batch):
        xb = X_enc[start : start + micro_batch]
        cores = build_mps_cores(xb, theta)
        E = torch.ones((xb.shape[0], 1, 1), dtype=torch.complex64, device=xb.device)
        for q in range(xb.shape[1] - 1, 0, -1):
            C = cores[q]
            CR = torch.einsum("blar,brR->blaR", C, E)
            E = torch.einsum("blaR,bMaR->blM", CR, C.conj())
        C0d = cores[0][:, 0, :, :]
        p0 = torch.einsum("br,bR,brR->b", C0d[:, 0, :], C0d[:, 0, :].conj(), E).real
        p1 = torch.einsum("br,bR,brR->b", C0d[:, 1, :], C0d[:, 1, :].conj(), E).real
        outs.append(p0 - p1)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def mps_fubini_study_gamma(
    X_np: np.ndarray, theta_a: np.ndarray, theta_b: np.ndarray, micro_batch: int = 64
) -> float:
    """Exact pure-state Quantum Shock E_x[arccos(|<psi_a|psi_b>|)^2] via O(chi^3) MPS overlap."""
    X_t = torch.tensor(X_np, dtype=torch.float32)
    ta = torch.tensor(theta_a, dtype=torch.float32)
    tb = torch.tensor(theta_b, dtype=torch.float32)
    dfs_sq_list: List[np.ndarray] = []
    for start in range(0, X_t.shape[0], micro_batch):
        xb = X_t[start : start + micro_batch]
        ca = build_mps_cores(xb, ta)
        cb = build_mps_cores(xb, tb)
        E = torch.ones((xb.shape[0], 1, 1), dtype=torch.complex64)
        for q in range(xb.shape[1] - 1, -1, -1):
            CR = torch.einsum("blar,brR->blaR", ca[q], E)
            E = torch.einsum("blaR,bMaR->blM", CR, cb[q].conj())
        ov = E[:, 0, 0].abs().clamp(0.0, 1.0).numpy()
        dfs_sq_list.append(np.arccos(ov) ** 2)
    return float(np.mean(np.concatenate(dfs_sq_list)))


def load_dataset_for_n(name: str, n: int, seed: int = SEED) -> SplitData:
    if name == "breast_cancer":
        bc = load_breast_cancer()
        X = np.asarray(bc.data, dtype=np.float32)
        y = np.where(bc.target == 0, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)
        if n < X.shape[1]:
            pca = PCA(n_components=n, svd_solver="full", random_state=seed)
            X_tr_p = pca.fit_transform(X_tr_s)
            X_va_p = pca.transform(X_va_s)
            X_te_p = pca.transform(X_te_s)
            tag = f"bc_std_pca{n}"
        else:
            X_tr_p, X_va_p, X_te_p = X_tr_s, X_va_s, X_te_s
            tag = "bc_std_raw30_nopca"
        tr_m, va_m, te_m = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(tr_m.astype(np.float32), y_tr, va_m.astype(np.float32), y_va, te_m.astype(np.float32), y_te, tag)

    if name == "digits_3_8":
        dg = load_digits()
        mask = (dg.target == 3) | (dg.target == 8)
        X = (np.asarray(dg.data[mask], dtype=np.float32)) / 16.0
        y = np.where(dg.target[mask] == 3, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        pca = PCA(n_components=n, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr)
        X_va_p = pca.transform(X_va)
        X_te_p = pca.transform(X_te)
        tr_m, va_m, te_m = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(tr_m.astype(np.float32), y_tr, va_m.astype(np.float32), y_va, te_m.astype(np.float32), y_te, f"digits_pca{n}")

    if name == "mnist_3_6":
        X_3, X_6, _ = _load_mnist_3_6_pool()
        rng = np.random.default_rng(seed)
        n_per = min(300, len(X_3), len(X_6))
        idx_3 = rng.choice(len(X_3), size=n_per, replace=False)
        idx_6 = rng.choice(len(X_6), size=n_per, replace=False)
        X_sub = np.vstack([X_3[idx_3], X_6[idx_6]]) / 255.0
        y_sub = np.concatenate([np.full(n_per, -1.0, dtype=np.float32), np.full(n_per, 1.0, dtype=np.float32)])
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X_sub, y_sub, seed)
        pca = PCA(n_components=n, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr)
        X_va_p = pca.transform(X_va)
        X_te_p = pca.transform(X_te)
        tr_m, va_m, te_m = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(tr_m.astype(np.float32), y_tr, va_m.astype(np.float32), y_va, te_m.astype(np.float32), y_te, f"mnist600_pca{n}")

    raise ValueError(f"Unknown dataset: {name}")


def _eval_mps_split(X_np: np.ndarray, y_np: np.ndarray, theta_np: np.ndarray) -> Tuple[np.ndarray, float, float]:
    with torch.no_grad():
        scores = mps_forward_z0(
            torch.tensor(X_np, dtype=torch.float32),
            torch.tensor(theta_np, dtype=torch.float32),
        ).numpy()
    mse = float(np.mean((scores - y_np) ** 2))
    preds = np.where(scores >= 0.0, 1.0, -1.0)
    acc = float(np.mean(preds == y_np))
    return scores, mse, acc


def _init_theta_n(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(2, n, 2)).astype(np.float32)


def _fit_prior_ckm_ptq(theta_ref: np.ndarray, K: int, seed: int) -> np.ndarray:
    """Task-independent per-coordinate circular K-Means PTQ (generalized to 4n angles)."""
    flat = np.asarray(theta_ref, dtype=np.float64).reshape(-1)
    n_p = len(flat)
    baseline_seed = seed if K == 8 else seed + 100000 * K
    rng_prior = np.random.default_rng(baseline_seed)
    _ = rng_prior.uniform(-np.pi, np.pi, size=(n_p, K))
    z = rng_prior.uniform(-np.pi, np.pi, size=(500, n_p))
    out = np.zeros(n_p, dtype=np.float32)
    for coord in range(n_p):
        z_c = z[:, coord]
        rng_r = np.random.default_rng(baseline_seed + coord)
        best_inertia = np.inf
        best_centers = None
        for _ in range(10):
            centers = z_c[rng_r.choice(len(z_c), size=K, replace=False)].copy()
            for _it in range(200):
                d = np.abs(wrap_angle_np(z_c[:, None] - centers[None, :])) ** 2
                assign = np.argmin(d, axis=1)
                new_c = centers.copy()
                for j in range(K):
                    m = assign == j
                    if np.any(m):
                        s_s, c_s = np.sin(z_c[m]).sum(), np.cos(z_c[m]).sum()
                        new_c[j] = 0.0 if (s_s == 0.0 and c_s == 0.0) else np.arctan2(s_s, c_s)
                if np.max(np.abs(wrap_angle_np(new_c - centers))) < 1e-7:
                    centers = new_c
                    break
                centers = new_c
            inertia = float((np.abs(wrap_angle_np(z_c[:, None] - centers[None, :])) ** 2).min(axis=1).sum())
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
        assert best_centers is not None
        out[coord] = quantize_circular_numerical(flat[coord : coord + 1], best_centers)[0]
    return out.reshape(theta_ref.shape)


def train_mps_suite_for_cell(
    split: SplitData,
    n: int,
    K: int,
    seed: int,
    epochs: int = EPOCHS,
) -> Dict[str, Any]:
    """Train all comparative methods classically via exact SVD-free MPO-MPS (vqc_core-aligned)."""
    X_tr = torch.tensor(split.X_train, dtype=torch.float32)
    y_tr = torch.tensor(split.y_train, dtype=torch.float32)
    theta0 = _init_theta_n(n, seed)
    cb = phase_zero_codebook(K)
    cb_t = torch.tensor(cb, dtype=torch.float32)

    theta_t = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([theta_t], lr=LR)
    best_cont_key = None
    best_cont_theta = None
    warm: Dict[int, Tuple[np.ndarray, Dict[str, Any]]] = {}

    warm_epochs = {int(np.floor(t * epochs)) - 1 for t in (0.4, 0.6, 0.8)}
    for ep in range(epochs):
        opt.zero_grad()
        z = mps_forward_z0(X_tr, theta_t)
        loss = torch.mean((z - y_tr) ** 2)
        loss.backward()
        opt.step()
        raw_np = theta_t.detach().numpy().copy()
        _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, raw_np)
        key = _selection_key(acc_v, mse_v, 0.0, ep)
        if best_cont_key is None or key < best_cont_key:
            best_cont_key = key
            best_cont_theta = raw_np.copy()
        if ep in warm_epochs:
            warm[ep] = (raw_np.copy(), copy.deepcopy(opt.state_dict()))

    assert best_cont_theta is not None
    dep_cptq = quantize_circular_numerical(best_cont_theta, cb)
    dep_eptq = quantize_euclidean_unwrapped(best_cont_theta, cb)
    dep_ckm = _fit_prior_ckm_ptq(best_cont_theta, K, seed)

    best_tcq_key = None
    best_tcq_raw = None
    best_tcq_dep = None
    for cand_idx, (tau, r_val, lam_max) in enumerate(TCQ_GRID):
        th = int(np.floor(tau * epochs))
        base_np, base_state = warm[th - 1]
        p = torch.tensor(base_np, dtype=torch.float32, requires_grad=True)
        o = torch.optim.Adam([p], lr=LR)
        o.load_state_dict(copy.deepcopy(base_state))
        for ep in range(th, epochs):
            lam_t = _tcq_lambda(ep, epochs, tau, r_val, lam_max)
            o.zero_grad()
            z = mps_forward_z0(X_tr, p)
            l_task = torch.mean((z - y_tr) ** 2)
            l_geom = torch.mean(torch.sin(0.5 * K * p) ** 2)
            (l_task + lam_t * l_geom).backward()
            o.step()
            raw_np = p.detach().numpy().copy()
            dep_np = quantize_circular_numerical(raw_np, cb)
            _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, dep_np)
            mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
            k = (*_selection_key(acc_v, mse_v, mean_dist, ep), cand_idx)
            if best_tcq_key is None or k < best_tcq_key:
                best_tcq_key = k
                best_tcq_raw = raw_np.copy()
                best_tcq_dep = dep_np.copy()

    assert best_tcq_raw is not None
    raw_rel = circular_relaxation(best_tcq_raw, cb, alpha=0.5, steps=3)
    dep_rel = quantize_circular_numerical(raw_rel, cb)

    best_ste_key = None
    best_ste_raw = None
    best_ste_dep = None
    for cand_idx, (lr_c, tau_s) in enumerate(STE_QAT_11_GRID):
        th_s = int(np.floor(tau_s * epochs))
        if abs(lr_c - LR) < 1e-12 and (th_s - 1) in warm:
            base_np, base_state = warm[th_s - 1]
            p = torch.tensor(base_np, dtype=torch.float32, requires_grad=True)
            o = torch.optim.Adam([p], lr=lr_c)
            o.load_state_dict(copy.deepcopy(base_state))
            start_ep = th_s
        else:
            p = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
            o = torch.optim.Adam([p], lr=lr_c)
            start_ep = 0
        for ep in range(start_ep, epochs):
            o.zero_grad()
            if ep >= th_s:
                q_p = quantize_circular_exact_torch(p, cb_t)
                p_fwd = p + (q_p - p).detach()
            else:
                p_fwd = p
            z = mps_forward_z0(X_tr, p_fwd)
            torch.mean((z - y_tr) ** 2).backward()
            o.step()
            if ep >= th_s:
                raw_np = p.detach().numpy().copy()
                dep_np = quantize_circular_numerical(raw_np, cb)
                _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, dep_np)
                mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
                k = (*_selection_key(acc_v, mse_v, mean_dist, ep), cand_idx)
                if best_ste_key is None or k < best_ste_key:
                    best_ste_key = k
                    best_ste_raw = raw_np.copy()
                    best_ste_dep = dep_np.copy()

    sinreq_grid = [(True, 0.1), (True, 0.3), (True, 0.6), (False, 0.1), (False, 0.3), (False, 0.6)]
    best_sr_key = None
    best_sr_raw = None
    best_sr_dep = None
    for cand_idx, (is_ramp, lam_max) in enumerate(sinreq_grid):
        p = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
        o = torch.optim.Adam([p], lr=LR)
        for ep in range(epochs):
            lam_t = _tcq_lambda(ep, epochs, 0.0, 5.0, lam_max) if is_ramp else lam_max
            o.zero_grad()
            z = mps_forward_z0(X_tr, p)
            l_task = torch.mean((z - y_tr) ** 2)
            l_geom = torch.mean(torch.sin(0.5 * K * p) ** 2)
            (l_task + lam_t * l_geom).backward()
            o.step()
            raw_np = p.detach().numpy().copy()
            dep_np = quantize_circular_numerical(raw_np, cb)
            _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, dep_np)
            mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
            k = (*_selection_key(acc_v, mse_v, mean_dist, ep), cand_idx)
            if best_sr_key is None or k < best_sr_key:
                best_sr_key = k
                best_sr_raw = raw_np.copy()
                best_sr_dep = dep_np.copy()

    p = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
    o = torch.optim.Adam([p], lr=LR)
    delta_half_sq = float((np.pi / K) ** 2)
    gen_bh = torch.Generator().manual_seed(seed + 70000 + 1000 * K)
    best_bh_key = best_bh_raw = best_bh_dep = None
    for ep in range(epochs):
        T_t = 2.0 * ((0.05 / 2.0) ** (ep / float(max(epochs - 1, 1))))
        denom = T_t * delta_half_sq
        o.zero_grad()
        with torch.no_grad():
            p_flat = p.view(-1)
            diff = wrap_angle_torch(p_flat.unsqueeze(-1) - cb_t.unsqueeze(0))
            probs = torch.softmax(-(diff ** 2) / denom, dim=-1)
            j_tilde = torch.multinomial(probs, num_samples=1, generator=gen_bh).squeeze(-1)
            q_sample = cb_t[j_tilde].view_as(p)
        p_fwd = p + (q_sample - p).detach()
        z = mps_forward_z0(X_tr, p_fwd)
        torch.mean((z - y_tr) ** 2).backward()
        o.step()
        raw_np = p.detach().numpy().copy()
        dep_np = quantize_circular_numerical(raw_np, cb)
        _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, dep_np)
        mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
        k = _selection_key(acc_v, mse_v, mean_dist, ep)
        if best_bh_key is None or k < best_bh_key:
            best_bh_key = k
            best_bh_raw = raw_np.copy()
            best_bh_dep = dep_np.copy()

    p = torch.tensor(theta0, dtype=torch.float32, requires_grad=True)
    o = torch.optim.Adam([p], lr=LR)
    half_cell = float(np.pi / K)
    gen_ni = torch.Generator().manual_seed(seed + 50000)
    best_ni_key = best_ni_raw = best_ni_dep = None
    for ep in range(epochs):
        o.zero_grad()
        noise = (torch.rand(theta0.shape, generator=gen_ni, dtype=torch.float32) * 2.0 - 1.0) * half_cell
        z = mps_forward_z0(X_tr, p + noise)
        torch.mean((z - y_tr) ** 2).backward()
        o.step()
        raw_np = p.detach().numpy().copy()
        dep_np = quantize_circular_numerical(raw_np, cb)
        _, mse_v, acc_v = _eval_mps_split(split.X_val, split.y_val, dep_np)
        mean_dist = float(np.mean(circular_distance_np(raw_np, dep_np)))
        k = _selection_key(acc_v, mse_v, mean_dist, ep)
        if best_ni_key is None or k < best_ni_key:
            best_ni_key = k
            best_ni_raw = raw_np.copy()
            best_ni_dep = dep_np.copy()

    return {
        "Continuous": {"raw": best_cont_theta, "dep": best_cont_theta},
        "Circular-PTQ": {"raw": best_cont_theta, "dep": dep_cptq},
        "Euclidean-PTQ": {"raw": best_cont_theta, "dep": dep_eptq},
        "Prior-CKM-PTQ": {"raw": best_cont_theta, "dep": dep_ckm},
        "STE-QAT-11": {"raw": best_ste_raw, "dep": best_ste_dep},
        "SinReQ-tau0": {"raw": best_sr_raw, "dep": best_sr_dep},
        "Bhattacharjee-StochQAT": {"raw": best_bh_raw, "dep": best_bh_dep},
        "NI-QAT": {"raw": best_ni_raw, "dep": best_ni_dep},
        "T-CQ": {"raw": best_tcq_raw, "dep": best_tcq_dep},
        "T-CQ-Relax": {"raw": raw_rel, "dep": dep_rel},
    }


def build_vqc_circuit(x_vec: np.ndarray, theta: np.ndarray) -> QuantumCircuit:
    n = len(x_vec)
    qc = QuantumCircuit(n, 1)
    for q in range(n):
        qc.ry(float(x_vec[q]), q)
    for ell in range(theta.shape[0]):
        for q in range(n):
            qc.ry(float(theta[ell, q, 0]), q)
            qc.rz(float(theta[ell, q, 1]), q)
        for q in range(n):
            qc.cx(q, (q + 1) % n)
    qc.measure(0, 0)
    return qc


def build_readout_cal_circuits(phys_q0: int, num_qubits: int) -> List[QuantumCircuit]:
    c0 = QuantumCircuit(num_qubits, 1)
    c0.measure(phys_q0, 0)
    c1 = QuantumCircuit(num_qubits, 1)
    c1.x(phys_q0)
    c1.measure(phys_q0, 0)
    return [c0, c1]


def stratified_subset_indices(y_test: np.ndarray, count: int, seed: int = SEED) -> np.ndarray:
    if count >= len(y_test):
        return np.arange(len(y_test))
    rng = np.random.default_rng(seed + 777)
    idx_neg = np.where(y_test < 0)[0]
    idx_pos = np.where(y_test > 0)[0]
    n_neg = count // 2
    n_pos = count - n_neg
    sel = np.concatenate([
        rng.choice(idx_neg, size=min(n_neg, len(idx_neg)), replace=False),
        rng.choice(idx_pos, size=min(n_pos, len(idx_pos)), replace=False),
    ])
    return np.sort(sel)


def get_fake_heron_backend(name: str):
    mapping = {"FakeFez": FakeFez, "FakeMarrakesh": FakeMarrakesh, "FakeKingston": FakeKingston}
    if name not in mapping:
        raise ValueError(f"Unsupported fake backend {name}; choose from {list(mapping)}")
    return mapping[name]()


def _ckpt_dir(smoke: bool, tag: str = "full_v2") -> Path:
    return CKPT_DIR / ("smoke" if smoke else tag)


def _train_cell_job(task: Tuple[str, int, int, int, str, bool]) -> Tuple[str, Dict[str, Any]]:
    ds, n, K, epochs, cdir_str, smoke = task
    cdir = Path(cdir_str)
    key = f"{ds}_n{n}_K{K}"
    ckpt_path = cdir / f"{key}.npz"
    meta_path = cdir / f"{key}.json"
    if ckpt_path.exists() and meta_path.exists() and not smoke:
        print(f"[skip] cached {key}", flush=True)
        return key, json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    split = load_dataset_for_n(ds, n, SEED)
    if smoke:
        split = SplitData(
            split.X_train[:64], split.y_train[:64],
            split.X_val[:32], split.y_val[:32],
            split.X_test, split.y_test, split.source_info,
        )
    res = train_mps_suite_for_cell(split, n, K, SEED, epochs=epochs)

    arrays: Dict[str, np.ndarray] = {
        "X_test": split.X_test,
        "y_test": split.y_test,
    }
    metrics: Dict[str, Any] = {"dataset": ds, "n": n, "K": K, "split_tag": split.source_info, "methods": {}}
    for m, pair in res.items():
        arrays[f"{m}__raw"] = pair["raw"]
        arrays[f"{m}__dep"] = pair["dep"]
        scores, _, acc = _eval_mps_split(split.X_test, split.y_test, pair["dep"])
        raw_scores, _, _ = _eval_mps_split(split.X_test, split.y_test, pair["raw"])
        g_map = mps_fubini_study_gamma(split.X_test, pair["raw"], pair["dep"]) if m != "Continuous" else 0.0
        g_ref = mps_fubini_study_gamma(split.X_test, res["Continuous"]["dep"], pair["dep"]) if m != "Continuous" else 0.0
        arrays[f"{m}__ideal_scores"] = scores
        arrays[f"{m}__raw_ideal_scores"] = raw_scores
        metrics["methods"][m] = {
            "noiseless_test_acc": acc,
            "gamma_map": g_map,
            "gamma_ref": g_ref,
        }
    metrics["elapsed_train_s"] = time.perf_counter() - t0
    tmp_npz = cdir / f".tmp_{os.getpid()}_{key}.npz"
    tmp_json = cdir / f".tmp_{os.getpid()}_{key}.json"
    np.savez(tmp_npz, **arrays)
    tmp_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    os.replace(tmp_npz, ckpt_path)
    os.replace(tmp_json, meta_path)
    print(f"[trained-v2] {key} in {metrics['elapsed_train_s']:.1f}s | T-CQ acc={metrics['methods']['T-CQ']['noiseless_test_acc']:.3f}, g_map={metrics['methods']['T-CQ']['gamma_map']:.4f}", flush=True)
    return key, metrics


def prepare_checkpoints(budget_mode: str, smoke: bool = False, workers: int = 1) -> None:
    HERON_DIR.mkdir(parents=True, exist_ok=True)
    cdir = _ckpt_dir(smoke)
    cdir.mkdir(parents=True, exist_ok=True)
    epochs = 6 if smoke else EPOCHS

    if smoke:
        stage_specs = [("mnist_3_6", 4, 8), ("breast_cancer", 12, 8)]
    elif budget_mode == "compact":
        stage_specs = [
            ("mnist_3_6", 4, 8), ("mnist_3_6", 12, 8), ("mnist_3_6", 20, 8),
            ("breast_cancer", 12, 8), ("breast_cancer", 30, 8),
            ("digits_3_8", 12, 4), ("digits_3_8", 12, 8), ("digits_3_8", 12, 16),
        ]
    else:
        stage_specs = (
            [("mnist_3_6", n, 8) for n in (4, 8, 12, 16, 20, 24)]
            + [("breast_cancer", n, 8) for n in (4, 12, 20, 30)]
            + [("digits_3_8", 12, k) for k in (4, 8, 16)]
            + [("digits_3_8", 16, 8)]
        )

    ordered = sorted(stage_specs, key=lambda x: (-x[1], x[0], x[2]))
    tasks = [(ds, n, K, epochs, str(cdir), smoke) for ds, n, K in ordered]
    manifest: Dict[str, Any] = {}
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_train_cell_job, t) for t in tasks]
            for fut in as_completed(futs):
                key, metrics = fut.result()
                manifest[key] = metrics
    else:
        for t in tasks:
            key, metrics = _train_cell_job(t)
            manifest[key] = metrics

    (HERON_DIR / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def assemble_qpu_plan(backend, budget_mode: str, smoke: bool = False) -> Tuple[List[QuantumCircuit], List[Dict[str, Any]], Dict[int, int]]:
    """Build transpiled ISA circuits & metadata list for Heron r2 execution."""
    n_samples = 4 if smoke else (10 if budget_mode == "compact" else 15)
    raw_circuits: List[QuantumCircuit] = []
    meta_rows: List[Dict[str, Any]] = []
    seen_phys_q0: Dict[int, int] = {}

    if smoke:
        jobs = [
            ("stage1", "mnist_3_6", 4, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], []),
            ("stage1", "breast_cancer", 12, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], ["T-CQ"]),
        ]
    elif budget_mode == "compact":
        jobs = (
            [("stage1", "mnist_3_6", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], ["T-CQ"] if n == 12 else []) for n in (4, 12, 20)]
            + [("stage1", "breast_cancer", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], []) for n in (12, 30)]
            + [("stage2", "digits_3_8", 12, k, ["Circular-PTQ", "Euclidean-PTQ", "STE-QAT-11", "SinReQ-tau0", "T-CQ"], []) for k in (4, 8, 16)]
        )
    else:
        jobs = (
            [("stage1", "mnist_3_6", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], ["T-CQ"] if n in (8, 12, 20) else []) for n in (4, 8, 12, 16, 20, 24)]
            + [("stage1", "breast_cancer", n, 8, ["Continuous", "Circular-PTQ", "STE-QAT-11", "T-CQ"], []) for n in (4, 12, 20, 30)]
            + [("stage2", "digits_3_8", 12, k, ["Circular-PTQ", "Euclidean-PTQ", "STE-QAT-11", "SinReQ-tau0", "T-CQ"], ["T-CQ", "STE-QAT-11"] if k == 8 else []) for k in (4, 8, 16)]
            + [("stage2", "digits_3_8", 16, 8, ["T-CQ", "STE-QAT-11"], ["T-CQ", "STE-QAT-11"])]
        )

    layout_cache: Dict[int, List[int]] = {}
    routing_summary: Dict[int, Dict[str, int]] = {}
    for _, ds, n, K, dep_ms, raw_ms in jobs:
        if n in layout_cache:
            continue
        tmpl = build_vqc_circuit(np.zeros(n), np.zeros((2, n, 2)))
        tr_tmpl = transpile(tmpl, backend=backend, optimization_level=3, seed_transpiler=SEED)
        lay = tr_tmpl.layout.initial_index_layout(filter_ancillas=True)
        meas_ops = [inst for inst in tr_tmpl.data if inst.operation.name == "measure"]
        phys_q0 = int(tr_tmpl.find_bit(meas_ops[0].qubits[0]).index)
        layout_cache[n] = lay
        seen_phys_q0[n] = phys_q0
        ops = tr_tmpl.count_ops()
        routing_summary[n] = {"depth": tr_tmpl.depth(), "cz": int(ops.get("cz", 0)), "sx": int(ops.get("sx", 0)), "phys_q0": phys_q0}

    cdir = _ckpt_dir(smoke)
    for stage, ds, n, K, dep_ms, raw_ms in jobs:
        ckpt = np.load(cdir / f"{ds}_n{n}_K{K}.npz")
        X_te, y_te = ckpt["X_test"], ckpt["y_test"]
        sel = stratified_subset_indices(y_te, n_samples, SEED)
        for m in dep_ms:
            th_dep = ckpt[f"{m}__dep"]
            ideal_scores = ckpt[f"{m}__ideal_scores"]
            for idx in sel:
                qc = build_vqc_circuit(X_te[idx], th_dep)
                raw_circuits.append(qc)
                meta_rows.append({
                    "stage": stage, "kind": "dep", "dataset": ds, "n": n, "K": K,
                    "method": m, "sample_idx": int(idx), "y_true": float(y_te[idx]),
                    "ideal_z0": float(ideal_scores[idx]), "phys_q0": seen_phys_q0[n],
                })
        for m in raw_ms:
            th_raw = ckpt[f"{m}__raw"]
            raw_ideal_scores = ckpt[f"{m}__raw_ideal_scores"]
            for idx in sel:
                qc = build_vqc_circuit(X_te[idx], th_raw)
                raw_circuits.append(qc)
                meta_rows.append({
                    "stage": stage, "kind": "raw", "dataset": ds, "n": n, "K": K,
                    "method": m, "sample_idx": int(idx), "y_true": float(y_te[idx]),
                    "ideal_z0": float(raw_ideal_scores[idx]), "phys_q0": seen_phys_q0[n],
                })

    isa_circuits: List[QuantumCircuit] = []
    for qc, meta in zip(raw_circuits, meta_rows):
        n = meta["n"]
        isa = transpile(qc, backend=backend, initial_layout=layout_cache[n], optimization_level=3, seed_transpiler=SEED)
        meas_ops = [inst for inst in isa.data if inst.operation.name == "measure"]
        meta["phys_q0"] = int(isa.find_bit(meas_ops[0].qubits[0]).index)
        isa_circuits.append(isa)

    unique_q0s = sorted({m["phys_q0"] for m in meta_rows})
    for pq0 in unique_q0s:
        for state_bit, cal_qc in enumerate(build_readout_cal_circuits(pq0, backend.num_qubits)):
            isa_cal = transpile(cal_qc, backend=backend, optimization_level=0)
            isa_circuits.append(isa_cal)
            meta_rows.append({
                "stage": "stage3_cal", "kind": f"cal_{state_bit}", "dataset": "cal",
                "n": 1, "K": 0, "method": "cal", "sample_idx": state_bit,
                "y_true": 1.0 if state_bit == 0 else -1.0, "ideal_z0": 1.0 if state_bit == 0 else -1.0,
                "phys_q0": pq0,
            })

    (HERON_DIR / "routing_summary.json").write_text(json.dumps(routing_summary, indent=2), encoding="utf-8")
    return isa_circuits, meta_rows, seen_phys_q0


def _z0_from_counts(counts: Dict[str, int]) -> float:
    tot = sum(counts.values())
    c0 = sum(v for k, v in counts.items() if k.replace(" ", "")[-1] == "0")
    return float((2 * c0 - tot) / tot)


def run_dry(backend_name: str, budget_mode: str, smoke: bool) -> None:
    bk = get_fake_heron_backend(backend_name)
    isa_circuits, meta_rows, _ = assemble_qpu_plan(bk, budget_mode, smoke=smoke)
    est_qpu_s = len(isa_circuits) * 0.32
    print(f"[dry-run] backend={bk.name} ({bk.num_qubits}q), total ISA circuits={len(isa_circuits)}, shots={SHOTS}, est_qpu_time~={est_qpu_s:.1f}s ({est_qpu_s/60:.2f} min)", flush=True)
    routing_summary = json.loads((HERON_DIR / "routing_summary.json").read_text(encoding="utf-8"))
    print(f"[dry-run] routing summary: {routing_summary}", flush=True)

    sim = AerSimulator.from_backend(bk, method="matrix_product_state")
    idxs = sorted({0, len(isa_circuits) // 3, (2 * len(isa_circuits)) // 3, len(isa_circuits) - 1})[:4]
    sample_circs = [isa_circuits[i] for i in idxs]
    res = sim.run(sample_circs, shots=256).result()
    checked_rows = []
    for pos, idx in enumerate(idxs):
        z_est = _z0_from_counts(res.get_counts(pos))
        row = dict(meta_rows[idx])
        row["dryrun_z0"] = z_est
        checked_rows.append(row)
    print(f"[dry-run] Executed {len(checked_rows)} representative ISA circuits on noisy 156q {bk.name} MPS twin (z0[0]={checked_rows[0]['dryrun_z0']:.4f} vs ideal={checked_rows[0]['ideal_z0']:.4f}; z0[-1]={checked_rows[-1]['dryrun_z0']:.4f} vs ideal={checked_rows[-1]['ideal_z0']:.4f}).", flush=True)
    (HERON_DIR / "dryrun_manifest.json").write_text(json.dumps(checked_rows, indent=2), encoding="utf-8")


def _open_runtime_service() -> QiskitRuntimeService:
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    if token:
        return (
            QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
            if instance
            else QiskitRuntimeService(token=token)
        )
    return QiskitRuntimeService(instance=instance) if instance else QiskitRuntimeService()


def submit_live(backend_name: str, budget_mode: str, batch_size: int = 200) -> None:
    service = _open_runtime_service()

    bk = service.backend(backend_name)
    isa_circuits, meta_rows, _ = assemble_qpu_plan(bk, budget_mode, smoke=False)
    est_qpu_s = len(isa_circuits) * 0.32
    print(f"[live] backend={bk.name} ({bk.num_qubits}q), total ISA circuits={len(isa_circuits)}, est_qpu_time~={est_qpu_s:.1f}s", flush=True)
    if est_qpu_s > 540:
        raise RuntimeError(f"Estimated QPU time {est_qpu_s:.1f}s exceeds 540s safety cap.")

    sampler = SamplerV2(mode=bk)
    jobs_record: List[Dict[str, Any]] = []
    jobs_path = HERON_DIR / "live_jobs.json"
    (HERON_DIR / "live_meta.json").write_text(json.dumps(meta_rows, indent=2), encoding="utf-8")

    for start in range(0, len(isa_circuits), batch_size):
        chunk = isa_circuits[start : start + batch_size]
        job = sampler.run(chunk, shots=SHOTS)
        rec = {"job_id": job.job_id(), "start": start, "end": start + len(chunk), "backend": bk.name}
        jobs_record.append(rec)
        jobs_path.write_text(json.dumps(jobs_record, indent=2), encoding="utf-8")
        print(f"[submitted] job_id={rec['job_id']} circuits=[{rec['start']}:{rec['end']}]", flush=True)

    print("[live] All jobs submitted and saved to live_jobs.json. Run --collect to gather results.", flush=True)


def collect_live() -> None:
    service = _open_runtime_service()
    jobs_record = json.loads((HERON_DIR / "live_jobs.json").read_text(encoding="utf-8"))
    meta_rows = json.loads((HERON_DIR / "live_meta.json").read_text(encoding="utf-8"))

    for rec in jobs_record:
        job = service.job(rec["job_id"])
        print(f"[waiting] {rec['job_id']} status={job.status()}", flush=True)
        pub_res = job.result()
        for offset, idx in enumerate(range(rec["start"], rec["end"])):
            counts = pub_res[offset].data.c.get_counts()
            meta_rows[idx]["qpu_z0"] = _z0_from_counts(counts)

    cal_map: Dict[int, Dict[int, float]] = {}
    for row in meta_rows:
        if row["stage"] == "stage3_cal":
            cal_map.setdefault(row["phys_q0"], {})[row["sample_idx"]] = row["qpu_z0"]

    for row in meta_rows:
        if row["stage"] == "stage3_cal":
            row["qpu_z0_mitigated"] = row["qpu_z0"]
            continue
        pq0 = row["phys_q0"]
        z_cal0 = cal_map[pq0][0]
        z_cal1 = cal_map[pq0][1]
        a = max((z_cal0 - z_cal1) / 2.0, 1e-3)
        b = (z_cal0 + z_cal1) / 2.0
        row["qpu_z0_mitigated"] = float(np.clip((row["qpu_z0"] - b) / a, -1.0, 1.0))

    out_csv = HERON_DIR / "heron_r2_per_circuit.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)

    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in meta_rows:
        if row["stage"] == "stage3_cal":
            continue
        gkey = (row["stage"], row["dataset"], row["n"], row["K"], row["method"], row["kind"])
        grouped.setdefault(gkey, []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    for gkey, rows in sorted(grouped.items()):
        stage, ds, n, K, m, kind = gkey
        y_t = np.array([r["y_true"] for r in rows])
        z_id = np.array([r["ideal_z0"] for r in rows])
        z_raw = np.array([r["qpu_z0"] for r in rows])
        z_mit = np.array([r["qpu_z0_mitigated"] for r in rows])
        pred_id = np.where(z_id >= 0.0, 1.0, -1.0)
        pred_raw = np.where(z_raw >= 0.0, 1.0, -1.0)
        pred_mit = np.where(z_mit >= 0.0, 1.0, -1.0)
        summary_rows.append({
            "stage": stage, "dataset": ds, "n": n, "K": K, "method": m, "kind": kind,
            "n_samples": len(rows),
            "ideal_acc": float(np.mean(pred_id == y_t)),
            "qpu_raw_acc": float(np.mean(pred_raw == y_t)),
            "qpu_mit_acc": float(np.mean(pred_mit == y_t)),
            "qpu_raw_mae": float(np.mean(np.abs(z_raw - z_id))),
            "qpu_mit_mae": float(np.mean(np.abs(z_mit - z_id))),
            "qpu_raw_flip": float(np.mean(pred_raw != pred_id)),
            "qpu_mit_flip": float(np.mean(pred_mit != pred_id)),
        })

    sum_csv = HERON_DIR / "heron_r2_summary.csv"
    if summary_rows:
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    pair_map: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = {}
    for row in meta_rows:
        if row["stage"] == "stage3_cal":
            continue
        pkey = (row["dataset"], row["n"], row["K"], row["method"], row["sample_idx"])
        pair_map.setdefault(pkey, {})[row["kind"]] = row

    shock_groups: Dict[Tuple[Any, ...], List[Tuple[float, float, float]]] = {}
    for (ds, n, K, m, _), d in pair_map.items():
        if "raw" in d and "dep" in d:
            s_id = abs(d["raw"]["ideal_z0"] - d["dep"]["ideal_z0"])
            s_raw = abs(d["raw"]["qpu_z0"] - d["dep"]["qpu_z0"])
            s_mit = abs(d["raw"]["qpu_z0_mitigated"] - d["dep"]["qpu_z0_mitigated"])
            shock_groups.setdefault((ds, n, K, m), []).append((s_id, s_raw, s_mit))

    shock_rows: List[Dict[str, Any]] = []
    for (ds, n, K, m), vals in sorted(shock_groups.items()):
        arr = np.array(vals)
        shock_rows.append({
            "dataset": ds, "n": n, "K": K, "method": m, "n_pairs": len(vals),
            "ideal_local_shock": float(arr[:, 0].mean()),
            "qpu_raw_local_shock": float(arr[:, 1].mean()),
            "qpu_mit_local_shock": float(arr[:, 2].mean()),
        })
    shock_csv = HERON_DIR / "heron_r2_shock_summary.csv"
    if shock_rows:
        with open(shock_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(shock_rows[0].keys()))
            w.writeheader()
            w.writerows(shock_rows)

    (HERON_DIR / "heron_r2_results.json").write_text(json.dumps(meta_rows, indent=2), encoding="utf-8")
    print(f"[collected] Saved QPU results to {out_csv}, {sum_csv}, and {shock_csv}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-checkpoints", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--backend", type=str, default="FakeFez")
    parser.add_argument("--budget-mode", type=str, choices=("compact", "full"), default="full")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.prepare_checkpoints:
        prepare_checkpoints(args.budget_mode, smoke=args.smoke, workers=args.workers)
    if args.dry_run:
        run_dry(args.backend, args.budget_mode, smoke=args.smoke)
    if args.live:
        submit_live(args.backend, args.budget_mode)
    if args.collect:
        collect_live()


if __name__ == "__main__":
    main()
