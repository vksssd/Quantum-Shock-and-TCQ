"""PyTorch 4-qubit VQC simulator, quantizers, T-CQ training, and Quantum Shock metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

N_QUBITS = 4
N_LAYERS = 2
N_PARAMS = 16  # 2 layers * 4 qubits * 2 angles (Ry, Rz)
EPOCHS = 100
LR = 0.05
EPS_TIE = 1e-12

TCQ_GRID: List[Tuple[float, float, float]] = [
    (0.4, 5.0, 0.1),
    (0.4, 5.0, 0.3),
    (0.4, 5.0, 0.6),
    (0.6, 2.0, 0.1),
    (0.6, 5.0, 0.1),
    (0.6, 5.0, 0.3),
    (0.6, 5.0, 0.6),
    (0.6, 10.0, 0.3),
    (0.8, 5.0, 0.1),
    (0.8, 5.0, 0.3),
    (0.8, 5.0, 0.6),
]


def wrap_angle_np(theta: np.ndarray) -> np.ndarray:
    """Wrap angles into [-pi, pi)."""
    return ((theta + np.pi) % (2.0 * np.pi)) - np.pi


def wrap_angle_torch(theta: torch.Tensor) -> torch.Tensor:
    """Wrap angles into [-pi, pi) in PyTorch."""
    two_pi = 2.0 * np.pi
    return torch.remainder(theta + np.pi, two_pi) - np.pi


def circular_distance_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Circular distance d_{S^1}(a, b) = |wrap_{[-pi, pi)}(a - b)|."""
    return np.abs(wrap_angle_np(a - b))


def phase_zero_codebook(K: int) -> np.ndarray:
    """Ordered phase-zero uniform codebook C_K in [-pi, pi)."""
    j = np.arange(K, dtype=np.float64)
    return wrap_angle_np(2.0 * np.pi * j / K)


def quantize_circular_numerical(
    theta: np.ndarray, codebook: np.ndarray, eps_tie: float = EPS_TIE
) -> np.ndarray:
    """Numerical eps_tie-nearest map Q_hat (Eq. 5) with smallest-index tie breaking."""
    theta_f64 = np.asarray(theta, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    dists = np.abs(wrap_angle_np(theta_f64[..., None] - cb[None, :]))
    d_star = dists.min(axis=-1, keepdims=True)
    eligible = dists <= (d_star + eps_tie)
    idx = np.argmax(eligible, axis=-1)
    return cb[idx].astype(np.float32)


def quantize_circular_exact_torch(
    theta: torch.Tensor, codebook: torch.Tensor
) -> torch.Tensor:
    """Exact argmin circular projection on torch tensor (used in STE-QAT forward)."""
    two_pi = 2.0 * np.pi
    diff = torch.remainder(theta.unsqueeze(-1) - codebook.unsqueeze(0) + np.pi, two_pi) - np.pi
    idx = torch.argmin(torch.abs(diff), dim=-1)
    return codebook[idx]


def quantize_euclidean_unwrapped(
    theta: np.ndarray, codebook: np.ndarray, eps_tie: float = EPS_TIE
) -> np.ndarray:
    """Unwrapped Euclidean PTQ in [-pi, pi) chart with eps_tie smallest-index rule."""
    theta_w = wrap_angle_np(np.asarray(theta, dtype=np.float64))
    cb = np.asarray(codebook, dtype=np.float64)
    dists = np.abs(theta_w[..., None] - cb[None, :])
    d_star = dists.min(axis=-1, keepdims=True)
    eligible = dists <= (d_star + eps_tie)
    idx = np.argmax(eligible, axis=-1)
    return cb[idx].astype(np.float32)


STE_QAT_11_GRID: List[Tuple[float, float]] = [
    (lr, tau)
    for lr in (0.02, 0.05, 0.10)
    for tau in (0.0, 0.4, 0.6)
] + [(0.05, 0.8), (0.10, 0.8)]


def compute_avg_qfim_torch(X_np: np.ndarray, theta_np: np.ndarray) -> np.ndarray:
    """Compute average pullback Fubini-Study metric G in R^{16x16} at theta_np over X_np."""
    X_t = torch.tensor(X_np, dtype=torch.float32)
    th_t = torch.tensor(theta_np, dtype=torch.float32, requires_grad=True)
    psi, _ = forward_statevector_torch(X_t, th_t)  # (B, 16) complex64
    B = psi.shape[0]
    psi_r = psi.real
    psi_i = psi.imag
    dpsi_list = []
    for k in range(psi.shape[1]):
        pass
    dpsi = torch.zeros((N_PARAMS, B, 16), dtype=torch.complex128)
    with torch.no_grad():
        th64 = torch.tensor(theta_np, dtype=torch.float32)
        for j in range(N_PARAMS):
            e_j = torch.zeros(N_PARAMS, dtype=torch.float32)
            e_j[j] = np.pi
            psi_p, _ = forward_statevector_torch(X_t, th64 + e_j)
            psi_m, _ = forward_statevector_torch(X_t, th64 - e_j)
            dpsi[j] = 0.25 * (psi_p.to(torch.complex128) - psi_m.to(torch.complex128))
        psi128 = psi.detach().to(torch.complex128)  # (B, 16)
        term1 = torch.einsum("ibk,jbk->bij", dpsi.conj(), dpsi)
        ov = torch.einsum("ibk,bk->bi", dpsi.conj(), psi128)
        term2 = torch.einsum("bi,bj->bij", ov, ov.conj())
        g = torch.real(term1 - term2).mean(dim=0)
    return g.numpy()


def qgt_greedy_ptq(
    X_tr: np.ndarray, theta_ref: np.ndarray, codebook: np.ndarray, sweeps: int = 2
) -> np.ndarray:
    """QGT-Greedy-PTQ: 2 sweeps of greedy coordinate descent over nearest vs 2nd-nearest."""
    G = compute_avg_qfim_torch(X_tr, theta_ref)
    th64 = np.asarray(theta_ref, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    dists = np.abs(wrap_angle_np(th64[:, None] - cb[None, :]))
    order = np.argsort(dists, axis=1, kind="stable")
    c_top2 = cb[order[:, :2]]  # (16, 2)

    cur = quantize_circular_numerical(th64, cb).astype(np.float64)
    delta = wrap_angle_np(cur - th64)
    best_obj = float(delta @ G @ delta)

    for _ in range(sweeps):
        improved = False
        for i in range(N_PARAMS):
            for cand in c_top2[i]:
                d_cand = delta.copy()
                d_cand[i] = float(wrap_angle_np(np.array([cand - th64[i]]))[0])
                obj = float(d_cand @ G @ d_cand)
                if obj + 1e-12 < best_obj:
                    best_obj = obj
                    cur[i] = cand
                    delta = d_cand
                    improved = True
        if not improved:
            break
    return cur.astype(np.float32)


def circular_relaxation(
    theta0: np.ndarray, codebook: np.ndarray, alpha: float = 0.5, steps: int = 3
) -> np.ndarray:
    """Optional fixed-target circular relaxation (Eq. 27, Lemma 1)."""
    target = quantize_circular_numerical(theta0, codebook, eps_tie=0.0).astype(np.float64)
    theta = np.asarray(theta0, dtype=np.float64).copy()
    for _ in range(steps):
        arc = wrap_angle_np(target - theta)
        theta = wrap_angle_np(theta + alpha * arc)
    return theta.astype(np.float32)


def prior_fitted_ckm_codebook(K: int, seed: int) -> np.ndarray:
    """Prior-Fitted Coordinate Circular k-Means (Sec. 7.3 lines 613-621)."""
    baseline_seed = seed if K == 8 else seed + 100000 * K
    rng_prior = np.random.default_rng(baseline_seed)
    _ = rng_prior.uniform(-np.pi, np.pi, size=(N_PARAMS, K))
    z = rng_prior.uniform(-np.pi, np.pi, size=(500, N_PARAMS))

    centers_all = np.zeros((N_PARAMS, K), dtype=np.float64)
    for coord in range(N_PARAMS):
        z_c = z[:, coord]
        rng_restart = np.random.default_rng(baseline_seed + coord)
        best_inertia = np.inf
        best_centers = None
        for _ in range(10):
            init_idx = rng_restart.choice(len(z_c), size=K, replace=False)
            centers = z_c[init_idx].copy()
            for _it in range(200):
                dists = np.abs(wrap_angle_np(z_c[:, None] - centers[None, :])) ** 2
                assign = np.argmin(dists, axis=1)
                new_centers = centers.copy()
                for j in range(K):
                    mask = assign == j
                    if np.any(mask):
                        s_sum = np.sin(z_c[mask]).sum()
                        c_sum = np.cos(z_c[mask]).sum()
                        if s_sum == 0.0 and c_sum == 0.0:
                            new_centers[j] = 0.0
                        else:
                            new_centers[j] = np.arctan2(s_sum, c_sum)
                shift = np.max(np.abs(wrap_angle_np(new_centers - centers)))
                centers = new_centers
                if shift < 1e-7:
                    break
            final_dists = np.abs(wrap_angle_np(z_c[:, None] - centers[None, :])) ** 2
            inertia = float(final_dists.min(axis=1).sum())
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
        centers_all[coord] = best_centers
    return centers_all


def _apply_ry_batch(psi: torch.Tensor, angles: torch.Tensor, qubit: int) -> torch.Tensor:
    """Apply Ry(angle) on `qubit` (0..3) to batched statevector (B, 2, 2, 2, 2)."""
    half = 0.5 * angles
    c = torch.cos(half).to(torch.complex64)
    s = torch.sin(half).to(torch.complex64)
    perm = list(range(psi.ndim))
    q_ax = qubit + 1
    perm[q_ax], perm[-1] = perm[-1], perm[q_ax]
    psi_p = psi.permute(*perm)
    a0 = psi_p[..., 0]
    a1 = psi_p[..., 1]
    while c.ndim < a0.ndim:
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)
    out0 = c * a0 - s * a1
    out1 = s * a0 + c * a1
    out = torch.stack([out0, out1], dim=-1)
    return out.permute(*perm)


def _apply_rz_batch(psi: torch.Tensor, angles: torch.Tensor, qubit: int) -> torch.Tensor:
    """Apply Rz(angle) on `qubit` (0..3) to batched statevector (B, 2, 2, 2, 2)."""
    half = 0.5 * angles
    phase0 = torch.exp(-1j * half.to(torch.complex64))
    phase1 = torch.exp(1j * half.to(torch.complex64))
    perm = list(range(psi.ndim))
    q_ax = qubit + 1
    perm[q_ax], perm[-1] = perm[-1], perm[q_ax]
    psi_p = psi.permute(*perm)
    while phase0.ndim < psi_p.ndim - 1:
        phase0 = phase0.unsqueeze(-1)
        phase1 = phase1.unsqueeze(-1)
    out0 = phase0 * psi_p[..., 0]
    out1 = phase1 * psi_p[..., 1]
    out = torch.stack([out0, out1], dim=-1)
    return out.permute(*perm)


def _make_cnot_perm(ctrl: int, tgt: int) -> torch.Tensor:
    """Precompute 16-element index permutation for CNOT(ctrl -> tgt) on (B, 2, 2, 2, 2).reshape(B, 16)."""
    perm = []
    for idx in range(16):
        bits = [(idx >> (3 - q)) & 1 for q in range(4)]
        if bits[ctrl] == 1:
            bits[tgt] ^= 1
        new_idx = (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | bits[3]
        perm.append(new_idx)
    return torch.tensor(perm, dtype=torch.long)


_CNOT_PERMS: Dict[Tuple[int, int], torch.Tensor] = {
    pair: _make_cnot_perm(*pair) for pair in ((0, 1), (1, 2), (2, 3), (3, 0))
}


def _apply_cnot_batch(psi: torch.Tensor, ctrl: int, tgt: int) -> torch.Tensor:
    """Apply CNOT(ctrl -> tgt) on batched statevector (B, 2, 2, 2, 2) via precomputed index gather."""
    B = psi.shape[0]
    perm_idx = _CNOT_PERMS[(ctrl, tgt)]
    return psi.reshape(B, 16)[:, perm_idx].reshape(B, 2, 2, 2, 2)


def forward_statevector_torch(
    X: torch.Tensor, theta: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simulate the 4-qubit 2-layer VQC.
    Args:
        X: (B, d) float32 features (d <= 4)
        theta: (16,) float32 parameters, indexed [layer, qubit, {0: Ry, 1: Rz}]
    Returns:
        psi: (B, 16) complex64 statevector
        z0: (B,) float32 expectation <Z_0>
    """
    B = X.shape[0]
    psi = torch.zeros((B, 2, 2, 2, 2), dtype=torch.complex64, device=X.device)
    psi[:, 0, 0, 0, 0] = 1.0 + 0.0j

    n_feat = X.shape[1]
    for q in range(min(n_feat, N_QUBITS)):
        psi = _apply_ry_batch(psi, X[:, q], q)

    th = theta.view(N_LAYERS, N_QUBITS, 2)
    for l in range(N_LAYERS):
        for q in range(N_QUBITS):
            psi = _apply_ry_batch(psi, th[l, q, 0].expand(B), q)
            psi = _apply_rz_batch(psi, th[l, q, 1].expand(B), q)
        for c, t in ((0, 1), (1, 2), (2, 3), (3, 0)):
            psi = _apply_cnot_batch(psi, c, t)

    p0 = torch.sum(torch.abs(psi[:, 0, :, :, :]) ** 2, dim=(1, 2, 3))
    p1 = torch.sum(torch.abs(psi[:, 1, :, :, :]) ** 2, dim=(1, 2, 3))
    z0 = (p0 - p1).to(torch.float32)
    return psi.reshape(B, 16), z0


def eval_scores_and_acc(
    X_np: np.ndarray, y_np: np.ndarray, theta_np: np.ndarray
) -> Tuple[np.ndarray, float, float]:
    """Evaluate exact PyTorch scores, accuracy (sgn_+), and MSE."""
    with torch.no_grad():
        X_t = torch.tensor(X_np, dtype=torch.float32)
        th_t = torch.tensor(theta_np, dtype=torch.float32)
        _, z0 = forward_statevector_torch(X_t, th_t)
        scores = z0.numpy()
    preds = np.where(scores >= 0.0, 1.0, -1.0)
    acc = float(np.mean(preds == y_np))
    mse = float(np.mean((scores - y_np) ** 2))
    return scores, acc, mse


def compute_fubini_study_shock(
    X_np: np.ndarray, theta_a: np.ndarray, theta_b: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Return (gamma = E[d_FS^2], mean_infidelity = E[1 - F], per_sample_d_FS)."""
    with torch.no_grad():
        X_t = torch.tensor(X_np, dtype=torch.float32)
        psi_a, _ = forward_statevector_torch(
            X_t, torch.tensor(theta_a, dtype=torch.float32)
        )
        psi_b, _ = forward_statevector_torch(
            X_t, torch.tensor(theta_b, dtype=torch.float32)
        )
        overlaps = torch.sum(
            psi_a.to(torch.complex128).conj() * psi_b.to(torch.complex128), dim=-1
        )
        abs_ov = torch.clamp(torch.abs(overlaps), 0.0, 1.0)
        d_fs = torch.arccos(abs_ov).numpy()
        fid = (abs_ov ** 2).numpy()
    return float(np.mean(d_fs ** 2)), float(np.mean(1.0 - fid)), d_fs


def _selection_key(
    acc: float, mse: float, mean_dist: float, epoch: int
) -> Tuple[float, float, float, int]:
    """Lexicographic key matching Sec. 6.1 (round 7, 7, 12; maximize acc, minimize mse/dist/epoch)."""
    return (
        -round(float(acc), 7),
        round(float(mse), 7),
        round(float(mean_dist), 12),
        int(epoch),
    )


def init_theta(seed: int) -> np.ndarray:
    """Initialize 16 angles independently from Unif[-pi, pi) using matched seed."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=N_PARAMS).astype(np.float32)


@dataclass
class TrainResult:
    raw_theta: np.ndarray
    deployed_theta: np.ndarray
    selected_epoch: int
    val_acc: float
    val_mse: float
    schedule: Optional[Tuple[float, float, float]] = None
    history_mse: Optional[List[float]] = None


def train_continuous(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
) -> TrainResult:
    """Train unconstrained Continuous VQC for 100 epochs."""
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)

    best_key = None
    best_theta = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist = []

    for ep in range(EPOCHS):
        opt.zero_grad()
        _, z_tr = forward_statevector_torch(X_tr_t, theta)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()
        hist.append(float(loss.item()))

        with torch.no_grad():
            _, z_va = forward_statevector_torch(X_va_t, theta)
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

    return TrainResult(
        raw_theta=best_theta,
        deployed_theta=best_theta.copy(),
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        history_mse=hist,
    )


def train_ste_qat(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    epochs: int = EPOCHS,
    lr: float = LR,
    tau_ste: float = 0.0,
) -> TrainResult:
    """STE-QAT: continuous for t < floor(tau_ste*T), hard circular forward + identity STE afterward."""
    cb_np = phase_zero_codebook(K)
    cb_t = torch.tensor(cb_np, dtype=torch.float32)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=lr)
    t_h = int(np.floor(tau_ste * epochs))

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0
    hist = []

    for ep in range(epochs):
        opt.zero_grad()
        if ep >= t_h:
            q_exact = quantize_circular_exact_torch(theta, cb_t)
            theta_fwd = theta + (q_exact - theta).detach()
        else:
            theta_fwd = theta
        _, z_tr = forward_statevector_torch(X_tr_t, theta_fwd)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()
        hist.append(float(loss.item()))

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

    return TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=(lr, tau_ste, 0.0),
        history_mse=hist,
    )


def train_ste_qat_11(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    base_ste_res: Optional[TrainResult] = None,
) -> TrainResult:
    """Equal-compute 11-candidate STE-QAT control (1,100 total epochs)."""
    cb_np = phase_zero_codebook(K)
    best_res: Optional[TrainResult] = None
    best_full_key = None
    for cand_idx, (lr, tau_ste) in enumerate(STE_QAT_11_GRID):
        if base_ste_res is not None and abs(lr - LR) < 1e-12 and abs(tau_ste) < 1e-12:
            res = TrainResult(
                raw_theta=base_ste_res.raw_theta,
                deployed_theta=base_ste_res.deployed_theta,
                selected_epoch=base_ste_res.selected_epoch,
                val_acc=base_ste_res.val_acc,
                val_mse=base_ste_res.val_mse,
                schedule=(lr, tau_ste, 0.0),
                history_mse=base_ste_res.history_mse,
            )
        else:
            res = train_ste_qat(
                X_tr, y_tr, X_va, y_va, theta0=theta0, K=K, epochs=EPOCHS, lr=lr, tau_ste=tau_ste
            )
        mean_dist = float(np.mean(circular_distance_np(res.raw_theta, res.deployed_theta)))
        key = (
            -round(res.val_acc, 7),
            round(res.val_mse, 7),
            round(mean_dist, 12),
            res.selected_epoch,
            cand_idx,
        )
        if best_full_key is None or key < best_full_key:
            best_full_key = key
            best_res = res
    assert best_res is not None
    return best_res


def _tcq_lambda(t: int, T: int, tau: float, r: float, lam_max: float) -> float:
    """Delayed normalized exponential schedule (Eq. 21)."""
    t_h = int(np.floor(tau * T))
    if t < t_h:
        return 0.0
    u_t = (t - t_h) / float(T - 1 - t_h)
    return float(lam_max * (1.0 - np.exp(-r * u_t)) / (1.0 - np.exp(-r)))


def train_tcq_single(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    tau: float,
    r: float,
    lam_max: float,
) -> Optional[TrainResult]:
    """Run one T-CQ schedule candidate and return its best validation checkpoint (t >= t_h)."""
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
    hist = []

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

    if best_raw is None:
        return None
    return TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
        schedule=(tau, r, lam_max),
        history_mse=hist,
    )


def train_tcq_grid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
) -> TrainResult:
    """Run the 11-schedule T-CQ grid and select best candidate by declared lexicographic rule."""
    cb_np = phase_zero_codebook(K)
    best_res: Optional[TrainResult] = None
    best_full_key = None

    for sched_idx, (tau, r, lam_max) in enumerate(TCQ_GRID):
        res = train_tcq_single(
            X_tr, y_tr, X_va, y_va, theta0, K, tau, r, lam_max
        )
        assert res is not None
        mean_dist = float(np.mean(circular_distance_np(res.raw_theta, res.deployed_theta)))
        key = (
            -round(res.val_acc, 7),
            round(res.val_mse, 7),
            round(mean_dist, 12),
            res.selected_epoch,
            sched_idx,
        )
        if best_full_key is None or key < best_full_key:
            best_full_key = key
            best_res = res

    assert best_res is not None
    return best_res


def train_noise_injection_qat(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    theta0: np.ndarray,
    K: int,
    seed: int,
) -> TrainResult:
    """Uniform quantization-noise injection QAT baseline (theta + Unif[-pi/K, pi/K])."""
    cb_np = phase_zero_codebook(K)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=LR)
    half_cell = float(np.pi / K)
    gen = torch.Generator().manual_seed(seed + 50000)

    best_key = None
    best_raw = None
    best_dep = None
    best_epoch = 0
    best_acc = 0.0
    best_mse = 0.0

    for ep in range(EPOCHS):
        opt.zero_grad()
        noise = (torch.rand(N_PARAMS, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * half_cell
        theta_noisy = theta + noise
        _, z_tr = forward_statevector_torch(X_tr_t, theta_noisy)
        loss = torch.mean((z_tr - y_tr_t) ** 2)
        loss.backward()
        opt.step()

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

    return TrainResult(
        raw_theta=best_raw,
        deployed_theta=best_dep,
        selected_epoch=best_epoch,
        val_acc=best_acc,
        val_mse=best_mse,
    )
