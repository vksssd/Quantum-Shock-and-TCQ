"""Qiskit Aer noiseless statevector cross-check and finite-shot Corollary 2 evaluation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

from vqc_core import N_LAYERS, N_PARAMS, N_QUBITS, eval_scores_and_acc, forward_statevector_torch


def build_vqc_template(n_features: int, measure_z0: bool = False) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """Build parameterized 4-qubit 2-layer VQC matching fig_vqc_circuit_submission.png."""
    x_vec = ParameterVector("x", n_features)
    th_vec = ParameterVector("th", N_PARAMS)
    qc = QuantumCircuit(N_QUBITS)

    for q in range(min(n_features, N_QUBITS)):
        qc.ry(x_vec[q], q)

    idx = 0
    for _ in range(N_LAYERS):
        for q in range(N_QUBITS):
            qc.ry(th_vec[idx], q)
            qc.rz(th_vec[idx + 1], q)
            idx += 2
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        qc.cx(3, 0)

    if measure_z0:
        cr = ClassicalRegister(1, "c")
        qc.add_register(cr)
        qc.measure(0, 0)

    return qc, x_vec, th_vec


def aer_statevector_eval(
    X_np: np.ndarray, theta_np: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate exact statevectors and <Z_0> expectations using AerSimulator(method='statevector').
    Returns:
        svs: (B, 16) complex128 array (Qiskit little-endian ordering)
        z0s: (B,) float64 array of <Z_0>
    """
    n_feat = X_np.shape[1]
    qc_tpl, x_vec, th_vec = build_vqc_template(n_feat, measure_z0=False)
    qc_tpl.save_statevector()
    sim = AerSimulator(method="statevector")
    z0_op = SparsePauliOp("IIIZ")  # Qiskit LSB = qubit 0

    circuits = []
    th_vals = np.asarray(theta_np, dtype=np.float64).tolist()
    for row in X_np:
        bind = {th_vec[i]: th_vals[i] for i in range(N_PARAMS)}
        for q in range(n_feat):
            bind[x_vec[q]] = float(row[q])
        circuits.append(qc_tpl.assign_parameters(bind))

    result = sim.run(circuits).result()
    svs = np.zeros((len(X_np), 16), dtype=np.complex128)
    z0s = np.zeros(len(X_np), dtype=np.float64)
    for idx in range(len(X_np)):
        sv = result.get_statevector(idx)
        svs[idx] = np.asarray(sv.data, dtype=np.complex128)
        z0s[idx] = float(np.real(sv.expectation_value(z0_op)))
    return svs, z0s


def aer_fubini_study_shock(
    sv_a: np.ndarray, sv_b: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Compute (gamma = E[d_FS^2], mean_infidelity = E[1-F], d_FS) from Aer statevectors."""
    overlaps = np.sum(np.conj(sv_a) * sv_b, axis=-1)
    abs_ov = np.clip(np.abs(overlaps), 0.0, 1.0)
    d_fs = np.arccos(abs_ov)
    fid = abs_ov ** 2
    return float(np.mean(d_fs ** 2)), float(np.mean(1.0 - fid)), d_fs


def verify_pytorch_vs_aer(
    X_np: np.ndarray, y_np: np.ndarray, theta_a: np.ndarray, theta_b: np.ndarray
) -> Dict[str, float]:
    """Cross-check PyTorch simulator against AerSimulator(method='statevector')."""
    import torch
    from vqc_core import compute_fubini_study_shock

    scores_pt_a, _, _ = eval_scores_and_acc(X_np, y_np, theta_a)
    scores_pt_b, _, _ = eval_scores_and_acc(X_np, y_np, theta_b)
    gamma_pt, infid_pt, dfs_pt = compute_fubini_study_shock(X_np, theta_a, theta_b)

    sv_a, z0_aer_a = aer_statevector_eval(X_np, theta_a)
    sv_b, z0_aer_b = aer_statevector_eval(X_np, theta_b)
    gamma_aer, infid_aer, dfs_aer = aer_fubini_study_shock(sv_a, sv_b)

    return {
        "max_z0_diff_a": float(np.max(np.abs(scores_pt_a - z0_aer_a))),
        "max_z0_diff_b": float(np.max(np.abs(scores_pt_b - z0_aer_b))),
        "max_dfs_diff": float(np.max(np.abs(dfs_pt - dfs_aer))),
        "gamma_diff": float(abs(gamma_pt - gamma_aer)),
        "infid_diff": float(abs(infid_pt - infid_aer)),
        "gamma_aer": gamma_aer,
        "infid_aer": infid_aer,
    }


def aer_finite_shot_eval(
    X_np: np.ndarray,
    theta_np: np.ndarray,
    shots: int,
    seed_sim: int = 42,
) -> np.ndarray:
    """Run noiseless finite-shot AerSimulator sampling for <Z_0>."""
    n_feat = X_np.shape[1]
    qc_tpl, x_vec, th_vec = build_vqc_template(n_feat, measure_z0=True)
    sim = AerSimulator(seed_simulator=seed_sim)

    circuits = []
    th_vals = np.asarray(theta_np, dtype=np.float64).tolist()
    for row in X_np:
        bind = {th_vec[i]: th_vals[i] for i in range(N_PARAMS)}
        for q in range(n_feat):
            bind[x_vec[q]] = float(row[q])
        circuits.append(qc_tpl.assign_parameters(bind))

    result = sim.run(circuits, shots=shots).result()
    z0_hat = np.zeros(len(X_np), dtype=np.float64)
    for idx in range(len(X_np)):
        counts = result.get_counts(idx)
        c0 = counts.get("0", 0)
        c1 = counts.get("1", 0)
        z0_hat[idx] = (c0 - c1) / float(shots)
    return z0_hat


def verify_theorems_pure(
    z_a: np.ndarray,
    z_b: np.ndarray,
    gamma: float,
    mean_infid: float,
    margin_thresholds: Tuple[float, ...] = (0.1, 0.25, 0.5),
) -> Dict[str, object]:
    """Check Proposition 1, Theorem 1, and Corollary 1 on pure-state expectations."""
    prop1_ok = (mean_infid - 1e-12) <= gamma <= ((np.pi ** 2 / 4.0) * mean_infid + 1e-12)
    emp_mse = float(np.mean((z_a - z_b) ** 2))
    emp_mae = float(np.mean(np.abs(z_a - z_b)))
    thm1_mse_bound = 4.0 * gamma
    thm1_mae_bound = 2.0 * np.sqrt(gamma)
    thm1_ok = (emp_mse <= thm1_mse_bound + 1e-12) and (emp_mae <= thm1_mae_bound + 1e-12)

    h_a = z_a >= 0.0
    h_b = z_b >= 0.0
    flip_rate = float(np.mean(h_a != h_b))
    margins = np.abs(z_a)
    cor1_checks = {}
    cor1_all_ok = True
    for a in margin_thresholds:
        bound = min(1.0, float(np.mean(margins < a)) + (4.0 * gamma) / (a ** 2))
        ok = bool(flip_rate <= bound + 1e-12)
        cor1_all_ok = bool(cor1_all_ok and ok)
        cor1_checks[f"a={a}"] = {"flip_rate": float(flip_rate), "bound": float(bound), "ok": ok}

    return {
        "prop1_ok": bool(prop1_ok),
        "thm1_ok": bool(thm1_ok),
        "emp_mse": emp_mse,
        "thm1_mse_bound": thm1_mse_bound,
        "cor1_all_ok": bool(cor1_all_ok),
        "cor1_checks": cor1_checks,
    }


def check_corollary2(
    z_ref: np.ndarray,
    z_hat_dep: np.ndarray,
    gamma: float,
    shots: int,
    margin_thresholds: Tuple[float, ...] = (0.1, 0.25, 0.5),
) -> Dict[str, object]:
    """Verify Corollary 2 M-shot RMS displacement and margin stability bounds."""
    emp_rms = float(np.sqrt(np.mean((z_ref - z_hat_dep) ** 2)))
    cor2_rms_bound = 2.0 * np.sqrt(gamma) + 1.0 / np.sqrt(shots)
    rms_ok = emp_rms <= cor2_rms_bound + 1e-12

    h_ref = z_ref >= 0.0
    h_hat = z_hat_dep >= 0.0
    flip_rate = float(np.mean(h_ref != h_hat))
    margins = np.abs(z_ref)
    margin_checks = {}
    margin_ok = True
    for a in margin_thresholds:
        bound = min(
            1.0,
            float(np.mean(margins < a))
            + (4.0 / (a ** 2)) * (np.sqrt(gamma) + 0.5 / np.sqrt(shots)) ** 2,
        )
        ok = bool(flip_rate <= bound + 1e-12)
        margin_ok = bool(margin_ok and ok)
        margin_checks[f"a={a}"] = {"flip_rate": float(flip_rate), "bound": float(bound), "ok": ok}

    return {
        "shots": shots,
        "emp_rms": emp_rms,
        "cor2_rms_bound": cor2_rms_bound,
        "rms_ok": bool(rms_ok),
        "flip_rate": flip_rate,
        "margin_ok": bool(margin_ok),
        "margin_checks": margin_checks,
    }
