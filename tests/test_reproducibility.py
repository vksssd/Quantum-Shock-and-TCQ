"""Fast (<15s) reproducibility & invariant verification suite for quantum-shock-tcq."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
RESULTS_DIR = REPO_ROOT / "results"
PAPER_DIR = REPO_ROOT / "paper"

for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from quantum_shock.aer_noiseless import verify_pytorch_vs_aer
from quantum_shock.vqc_core import (
    circular_distance_np,
    circular_relaxation,
    phase_zero_codebook,
    quantize_circular_numerical,
    quantize_euclidean_unwrapped,
)
from run_multi_qubit_ablation import (
    aer_sv_eval_chunked,
    encode_inputs_torch,
    forward_from_enc,
    make_ring_perm,
)
from generate_convergence_and_verify_tables import audit_all_tables


EXPECTED_RESULTS = [
    "summary.json",
    "noiseless_per_seed.csv",
    "noiseless_per_seed.json",
    "finite_shot_per_seed.json",
    "hardware_dm_per_seed.csv",
    "hardware_dm_per_seed.json",
    "hardware_shot_per_seed.csv",
    "hardware_shot_per_seed.json",
    "convergence_k8.json",
    "extended_summary.json",
    "extended_agg_summary.csv",
    "extended_noiseless_per_seed.csv",
    "extended_aer_crosscheck_per_seed.csv",
    "extended_hardware_dm_per_seed.csv",
    "extended_hardware_shot_per_seed.csv",
    "multi_qubit_summary.json",
    "multi_qubit_noiseless_per_seed.csv",
    "multi_qubit_hardware_per_seed.csv",
    "multi_qubit_routing_stats.csv",
]


def test_result_artifacts_and_invariants() -> None:
    for fname in EXPECTED_RESULTS:
        path = RESULTS_DIR / fname
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty result artifact: {path}"

    for jname in ("summary.json", "extended_summary.json", "multi_qubit_summary.json"):
        with open(RESULTS_DIR / jname, "r", encoding="utf-8") as f:
            data = json.load(f)
        vc = data["verification_checks"]
        assert vc["max_pytorch_vs_aer_z0_diff"] < 1e-5, f"{jname}: z0 diff too large"
        assert vc["max_pytorch_vs_aer_gamma_diff"] < 1e-5, f"{jname}: gamma diff too large"
        for flag in (
            "all_minkowski_pure_ok",
            "all_prop1_pure_ok",
            "all_thm1_pure_ok",
            "all_cor1_pure_ok",
            "all_prop1_mixed_ok",
            "all_thm1_mixed_ok",
            "all_cor1_mixed_ok",
        ):
            assert vc[flag] is True, f"{jname}: {flag} failed"

    with open(RESULTS_DIR / "convergence_k8.json", "r", encoding="utf-8") as f:
        conv = json.load(f)
    assert conv["verification_vs_summary_json"]["exact_match_ok"] is True

    print("[PASS] test_result_artifacts_and_invariants")


def test_pytorch_vs_aer_and_block_kronecker_parity() -> None:
    rng = np.random.default_rng(42)
    X4 = rng.uniform(0.0, np.pi, size=(6, 4)).astype(np.float32)
    y4 = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    th_a = rng.uniform(-np.pi, np.pi, size=16).astype(np.float32)
    th_b = quantize_circular_numerical(th_a, phase_zero_codebook(8))

    chk4 = verify_pytorch_vs_aer(X4, y4, th_a, th_b)
    assert chk4["max_z0_diff_a"] < 1e-5
    assert chk4["max_z0_diff_b"] < 1e-5
    assert chk4["gamma_diff"] < 1e-5

    for n in (4, 6, 8):
        X = rng.uniform(0.0, np.pi, size=(5, n)).astype(np.float32)
        th = rng.uniform(-np.pi, np.pi, size=4 * n).astype(np.float32)
        rp = make_ring_perm(n)
        psi_enc = encode_inputs_torch(X, n)
        with torch.no_grad():
            _, z_pt = forward_from_enc(psi_enc, torch.tensor(th, dtype=torch.float32), n, rp)
        _, z_aer = aer_sv_eval_chunked(X, th, n, chunk_size=5)
        max_diff = float(np.max(np.abs(z_pt.numpy() - z_aer)))
        assert max_diff < 1e-5, f"Block-Kronecker vs Aer mismatch at n={n}: {max_diff}"

    print("[PASS] test_pytorch_vs_aer_and_block_kronecker_parity")


def test_circular_quantization_and_lemma1_contraction() -> None:
    cb = phase_zero_codebook(8)
    th = np.array([np.pi - 0.05, -np.pi + 0.05, 0.12, -1.57], dtype=np.float32)
    q_circ = quantize_circular_numerical(th, cb)
    q_euc = quantize_euclidean_unwrapped(th, cb)
    assert abs(float(q_circ[0]) - (-np.pi)) < 1e-5
    assert abs(float(q_euc[0]) - (0.75 * np.pi)) < 1e-5

    rng = np.random.default_rng(123)
    th_rand = rng.uniform(-np.pi, np.pi, size=64).astype(np.float32)
    th_rel = circular_relaxation(th_rand, cb, alpha=0.5, steps=3)
    q_orig = quantize_circular_numerical(th_rand, cb)
    q_rel = quantize_circular_numerical(th_rel, cb)
    assert np.allclose(q_orig, q_rel, atol=1e-6)

    d_orig = circular_distance_np(th_rand, q_orig)
    d_rel = circular_distance_np(th_rel, q_rel)
    mask = d_orig > 1e-5
    ratios = d_rel[mask] / d_orig[mask]
    assert np.all(np.abs(ratios - 0.125) < 1e-4)

    print("[PASS] test_circular_quantization_and_lemma1_contraction")


def test_paper_tables_consistency() -> None:
    assert (PAPER_DIR / "tables" / "table_multi_qubit_scaling.tex").exists()
    audit = audit_all_tables()
    assert len(audit["numeric_discrepancies"]) == 0, f"Table discrepancies: {audit['numeric_discrepancies']}"
    for fmt in audit["formatting_audit"]:
        assert fmt["has_vertical_rules"] is False, f"Vertical rules in {fmt['file']}"
        assert fmt["uses_resizebox"] is False, f"resizebox in {fmt['file']}"
        assert fmt["uses_legacy_rm"] is False, f"Legacy \\rm in {fmt['file']}"
    print("[PASS] test_paper_tables_consistency")


def test_scripts_cli_help() -> None:
    scripts = [
        "run_primary_k4_k8_k16.py",
        "run_extended_ablations.py",
        "run_multi_qubit_ablation.py",
        "generate_convergence_and_verify_tables.py",
        "make_plots.py",
    ]
    for s in scripts:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / s), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage:" in proc.stdout.lower(), f"--help failed on {s}"
    print("[PASS] test_scripts_cli_help")


def main() -> None:
    test_result_artifacts_and_invariants()
    test_pytorch_vs_aer_and_block_kronecker_parity()
    test_circular_quantization_and_lemma1_contraction()
    test_paper_tables_consistency()
    test_scripts_cli_help()
    print("ALL REPRODUCIBILITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
