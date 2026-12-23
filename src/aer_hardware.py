"""Real IBM FakeBackend hardware emulation via Qiskit Aer (density_matrix + shot-based)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, partial_trace, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from aer_noiseless import build_vqc_template
from vqc_core import N_PARAMS, N_QUBITS


def get_fake_backend(preferred: Tuple[str, ...] = ("FakeManilaV2", "FakeBelemV2", "FakeQuitoV2", "FakeLimaV2", "FakeBogotaV2", "FakeAthensV2")):
    """Discover and instantiate an available >=4-qubit IBM FakeBackendV2."""
    import qiskit_ibm_runtime.fake_provider as fp

    for name in preferred:
        if hasattr(fp, name):
            cls = getattr(fp, name)
            be = cls()
            if be.num_qubits >= N_QUBITS:
                return be, name

    candidates = []
    for attr in dir(fp):
        if attr.startswith("Fake") and attr.endswith("V2"):
            try:
                be = getattr(fp, attr)()
                if 4 <= be.num_qubits <= 7:
                    candidates.append((be.num_qubits, attr, be))
            except Exception:
                continue
    if not candidates:
        for attr in dir(fp):
            if attr.startswith("Fake") and attr.endswith("V2"):
                try:
                    be = getattr(fp, attr)()
                    if be.num_qubits >= 4:
                        candidates.append((be.num_qubits, attr, be))
                except Exception:
                    continue
    if not candidates:
        raise RuntimeError("No >=4-qubit FakeBackendV2 found in qiskit_ibm_runtime.fake_provider")
    candidates.sort(key=lambda t: (t[0], t[1]))
    _, name, be = candidates[0]
    return be, name


def _extract_logical_to_physical(transpiled_qc: QuantumCircuit) -> List[int]:
    """Return final physical qubit indices corresponding to logical qubits 0..N_QUBITS-1."""
    if transpiled_qc.layout is not None:
        final_layout = transpiled_qc.layout.final_index_layout(filter_ancillas=True)
        return list(final_layout[:N_QUBITS])
    return list(range(N_QUBITS))


class HardwareEmulator:
    """Caches transpiled templates and simulators for a given FakeBackend."""

    def __init__(self, backend=None, backend_name: Optional[str] = None, seed_transpiler: int = 42):
        if backend is None:
            backend, backend_name = get_fake_backend()
        self.backend = backend
        self.backend_name = backend_name or getattr(backend, "name", "FakeBackend")
        self.seed_transpiler = seed_transpiler
        self.noise_model = NoiseModel.from_backend(backend)
        self.dm_sim = AerSimulator(method="density_matrix", noise_model=self.noise_model)
        self.shot_sim = AerSimulator.from_backend(backend, seed_simulator=42)

        self._dm_cache: Dict[int, dict] = {}
        self._shot_cache: Dict[int, dict] = {}

    def _get_dm_template(self, n_features: int) -> dict:
        if n_features not in self._dm_cache:
            qc_raw, x_vec, th_vec = build_vqc_template(n_features, measure_z0=False)
            qc_tr = transpile(
                qc_raw,
                backend=self.backend,
                optimization_level=1,
                seed_transpiler=self.seed_transpiler,
            )
            phys_map = _extract_logical_to_physical(qc_tr)
            n_phys = qc_tr.num_qubits
            unused_phys = [q for q in range(n_phys) if q not in phys_map]
            qc_tr.save_density_matrix()
            kept_sorted = sorted(phys_map)
            q0_pos_after_trace = kept_sorted.index(phys_map[0])
            pauli_chars = ["I"] * N_QUBITS
            pauli_chars[N_QUBITS - 1 - q0_pos_after_trace] = "Z"
            z0_op = SparsePauliOp("".join(pauli_chars))

            self._dm_cache[n_features] = {
                "qc": qc_tr,
                "x_vec": x_vec,
                "th_vec": th_vec,
                "phys_map": phys_map,
                "unused_phys": unused_phys,
                "z0_op": z0_op,
            }
        return self._dm_cache[n_features]

    def _get_shot_template(self, n_features: int) -> dict:
        if n_features not in self._shot_cache:
            qc_raw, x_vec, th_vec = build_vqc_template(n_features, measure_z0=True)
            qc_tr = transpile(
                qc_raw,
                backend=self.backend,
                optimization_level=1,
                seed_transpiler=self.seed_transpiler,
            )
            self._shot_cache[n_features] = {
                "qc": qc_tr,
                "x_vec": x_vec,
                "th_vec": th_vec,
            }
        return self._shot_cache[n_features]

    def run_density_matrix(
        self, X_np: np.ndarray, theta_np: np.ndarray
    ) -> Tuple[List[DensityMatrix], np.ndarray]:
        """Run exact noisy density_matrix simulation and return 4-qubit reduced DensityMatrix list & <Z_0>."""
        n_feat = X_np.shape[1]
        tpl = self._get_dm_template(n_feat)
        qc_tpl = tpl["qc"]
        x_vec = tpl["x_vec"]
        th_vec = tpl["th_vec"]
        unused_phys = tpl["unused_phys"]
        z0_op = tpl["z0_op"]

        th_vals = np.asarray(theta_np, dtype=np.float64).tolist()
        circuits = []
        for row in X_np:
            bind = {th_vec[i]: th_vals[i] for i in range(N_PARAMS)}
            for q in range(n_feat):
                bind[x_vec[q]] = float(row[q])
            circuits.append(qc_tpl.assign_parameters(bind))

        res = self.dm_sim.run(circuits).result()
        dms: List[DensityMatrix] = []
        z0s = np.zeros(len(X_np), dtype=np.float64)
        for idx in range(len(X_np)):
            dm_full = DensityMatrix(res.data(idx)["density_matrix"])
            dm_4q = partial_trace(dm_full, unused_phys) if unused_phys else dm_full
            dms.append(dm_4q)
            z0s[idx] = float(np.real(dm_4q.expectation_value(z0_op)))
        return dms, z0s

    def run_shots(
        self, X_np: np.ndarray, theta_np: np.ndarray, shots: int = 4096
    ) -> np.ndarray:
        """Run shot-based hardware-emulated inference on AerSimulator.from_backend(backend)."""
        n_feat = X_np.shape[1]
        tpl = self._get_shot_template(n_feat)
        qc_tpl = tpl["qc"]
        x_vec = tpl["x_vec"]
        th_vec = tpl["th_vec"]

        th_vals = np.asarray(theta_np, dtype=np.float64).tolist()
        circuits = []
        for row in X_np:
            bind = {th_vec[i]: th_vals[i] for i in range(N_PARAMS)}
            for q in range(n_feat):
                bind[x_vec[q]] = float(row[q])
            circuits.append(qc_tpl.assign_parameters(bind))

        res = self.shot_sim.run(circuits, shots=shots).result()
        z0_hat = np.zeros(len(X_np), dtype=np.float64)
        for idx in range(len(X_np)):
            counts = res.get_counts(idx)
            c0 = counts.get("0", 0)
            c1 = counts.get("1", 0)
            z0_hat[idx] = (c0 - c1) / float(shots)
        return z0_hat


def compute_bures_shock_and_verify(
    dms_a: List[DensityMatrix],
    z_a: np.ndarray,
    dms_b: List[DensityMatrix],
    z_b: np.ndarray,
    margin_thresholds: Tuple[float, ...] = (0.1, 0.25, 0.5),
) -> Dict[str, object]:
    """Compute Uhlmann fidelity, Bures angle Quantum Shock gamma_B, trace distance D_x,
    and verify Prop 1 (mixed), Thm 1 (mixed), and Cor 1 (mixed)."""
    n = len(dms_a)
    fids = np.zeros(n, dtype=np.float64)
    bures = np.zeros(n, dtype=np.float64)
    trace_d = np.zeros(n, dtype=np.float64)

    for i in range(n):
        f_u = float(np.clip(state_fidelity(dms_a[i], dms_b[i]), 0.0, 1.0))
        fids[i] = f_u
        bures[i] = float(np.arccos(np.sqrt(f_u)))
        diff = dms_a[i].data - dms_b[i].data
        evals = np.linalg.eigvalsh(0.5 * (diff + diff.conj().T))
        trace_d[i] = 0.5 * float(np.sum(np.abs(evals)))

    gamma_b = float(np.mean(bures ** 2))
    mean_infid_b = float(np.mean(1.0 - fids))
    prop1_mixed_ok = (mean_infid_b - 1e-10) <= gamma_b <= ((np.pi ** 2 / 4.0) * mean_infid_b + 1e-10)

    dz = np.abs(z_a - z_b)
    pw_ok = bool(
        np.all(dz <= 2.0 * trace_d + 1e-8)
        and np.all(trace_d <= np.sin(bures) + 1e-8)
        and np.all(np.sin(bures) <= bures + 1e-8)
    )
    emp_mse = float(np.mean(dz ** 2))
    emp_mae = float(np.mean(dz))
    thm1_mixed_ok = pw_ok and (emp_mse <= 4.0 * gamma_b + 1e-8) and (emp_mae <= 2.0 * np.sqrt(gamma_b) + 1e-8)

    h_a = z_a >= 0.0
    h_b = z_b >= 0.0
    flip_rate = float(np.mean(h_a != h_b))
    margins = np.abs(z_a)
    cor1_ok = True
    cor1_checks = {}
    for a in margin_thresholds:
        bound = min(1.0, float(np.mean(margins < a)) + (4.0 * gamma_b) / (a ** 2))
        ok = bool(flip_rate <= bound + 1e-10)
        cor1_ok = bool(cor1_ok and ok)
        cor1_checks[f"a={a}"] = {"flip_rate": float(flip_rate), "bound": float(bound), "ok": ok}

    return {
        "gamma_b": gamma_b,
        "mean_infid_b": mean_infid_b,
        "mean_trace_dist": float(np.mean(trace_d)),
        "prop1_mixed_ok": bool(prop1_mixed_ok),
        "thm1_mixed_ok": bool(thm1_mixed_ok),
        "cor1_mixed_ok": bool(cor1_ok),
        "emp_mse": emp_mse,
        "thm1_mse_bound": 4.0 * gamma_b,
        "cor1_checks": cor1_checks,
    }
