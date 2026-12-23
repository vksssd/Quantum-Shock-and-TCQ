"""Unified 300-DPI publication plotting script for Quantum Shock & T-CQ submission."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
TABLES_DIR = ROOT_DIR / "submission_ready" / "tables"
FIGURES_DIR = ROOT_DIR / "submission_ready" / "figures"

DPI = 300

PALETTE: Dict[str, str] = {
    "Continuous": "#34495E",
    "Circular-PTQ": "#0072B2",
    "Prior-Fitted Coord. CKM": "#E69F00",
    "Prior-Fitted CKM": "#E69F00",
    "Shifted-T-CQ": "#E69F00",
    "STE-QAT": "#CC79A7",
    "STE-QAT-11": "#882255",
    "T-CQ": "#009E73",
    "T-CQ-Relax": "#117733",
    "Euclidean-PTQ": "#D55E00",
    "Bhattacharjee-StochQAT": "#D55E00",
    "SinReQ-tau0": "#56B4E9",
    "Theory-Riemannian-TCQ": "#AA4499",
}


def setup_style() -> None:
    """Apply uniform DejaVu Sans publication styling across all figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "axes.labelsize": 10,
            "axes.labelpad": 7,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 12,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return out


def _clamp_log_err(means: np.ndarray, sds: np.ndarray, floor: float) -> np.ndarray:
    """Return asymmetric [yerr_low, yerr_high] clamped so lower whisker >= floor."""
    lows = np.maximum(means - sds, floor)
    yerr_low = np.maximum(means - lows, 0.0)
    yerr_high = np.maximum(sds, 0.0)
    return np.vstack([yerr_low, yerr_high])


def _clamp_linear_zero_err(means: np.ndarray, sds: np.ndarray) -> np.ndarray:
    """Return asymmetric [yerr_low, yerr_high] clamped so lower whisker >= 0."""
    yerr_low = np.minimum(means, sds)
    yerr_high = np.maximum(sds, 0.0)
    return np.vstack([yerr_low, yerr_high])


def _parse_pm(cell: str) -> Tuple[float, float]:
    m = re.search(r"\$([0-9.]+)\\pm([0-9.]+)\$", cell.strip())
    if not m:
        raise ValueError(f"Could not parse mean+-sd from: {cell!r}")
    return float(m.group(1)), float(m.group(2))


def load_table_main_k8() -> Dict[str, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Parse confirmed primary table_main_k8.tex data."""
    text = (TABLES_DIR / "table_main_k8.tex").read_text(encoding="utf-8")
    ds_map = {
        "Two Moons": "two_moons",
        "Iris": "iris",
        "MNIST 3 vs. 6": "mnist_3_6",
    }
    data: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]] = {v: {} for v in ds_map.values()}
    current_ds = None
    for line in text.splitlines():
        line_s = line.strip()
        if "&" not in line_s or line_s.startswith("Dataset") or line_s.startswith("\\"):
            continue
        if "\\\\" not in line_s:
            continue
        row = line_s.split("\\\\")[0]
        parts = [p.strip() for p in row.split("&")]
        if len(parts) != 5:
            continue
        ds_cell, method, acc_c, gmap_c, gref_c = parts
        if ds_cell:
            current_ds = ds_map[ds_cell]
        assert current_ds is not None
        data[current_ds][method] = {
            "acc": _parse_pm(acc_c),
            "gamma_map": _parse_pm(gmap_c),
            "gamma_ref": _parse_pm(gref_c),
        }
    return data


def load_table_resolution() -> Dict[str, Dict[str, Dict[str, Dict[int, Tuple[float, float]]]]]:
    """Parse confirmed primary table_resolution.tex data."""
    text = (TABLES_DIR / "table_resolution.tex").read_text(encoding="utf-8")
    ds_map = {
        "Two Moons": "two_moons",
        "Iris": "iris",
        "MNIST 3 vs. 6": "mnist_3_6",
    }
    out: Dict[str, Dict[str, Dict[str, Dict[int, Tuple[float, float]]]]] = {
        "acc": {v: {} for v in ds_map.values()},
        "gamma_map": {v: {} for v in ds_map.values()},
    }
    section = None
    current_ds = None
    for line in text.splitlines():
        line_s = line.strip()
        if "Test accuracy" in line_s:
            section = "acc"
            current_ds = None
            continue
        if "\\gamma_{\\mathrm{map}}" in line_s:
            section = "gamma_map"
            current_ds = None
            continue
        if section is None or "&" not in line_s or "\\\\" not in line_s:
            continue
        if line_s.startswith("Dataset") or line_s.startswith("\\"):
            continue
        row = line_s.split("\\\\")[0]
        parts = [p.strip() for p in row.split("&")]
        if len(parts) != 5:
            continue
        ds_cell, method, c4, c8, c16 = parts
        if ds_cell:
            current_ds = ds_map[ds_cell]
        assert current_ds is not None
        out[section][current_ds][method] = {
            4: _parse_pm(c4),
            8: _parse_pm(c8),
            16: _parse_pm(c16),
        }
    return out


def make_fig_geometry() -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")

    t = np.linspace(0, 2 * np.pi, 600)
    ax.plot(np.cos(t), np.sin(t), color=PALETTE["Continuous"], lw=2.4, zorder=1)

    K = 8
    cb_angles = np.array([2.0 * np.pi * j / K for j in range(K)])
    cb_x, cb_y = np.cos(cb_angles), np.sin(cb_angles)
    ax.scatter(
        cb_x,
        cb_y,
        s=75,
        color=PALETTE["T-CQ"],
        edgecolors="white",
        linewidths=1.0,
        zorder=4,
        label=r"Phase-zero codebook $\mathcal{C}_8$ ($K=8$)",
    )

    ax.text(1.09, 0.0, r"$0$", ha="left", va="center", fontsize=9, color=PALETTE["Continuous"])
    ax.text(0.0, 1.09, r"$+\pi/2$", ha="center", va="bottom", fontsize=9, color=PALETTE["Continuous"])
    ax.text(0.0, -1.09, r"$-\pi/2$", ha="center", va="top", fontsize=9, color=PALETTE["Continuous"])
    ax.text(
        -0.88,
        0.0,
        r"$\pm\pi$" + "\n(cut)",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#555555",
    )

    eps = 0.28
    th1 = np.pi - eps
    th2 = -np.pi + eps
    p1 = (np.cos(th1), np.sin(th1))
    p2 = (np.cos(th2), np.sin(th2))

    eps_deg = np.degrees(eps)
    r_green = 1.13
    arc_green = Arc(
        (0, 0),
        2 * r_green,
        2 * r_green,
        angle=0,
        theta1=180 - eps_deg,
        theta2=180 + eps_deg,
        color=PALETTE["T-CQ"],
        lw=3.2,
        zorder=3,
    )
    ax.add_patch(arc_green)
    for ang in (th1, th2):
        ax.plot(
            [1.08 * np.cos(ang), 1.18 * np.cos(ang)],
            [1.08 * np.sin(ang), 1.18 * np.sin(ang)],
            color=PALETTE["T-CQ"],
            lw=1.6,
            zorder=3,
        )

    r_red = 0.86
    arc_red = Arc(
        (0, 0),
        2 * r_red,
        2 * r_red,
        angle=0,
        theta1=-180 + eps_deg,
        theta2=180 - eps_deg,
        color=PALETTE["Euclidean-PTQ"],
        lw=2.4,
        linestyle=(0, (5, 3)),
        zorder=2,
    )
    ax.add_patch(arc_red)
    for ang in (th1, th2):
        ax.plot(
            [0.82 * np.cos(ang), 0.90 * np.cos(ang)],
            [0.82 * np.sin(ang), 0.90 * np.sin(ang)],
            color=PALETTE["Euclidean-PTQ"],
            lw=1.5,
            zorder=2,
        )

    ax.scatter(
        [p1[0]],
        [p1[1]],
        s=95,
        marker="s",
        color=PALETTE["Euclidean-PTQ"],
        edgecolors="white",
        linewidths=1.0,
        zorder=5,
    )
    ax.scatter(
        [p2[0]],
        [p2[1]],
        s=95,
        marker="s",
        color=PALETTE["Circular-PTQ"],
        edgecolors="white",
        linewidths=1.0,
        zorder=5,
    )

    ax.annotate(
        r"$\theta_1 = \pi - \varepsilon$",
        xy=p1,
        xytext=(-1.32, 0.56),
        ha="right",
        va="center",
        fontsize=10.5,
        color=PALETTE["Euclidean-PTQ"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["Euclidean-PTQ"], lw=1.3, shrinkA=4, shrinkB=7),
    )
    ax.annotate(
        r"$\theta_2 = -\pi + \varepsilon$",
        xy=p2,
        xytext=(-1.32, -0.56),
        ha="right",
        va="center",
        fontsize=10.5,
        color=PALETTE["Circular-PTQ"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["Circular-PTQ"], lw=1.3, shrinkA=4, shrinkB=7),
    )

    ax.annotate(
        r"Circular distance" + "\n" + r"$d_{S^1}(\theta_1, \theta_2) = 2\varepsilon$",
        xy=(-r_green, 0.0),
        xytext=(-1.36, 0.0),
        ha="right",
        va="center",
        fontsize=9.5,
        color=PALETTE["T-CQ"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["T-CQ"], lw=1.5, shrinkA=4, shrinkB=3),
    )

    ax.annotate(
        "Unwrapped Euclidean\n" + r"$|\theta_1 - \theta_2| = 2\pi - 2\varepsilon$",
        xy=(r_red * np.cos(-0.42), r_red * np.sin(-0.42)),
        xytext=(0.10, -0.18),
        ha="center",
        va="center",
        fontsize=9.3,
        color=PALETTE["Euclidean-PTQ"],
        fontweight="bold",
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["Euclidean-PTQ"],
            lw=1.4,
            shrinkA=4,
            shrinkB=4,
        ),
    )

    handles = [
        mpl.lines.Line2D([], [], color=PALETTE["T-CQ"], marker="o", linestyle="None", markersize=7, label=r"Codebook $\mathcal{C}_8$ ($K=8$)"),
        mpl.lines.Line2D([], [], color=PALETTE["T-CQ"], lw=3.0, label=r"Shortest circular arc ($d_{S^1}=2\varepsilon$)"),
        mpl.lines.Line2D([], [], color=PALETTE["Euclidean-PTQ"], lw=2.2, linestyle="--", label=r"Unwrapped chart difference ($2\pi-2\varepsilon$)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.02),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    ax.set_xlim(-2.45, 1.35)
    ax.set_ylim(-1.32, 1.32)
    ax.set_title(r"Intrinsic geometry of a periodic parameter on $S^1$ ($K=8$)", pad=10)
    return save_fig(fig, "fig_geometry_submission.png")


def make_fig_method() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    fig.subplots_adjust(wspace=0.28)

    K = 8
    th = np.linspace(-np.pi, np.pi, 1000)
    wells = np.sin(0.5 * K * th) ** 2
    ax1.plot(th, wells, color=PALETTE["T-CQ"], lw=2.2, zorder=2)

    j = np.arange(K)
    cb = ((2.0 * np.pi * j / K + np.pi) % (2.0 * np.pi)) - np.pi
    ax1.scatter(
        cb,
        np.zeros_like(cb),
        s=54,
        color=PALETTE["Continuous"],
        edgecolors="white",
        linewidths=0.8,
        zorder=4,
        label=r"Codebook $c_0,\dots,c_7 \in [-\pi, \pi)$",
    )
    ax1.scatter(
        [np.pi],
        [0.0],
        s=62,
        facecolors="white",
        edgecolors=PALETTE["Continuous"],
        linewidths=1.8,
        zorder=5,
        label=r"Periodic wrap endpoint $+\pi$",
    )

    ax1.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
    ax1.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax1.set_xlim(-np.pi - 0.18, np.pi + 0.18)
    ax1.set_ylim(-0.08, 1.24)
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.set_xlabel(r"Parameter $\theta$ (rad)")
    ax1.set_ylabel(r"$\sin^2(K\theta / 2)$")
    ax1.set_title(r"Aligned codebook wells ($K = 8$)")
    ax1.legend(
        loc="upper center",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    T = 100
    t_arr = np.arange(T)
    t_h = 60  # floor(0.6 * 100)
    r_specs = [
        (2, PALETTE["Circular-PTQ"]),
        (5, PALETTE["T-CQ"]),
        (10, PALETTE["Shifted-T-CQ"]),
    ]

    ax2.axvspan(0, t_h, color=PALETTE["SinReQ-tau0"], alpha=0.14, label=r"Free phase ($t < t_{\mathrm{h}}$)")
    ax2.axvline(t_h, color=PALETTE["Continuous"], ls="--", lw=1.3, zorder=2)

    for r_val, col in r_specs:
        lam = np.zeros(T, dtype=float)
        u = (t_arr[t_h:] - t_h) / float(T - 1 - t_h)
        lam[t_h:] = (1.0 - np.exp(-r_val * u)) / (1.0 - np.exp(-r_val))
        ax2.plot(t_arr, lam, color=col, lw=2.3, label=rf"$r = {r_val}$", zorder=3)

    ax2.annotate(
        r"$t_{\mathrm{h}} = 60$" + "\n" + r"($\tau = 0.6$)",
        xy=(t_h, 0.22),
        xytext=(55, 0.22),
        ha="right",
        va="center",
        fontsize=8.8,
        color=PALETTE["Continuous"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["Continuous"], lw=1.1),
    )

    ax2.set_xticks([0, 20, 40, 60, 80, 99])
    ax2.set_xlim(-2, 101)
    ax2.set_ylim(-0.06, 1.12)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(r"Epoch $t$")
    ax2.set_ylabel(r"Normalized weight $\lambda_t / \lambda_{\max}$")
    ax2.set_title(r"Delayed hardening ($\tau = 0.6$, $t_{\mathrm{h}} = 60$)")
    ax2.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    return save_fig(fig, "fig_method_submission.png")


def make_fig_vqc_circuit() -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 4.9))
    ax.axis("off")

    y_wires = [3.6, 2.6, 1.6, 0.6]
    x_start, x_end = 0.7, 13.85

    for q, y in enumerate(y_wires):
        ax.text(
            0.52,
            y,
            rf"$|0\rangle_{{q_{q}}}$",
            ha="right",
            va="center",
            fontsize=11,
            color="#1F2937",
        )
        end_x = 12.60 if q == 0 else 10.65
        ax.plot([x_start, end_x], [y, y], color=PALETTE["Continuous"], lw=1.6, zorder=1)
        if q > 0:
            ax.plot([10.95, 12.60], [y, y], color="#B8C0CC", lw=1.5, ls="--", zorder=1)

    y_bot, y_top = 0.08, 4.12
    boxes = [
        (0.95, 3.05, PALETTE["Circular-PTQ"], "#EFF7FC", "State Preparation", r"$U_{\mathrm{enc}}(x)$"),
        (3.35, 8.60, PALETTE["T-CQ"], "#EEF9F5", r"Variational Layer $\ell$: $V_\ell(\theta)$", "(Trainable / Quantized)"),
        (10.55, 13.00, PALETTE["STE-QAT"], "#FBF2F7", "Observable Measurement", r"$z(x;\theta) = \langle Z_0 \rangle$"),
    ]
    for x0, x1, ec, fc, t1, t2 in boxes:
        rect = FancyBboxPatch(
            (x0, y_bot),
            x1 - x0,
            y_top - y_bot,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=1.8,
            linestyle="--",
            edgecolor=ec,
            facecolor=fc,
            zorder=0,
        )
        ax.add_patch(rect)
        xc = 0.5 * (x0 + x1)
        ax.text(
            xc,
            4.68,
            t1,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=ec if ec != PALETTE["STE-QAT"] else PALETTE["STE-QAT-11"],
        )
        ax.text(
            xc,
            4.34,
            t2,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#1F2937",
        )

    for q, y in enumerate(y_wires):
        gate = FancyBboxPatch(
            (1.30, y - 0.30),
            1.40,
            0.60,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.5,
            edgecolor=PALETTE["Circular-PTQ"],
            facecolor="#CFE8F7",
            zorder=3,
        )
        ax.add_patch(gate)
        ax.text(2.00, y, rf"$R_y(x_{q})$", ha="center", va="center", fontsize=10, color="#0B2E4A", zorder=4)

    for q, y in enumerate(y_wires):
        g_ry = FancyBboxPatch(
            (3.60, y - 0.30),
            1.42,
            0.60,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.5,
            edgecolor=PALETTE["T-CQ"],
            facecolor="#CBEFE3",
            zorder=3,
        )
        g_rz = FancyBboxPatch(
            (5.28, y - 0.30),
            1.42,
            0.60,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.5,
            edgecolor=PALETTE["T-CQ"],
            facecolor="#CBEFE3",
            zorder=3,
        )
        ax.add_patch(g_ry)
        ax.add_patch(g_rz)
        ax.text(4.31, y, rf"$R_y(\theta_{{\ell,{q},1}})$", ha="center", va="center", fontsize=9.8, color="#063D2D", zorder=4)
        ax.text(5.99, y, rf"$R_z(\theta_{{\ell,{q},2}})$", ha="center", va="center", fontsize=9.8, color="#063D2D", zorder=4)

    cnot_cols = [7.12, 7.46, 7.80]
    for idx, (ctrl, tgt) in enumerate([(0, 1), (1, 2), (2, 3)]):
        xc = cnot_cols[idx]
        yc, yt = y_wires[ctrl], y_wires[tgt]
        ax.plot([xc, xc], [yc, yt], color=PALETTE["Continuous"], lw=1.7, zorder=3)
        ax.scatter([xc], [yc], s=42, color=PALETTE["Continuous"], zorder=4)
        circ = plt.Circle((xc, yt), 0.135, edgecolor=PALETTE["Continuous"], facecolor="white", lw=1.7, zorder=4)
        ax.add_patch(circ)
        ax.plot([xc - 0.135, xc + 0.135], [yt, yt], color=PALETTE["Continuous"], lw=1.5, zorder=5)
        ax.plot([xc, xc], [yt - 0.135, yt + 0.135], color=PALETTE["Continuous"], lw=1.5, zorder=5)

    xw = 8.22
    yc, yt = y_wires[3], y_wires[0]
    ax.plot([xw, xw], [yc, yt], color=PALETTE["Euclidean-PTQ"], lw=1.8, ls=":", zorder=3)
    ax.scatter([xw], [yc], s=44, color=PALETTE["Euclidean-PTQ"], zorder=4)
    circ_w = plt.Circle((xw, yt), 0.135, edgecolor=PALETTE["Euclidean-PTQ"], facecolor="white", lw=1.7, zorder=4)
    ax.add_patch(circ_w)
    ax.plot([xw - 0.135, xw + 0.135], [yt, yt], color=PALETTE["Euclidean-PTQ"], lw=1.5, zorder=5)
    ax.plot([xw, xw], [yt - 0.135, yt + 0.135], color=PALETTE["Euclidean-PTQ"], lw=1.5, zorder=5)

    badge = FancyBboxPatch(
        (8.84, 1.84),
        1.48,
        0.52,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.2,
        edgecolor=PALETTE["T-CQ"],
        facecolor="white",
        zorder=4,
    )
    ax.add_patch(badge)
    ax.text(
        9.58,
        2.10,
        r"$\times\, L_{\mathrm{layers}} = 2$",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#063D2D",
        zorder=5,
    )

    meas = FancyBboxPatch(
        (10.82, y_wires[0] - 0.34),
        1.92,
        0.68,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6,
        edgecolor=PALETTE["STE-QAT-11"],
        facecolor="#F4DFEC",
        zorder=3,
    )
    ax.add_patch(meas)
    ax.text(
        11.78,
        y_wires[0],
        r"Measure $\langle Z_0 \rangle$",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#4A1130",
        zorder=4,
    )

    ax.annotate(
        "",
        xy=(13.78, y_wires[0]),
        xytext=(12.76, y_wires[0]),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color=PALETTE["Continuous"], lw=1.8),
        zorder=4,
    )
    ax.text(
        13.86,
        y_wires[0],
        r"$\hat{y} = \mathrm{sgn}_+(z)$",
        ha="left",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#1F2937",
    )

    ax.set_xlim(-0.15, 15.65)
    ax.set_ylim(-0.15, 5.20)
    return save_fig(fig, "fig_vqc_circuit_submission.png")


def make_fig_main_k8() -> Path:
    data = load_table_main_k8()
    datasets = [("two_moons", "Two\nMoons"), ("iris", "Iris"), ("mnist_3_6", "MNIST\n3 vs. 6")]
    methods_all = [
        "Continuous",
        "Circular-PTQ",
        "Prior-Fitted Coord. CKM",
        "STE-QAT",
        "T-CQ",
    ]
    methods_quant = methods_all[1:]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.35))
    fig.subplots_adjust(wspace=0.30, bottom=0.22)

    x_centers = np.arange(len(datasets), dtype=float)
    w_all = 0.15
    w_quant = 0.18

    ax = axes[0]
    for m_idx, method in enumerate(methods_all):
        offset = (m_idx - 2.0) * w_all
        means = np.array([data[ds][method]["acc"][0] for ds, _ in datasets])
        sds = np.array([data[ds][method]["acc"][1] for ds, _ in datasets])
        ax.bar(
            x_centers + offset,
            means,
            width=w_all * 0.94,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.5,
            label=method,
            zorder=3,
        )
        ax.errorbar(
            x_centers + offset,
            means,
            yerr=sds,
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.15,
            capsize=2.6,
            zorder=4,
        )
    ax.set_ylim(0.66, 1.04)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy")

    ax = axes[1]
    y_floor = 1e-4
    ax.set_yscale("log")
    for m_idx, method in enumerate(methods_quant):
        offset = (m_idx - 1.5) * w_quant
        means = np.array([data[ds][method]["gamma_map"][0] for ds, _ in datasets])
        sds = np.array([data[ds][method]["gamma_map"][1] for ds, _ in datasets])
        heights = np.maximum(means - y_floor, 0.0)
        ax.bar(
            x_centers + offset,
            heights,
            bottom=y_floor,
            width=w_quant * 0.94,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        yerr = _clamp_log_err(means, sds, floor=y_floor)
        ax.errorbar(
            x_centers + offset,
            means,
            yerr=yerr,
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.15,
            capsize=2.6,
            zorder=4,
        )
    ax.set_ylim(y_floor, 1.25)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.set_ylabel(r"Projection diagnostic $\gamma_{\mathrm{map}}$")
    ax.set_title("Deployment stability")

    ax = axes[2]
    for m_idx, method in enumerate(methods_all):
        offset = (m_idx - 2.0) * w_all
        means = np.array([data[ds][method]["gamma_ref"][0] for ds, _ in datasets])
        sds = np.array([data[ds][method]["gamma_ref"][1] for ds, _ in datasets])
        ax.bar(
            x_centers + offset,
            means,
            width=w_all * 0.94,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        yerr = _clamp_linear_zero_err(means, sds)
        ax.errorbar(
            x_centers + offset,
            means,
            yerr=yerr,
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.15,
            capsize=2.6,
            zorder=4,
        )
    ax.set_ylim(0.0, 1.95)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax.set_ylabel(r"Reference shock $\gamma_{\mathrm{ref}}$")
    ax.set_title("End-to-end displacement")

    for ax in axes:
        ax.set_xticks(x_centers)
        ax.set_xticklabels([lbl for _, lbl in datasets])
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=9,
    )

    return save_fig(fig, "fig_main_k8_submission.png")


def make_fig_resolution_sweep() -> Path:
    data = load_table_resolution()
    datasets = [("two_moons", "Two Moons"), ("iris", "Iris"), ("mnist_3_6", "MNIST 3 vs. 6")]
    methods = [
        ("Circular-PTQ", "o", -0.10),
        ("STE-QAT", "s", 0.0),
        ("T-CQ", "^", +0.10),
    ]
    ks = [4, 8, 16]
    x_base = np.array([0.0, 1.0, 2.0])

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.9), sharex=True)
    fig.subplots_adjust(wspace=0.22, hspace=0.18, bottom=0.14)

    y_floor = 5e-4

    for col, (ds_key, ds_label) in enumerate(datasets):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        for method, marker, dodge in methods:
            acc_m = np.array([data["acc"][ds_key][method][k][0] for k in ks])
            acc_sd = np.array([data["acc"][ds_key][method][k][1] for k in ks])
            gam_m = np.array([data["gamma_map"][ds_key][method][k][0] for k in ks])
            gam_sd = np.array([data["gamma_map"][ds_key][method][k][1] for k in ks])

            xd = x_base + dodge
            ax_top.errorbar(
                xd,
                acc_m,
                yerr=acc_sd,
                color=PALETTE[method],
                marker=marker,
                markersize=6.2,
                lw=2.0,
                capsize=3.2,
                elinewidth=1.35,
                label=method if col == 0 else None,
                zorder=4,
            )

            yerr_log = _clamp_log_err(gam_m, gam_sd, floor=y_floor)
            ax_bot.errorbar(
                xd,
                gam_m,
                yerr=yerr_log,
                color=PALETTE[method],
                marker=marker,
                markersize=6.2,
                lw=2.0,
                capsize=3.2,
                elinewidth=1.35,
                zorder=4,
            )

        ax_top.set_title(ds_label, pad=9)
        ax_top.set_ylim(0.55, 1.04)
        ax_top.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])

        ax_bot.set_yscale("log")
        ax_bot.set_ylim(y_floor, 1.45)
        ax_bot.set_yticks([1e-3, 1e-2, 1e-1, 1e0])
        ax_bot.set_xticks(x_base)
        ax_bot.set_xticklabels([str(k) for k in ks])
        ax_bot.set_xlim(-0.35, 2.35)
        ax_bot.set_xlabel(r"Codebook size $K$")

    axes[0, 0].set_ylabel("Test accuracy")
    axes[1, 0].set_ylabel(r"Projection diagnostic $\gamma_{\mathrm{map}}$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=9.2,
    )

    return save_fig(fig, "fig_resolution_sweep_submission.png")


def make_fig_convergence() -> Path:
    with open(RESULTS_DIR / "convergence_k8.json", "r", encoding="utf-8") as f:
        conv = json.load(f)

    datasets = [("two_moons", "Two Moons"), ("iris", "Iris"), ("mnist_3_6", "MNIST 3 vs. 6")]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35))
    fig.subplots_adjust(wspace=0.40, bottom=0.22)

    for idx, (ds_key, ds_title) in enumerate(datasets):
        ax = axes[idx]
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color("#4B5563")
        ax2.grid(False)

        ds_obj = conv["datasets"][ds_key]
        epochs = np.asarray(ds_obj["epochs"], dtype=float)

        for method in ("T-CQ", "STE-QAT"):
            m_obj = ds_obj[method]
            mse_m = np.asarray(m_obj["train_mse_mean"], dtype=float)
            mse_sd = np.asarray(m_obj["train_mse_sd"], dtype=float)
            dist_m = np.asarray(m_obj["codebook_dist_mean"], dtype=float)
            col = PALETTE[method]

            ax.fill_between(
                epochs,
                np.maximum(mse_m - mse_sd, 0.0),
                mse_m + mse_sd,
                color=col,
                alpha=0.16,
                zorder=1,
            )
            ax.plot(
                epochs,
                mse_m,
                color=col,
                lw=2.1,
                ls="-",
                label=f"{method} task MSE" if idx == 0 else None,
                zorder=3,
            )
            ax2.plot(
                epochs,
                dist_m,
                color=col,
                lw=2.0,
                ls="--",
                label=f"{method} distance" if idx == 0 else None,
                zorder=4,
            )

        ax.set_title(ds_title, pad=9)
        ax.set_xlabel(r"Epoch $t$")
        ax.set_xticks([0, 20, 40, 60, 80, 99])
        ax.set_xlim(-1, 100)
        ax.set_ylim(0.10, 1.38)
        ax2.set_ylim(0.0, 0.27)
        ax2.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
        ax2.tick_params(axis="y", labelsize=8.5, colors="#374151")

        if idx == 0:
            ax.set_ylabel("Training task MSE")
        if idx == 2:
            ax2.set_ylabel("Mean circular codebook distance (rad)", labelpad=8, color="#374151")

    h1, l1 = axes[0].get_legend_handles_labels()
    twin0 = [a for a in fig.axes if a not in axes][0]
    h2, l2 = twin0.get_legend_handles_labels()

    fig.legend(
        [h1[0], h1[1], h2[0], h2[1]],
        [l1[0], l1[1], l2[0], l2[1]],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=9,
    )

    return save_fig(fig, "fig_convergence_comparison_submission.png")


def make_fig_extended_ablations() -> Path:
    with open(RESULTS_DIR / "extended_summary.json", "r", encoding="utf-8") as f:
        ext = json.load(f)
    with open(RESULTS_DIR / "summary.json", "r", encoding="utf-8") as f:
        summ = json.load(f)

    fig = plt.figure(figsize=(13.6, 12.6))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.05, 0.95, 1.02], hspace=0.66)

    datasets = [("two_moons", "Two Moons"), ("iris", "Iris"), ("mnist_3_6", "MNIST 3 vs. 6")]

    gs1 = outer[0].subgridspec(1, 2, wspace=0.22)
    ax_map = fig.add_subplot(gs1[0])
    ax_ref = fig.add_subplot(gs1[1])

    abl_methods = [
        ("T-CQ", "T-CQ"),
        ("T-CQ-Relax", "T-CQ-Relax"),
        ("SinReQ-tau0", r"SinReQ-$\tau_0$"),
        ("Shifted-T-CQ", "Shifted-T-CQ"),
        ("Bhattacharjee-StochQAT", "Bhattacharjee-StochQAT"),
        ("Theory-Riemannian-TCQ", "Theory-Riemannian-TCQ"),
    ]
    k8_part1 = ext["part1_ablations"]["agg_noiseless"]["K=8"]
    xc = np.arange(len(datasets), dtype=float)
    bw = 0.13
    y_floor = 4e-5

    ax_map.set_yscale("log")
    for idx, (m_key, m_lbl) in enumerate(abl_methods):
        off = (idx - 2.5) * bw
        gmap_m = np.array([k8_part1[ds][m_key]["gamma_map"]["mean"] for ds, _ in datasets])
        gmap_sd = np.array([k8_part1[ds][m_key]["gamma_map"]["sd"] for ds, _ in datasets])
        gref_m = np.array([k8_part1[ds][m_key]["gamma_ref"]["mean"] for ds, _ in datasets])
        gref_sd = np.array([k8_part1[ds][m_key]["gamma_ref"]["sd"] for ds, _ in datasets])

        ax_map.bar(
            xc + off,
            np.maximum(gmap_m - y_floor, 0.0),
            bottom=y_floor,
            width=bw * 0.92,
            color=PALETTE[m_key],
            edgecolor="white",
            lw=0.4,
            label=m_lbl,
            zorder=3,
        )
        ax_map.errorbar(
            xc + off,
            gmap_m,
            yerr=_clamp_log_err(gmap_m, gmap_sd, floor=y_floor),
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )

        ax_ref.bar(
            xc + off,
            gref_m,
            width=bw * 0.92,
            color=PALETTE[m_key],
            edgecolor="white",
            lw=0.4,
            zorder=3,
        )
        ax_ref.errorbar(
            xc + off,
            gref_m,
            yerr=_clamp_linear_zero_err(gref_m, gref_sd),
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )

    ax_map.set_ylim(y_floor, 0.85)
    ax_map.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax_map.set_ylabel(r"$\gamma_{\mathrm{map}}$")
    ax_map.set_title(r"(a) Part 1 $K=8$ ablations: local projection diagnostic $\gamma_{\mathrm{map}}$")

    ax_ref.set_ylim(0.0, 1.45)
    ax_ref.set_ylabel(r"$\gamma_{\mathrm{ref}}$")
    ax_ref.set_title(r"(b) Part 1 $K=8$ ablations: continuous-reference shock $\gamma_{\mathrm{ref}}$")

    for ax in (ax_map, ax_ref):
        ax.set_xticks(xc)
        ax.set_xticklabels([lbl for _, lbl in datasets])
        ax.set_axisbelow(True)

    h_r1, l_r1 = ax_map.get_legend_handles_labels()
    ax_map.legend(
        h_r1,
        l_r1,
        loc="upper center",
        bbox_to_anchor=(1.11, -0.15),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.3,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    gs2 = outer[1].subgridspec(1, 3, wspace=0.24)
    ks = [4, 8, 16]
    xk = np.array([0.0, 1.0, 2.0])
    y_floor_sc = 4e-5
    row2_axes = []
    for col, (ds_key, ds_lbl) in enumerate(datasets):
        ax = fig.add_subplot(gs2[col])
        row2_axes.append(ax)
        ax.set_yscale("log")

        tcq_m = np.array([ext["part1_ablations"]["agg_noiseless"][f"K={k}"][ds_key]["T-CQ"]["gamma_map"]["mean"] for k in ks])
        tcq_sd = np.array([ext["part1_ablations"]["agg_noiseless"][f"K={k}"][ds_key]["T-CQ"]["gamma_map"]["sd"] for k in ks])
        sc_m = np.array([ext["part1_ablations"]["agg_noiseless"][f"K={k}"][ds_key]["Scaled-T-CQ"]["gamma_map"]["mean"] for k in ks])
        sc_sd = np.array([ext["part1_ablations"]["agg_noiseless"][f"K={k}"][ds_key]["Scaled-T-CQ"]["gamma_map"]["sd"] for k in ks])

        ax.errorbar(
            xk - 0.06,
            tcq_m,
            yerr=_clamp_log_err(tcq_m, tcq_sd, floor=y_floor_sc),
            color=PALETTE["T-CQ"],
            marker="^",
            markersize=6.2,
            lw=2.0,
            capsize=3.0,
            label="Unscaled T-CQ" if col == 0 else None,
            zorder=4,
        )
        ax.errorbar(
            xk + 0.06,
            sc_m,
            yerr=_clamp_log_err(sc_m, sc_sd, floor=y_floor_sc),
            color=PALETTE["T-CQ-Relax"],
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.8,
            markersize=6.2,
            lw=1.9,
            ls="--",
            capsize=3.0,
            label=r"Curvature-normalized Scaled-T-CQ ($\lambda_{\max}(K)=\lambda_{\max}^{(8)}(8/K)^2$)" if col == 0 else None,
            zorder=4,
        )
        ax.set_ylim(y_floor_sc, 0.55)
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
        ax.set_xticks(xk)
        ax.set_xticklabels([f"K={k}" for k in ks])
        ax.set_xlim(-0.35, 2.35)
        ax.set_title(ds_lbl, pad=6, fontsize=10.5)
        if col == 0:
            ax.set_ylabel(r"$\gamma_{\mathrm{map}}$")

    row2_axes[1].text(
        0.5,
        1.20,
        r"(c) Curvature-normalized $K$-sweep ($\gamma_{\mathrm{map}}$, $K \in \{4, 8, 16\}$)",
        transform=row2_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
    )

    h_r2, l_r2 = row2_axes[0].get_legend_handles_labels()
    row2_axes[1].legend(
        h_r2,
        l_r2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    gs3 = outer[2].subgridspec(1, 3, wspace=0.24)
    shots_list = [256, 1024, 4096]
    xm = np.array([0.0, 1.0, 2.0])
    shot_methods = [
        ("Continuous", "Continuous", "o", -0.06),
        ("Circular-PTQ", "Circular-PTQ", "s", -0.02),
        ("T-CQ", "T-CQ", "^", +0.02),
        ("STE-QAT", "STE-QAT", "D", +0.05),
        ("STE-QAT-11", "STE-QAT-11", "v", +0.08),
    ]
    row3_axes = []
    for col, (ds_key, ds_lbl) in enumerate(datasets):
        ax = fig.add_subplot(gs3[col])
        row3_axes.append(ax)
        ax.set_yscale("log")

        for m_key, m_lbl, mk, off in shot_methods:
            emp = np.array([summ["agg_finite_shots_k8"][ds_key][m_key][f"M={m}"]["emp_rms"]["mean"] for m in shots_list])
            bnd = np.array([summ["agg_finite_shots_k8"][ds_key][m_key][f"M={m}"]["cor2_rms_bound"]["mean"] for m in shots_list])
            col_hex = PALETTE[m_key]
            ax.plot(
                xm + off,
                emp,
                color=col_hex,
                marker=mk,
                markersize=5.4,
                lw=1.9,
                ls="-",
                label=m_lbl if col == 0 else None,
                zorder=4,
            )
            ax.plot(
                xm + off,
                bnd,
                color=col_hex,
                lw=1.5,
                ls=":",
                alpha=0.90,
                zorder=3,
            )

        ax.set_ylim(8e-3, 3.6)
        ax.set_yticks([1e-2, 1e-1, 1e0])
        ax.set_xticks(xm)
        ax.set_xticklabels([str(m) for m in shots_list])
        ax.set_xlim(-0.30, 2.30)
        ax.set_xlabel(r"Shots $M$ ($K=8$)")
        ax.set_title(ds_lbl, pad=6, fontsize=10.5)
        if col == 0:
            ax.set_ylabel("Score RMS displacement")

    row3_axes[1].text(
        0.5,
        1.20,
        r"(d) Finite-shot Corollary 2 RMS scaling across $M \in \{256, 1024, 4096\}$",
        transform=row3_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
    )

    h_r3, l_r3 = row3_axes[0].get_legend_handles_labels()
    h_r3 = h_r3 + [
        mpl.lines.Line2D([], [], color="#34495E", lw=1.9, ls="-", label="Empirical RMS"),
        mpl.lines.Line2D([], [], color="#34495E", lw=1.6, ls=":", label="Cor. 2 upper bound"),
    ]
    l_r3 = l_r3 + ["Empirical RMS", "Cor. 2 upper bound"]
    row3_axes[1].legend(
        h_r3,
        l_r3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=7,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.2,
        columnspacing=0.9,
        handletextpad=0.45,
    )

    return save_fig(fig, "fig_extended_ablations_k8.png")


def make_fig_real_datasets_hardware() -> Path:
    with open(RESULTS_DIR / "extended_summary.json", "r", encoding="utf-8") as f:
        ext = json.load(f)

    part2_nl = ext["part2_real_datasets"]["agg_noiseless"]["K=8"]
    part2_hw = ext["part2_real_datasets"]["agg_hardware_k8"]

    datasets = [
        ("breast_cancer", "Breast\nCancer"),
        ("mnist_3_6_large", "MNIST\n3 vs. 6 (1k)"),
        ("digits_3_8", "UCI Digits\n3 vs. 8"),
    ]

    methods_all = [
        ("Continuous", "Continuous", None),
        ("Circular-PTQ", "Circular-PTQ", None),
        ("Euclidean-PTQ", "Euclidean-PTQ", None),
        ("STE-QAT", "STE-QAT", None),
        ("STE-QAT-11", "STE-QAT-11", None),
        ("SinReQ-tau0", r"SinReQ-$\tau_0$", None),
        ("Bhattacharjee-StochQAT", "Bhattacharjee-StochQAT", "///"),
        ("T-CQ", "T-CQ", None),
        ("T-CQ-Relax", "T-CQ-Relax", None),
    ]
    methods_quant = methods_all[1:]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9))
    fig.subplots_adjust(wspace=0.28, bottom=0.26)

    x_centers = np.array([0.0, 1.25, 2.50])
    w9 = 0.105
    w8 = 0.118
    y_floor = 5e-5

    ax = axes[0]
    for idx, (m_key, m_lbl, hatch) in enumerate(methods_all):
        off = (idx - 4.0) * w9
        means = np.array([part2_hw[ds][m_key]["hw_shot_acc_4096"]["mean"] for ds, _ in datasets])
        sds = np.array([part2_hw[ds][m_key]["hw_shot_acc_4096"]["sd"] for ds, _ in datasets])
        ax.bar(
            x_centers + off,
            means,
            width=w9 * 0.92,
            color=PALETTE[m_key],
            hatch=hatch,
            edgecolor="white",
            linewidth=0.4,
            label=m_lbl,
            zorder=3,
        )
        ax.errorbar(
            x_centers + off,
            means,
            yerr=sds,
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=1.8,
            zorder=4,
        )
    ax.set_ylim(0.76, 1.055)
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_ylabel(r"4096-shot test accuracy ($\mathtt{FakeManilaV2}$)")
    ax.set_title(r"(a) Hardware-emulated 4096-shot accuracy")

    ax = axes[1]
    ax.set_yscale("log")
    for idx, (m_key, m_lbl, hatch) in enumerate(methods_quant):
        off = (idx - 3.5) * w8
        means = np.array([part2_nl[ds][m_key]["gamma_map"]["mean"] for ds, _ in datasets])
        sds = np.array([part2_nl[ds][m_key]["gamma_map"]["sd"] for ds, _ in datasets])
        ax.bar(
            x_centers + off,
            np.maximum(means - y_floor, 0.0),
            bottom=y_floor,
            width=w8 * 0.92,
            color=PALETTE[m_key],
            hatch=hatch,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.errorbar(
            x_centers + off,
            means,
            yerr=_clamp_log_err(means, sds, floor=y_floor),
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=1.8,
            zorder=4,
        )
    ax.set_ylim(y_floor, 0.70)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_ylabel(r"Noiseless projection shock $\gamma_{\mathrm{map}}$")
    ax.set_title(r"(b) Noiseless deployment shock $\gamma_{\mathrm{map}}$")

    ax = axes[2]
    ax.set_yscale("log")
    for idx, (m_key, m_lbl, hatch) in enumerate(methods_quant):
        off = (idx - 3.5) * w8
        means = np.array([part2_hw[ds][m_key]["gamma_B_loc"]["mean"] for ds, _ in datasets])
        sds = np.array([part2_hw[ds][m_key]["gamma_B_loc"]["sd"] for ds, _ in datasets])
        ax.bar(
            x_centers + off,
            np.maximum(means - y_floor, 0.0),
            bottom=y_floor,
            width=w8 * 0.92,
            color=PALETTE[m_key],
            hatch=hatch,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.errorbar(
            x_centers + off,
            means,
            yerr=_clamp_log_err(means, sds, floor=y_floor),
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=1.8,
            zorder=4,
        )
    ax.set_ylim(y_floor, 0.70)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_ylabel(r"Mixed-state Bures shock $\gamma_{\mathrm{B,loc}}$ ($\mathtt{FakeManilaV2}$)")
    ax.set_title(r"(c) Noisy mixed-state Bures shock $\gamma_{\mathrm{B,loc}}$")

    for ax in axes:
        ax.set_xticks(x_centers)
        ax.set_xticklabels([lbl for _, lbl in datasets])
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.8,
    )

    return save_fig(fig, "fig_real_datasets_hardware_k8.png")


def make_fig_multi_qubit_scaling() -> Path:
    with open(RESULTS_DIR / "multi_qubit_summary.json", "r", encoding="utf-8") as f:
        mq = json.load(f)

    fig = plt.figure(figsize=(13.8, 14.6))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.05, 0.95, 0.95, 0.92], hspace=0.66)

    datasets = [
        ("breast_cancer", "Breast Cancer (340/86/143)"),
        ("digits_3_8", "UCI Digits 3 vs. 8 (213/54/90)"),
        ("mnist_3_6_600", "MNIST 3 vs. 6 (360/90/150)"),
    ]
    n_list_all = [4, 6, 8, 10, 12]
    n_list_dm = [4, 6, 8]

    q_methods = [
        ("Circular-PTQ", "Circular-PTQ", "o", "-", False, -0.30),
        ("Euclidean-PTQ", "Euclidean-PTQ", "X", "-", False, -0.20),
        ("STE-QAT-11", "STE-QAT-11", "s", "-", False, -0.10),
        ("SinReQ-tau0", r"SinReQ-$\tau_0$", "v", "-", False, 0.00),
        ("Bhattacharjee-StochQAT", "Bhattacharjee-StochQAT", "D", ":", True, +0.10),
        ("T-CQ", "T-CQ", "^", "-", False, +0.20),
        ("T-CQ-Relax", "T-CQ-Relax", "P", "--", False, +0.30),
    ]
    y_floor = 4e-5

    gs1 = outer[0].subgridspec(1, 3, wspace=0.22)
    r1_axes = []
    xn_all = np.asarray(n_list_all, dtype=float)
    for col, (ds_key, ds_lbl) in enumerate(datasets):
        ax = fig.add_subplot(gs1[col])
        r1_axes.append(ax)
        ax.set_yscale("log")

        for m_key, m_lbl, mk, ls, open_f, dodge in q_methods:
            means = np.array(
                [mq["agg_noiseless"][f"n={n}"][ds_key][m_key]["gamma_map"]["mean"] for n in n_list_all]
            )
            sds = np.array(
                [mq["agg_noiseless"][f"n={n}"][ds_key][m_key]["gamma_map"]["sd"] for n in n_list_all]
            )
            col_hex = PALETTE[m_key]
            ax.errorbar(
                xn_all + dodge,
                means,
                yerr=_clamp_log_err(means, sds, floor=y_floor),
                color=col_hex,
                marker=mk,
                markerfacecolor="white" if open_f else col_hex,
                markeredgewidth=1.4 if open_f else 0.8,
                markersize=5.4,
                lw=1.7,
                ls=ls,
                capsize=2.2,
                elinewidth=1.0,
                label=m_lbl if col == 0 else None,
                zorder=4,
            )

        ax.set_ylim(y_floor, 1.30)
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
        ax.set_xticks(xn_all)
        ax.set_xticklabels([str(n) for n in n_list_all])
        ax.set_xlim(3.1, 12.9)
        ax.set_title(ds_lbl, pad=6, fontsize=10.5)
        if col == 0:
            ax.set_ylabel(r"Noiseless $\gamma_{\mathrm{map}}$")

    r1_axes[1].text(
        0.5,
        1.20,
        r"(a) Noiseless deployment shock $\gamma_{\mathrm{map}}(n)$ across $n \in \{4,6,8,10,12\}$ ($N = 4n$ angles, $K=8$)",
        transform=r1_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
    )

    gs2 = outer[1].subgridspec(1, 3, wspace=0.22)
    r2_axes = []
    xn_dm = np.asarray(n_list_dm, dtype=float)
    for col, (ds_key, ds_lbl) in enumerate(datasets):
        ax = fig.add_subplot(gs2[col])
        r2_axes.append(ax)
        ax.set_yscale("log")

        for m_key, m_lbl, mk, ls, open_f, dodge in q_methods:
            means = np.array(
                [mq["agg_hardware"][f"n={n}"][ds_key][m_key]["gamma_B_loc"]["mean"] for n in n_list_dm]
            )
            sds = np.array(
                [mq["agg_hardware"][f"n={n}"][ds_key][m_key]["gamma_B_loc"]["sd"] for n in n_list_dm]
            )
            col_hex = PALETTE[m_key]
            ax.errorbar(
                xn_dm + dodge * 0.85,
                means,
                yerr=_clamp_log_err(means, sds, floor=y_floor),
                color=col_hex,
                marker=mk,
                markerfacecolor="white" if open_f else col_hex,
                markeredgewidth=1.4 if open_f else 0.8,
                markersize=5.4,
                lw=1.7,
                ls=ls,
                capsize=2.2,
                elinewidth=1.0,
                zorder=4,
            )

        ax.set_ylim(y_floor, 1.30)
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
        ax.set_xticks(xn_dm)
        ax.set_xticklabels([str(n) for n in n_list_dm])
        ax.set_xlim(3.2, 8.8)
        ax.set_title(ds_lbl, pad=6, fontsize=10.5)
        if col == 0:
            ax.set_ylabel(r"Noisy $\gamma_{\mathrm{B,loc}}$ ($\mathtt{FakeKolkataV2}$)")

    r2_axes[1].text(
        0.5,
        1.20,
        r"(b) $\mathtt{FakeKolkataV2}$ mixed-state Bures shock $\gamma_{\mathrm{B,loc}}(n)$ across $n \in \{4,6,8\}$",
        transform=r2_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
    )

    h_q, l_q = r1_axes[0].get_legend_handles_labels()
    r2_axes[1].legend(
        h_q,
        l_q,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=7,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.2,
        columnspacing=0.85,
        handletextpad=0.40,
    )

    gs3 = outer[2].subgridspec(1, 3, wspace=0.22)
    r3_axes = []
    acc_methods = [
        ("Continuous", "Continuous", "o", -0.24),
        ("Circular-PTQ", "Circular-PTQ", "s", -0.08),
        ("STE-QAT-11", "STE-QAT-11", "D", +0.08),
        ("T-CQ", "T-CQ (= T-CQ-Relax)", "^", +0.24),
    ]
    for col, (ds_key, ds_lbl) in enumerate(datasets):
        ax = fig.add_subplot(gs3[col])
        r3_axes.append(ax)

        for m_key, m_lbl, mk, dodge in acc_methods:
            means = np.array(
                [mq["agg_hardware"][f"n={n}"][ds_key][m_key]["hw_shot_acc"]["mean"] for n in n_list_all]
            )
            sds = np.array(
                [mq["agg_hardware"][f"n={n}"][ds_key][m_key]["hw_shot_acc"]["sd"] for n in n_list_all]
            )
            ax.errorbar(
                xn_all + dodge,
                means,
                yerr=sds,
                color=PALETTE[m_key],
                marker=mk,
                markersize=5.6,
                lw=1.8,
                capsize=2.5,
                elinewidth=1.1,
                label=m_lbl if col == 0 else None,
                zorder=4,
            )

        ax.set_ylim(0.75, 1.03)
        ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
        ax.set_xticks(xn_all)
        ax.set_xticklabels([str(n) for n in n_list_all])
        ax.set_xlim(3.2, 12.8)
        ax.set_xlabel(r"Qubits $n$")
        ax.set_title(ds_lbl, pad=6, fontsize=10.5)
        if col == 0:
            ax.set_ylabel("1024-shot accuracy")

    r3_axes[1].text(
        0.5,
        1.20,
        r"(c) $\mathtt{FakeKolkataV2}$ 1024-shot test accuracy across $n \in \{4,6,8,10,12\}$",
        transform=r3_axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
    )

    h_acc, l_acc = r3_axes[0].get_legend_handles_labels()
    r3_axes[1].legend(
        h_acc,
        l_acc,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.5,
    )

    gs4 = outer[3].subgridspec(1, 2, wspace=0.28)
    ax_rt = fig.add_subplot(gs4[0])
    ax_pca = fig.add_subplot(gs4[1])

    rs = mq["routing_stats"]
    n_rt = np.array([r["n_qubits"] for r in rs], dtype=float)
    ideal_cx = np.array([r["ideal_cx"] for r in rs], dtype=float)
    full27_cx = np.array([r["full27_cx"] for r in rs], dtype=float)
    full27_depth = np.array([r["full27_depth"] for r in rs], dtype=float)

    ax_rt.plot(
        n_rt,
        ideal_cx,
        color=PALETTE["Continuous"],
        ls="--",
        marker="o",
        markersize=5.4,
        lw=1.8,
        label=r"Ideal ring CX ($2n$)",
        zorder=3,
    )
    ax_rt.plot(
        n_rt,
        full27_cx,
        color=PALETTE["Circular-PTQ"],
        ls="-",
        marker="s",
        markersize=5.8,
        lw=2.1,
        label=r"Routed 27q CX ($\mathtt{FakeKolkataV2}$)",
        zorder=4,
    )
    ax_rt.plot(
        n_rt,
        full27_depth,
        color=PALETTE["Euclidean-PTQ"],
        ls="-",
        marker="^",
        markersize=5.8,
        lw=2.0,
        label="Routed 27q circuit depth",
        zorder=4,
    )

    idx12 = list(n_rt).index(12.0)
    ax_rt.annotate(
        "Native 12-cycle\n(0 SWAPs, 24 CX)",
        xy=(12.0, full27_cx[idx12] - 1.5),
        xytext=(11.4, 9.5),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["T-CQ"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1FAE5", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["T-CQ"], lw=1.3),
    )
    ax_rt.scatter([12.0], [full27_cx[idx12]], s=95, facecolors="none", edgecolors=PALETTE["T-CQ"], lw=2.0, zorder=5)

    ax_rt.set_xticks(n_rt)
    ax_rt.set_xticklabels([str(int(n)) for n in n_rt])
    ax_rt.set_xlim(3.3, 14.7)
    ax_rt.set_ylim(0, 82)
    ax_rt.set_xlabel(r"Logical qubits $n$")
    ax_rt.set_ylabel("Gate count / circuit depth")
    ax_rt.set_title(r"(d) 27-qubit $\mathtt{FakeKolkataV2}$ heavy-hex routing overhead", pad=8)
    ax_rt.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3)

    pca_specs = [
        ("breast_cancer", "Breast Cancer (30 raw features)", PALETTE["T-CQ"], "o"),
        ("digits_3_8", "UCI Digits 3 vs. 8 (64 pixels)", PALETTE["Circular-PTQ"], "s"),
        ("mnist_3_6_600", "MNIST 3 vs. 6 (784 pixels)", PALETTE["STE-QAT"], "^"),
    ]
    for ds_key, ds_lbl, col_hex, mk in pca_specs:
        means = np.array([mq["pca_explained_variance"][f"n={n}"][ds_key]["mean"] for n in n_list_all])
        sds = np.array([mq["pca_explained_variance"][f"n={n}"][ds_key]["sd"] for n in n_list_all])
        ax_pca.errorbar(
            xn_all,
            100.0 * means,
            yerr=100.0 * sds,
            color=col_hex,
            marker=mk,
            markersize=5.8,
            lw=2.1,
            capsize=3.0,
            label=ds_lbl,
            zorder=4,
        )

    ax_pca.set_xticks(xn_all)
    ax_pca.set_xticklabels([str(n) for n in n_list_all])
    ax_pca.set_xlim(3.3, 12.7)
    ax_pca.set_ylim(18, 104)
    ax_pca.set_xlabel(r"PCA components / qubits $n$")
    ax_pca.set_ylabel("Cumulative explained variance (%)")
    ax_pca.set_title(r"(e) Train-fold PCA-$n$ cumulative variance retained", pad=8)
    ax_pca.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3)

    return save_fig(fig, "fig_multi_qubit_scaling.png")


def main() -> None:
    setup_style()
    outputs = [
        make_fig_geometry(),
        make_fig_method(),
        make_fig_vqc_circuit(),
        make_fig_main_k8(),
        make_fig_resolution_sweep(),
        make_fig_convergence(),
        make_fig_extended_ablations(),
        make_fig_real_datasets_hardware(),
        make_fig_multi_qubit_scaling(),
    ]
    for p in outputs:
        print(f"Generated {p}", flush=True)


if __name__ == "__main__":
    main()
