"""
bloch_etapa3.py — TCC QML | Etapa 3 | Bloch Sphere Visualization
=================================================================
Gera visualizações da Bloch sphere para os decision scores do VQC origB
comparando FakeMarrakesh (simulado) vs IBM Marrakesh (real).

Baseado em: Nielsen & Chuang (2010), Pérez-Salinas et al. (2020).
θ = arccos(⟨Z₀⟩), φ = 0 (sem fase relativa disponível nos JSONs).

Saídas:
  <out_dir>/
    bloch_all_samples.png     — 2D: 26 estados FakeMrk + IBM real sobrepostos
    bloch_idx6_comparison.png — 2D limpo: vetor fake vs real + threshold
    bloch_per_class.png       — 2D: estados por claasse × backend
    bloch_3d_idx6.png         — QuTiP 3D: dois vetores idx=6 fake vs real
    bloch_3d_all_samples.png  — QuTiP 3D: todos os 26 pontos por classe

Uso:
    python3 stage3_real_hardware/plots/bloch_etapa3.py \
        --json_dir stage3_real_hardware/results/Etapa3 \
        --out_dir stage3_real_hardware/artifacts/bloch
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "bloch"
DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       200,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
})

BK_MARRAKESH = "fake_marrakesh_full_test"
BK_REAL      = "ibm_real"
BK_BRISBANE  = "fake_brisbane_full_test"

COLOR_FAKE    = "#4DAC26"
COLOR_REAL    = "#D6604D"
COLOR_CLS0    = "#2166AC"
COLOR_CLS1    = "#D6604D"
COLOR_CHANGED = "#FF6B35"


# ─────────────────────────────────────────────────────────────────────────────
# Conversão score → Bloch
# ─────────────────────────────────────────────────────────────────────────────

def score_to_xyz(score: float) -> tuple[float, float, float]:
    """⟨Z₀⟩ ∈ [-1,1] → (x, y, z) na Bloch sphere com φ=0."""
    s = float(np.clip(score, -1.0, 1.0))
    theta = np.arccos(s)
    return float(np.sin(theta)), 0.0, s


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅  {path}")


def _suptitle(fig, machine: str) -> None:
    fig.suptitle(
        f"Etapa 3 | VQC origB | Wine fold 0 | Bloch sphere (φ=0) | Máquina: {machine}",
        fontsize=9, color="#777777", y=1.01,
    )


def _get_changed(experiments: dict) -> list[int]:
    rec_f = experiments.get(BK_MARRAKESH, {})
    rec_r = experiments.get(BK_REAL, {})
    return [i for i, (yf, yr) in enumerate(
        zip(rec_f.get("y_pred", []), rec_r.get("y_pred", []))
    ) if yf != yr]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers 2D
# ─────────────────────────────────────────────────────────────────────────────

def _draw_circle_frame(ax):
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color="#cccccc", lw=1.0, zorder=1)
    ax.axhline(0, color="#e0e0e0", lw=0.8, zorder=1)
    ax.axvline(0, color="#e0e0e0", lw=0.8, zorder=1)
    ax.text(0,  1.13, "|0>", ha="center", va="bottom", fontsize=12,
            fontweight="bold", color="#333333")
    ax.text(0, -1.14, "|1>", ha="center", va="top",    fontsize=12,
            fontweight="bold", color="#333333")
    ax.set_xlim(-1.30, 1.40)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect("equal")
    ax.set_xlabel("X  (sin θ)", fontsize=10)
    ax.set_ylabel("Z  =  ⟨Z₀⟩", fontsize=10)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _draw_threshold_2d(ax, thr: float, color="#555555", label=True):
    thr_z = float(np.clip(thr, -1.0, 1.0))
    x_thr = float(np.sqrt(max(0.0, 1 - thr_z**2)))
    ax.hlines(thr_z, -x_thr, x_thr,
              colors=color, linewidths=1.8, linestyles="--", zorder=3, alpha=0.85)
    if label:
        ax.text(x_thr + 0.05, thr_z,
                f"thr = {thr:.4f}",
                fontsize=8, va="center", color=color, style="italic")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — Todos os 26 estados: FakeMrk vs IBM real
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloch_all_samples(experiments: dict, out_dir: Path, machine: str) -> None:
    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f = experiments[BK_MARRAKESH]
    rec_r = experiments[BK_REAL]
    sf    = [float(s) for s in rec_f["decision_scores"]]
    sr    = [float(s) for s in rec_r["decision_scores"]]
    yt    = [int(y) for y in rec_r["y_test"]]
    thr   = float(rec_r.get("threshold_used") or 0)
    changed = set(_get_changed(experiments))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))

    for ax, scores, title, is_real in [
        (axes[0], sf, "FakeMarrakesh (simulado)", False),
        (axes[1], sr, "IBM Marrakesh (real)",     True),
    ]:
        _draw_circle_frame(ax)
        _draw_threshold_2d(ax, thr)

        # Sombreamento regiões pred
        theta_f = np.linspace(0, np.pi, 300)
        xf_fill = np.sin(theta_f)
        zf_fill = np.cos(theta_f)
        thr_z   = float(np.clip(thr, -1.0, 1.0))
        ax.fill_between(xf_fill, np.maximum(zf_fill, thr_z), 1.0,
                        color=COLOR_CLS0, alpha=0.05, zorder=0)
        ax.fill_between(xf_fill, -1.0, np.minimum(zf_fill, thr_z),
                        color=COLOR_CLS1, alpha=0.05, zorder=0)
        ax.text(0.08,  0.55, "pred = 0", fontsize=8,
                color=COLOR_CLS0, alpha=0.6, style="italic")
        ax.text(0.08, -0.55, "pred = 1", fontsize=8,
                color=COLOR_CLS1, alpha=0.6, style="italic")

        for i, (score, y) in enumerate(zip(scores, yt)):
            x, _, z = score_to_xyz(score)
            is_ch   = is_real and i in changed
            col     = COLOR_CHANGED if is_ch else (COLOR_CLS0 if y == 0 else COLOR_CLS1)
            mk      = "*" if is_ch else ("o" if y == 0 else "^")
            sz      = 200 if is_ch else 55
            ax.scatter(x, z, color=col, marker=mk, s=sz,
                       zorder=5 if is_ch else 4, alpha=0.85,
                       edgecolors="black" if is_ch else "#555555",
                       linewidths=1.5 if is_ch else 0.5)
            if is_ch:
                ax.annotate(f"idx={i}", (x, z),
                            xytext=(8, 8), textcoords="offset points",
                            fontsize=8, color=COLOR_CHANGED, fontweight="bold")

        ax.set_title(title, fontweight="bold")

    # Legenda
    handles = [
        mpatches.Patch(color=COLOR_CLS0, alpha=0.8, label="Classe 0 (○)"),
        mpatches.Patch(color=COLOR_CLS1, alpha=0.8, label="Classe 1 (△)"),
        plt.scatter([], [], color=COLOR_CHANGED, marker="*", s=100,
                    label="Predição alterada"),
        plt.Line2D([0], [0], color="#555555", lw=1.8, ls="--", label="Threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.03))

    fig.suptitle(
        "Bloch Sphere — Decision Scores ⟨Z₀⟩ | 26 amostras\n"
        "(plano XZ, φ=0 | topo=|0>, base=|1>)",
        fontsize=12, fontweight="bold", y=1.03,
    )
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, out_dir / "bloch_all_samples.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — idx=6 2D limpo
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloch_idx6_comparison(experiments: dict, out_dir: Path, machine: str) -> None:
    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f = experiments[BK_MARRAKESH]
    rec_r = experiments[BK_REAL]
    changed = _get_changed(experiments)
    if not changed:
        print("  [WARN] bloch_idx6: nenhuma predição alterada.")
        return
    idx = changed[0]

    sf  = float(rec_f["decision_scores"][idx])
    sr  = float(rec_r["decision_scores"][idx])
    yt  = int(rec_r["y_test"][idx])
    pf  = int(rec_f["y_pred"][idx])
    pr  = int(rec_r["y_pred"][idx])
    thr = float(rec_r.get("threshold_used") or 0)

    xf, _, zf = score_to_xyz(sf)
    xr, _, zr = score_to_xyz(sr)

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _draw_circle_frame(ax)

    # Sombreamento regiões
    theta_fill = np.linspace(0, np.pi, 300)
    xfill = np.sin(theta_fill)
    zfill = np.cos(theta_fill)
    thr_z = float(np.clip(thr, -1.0, 1.0))
    ax.fill_between(xfill, np.maximum(zfill, thr_z), 1.0,
                    color=COLOR_CLS0, alpha=0.07, zorder=0)
    ax.fill_between(xfill, -1.0, np.minimum(zfill, thr_z),
                    color=COLOR_CLS1, alpha=0.07, zorder=0)
    ax.text(0.08, 0.6, "pred = 0", fontsize=9, color=COLOR_CLS0,
            alpha=0.65, style="italic")
    ax.text(0.08, -0.6, "pred = 1", fontsize=9, color=COLOR_CLS1,
            alpha=0.65, style="italic")

    # Threshold
    _draw_threshold_2d(ax, thr, label=False)
    ax.text(-1.25, thr_z, f"threshold = {thr:.4f}",
            fontsize=8, va="center", color="#555555", style="italic",
            ha="left")

    # Vetor FakeMarrakesh
    ax.annotate("", xy=(xf, zf), xytext=(0, 0),
                arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.13",
                            "color": COLOR_FAKE, "lw": 2.8}, zorder=5)
    ax.scatter(xf, zf, color=COLOR_FAKE, s=100, zorder=6,
               edgecolors="black", linewidths=1.2)
    # Label offset: acima do ponto
    ax.annotate(
        f"FakeMarrakesh\n⟨Z₀⟩ = {sf:.4f}  |  pred = {pf} ✓",
        xy=(xf, zf), xytext=(-0.35, zf - 0.22),
        fontsize=9, color=COLOR_FAKE, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": COLOR_FAKE,
                    "lw": 0.8, "alpha": 0.6},
    )

    # Vetor IBM real
    ax.annotate("", xy=(xr, zr), xytext=(0, 0),
                arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.13",
                            "color": COLOR_REAL, "lw": 2.8}, zorder=5)
    ax.scatter(xr, zr, color=COLOR_REAL, s=130, zorder=6,
               edgecolors="black", linewidths=1.5, marker="*")
    # Label offset: abaixo do ponto
    ax.annotate(
        f"IBM Marrakesh (real)\n⟨Z₀⟩ = {sr:.4f}  |  pred = {pr} ✗ FP",
        xy=(xr, zr), xytext=(-0.35, zr + 0.18),
        fontsize=9, color=COLOR_REAL, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": COLOR_REAL,
                    "lw": 0.8, "alpha": 0.6},
    )

    # Arco de shift lateral (fora do círculo)
    delta = sr - sf
    mid_x = (xf + xr) / 2 + 0.18
    mid_z = (zf + zr) / 2
    ax.annotate(
        "", xy=(xr, zr + 0.01), xytext=(xf, zf - 0.01),
        arrowprops={
            "arrowstyle": "->,head_width=0.16,head_length=0.10",
            "color": COLOR_CHANGED, "lw": 1.6,
            "connectionstyle": "arc3,rad=-0.45",
        }, zorder=7,
    )
    ax.text(mid_x, mid_z,
            f"Δ⟨Z₀⟩ = {delta:+.4f}",
            fontsize=9, color=COLOR_CHANGED, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": COLOR_CHANGED, "alpha": 0.9})

    # Inset compacto — canto inferior esquerdo
    info = (
        f"idx={idx}  |  y_true = Classe {yt}\n"
        f"score_fake = {sf:.4f}  →  pred = {pf} (✓)\n"
        f"score_real = {sr:.4f}  →  pred = {pr} (✗ FP)\n"
        f"threshold  = {thr:.4f}\n"
        f"Δ = {delta:+.4f}  ≈ 2.4 × Δ médio absoluto"
    )
    ax.text(-1.27, -0.92, info, fontsize=8, family="monospace",
            color="#333333", va="bottom",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fafafa",
                  "edgecolor": "#cccccc", "alpha": 0.92})

    ax.set_title(
        f"Bloch Sphere — idx={idx}: Shift pelo Ruído Real\n"
        f"FakeMarrakesh → IBM Marrakesh  |  y_true = Classe {yt}",
        fontweight="bold", fontsize=12,
    )

    handles = [
        plt.Line2D([0], [0], color=COLOR_FAKE,    lw=2.5, label="FakeMarrakesh"),
        plt.Line2D([0], [0], color=COLOR_REAL,    lw=2.5, label="IBM Marrakesh (real)"),
        plt.Line2D([0], [0], color=COLOR_CHANGED, lw=1.6,
                   ls="--", label=f"Shift Δ⟨Z₀⟩ = {delta:+.4f}"),
        plt.Line2D([0], [0], color="#555555",     lw=1.6,
                   ls="--", label=f"Threshold = {thr:.4f}"),
    ]
    ax.legend(handles=handles, fontsize=9, loc="upper left",
              framealpha=0.9, edgecolor="#cccccc")

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, out_dir / "bloch_idx6_comparison.png")

def plot_bloch_idx6_comparison_tcc(experiments: dict, out_dir: Path) -> None:
    """Versão limpa para o TCC — sem título nem suptitle."""
    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f = experiments[BK_MARRAKESH]
    rec_r = experiments[BK_REAL]
    changed = _get_changed(experiments)
    if not changed:
        return
    idx = changed[0]

    sf  = float(rec_f["decision_scores"][idx])
    sr  = float(rec_r["decision_scores"][idx])
    yt  = int(rec_r["y_test"][idx])
    pf  = int(rec_f["y_pred"][idx])
    pr  = int(rec_r["y_pred"][idx])
    thr = float(rec_r.get("threshold_used") or 0)

    xf, _, zf = score_to_xyz(sf)
    xr, _, zr = score_to_xyz(sr)
    delta = sr - sf

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _draw_circle_frame(ax)

    # --- todo o corpo interno igual ao original ---
    theta_fill = np.linspace(0, np.pi, 300)
    xfill = np.sin(theta_fill)
    zfill = np.cos(theta_fill)
    thr_z = float(np.clip(thr, -1.0, 1.0))
    ax.fill_between(xfill, np.maximum(zfill, thr_z), 1.0,
                    color=COLOR_CLS0, alpha=0.07, zorder=0)
    ax.fill_between(xfill, -1.0, np.minimum(zfill, thr_z),
                    color=COLOR_CLS1, alpha=0.07, zorder=0)
    ax.text(0.08, 0.6,  "pred = 0", fontsize=9, color=COLOR_CLS0, alpha=0.65, style="italic")
    ax.text(0.08, -0.6, "pred = 1", fontsize=9, color=COLOR_CLS1, alpha=0.65, style="italic")

    _draw_threshold_2d(ax, thr, label=False)
    ax.text(-1.25, thr_z, f"threshold = {thr:.4f}",
            fontsize=8, va="center", color="#555555", style="italic", ha="left")

    ax.annotate("", xy=(xf, zf), xytext=(0, 0),
                arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.13",
                            "color": COLOR_FAKE, "lw": 2.8}, zorder=5)
    ax.scatter(xf, zf, color=COLOR_FAKE, s=100, zorder=6,
               edgecolors="black", linewidths=1.2)
    ax.annotate(
        f"FakeMarrakesh\n⟨Z₀⟩ = {sf:.4f}  |  pred = {pf} ✓",
        xy=(xf, zf), xytext=(-0.35, zf - 0.22),
        fontsize=9, color=COLOR_FAKE, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": COLOR_FAKE, "lw": 0.8, "alpha": 0.6},
    )

    ax.annotate("", xy=(xr, zr), xytext=(0, 0),
                arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.13",
                            "color": COLOR_REAL, "lw": 2.8}, zorder=5)
    ax.scatter(xr, zr, color=COLOR_REAL, s=130, zorder=6,
               edgecolors="black", linewidths=1.5, marker="*")
    ax.annotate(
        f"IBM Marrakesh (real)\n⟨Z₀⟩ = {sr:.4f}  |  pred = {pr} ✗ FP",
        xy=(xr, zr), xytext=(-0.35, zr + 0.18),
        fontsize=9, color=COLOR_REAL, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": COLOR_REAL, "lw": 0.8, "alpha": 0.6},
    )

    mid_x = (xf + xr) / 2 + 0.18
    mid_z = (zf + zr) / 2
    ax.annotate(
        "", xy=(xr, zr + 0.01), xytext=(xf, zf - 0.01),
        arrowprops={
            "arrowstyle": "->,head_width=0.16,head_length=0.10",
            "color": COLOR_CHANGED, "lw": 1.6,
            "connectionstyle": "arc3,rad=-0.45",
        }, zorder=7,
    )
    ax.text(mid_x, mid_z,
            f"Δ⟨Z₀⟩ = {delta:+.4f}",
            fontsize=9, color=COLOR_CHANGED, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": COLOR_CHANGED, "alpha": 0.9})

    handles = [
        plt.Line2D([0], [0], color=COLOR_FAKE,    lw=2.5, label="FakeMarrakesh"),
        plt.Line2D([0], [0], color=COLOR_REAL,    lw=2.5, label="IBM Marrakesh (real)"),
        plt.Line2D([0], [0], color=COLOR_CHANGED, lw=1.6,
                   ls="--", label=f"Shift Δ⟨Z₀⟩ = {delta:+.4f}"),
        plt.Line2D([0], [0], color="#555555",     lw=1.6,
                   ls="--", label=f"Threshold = {thr:.4f}"),
    ]
    ax.legend(handles=handles, fontsize=9, loc="upper left",
              framealpha=0.9, edgecolor="#cccccc")

    fig.tight_layout()
    _save(fig, out_dir / "bloch_idx6_comparison_tcc.png")

# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — Por classe 2D
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloch_per_class(experiments: dict, out_dir: Path, machine: str) -> None:
    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f = experiments[BK_MARRAKESH]
    rec_r = experiments[BK_REAL]
    sf    = [float(s) for s in rec_f["decision_scores"]]
    sr    = [float(s) for s in rec_r["decision_scores"]]
    yt    = [int(y) for y in rec_r["y_test"]]
    thr_f = float(rec_f.get("threshold_used") or 0)
    thr_r = float(rec_r.get("threshold_used") or 0)
    changed = set(_get_changed(experiments))

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    color_map = {0: COLOR_CLS0, 1: COLOR_CLS1}

    for col_cls, cls in enumerate([0, 1]):
        idx_cls = [i for i, y in enumerate(yt) if y == cls]
        col     = color_map[cls]
        mk      = "o" if cls == 0 else "^"

        for row, (scores, thr, title, is_real) in enumerate([
            (sf, thr_f, f"FakeMarrakesh | Classe {cls}  (n={len(idx_cls)})", False),
            (sr, thr_r, f"IBM Marrakesh (real) | Classe {cls}  (n={len(idx_cls)})", True),
        ]):
            ax = axes[row][col_cls]
            _draw_circle_frame(ax)
            _draw_threshold_2d(ax, thr)

            vals = [scores[i] for i in idx_cls]
            for i_local, i_global in enumerate(idx_cls):
                x, _, z = score_to_xyz(scores[i_global])
                is_ch   = is_real and i_global in changed
                c       = COLOR_CHANGED if is_ch else col
                m       = "*" if is_ch else mk
                sz      = 180 if is_ch else 60
                ax.scatter(x, z, color=c, marker=m, s=sz,
                           zorder=5 if is_ch else 4, alpha=0.85,
                           edgecolors="black" if is_ch else "#555555",
                           linewidths=1.5 if is_ch else 0.5)
                if is_ch:
                    ax.annotate(f"idx={i_global}", (x, z),
                                xytext=(6, 6), textcoords="offset points",
                                fontsize=8, color=COLOR_CHANGED, fontweight="bold")

            ax.text(-1.22, 1.05,
                    f"μ = {np.mean(vals):.4f}  |  σ = {np.std(vals):.4f}",
                    fontsize=8, color="#444444",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f4f4f4",
                          "edgecolor": "#cccccc", "alpha": 0.9})
            ax.set_title(title, fontweight="bold")

    handles = [
        mpatches.Patch(color=COLOR_CLS0, alpha=0.8, label="Classe 0 (○)"),
        mpatches.Patch(color=COLOR_CLS1, alpha=0.8, label="Classe 1 (△)"),
        plt.scatter([], [], color=COLOR_CHANGED, marker="*", s=100,
                    label="Predição alterada"),
        plt.Line2D([0], [0], color="#555555", lw=1.6, ls="--", label="Threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Bloch Sphere por Classe — FakeMarrakesh vs IBM Marrakesh Real\n"
        "(dispersão intra-classe: μ e σ do ⟨Z₀⟩ | φ=0)",
        fontsize=12, fontweight="bold", y=1.02,
    )
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, out_dir / "bloch_per_class.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — QuTiP 3D: idx=6 fake vs real
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloch_3d_idx6(experiments: dict, out_dir: Path, machine: str) -> None:
    try:
        import qutip
    except ImportError:
        print("  [WARN] qutip não instalado — bloch_3d_idx6 ignorado.")
        return

    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f   = experiments[BK_MARRAKESH]
    rec_r   = experiments[BK_REAL]
    changed = _get_changed(experiments)
    if not changed:
        return
    idx = changed[0]

    sf  = float(rec_f["decision_scores"][idx])
    sr  = float(rec_r["decision_scores"][idx])
    yt  = int(rec_r["y_test"][idx])
    pf  = int(rec_f["y_pred"][idx])
    pr  = int(rec_r["y_pred"][idx])
    thr = float(rec_r.get("threshold_used") or 0)
    delta = sr - sf

    xf, _, zf = score_to_xyz(sf)
    xr, _, zr = score_to_xyz(sr)

    path = out_dir / "bloch_3d_idx6.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    # ── QuTiP Bloch — configuração ───────────────────────────────────────────
    b = qutip.Bloch(figsize=[8, 7])
    b.bgcolor      = "white"
    b.frame_alpha  = 0.10
    b.frame_color  = "#bbbbbb"
    b.sphere_alpha = 0.04
    b.sphere_color = "#f8f8f8"
    b.xlabel       = ["|+>", ""]
    b.ylabel       = ["", ""]
    b.zlabel       = ["|0>", "|1>"]

    # Vetores: [fake, real]
    b.vector_color = [COLOR_FAKE, COLOR_REAL]
    b.vector_width  = 5
    b.vector_alpha  = [1.0, 1.0]
    b.add_vectors([[xf, 0.0, zf],
                   [xr, 0.0, zr]])

    # Threshold ring — linha contínua visível
    thr_z    = float(np.clip(thr, -1.0, 1.0))
    r_ring   = float(np.sqrt(max(0.0, 1 - thr_z**2)))
    phi_ring = np.linspace(0, 2 * np.pi, 120)
    ring_x   = (r_ring * np.cos(phi_ring)).tolist()
    ring_y   = (r_ring * np.sin(phi_ring)).tolist()
    ring_z   = [thr_z] * 120

    b.point_color  = ["#555555"]
    b.point_marker = ["o"]
    b.point_size   = [6]
    b.add_points([ring_x, ring_y, ring_z])

    # Câmera: azimute 30° eleva a vista para mostrar diferença z entre vetores
    b.view = [30, 20]

    b.render()
    ax3d = b.axes

    # Remover title do QuTiP (evita sobreposição) — só usamos fig.text
    ax3d.set_title("")

    # Legenda posicionada abaixo da esfera via fig.text
    from matplotlib.lines import Line2D
    leg_handles = [
        Line2D([0], [0], color=COLOR_FAKE,  lw=3,
               label=f"FakeMarrakesh  ⟨Z₀⟩={sf:.4f}  pred={pf} ✓"),
        Line2D([0], [0], color=COLOR_REAL,  lw=3,
               label=f"IBM Real        ⟨Z₀⟩={sr:.4f}  pred={pr} ✗ FP"),
        Line2D([0], [0], color="#555555",   lw=1.5, ls="--",
               label=f"Threshold ring  z={thr:.4f}"),
    ]
    ax3d.legend(handles=leg_handles, fontsize=9,
                loc="lower center", bbox_to_anchor=(0.5, -0.18),
                framealpha=0.9, edgecolor="#cccccc", ncol=1)

    # Título principal — acima da esfera sem colidir
    b.fig.text(0.5, 0.93,
               f"Bloch Sphere 3D — Shift pelo Ruído Real  (idx={idx})",
               ha="center", fontsize=12, fontweight="bold", color="#222222")
    b.fig.text(0.5, 0.88,
               f"Δ⟨Z₀⟩ = {delta:+.4f}  →  cruzou threshold = {thr:.4f}  "
               f"(y_true = Classe {yt})",
               ha="center", fontsize=10, color="#444444")
    b.fig.text(0.5, 0.01,
               f"Etapa 3 | VQC origB | Wine fold 0 | φ=0 | Máquina: {machine}",
               ha="center", fontsize=8, color="#888888")

    b.fig.subplots_adjust(top=0.83, bottom=0.18)
    b.fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(b.fig)
    print(f"  ✅  {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 — QuTiP 3D: todos os 26 pontos por classe
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloch_3d_all_samples(experiments: dict, out_dir: Path, machine: str) -> None:
    try:
        import qutip
    except ImportError:
        print("  [WARN] qutip não instalado — bloch_3d_all_samples ignorado.")
        return

    if BK_MARRAKESH not in experiments or BK_REAL not in experiments:
        return

    rec_f   = experiments[BK_MARRAKESH]
    rec_r   = experiments[BK_REAL]
    sf_all  = [float(s) for s in rec_f["decision_scores"]]
    sr_all  = [float(s) for s in rec_r["decision_scores"]]
    yt_all  = [int(y) for y in rec_r["y_test"]]
    thr     = float(rec_r.get("threshold_used") or 0)
    changed = set(_get_changed(experiments))
    n       = len(sf_all)

    thr_z  = float(np.clip(thr, -1.0, 1.0))
    r_ring = float(np.sqrt(max(0.0, 1 - thr_z**2)))
    phi_r  = np.linspace(0, 2 * np.pi, 120)
    ring_x = (r_ring * np.cos(phi_r)).tolist()
    ring_y = (r_ring * np.sin(phi_r)).tolist()
    ring_z = [thr_z] * 120

    path = out_dir / "bloch_3d_all_samples.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    def _pack(pts: list) -> list | None:
        """Converte lista de [x,y,z] em [xs, ys, zs] para add_points."""
        if not pts:
            return None
        arr = np.array(pts)        # (N, 3)
        return [arr[:, 0].tolist(), arr[:, 1].tolist(), arr[:, 2].tolist()]

    def _make_bloch(scores: list[float], is_real: bool) -> qutip.Bloch:
        # ── Separar pontos por grupo ────────────────────────────────────────
        pts_cls0, pts_cls1, pts_ch = [], [], []

        for i, (score, y) in enumerate(zip(scores, yt_all)):
            x_b, _, z_b = score_to_xyz(score)
            phi = i * 2 * np.pi / n
            x3  = x_b * np.cos(phi)
            y3  = x_b * np.sin(phi)
            if is_real and i in changed:
                pts_ch.append([x3, y3, z_b])
            elif y == 0:
                pts_cls0.append([x3, y3, z_b])
            else:
                pts_cls1.append([x3, y3, z_b])

        p_cls0 = _pack(pts_cls0)
        p_cls1 = _pack(pts_cls1)
        p_ch   = _pack(pts_ch)

        # ── Bloch: marker/size alinhados à ordem de add_points ─────────────
        # Ordem: ring → cls0 → cls1 → changed
        markers = ["o"]
        sizes   = [5]
        if p_cls0: markers.append("o"); sizes.append(30)
        if p_cls1: markers.append("^"); sizes.append(30)
        if p_ch:   markers.append("*"); sizes.append(120)

        b = qutip.Bloch(figsize=[7, 7])
        b.bgcolor      = "white"
        b.frame_alpha  = 0.10
        b.frame_color  = "#bbbbbb"
        b.sphere_alpha = 0.04
        b.sphere_color = "#f8f8f8"
        b.xlabel = ["|+>", ""]
        b.ylabel = ["", ""]
        b.zlabel = ["|0>", "|1>"]
        b.view   = [30, 20]
        b.point_marker = markers   # alinhado com a ordem de add_points abaixo
        b.point_size   = sizes

        # CRÍTICO: cor passada via colors= (string única por lote)
        # Nunca usar lista com len>1 em colors= pois QuTiP faz color[i] for i in indperm
        b.add_points([ring_x, ring_y, ring_z], meth='s', colors="#888888")
        if p_cls0:
            b.add_points(p_cls0, meth='s', colors=COLOR_CLS0)
        if p_cls1:
            b.add_points(p_cls1, meth='s', colors=COLOR_CLS1)
        if p_ch:
            b.add_points(p_ch,   meth='s', colors=COLOR_CHANGED)

        b.render()
        b.axes.set_title("")
        return b

    b_fake = _make_bloch(sf_all, is_real=False)
    b_real = _make_bloch(sr_all, is_real=True)

    import io
    from PIL import Image as PILImage

    def _fig_to_img(fig) -> PILImage.Image:
        buf = io.BytesIO()
        fig.savefig(buf, dpi=180, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        return PILImage.open(buf).copy()

    img_fake = _fig_to_img(b_fake.fig)
    img_real = _fig_to_img(b_real.fig)
    plt.close(b_fake.fig)
    plt.close(b_real.fig)

    w = img_fake.width + img_real.width
    h = max(img_fake.height, img_real.height)
    combined = PILImage.new("RGB", (w, h), (255, 255, 255))
    combined.paste(img_fake, (0, 0))
    combined.paste(img_real, (img_fake.width, 0))

    fig_final, ax_img = plt.subplots(figsize=(16, 8))
    ax_img.imshow(np.array(combined))
    ax_img.axis("off")

    ax_img.text(0.25, 1.05, "FakeMarrakesh (simulado)",
                ha="center", fontsize=12, fontweight="bold",
                transform=ax_img.transAxes)
    ax_img.text(0.75, 1.05, "IBM Marrakesh (real)",
                ha="center", fontsize=12, fontweight="bold",
                transform=ax_img.transAxes)

    fig_final.suptitle(
        "Bloch Sphere 3D — Decision Scores ⟨Z₀⟩ | 26 amostras\n"
        "(φ distribuído por índice para separação visual | φ=0 fisicamente"
        f" | threshold ring em z={thr:.4f})",
        fontsize=11, fontweight="bold", y=1.06,
    )

    from matplotlib.lines import Line2D
    leg = [
        mpatches.Patch(color=COLOR_CLS0,    alpha=0.9, label="Classe 0"),
        mpatches.Patch(color=COLOR_CLS1,    alpha=0.9, label="Classe 1"),
        mpatches.Patch(color=COLOR_CHANGED, alpha=0.9, label="Predição alterada (idx=6)"),
        Line2D([0], [0], color="#888888", lw=1.5, ls="--",
               label=f"Threshold ring  z={thr:.4f}"),
    ]
    fig_final.legend(handles=leg, loc="lower center", ncol=4,
                     fontsize=9, bbox_to_anchor=(0.5, -0.04))

    fig_final.text(0.5, -0.06,
                   f"Etapa 3 | VQC origB | Wine fold 0 | Máquina: {machine}",
                   ha="center", fontsize=8, color="#888888")

    fig_final.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig_final)
    print(f"  ✅  {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json_dir", required=True)
    p.add_argument(
        "--out_dir",
        default=str(DEFAULT_OUT_DIR),
        help="Diretório de saída (padrão: artifacts/bloch)",
    )
    p.add_argument("--machine",  default=None)
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    json_dir = Path(args.json_dir).expanduser().resolve()
    out_dir  = Path(args.out_dir).expanduser().resolve()

    print(f"📂 JSON dir : {json_dir}")
    print(f"📊 Output   : {out_dir}\n")

    try:
        sys.path.insert(0, str(ROOT_DIR / "analysis"))
        from loader import load_all
    except ImportError:
        sys.exit("[ERRO] loader.py não encontrado em stage3_real_hardware/analysis.")

    experiments = load_all(str(json_dir))
    if not experiments:
        sys.exit("[ERRO] Nenhum experimento carregado.")

    machine = args.machine
    if not machine:
        for bk, rec in experiments.items():
            m = str(rec.get("machine", "")).strip()
            if m and m != "classical":
                machine = m
                break
        machine = machine or "ibm_marrakesh"

    print(f"  Máquina  : {machine}")
    print(f"  Backends : {sorted(experiments.keys())}\n")

    print("── Plot 1 — Todos os 26 estados (2D) ───────────────────────────────")
    plot_bloch_all_samples(experiments, out_dir, machine)

    print("── Plot 2 — idx=6 limpo (2D) ───────────────────────────────────────")
    plot_bloch_idx6_comparison(experiments, out_dir, machine)
    plot_bloch_idx6_comparison_tcc(experiments, out_dir)

    print("── Plot 3 — Por classe (2D) ─────────────────────────────────────────")
    plot_bloch_per_class(experiments, out_dir, machine)

    print("── Plot 4 — QuTiP 3D idx=6 ─────────────────────────────────────────")
    plot_bloch_3d_idx6(experiments, out_dir, machine)

    print("── Plot 5 — QuTiP 3D todos os 26 ──────────────────────────────────")
    plot_bloch_3d_all_samples(experiments, out_dir, machine)

    total = list(out_dir.rglob("*.png"))
    print(f"\n🎉 Bloch plots salvos em: {out_dir}")
    print(f"   {len(total)} figuras geradas.")


if __name__ == "__main__":
    main()
