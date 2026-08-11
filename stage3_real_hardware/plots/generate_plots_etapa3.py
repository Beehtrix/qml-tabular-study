"""
generate_plots_etapa3.py — TCC QML | Etapa 3
=============================================
Lê os JSONs da Etapa 3 via loader.load_all() e gera todos os plots
de comparação FakeBrisbane × FakeMarrakesh × IBM Marrakesh real.

Estrutura de saída:
  <out_dir>/
    performance/
      metrics_barplot_{machine}.png     — AUC / acc / F1 por backend (barras agrupadas)
      train_metrics_{machine}.png       — acc/AUC de treino (só simulados)
      delta_metrics_{machine}.png       — Δacc e ΔAUC (real − FakeMarrakesh)
    scores/
      score_distribution_{machine}.png  — violin + strip dos decision scores por backend
      score_shift_{machine}.png         — scatter ponto a ponto: score_fake vs score_real
      misclassified_{machine}.png       — destaque da(s) amostra(s) com predição alterada
    noise/
      t1t2_profile_{machine}.png        — T1/T2 por qubit (FakeBrisbane e FakeMarrakesh)
      t2t1_ratio_{machine}.png          — razão T2/T1 por qubit e backend
    confusion/
      confusion_{backend}_{machine}.png — matriz de confusão por backend
    cost/
      cost_comparison_{machine}.png     — custo simulados (E_real, Q_inf) + nota IBM real
    synthesis/
      proxy_summary_{machine}.png       — painel síntese: delta scores + concordância

Uso:
    python3 stage3_real_hardware/plots/generate_plots_etapa3.py \
        --json_dir stage3_real_hardware/results/Etapa3 \
        --out_dir stage3_real_hardware/artifacts

    Opções:
      --json_dir  DIR   Diretório com os JSONs (obrigatório)
      --out_dir   DIR   Raiz de saída (padrão: ./artifacts)
      --machine   STR   Nome da máquina para label (padrão: inferido do JSON)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts"
DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Estilo global acadêmico (idêntico ao da Etapa 2)
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.labelsize":     11,
    "axes.titleweight":   "bold",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "legend.fontsize":    10,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#cccccc",
    "figure.dpi":         150,
    "savefig.dpi":        200,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  "white",
    "axes.grid":          True,
    "grid.alpha":         0.25,
    "grid.linestyle":     "--",
})

# ─────────────────────────────────────────────────────────────────────────────
# Paleta semântica — coerente com Etapa 2 onde possível
# ─────────────────────────────────────────────────────────────────────────────

BK_BRISBANE  = "fake_brisbane_full_test"
BK_MARRAKESH = "fake_marrakesh_full_test"
BK_REAL      = "ibm_real"

BACKEND_ORDER  = [BK_BRISBANE, BK_MARRAKESH, BK_REAL]

BACKEND_COLORS = {
    BK_BRISBANE:  "#2166AC",   # azul escuro  (mesmo de VQC_origb na Etapa 2)
    BK_MARRAKESH: "#4DAC26",   # verde
    BK_REAL:      "#D6604D",   # vermelho/laranja (hardware real — destaque)
}

BACKEND_LABELS_SHORT = {
    BK_BRISBANE:  "FakeBrisbane",
    BK_MARRAKESH: "FakeMarrakesh",
    BK_REAL:      "IBM Real",
}

BACKEND_HATCHES = {
    BK_BRISBANE:  "",
    BK_MARRAKESH: "///",
    BK_REAL:      "xxx",
}

QUBIT_COLORS = {
    "q0": "#D6604D",
    "q1": "#2166AC",
    "q2": "#4DAC26",
    "q3": "#9467BD",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅  {path}")


def _suptitle(fig: plt.Figure, machine: str, extra: str = "") -> None:
    label = f"Etapa 3 | VQC origB | Wine fold 0 | Máquina: {machine}"
    if extra:
        label += f" | {extra}"
    fig.suptitle(label, fontsize=9, color="#777777", y=1.01)


def _present_backends(experiments: dict) -> list[str]:
    """Retorna backends presentes, na ordem canônica."""
    return [b for b in BACKEND_ORDER if b in experiments]


def _label(bk: str) -> str:
    return BACKEND_LABELS_SHORT.get(bk, bk)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 1 — PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

def plot_performance(experiments: dict, out_dir: Path, machine: str) -> None:
    perf_dir = out_dir / "performance"
    _metrics_barplot(experiments, perf_dir / f"metrics_barplot_{machine}.png", machine)
    _metrics_barplot_tcc(experiments, perf_dir / f"metrics_barplot_{machine}_tcc.png")
    _train_metrics(experiments,   perf_dir / f"train_metrics_{machine}.png",   machine)
    _delta_metrics(experiments,   perf_dir / f"delta_metrics_{machine}.png",   machine)


def _metrics_barplot(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot agrupado: AUC / Acurácia / F1 por backend.
    Três grupos de barras, um por métrica.
    IBM real destacado com borda preta mais espessa.
    """
    backends = _present_backends(experiments)
    metrics  = [
        ("auc",      "AUC"),
        ("accuracy", "Acurácia"),
        ("f1",       "F1"),
    ]
    n_metrics  = len(metrics)
    n_backends = len(backends)
    width      = 0.65 / n_backends
    x_base     = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, bk in enumerate(backends):
        rec    = experiments[bk]
        values = [float(rec.get(m, 0) or 0) for m, _ in metrics]
        offset = (i - n_backends / 2 + 0.5) * width
        is_real = rec.get("is_real", False)

        bars = ax.bar(
            x_base + offset, values,
            width=width * 0.90,
            color=BACKEND_COLORS[bk],
            hatch=BACKEND_HATCHES[bk],
            alpha=0.85,
            zorder=3,
            label=_label(bk),
            edgecolor="black" if is_real else BACKEND_COLORS[bk],
            linewidth=1.8 if is_real else 0.5,
        )
        # Anotar valor acima de cada barra
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=8,
                fontweight="bold" if is_real else "normal",
                color="#222222",
            )

    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0,
               alpha=0.6, label="Ref. = 0.95")
    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Valor")
    ax.set_ylim(0.88, 1.015)
    ax.set_title("Métricas de Performance por Backend\n"
                 "(IBM Real destacado com borda preta)",
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)

def _metrics_barplot_tcc(experiments: dict, path: Path) -> None:
    """Versão limpa para o TCC — sem título nem suptitle."""
    backends = _present_backends(experiments)
    metrics  = [
        ("auc",      "AUC"),
        ("accuracy", "Acurácia"),
        ("f1",       "F1"),
    ]
    n_metrics  = len(metrics)
    n_backends = len(backends)
    width      = 0.65 / n_backends
    x_base     = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, bk in enumerate(backends):
        rec    = experiments[bk]
        values = [float(rec.get(m, 0) or 0) for m, _ in metrics]
        offset = (i - n_backends / 2 + 0.5) * width
        is_real = rec.get("is_real", False)
        bars = ax.bar(
            x_base + offset, values,
            width=width * 0.90,
            color=BACKEND_COLORS[bk],
            hatch=BACKEND_HATCHES[bk],
            alpha=0.85,
            zorder=3,
            label=_label(bk),
            edgecolor="black" if is_real else BACKEND_COLORS[bk],
            linewidth=1.8 if is_real else 0.5,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=8,
                fontweight="bold" if is_real else "normal",
                color="#222222",
            )

    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0,
               alpha=0.6, label="Ref. = 0.95")
    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Valor")
    ax.set_ylim(0.88, 1.015)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    _save(fig, path)

def _train_metrics(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot das métricas de TREINO — apenas backends simulados.
    Evidencia que o modelo foi treinado sob ruído simulado, não real.
    """
    sim_backends = [b for b in _present_backends(experiments)
                    if not experiments[b].get("is_real", False)]
    if not sim_backends:
        return

    metrics = [("train_accuracy", "Train Acc"), ("train_auc", "Train AUC")]
    n_metrics  = len(metrics)
    n_backends = len(sim_backends)
    width      = 0.55 / n_backends
    x_base     = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for i, bk in enumerate(sim_backends):
        rec    = experiments[bk]
        values = [float(rec.get(m) or 0) for m, _ in metrics]
        offset = (i - n_backends / 2 + 0.5) * width

        bars = ax.bar(
            x_base + offset, values,
            width=width * 0.90,
            color=BACKEND_COLORS[bk],
            hatch=BACKEND_HATCHES[bk],
            alpha=0.85, zorder=3,
            label=_label(bk),
            edgecolor=BACKEND_COLORS[bk],
            linewidth=0.5,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=9,
                color="#222222",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Valor")
    ax.set_ylim(0.85, 1.01)
    ax.set_title("Métricas de Treino — Backends Simulados\n"
                 "(IBM real não treinou — inferência com pesos do FakeMarrakesh)",
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _delta_metrics(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot de deltas entre pares de backends.
    Mostra Δacc e ΔAUC para (real−FakeMarrakesh), (real−FakeBrisbane),
    (FakeMarrakesh−FakeBrisbane).
    Barras centradas em 0; cor vermelha se negativa.
    """
    pair_defs = [
        (BK_REAL,      BK_MARRAKESH, "real − FakeMrk"),
        (BK_REAL,      BK_BRISBANE,  "real − FakeBrs"),
        (BK_MARRAKESH, BK_BRISBANE,  "FakeMrk − FakeBrs"),
    ]

    metrics   = ["accuracy", "auc", "f1"]
    met_lbls  = ["Δacc", "ΔAUC", "ΔF1"]
    n_metrics = len(metrics)
    n_pairs   = sum(1 for a, b, _ in pair_defs
                    if a in experiments and b in experiments)
    if n_pairs == 0:
        return

    width   = 0.65 / n_pairs
    x_base  = np.arange(n_metrics)

    pair_colors = {
        "real − FakeMrk":      "#D6604D",
        "real − FakeBrs":      "#9467BD",
        "FakeMrk − FakeBrs":   "#4DAC26",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    i_pair = 0
    handles = []

    for bk_a, bk_b, pair_label in pair_defs:
        if bk_a not in experiments or bk_b not in experiments:
            continue
        rec_a  = experiments[bk_a]
        rec_b  = experiments[bk_b]
        deltas = [
            float(rec_a.get(m) or 0) - float(rec_b.get(m) or 0)
            for m in metrics
        ]
        offset = (i_pair - n_pairs / 2 + 0.5) * width
        color  = pair_colors[pair_label]

        bars = ax.bar(
            x_base + offset, deltas,
            width=width * 0.90,
            color=color,
            alpha=0.82, zorder=3,
            edgecolor=color,
            linewidth=0.8,
        )
        for bar, val in zip(bars, deltas):
            sign = "+" if val >= 0 else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (0.001 if val >= 0 else -0.003),
                f"{sign}{val:.4f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8, color="#222222",
            )
        handles.append(mpatches.Patch(color=color, alpha=0.82, label=pair_label))
        i_pair += 1

    ax.axhline(0, color="#333333", linewidth=1.0, zorder=2)
    ax.axhspan(-0.05, 0,   alpha=0.04, color="#D6604D", zorder=1)
    ax.axhspan(0,    0.05, alpha=0.04, color="#4DAC26", zorder=1)

    ax.set_xticks(x_base)
    ax.set_xticklabels(met_lbls)
    ax.set_ylabel("Delta (A − B)")
    ax.set_title("Deltas de Performance entre Backends\n"
                 "(observacionais — fold 0, n=26 — sem inferência estatística)",
                 fontweight="bold")
    ax.legend(handles=handles, loc="upper right", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 2 — DECISION SCORES
# ─────────────────────────────────────────────────────────────────────────────

def plot_scores(experiments: dict, out_dir: Path, machine: str) -> None:
    scores_dir = out_dir / "scores"
    _score_distribution(experiments, scores_dir / f"score_distribution_{machine}.png", machine)
    _score_shift(experiments,        scores_dir / f"score_shift_{machine}.png",         machine)
    _misclassified(experiments,      scores_dir / f"misclassified_{machine}.png",        machine)


def _score_distribution(experiments: dict, path: Path, machine: str) -> None:
    """
    Violin + strip plot dos decision scores por backend.
    Linha horizontal = threshold de cada backend.
    """
    backends = _present_backends(experiments)
    if not backends:
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    positions = list(range(1, len(backends) + 1))
    vp_data   = []
    for bk in backends:
        scores = experiments[bk].get("decision_scores", [])
        vp_data.append([float(s) for s in scores])

    # Violin
    parts = ax.violinplot(
        vp_data, positions=positions,
        showmedians=False, showextrema=False,
        widths=0.5,
    )
    for i, (pc, bk) in enumerate(zip(parts["bodies"], backends)):
        pc.set_facecolor(BACKEND_COLORS[bk])
        pc.set_alpha(0.35)
        pc.set_edgecolor(BACKEND_COLORS[bk])

    # Strip (jitter manual)
    rng = np.random.default_rng(42)
    for i, (bk, pos) in enumerate(zip(backends, positions)):
        scores = [float(s) for s in experiments[bk].get("decision_scores", [])]
        y_test = list(experiments[bk].get("y_test", []))
        jitter = rng.uniform(-0.12, 0.12, len(scores))

        for j, (s, y) in enumerate(zip(scores, y_test)):
            marker = "o" if int(y) == 0 else "^"
            ax.scatter(pos + jitter[j], s,
                       color=BACKEND_COLORS[bk], marker=marker,
                       s=45, alpha=0.75, zorder=4,
                       edgecolors="#333333", linewidths=0.5)

    # Threshold por backend
    for i, bk in enumerate(backends, 1):
        thr = experiments[bk].get("threshold_used")
        if thr is not None:
            ax.hlines(float(thr), i - 0.28, i + 0.28,
                      colors=BACKEND_COLORS[bk], linewidths=2.0,
                      linestyles="--", zorder=5,
                      label=f"thr {_label(bk)}={thr:.4f}")

    ax.axhline(0, color="#aaaaaa", linewidth=0.8, linestyle=":", alpha=0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels([_label(b) for b in backends])
    ax.set_ylabel("Decision Score ⟨Z₀⟩")
    ax.set_title("Distribuição dos Decision Scores por Backend\n"
                 "(○ = Classe 0 | △ = Classe 1 | linha tracejada = threshold)",
                 fontweight="bold")

    # Legenda manual de classes
    h_cls = [
        mpatches.Patch(color="white", label="○ Classe 0"),
        mpatches.Patch(color="white", label="△ Classe 1"),
    ]
    h_bk = [mpatches.Patch(color=BACKEND_COLORS[b], alpha=0.6, label=_label(b))
            for b in backends]
    ax.legend(handles=h_cls + h_bk, fontsize=9, loc="upper right", ncol=2)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _score_shift(experiments: dict, path: Path, machine: str) -> None:
    """
    Scatter ponto a ponto: score_FakeMarrakesh (x) vs score_IBM_real (y).
    Diagonal = sem shift. Pontos coloridos pela classe verdadeira.
    Ponto com predição alterada marcado com estrela.
    """
    if BK_REAL not in experiments or BK_MARRAKESH not in experiments:
        return

    scores_fake = [float(s) for s in experiments[BK_MARRAKESH]["decision_scores"]]
    scores_real = [float(s) for s in experiments[BK_REAL]["decision_scores"]]
    y_test      = list(experiments[BK_REAL]["y_test"])
    y_pred_real = list(experiments[BK_REAL]["y_pred"])
    y_pred_fake = list(experiments[BK_MARRAKESH]["y_pred"])
    thr         = experiments[BK_REAL].get("threshold_used")

    if len(scores_fake) != len(scores_real):
        print("  [WARN] score_shift: tamanhos diferentes, plot ignorado.")
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    for i, (sf, sr, y, ypr, ypf) in enumerate(
        zip(scores_fake, scores_real, y_test, y_pred_real, y_pred_fake)
    ):
        changed  = (ypr != ypf)
        cls_col  = "#2166AC" if int(y) == 0 else "#D6604D"
        marker   = "*" if changed else ("o" if int(y) == 0 else "^")
        size     = 200 if changed else 60
        zord     = 6 if changed else 4
        ew       = 2.0 if changed else 0.5

        ax.scatter(sf, sr, color=cls_col, marker=marker, s=size,
                   zorder=zord, alpha=0.85,
                   edgecolors="black", linewidths=ew)
        if changed:
            ax.annotate(f"  idx={i}", (sf, sr), fontsize=9,
                        color="#333333", fontweight="bold")

    # Diagonal (sem shift)
    lim_min = min(min(scores_fake), min(scores_real)) - 0.05
    lim_max = max(max(scores_fake), max(scores_real)) + 0.05
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            color="#888888", linewidth=1.2, linestyle="--",
            alpha=0.6, label="Sem shift (diagonal)", zorder=2)

    # Threshold
    if thr is not None:
        ax.axhline(float(thr), color=BACKEND_COLORS[BK_REAL],
                   linewidth=1.5, linestyle=":", alpha=0.8,
                   label=f"Threshold IBM real = {thr:.4f}")
        ax.axvline(float(thr), color=BACKEND_COLORS[BK_MARRAKESH],
                   linewidth=1.5, linestyle=":", alpha=0.8,
                   label=f"Threshold FakeMarrakesh = {thr:.4f}")

    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel("Score FakeMarrakesh (simulado)")
    ax.set_ylabel("Score IBM Marrakesh (real)")
    ax.set_title("Score Ponto a Ponto: FakeMarrakesh vs IBM Real\n"
                 "(★ = predição alterada | ○ = Classe 0 | △ = Classe 1)",
                 fontweight="bold")

    h_cls = [
        mpatches.Patch(color="#2166AC", alpha=0.7, label="Classe 0"),
        mpatches.Patch(color="#D6604D", alpha=0.7, label="Classe 1"),
        plt.Line2D([0], [0], marker="*", color="black", markersize=12,
                   label="Predição alterada", linestyle="None"),
    ]
    ax.legend(handles=h_cls, fontsize=9, loc="upper left")

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _misclassified(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot horizontal dos decision scores com destaque nas amostras
    cuja predição difere entre FakeMarrakesh e IBM real.
    Um subplot por backend, amostras ordenadas por índice.
    """
    backends = _present_backends(experiments)
    if not backends:
        return

    # Identificar índices com predição alterada (fake vs real)
    changed_idx = set()
    if BK_REAL in experiments and BK_MARRAKESH in experiments:
        for i, (yr, yf) in enumerate(zip(
            experiments[BK_REAL]["y_pred"],
            experiments[BK_MARRAKESH]["y_pred"],
        )):
            if yr != yf:
                changed_idx.add(i)

    n_bk   = len(backends)
    fig, axes = plt.subplots(1, n_bk, figsize=(5 * n_bk, 7), sharey=True)
    if n_bk == 1:
        axes = [axes]

    for ax, bk in zip(axes, backends):
        scores = [float(s) for s in experiments[bk].get("decision_scores", [])]
        y_test = list(experiments[bk].get("y_test", []))
        y_pred = list(experiments[bk].get("y_pred", []))
        thr    = experiments[bk].get("threshold_used")
        n      = len(scores)
        indices = list(range(n))

        bar_colors = []
        for i, (s, y, yp) in enumerate(zip(scores, y_test, y_pred)):
            if i in changed_idx:
                bar_colors.append("#FF6B35")        # laranja — predição alterada
            elif int(yp) != int(y):
                bar_colors.append("#D6604D")        # vermelho — erro no próprio backend
            elif int(y) == 0:
                bar_colors.append("#AEC7E8")        # azul claro — Classe 0 correto
            else:
                bar_colors.append("#AECF97")        # verde claro — Classe 1 correto

        ax.barh(indices, scores, color=bar_colors, alpha=0.85, zorder=3, height=0.8)

        if thr is not None:
            ax.axvline(float(thr), color="#333333", linewidth=1.8,
                       linestyle="--", zorder=4,
                       label=f"Threshold = {thr:.4f}")

        ax.axvline(0, color="#aaaaaa", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.set_xlabel("Decision Score ⟨Z₀⟩")
        ax.set_title(_label(bk), fontweight="bold")
        if bk == backends[0]:
            ax.set_ylabel("Índice da amostra")
            ax.invert_yaxis()
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, axis="x", alpha=0.25, linestyle="--")

    # Legenda global de cores
    leg_handles = [
        mpatches.Patch(color="#FF6B35", alpha=0.85, label="Predição alterada (fake↔real)"),
        mpatches.Patch(color="#D6604D", alpha=0.85, label="Erro neste backend"),
        mpatches.Patch(color="#AEC7E8", alpha=0.85, label="Classe 0 — correto"),
        mpatches.Patch(color="#AECF97", alpha=0.85, label="Classe 1 — correto"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Decision Scores por Amostra — Destaque de Erros\n"
                 "(laranja = amostras com predição alterada entre simulador e hardware real)",
                 fontsize=11, fontweight="bold", y=1.01)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3 — RUÍDO T1/T2
# ─────────────────────────────────────────────────────────────────────────────

def plot_noise(experiments: dict, out_dir: Path, machine: str) -> None:
    noise_dir = out_dir / "noise"
    _t1t2_profile(experiments, noise_dir / f"t1t2_profile_{machine}.png", machine)
    _t2t1_ratio(experiments,   noise_dir / f"t2t1_ratio_{machine}.png",   machine)


def _t1t2_profile(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot agrupado de T1 e T2 (µs) por qubit para FakeBrisbane e FakeMarrakesh.
    Dois subplots lado a lado (um por backend).
    """
    sim_bks = [b for b in [BK_BRISBANE, BK_MARRAKESH]
               if b in experiments and experiments[b].get("backend_info_t1t2")]
    if not sim_bks:
        print("  [WARN] T1/T2 ausente — t1t2_profile ignorado.")
        return

    fig, axes = plt.subplots(1, len(sim_bks), figsize=(6 * len(sim_bks), 5),
                             sharey=False)
    if len(sim_bks) == 1:
        axes = [axes]

    for ax, bk in zip(axes, sim_bks):
        t1t2  = experiments[bk]["backend_info_t1t2"]
        qubits = sorted(t1t2.keys())
        n_q    = len(qubits)
        x_base = np.arange(n_q)
        width  = 0.35

        T1_vals = [t1t2[q]["T1_us"] for q in qubits]
        T2_vals = [t1t2[q]["T2_us"] for q in qubits]

        bars1 = ax.bar(x_base - width / 2, T1_vals, width=width * 0.92,
                       color="#2166AC", alpha=0.82, label="T1 (µs)", zorder=3)
        bars2 = ax.bar(x_base + width / 2, T2_vals, width=width * 0.92,
                       color="#D6604D", alpha=0.82, label="T2 (µs)", zorder=3,
                       hatch="///")

        for bar, val in zip(bars1, T1_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 3,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=9)
        for bar, val in zip(bars2, T2_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 3,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=9)

        # Destacar qubit com menor T2
        min_t2_idx = int(np.argmin(T2_vals))
        ax.annotate(
            f"T2_min",
            xy=(x_base[min_t2_idx] + width / 2, T2_vals[min_t2_idx]),
            xytext=(x_base[min_t2_idx] + width / 2 + 0.3, T2_vals[min_t2_idx] + 20),
            arrowprops={"arrowstyle": "->", "color": "#D6604D", "lw": 1.5},
            fontsize=9, color="#D6604D", fontweight="bold",
        )

        ax.set_xticks(x_base)
        ax.set_xticklabels(qubits)
        ax.set_xlabel("Qubit")
        ax.set_ylabel("Tempo de coerência (µs)")
        ax.set_title(f"{BACKEND_LABELS_SHORT[bk]}\nT1 e T2 por qubit",
                     fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("Perfil de Coerência T1/T2 — Backends Simulados\n"
                 "(T2_min indica maior suscetibilidade à decoerência de fase)",
                 fontsize=11, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _t2t1_ratio(experiments: dict, path: Path, machine: str) -> None:
    """
    Barplot da razão T2/T1 por qubit, comparando FakeBrisbane vs FakeMarrakesh.
    T2/T1 < 1 indica dephasing relevante. T2/T1 > 1 tecnicamente impossível
    em hardware perfeito mas pode ocorrer em modelos de calibração.
    """
    sim_bks = [b for b in [BK_BRISBANE, BK_MARRAKESH]
               if b in experiments and experiments[b].get("backend_info_t1t2")]
    if not sim_bks:
        return

    # Identificar qubits comuns
    all_qubits = set()
    for bk in sim_bks:
        all_qubits.update(experiments[bk]["backend_info_t1t2"].keys())
    qubits = sorted(all_qubits)
    n_q    = len(qubits)
    n_bk   = len(sim_bks)
    width  = 0.65 / n_bk
    x_base = np.arange(n_q)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for i, bk in enumerate(sim_bks):
        t1t2   = experiments[bk]["backend_info_t1t2"]
        ratios = []
        for q in qubits:
            if q in t1t2:
                T1 = t1t2[q]["T1_us"]
                T2 = t1t2[q]["T2_us"]
                ratios.append(T2 / T1 if T1 > 0 else np.nan)
            else:
                ratios.append(np.nan)

        offset = (i - n_bk / 2 + 0.5) * width
        bars   = ax.bar(
            x_base + offset, ratios,
            width=width * 0.92,
            color=BACKEND_COLORS[bk],
            hatch=BACKEND_HATCHES[bk],
            alpha=0.82, zorder=3,
            label=BACKEND_LABELS_SHORT[bk],
        )
        for bar, r in zip(bars, ratios):
            if not np.isnan(r):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{r:.2f}",
                    ha="center", va="bottom", fontsize=9,
                )

    ax.axhline(1.0, color="#888888", linewidth=1.2, linestyle="--",
               alpha=0.7, label="T2/T1 = 1.0")
    ax.axhline(0.5, color="#D6604D", linewidth=0.8, linestyle=":",
               alpha=0.5, label="T2/T1 = 0.5")

    ax.set_xticks(x_base)
    ax.set_xticklabels(qubits)
    ax.set_xlabel("Qubit")
    ax.set_ylabel("T2 / T1")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.set_title("Razão T2/T1 por Qubit\n"
                 "(valores abaixo de 1 indicam dephasing relevante)",
                 fontweight="bold")
    ax.legend(fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 4 — MATRIZES DE CONFUSÃO
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion(experiments: dict, out_dir: Path, machine: str) -> None:
    conf_dir = out_dir / "confusion"
    for bk in _present_backends(experiments):
        rec    = experiments[bk]
        y_test = np.array(rec.get("y_test", []))
        y_pred = np.array(rec.get("y_pred", []))
        if len(y_test) == 0 or len(y_pred) == 0:
            continue
        _draw_confusion(
            y_test, y_pred,
            title=f"{_label(bk)}\n(Wine fold 0, n={len(y_test)})",
            path=conf_dir / f"confusion_{bk}_{machine}.png",
            machine=machine,
            color=BACKEND_COLORS[bk],
            is_real=rec.get("is_real", False),
        )


def _draw_confusion(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    path: Path,
    machine: str,
    color: str = "#2166AC",
    is_real: bool = False,
) -> None:
    classes = sorted(set(y_test) | set(y_pred))
    n_cls   = len(classes)
    cm      = np.zeros((n_cls, n_cls), dtype=int)
    for yt, yp in zip(y_test, y_pred):
        cm[int(yt)][int(yp)] += 1

    cm_norm     = cm.astype(float)
    row_sums    = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm    /= row_sums

    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    for i in range(n_cls):
        for j in range(n_cls):
            raw  = cm[i, j]
            norm = cm_norm[i, j]
            tc   = "white" if norm > 0.6 else "black"
            ax.text(j, i, f"{raw}\n({norm:.0%})",
                    ha="center", va="center",
                    fontsize=11, fontweight="bold", color=tc)

    cls_labels = [f"Cls {c}" for c in classes]
    ax.set_xticks(range(n_cls))
    ax.set_xticklabels(cls_labels)
    ax.set_yticks(range(n_cls))
    ax.set_yticklabels(cls_labels)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")

    border_color = "#D6604D" if is_real else color
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(2.5 if is_real else 1.0)
        spine.set_visible(True)

    ax.set_title(title, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall por classe", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 5 — CUSTO COMPUTACIONAL
# ─────────────────────────────────────────────────────────────────────────────

def plot_cost(experiments: dict, out_dir: Path, machine: str) -> None:
    cost_dir = out_dir / "cost"
    _cost_comparison(experiments, cost_dir / f"cost_comparison_{machine}.png", machine)


def _cost_comparison(experiments: dict, path: Path, machine: str) -> None:
    """
    Painel duplo:
      (a) Energia real (J) — apenas simulados (IBM real = host only, não comparável)
      (b) Q_inf (circuit×shots) — apenas simulados
    IBM real é plotado com barra tracejada cinza e nota explícita.
    """
    backends = [b for b in _present_backends(experiments)
                if not experiments[b].get("is_real", False)]
    if not backends:
        return

    cost_cols = [
        ("cost_real_joules",           "Energia (J)",           True),   # log10
        ("cost_quantum_circuit_shots", "Q_inf (circ×shot)",     True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (col, ylabel, use_log) in zip(axes, cost_cols):
        values   = []
        labels   = []
        colors   = []
        alphas   = []
        hatches  = []
        edgecolors = []

        for bk in backends:
            rec = experiments[bk]
            val = float(rec.get(col, 0) or 0)
            values.append(val)
            labels.append(_label(bk))
            is_real = rec.get("is_real", False)
            if is_real:
                colors.append("#CCCCCC")
                alphas.append(0.5)
                hatches.append("xxx")
                edgecolors.append("#888888")
            else:
                colors.append(BACKEND_COLORS[bk])
                alphas.append(0.85)
                hatches.append(BACKEND_HATCHES[bk])
                edgecolors.append(BACKEND_COLORS[bk])

        x = np.arange(len(backends))
        bars = []
        for i, (val, lbl, col_c, alpha_c, hatch_c, ec_c) in enumerate(
            zip(values, labels, colors, alphas, hatches, edgecolors)
        ):
            plot_val = np.log10(val + 1) if use_log else val
            b = ax.bar(i, plot_val, color=col_c, alpha=alpha_c,
                       hatch=hatch_c, edgecolor=ec_c, linewidth=1.0,
                       zorder=3, width=0.55)
            bars.append(b)
            # Valor original anotado
            ax.text(i, plot_val + 0.03,
                    f"{val:.0f}" if val > 10 else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=9, color="#222222")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(f"log₁₀({ylabel} + 1)" if use_log else ylabel)
        ax.set_title(ylabel, fontweight="bold")

    fig.suptitle("Comparação de Custo Computacional — Etapa 3\n"
                 "(cinza tracejado = IBM real; energia IBM = apenas host local, não QPU)",
                 fontsize=11, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 6 — SÍNTESE (painel proxy)
# ─────────────────────────────────────────────────────────────────────────────

def plot_synthesis(experiments: dict, out_dir: Path, machine: str) -> None:
    synth_dir = out_dir / "synthesis"
    _proxy_summary(experiments, synth_dir / f"proxy_summary_{machine}.png", machine)


def _proxy_summary(experiments: dict, path: Path, machine: str) -> None:
    """
    Painel síntese 2×2:
      [0,0] — Δscore ponto a ponto (real − FakeMarrakesh), ordem por índice
      [0,1] — Distribuição do Δscore (histograma + KDE)
      [1,0] — Concordância de predição: acc / F1 side-by-side
      [1,1] — Distância média de scores (real − sim), comparando os dois simuladores
    """
    if BK_REAL not in experiments or BK_MARRAKESH not in experiments:
        print("  [WARN] proxy_summary: backends insuficientes.")
        return

    s_real  = np.array([float(x) for x in experiments[BK_REAL]["decision_scores"]])
    s_fake  = np.array([float(x) for x in experiments[BK_MARRAKESH]["decision_scores"]])
    s_bris  = (np.array([float(x) for x in experiments[BK_BRISBANE]["decision_scores"]])
               if BK_BRISBANE in experiments else None)
    n       = len(s_real)
    diff_mf = s_real - s_fake
    diff_bf = (s_real - s_bris) if s_bris is not None else None

    y_pred_real = list(experiments[BK_REAL]["y_pred"])
    y_pred_fake = list(experiments[BK_MARRAKESH]["y_pred"])
    n_changed   = sum(1 for yr, yf in zip(y_pred_real, y_pred_fake) if yr != yf)
    agreement   = 100 * (n - n_changed) / n

    fig = plt.figure(figsize=(13, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)

    # ── [0,0] Δscore ponto a ponto ───────────────────────────────────────
    ax00 = fig.add_subplot(gs[0, 0])
    changed_set = {i for i, (yr, yf) in enumerate(zip(y_pred_real, y_pred_fake))
                   if yr != yf}
    x_idx = np.arange(n)
    bar_cols = ["#FF6B35" if i in changed_set else
                ("#D6604D" if diff_mf[i] > 0 else "#2166AC")
                for i in range(n)]
    ax00.bar(x_idx, diff_mf, color=bar_cols, alpha=0.82, zorder=3, width=0.8)
    ax00.axhline(0, color="#333333", linewidth=1.0)
    ax00.axhline(float(np.mean(diff_mf)), color="#888888",
                 linewidth=1.2, linestyle="--",
                 label=f"Δ médio = {np.mean(diff_mf):+.4f}")
    ax00.set_xlabel("Índice da amostra")
    ax00.set_ylabel("Score real − Score FakeMrk")
    ax00.set_title("Δscore Ponto a Ponto\n(real − FakeMarrakesh)", fontweight="bold")
    ax00.legend(fontsize=8)
    # Anotação amostra alterada
    for i in changed_set:
        ax00.annotate(f"idx={i}", (i, diff_mf[i]),
                      textcoords="offset points", xytext=(4, 4),
                      fontsize=8, color="#FF6B35", fontweight="bold")

    # ── [0,1] Histograma do Δscore ────────────────────────────────────────
    ax01 = fig.add_subplot(gs[0, 1])
    ax01.hist(diff_mf, bins=10, color=BACKEND_COLORS[BK_MARRAKESH],
              alpha=0.75, edgecolor="#333333", linewidth=0.7, zorder=3)
    ax01.axvline(float(np.mean(diff_mf)), color="#D6604D",
                 linewidth=1.8, linestyle="--",
                 label=f"média = {np.mean(diff_mf):+.4f}")
    ax01.axvline(0, color="#333333", linewidth=1.0, alpha=0.6)
    ax01.set_xlabel("Δscore (real − FakeMarrakesh)")
    ax01.set_ylabel("Contagem")
    ax01.set_title("Distribuição do Δscore\n(real − FakeMarrakesh)", fontweight="bold")
    ax01.legend(fontsize=8)

    # ── [1,0] Concordância de predição ────────────────────────────────────
    ax10 = fig.add_subplot(gs[1, 0])
    metrics_comp = []
    for bk in _present_backends(experiments):
        rec = experiments[bk]
        metrics_comp.append({
            "label":    _label(bk),
            "accuracy": float(rec.get("accuracy") or 0),
            "auc":      float(rec.get("auc") or 0),
            "f1":       float(rec.get("f1") or 0),
            "is_real":  rec.get("is_real", False),
            "color":    BACKEND_COLORS[bk],
        })

    x_m   = np.arange(3)
    m_lbl = ["Acc", "AUC", "F1"]
    n_bk2 = len(metrics_comp)
    w2    = 0.65 / n_bk2

    for i, entry in enumerate(metrics_comp):
        vals   = [entry["accuracy"], entry["auc"], entry["f1"]]
        offset = (i - n_bk2 / 2 + 0.5) * w2
        bars   = ax10.bar(
            x_m + offset, vals, width=w2 * 0.90,
            color=entry["color"], alpha=0.85, zorder=3,
            label=entry["label"],
            edgecolor="black" if entry["is_real"] else entry["color"],
            linewidth=1.8 if entry["is_real"] else 0.5,
        )
        for bar, v in zip(bars, vals):
            ax10.text(bar.get_x() + bar.get_width() / 2,
                      bar.get_height() + 0.002,
                      f"{v:.4f}", ha="center", va="bottom", fontsize=7)

    # Linha de concordância
    ax10.axhline(agreement / 100, color="#888888", linewidth=1.2, linestyle=":",
                 label=f"Concord. pred. = {agreement:.1f}%")
    ax10.set_xticks(x_m)
    ax10.set_xticklabels(m_lbl)
    ax10.set_ylim(0.85, 1.015)
    ax10.set_ylabel("Valor")
    ax10.set_title(f"Métricas por Backend\n"
                   f"Concordância predição = {n - n_changed}/{n} = {agreement:.1f}%",
                   fontweight="bold")
    ax10.legend(fontsize=8, loc="lower right")

    # ── [1,1] Comparação de distância média de scores ─────────────────────
    ax11 = fig.add_subplot(gs[1, 1])

    comparisons = []
    if diff_bf is not None:
        comparisons = [
            ("real − FakeMarrakesh",  float(np.abs(diff_mf).mean()), float(np.abs(diff_mf).max()),
             BACKEND_COLORS[BK_MARRAKESH]),
            ("real − FakeBrisbane",   float(np.abs(diff_bf).mean()), float(np.abs(diff_bf).max()),
             BACKEND_COLORS[BK_BRISBANE]),
        ]
    else:
        comparisons = [
            ("real − FakeMarrakesh",  float(np.abs(diff_mf).mean()), float(np.abs(diff_mf).max()),
             BACKEND_COLORS[BK_MARRAKESH]),
        ]

    x_c     = np.arange(len(comparisons))
    mean_v  = [c[1] for c in comparisons]
    max_v   = [c[2] for c in comparisons]
    c_colors = [c[3] for c in comparisons]
    c_lbls   = [c[0] for c in comparisons]

    w3 = 0.30
    ax11.bar(x_c - w3 / 2, mean_v, width=w3, color=c_colors, alpha=0.82,
             label="Δ médio abs.", zorder=3)
    ax11.bar(x_c + w3 / 2, max_v,  width=w3, color=c_colors, alpha=0.50,
             hatch="///", label="Δ máx abs.", zorder=3)

    for i, (mv, xv) in enumerate(zip(mean_v, max_v)):
        ax11.text(i - w3 / 2, mv + 0.001, f"{mv:.4f}",
                  ha="center", va="bottom", fontsize=9)
        ax11.text(i + w3 / 2, xv + 0.001, f"{xv:.4f}",
                  ha="center", va="bottom", fontsize=9)

    ax11.set_xticks(x_c)
    ax11.set_xticklabels(c_lbls, rotation=10, ha="right")
    ax11.set_ylabel("|Δscore|")
    ax11.set_title("Fidelidade dos Simuladores\n"
                   "(Δ médio e máximo absoluto de scores)",
                   fontweight="bold")
    ax11.legend(fontsize=9)

    fig.suptitle("Síntese — FakeMarrakesh como Proxy do IBM Marrakesh Real\n"
                 "(evidência descritiva, fold 0, n=26 — sem inferência estatística)",
                 fontsize=12, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--json_dir", required=True,
        help="Diretório com os JSONs de resultados da Etapa 3",
    )
    p.add_argument(
        "--out_dir", default=str(DEFAULT_OUT_DIR),
        help="Diretório raiz de saída (padrão: artifacts)",
    )
    p.add_argument(
        "--machine", default=None,
        help="Nome da máquina para label (padrão: inferido do JSON)",
    )
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    json_dir = Path(args.json_dir).expanduser().resolve()
    out_dir  = Path(args.out_dir).expanduser().resolve()

    print(f"📂 JSON dir : {json_dir}")
    print(f"📊 Output   : {out_dir}\n")

    # O loader e sua configuração pertencem ao módulo de análise da Etapa 3.
    try:
        sys.path.insert(0, str(ROOT_DIR / "analysis"))
        from loader import load_all
    except ImportError:
        sys.exit("[ERRO] loader.py não encontrado em stage3_real_hardware/analysis.")

    experiments = load_all(str(json_dir))

    if not experiments:
        sys.exit("[ERRO] Nenhum experimento carregado. Verifique os JSONs.")

    machine = args.machine
    if machine is None:
        # Inferir da primeira entrada
        for bk, rec in experiments.items():
            m = str(rec.get("machine", "")).strip()
            if m and m != "classical":
                machine = m
                break
        if not machine:
            machine = "nitro"

    print(f"  Máquina   : {machine}")
    print(f"  Backends  : {sorted(experiments.keys())}\n")

    print("── Seção 1 — Performance ───────────────────────────────────────────")
    plot_performance(experiments, out_dir, machine)

    print("\n── Seção 2 — Decision Scores ───────────────────────────────────────")
    plot_scores(experiments, out_dir, machine)

    print("\n── Seção 3 — Ruído T1/T2 ───────────────────────────────────────────")
    plot_noise(experiments, out_dir, machine)

    print("\n── Seção 4 — Matrizes de Confusão ──────────────────────────────────")
    plot_confusion(experiments, out_dir, machine)

    print("\n── Seção 5 — Custo Computacional ───────────────────────────────────")
    plot_cost(experiments, out_dir, machine)

    print("\n── Seção 6 — Síntese Proxy ─────────────────────────────────────────")
    plot_synthesis(experiments, out_dir, machine)

    total = list(out_dir.rglob("*.png"))
    print(f"\n🎉 Todos os plots salvos em: {out_dir}")
    print(f"   {len(total)} figuras geradas:")
    for f in sorted(total):
        print(f"  {f.relative_to(out_dir)}")


if __name__ == "__main__":
    main()
