"""
generate_plots_etapa2.py — TCC QML | Etapa 2
=============================================
Lê JSONs brutos de resultados e gera todos os plots da análise
inter-algoritmo (SVM × VQC origB × VQC encB × QKernel).

Estrutura de saída:
  <out_dir>/
    performance/
      auc_barplot_{machine}.png          — AUC média por algoritmo × dataset
      acc_barplot_{machine}.png          — Acurácia média por algoritmo × dataset
      f1_barplot_{machine}.png           — F1 ponderado por algoritmo × dataset
      gap_heatmap_{machine}.png          — gap treino–teste por algoritmo × dataset
      wilcoxon_heatmap_{machine}.png     — p-valores Wilcoxon (matriz de calor)
    cost/
      cost_breakdown_{machine}.png       — barras empilhadas custo por algoritmo × dataset
      pareto_energy_{machine}.png        — scatter AUC × E_real por dataset
      pareto_qinf_{machine}.png          — scatter AUC × Q_inf por dataset
    scalability/
      qkernel_projection_{machine}.png   — curva O(n²) QKernel projetada
      time_comparison_{machine}.png      — boxplot tempo de treino por algoritmo
    noise/
      circuit_depth_{machine}.png        — perfil de profundidade × decoerência
      threshold_vqc_{machine}.png        — threshold calibrado por fold × dataset
      score_std_{machine}.png            — score_std test/train por algoritmo
      convergence_{machine}.png          — curvas de convergência VQC (cost_history)
      weights_delta_{machine}.png        — weights_delta_mean por algoritmo × dataset
    confusion/
      confusion_{algo}_{dataset}_{machine}.png  — matrizes de confusão (fold com mais dados)

Uso:
    python3 stage2_vqc_vs_qkernel/plots/generate_plots_etapa2.py \
        --json_dir stage2_vqc_vs_qkernel/results/Etapa2 \
        --out_dir stage2_vqc_vs_qkernel/artifacts

    Opções:
      --json_dir  DIR   Diretório com os JSONs (obrigatório)
      --out_dir   DIR   Raiz de saída (padrão: ./artifacts)
      --machine   STR   Nome da máquina para label (padrão: inferido do JSON)
"""

from __future__ import annotations
from statsmodels.stats.multitest import multipletests

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts"
DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Estilo global acadêmico (idêntico à etapa 1)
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
# Paleta e mapeamentos semânticos
# ─────────────────────────────────────────────────────────────────────────────

ALGO_COLORS = {
    "VQC_origb": "#2166AC",   # azul escuro
    "VQC_encb":  "#4DAC26",   # verde
    "QKernel":   "#D6604D",   # vermelho
    "SVM_RBF":   "#8B4513",   # marrom
    "SVM_LINEAR":"#9467BD",   # roxo
}

ALGO_LABELS = {
    "VQC_origb": "VQC origB",
    "VQC_encb":  "VQC encB",
    "QKernel":   "QKernel",
    "SVM_RBF":   "SVM-RBF",
    "SVM_LINEAR":"SVM-Lin.",
}

ALGO_MARKERS = {
    "VQC_origb": "o",
    "VQC_encb":  "^",
    "QKernel":   "s",
    "SVM_RBF":   "D",
    "SVM_LINEAR":"P",
}

DATASET_LABELS = {
    "iris":          "Iris",
    "wine":          "Wine",
    "breast_cancer": "Breast Cancer",
}

DATASETS       = ["iris", "wine", "breast_cancer"]
ALGO_ORDER     = ["VQC_origb", "VQC_encb", "QKernel", "SVM_RBF", "SVM_LINEAR"]

# ─────────────────────────────────────────────────────────────────────────────
# Normalização
# ─────────────────────────────────────────────────────────────────────────────

_ENC_MAP = {
    "origb": "VQC_origb", "originalb": "VQC_origb",
    "encb":  "VQC_encb",  "encodingb": "VQC_encb",
    "zzfeaturemap": "QKernel", "zzfeaturemap_pennylane": "QKernel",
    "svm_rbf":   "SVM_RBF",
    "svm_linear":"SVM_LINEAR",
}

def _algo_label(record: dict) -> str:
    algo = str(record.get("algorithm", "")).lower().strip()
    enc  = str(record.get("encoding",  "")).lower().strip()
    if algo == "vqc":
        enc_norm = enc.replace("-","").replace("_","")
        for k, v in _ENC_MAP.items():
            if enc_norm == k.replace("_",""):
                return v
        return f"VQC_{enc}"
    elif algo == "qkernel":
        return "QKernel"
    elif algo == "svm_rbf":
        return "SVM_RBF"
    elif algo == "svm_linear":
        return "SVM_LINEAR"
    # fallback via encoding
    enc_norm = enc.replace("-","").replace("_","")
    for k, v in _ENC_MAP.items():
        if enc_norm == k.replace("_",""):
            return v
    return algo.upper()


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento dos JSONs
# ─────────────────────────────────────────────────────────────────────────────

def load_jsons(json_dir: Path) -> tuple[dict, str]:
    """
    Carrega todos os JSONs do diretório.

    Retorna:
        data  : dict[algo_label] → list de registros
        machine : nome da máquina (inferido do primeiro registro quântico)
    """
    files = sorted(json_dir.glob("results_*.json"))
    if not files:
        sys.exit(f"[ERRO] Nenhum JSON encontrado em '{json_dir}'.")

    data: dict[str, list[dict]] = defaultdict(list)
    machine_name = "unknown"

    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as fh:
                records = json.load(fh)
        except Exception as e:
            print(f"  [WARN] {fpath.name}: {e}", file=sys.stderr)
            continue

        if isinstance(records, dict):
            records = [records]

        valid = [r for r in records if r.get("accuracy") is not None]
        if not valid:
            continue

        for r in valid:
            label = _algo_label(r)
            data[label].append(r)
            if machine_name == "unknown":
                m = str(r.get("machine", "unknown")).lower()
                if m not in ("classical",):
                    machine_name = m
        counts = Counter(_algo_label(r) for r in valid)
        print(f"  ✓ {fpath.name}  →  {dict(counts)}")

    if machine_name == "unknown":
        machine_name = "nitro"

    print(f"\n  Máquina   : {machine_name}")
    print(f"  Algoritmos: {sorted(data.keys())}")
    for lbl in sorted(data.keys()):
        print(f"    {lbl}: {len(data[lbl])} registros")
    print()

    return dict(data), machine_name


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de plot
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅  {path}")


def _suptitle(fig: plt.Figure, machine: str, extra: str = "") -> None:
    label = f"Máquina: {machine}"
    if extra:
        label += f" | {extra}"
    fig.suptitle(label, fontsize=9, color="#777777", y=1.01)


def _mean_std(records: list[dict], metric: str) -> tuple[float, float]:
    vals = [float(r[metric]) for r in records if metric in r and r[metric] is not None]
    if not vals:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)


def _present_algos(data: dict) -> list[str]:
    return [a for a in ALGO_ORDER if a in data]


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 1 — PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

def _barplot_metric(
    data: dict,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
    machine: str,
) -> None:
    """
    Barplot agrupado: métrica por algoritmo, grupos = datasets.
    Barras de erro = ± std sobre folds.
    """
    algos   = _present_algos(data)
    n_algos = len(algos)
    n_ds    = len(DATASETS)
    width   = 0.7 / n_algos
    x_base  = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, algo in enumerate(algos):
        recs = data[algo]
        means, stds = [], []
        for ds in DATASETS:
            sub = [r for r in recs if r.get("dataset") == ds]
            m, s = _mean_std(sub, metric)
            means.append(m)
            stds.append(s)

        offset = (i - n_algos / 2 + 0.5) * width
        bars = ax.bar(
            x_base + offset,
            means,
            width=width * 0.92,
            label=ALGO_LABELS.get(algo, algo),
            color=ALGO_COLORS.get(algo, "#888888"),
            alpha=0.85,
            zorder=3,
        )
        ax.errorbar(
            x_base + offset, means, yerr=stds,
            fmt="none", color="#333333", capsize=3, linewidth=1.2, zorder=4,
        )

    # Referência 0.90
    ax.axhline(0.90, color="#888888", linestyle=":", linewidth=1.0,
               alpha=0.7, label="Ref. = 0.90")

    ax.set_xticks(x_base)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)

    # Ajuste dinâmico eixo y
    all_vals = []
    for algo in algos:
        for ds in DATASETS:
            sub = [r for r in data[algo] if r.get("dataset") == ds]
            for r in sub:
                if metric in r and r[metric] is not None:
                    all_vals.append(float(r[metric]))
    if all_vals:
        ax.set_ylim(max(0.0, min(all_vals) - 0.06), min(1.01, max(all_vals) + 0.04))

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def plot_performance(data: dict, out_dir: Path, machine: str) -> None:
    """
    Gera barplots de AUC, acurácia e F1 + heatmap de gap + heatmap Wilcoxon.
    """
    perf_dir = out_dir / "performance"

    # ── Barplots de métricas ──────────────────────────────────────────────
    metrics = [
        ("auc",      "AUC Médio (± std)",              "AUC por Algoritmo × Dataset"),
        ("accuracy", "Acurácia Média (± std)",          "Acurácia por Algoritmo × Dataset"),
        ("f1",       "F1 Ponderado Médio (± std)",      "F1-score por Algoritmo × Dataset"),
    ]
    for metric, ylabel, title in metrics:
        _barplot_metric(
            data, metric, ylabel, title,
            perf_dir / f"{metric}_barplot_{machine}.png",
            machine,
        )

    # ── Heatmap de gap treino–teste ───────────────────────────────────────
    _gap_heatmap(data, perf_dir / f"gap_heatmap_{machine}.png", machine)

    # ── Heatmap Wilcoxon ─────────────────────────────────────────────────
    _wilcoxon_heatmap(data, perf_dir / f"wilcoxon_heatmap_{machine}.png", machine)


def _gap_heatmap(data: dict, path: Path, machine: str) -> None:
    """
    Heatmap gap_auc (train_auc − auc) por algoritmo × dataset.
    Vermelho = overfitting, azul = underfitting, branco = zero.
    """
    algos = _present_algos(data)
    mat   = np.full((len(algos), len(DATASETS)), np.nan)

    for i, algo in enumerate(algos):
        for j, ds in enumerate(DATASETS):
            sub = [r for r in data[algo] if r.get("dataset") == ds]
            gaps = []
            for r in sub:
                if r.get("train_auc") is not None and r.get("auc") is not None:
                    gaps.append(float(r["train_auc"]) - float(r["auc"]))
            if gaps:
                mat[i, j] = float(np.mean(gaps))

    vext  = np.nanmax(np.abs(mat)) if not np.all(np.isnan(mat)) else 0.1
    vext  = max(vext, 0.01)

    fig, ax = plt.subplots(figsize=(6, 3 + 0.5 * len(algos)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vext, vmax=vext, aspect="auto")

    for i in range(len(algos)):
        for j in range(len(DATASETS)):
            val = mat[i, j]
            if np.isnan(val):
                continue
            norm_val = (val + vext) / (2 * vext)
            tc = "white" if abs(norm_val - 0.5) > 0.3 else "black"
            flag = " ⚠" if val > 0.10 else ""
            ax.text(j, i, f"{val:+.3f}{flag}", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=tc)

    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_yticks(range(len(algos)))
    ax.set_yticklabels([ALGO_LABELS.get(a, a) for a in algos])
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Algoritmo")
    ax.set_title("Gap Treino–Teste (AUC)\ntrain_auc − auc", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("gap_auc", fontsize=9)
    cbar.ax.axhline(0.10 / vext * 0.5 + 0.5, color="#333", linewidth=1, linestyle=":")

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _wilcoxon_heatmap(data: dict, path: Path, machine: str) -> None:
    """
    Heatmap de p-valores Wilcoxon pareado (AUC, n=15 todos os datasets).
    Triângulo inferior = p_value bruto; células com p < 0.05 destacadas.
    """
    try:
        from scipy import stats as sp_stats
    except ImportError:
        print("  [WARN] scipy não disponível — wilcoxon_heatmap ignorado.")
        return

    algos = _present_algos(data)
    n     = len(algos)
    mat   = np.ones((n, n))

    for i, a in enumerate(algos):
        for j, b in enumerate(algos):
            if i >= j:
                continue
            recs_a = sorted(data[a], key=lambda r: (r.get("dataset",""), r.get("fold", 0)))
            recs_b = sorted(data[b], key=lambda r: (r.get("dataset",""), r.get("fold", 0)))

            # Parear por (dataset, fold)
            idx_a = {(r.get("dataset"), r.get("fold")): float(r["auc"])
                     for r in recs_a if r.get("auc") is not None}
            idx_b = {(r.get("dataset"), r.get("fold")): float(r["auc"])
                     for r in recs_b if r.get("auc") is not None}
            common = sorted(set(idx_a) & set(idx_b))

            if len(common) < 5:
                continue

            va = np.array([idx_a[k] for k in common])
            vb = np.array([idx_b[k] for k in common])
            diffs = va - vb
            if np.all(diffs == 0):
                p = 1.0
            else:
                try:
                    _, p = sp_stats.wilcoxon(va, vb, alternative="two-sided")
                except ValueError:
                    p = np.nan

            mat[i, j] = p
            mat[j, i] = p

    # Mascara diagonal
    np.fill_diagonal(mat, np.nan)


    pairs, pvals_raw = [], []
    for i in range(n):
        for j in range(i+1, n):
            if not np.isnan(mat[i, j]) and mat[i, j] < 1.0:
                pairs.append((i, j))
                pvals_raw.append(mat[i, j])

    if pvals_raw:
        _, pvals_adj, _, _ = multipletests(pvals_raw, method="holm")
        for (i, j), p_adj in zip(pairs, pvals_adj):
            mat[i, j] = p_adj
            mat[j, i] = p_adj

    # ── FIM DA INSERÇÃO ───────────────────────────────────────────────────

    fig, ax = plt.subplots(figsize=(6, 5))
    masked  = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, cmap="RdYlGn", vmin=0, vmax=0.20, aspect="auto")

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = mat[i, j]
            if np.isnan(val):
                continue
            sig = "✱" if val < 0.05 else "" # agora val já é p_adjusted
            tc  = "white" if val < 0.02 or val > 0.15 else "black"
            ax.text(j, i, f"{val:.3f}{sig}", ha="center", va="center",
                    fontsize=9, color=tc)

    lbls = [ALGO_LABELS.get(a, a) for a in algos]
    ax.set_xticks(range(n))
    ax.set_xticklabels(lbls, rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(lbls)
    ax.set_title("p-valores Wilcoxon Pareado (AUC)  — Holm-Bonferroni\n✱ = p_adj < 0.05  |  n=15  |  10 testes",
                 fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("p-valor ajustado (Holm)", fontsize=9)
    cbar.ax.axhline(0.05 / 0.20, color="#444", linewidth=1.2, linestyle="--")

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 2 — CUSTO
# ─────────────────────────────────────────────────────────────────────────────

def plot_cost(data: dict, out_dir: Path, machine: str) -> None:
    cost_dir = out_dir / "cost"
    _cost_breakdown(data, cost_dir / f"cost_breakdown_{machine}.png", machine)
    _pareto_scatter(data, "cost_real_joules",           "Energia Real (J)",
                    cost_dir / f"pareto_energy_{machine}.png",  machine, log_x=True)
    _pareto_scatter(data, "cost_quantum_circuit_shots",  "Q_inf (circuit×shots)",
                    cost_dir / f"pareto_qinf_{machine}.png",    machine, log_x=True)


def _cost_breakdown(data: dict, path: Path, machine: str) -> None:
    """
    Barras empilhadas de custo log10 por algoritmo × dataset.
    Eixos: E_real (J), Q_inf, Q_train, Vol.
    SVM tem custo ~0 nos eixos quânticos — omitido do empilhamento.
    """
    COST_ENERGY = [("cost_real_joules", "E_real (J)", "#2166AC")]
    COST_QUANTUM = [
        ("cost_quantum_circuit_shots", "Q_inf",   "#D6604D"),
        ("cost_quantum_training",      "Q_train",  "#4DAC26"),
    ]
    QUANTUM_ALGOS = ["VQC_origb", "VQC_encb", "QKernel"]

    algos   = _present_algos(data)
    n_algos = len(algos)
    n_ds    = len(DATASETS)
    width   = 0.65 / n_algos
    x_base  = np.arange(n_ds)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for i, algo in enumerate(algos):
        recs  = data[algo]
        bottoms = np.zeros(n_ds)
        offset  = (i - n_algos / 2 + 0.5) * width

        for col, label, color in COST_ENERGY:
            heights = []
            for ds in DATASETS:
                sub  = [r for r in recs if r.get("dataset") == ds]
                vals = [float(r.get(col, 0) or 0) for r in sub]
                mean = float(np.mean(vals)) if vals else 0.0
                # log10 + 1 para incluir zeros visivelmente
                heights.append(np.log10(mean + 1))
            heights = np.array(heights)

            ax.bar(
                x_base + offset,
                heights,
                bottom=bottoms,
                width=width * 0.92,
                color=color,
                alpha=0.82,
                zorder=3,
                label=label if i == 0 else "_nolegend_",
            )
            bottoms += heights

        # Label do algoritmo abaixo das barras
        for j in range(n_ds):
            ax.text(
                x_base[j] + offset, -0.15,
                ALGO_LABELS.get(algo, algo),
                ha="center", va="top", fontsize=7, rotation=45, color="#333333",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel("log₁₀(custo + 1)")
    ax.set_title("Energia Real E_real (J)\n(escala log₁₀)", fontweight="bold")
    ax2.set_title("Custo Quântico Q_inf + Q_train\n(escala log₁₀ | só algoritmos quânticos)",                  fontweight="bold")
    ax.set_ylim(-0.8, None)
    handles = [mpatches.Patch(color=c, label=l, alpha=0.82)
               for _, l, c in COST_ENERGY]
    ax.legend(handles=handles, loc="upper left", fontsize=9)


    # ADICIONAR após o primeiro loop (que desenha no ax):
    q_algos      = [a for a in QUANTUM_ALGOS if a in data]
    n_q          = len(q_algos)
    width_q      = 0.65 / max(n_q, 1)

    for i, algo in enumerate(q_algos):
        recs     = data[algo]
        bottoms  = np.zeros(n_ds)
        offset   = (i - n_q / 2 + 0.5) * width_q

        for col, label, color in COST_QUANTUM:
            heights = []
            for ds in DATASETS:
                sub  = [r for r in recs if r.get("dataset") == ds]
                vals = [float(r.get(col, 0) or 0) for r in sub]
                mean = float(np.mean(vals)) if vals else 0.0
                heights.append(np.log10(mean + 1))
            heights = np.array(heights)

            ax2.bar(
                x_base + offset,
                heights,
                bottom=bottoms,
                width=width_q * 0.92,
                color=color,
                alpha=0.82,
                zorder=3,
                label=label if i == 0 else "_nolegend_",
            )
            bottoms += heights

        for j in range(n_ds):
            ax2.text(
                x_base[j] + offset, -0.15,
                ALGO_LABELS.get(algo, algo),
                ha="center", va="top", fontsize=7, rotation=45, color="#333333",
            )

    ax2.set_xticks(x_base)
    ax2.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax2.set_ylabel("log₁₀(custo + 1)")
    ax2.set_ylim(-0.8, None)

    handles_q = [mpatches.Patch(color=c, label=l, alpha=0.82) for _, l, c in COST_QUANTUM]
    ax2.legend(handles=handles_q, loc="upper left", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)

def _pareto_scatter(
    data: dict,
    cost_col: str,
    cost_label: str,
    path: Path,
    machine: str,
    log_x: bool = True,
) -> None:
    """
    Scatter AUC × custo com fronteira Pareto destacada.
    Uma subplot por dataset.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=False)

    LABEL_OFFSETS = {
        "VQC_origb":  ( 6,  6),
        "VQC_encb":   ( 6, -13),
        "QKernel":    ( 6,  6),
        "SVM_RBF":    (-52,  6),
        "SVM_LINEAR": (-52, -13),
    }

    for ax, ds in zip(axes, DATASETS):
        points = []
        for algo in _present_algos(data):
            sub = [r for r in data[algo] if r.get("dataset") == ds]
            if not sub:
                continue
            auc_m  = float(np.mean([float(r["auc"]) for r in sub if r.get("auc") is not None]))
            cost_m = float(np.mean([float(r.get(cost_col, 0) or 0) for r in sub]))
            points.append((algo, auc_m, cost_m))

        if not points:
            ax.set_title(DATASET_LABELS[ds], fontweight="bold")
            continue

        # Identificar fronteira Pareto
        n = len(points)
        dominated = [False] * n
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if (points[j][1] >= points[i][1] and
                    points[j][2] <= points[i][2] and
                    (points[j][1] > points[i][1] or points[j][2] < points[i][2])):
                    dominated[i] = True
                    break

        for k, (algo, auc_m, cost_m) in enumerate(points):
            is_pareto = not dominated[k]
            color  = ALGO_COLORS.get(algo, "#888888")
            marker = ALGO_MARKERS.get(algo, "o")
            x_val  = max(cost_m, 1e-6) if log_x else cost_m

            ax.scatter(
                x_val, auc_m,
                color=color, marker=marker, s=120,
                zorder=5, alpha=0.9,
                edgecolors="black" if is_pareto else "none",
                linewidths=1.8 if is_pareto else 0,
                label=ALGO_LABELS.get(algo, algo),
            )

            # Anotação de label
            ox, oy = LABEL_OFFSETS.get(algo, (6, 4))

            ax.annotate(
                ALGO_LABELS.get(algo, algo),
                (x_val, auc_m),
                textcoords="offset points", xytext=(ox, oy),
                fontsize=8, color=ALGO_COLORS.get(algo, "#333333"),
            )

        # Linha Pareto (conecta pontos não dominados por ordem de custo)
        pareto_pts = [(p[2], p[1]) for k, p in enumerate(points) if not dominated[k]]
        if len(pareto_pts) > 1:
            pareto_pts.sort()
            px = [max(p[0], 1e-6) if log_x else p[0] for p in pareto_pts]
            py = [p[1] for p in pareto_pts]
            ax.plot(px, py, color="#444444", linewidth=1.2, linestyle="--",
                    alpha=0.6, zorder=4)

        if log_x:
            ax.set_xscale("log")

        ax.set_xlabel(cost_label, fontsize=9)
        ax.set_ylabel("AUC Médio")
        ax.set_title(DATASET_LABELS[ds], fontweight="bold")
        ax.axhline(0.90, color="#999999", linestyle=":", linewidth=1.0, alpha=0.7)

    #fig.suptitle(
    #    f"Fronteira Pareto: AUC × {cost_label}\n"
    #    f"(borda preta = ponto Pareto | linha tracejada = fronteira)",
    #    fontsize=11, fontweight="bold", y=1.02,
    #)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3 — ESCALABILIDADE
# ─────────────────────────────────────────────────────────────────────────────

def plot_scalability(data: dict, out_dir: Path, machine: str) -> None:
    scale_dir = out_dir / "scalability"
    _qkernel_projection(data, scale_dir / f"qkernel_projection_{machine}.png", machine)
    _time_comparison(data,    scale_dir / f"time_comparison_{machine}.png",    machine)


def _qkernel_projection(data: dict, path: Path, machine: str) -> None:
    """
    Curva O(n²) de tempo projetado do QKernel vs tempo fixo do VQC.
    Ponto real do QKernel (n=200) marcado.
    """
    # Obter t_kernel observado (breast_cancer)
    qk_recs = [r for r in data.get("QKernel", [])
                if r.get("dataset") == "breast_cancer"]
    t_obs   = float(np.mean([
        float(r.get("time_kernel_sec") or r.get("elapsed_sec") or 0)
        for r in qk_recs
    ])) if qk_recs else 49246.0
    n_obs   = 200

    # VQC t_train (breast_cancer)
    vqc_recs = [r for r in data.get("VQC_origb", [])
                if r.get("dataset") == "breast_cancer"]
    t_vqc   = float(np.mean([
        float(r.get("time_train_sec") or 0)
        for r in vqc_recs
    ])) if vqc_recs else 10538.0

    n_range = np.linspace(50, 5000, 500)
    t_qk_proj = t_obs * (n_range / n_obs) ** 2
    t_vqc_line = np.full_like(n_range, t_vqc)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(n_range, t_qk_proj / 3600, color=ALGO_COLORS["QKernel"],
            linewidth=2.2, label="QKernel O(n²)")
    ax.plot(n_range, t_vqc_line / 3600, color=ALGO_COLORS["VQC_origb"],
            linewidth=2.0, linestyle="--", label="VQC origB (t_train fixo)")

    # Ponto observado QKernel
    ax.scatter(n_obs, t_obs / 3600, color=ALGO_COLORS["QKernel"],
               s=120, zorder=5, marker="o", edgecolors="black", linewidths=1.5,
               label=f"QKernel observado (n={n_obs}, {t_obs/3600:.1f}h)")

    # Linha de referência n=456 (breast_cancer completo)
    ax.axvline(456, color="#888888", linewidth=1.0, linestyle=":",
               label="n_train=456 (BC completo)")
    ax.axvline(200, color="#cccccc", linewidth=1.0, linestyle=":",
               label="n_train=200 (BC subamostra)")

    ax.set_xlabel("n_train")
    ax.set_ylabel("Tempo estimado (h)")
    ax.set_title("Projeção de Custo: QKernel O(n²) vs VQC\nBreast Cancer",
                 fontweight="bold")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _time_comparison(data: dict, path: Path, machine: str) -> None:
    """
    Boxplot de tempo de treino por algoritmo × dataset.
    QKernel usa time_kernel_sec; VQC usa time_train_sec; SVM usa time_train_sec.
    """
    algos = _present_algos(data)
    n_ds  = len(DATASETS)

    fig, axes = plt.subplots(1, n_ds, figsize=(13, 5), sharey=False)

    for ax, ds in zip(axes, DATASETS):
        groups = []
        labels = []
        colors = []

        for algo in algos:
            sub = [r for r in data[algo] if r.get("dataset") == ds]
            if not sub:
                continue
            # Selecionar métrica de tempo correta
            if algo == "QKernel":
                vals = [float(r.get("time_kernel_sec") or r.get("elapsed_sec") or 0)
                        for r in sub]
            else:
                vals = [float(r.get("time_train_sec") or r.get("elapsed_sec") or 0)
                        for r in sub]
            vals = [v for v in vals if v > 0]
            if not vals:
                continue
            groups.append(vals)
            labels.append(ALGO_LABELS.get(algo, algo))
            colors.append(ALGO_COLORS.get(algo, "#888888"))

        if not groups:
            ax.set_title(DATASET_LABELS[ds])
            continue

        bp = ax.boxplot(
            groups, patch_artist=True,
            medianprops={"color": "white", "linewidth": 2.0},
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
            whiskerprops={"linewidth": 1.2},
            capprops={"linewidth": 1.2},
            zorder=3,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)

        for i, vals in enumerate(groups, 1):
            ax.plot(i, np.mean(vals), marker="D", color="white",
                    markersize=5, zorder=5, markeredgecolor="#444", markeredgewidth=0.8)

        ax.set_yscale("log")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_title(DATASET_LABELS[ds], fontweight="bold")
        ax.set_ylabel("Tempo de Treino/Kernel (s, log)" if ds == DATASETS[0] else "")
        ax.grid(True, axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Tempo de Treino/Kernel por Algoritmo × Dataset\n"
                 "(QKernel = time_kernel_sec | VQC/SVM = time_train_sec)",
                 fontsize=11, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 4 — RUÍDO
# ─────────────────────────────────────────────────────────────────────────────

# Parâmetros FakeBrisbane, Espelho de noise_impact.BRISBANE_T2_US — manter sincronizado manualmente
BRISBANE_T2_US = {"q0": 49.43, "q1": 242.06, "q2": 245.57, "q3": 386.05}
T2_MIN_NS      = min(BRISBANE_T2_US.values()) * 1000

def plot_noise(data: dict, out_dir: Path, machine: str) -> None:
    noise_dir = out_dir / "noise"
    _circuit_depth_profile(data, noise_dir / f"circuit_depth_{machine}.png",  machine)
    _threshold_plot(data,        noise_dir / f"threshold_vqc_{machine}.png",  machine)
    _score_std_plot(data,        noise_dir / f"score_std_{machine}.png",       machine)
    _convergence_plot(data,      noise_dir / f"convergence_{machine}.png",     machine)
    _weights_delta_plot(data,    noise_dir / f"weights_delta_{machine}.png",   machine)


def _circuit_depth_profile(data: dict, path: Path, machine: str) -> None:
    """
    Barplot de profundidade de circuito com linha de risco de decoerência.
    Calcula t_circuit_ns e ratio t_circuit/T2_min.
    """
    GATE_TIME_ECR_NS = 660.0
    GATE_TIME_SX_NS  = 60.0

    depth_data = {}
    ratio_data = {}

    for algo in ["VQC_origb", "VQC_encb", "QKernel"]:
        recs = data.get(algo, [])
        if not recs:
            continue

        # Tentar obter profundidade
        depth_col = None
        for col in ("circuit_depth_compute_uncompute_approx", "circuit_depth"):
            vals = [float(r[col]) for r in recs
                    if col in r and r[col] is not None]
            if vals:
                depth_col = col
                break

        if depth_col is None:
            continue

        depths = [float(r[depth_col]) for r in recs
                  if r.get(depth_col) is not None]
        depth_mean = float(np.mean(depths))

        # Estimativa de tempo de circuito a partir de gate_counts
        gc_raw = None
        for gc_col in ("gate_counts_feature_map", "gate_counts"):
            candidates = [r[gc_col] for r in recs
                          if gc_col in r and r[gc_col] is not None]
            if candidates:
                gc_raw = candidates[0]
                break

        if gc_raw is not None:
            if isinstance(gc_raw, str):
                try:
                    gc_raw = ast.literal_eval(gc_raw)
                except Exception:
                    gc_raw = {}
            if isinstance(gc_raw, dict):
                gc = {k.lower(): v for k, v in gc_raw.items()}
                n_2q = gc.get("cx", 0) + gc.get("ecr", 0) + gc.get("cnot", 0)
                n_1q = sum(gc.get(g, 0) for g in
                           ["sx","h","x","rx","rz","p","rot"])
                t_ns = n_2q * GATE_TIME_ECR_NS + n_1q * GATE_TIME_SX_NS
            else:
                t_ns = depth_mean * (GATE_TIME_ECR_NS * 0.35 + GATE_TIME_SX_NS * 0.65)
        else:
            t_ns = depth_mean * (GATE_TIME_ECR_NS * 0.35 + GATE_TIME_SX_NS * 0.65)

        depth_data[algo] = depth_mean
        ratio_data[algo] = t_ns / T2_MIN_NS

    if not depth_data:
        print("  [WARN] Nenhum dado de circuit_depth — circuit_depth_profile ignorado.")
        return

    algos  = [a for a in ["VQC_origb", "VQC_encb", "QKernel"] if a in depth_data]
    depths = [depth_data[a] for a in algos]
    ratios = [ratio_data[a] for a in algos]

    depth_colors = {
        "VQC_origb": ALGO_COLORS["VQC_origb"],  # azul
        "VQC_encb":  ALGO_COLORS["VQC_encb"],   # verde
        "QKernel":   ALGO_COLORS["QKernel"],    # vermelho
    }
    colors = [depth_colors[a] for a in algos]
    labels = [ALGO_LABELS[a] for a in algos]
    hatches = {"VQC_origb": "//", "VQC_encb": "\\\\", "QKernel": "xx"}
    hatches = [hatches[a] for a in algos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4))

    # Subplot 1: profundidade
    bars = ax1.bar(labels, depths, color=colors, alpha=0.85, zorder=3, edgecolor="#333")
    for bar, d in zip(bars, depths):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{d:.0f}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Profundidade de Circuito (gates)", fontsize=9)
    ax1.set_title("Profundidade de Circuito", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")

    bar_colors = ["#D32F2F" if r > 0.10 else "#4CAF50" for r in ratios]
    bars2 = ax2.bar(labels, ratios, color=bar_colors, alpha=0.75, zorder=3,
                    hatch=hatches, edgecolor="#333333", linewidth=0.8)
    # Subplot 2: ratio t_circuit / T2_min
    ax2.axhline(0.10, color="#333333", linewidth=1.5, linestyle="--",
                label="Limiar risco (0.10)", alpha=0.8)
    for bar, r in zip(bars2, ratios):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.002, f"{r:.3f}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_ylabel(f"t_circuito / T2_min (T2_min={T2_MIN_NS:.0f}ns)")
    ax2.set_title(f"Risco de Decoerência\n(T2_mín = q0 = {BRISBANE_T2_US['q0']}µs)",
                  fontweight="bold", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")

    #_suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _threshold_plot(data: dict, path: Path, machine: str) -> None:
    """
    Scatter dos thresholds calibrados por fold para cada VQC × dataset.
    Linha em 0.5 indica o ponto de decisão neutro.
    """
    vqc_algos = [a for a in ["VQC_origb", "VQC_encb"] if a in data]
    if not vqc_algos:
        return

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 4.5), sharey=True)

    for ax, ds in zip(axes, DATASETS):
        for algo in vqc_algos:
            sub = [r for r in data[algo]
                   if r.get("dataset") == ds and r.get("threshold_used") is not None]
            if not sub:
                continue
            folds = [int(r.get("fold", i)) for i, r in enumerate(sub)]
            thrs  = [float(r["threshold_used"]) for r in sub]
            ax.scatter(folds, thrs,
                       color=ALGO_COLORS[algo], marker=ALGO_MARKERS[algo],
                       s=80, zorder=4, alpha=0.85,
                       label=ALGO_LABELS[algo])
            ax.plot(folds, thrs, color=ALGO_COLORS[algo],
                    linewidth=1.0, alpha=0.4, zorder=3)

        ax.axhline(0.5, color="#444444", linewidth=1.2, linestyle="--",
                   label="Limiar neutro (0.5)" if ds == DATASETS[0] else "_nolegend_")
        ax.axhline(0.0, color="#aaaaaa", linewidth=0.8, linestyle=":",
                   alpha=0.6)
        ax.set_xlabel("Fold")
        ax.set_title(DATASET_LABELS[ds], fontweight="bold")
        if ds == DATASETS[0]:
            ax.set_ylabel("Threshold Calibrado")
        if ds == DATASETS[0]:
            ax.legend(fontsize=9)

    fig.suptitle("Threshold Calibrado por Fold — VQC\n"
                 "(threshold < 0.5 indica compressão do espaço de saída ⟨Z₀⟩ pelo ruído)",
                 fontsize=11, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _score_std_plot(data: dict, path: Path, machine: str) -> None:
    """
    Grouped barplot de score_std_test e score_std_train por VQC × dataset.
    Bandas em [0.30, 0.70] — limiar heurístico.
    """
    vqc_algos = [a for a in ["VQC_origb", "VQC_encb"] if a in data]
    if not vqc_algos:
        return

    n_algos = len(vqc_algos)
    n_ds    = len(DATASETS)
    width   = 0.18
    x_base  = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(10, 5))

    styles = [
        ("score_std_test",  "sólido",    "solid",    0.85),
        ("score_std_train", "tracejado", (0,(5,4)),  0.65),
    ]

    legend_handles = []
    for i, algo in enumerate(vqc_algos):
        recs = data[algo]
        color = ALGO_COLORS[algo]
        for si, (col, style_lbl, ls, alpha_v) in enumerate(styles):
            vals_per_ds = []
            for ds in DATASETS:
                sub = [r for r in recs if r.get("dataset") == ds]
                v = [float(r[col]) for r in sub if col in r and r[col] is not None]
                vals_per_ds.append(float(np.mean(v)) if v else np.nan)

            offset = (i * len(styles) + si - n_algos * len(styles) / 2 + 0.5) * width
            bars = ax.bar(
                x_base + offset,
                vals_per_ds,
                width=width * 0.90,
                color=color,
                alpha=alpha_v,
                hatch="///" if si == 1 else "",
                edgecolor="#444" if si == 1 else "none",
                linewidth=0.8,
                zorder=3,
            )
            legend_handles.append(
                mpatches.Patch(facecolor=color, alpha=alpha_v,
                               hatch="///" if si == 1 else "",
                               label=f"{ALGO_LABELS[algo]} — {col.replace('score_std_', '')}",
                               edgecolor="#444" if si == 1 else "none")
            )

    # Bandas de referência
    ax.axhspan(0.0,  0.30, alpha=0.06, color="#D6604D", zorder=1)
    ax.axhspan(0.70, 1.0,  alpha=0.06, color="#D6604D", zorder=1)
    ax.axhline(0.30, color="#D6604D", linewidth=1.0, linestyle=":", alpha=0.6,
               label="Limiar inferior (0.30)")
    ax.axhline(0.70, color="#D6604D", linewidth=1.0, linestyle=":", alpha=0.6,
               label="Limiar superior (0.70)")

    ax.set_xticks(x_base)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel("score_std médio")
    ax.set_title("score_std (test e train) por VQC × Dataset\n"
                 "(hachura = train | sólido = test | [0.30–0.70] = intervalo esperado)",
                 fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.legend(handles=legend_handles + [
        mpatches.Patch(facecolor="#D6604D", alpha=0.1, label="Zona de risco"),
    ], fontsize=8, loc="upper right", ncol=2)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _parse_cost_history(val) -> list[float] | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, list):
        try:
            return [float(x) for x in val]
        except Exception:
            return None
    if isinstance(val, str):
        try:
            return [float(x) for x in json.loads(val)]
        except Exception:
            return None
    return None


def _convergence_plot(data: dict, path: Path, machine: str) -> None:
    """
    Curvas de convergência VQC (cost_history) por algoritmo × dataset.
    Linha = média dos folds; banda = ± std.
    Eixo x = época (cost_history tem 20 amostras → épocas 5, 10, ..., 100).
    """
    vqc_algos = [a for a in ["VQC_origb", "VQC_encb"] if a in data]
    if not vqc_algos:
        return

    # Verificar se cost_history está presente
    has_ch = any(
        any("cost_history" in r for r in data[a])
        for a in vqc_algos
    )
    if not has_ch:
        print("  [WARN] cost_history ausente — convergence_plot ignorado.")
        return

    fig, axes = plt.subplots(len(vqc_algos), len(DATASETS),
                             figsize=(13, 4 * len(vqc_algos)),
                             sharey="row", sharex=True)
    if len(vqc_algos) == 1:
        axes = [axes]

    for row_i, algo in enumerate(vqc_algos):
        for col_j, ds in enumerate(DATASETS):
            ax = axes[row_i][col_j]
            sub = [r for r in data[algo]
                   if r.get("dataset") == ds and "cost_history" in r]
            if not sub:
                ax.set_title(f"{ALGO_LABELS[algo]}\n{DATASET_LABELS[ds]}")
                continue

            histories = [_parse_cost_history(r["cost_history"])
                         for r in sub]
            histories = [h for h in histories if h is not None and len(h) >= 5]
            if not histories:
                continue

            # Alinhar tamanho (pegar o mínimo)
            min_len = min(len(h) for h in histories)
            histories = np.array([h[:min_len] for h in histories])
            epochs = np.arange(1, min_len + 1) * 5  # 1 amostra por 5 épocas

            mean_h = histories.mean(axis=0)
            std_h  = histories.std(axis=0)
            color  = ALGO_COLORS[algo]

            for fold_h in histories:
                ax.plot(epochs, fold_h, color=color, alpha=0.18, linewidth=0.8)
            ax.plot(epochs, mean_h, color=color, linewidth=2.2, zorder=4,
                    label="Média folds")
            ax.fill_between(epochs, mean_h - std_h, mean_h + std_h,
                            alpha=0.15, color=color, zorder=3)

            # Limiar de convergência (var últimas 5)
            ax.axvline(75, color="#888888", linewidth=0.8, linestyle=":",
                       alpha=0.6)

            title = f"{ALGO_LABELS[algo]}\n{DATASET_LABELS[ds]}"
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Época" if row_i == len(vqc_algos) - 1 else "")
            ax.set_ylabel("Loss" if col_j == 0 else "")
            ax.grid(True, alpha=0.2, linestyle="--")

    fig.suptitle("Convergência VQC — cost_history\n"
                 "(linha escura = média dos folds | banda = ± std | "
                 "linha cinza = época 75)",
                 fontsize=11, fontweight="bold", y=1.02)
    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


def _weights_delta_plot(data: dict, path: Path, machine: str) -> None:
    """
    Barplot de weights_delta_mean por VQC × dataset com barras de erro.
    """
    vqc_algos = [a for a in ["VQC_origb", "VQC_encb"] if a in data]
    if not vqc_algos:
        return

    has_wd = any(
        any("weights_delta_mean" in r for r in data[a])
        for a in vqc_algos
    )
    if not has_wd:
        print("  [WARN] weights_delta_mean ausente — weights_delta_plot ignorado.")
        return

    n_algos = len(vqc_algos)
    width   = 0.3
    x_base  = np.arange(len(DATASETS))

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, algo in enumerate(vqc_algos):
        means, stds = [], []
        for ds in DATASETS:
            sub = [r for r in data[algo] if r.get("dataset") == ds]
            vals = [float(r["weights_delta_mean"]) for r in sub
                    if r.get("weights_delta_mean") is not None]
            m = float(np.mean(vals)) if vals else np.nan
            s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            means.append(m)
            stds.append(s)

        offset = (i - n_algos / 2 + 0.5) * width
        ax.bar(
            x_base + offset, means,
            width=width * 0.90,
            color=ALGO_COLORS[algo], alpha=0.85,
            label=ALGO_LABELS[algo], zorder=3,
        )
        ax.errorbar(
            x_base + offset, means, yerr=stds,
            fmt="none", color="#333333", capsize=4, linewidth=1.2, zorder=4,
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel("weights_delta_mean médio (± std)")
    ax.set_title("Movimento do Otimizador VQC\n"
                 "weights_delta_mean = mean(|θ_final − θ_inicial|)",
                 fontweight="bold")
    ax.legend(fontsize=10)
    ax.axhline(0, color="#888888", linewidth=0.8, linestyle=":")

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 5 — MATRIZES DE CONFUSÃO
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion(data: dict, out_dir: Path, machine: str) -> None:
    """
    Matrizes de confusão por algoritmo × dataset.
    Usa o fold com mais registros (ou fold 4 como padrão).
    """
    conf_dir = out_dir / "confusion"

    for algo in _present_algos(data):
        for ds in DATASETS:
            sub = [r for r in data[algo]
                   if r.get("dataset") == ds
                   and r.get("y_test") is not None
                   and r.get("y_pred") is not None]
            if not sub:
                continue

            # Preferir fold 4 (último), fallback para o com mais amostras
            fold4 = [r for r in sub if r.get("fold") == 4]
            record = fold4[0] if fold4 else max(sub, key=lambda r: len(r.get("y_test", [])))

            y_test = np.array(record["y_test"])
            y_pred = np.array(record["y_pred"])

            classes = sorted(set(y_test) | set(y_pred))
            n_cls   = len(classes)
            cm      = np.zeros((n_cls, n_cls), dtype=int)
            for yt, yp in zip(y_test, y_pred):
                cm[int(yt)][int(yp)] += 1

            _draw_confusion(
                cm, classes,
                title=f"{ALGO_LABELS.get(algo, algo)} — {DATASET_LABELS[ds]}\n"
                      f"(fold {record.get('fold', '?')})",
                path=conf_dir / f"confusion_{algo}_{ds}_{machine}.png",
                machine=machine,
                color=ALGO_COLORS.get(algo, "#888888"),
            )


def _draw_confusion(
    cm: np.ndarray,
    classes: list,
    title: str,
    path: Path,
    machine: str,
    color: str = "#2166AC",
) -> None:
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(4, n + 1), max(3.5, n + 0.5)))

    # Normalizar por linha para mostrar recall
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm /= row_sums

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    for i in range(n):
        for j in range(n):
            raw  = cm[i, j]
            norm = cm_norm[i, j]
            tc   = "white" if norm > 0.6 else "black"
            ax.text(j, i, f"{raw}\n({norm:.0%})",
                    ha="center", va="center",
                    fontsize=10, fontweight="bold", color=tc)

    cls_labels = [f"Classe {c}" for c in classes]
    ax.set_xticks(range(n))
    ax.set_xticklabels(cls_labels, rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(cls_labels)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall por classe", fontsize=9)

    _suptitle(fig, machine)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--json_dir", required=True,
        help="Diretório com os JSONs de resultados",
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

    data, machine = load_jsons(json_dir)

    if args.machine:
        machine = args.machine

    if not data:
        sys.exit("[ERRO] Nenhum dado carregado. Verifique os JSONs.")

    print("── Seção 1 — Performance ───────────────────────────────────────────")
    plot_performance(data, out_dir, machine)

    print("\n── Seção 2 — Custo ─────────────────────────────────────────────────")
    plot_cost(data, out_dir, machine)

    print("\n── Seção 3 — Escalabilidade ────────────────────────────────────────")
    plot_scalability(data, out_dir, machine)

    print("\n── Seção 4 — Ruído NISQ ────────────────────────────────────────────")
    plot_noise(data, out_dir, machine)

    print("\n── Seção 5 — Matrizes de Confusão ──────────────────────────────────")
    plot_confusion(data, out_dir, machine)

    total = list(out_dir.rglob("*.png"))
    print(f"\n🎉 Todos os plots salvos em: {out_dir}")
    print(f"   {len(total)} figuras geradas:")
    for f in sorted(total):
        print(f"  {f.relative_to(out_dir)}")


if __name__ == "__main__":
    main()
