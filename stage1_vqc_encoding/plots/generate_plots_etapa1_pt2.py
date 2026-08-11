"""
generate_plots_etapa1_pt2.py — TCC QML | Etapa 1 — Parte 2
===========================================================
Complementa generate_plots_etapa1.py com:

  1. Deltas de accuracy por par (blocos A, B, C)
     — barplot delta (B - A) por noise_level
     — anotação de significância via t pareado on-the-fly
     — pareamento por (dataset, fold, noise_level)

  2. Tempo de treino × noise_level (lineplot)
     — por encoding (4 curvas: origa, origb, enca, encb)
     — por prep     (2 curvas: minmax, qu_prep)
     — estatística: média ± 1 DP  (consistente com Etapa 1)

Estrutura de saída:
  artifacts/
    deltas/
      delta_bloco_a_rxry_{prep}_{machine}_{nq}.png
      delta_bloco_a_rxrz_{prep}_{machine}_{nq}.png
      delta_bloco_b_sem_reupload_{prep}_{machine}_{nq}.png
      delta_bloco_b_com_reupload_{prep}_{machine}_{nq}.png
      delta_bloco_c_{enc}_{machine}_{nq}.png   (× 4 encodings)
    tempo/
      train_noise_por_encoding_{machine}_{nq}.png
      train_noise_por_prep_{machine}_{nq}.png

Uso:
    python3 stage1_vqc_encoding/plots/generate_plots_etapa1_pt2.py \
        --json_dir stage1_vqc_encoding/results \
        --out_dir stage1_vqc_encoding/plots

    Opções:
      --json_dir  DIR   Diretório com os JSONs (obrigatório)
      --out_dir   DIR   Diretório raiz de saída (padrão: artifacts)
      --machine   STR   Nome da máquina para label (padrão: inferido do JSON)
      --alpha     FLOAT Nível de significância (padrão: 0.05)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSON_DIR = ROOT_DIR / "results"
DEFAULT_OUT_DIR  = ROOT_DIR / "artifacts"

# ─────────────────────────────────────────────────────────────────────────────
# Estilo global acadêmico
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
# Constantes
# ─────────────────────────────────────────────────────────────────────────────

NOISE_LEVELS = [0.000, 0.001, 0.005, 0.010, 0.050]
NOISE_LABELS = ["0.000", "0.001", "0.005", "0.010", "0.050"]

ENC_COLORS = {
    "origa": "#2166AC",
    "origb": "#D6604D",
    "enca":  "#4DAC26",
    "encb":  "#8B4513",
}

PREP_COLORS = {
    "minmax":  "#E69F00",
    "qu_prep": "#56B4E9",
}

ENC_LABELS = {
    "origa": "RX+RY (sem re-upload)",
    "origb": "RX+RZ (sem re-upload)",
    "enca":  "RX+RY (com re-upload)",
    "encb":  "RX+RZ (com re-upload)",
}

PREP_LABELS = {
    "minmax":  "MinMax",
    "qu_prep": "qu_prep",
}

# Marcadores de significância — thresholds crescentes de rigor
# Chave  : símbolo exibido no gráfico
# Valor  : limiar de p-value (exclusivo, ou seja, p < limiar)
SIG_MARKERS: dict[str, float] = {
    "***": 0.001,
    "**":  0.010,
    "*":   0.050,
}


# ─────────────────────────────────────────────────────────────────────────────
# Normalização de encoding / prep
# ─────────────────────────────────────────────────────────────────────────────

def _norm_enc(raw: str) -> str:
    k = raw.lower().strip().replace("-", "").replace("_", "")
    return {
        "origa": "origa", "origina": "origa", "original": "origa",
        "origb": "origb", "originalb": "origb",
        "enca": "enca", "encodinga": "enca",
        "encb": "encb", "encodingb": "encb",
    }.get(k, k)


def _norm_prep(raw: str) -> str:
    return raw.lower().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento dos JSONs — apenas VQC
# ─────────────────────────────────────────────────────────────────────────────

def load_jsons(json_dir: Path) -> tuple[dict, str, str]:
    """
    Retorna:
        data[enc][prep] → list[dict]  (apenas algo_type == 'quantum')
        machine : str
        nq      : str  ex: "2q"
    """
    files = sorted(json_dir.rglob("results_*.json"))
    if not files:
        sys.exit(f"[ERRO] Nenhum JSON encontrado em '{json_dir}'.")

    data: dict = defaultdict(lambda: defaultdict(list))
    machine_name = "unknown"
    nq_val       = "?"

    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as fh:
                records = json.load(fh)
        except Exception as e:
            print(f"  [WARN] {fpath.name}: {e}", file=sys.stderr)
            continue

        vqc = [
            r for r in records
            if r.get("algo_type") == "quantum"
            and r.get("accuracy") is not None
        ]
        if not vqc:
            continue

        sample = vqc[0]
        enc  = _norm_enc(str(sample.get("encoding", "")))
        prep = _norm_prep(str(sample.get("prep", "")))

        if machine_name == "unknown":
            machine_name = str(sample.get("machine", "unknown")).lower()
        if nq_val == "?":
            nq_raw = sample.get("n_qubits")
            nq_val = f"{nq_raw}q" if nq_raw else "?"

        data[enc][prep].extend(vqc)
        print(f"  ✓ {fpath.name}  →  enc={enc} prep={prep}  ({len(vqc)} VQC)")

    print(f"\n  Máquina: {machine_name} | {nq_val}")
    print(f"  Encodings: {sorted(data.keys())}\n")

    return {k: dict(v) for k, v in data.items()}, machine_name, nq_val


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de persistência
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅  {path}")


def _suptitle(fig: plt.Figure, machine: str, nq: str) -> None:
    fig.suptitle(
        f"Máquina: {machine} | {nq}",
        fontsize=9, color="#777777", y=1.01,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cálculo de delta pareado por noise_level
# ─────────────────────────────────────────────────────────────────────────────

def _paired_delta(
    records_a: list[dict],
    records_b: list[dict],
    alpha: float = 0.05,
) -> list[dict]:
    """
    Para cada noise_level calcula:
        delta   = mean(acc_B − acc_A)      [média das diferenças pareadas]
        p_value via t-test pareado (scipy.stats.ttest_rel)
        cohen_d = mean(diff) / std(diff)
        sig_label: "***" / "**" / "*" / "ns"

    Pareamento por (dataset, fold, noise_level).

    Noise_levels com menos de 3 pares comuns não são testados;
    resultado marcado como sig_label="nd" e delta/p_value/cohen_d = NaN.
    Esses pontos são omitidos nos plots.
    """
    idx_a: dict[tuple, float] = {
        (r["dataset"], r["fold"], round(float(r["noise_level"]), 3)): r["accuracy"]
        for r in records_a
    }
    idx_b: dict[tuple, float] = {
        (r["dataset"], r["fold"], round(float(r["noise_level"]), 3)): r["accuracy"]
        for r in records_b
    }

    results = []
    for nl in NOISE_LEVELS:
        nl_r   = round(nl, 3)
        keys_a = {k for k in idx_a if k[2] == nl_r}
        keys_b = {k for k in idx_b if k[2] == nl_r}
        common = sorted(keys_a & keys_b)

        if len(common) < 3:
            results.append(dict(
                noise=nl, delta=np.nan, p_value=np.nan,
                cohen_d=np.nan, sig_label="nd", n=len(common),
            ))
            continue

        a_vals = np.array([idx_a[k] for k in common])
        b_vals = np.array([idx_b[k] for k in common])
        diff   = b_vals - a_vals
        delta  = float(np.mean(diff))

        _, p_value = stats.ttest_rel(b_vals, a_vals)
        p_value    = float(p_value)

        std_diff = float(np.std(diff, ddof=1))
        cohen_d  = delta / std_diff if std_diff > 0 else 0.0

        # Marcador de significância (do mais rigoroso para o menos)
        sig = "ns"
        for marker, thresh in SIG_MARKERS.items():
            if p_value < thresh:
                sig = marker
                break

        results.append(dict(
            noise=nl, delta=delta, p_value=p_value,
            cohen_d=cohen_d, sig_label=sig, n=len(common),
        ))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Plot de delta
# ─────────────────────────────────────────────────────────────────────────────

def _plot_delta(
    deltas: list[dict],
    label_a: str,
    label_b: str,
    color_pos: str,
    color_neg: str,
    title: str,
    path: Path,
    machine: str,
    nq: str,
    alpha: float = 0.05,
) -> None:
    """
    Barplot de delta (B − A) por noise_level.
    Barras preenchidas   = diferença significativa  (p < alpha)
    Barras semitransparentes com borda tracejada = não significativo
    Anotação: *** p<0.001 | ** p<0.01 | * p<0.05 | ns
    Cohen's d exibido como texto rotacionado sobre a barra (p < alpha).
    """
    from matplotlib.patches import Patch

    x           = np.arange(len(NOISE_LEVELS))
    delta_vals  = [d["delta"]     for d in deltas]
    sig_labels  = [d["sig_label"] for d in deltas]
    p_vals      = [d["p_value"]   for d in deltas]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (dv, sig, pv) in enumerate(zip(delta_vals, sig_labels, p_vals)):
        if np.isnan(dv):
            continue

        color     = color_pos if dv >= 0 else color_neg
        is_sig    = (not np.isnan(pv)) and (pv < alpha)
        edgecolor = color     if is_sig else "#888888"
        linestyle = "-"       if is_sig else "--"
        alpha_bar = 0.85      if is_sig else 0.45

        ax.bar(
            i, dv,
            color=color, alpha=alpha_bar,
            edgecolor=edgecolor, linewidth=1.3,
            linestyle=linestyle, zorder=3,
        )

        # Anotação de significância acima/abaixo da barra
        y_ann      = dv + (0.002 if dv >= 0 else -0.002)
        va         = "bottom" if dv >= 0 else "top"
        ann        = sig if sig not in ("ns", "nd") else "ns"
        color_ann  = "#222222" if is_sig else "#999999"
        ax.text(
            i, y_ann, ann,
            ha="center", va=va,
            fontsize=10,
            fontweight="bold" if is_sig else "normal",
            color=color_ann,
        )

    # Linha zero
    ax.axhline(0, color="#444444", linewidth=1.0, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(NOISE_LABELS, rotation=0)
    ax.set_xlabel("Nível de Ruído Depolarizante (p)")
    ax.set_ylabel(f"Δ Accuracy  ({label_b} − {label_a})")
    ax.set_title(title)

    # Legenda semântica
    legend_elements = [
        Patch(facecolor=color_pos, alpha=0.85, label=f"{label_b} melhor (Δ > 0)"),
        Patch(facecolor=color_neg, alpha=0.85, label=f"{label_a} melhor (Δ < 0)"),
        Patch(
            facecolor="#cccccc", alpha=0.5,
            label=f"não significativo (p ≥ {alpha})",
            linestyle="--", edgecolor="#888888", linewidth=1.3,
        ),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="best")

    # Cohen's d como texto rotacionado na barra (só quando significativo)
    for i, d in enumerate(deltas):
        if np.isnan(d["cohen_d"]):
            continue
        pv = d["p_value"]
        if not (np.isnan(pv)) and pv < alpha:
            ax.text(
                i, 0, f"d={d['cohen_d']:.2f}",
                ha="center", va="center", fontsize=7,
                color="#555555", rotation=90,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1),
            )

    _suptitle(fig, machine, nq)
    fig.tight_layout()
    _save(fig, path)


# ─────────────────────────────────────────────────────────────────────────────
# DELTAS — Bloco A (efeito do re-upload)
# ─────────────────────────────────────────────────────────────────────────────

def plot_deltas_bloco_a(
    data: dict, out_dir: Path,
    machine: str, nq: str, alpha: float,
) -> None:
    """
    A1: origa vs enca  (RX+RY — sem vs com re-upload)
    A2: origb vs encb  (RX+RZ — sem vs com re-upload)
    Uma figura por prep.
    """
    out = out_dir / "deltas"

    for prep in ["minmax", "qu_prep"]:
        prep_lbl = PREP_LABELS[prep]

        # A1 — RX+RY
        rec_a = data.get("origa", {}).get(prep, [])
        rec_b = data.get("enca",  {}).get(prep, [])
        if not rec_a or not rec_b:
            print(f"  [WARN] Delta A1 ({prep}): sem dados para origa ou enca — pulado.")
        else:
            deltas = _paired_delta(rec_a, rec_b, alpha)
            _plot_delta(
                deltas,
                label_a=ENC_LABELS["origa"],
                label_b=ENC_LABELS["enca"],
                color_pos="#4DAC26",
                color_neg="#2166AC",
                title=(
                    f"Δ Accuracy — Re-upload RX+RY | Prep: {prep_lbl}\n"
                    f"Δ = com re-upload − sem re-upload"
                ),
                path=out / f"delta_bloco_a_rxry_{prep}_{machine}_{nq}.png",
                machine=machine, nq=nq, alpha=alpha,
            )

        # A2 — RX+RZ
        rec_a = data.get("origb", {}).get(prep, [])
        rec_b = data.get("encb",  {}).get(prep, [])
        if not rec_a or not rec_b:
            print(f"  [WARN] Delta A2 ({prep}): sem dados para origb ou encb — pulado.")
        else:
            deltas = _paired_delta(rec_a, rec_b, alpha)
            _plot_delta(
                deltas,
                label_a=ENC_LABELS["origb"],
                label_b=ENC_LABELS["encb"],
                color_pos="#8B4513",
                color_neg="#D6604D",
                title=(
                    f"Δ Accuracy — Re-upload RX+RZ | Prep: {prep_lbl}\n"
                    f"Δ = com re-upload − sem re-upload"
                ),
                path=out / f"delta_bloco_a_rxrz_{prep}_{machine}_{nq}.png",
                machine=machine, nq=nq, alpha=alpha,
            )


# ─────────────────────────────────────────────────────────────────────────────
# DELTAS — Bloco B (efeito do tipo de rotação)
# ─────────────────────────────────────────────────────────────────────────────

def plot_deltas_bloco_b(
    data: dict, out_dir: Path,
    machine: str, nq: str, alpha: float,
) -> None:
    """
    B1: origa vs origb  (sem re-upload — RX+RY vs RX+RZ)
    B2: enca  vs encb   (com re-upload — RX+RY vs RX+RZ)
    Uma figura por prep.
    """
    out = out_dir / "deltas"

    for prep in ["minmax", "qu_prep"]:
        prep_lbl = PREP_LABELS[prep]

        # B1 — sem re-upload
        rec_a = data.get("origa", {}).get(prep, [])
        rec_b = data.get("origb", {}).get(prep, [])
        if not rec_a or not rec_b:
            print(f"  [WARN] Delta B1 ({prep}): sem dados para origa ou origb — pulado.")
        else:
            deltas = _paired_delta(rec_a, rec_b, alpha)
            _plot_delta(
                deltas,
                label_a=ENC_LABELS["origa"],
                label_b=ENC_LABELS["origb"],
                color_pos="#D6604D",
                color_neg="#2166AC",
                title=(
                    f"Δ Accuracy — Tipo de Rotação (sem re-upload) | Prep: {prep_lbl}\n"
                    f"Δ = RX+RZ − RX+RY"
                ),
                path=out / f"delta_bloco_b_sem_reupload_{prep}_{machine}_{nq}.png",
                machine=machine, nq=nq, alpha=alpha,
            )

        # B2 — com re-upload
        rec_a = data.get("enca", {}).get(prep, [])
        rec_b = data.get("encb", {}).get(prep, [])
        if not rec_a or not rec_b:
            print(f"  [WARN] Delta B2 ({prep}): sem dados para enca ou encb — pulado.")
        else:
            deltas = _paired_delta(rec_a, rec_b, alpha)
            _plot_delta(
                deltas,
                label_a=ENC_LABELS["enca"],
                label_b=ENC_LABELS["encb"],
                color_pos="#8B4513",
                color_neg="#4DAC26",
                title=(
                    f"Δ Accuracy — Tipo de Rotação (com re-upload) | Prep: {prep_lbl}\n"
                    f"Δ = RX+RZ − RX+RY"
                ),
                path=out / f"delta_bloco_b_com_reupload_{prep}_{machine}_{nq}.png",
                machine=machine, nq=nq, alpha=alpha,
            )


# ─────────────────────────────────────────────────────────────────────────────
# DELTAS — Bloco C (efeito do pré-processamento)
# ─────────────────────────────────────────────────────────────────────────────

def plot_deltas_bloco_c(
    data: dict, out_dir: Path,
    machine: str, nq: str, alpha: float,
) -> None:
    """
    C1–C4: minmax vs qu_prep por encoding (origa, origb, enca, encb)
    """
    out = out_dir / "deltas"

    for idx, enc in enumerate(["origa", "origb", "enca", "encb"], start=1):
        rec_a = data.get(enc, {}).get("minmax",  [])
        rec_b = data.get(enc, {}).get("qu_prep", [])

        if not rec_a or not rec_b:
            print(f"  [WARN] Delta C{idx}: sem dados para enc={enc} — pulado.")
            continue

        deltas  = _paired_delta(rec_a, rec_b, alpha)
        enc_lbl = ENC_LABELS[enc]
        _plot_delta(
            deltas,
            label_a=PREP_LABELS["minmax"],
            label_b=PREP_LABELS["qu_prep"],
            color_pos="#56B4E9",
            color_neg="#E69F00",
            title=(
                f"Δ Accuracy — Pré-processamento | {enc_lbl}\n"
                f"Δ = qu_prep − minmax"
            ),
            path=out / f"delta_bloco_c_{enc}_{machine}_{nq}.png",
            machine=machine, nq=nq, alpha=alpha,
        )


# ─────────────────────────────────────────────────────────────────────────────
# LINEPLOT — Tempo de treino × noise_level
# Estatística: média ± 1 DP  (consistente com a Etapa 1)
# ─────────────────────────────────────────────────────────────────────────────

def _train_stats_by_noise(records: list[dict]) -> dict[float, dict]:
    """
    Calcula média e desvio-padrão de time_train_sec por noise_level.

    Retorna para cada nível:
        mean : média aritmética
        std  : desvio-padrão amostral (ddof=1)
        n    : número de observações
    """
    groups: dict[float, list[float]] = defaultdict(list)
    for r in records:
        if "time_train_sec" not in r:
            continue
        nl = round(float(r["noise_level"]), 3)
        groups[nl].append(float(r["time_train_sec"]))

    result = {}
    for nl in NOISE_LEVELS:
        vals = groups.get(nl, [])
        if not vals:
            result[nl] = dict(mean=np.nan, std=np.nan, n=0)
            continue
        arr = np.array(vals)
        result[nl] = dict(
            mean=float(np.mean(arr)),
            std=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            n=len(arr),
        )
    return result


def _draw_train_noise_curve(
    ax: plt.Axes,
    records: list[dict],
    label: str,
    color: str,
    linestyle: str | tuple = "solid",
    marker: str = "o",
) -> None:
    """
    Desenha curva média ± 1 DP de time_train_sec × noise_level.
    A banda representa ± 1 desvio-padrão amostral.
    """
    x_pos  = np.arange(len(NOISE_LEVELS))
    st     = _train_stats_by_noise(records)

    y_mean = np.array([st[nl]["mean"] for nl in NOISE_LEVELS])
    y_std  = np.array([st[nl]["std"]  for nl in NOISE_LEVELS])

    valid = ~np.isnan(y_mean)
    if not valid.any():
        return

    ax.plot(
        x_pos[valid], y_mean[valid],
        color=color, linewidth=2.0, linestyle=linestyle,
        marker=marker, markersize=6, label=label, zorder=3,
    )
    ax.fill_between(
        x_pos[valid],
        (y_mean - y_std)[valid],
        (y_mean + y_std)[valid],
        alpha=0.15, color=color, zorder=2,
    )


def plot_train_noise_por_encoding(
    data: dict, out_dir: Path,
    machine: str, nq: str,
) -> None:
    """
    Lineplot média(time_train_sec) ± 1 DP × noise_level.
    4 curvas: origa, origb, enca, encb (marginalizado sobre prep).
    """
    encs    = ["origa", "origb", "enca", "encb"]
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for enc, marker in zip(encs, markers):
        records = [r for p in data.get(enc, {}).values() for r in p]
        if not records:
            continue
        _draw_train_noise_curve(
            ax, records,
            label=ENC_LABELS[enc],
            color=ENC_COLORS[enc],
            marker=marker,
        )

    ax.set_xticks(np.arange(len(NOISE_LEVELS)))
    ax.set_xticklabels(NOISE_LABELS, rotation=0)
    ax.set_xlabel("Nível de Ruído Depolarizante (p)")
    ax.set_ylabel("Tempo de Treino — Média (s)\n(banda = ± 1 DP)")
    ax.set_title("Tempo de Treino × Nível de Ruído\npor Encoding")
    ax.legend(loc="upper left", fontsize=9)

    _suptitle(fig, machine, nq)
    fig.tight_layout()
    _save(fig, out_dir / "tempo" / f"train_noise_por_encoding_{machine}_{nq}.png")


def plot_train_noise_por_prep(
    data: dict, out_dir: Path,
    machine: str, nq: str,
) -> None:
    """
    Lineplot média(time_train_sec) ± 1 DP × noise_level.
    2 curvas: minmax, qu_prep (marginalizado sobre encoding).
    """
    linestyles: dict[str, str | tuple] = {
        "minmax":  (0, (5, 4)),
        "qu_prep": "solid",
    }
    markers = {"minmax": "s", "qu_prep": "o"}

    fig, ax = plt.subplots(figsize=(8, 5))

    for prep in ["minmax", "qu_prep"]:
        records = [r for enc in data.values() for r in enc.get(prep, [])]
        if not records:
            continue
        _draw_train_noise_curve(
            ax, records,
            label=PREP_LABELS[prep],
            color=PREP_COLORS[prep],
            linestyle=linestyles[prep],
            marker=markers[prep],
        )

    ax.set_xticks(np.arange(len(NOISE_LEVELS)))
    ax.set_xticklabels(NOISE_LABELS, rotation=0)
    ax.set_xlabel("Nível de Ruído Depolarizante (p)")
    ax.set_ylabel("Tempo de Treino — Média (s)\n(banda = ± 1 DP)")
    ax.set_title("Tempo de Treino × Nível de Ruído\npor Pré-processamento")
    ax.legend(loc="upper left", fontsize=9)

    _suptitle(fig, machine, nq)
    fig.tight_layout()
    _save(fig, out_dir / "tempo" / f"train_noise_por_prep_{machine}_{nq}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json_dir", default=str(DEFAULT_JSON_DIR),
                   help="Diretório com os JSONs de resultados")
    p.add_argument("--machine", default=None,
                   help="Nome da máquina para label (padrão: inferido do JSON)")
    p.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR),
                   help="Diretório de saída (padrão: artifacts/)")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="Nível de significância para t pareado (padrão: 0.05)")
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    json_dir = Path(args.json_dir).expanduser().resolve()
    out_dir  = Path(args.out_dir).expanduser().resolve()

    print(f"📂 JSON dir : {json_dir}")
    print(f"📊 Output   : {out_dir}")
    print(f"   α        : {args.alpha}\n")

    data, machine, nq = load_jsons(json_dir)

    if args.machine:
        machine = args.machine

    if not data:
        sys.exit("[ERRO] Nenhum dado VQC carregado.")

    print("── Deltas Bloco A — Re-upload ──────────────────────────────────────")
    plot_deltas_bloco_a(data, out_dir, machine, nq, args.alpha)

    print("\n── Deltas Bloco B — Tipo de Rotação ───────────────────────────────")
    plot_deltas_bloco_b(data, out_dir, machine, nq, args.alpha)

    print("\n── Deltas Bloco C — Pré-processamento ─────────────────────────────")
    plot_deltas_bloco_c(data, out_dir, machine, nq, args.alpha)

    print("\n── Tempo de Treino × Noise — por Encoding ─────────────────────────")
    plot_train_noise_por_encoding(data, out_dir, machine, nq)

    print("\n── Tempo de Treino × Noise — por Prep ─────────────────────────────")
    plot_train_noise_por_prep(data, out_dir, machine, nq)

    total     = list(out_dir.rglob("*.png"))
    new_files = [f for f in total if "deltas" in str(f) or "train_noise" in str(f)]
    print(f"\n🎉 {len(new_files)} figuras novas geradas em: {out_dir}")
    for f in sorted(new_files):
        print(f"  {f.relative_to(out_dir)}")


if __name__ == "__main__":
    main()