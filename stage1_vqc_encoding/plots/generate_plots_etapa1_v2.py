"""
generate_plots_etapa1.py — TCC QML | Etapa 1
=============================================
Lê JSONs brutos de resultados e gera plots isolados por hipótese.

Estrutura de saída:
  artifacts/
    bloco_a/   — efeito do re-upload
    bloco_b/   — efeito do tipo de rotação
    bloco_c/   — efeito do pré-processamento

Uso:
python3 stage1_vqc_encoding/plots/generate_plots_etapa1_v2.py

Ou, especificando os diretórios:
python3 stage1_vqc_encoding/plots/generate_plots_etapa1_v2.py \
    --json_dir stage1_vqc_encoding/results \
    --out_dir stage1_vqc_encoding/artifacts

Opções:
  --json_dir  DIR   Diretório com os JSONs (padrão: ./results)
  --out_dir   DIR   Raiz de saída (padrão: ./artifacts)
  --machine   STR   Nome da máquina para label (padrão: inferido do JSON)"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from scipy import stats as scipy_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSON_DIR = ROOT_DIR / "results"
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts"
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
# Paleta e mapeamentos semânticos
# ─────────────────────────────────────────────────────────────────────────────

# Cores por encoding — consistentes em todos os blocos
ENC_COLORS = {
    "origa": "#2166AC",   # azul escuro
    "origb": "#D6604D",   # vermelho alaranjado
    "enca":  "#4DAC26",   # verde
    "encb":  "#8B4513",   # marrom
}

# Cores por prep — usadas no bloco C
PREP_COLORS = {
    "minmax":  "#E69F00",
    "qu_prep": "#56B4E9",
}

# Linestyles por prep
PREP_LS = {
    "minmax":  (0, (5, 4)),  # dashed
    "qu_prep": "solid",
}

# Labels humanos para cada encoding
ENC_LABELS = {
    "origa": "RX+RY (sem re-upload)",
    "origb": "RX+RZ (sem re-upload)",
    "enca":  "RX+RY (com re-upload)",
    "encb":  "RX+RZ (com re-upload)",
}

# Labels humanos para prep
PREP_LABELS = {
    "minmax":  "MM",
    "qu_prep": "SSKMM",
}

NOISE_LEVELS = [0.000, 0.001, 0.005, 0.010, 0.050]
NOISE_LABELS = ["0.000", "0.001", "0.005", "0.010", "0.050"]

# Normalização de nomes de encoding vindos dos JSONs
def _norm_enc(raw: str) -> str:
    return raw.lower().strip().replace("-", "").replace("_", "")

ENC_NORM_MAP = {
    "origa": "origa",
    "origina": "origa",
    "original": "origa",
    "origb": "origb",
    "originalb": "origb",
    "enca": "enca",
    "encodinga": "enca",
    "encb": "encb",
    "encodingb": "encb",
}

def normalize_encoding(raw: str) -> str:
    k = _norm_enc(raw)
    return ENC_NORM_MAP.get(k, k)

def normalize_prep(raw: str) -> str:
    return raw.lower().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento dos JSONs
# ─────────────────────────────────────────────────────────────────────────────

def load_jsons(json_dir: Path) -> tuple[dict, str, str]:
    """
    Carrega todos os JSONs do diretório.

    Retorna:
        data  : dict[enc][prep] → list de registros VQC
        machine : nome da máquina (inferido do primeiro registro)
        nq    : "2q" ou "4q"
    """
    files = sorted(json_dir.rglob("results_*.json"))
    if not files:
        sys.exit(f"[ERRO] Nenhum JSON encontrado em '{json_dir}'.")

    data: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    machine_name = "unknown"
    nq_val = "?"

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
        enc  = normalize_encoding(str(sample.get("encoding", "")))
        prep = normalize_prep(str(sample.get("prep", "")))

        if machine_name == "unknown":
            machine_name = str(sample.get("machine", "unknown")).lower()
        if nq_val == "?":
            nq_raw = sample.get("n_qubits")
            nq_val = f"{nq_raw}q" if nq_raw else "?"

        data[enc][prep].extend(vqc)
        print(f"  ✓ {fpath.name}  →  enc={enc} prep={prep}  ({len(vqc)} registros VQC)")

    print(f"\n  Máquina: {machine_name} | {nq_val}")
    print(f"  Encodings encontrados: {sorted(data.keys())}")
    for enc in sorted(data.keys()):
        print(f"    {enc}: preps={sorted(data[enc].keys())}")
    print()

    return dict({k: dict(v) for k, v in data.items()}), machine_name, nq_val


# ─────────────────────────────────────────────────────────────────────────────
# Estatísticas
# ─────────────────────────────────────────────────────────────────────────────

def stats_by_noise(
    records: list[dict],
) -> dict[float, dict]:
    """
    Retorna para cada noise_level:
        mean, ci_lo, ci_hi, std, n
    IC 95% assintótico: mean ± 1.96 * std / sqrt(n)
    """
    groups: dict[float, list[float]] = defaultdict(list)
    for r in records:
        nl = round(float(r["noise_level"]), 3)
        groups[nl].append(float(r["accuracy"]))

    result = {}
    for nl in NOISE_LEVELS:
        vals = groups.get(nl, [])
        if not vals:
            result[nl] = dict(mean=np.nan, ci_lo=np.nan, ci_hi=np.nan, std=np.nan, n=0)
            continue
        arr  = np.array(vals)
        m    = float(np.mean(arr))
        s    = float(np.std(arr, ddof=1))
        n    = len(arr)
        margin = scipy_stats.t.interval(0.95, df=n - 1, loc=0, scale=s / np.sqrt(n))[1]
        result[nl] = dict(mean=m, ci_lo=m - margin, ci_hi=m + margin, std=s, n=n)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de plot
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅  {path}")


def _plot_two_curves(
    ax: plt.Axes,
    records_a: list[dict],
    records_b: list[dict],
    label_a: str,
    label_b: str,
    color_a: str,
    color_b: str,
    title: str,
    ylabel: str = "Accuracy Média (IC 95%)",
    ls_a: str | tuple = "solid",
    ls_b: str | tuple = "solid",
) -> None:
    """
    Plota duas curvas accuracy × noise_level com banda de IC 95%.
    Usado por todos os blocos (A, B, C) — apenas 2 curvas por figura.
    """
    # Eixo x categórico: posições inteiras igualmente espaçadas
    x_pos = np.arange(len(NOISE_LEVELS))

    for records, label, color in [
        (records_a, label_a, color_a),
        (records_b, label_b, color_b),
    ]:
        st = stats_by_noise(records)
        y_mean = np.array([st[nl]["mean"]  for nl in NOISE_LEVELS])
        y_lo   = np.array([st[nl]["ci_lo"] for nl in NOISE_LEVELS])
        y_hi   = np.array([st[nl]["ci_hi"] for nl in NOISE_LEVELS])

        valid = ~np.isnan(y_mean)
        if not valid.any():
            print(f"  [WARN] Sem dados para '{label}' — curva omitida.")
            continue

        ax.plot(
            x_pos[valid], y_mean[valid],
            color=color, linewidth=2.0,
            marker="o", markersize=6,
            label=label, zorder=3,
        )
        ax.fill_between(
            x_pos[valid], y_lo[valid], y_hi[valid],
            alpha=0.15, color=color, zorder=2,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(NOISE_LABELS, rotation=0)
    ax.set_xlabel("Nível de Ruído Depolarizante (p)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0.90, color="#888888", linestyle=":", linewidth=1.0,
               alpha=0.7, label="Ref. Acc = 0.90")

    # Ajuste dinâmico do eixo y
    all_lo, all_hi = [], []
    for records in[records_a, records_b]:
        st = stats_by_noise(records)
        for nl in NOISE_LEVELS:
            if not np.isnan(st[nl]["mean"]):
                all_lo.append(st[nl]["ci_lo"])
                all_hi.append(st[nl]["ci_hi"])

    if all_lo and all_hi:
        lo = max(0.0, min(all_lo) - 0.02)
        hi = min(1.01, max(all_hi) + 0.02)
        ax.set_ylim(lo, hi)

    ax.legend(loc="best")


def _make_fig(title_suptitle: str | None = None) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 5))
    if title_suptitle:
        fig.suptitle(title_suptitle, fontsize=10, color="#555555", y=1.01)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# BLOCO A — Efeito do Re-upload
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloco_a(
    data: dict,
    out_dir: Path,
    machine: str,
    nq: str,
) -> None:
    """
    A1: origa vs enca  (RX+RY — sem vs com re-upload)
    A2: origb vs encb  (RX+RZ — sem vs com re-upload)
    Uma figura por prep (minmax e qu_prep).
    """
    bloco = out_dir / "bloco_a"

    for prep in ["minmax", "qu_prep"]:
        prep_lbl = PREP_LABELS[prep]

        # A1 — RX+RY
        rec_a = data.get("origa", {}).get(prep, [])
        rec_b = data.get("enca",  {}).get(prep, [])
        if rec_a or rec_b:
            fig, ax = _make_fig(f"Máquina: {machine} | {nq} | prep: {prep_lbl}")
            _plot_two_curves(
                ax, rec_a, rec_b,
                label_a=ENC_LABELS["origa"],
                label_b=ENC_LABELS["enca"],
                color_a=ENC_COLORS["origa"],
                color_b=ENC_COLORS["enca"],
                title=f"Bloco A1 — Efeito do Re-upload (RX+RY)\nPrep: {prep_lbl}",
            )
            _save(fig, bloco / f"A1_reupload_rxry_{prep}_{machine}_{nq}.png")

        # A2 — RX+RZ
        rec_a = data.get("origb", {}).get(prep, [])
        rec_b = data.get("encb",  {}).get(prep, [])
        if rec_a or rec_b:
            fig, ax = _make_fig(f"Máquina: {machine} | {nq} | prep: {prep_lbl}")
            _plot_two_curves(
                ax, rec_a, rec_b,
                label_a=ENC_LABELS["origb"],
                label_b=ENC_LABELS["encb"],
                color_a=ENC_COLORS["origb"],
                color_b=ENC_COLORS["encb"],
                title=f"Bloco A2 — Efeito do Re-upload (RX+RZ)\nPrep: {prep_lbl}",
            )
            _save(fig, bloco / f"A2_reupload_rxrz_{prep}_{machine}_{nq}.png")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCO B — Efeito do Tipo de Rotação
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloco_b(
    data: dict,
    out_dir: Path,
    machine: str,
    nq: str,
) -> None:
    """
    B1: origa vs origb  (sem re-upload — RX+RY vs RX+RZ)
    B2: enca  vs encb   (com re-upload — RX+RY vs RX+RZ)
    Uma figura por prep.
    """
    bloco = out_dir / "bloco_b"

    for prep in ["minmax", "qu_prep"]:
        prep_lbl = PREP_LABELS[prep]

        # B1 — sem re-upload
        rec_a = data.get("origa", {}).get(prep, [])
        rec_b = data.get("origb", {}).get(prep, [])
        if rec_a or rec_b:
            fig, ax = _make_fig(f"Máquina: {machine} | {nq} | prep: {prep_lbl}")
            _plot_two_curves(
                ax, rec_a, rec_b,
                label_a=ENC_LABELS["origa"],
                label_b=ENC_LABELS["origb"],
                color_a=ENC_COLORS["origa"],
                color_b=ENC_COLORS["origb"],
                title=f"Bloco B1 — Tipo de Rotação (sem re-upload)\nPrep: {prep_lbl}",
            )
            _save(fig, bloco / f"B1_rotation_sem_reupload_{prep}_{machine}_{nq}.png")

        # B2 — com re-upload
        rec_a = data.get("enca", {}).get(prep, [])
        rec_b = data.get("encb", {}).get(prep, [])
        if rec_a or rec_b:
            fig, ax = _make_fig(f"Máquina: {machine} | {nq} | prep: {prep_lbl}")
            _plot_two_curves(
                ax, rec_a, rec_b,
                label_a=ENC_LABELS["enca"],
                label_b=ENC_LABELS["encb"],
                color_a=ENC_COLORS["enca"],
                color_b=ENC_COLORS["encb"],
                title=f"Bloco B2 — Tipo de Rotação (com re-upload)\nPrep: {prep_lbl}",
            )
            _save(fig, bloco / f"B2_rotation_com_reupload_{prep}_{machine}_{nq}.png")


# ─────────────────────────────────────────────────────────────────────────────
# BLOCO C — Efeito do Pré-processamento
# ─────────────────────────────────────────────────────────────────────────────

def plot_bloco_c(
    data: dict,
    out_dir: Path,
    machine: str,
    nq: str,
) -> None:
    """
    C1: origa_minmax vs origa_qu_prep
    C2: origb_minmax vs origb_qu_prep
    C3: enca_minmax  vs enca_qu_prep
    C4: encb_minmax  vs encb_qu_prep
    """
    bloco = out_dir / "bloco_c"

    for idx, enc in enumerate(["origa", "origb", "enca", "encb"], start=1):
        rec_minmax  = data.get(enc, {}).get("minmax",  [])
        rec_qu_prep = data.get(enc, {}).get("qu_prep", [])

        if not rec_minmax and not rec_qu_prep:
            print(f"  [WARN] Bloco C{idx}: sem dados para enc={enc} — pulado.")
            continue

        enc_lbl = ENC_LABELS[enc]
        fig, ax = _make_fig(f"Máquina: {machine} | {nq} | encoding: {enc_lbl}")
        _plot_two_curves(
            ax, rec_minmax, rec_qu_prep,
            label_a=PREP_LABELS["minmax"],
            label_b=PREP_LABELS["qu_prep"],
            color_a=PREP_COLORS["minmax"],
            color_b=PREP_COLORS["qu_prep"],
            title=f"Bloco C{idx} — Efeito do Pré-processamento\n{enc_lbl}",
        )
        _save(fig, bloco / f"C{idx}_prep_{enc}_{machine}_{nq}.png")


# ─────────────────────────────────────────────────────────────────────────────
# HEATMAPS — Accuracy por encoding × dataset
# ─────────────────────────────────────────────────────────────────────────────

DATASETS      = ["iris", "wine", "breast_cancer"]
DATASET_LABELS = {"iris": "Iris", "wine": "Wine", "breast_cancer": "Breast Cancer"}

# Paleta divergente para heatmap (branco no centro ~0.90)
HEATMAP_CMAP = "RdYlGn"


def _acc_matrix(
    records_list: list[list[dict]],
    row_labels: list[str],
) -> np.ndarray:
    """
    Monta matriz (n_encodings × n_datasets) de accuracy média.
    records_list: lista de listas de registros, uma por encoding (linha).
    """
    mat = np.full((len(row_labels), len(DATASETS)), np.nan)
    for i, records in enumerate(records_list):
        for j, ds in enumerate(DATASETS):
            vals = [r["accuracy"] for r in records if r.get("dataset") == ds]
            if vals:
                mat[i, j] = float(np.mean(vals))
    return mat


def _plot_heatmap(
    mat: np.ndarray,
    row_labels: list[str],
    title: str,
    path: Path,
    machine: str,
    nq: str,
    subtitle: str = "",
) -> None:
    col_labels = [DATASET_LABELS[d] for d in DATASETS]
    n_rows = len(row_labels)

    fig, ax = plt.subplots(figsize=(6, 2.2 + 0.7 * n_rows))

    # Limites centrados em torno da faixa real dos dados
    vmin = max(0.70, float(np.nanmin(mat)) - 0.02)
    vmax = min(1.00, float(np.nanmax(mat)) + 0.02)

    im = ax.imshow(mat, cmap=HEATMAP_CMAP, vmin=vmin, vmax=vmax, aspect="auto")

    # Anotações numéricas em cada célula
    for i in range(n_rows):
        for j in range(len(DATASETS)):
            val = mat[i, j]
            if np.isnan(val):
                continue
            text_color = "black" if 0.3 < (val - vmin) / (vmax - vmin) < 0.85 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=text_color)

    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_xlabel("Dataset", fontsize=11)
    ax.set_ylabel("Encoding", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=25)

    if subtitle:
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9, color="#555555")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Accuracy Média", fontsize=9)

    # Linha de referência 0.90 na colorbar
    cbar.ax.axhline((0.90 - vmin) / (vmax - vmin), color="gray",
                    linewidth=1.2, linestyle=":", alpha=0.8)

    fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9,
                 color="#777777", y=1.01)
    fig.tight_layout()
    _save(fig, path)


def plot_heatmaps(
    data: dict,
    out_dir: Path,
    machine: str,
    nq: str,
) -> None:
    """
    4 heatmaps de accuracy encoding × dataset:
      H1 — prep=minmax  (todos os encodings)
      H2 — prep=qu_prep (todos os encodings)
      H3 — sem re-upload: origa, origb (ambas as preps)
      H4 — com re-upload: enca, encb   (ambas as preps)
    """
    out = out_dir / "heatmaps"
    encs_all  = ["origa", "origb", "enca", "encb"]
    encs_orig = ["origa", "origb"]
    encs_enc  = ["enca",  "encb"]

    enc_row_labels = {
        "origa": "RX+RY\nsem re-upload",
        "origb": "RX+RZ\nsem re-upload",
        "enca":  "RX+RY\ncom re-upload",
        "encb":  "RX+RZ\ncom re-upload",
    }

    # H1 — minmax
    records_h1 = [
        [r for p in ["minmax"] for r in data.get(enc, {}).get(p, [])]
        for enc in encs_all
    ]
    _plot_heatmap(
        _acc_matrix(records_h1, encs_all),
        row_labels=[enc_row_labels[e] for e in encs_all],
        title="Accuracy por Encoding × Dataset\nPré-processamento: MM",
        path=out / f"heatmap_minmax_{machine}_{nq}.png",
        machine=machine, nq=nq,
        subtitle="Média sobre folds e noise_levels",
    )

    # H2 — qu_prep
    records_h2 = [
        [r for p in ["qu_prep"] for r in data.get(enc, {}).get(p, [])]
        for enc in encs_all
    ]
    _plot_heatmap(
        _acc_matrix(records_h2, encs_all),
        row_labels=[enc_row_labels[e] for e in encs_all],
        title="Accuracy por Encoding × Dataset\nPré-processamento: SSKMM",
        path=out / f"heatmap_qu_prep_{machine}_{nq}.png",
        machine=machine, nq=nq,
        subtitle="Média sobre folds e noise_levels",
    )

    # H3 — sem re-upload (origa + origb, ambas as preps)
    records_h3 = [
        [r for p in ["minmax", "qu_prep"] for r in data.get(enc, {}).get(p, [])]
        for enc in encs_orig
    ]
    _plot_heatmap(
        _acc_matrix(records_h3, encs_orig),
        row_labels=[enc_row_labels[e] for e in encs_orig],
        title="Accuracy por Encoding × Dataset\nSem Re-upload",
        path=out / f"heatmap_sem_reupload_{machine}_{nq}.png",
        machine=machine, nq=nq,
        subtitle="Média sobre folds, noise_levels e preps",
    )

    # H4 — com re-upload (enca + encb, ambas as preps)
    records_h4 = [
        [r for p in ["minmax", "qu_prep"] for r in data.get(enc, {}).get(p, [])]
        for enc in encs_enc
    ]
    _plot_heatmap(
        _acc_matrix(records_h4, encs_enc),
        row_labels=[enc_row_labels[e] for e in encs_enc],
        title="Accuracy por Encoding × Dataset\nCom Re-upload",
        path=out / f"heatmap_com_reupload_{machine}_{nq}.png",
        machine=machine, nq=nq,
        subtitle="Média sobre folds, noise_levels e preps",
    )


# ─────────────────────────────────────────────────────────────────────────────
# BOXPLOTS DE TEMPO
# ─────────────────────────────────────────────────────────────────────────────

TIME_METRICS = {
    "time_train_sec":      "Tempo de Treino (s)",
    "time_predict_sec":    "Tempo de Predição (s)",
    "time_preprocess_sec": "Tempo de Pré-processamento (s)",
    "elapsed_sec":         "Tempo Total (s)",
}

# Cores para ruído (train estratificado)
NOISE_COLORS = {
    "limpo":   "#2166AC",   # noise == 0.0
    "ruidoso": "#D6604D",   # noise > 0.0
}

ENC_DISPLAY = {
    "origa": "RX+RY\nsem re-up.",
    "origb": "RX+RZ\nsem re-up.",
    "enca":  "RX+RY\ncom re-up.",
    "encb":  "RX+RZ\ncom re-up.",
}

REUPLOAD_DISPLAY = {
    "sem": "Sem Re-upload\n(origa + origb)",
    "com": "Com Re-upload\n(enca + encb)",
}


def _flat_records(data: dict) -> list[dict]:
    """Achata todos os registros VQC do dicionário data[enc][prep]."""
    out = []
    for enc_dict in data.values():
        for records in enc_dict.values():
            out.extend(records)
    return out


def _boxplot_groups(
    ax: plt.Axes,
    groups: dict[str, list[float]],
    colors: list[str],
    title: str,
    ylabel: str,
    rotation: int = 0,
) -> None:
    """Boxplot genérico: grupos → lista de valores, uma cor por grupo."""
    keys = list(groups.keys())
    vals = [groups[k] for k in keys]

    bp = ax.boxplot(
        vals,
        patch_artist=True,
        notch=False,
        widths=0.5,
        medianprops={"color": "white", "linewidth": 2.2},
        flierprops={"marker": "o", "markersize": 3,
                    "alpha": 0.35, "linestyle": "none"},
        whiskerprops={"linewidth": 1.3},
        capprops={"linewidth": 1.3},
        zorder=3,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    # Média como diamante branco
    for i, v in enumerate(vals, 1):
        ax.plot(i, np.mean(v), marker="D", color="white",
                markersize=5, zorder=5,
                markeredgecolor="#444", markeredgewidth=0.8)

    ax.set_xticks(range(1, len(keys) + 1))
    ax.set_xticklabels(keys, fontsize=9, rotation=rotation, ha="center")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")


def _boxplot_train_estratificado(
    ax: plt.Axes,
    groups_limpo: dict[str, list[float]],
    groups_ruidoso: dict[str, list[float]],
    group_keys: list[str],
    xlabels: list[str],
    title: str,
) -> None:
    """
    Boxplot de time_train_sec estratificado por noise:
    Para cada grupo, dois boxes lado a lado (limpo vs ruidoso).
    """
    n      = len(group_keys)
    width  = 0.28
    x_base = np.arange(1, n + 1)

    for offset, noise_key, color, label in [
        (-width / 2, "limpo",   NOISE_COLORS["limpo"],   "noise = 0.000"),
        (+width / 2, "ruidoso", NOISE_COLORS["ruidoso"], "noise > 0.000"),
    ]:
        groups = groups_limpo if noise_key == "limpo" else groups_ruidoso
        data_bp = [groups.get(k, []) for k in group_keys]

        bp = ax.boxplot(
            data_bp,
            positions=x_base + offset,
            widths=width,
            patch_artist=True,
            notch=False,
            medianprops={"color": "white", "linewidth": 2.0},
            flierprops={"marker": "o", "markersize": 2.5,
                        "alpha": 0.3, "linestyle": "none"},
            whiskerprops={"linewidth": 1.2},
            capprops={"linewidth": 1.2},
            zorder=3,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.82)

        for i, vals in enumerate(data_bp):
            if vals:
                ax.plot(x_base[i] + offset, np.mean(vals),
                        marker="D", color="white", markersize=4,
                        zorder=5, markeredgecolor="#444", markeredgewidth=0.7)

        # Patch para legenda
        ax.plot([], [], color=color, linewidth=8, alpha=0.82, label=label)

    ax.set_xticks(x_base)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel("Tempo de Treino (s)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")


def _split_noise(records: list[dict], metric: str) -> tuple[list[float], list[float]]:
    """Separa valores de uma métrica em limpo (noise=0) e ruidoso (noise>0)."""
    limpo   = [float(r[metric]) for r in records
               if r.get("noise_level", 1) < 1e-9 and metric in r]
    ruidoso = [float(r[metric]) for r in records
               if r.get("noise_level", 0) > 0.0 and metric in r]
    return limpo, ruidoso


def plot_boxplots_tempo(
    data: dict,
    out_dir: Path,
    machine: str,
    nq: str,
) -> None:
    """
    Gera todos os boxplots de tempo:
      - time_train_sec    : estratificado por noise (limpo vs ruidoso)
                            × encoding / dataset / re-upload
      - time_predict_sec, time_preprocess_sec, elapsed_sec
                          : simples (marginalizado sobre noise)
                            × encoding / dataset / re-upload
    """
    out = out_dir / "tempo"
    all_records = _flat_records(data)

    encs        = ["origa", "origb", "enca", "encb"]
    enc_xlabels = [ENC_DISPLAY[e] for e in encs]

    reupload_groups = {
        "sem": [r for r in all_records
                if normalize_encoding(r.get("encoding","")) in ("origa","origb")],
        "com": [r for r in all_records
                if normalize_encoding(r.get("encoding","")) in ("enca","encb")],
    }
    reupload_xlabels = [REUPLOAD_DISPLAY[k] for k in ["sem","com"]]

    ds_xlabels = [DATASET_LABELS[d] for d in DATASETS]

    # ── Paleta de cores ───────────────────────────────────────────────────────
    enc_colors = [ENC_COLORS[e] for e in encs]
    ds_colors  = ["#4878CF", "#D6604D", "#2ECC71"]
    ru_colors  = ["#2166AC", "#D6604D"]

    # ── time_train_sec — estratificado por noise ──────────────────────────────
    print("  [tempo] time_train_sec estratificado por noise...")

    # Por encoding
    g_limpo   = {e: _split_noise(
        [r for p in data.get(e,{}).values() for r in p],
        "time_train_sec")[0] for e in encs}
    g_ruidoso = {e: _split_noise(
        [r for p in data.get(e,{}).values() for r in p],
        "time_train_sec")[1] for e in encs}

    fig, ax = plt.subplots(figsize=(9, 5))
    _boxplot_train_estratificado(
        ax, g_limpo, g_ruidoso, encs, enc_xlabels,
        title="Tempo de Treino por Encoding\n(limpo = noise 0.000 | ruidoso = noise > 0.000)",
    )
    fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777777", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out / f"train_por_encoding_{machine}_{nq}.png")

    # Por dataset
    g_limpo_ds   = {d: _split_noise(
        [r for r in all_records if r.get("dataset") == d],
        "time_train_sec")[0] for d in DATASETS}
    g_ruidoso_ds = {d: _split_noise(
        [r for r in all_records if r.get("dataset") == d],
        "time_train_sec")[1] for d in DATASETS}

    fig, ax = plt.subplots(figsize=(7, 5))
    _boxplot_train_estratificado(
        ax, g_limpo_ds, g_ruidoso_ds, DATASETS, ds_xlabels,
        title="Tempo de Treino por Dataset\n(limpo = noise 0.000 | ruidoso = noise > 0.000)",
    )
    fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777", y=1.01)
    fig.tight_layout()
    _save(fig, out / f"train_por_dataset_{machine}_{nq}.png")

    # Por re-upload
    ru_keys = ["sem", "com"]
    g_limpo_ru   = {k: _split_noise(reupload_groups[k], "time_train_sec")[0]
                    for k in ru_keys}
    g_ruidoso_ru = {k: _split_noise(reupload_groups[k], "time_train_sec")[1]
                    for k in ru_keys}

    fig, ax = plt.subplots(figsize=(6, 5))
    _boxplot_train_estratificado(
        ax, g_limpo_ru, g_ruidoso_ru, ru_keys, reupload_xlabels,
        title="Tempo de Treino por Re-upload\n(limpo = noise 0.000 | ruidoso = noise > 0.000)",
    )
    fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777", y=1.01)
    fig.tight_layout()
    _save(fig, out / f"train_por_reupload_{machine}_{nq}.png")

    # ── Demais métricas — simples (marginalizado sobre noise) ─────────────────
    for metric, ylabel in [
        ("time_predict_sec",    "Tempo de Predição (s)"),
        ("time_preprocess_sec", "Tempo de Pré-processamento (s)"),
        ("elapsed_sec",         "Tempo Total (s)"),
    ]:
        mname = metric.replace("time_", "").replace("_sec", "")
        print(f"  [tempo] {metric}...")

        # Por encoding
        g_enc = {}
        for e in encs:
            recs = [r for p in data.get(e, {}).values() for r in p]
            g_enc[ENC_DISPLAY[e]] = [float(r[metric]) for r in recs if metric in r]

        fig, ax = plt.subplots(figsize=(9, 5))
        _boxplot_groups(
            ax, g_enc, enc_colors,
            title=f"{ylabel} por Encoding",
            ylabel=ylabel,
        )
        fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777", y=1.01)
        fig.tight_layout()
        _save(fig, out / f"{mname}_por_encoding_{machine}_{nq}.png")

        # Por dataset
        g_ds = {
            DATASET_LABELS[d]: [float(r[metric]) for r in all_records
                                 if r.get("dataset") == d and metric in r]
            for d in DATASETS
        }
        fig, ax = plt.subplots(figsize=(7, 5))
        _boxplot_groups(
            ax, g_ds, ds_colors,
            title=f"{ylabel} por Dataset",
            ylabel=ylabel,
        )
        fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777", y=1.01)
        fig.tight_layout()
        _save(fig, out / f"{mname}_por_dataset_{machine}_{nq}.png")

        # Por re-upload
        g_ru = {
            REUPLOAD_DISPLAY[k]: [float(r[metric]) for r in reupload_groups[k]
                                   if metric in r]
            for k in ["sem", "com"]
        }
        fig, ax = plt.subplots(figsize=(6, 5))
        _boxplot_groups(
            ax, g_ru, ru_colors,
            title=f"{ylabel} por Re-upload",
            ylabel=ylabel,
        )
        fig.suptitle(f"Máquina: {machine} | {nq}", fontsize=9, color="#777", y=1.01)
        fig.tight_layout()
        _save(fig, out / f"{mname}_por_reupload_{machine}_{nq}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--json_dir", default=str(DEFAULT_JSON_DIR),
        help="Diretório com os JSONs de resultados (padrão: results/)",
    )
    p.add_argument(
        "--out_dir",
        default=str(DEFAULT_OUT_DIR),
        help="Diretório de saída (padrão: artifacts/)",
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

    data, machine, nq = load_jsons(json_dir)

    if args.machine:
        machine = args.machine

    if not data:
        sys.exit("[ERRO] Nenhum dado VQC carregado. Verifique os JSONs.")

    print("── Bloco A — Efeito do Re-upload ──────────────────────────────────")
    plot_bloco_a(data, out_dir, machine, nq)

    print("\n── Bloco B — Efeito do Tipo de Rotação ────────────────────────────")
    plot_bloco_b(data, out_dir, machine, nq)

    print("\n── Bloco C — Efeito do Pré-processamento ──────────────────────────")
    plot_bloco_c(data, out_dir, machine, nq)

    print("\n── Heatmaps — Accuracy por Encoding × Dataset ──────────────────────")
    plot_heatmaps(data, out_dir, machine, nq)

    print("\n── Boxplots de Tempo ───────────────────────────────────────────────")
    plot_boxplots_tempo(data, out_dir, machine, nq)

    print(f"\n🎉 Todos os plots salvos em: {out_dir}")
    total = list(out_dir.rglob("*.png"))
    print(f"   {len(total)} figuras geradas:")
    for f in sorted(total):
        print(f"  {f.relative_to(out_dir)}")


if __name__ == "__main__":
    main()
