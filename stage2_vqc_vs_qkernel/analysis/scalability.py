"""
etapa2/scalability.py — Análise de escalabilidade
==================================================
Responsabilidade: analisar e projetar o comportamento de custo
em função de n_train para QKernel (O(n²)) vs VQC (O(1) treino / O(n) inferência).

Contexto:
  - QKernel breast_cancer usou subamostra n_train=200 (dataset completo ~456)
  - VQC e SVM usaram n_train=456 (dataset completo)
  - A diferença de n_train é uma assimetria metodológica documentada,
    não um erro — o custo O(n²) do QKernel tornaria o dataset completo
    computacionalmente proibitivo neste hardware

  [A5] Limitação para comparação de AUC:
    A assimetria n_train afeta a validade da comparação direta de AUC entre
    QKernel e VQC/SVM no breast_cancer. Com menos dados de treino, o QKernel
    pode ter AUC subestimado em relação ao seu potencial com n_train=456.
    Iris e Wine não têm essa assimetria (n_train=80 para todos).

Projeções:
  - QKernel: t_kernel ∝ n_train² (cada par kernel = 1 execução de circuito)
  - VQC:     t_train fixo (epochs × batch), t_pred ∝ n_test
  - SVM:     t_train e t_pred desprezíveis

Referências:
  - Havlíček et al. (2019): kernel matrix O(n²) circuit evaluations
  - Schuld & Petruccione (2021): escalabilidade de QML
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    KNOWN_DATASETS,
    DATASET_LABELS,
    QKERNEL_BC_N_TRAIN_OBSERVED,
    QKERNEL_BC_N_TRAIN_FULL,
    QKERNEL_SHOTS,
    CPU_TDP_WATTS,
    SEP, SEP2,
)
from utils import emit, _emit_n_train_asymmetry_note


# ─────────────────────────────────────────────────────────────────────────────
# Helpers internos
# ─────────────────────────────────────────────────────────────────────────────

def _get_time_col(a: pd.DataFrame) -> str:
    """
    [FIX-P1] Seleciona a coluna de tempo de treino/kernel correta.

    Prioridade:
      1. time_kernel_sec com valor não-nulo  → QKernel
      2. time_train_sec  com valor não-nulo  → VQC / SVM
      3. elapsed_sec                         → fallback
    """
    for col in ("time_kernel_sec", "time_train_sec", "elapsed_sec"):
        if col in a.columns and pd.to_numeric(a[col], errors="coerce").notna().any():
            return col
    return "elapsed_sec"


# ─────────────────────────────────────────────────────────────────────────────
# Projeções analíticas
# ─────────────────────────────────────────────────────────────────────────────

def project_qkernel_cost(
    n_train_observed: int,
    t_kernel_observed_s: float,
    n_train_target: int,
    n_test_target: int | None = None,
    shots: int = QKERNEL_SHOTS,
) -> dict:
    """
    Projeta custo do QKernel para um n_train_target usando relação O(n²).

    Fórmula:
      Q_inf(n) = (n_train*(n_train+1)//2 + n_test × n_train) × shots
      t_kernel(n) ≈ t_kernel_obs × (n_train_target² / n_train_obs²)
    """
    if n_test_target is None:
        n_test_target = int(n_train_target * 0.25)

    scale = (n_train_target / n_train_observed) ** 2
    t_proj_s = t_kernel_observed_s * scale

    q_inf = int((n_train_target * (n_train_target + 1) // 2
             + n_test_target * n_train_target) * shots)

    e_proj_j = t_proj_s * CPU_TDP_WATTS

    return {
        "n_train_target":  n_train_target,
        "n_test_target":   n_test_target,
        "scale_factor":    round(scale, 2),
        "t_kernel_proj_s": round(t_proj_s, 1),
        "t_kernel_proj_h": round(t_proj_s / 3600, 2),
        "Q_inf_proj":      q_inf,
        "E_proj_J":        round(e_proj_j, 1),
    }


def scalability_table(
    df: pd.DataFrame,
    dataset: str = "breast_cancer",
) -> pd.DataFrame:
    """
    Tabela de escalabilidade observada por algoritmo para um dataset.

    [FIX-P1] Usa _get_time_col() para selecionar a coluna correta por algoritmo.
    """
    sub = df[df["dataset"] == dataset].copy()
    rows = []

    for algo in sorted(sub["algo_label"].unique()):
        a = sub[sub["algo_label"] == algo]
        if a.empty:
            continue

        def _m(col):
            return float(pd.to_numeric(a[col], errors="coerce").mean()) if col in a.columns else 0.0

        t_key = _get_time_col(a)

        rows.append({
            "algo_label":    algo,
            "n_train_used":  int(_m("n_train_used")),
            "n_test_used":   int(_m("n_test_used")),
            "t_key_mean_s":  round(_m(t_key), 1),
            "t_key_col":     t_key,
            "t_pred_mean_s": round(_m("time_predict_sec"), 3),
            "Q_inf_mean":    int(_m("cost_quantum_circuit_shots")),
            "Q_train_mean":  int(_m("cost_quantum_training")),
            "complexity":    _infer_complexity(algo),
        })

    return pd.DataFrame(rows)


def _infer_complexity(algo_label: str) -> str:
    if "QKernel" in algo_label:
        return "O(n²) kernel"
    elif "VQC" in algo_label:
        return "O(epochs×n_train/batch) treino / O(n_test) pred"
    elif "SVM" in algo_label:
        return "O(n²–n³) treino / O(sv×n) pred"
    return "?"

# ─────────────────────────────────────────────────────────────────────────────
# Relatório
# ─────────────────────────────────────────────────────────────────────────────

def run_scalability_section(df: pd.DataFrame, lines: list[str]) -> dict:
    """
    Executa e formata a seção de escalabilidade.
    """
    emit(lines, f"\n{SEP}")
    emit(lines, "SEÇÃO 3 — ESCALABILIDADE")
    emit(lines, SEP)

    results = {}

    # ── 3.1 Tabela observada breast_cancer ────────────────────────────────
    emit(lines, "\n── 3.1 Escalabilidade observada — breast_cancer ──")
    emit(lines, "  Nota: QKernel usou subamostra n_train=200; VQC/SVM usaram n_train≈456.")
    emit(lines, "  [FIX-P1] t_key_mean_s: time_kernel_sec para QKernel, time_train_sec para VQC/SVM.")
    scale_tab = scalability_table(df, "breast_cancer")

    display_cols = [c for c in scale_tab.columns if c != "t_key_col"]
    emit(lines, scale_tab[display_cols].to_string(index=False))
    results["scalability_table"] = scale_tab[display_cols]

    # ── 3.2 Projeções QKernel ─────────────────────────────────────────────
    emit(lines, "\n── 3.2 Projeções QKernel O(n²) para breast_cancer ──")

    qk = df[(df["algo_label"] == "QKernel") & (df["dataset"] == "breast_cancer")]
    t_obs_col = _get_time_col(qk) if not qk.empty else "elapsed_sec"
    t_obs = float(pd.to_numeric(qk[t_obs_col], errors="coerce").mean()) if not qk.empty else 49245.9

    targets = [200, 300, 456, 569, 1000, 5000]
    proj_rows = []
    for n in targets:
        p = project_qkernel_cost(
            n_train_observed=QKERNEL_BC_N_TRAIN_OBSERVED,
            t_kernel_observed_s=t_obs,
            n_train_target=n,
        )
        proj_rows.append(p)

    proj_df = pd.DataFrame(proj_rows)
    emit(lines, proj_df.to_string(index=False))
    emit(lines, f"\n  t_kernel observado (n=200): {t_obs:.1f}s ({t_obs/3600:.2f}h)")
    results["qkernel_projections"] = proj_df

    # ── 3.3 Comparação VQC origB vs QKernel em breast_cancer ─────────────
    emit(lines, "\n── 3.3 Comparação direta VQC origB vs QKernel (breast_cancer) ──")
    emit(lines, "  (Valores médios sobre 5 folds)")

    for algo in ["VQC_origb", "QKernel"]:
        sub = df[(df["algo_label"] == algo) & (df["dataset"] == "breast_cancer")]
        if sub.empty:
            continue
        n_tr   = int(pd.to_numeric(sub["n_train_used"], errors="coerce").mean())
        t_col  = _get_time_col(sub)
        t_mean = float(pd.to_numeric(sub[t_col], errors="coerce").mean())
        q_inf  = int(pd.to_numeric(sub["cost_quantum_circuit_shots"], errors="coerce").mean())
        auc    = float(pd.to_numeric(sub["auc"], errors="coerce").mean())
        emit(lines,
             f"  {algo:12s}: n_train={n_tr:3d}  t={t_mean:8.1f}s  "
             f"Q_inf={q_inf:>12,d}  AUC={auc:.4f}")

    # [A5] Nota sobre limitação de comparação de AUC — gerada automaticamente
    # a partir dos dados reais (não hardcoded)
    _emit_n_train_asymmetry_note(df, lines, context="scalability")

    return results