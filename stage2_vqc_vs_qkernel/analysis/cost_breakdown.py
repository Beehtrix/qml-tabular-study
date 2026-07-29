"""
etapa2/cost_breakdown.py — Decomposição de custo computacional
==============================================================
Responsabilidade: calcular e reportar os quatro eixos de custo
por algoritmo × dataset, com normalização log para comparação
inter-modelos em ordens de grandeza distintas.

Eixos de custo:
  E_real    → cost_real_joules        (energia elétrica CPU TDP × tempo)
  Q_inf     → cost_quantum_circuit_shots (circuitos de inferência × shots)
  Q_train   → cost_quantum_training   (circuitos de treino × shots; 0 para SVM/QKernel)
  Vol       → cost_theoretical_volume (calls × depth × qubits)

Notas:
  - SVM: E_real em mJ (6 ordens abaixo dos quânticos), Q_inf=Q_train=Vol=0
  - QKernel: Q_train=0 por design (SVC analítico sem gradiente)
  - VQC: Q_train fixo (~80M circuit×shots) independente do dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    KNOWN_DATASETS,
    DATASET_LABELS,
    ALGORITHM_LABELS,
    COST_COLS,
    PARETO_COST_COLS,
    SEP, SEP2,
)
from utils import clean_numeric, log_normalize, emit


# ─────────────────────────────────────────────────────────────────────────────
# Tabelas descritivas de custo
# ─────────────────────────────────────────────────────────────────────────────

def cost_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna tabela de custo médio por fold (média ± std) por algo_label × dataset.

    Colunas: algo_label, dataset, E_real_mean, E_real_std,
             Q_inf_mean, Q_train_mean, Vol_mean
    """
    rows = []
    for algo in sorted(df["algo_label"].unique()):
        for ds in KNOWN_DATASETS:
            sub = df[(df["algo_label"] == algo) & (df["dataset"] == ds)]
            if sub.empty:
                continue

            def _mean(col):
                return float(pd.to_numeric(sub[col], errors="coerce").mean()) if col in sub.columns else 0.0
            def _std(col):
                return float(pd.to_numeric(sub[col], errors="coerce").std())  if col in sub.columns else 0.0

            rows.append({
                "algo_label":    algo,
                "dataset":       ds,
                "E_real_mean_J": _mean("cost_real_joules"),
                "E_real_std_J":  _std("cost_real_joules"),
                "Q_inf_mean":    _mean("cost_quantum_circuit_shots"),
                "Q_train_mean":  _mean("cost_quantum_training"),
                "Vol_mean":      _mean("cost_theoretical_volume"),
                "t_total_mean_s": _mean("elapsed_sec"),
                "t_total_std_s":  _std("elapsed_sec"),
            })

    return pd.DataFrame(rows)


def cost_log_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adiciona colunas de custo log-normalizadas ao DataFrame.

    Normalização global (sobre todos os folds de todos os algoritmos)
    para permitir comparação Pareto inter-modelos.

    Colunas adicionadas: *_log_norm para cada coluna em PARETO_COST_COLS.
    """
    df = df.copy()
    for col in PARETO_COST_COLS:
        if col in df.columns:
            df[f"{col}_log_norm"] = log_normalize(
                pd.to_numeric(df[col], errors="coerce").fillna(0)
            )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Fronteira Pareto
# ─────────────────────────────────────────────────────────────────────────────

def pareto_front(
    df: pd.DataFrame,
    auc_col: str = "auc",
    cost_col: str = "cost_real_joules",
    dataset: str | None = None,
) -> pd.DataFrame:
    """
    Identifica pontos na fronteira Pareto (AUC × custo) por algoritmo.

    Usa médias por algo_label (não folds individuais) para evitar
    sobreposição de pontos do mesmo algoritmo.

    Critério Pareto: um ponto domina outro se tem AUC >= e custo <=
    (com pelo menos uma desigualdade estrita).

    Retorna DataFrame com coluna 'pareto_front' (bool).
    """
    if dataset is not None:
        df = df[df["dataset"] == dataset].copy()

    # Médias por algoritmo
    agg = (
        df.groupby("algo_label")[[auc_col, cost_col]]
        .mean()
        .reset_index()
    )
    agg.columns = ["algo_label", "auc_mean", "cost_mean"]

    # Identificar dominância
    n = len(agg)
    dominated = [False] * n

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j domina i se j tem AUC >= i e custo <= i (pelo menos um estrito)
            if (agg.loc[j, "auc_mean"]  >= agg.loc[i, "auc_mean"] and
                agg.loc[j, "cost_mean"] <= agg.loc[i, "cost_mean"] and
                (agg.loc[j, "auc_mean"]  > agg.loc[i, "auc_mean"] or
                 agg.loc[j, "cost_mean"] < agg.loc[i, "cost_mean"])):
                dominated[i] = True
                break

    agg["pareto_front"] = [not d for d in dominated]
    agg["dataset"]      = dataset or "all"
    return agg


def pareto_all_costs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fronteira Pareto para cada combinação dataset × custo.

    Retorna DataFrame consolidado para uso em plots.
    Nota: função utilitária disponível para módulos externos.
    Não chamada diretamente por run_cost_section —
    a lógica Pareto é reimplementada inline em generate_plots_etapa2.py.
    """
    rows = []
    for ds in KNOWN_DATASETS:
        for cost_col in PARETO_COST_COLS:
            p = pareto_front(df, cost_col=cost_col, dataset=ds)
            p["cost_axis"] = cost_col
            rows.append(p)
    return pd.concat(rows, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Relatório
# ─────────────────────────────────────────────────────────────────────────────

def run_cost_section(df: pd.DataFrame, lines: list[str]) -> dict:
    """
    Executa e formata a seção completa de custo computacional.
    """
    emit(lines, f"\n{SEP}")
    emit(lines, "SEÇÃO 2 — CUSTO COMPUTACIONAL")
    emit(lines, SEP)

    results = {}

    # ── 2.1 Tabela de custo médio ─────────────────────────────────────────
    emit(lines, "\n── 2.1 Custo médio por fold (médias sobre 5 folds) ──")
    summary = cost_summary(df)
    emit(lines, summary.to_string(index=False))
    results["cost_summary"] = summary

    # ── 2.2 Custo log-normalizado ─────────────────────────────────────────
    emit(lines, "\n── 2.2 Custo log-normalizado (base Pareto inter-modelos) ──")
    df_norm = cost_log_normalized(df)

    norm_cols = ["algo_label", "dataset"] + [
        f"{c}_log_norm" for c in PARETO_COST_COLS if c in df.columns
    ]
    norm_table = (
        df_norm[norm_cols]
        .groupby(["algo_label", "dataset"])
        .mean()
        .round(4)
        .reset_index()
    )
    emit(lines, norm_table.to_string(index=False))
    results["cost_normalized"] = norm_table
    results["df_with_lognorm"] = df_norm

    # ── 2.3 Fronteira Pareto (E_real) ────────────────────────────────────
    emit(lines, "\n── 2.3 Fronteira Pareto AUC × Energia real (por dataset) ──")
    pareto_e = pd.concat(
        [pareto_front(df, cost_col="cost_real_joules", dataset=ds) for ds in KNOWN_DATASETS],
        ignore_index=True,
    )
    emit(lines, pareto_e.to_string(index=False))
    results["pareto_energy"] = pareto_e

    # ── 2.4 Fronteira Pareto (Q_inf) ─────────────────────────────────────
    emit(lines, "\n── 2.4 Fronteira Pareto AUC × Q_inf (por dataset) ──")
    pareto_q = pd.concat(
        [pareto_front(df, cost_col="cost_quantum_circuit_shots", dataset=ds)
         for ds in KNOWN_DATASETS],
        ignore_index=True,
    )
    emit(lines, pareto_q.to_string(index=False))
    # ── Nota automática: empate em Q_inf=0 ───────────────────────────────
    #
    # Quando dois ou mais algoritmos têm Q_inf=0 (e.g. SVM_LINEAR e SVM_RBF),
    # o critério Pareto usa AUC como desempate implícito: o algoritmo com
    # Q_inf=0 e AUC estritamente menor é dominado e recebe pareto_front=False.
    # Isso é matematicamente correto mas não é óbvio sem esta nota.
    emit(lines, "")
    for ds in KNOWN_DATASETS:
        sub_q = df[df["dataset"] == ds]
        if "cost_quantum_circuit_shots" not in sub_q.columns:
            continue
        zero_algos = (
            sub_q.groupby("algo_label")["cost_quantum_circuit_shots"]
            .mean()
            .pipe(lambda s: s[s == 0.0])
            .index.tolist()
        )
        if len(zero_algos) >= 2:
            zero_str = ", ".join(sorted(zero_algos))
            emit(
                lines,
                f"  Nota [{ds}]: {zero_str} têm Q_inf=0 (sem circuitos quânticos de "
                f"inferência). Entre eles, o critério Pareto reduz-se a AUC puro: "
                f"o(s) algoritmo(s) com AUC estritamente menor recebe(m) "
                f"pareto_front=False por dominância via desempate de performance.",
            )

    results["pareto_qinf"] = pareto_q

    # ── 2.5 Nota sobre Q_train ────────────────────────────────────────────
    emit(lines, "\n── 2.5 Q_train por algoritmo ──")
    qtrain = (
        df.groupby("algo_label")["cost_quantum_training"]
        .mean()
        .reset_index()
        .rename(columns={"cost_quantum_training": "Q_train_mean"})
    )
    emit(lines, qtrain.to_string(index=False))
    emit(lines, "  Nota: Q_train=0 para QKernel (SVC analítico) e SVM (clássico).")
    results["qtrain"] = qtrain

    return results
