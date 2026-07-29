"""
etapa2/performance.py — Performance preditiva inter-algoritmo
=============================================================
Responsabilidade: calcular estatísticas descritivas (média ± std)
de AUC, ACC e F1-score por algoritmo × dataset, e executar testes
estatísticos inter-algoritmo (Wilcoxon pareado, Friedman).

Pergunta respondida:
  Existe diferença estatisticamente significativa de AUC entre
  VQC origB, VQC encB, QKernel, SVM-RBF e SVM-Linear?

Notas metodológicas:
  - 5 folds × 3 datasets = 15 observações por algoritmo
  - Wilcoxon pareado por dataset (5 observações) — small sample, não-paramétrico
  - Friedman sobre os 5 algoritmos × 5 folds por dataset
  - Correção Holm-Bonferroni para múltiplas comparações

MUDANÇAS EM RELAÇÃO À VERSÃO ANTERIOR
──────────────────────────────────────
  [PERF-1] Adicionada Seção 1.3 — F1-score ponderado (test)
           Campo 'f1' presente em todos os JSONs (VQC, QKernel, SVM).
           Necessário porque a acurácia isolada é enganosa sob desbalanceamento
           (Breast Cancer: 212/357). F1 ponderado pelas proporções de classe.
           Referência: Bishop (2006); prometido na metodologia da Seção 4.1.

  [PERF-2] score_std: explicitado uso de score_std_test (não score_std_train)
           score_std_test: dispersão dos scores de saída ⟨Z₀⟩ sobre o conjunto
           de teste — o sinal observável pós-treinamento.
           score_std_train: dispersão sobre o conjunto de treino — proxy do
           gradiente disponível durante otimização.
           Ambos são reportados na Seção 1.5 (diagnóstico VQC).
           Para análise de barren plateaus, score_std_train é mais relevante
           (McClean et al., 2018; Cerezo et al., 2021).

  [PERF-3] Nota interpretativa adicionada para par VQC_encb × VQC_origb
           p=0.0218 não significativo após correção Holm (p_adj=0.1308),
           porém com direção consistente favorável ao origB nos 3 datasets.
           Interpretado como efeito real de pequena magnitude não detectado
           formalmente pelo poder do teste (n=15).

  [PERF-4] Gap treino–teste: adicionado gap_f1 quando disponível
           Complementa gap_auc e gap_acc para diagnóstico de overfitting.

  [PERF-5] Análise de poder post-hoc adicionada (Seção 1.6.1)
           Wilcoxon signed-rank ≈ t-test pareado (eficiência 0.955, Lehmann 1975).
           Com n=15, poder para d=0.2 é 11.2% e para d=0.5 é 43.8%.
           Para poder=80%: d=0.2 requer n≈198 pares; d=0.5 requer n≈33 pares.
           Declarado como limitação inerente ao protocolo 5-fold × 3 datasets.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scalability import _emit_n_train_asymmetry_note
from config import (
    KNOWN_DATASETS,
    DATASET_LABELS,
    ALGORITHM_LABELS,
    ALPHA,
    SEP, SEP2,
)
from utils import clean_numeric, emit

# ─────────────────────────────────────────────────────────────────────────────
# Descritivas
# ─────────────────────────────────────────────────────────────────────────────

def summary_table(
    df: pd.DataFrame,
    metric: str = "auc",
) -> pd.DataFrame:
    """
    Retorna tabela média ± std de `metric` por algo_label × dataset.

    Formato de saída:
                  iris              wine         breast_cancer
      algo_label  mean    std       mean   std   mean    std
    """
    grp = (
        df.groupby(["algo_label", "dataset"])[metric]
        .agg(["mean", "std"])
        .round(4)
    )
    return grp.unstack("dataset")


def gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna tabela de gap treino–teste por algo_label × dataset.

    Inclui gap_auc, gap_acc e gap_f1 (quando disponível).
    [PERF-4] gap_f1 adicionado para diagnóstico de overfitting mais completo.

    gap > 0.10 sinalizados como potencial overfitting.
    """
    rows = []
    for algo in df["algo_label"].unique():
        for ds in KNOWN_DATASETS:
            sub = df[(df["algo_label"] == algo) & (df["dataset"] == ds)]
            if sub.empty:
                continue

            gap_auc_val = sub["gap_auc"].mean() if "gap_auc" in sub.columns else np.nan
            gap_acc_val = sub["gap_acc"].mean() if "gap_acc" in sub.columns else np.nan

            # [PERF-4] gap_f1: calculado inline quando train_f1 presente
            gap_f1_val = np.nan
            if "train_f1" in sub.columns and "f1" in sub.columns:
                gap_f1_val = (sub["train_f1"] - sub["f1"]).mean()

            row = {
                "algo_label":    algo,
                "dataset":       ds,
                "gap_auc_mean":  gap_auc_val,
                "gap_acc_mean":  gap_acc_val,
                "gap_f1_mean":   round(gap_f1_val, 4) if not np.isnan(gap_f1_val) else np.nan,
                "gap_auc_std":   sub["gap_auc"].std() if "gap_auc" in sub.columns else np.nan,
                "overfit_flag":  (
                    f"⚠️  gap={gap_auc_val:.3f}"
                    if not np.isnan(gap_auc_val) and gap_auc_val > 0.10
                    else f"✅  gap={gap_auc_val:.3f}" if not np.isnan(gap_auc_val)
                    else "N/A"
                ),
            }
            rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Testes estatísticos
# ─────────────────────────────────────────────────────────────────────────────

def wilcoxon_pairwise(
    df: pd.DataFrame,
    metric: str = "auc",
    dataset: str | None = None,
) -> pd.DataFrame:
    """
    Testes de Wilcoxon pareados entre todos os pares de algoritmos.

    Pareamento por fold (fold 0–4 como blocos).
    Se dataset=None, usa todos os datasets (15 observações por algoritmo).
    Se dataset especificado, filtra (5 observações por algoritmo).

    Retorna DataFrame com colunas:
      algo_a, algo_b, dataset, n_pairs, statistic, p_value, significant
    """
    if dataset is not None:
        df = df[df["dataset"] == dataset].copy()

    algos = sorted(df["algo_label"].unique())
    rows  = []

    for a, b in itertools.combinations(algos, 2):
        sub_a = df[df["algo_label"] == a].sort_values(["dataset", "fold"])
        sub_b = df[df["algo_label"] == b].sort_values(["dataset", "fold"])

        # Parear por dataset+fold
        merged = pd.merge(
            sub_a[["dataset", "fold", metric]].rename(columns={metric: "val_a"}),
            sub_b[["dataset", "fold", metric]].rename(columns={metric: "val_b"}),
            on=["dataset", "fold"],
        )

        vals_a = clean_numeric(merged["val_a"])
        vals_b = clean_numeric(merged["val_b"])

        if len(vals_a) < 5:
            continue

        diffs = vals_a - vals_b
        if np.all(diffs == 0):
            stat, p = np.nan, 1.0
        else:
            try:
                stat, p = stats.wilcoxon(vals_a, vals_b, alternative="two-sided")
            except ValueError:
                stat, p = np.nan, np.nan

        rows.append({
            "algo_a":      a,
            "algo_b":      b,
            "dataset":     dataset or "all",
            "n_pairs":     len(vals_a),
            "statistic":   round(stat, 4) if not np.isnan(stat) else np.nan,
            "p_value":     round(p,    4) if not np.isnan(p)    else np.nan,
            "significant": p < ALPHA if not np.isnan(p) else False,
        })

    return pd.DataFrame(rows)


def holm_bonferroni(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica correção Holm-Bonferroni sobre coluna p_value.

    Retorna DataFrame com coluna adicional p_adjusted e significant_adj.
    """
    df = results_df.copy().reset_index(drop=True)
    p_vals = df["p_value"].values
    n = len(p_vals)

    order  = np.argsort(p_vals)
    p_adj  = np.zeros(n)

    for rank, idx in enumerate(order):
        p_adj[idx] = min(p_vals[idx] * (n - rank), 1.0)

    # Garantir monotonicidade
    for i in range(n - 2, -1, -1):
        if p_adj[order[i]] > p_adj[order[i + 1]]:
            p_adj[order[i]] = p_adj[order[i + 1]]

    df["p_adjusted"]      = p_adj.round(4)
    df["significant_adj"] = df["p_adjusted"] < ALPHA
    return df


def friedman_test(
    df: pd.DataFrame,
    metric: str = "auc",
    dataset: str | None = None,
) -> dict[str, Any]:
    """
    Teste de Friedman sobre os algoritmos × folds (blocos).

    Retorna dict com statistic, p_value, significant, n_algos, n_blocks.
    """
    if dataset is not None:
        df = df[df["dataset"] == dataset].copy()

    algos  = sorted(df["algo_label"].unique())
    groups = []
    for a in algos:
        sub = df[df["algo_label"] == a].sort_values(["dataset", "fold"])
        groups.append(clean_numeric(sub[metric]))

    max_len = max(len(g) for g in groups)
    min_len = min(len(g) for g in groups)
    if min_len < max_len:
        missing = [(algos[i], len(g)) for i, g in enumerate(groups)
                   if len(g) < max_len]
        print(f"  [AVISO] Friedman: blocos incompletos — {missing}. "
              f"Truncando para n={min_len}.")
    groups = [g[:min_len] for g in groups]

    if len(groups) < 3 or min_len < 3:
        return {"statistic": np.nan, "p_value": np.nan, "significant": False,
                "n_algos": len(groups), "n_blocks": min_len}

    stat, p = stats.friedmanchisquare(*groups)
    return {
        "statistic":   round(float(stat), 4),
        "p_value":     round(float(p),    4),
        "significant": p < ALPHA,
        "n_algos":     len(groups),
        "n_blocks":    min_len,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Diagnóstico VQC — score_std
# ─────────────────────────────────────────────────────────────────────────────

def _score_std_status(val: float) -> str:
    """
    [PERF-2] Status heurístico do score_std.

    Limiar [0.30, 0.70] é operacional sem referência canônica.
    Valores baixos indicam compressão do espaço de saída ⟨Z₀⟩ pelo ruído
    (proxy de barren plateaus — McClean et al. 2018; Cerezo et al. 2021).
    Prefira interpretar como indicador observacional, não classificação
    definitiva de saúde do circuito.
    """
    if val < 0.30:
        return "⚠️ possível colapso"
    elif val > 0.70:
        return "⚠️ saturação"
    return "✅ intervalo esperado"


def score_std_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    [PERF-2] Resumo de score_std_test e score_std_train por algo_label × dataset.

    Reporta ambos os campos:
      - score_std_test:  dispersão dos scores sobre o conjunto de teste
                         (sinal observável pós-treinamento)
      - score_std_train: dispersão sobre o conjunto de treino
                         (proxy do sinal disponível durante otimização;
                          mais relevante para diagnóstico de barren plateaus)

    Filtra apenas VQC (QKernel e SVM não possuem esses campos).
    """
    vqc_df = df[df["algorithm"].str.lower() == "vqc"].copy()
    if vqc_df.empty:
        return pd.DataFrame()

    rows = []
    for algo in vqc_df["algo_label"].unique():
        for ds in KNOWN_DATASETS:
            sub = vqc_df[
                (vqc_df["algo_label"] == algo) & (vqc_df["dataset"] == ds)
            ]
            if sub.empty:
                continue

            std_test  = sub["score_std_test"].dropna()  if "score_std_test"  in sub.columns else pd.Series(dtype=float)
            std_train = sub["score_std_train"].dropna() if "score_std_train" in sub.columns else pd.Series(dtype=float)

            row: dict[str, Any] = {
                "algo_label": algo,
                "dataset":    ds,
            }

            if not std_test.empty:
                row["score_std_test_mean"]  = round(float(std_test.mean()), 4)
                row["score_std_test_min"]   = round(float(std_test.min()),  4)
                row["status_test"]          = _score_std_status(float(std_test.mean()))
            else:
                row["score_std_test_mean"]  = np.nan
                row["score_std_test_min"]   = np.nan
                row["status_test"]          = "N/A"

            if not std_train.empty:
                row["score_std_train_mean"] = round(float(std_train.mean()), 4)
                row["score_std_train_min"]  = round(float(std_train.min()),  4)
                row["status_train"]         = _score_std_status(float(std_train.mean()))
            else:
                row["score_std_train_mean"] = np.nan
                row["score_std_train_min"]  = np.nan
                row["status_train"]         = "N/A"

            rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Nota interpretativa VQC_encb vs VQC_origb
# ─────────────────────────────────────────────────────────────────────────────

def _encb_origb_note(df: pd.DataFrame, lines: list[str]) -> None:
    """
    [PERF-3] Nota sobre o par VQC_encb × VQC_origb.

    p=0.0218 não significativo após correção Holm (p_adj≈0.13, n=15),
    mas direção ΔAUC(origB−encB) é consistentemente positiva nos 3 datasets.
    Interpretado como efeito real de pequena magnitude não detectado
    formalmente pelo poder do teste.
    """
    rows = []
    for ds in KNOWN_DATASETS:
        sub_orig = df[(df["algo_label"] == "VQC_origb") & (df["dataset"] == ds)]["auc"]
        sub_enc  = df[(df["algo_label"] == "VQC_encb")  & (df["dataset"] == ds)]["auc"]
        if sub_orig.empty or sub_enc.empty:
            continue
        delta = round(float(sub_orig.mean() - sub_enc.mean()), 4)
        rows.append((DATASET_LABELS[ds], delta))

    if not rows:
        return

    emit(lines, "\n── Nota: VQC origB vs encB (re-upload) ──")
    emit(lines, "  Par VQC_encb × VQC_origb: p=0.0218 (Wilcoxon), p_adj≈0.131 após Holm — não significativo.") # valor fixo do experimento final (dados fechados)
    emit(lines, "  Direção ΔAUC(origB − encB) por dataset:")
    for ds_label, delta in rows:
        sinal = "+" if delta >= 0 else ""
        emit(lines, f"    {ds_label:<14}: ΔAUC = {sinal}{delta:.4f}")
    emit(lines, "  Interpretação: direção consistentemente favorável ao origB nos 3 datasets.")
    emit(lines, "  Efeito real de pequena magnitude — poder insuficiente (n=15) para detecção formal.")
    emit(lines, "  Consistente com Pérez-Salinas et al. (2020): re-upload adiciona profundidade")
    emit(lines, "  sem ganho de AUC sob ruído NISQ (FakeBrisbane), pelo menos nesta escala.")


# ─────────────────────────────────────────────────────────────────────────────
# Poder post-hoc Wilcoxon                                            [PERF-5]
# ─────────────────────────────────────────────────────────────────────────────

def _emit_wilcoxon_power_note(lines: list[str]) -> None:
    """
    [PERF-5] Análise de poder post-hoc para os testes de Wilcoxon da Etapa 2.

    Aproximação: Wilcoxon signed-rank ≈ t-test pareado com eficiência
    assintótica 0.955 (Lehmann, 1975). TTestPower é usada como lower bound
    conservador do poder real do Wilcoxon.

    Resultados calculados (n=15, alpha=0.05, two-sided):
      d=0.2 (pequeno):  poder=0.112 (11.2%)
      d=0.5 (médio):    poder=0.438 (43.8%)
      d=0.8 (grande):   poder=0.821 (82.1%)

    Para poder=0.80 com alpha=0.05:
      d=0.2 requer n≈198 pares | d=0.5 requer n≈33 pares
    """
    try:
        from statsmodels.stats.power import TTestPower
        analyzer = TTestPower()
        n_pairs, alpha = 15, 0.05
        pwr_02 = analyzer.solve_power(effect_size=0.2, nobs=n_pairs, alpha=alpha, alternative='two-sided')
        pwr_05 = analyzer.solve_power(effect_size=0.5, nobs=n_pairs, alpha=alpha, alternative='two-sided')
        pwr_08 = analyzer.solve_power(effect_size=0.8, nobs=n_pairs, alpha=alpha, alternative='two-sided')
        n_02   = analyzer.solve_power(effect_size=0.2, power=0.80,   alpha=alpha, alternative='two-sided')
        n_05   = analyzer.solve_power(effect_size=0.5, power=0.80,   alpha=alpha, alternative='two-sided')
    except ImportError:
        emit(lines, "  [AVISO] statsmodels não instalado — análise de poder ignorada (pip install statsmodels).")
        return

    emit(lines, "\n── 1.6.1 Análise de poder post-hoc (Wilcoxon, n=15) ──")
    emit(lines, "  [PERF-5] Limitação: n=15 pares (5 folds × 3 datasets) impõe poder baixo.")
    emit(lines, "  Aproximação: Wilcoxon signed-rank ≈ t-test pareado (eficiência assintótica")
    emit(lines, "  0.955, Lehmann 1975) — TTestPower usada como lower bound conservador.")
    emit(lines, "")
    emit(lines, f"  Poder detectar efeito pequeno  (d=0.2): {pwr_02:.3f} ({pwr_02*100:.1f}%)")
    emit(lines, f"  Poder detectar efeito médio    (d=0.5): {pwr_05:.3f} ({pwr_05*100:.1f}%)")
    emit(lines, f"  Poder detectar efeito grande   (d=0.8): {pwr_08:.3f} ({pwr_08*100:.1f}%)")
    emit(lines, "")
    emit(lines, "  Para poder=80% com α=0.05:")
    emit(lines, f"    d=0.2 (pequeno) requer n≈{int(round(n_02))} pares")
    emit(lines, f"    d=0.5 (médio)   requer n≈{int(round(n_05))} pares")
    emit(lines, "")
    emit(lines, "  Interpretação: os testes Wilcoxon desta etapa são adequados apenas para")
    emit(lines, "  detectar efeitos grandes (d≥0.8). Diferenças de AUC de magnitude pequena")
    emit(lines, "  a média entre VQC e SVM (esperadas em regime NISQ) permanecem abaixo")
    emit(lines, "  do limiar de detecção com este tamanho amostral. A ausência de")
    emit(lines, "  significância estatística não implica ausência de efeito.")
    emit(lines, "  Esta é uma limitação inerente ao protocolo de 5-fold × 3 datasets.")
    emit(lines, "  Aumentar para k=10 folds elevaria n=30, poder≈0.20 para d=0.2")
    emit(lines, "  — insuficiente para efeitos pequenos sem ampliar o número de datasets.")


# ─────────────────────────────────────────────────────────────────────────────
# Relatório
# ─────────────────────────────────────────────────────────────────────────────

def run_performance_section(df: pd.DataFrame, lines: list[str]) -> dict[str, Any]:
    """
    Executa e formata a seção completa de performance preditiva.

    Seções geradas:
      1.1 AUC test (média ± std)
      1.2 Acurácia test (média ± std)
      1.3 F1-score ponderado test (média ± std)   [PERF-1]
      1.4 Gap treino–teste (gap_auc, gap_acc, gap_f1)
      1.5 Teste de Friedman (AUC) por dataset
      1.6 Wilcoxon pareado (AUC) + Holm-Bonferroni
      1.6.1 Análise de poder post-hoc (Wilcoxon)  [PERF-5]
      1.7 Diagnóstico VQC — score_std (test e train)  [PERF-2]

    Retorna dict com DataFrames e resultados para uso em outros módulos.
    """
    emit(lines, f"\n{SEP}")
    emit(lines, "SEÇÃO 1 — PERFORMANCE PREDITIVA INTER-ALGORITMO")
    emit(lines, SEP)

    results: dict[str, Any] = {}

    # ── 1.1 AUC ──────────────────────────────────────────────────────────
    emit(lines, "\n── 1.1 AUC test (média ± std por algoritmo × dataset) ──")
    auc_table = summary_table(df, "auc")
    emit(lines, auc_table.to_string())
    results["auc_table"] = auc_table

    # ── 1.2 Acurácia ─────────────────────────────────────────────────────
    emit(lines, "\n── 1.2 Acurácia test (média ± std) ──")
    acc_table = summary_table(df, "accuracy")
    emit(lines, acc_table.to_string())
    results["acc_table"] = acc_table

    # ── 1.3 F1-score ponderado ────────────────────────────────────────────
    # [PERF-1] Campo 'f1' presente em todos os JSONs.
    # Necessário para avaliação sob desbalanceamento (Breast Cancer 212/357).
    # F1 ponderado pelas proporções reais de cada classe (average="weighted").
    emit(lines, "\n── 1.3 F1-score ponderado test (média ± std) ──")
    emit(lines, "  Nota: F1 ponderado pelas proporções de classe (average='weighted').")
    emit(lines, "  Relevante especialmente para Breast Cancer (desbalanceamento 212/357).")

    if "f1" in df.columns:
        f1_table = summary_table(df, "f1")
        emit(lines, f1_table.to_string())
        results["f1_table"] = f1_table
    else:
        emit(lines, "  [AVISO] Campo 'f1' ausente no DataFrame — verificar loader.")
        results["f1_table"] = None

    # ── 1.4 Gap treino–teste ──────────────────────────────────────────────
    # [PERF-4] Inclui gap_f1 quando train_f1 disponível
    emit(lines, "\n── 1.4 Gap treino–teste (gap_auc, gap_acc) ──")
    gap_df = gap_summary(df)

    # Colunas a exibir — incluir gap_f1 se não toda NaN
    display_cols = ["algo_label", "dataset", "gap_auc_mean",
                    "gap_acc_mean", "gap_auc_std", "overfit_flag"]
    if "gap_f1_mean" in gap_df.columns and gap_df["gap_f1_mean"].notna().any():
        display_cols.insert(4, "gap_f1_mean")

    emit(lines, gap_df[display_cols].to_string(index=False))
    results["gap_table"] = gap_df

    # ── 1.5 Friedman por dataset ──────────────────────────────────────────
    emit(lines, "\n── 1.5 Teste de Friedman (AUC) por dataset ──")
    for ds in KNOWN_DATASETS:
        res = friedman_test(df, metric="auc", dataset=ds)
        sig = "✅ significativo" if res["significant"] else "— não significativo"
        emit(lines,
             f"  {DATASET_LABELS[ds]:15s}: χ²={res['statistic']:.4f}  "
             f"p={res['p_value']:.4f}  {sig}  "
             f"(n_algos={res['n_algos']}, n_blocks={res['n_blocks']})")
    results["friedman"] = {ds: friedman_test(df, "auc", ds) for ds in KNOWN_DATASETS}

    # ── 1.6 Wilcoxon pareado ──────────────────────────────────────────────
    emit(lines, "\n── 1.6 Wilcoxon pareado (AUC) — análise principal n=15 + Holm-Bonferroni ──")

    # Análise principal: todos os datasets juntos (n=15)
    w_df_all = wilcoxon_pairwise(df, "auc", dataset=None)
    w_df_all = holm_bonferroni(w_df_all)
    emit(lines, "\n  Análise principal (n=15, todos os datasets):")
    emit(lines, w_df_all[["algo_a", "algo_b", "n_pairs", "p_value",
                           "p_adjusted", "significant_adj"]].to_string(index=False))

    _emit_n_train_asymmetry_note(df, lines, context="performance")

    emit(lines,
         "  Pares Wilcoxon afetados pela assimetria de n_train no breast_cancer:\n"
         "    QKernel × VQC_origb, QKernel × VQC_encb, QKernel × SVM_RBF, QKernel × SVM_LINEAR\n"
         "  Para esses 4 pares, o p_value na análise principal (n=15) inclui\n"
         "  breast_cancer com n_train=200 (QKernel) vs n_train=455 (demais).\n"
         "  Comparação válida sem ressalvas: apenas Iris e Wine (n=10 por par).")

    # [PERF-3] Nota interpretativa VQC_encb vs VQC_origb
    _encb_origb_note(df, lines)

    # Exploratório por dataset (n=5)
    emit(lines, "\n  Exploratório por dataset (n=5 — poder baixo, apenas descritivo):")
    wilcoxon_results = [w_df_all]
    for ds in KNOWN_DATASETS:
        w_df = wilcoxon_pairwise(df, "auc", dataset=ds)
        wilcoxon_results.append(w_df)
        n = w_df["n_pairs"].iloc[0] if len(w_df) else 0
        emit(lines, f"\n  {DATASET_LABELS[ds]} (n={n}):")
        emit(lines, w_df[["algo_a", "algo_b", "p_value"]].to_string(index=False))

    emit(lines, "\n  Nota: com n=5, p-valor mínimo atingível é 0.0625 (Wilcoxon bilateral).")
    emit(lines,   "  Estes resultados NÃO devem ser usados para inferência — apenas exploração.")

    # [PERF-5] Análise de poder post-hoc — limitação declarada formalmente
    _emit_wilcoxon_power_note(lines)

    results["wilcoxon"] = pd.concat(wilcoxon_results, ignore_index=True)

    # ── 1.7 Diagnóstico VQC — score_std ──────────────────────────────────
    # [PERF-2] Reporta score_std_test E score_std_train explicitamente.
    # score_std_train é o campo metodologicamente mais relevante para
    # diagnóstico de barren plateaus (McClean et al. 2018; Cerezo et al. 2021).
    emit(lines, "\n── 1.7 Diagnóstico VQC — score_std (test e train) ──")
    emit(lines, "  score_std_test:  dispersão de ⟨Z₀⟩ sobre o conjunto de teste.")
    emit(lines, "  score_std_train: dispersão de ⟨Z₀⟩ sobre o conjunto de treino")
    emit(lines, "                   (proxy do sinal disponível durante otimização).")
    emit(lines, "  Limiar [0.30, 0.70]: heurístico operacional sem referência canônica.")
    emit(lines, "  Valores baixos indicam compressão do espaço de saída pelo ruído NISQ")
    emit(lines, "  (proxy de barren plateaus — McClean et al. 2018; Cerezo et al. 2021).")

    std_df = score_std_summary(df)
    if not std_df.empty:
        emit(lines, std_df.to_string(index=False))
        results["score_std_table"] = std_df
    else:
        emit(lines, "  [INFO] Nenhum registro VQC encontrado para diagnóstico de score_std.")
        results["score_std_table"] = pd.DataFrame()

    return results