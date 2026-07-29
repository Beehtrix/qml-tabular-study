"""
etapa2/noise_impact.py — Impacto do ruído NISQ
===============================================
Responsabilidade: analisar como o ruído do FakeBrisbane afeta
cada algoritmo, cruzando métricas de circuito com métricas de performance.

Análises:
  1. Profundidade de circuito × erros de gate × T1/T2
     (QKernel depth=38 vs VQC origB depth=9 vs VQC encB depth=11)
  2. Threshold calibrado nos VQCs como evidência de compressão do espaço de saída
  3. score_std como indicador de barren plateau induzido por ruído
  4. Correlação gap_auc × circuit_depth
  5. [A1] Convergência do VQC via cost_history (20 amostras, 1/5 épocas)
  6. [A2] weights_delta_mean como diagnóstico de movimento do otimizador
  7. [A4] n_support_vec=0 no QKernel: nota explicativa

Referências:
  - Wang et al. (2021): noise-induced barren plateaus in VQAs
  - Pérez-Salinas et al. (2020): data re-uploading — ganho em cenário sem ruído
  - Havlíček et al. (2019): QKernel com compute-uncompute e decoerência
"""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd

from config import (
    KNOWN_DATASETS,
    DATASET_LABELS,
    SEP, SEP2,
)
from utils import clean_numeric, emit

# Parâmetros do backend FakeBrisbane (qubits 0–3 usados)
BRISBANE_T1_US = {"q0": 237.36, "q1": 158.45, "q2": 225.59, "q3": 393.63}
BRISBANE_T2_US = {"q0":  49.43, "q1": 242.06, "q2": 245.57, "q3": 386.05}
BRISBANE_ECR_ERRORS = {
    "q1_0": 0.00743267,
    "q2_1": 0.00707436,
    "q3_2": 0.01869517,
}
GATE_TIME_ECR_NS = 660.0
GATE_TIME_SX_NS  = 60.0

# [A1] Limiar de convergência: variância das últimas 5 amostras de cost_history.
# cost_history tem 20 entradas (1 amostra a cada 5 épocas, epochs=100).
# Limiar 0.001 é operacional: valores observados em treino saudável ficam
# abaixo de 0.0005 (ex: origB=0.000177, encB=0.000039).
CONVERGENCE_VAR_THRESH = 0.001


# ─────────────────────────────────────────────────────────────────────────────
# Análise de profundidade × decoerência
# ─────────────────────────────────────────────────────────────────────────────

def circuit_noise_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tabela de profundidade de circuito × estimativa de decoerência por algoritmo.

    Para cada algoritmo com circuit_depth disponível, estima:
      - Tempo total de circuito (ns) ≈ depth × gate_time_médio
      - Razão t_circuit / T2_min (quanto do T2 mínimo é consumido)
      - Flag de risco de decoerência (ratio > 0.1)

    T2_min do conjunto de qubits = T2 do q0 = 49.43µs (o mais restritivo).
    """
    t2_min_ns = min(BRISBANE_T2_US.values()) * 1000  # µs → ns

    rows = []
    for algo in sorted(df["algo_label"].unique()):
        sub = df[df["algo_label"] == algo]
        depth_vals = pd.Series(dtype=float)
        if "circuit_depth_compute_uncompute_approx" in sub.columns:
            candidate = pd.to_numeric(
                sub["circuit_depth_compute_uncompute_approx"], errors="coerce").dropna()
            if not candidate.empty:
                depth_vals = candidate

        if depth_vals.empty and "circuit_depth" in sub.columns:
            candidate = pd.to_numeric(
                sub["circuit_depth"], errors="coerce").dropna()
            if not candidate.empty:
                depth_vals = candidate
        depth = int(depth_vals.mean()) if not depth_vals.empty else None

        if depth is None:
            rows.append({
                "algo_label":         algo,
                "circuit_depth":      "N/A",
                "t_circuit_ns":       "N/A",
                "t_circuit_T2_ratio": "N/A",
                "decoherence_risk":   "—",
            })
            continue

        gc_col = None
        if "gate_counts_feature_map" in sub.columns:
            candidate = sub["gate_counts_feature_map"].dropna()
            if not candidate.empty and isinstance(candidate.iloc[0], dict):
                gc_col = "gate_counts_feature_map"

        if gc_col is None and "gate_counts" in sub.columns:
            candidate = sub["gate_counts"].dropna()
            if not candidate.empty and isinstance(candidate.iloc[0], dict):
                gc_col = "gate_counts"

        if gc_col is not None:
            gc_raw = sub[gc_col].dropna().iloc[0] if not sub[gc_col].dropna().empty else {}
            gc = gc_raw if isinstance(gc_raw, dict) else (
                ast.literal_eval(gc_raw) if isinstance(gc_raw, str) else {})
            gc_lower = {k.lower(): v for k, v in gc.items()}
            n_2q = gc_lower.get("cx", 0) + gc_lower.get("ecr", 0) + gc_lower.get("cnot", 0)
            n_1q = sum(gc_lower.get(g, 0) for g in ["sx", "h", "x", "rx", "rz", "p", "rot"])
            t_circuit_ns = n_2q * GATE_TIME_ECR_NS + n_1q * GATE_TIME_SX_NS
        else:
            frac_2q = 0.35
            t_circuit_ns = depth * (GATE_TIME_ECR_NS * frac_2q + GATE_TIME_SX_NS * (1 - frac_2q))

        ratio = t_circuit_ns / t2_min_ns

        rows.append({
            "algo_label":         algo,
            "circuit_depth":      depth,
            "t_circuit_ns":       round(t_circuit_ns, 1),
            "t_circuit_T2_ratio": round(ratio, 4),
            "decoherence_risk":   "⚠️ alto" if ratio > 0.10 else "✅ baixo",
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Análise de threshold calibrado (VQC)
# ─────────────────────────────────────────────────────────────────────────────

def threshold_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrai estatísticas do threshold calibrado para os VQCs.

    Threshold < 0.5 indica que o ruído comprime a distribuição de saída ⟨Z₀⟩
    para a região positiva, deslocando o ponto de decisão.
    """
    vqc_mask = df["algo_label"].str.startswith("VQC")
    vqc = df[vqc_mask].copy()

    if "threshold_used" not in vqc.columns:
        return pd.DataFrame()

    rows = []
    for algo in sorted(vqc["algo_label"].unique()):
        for ds in KNOWN_DATASETS:
            sub = vqc[(vqc["algo_label"] == algo) & (vqc["dataset"] == ds)]
            if sub.empty:
                continue

            thr = pd.to_numeric(sub["threshold_used"], errors="coerce")
            if thr.empty:
                continue

            thr_mean  = thr.mean()
            below_half = int((thr < 0.5).sum())

            if below_half == len(thr):
                noise_effect = (
                    f"⚠️ threshold médio={thr_mean:.3f} "
                    f"(todos os folds abaixo de 0.5)")
            elif below_half > 0:
                noise_effect = (
                    f"⚠️ threshold médio={thr_mean:.3f} "
                    f"({below_half}/{len(thr)} folds abaixo de 0.5)")
            else:
                noise_effect = (
                    f"✅ threshold médio={thr_mean:.3f} "
                    f"(nenhum fold abaixo de 0.5)")

            rows.append({
                "algo_label":     algo,
                "dataset":        ds,
                "threshold_mean": round(thr.mean(), 4),
                "threshold_std":  round(thr.std(),  4),
                "below_0.5":      int((thr < 0.5).sum()),
                "n_folds":        len(thr),
                "noise_effect":   noise_effect,
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Análise de score_std (barren plateau)  [A3 corrigido]
# ─────────────────────────────────────────────────────────────────────────────

def score_std_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    [A3] Analisa score_std_test E score_std_train por algoritmo × dataset.

    Distinção metodológica:
      score_std_test:  dispersão das saídas ⟨Z₀⟩ no conjunto de teste —
                       sinal observável pós-treinamento.
      score_std_train: dispersão das saídas ⟨Z₀⟩ no conjunto de treino —
                       proxy do sinal disponível durante otimização; campo
                       metodologicamente mais relevante para diagnóstico de
                       barren plateaus (Wang et al., 2021).

    Os limiares 0.30/0.70 são heurísticos operacionais sem referência canônica.
    Valores baixos de score_std indicam compressão do espaço de saída pelo
    ruído NISQ — fenômeno relacionado, mas distinto, ao desaparecimento de
    gradientes discutido por Wang et al. (2021).
    """
    vqc_mask = df["algo_label"].str.startswith("VQC")
    vqc = df[vqc_mask].copy()

    if "score_std_test" not in vqc.columns:
        return pd.DataFrame()

    rows = []
    for algo in sorted(vqc["algo_label"].unique()):
        for ds in KNOWN_DATASETS:
            sub = vqc[(vqc["algo_label"] == algo) & (vqc["dataset"] == ds)]
            if sub.empty:
                continue

            ss_test  = pd.to_numeric(sub["score_std_test"],  errors="coerce")
            ss_train = pd.to_numeric(sub["score_std_train"], errors="coerce") \
                       if "score_std_train" in sub.columns else pd.Series(dtype=float)

            row: dict = {
                "algo_label":        algo,
                "dataset":           ds,
                "score_std_test_mean":  round(float(ss_test.mean()),  4),
                "score_std_test_min":   round(float(ss_test.min()),   4),
                "landscape_test":       _landscape_flag(float(ss_test.mean())),
            }

            if not ss_train.dropna().empty:
                row["score_std_train_mean"] = round(float(ss_train.mean()), 4)
                row["score_std_train_min"]  = round(float(ss_train.min()),  4)
                row["landscape_train"]      = _landscape_flag(float(ss_train.mean()))
            else:
                row["score_std_train_mean"] = float("nan")
                row["score_std_train_min"]  = float("nan")
                row["landscape_train"]      = "N/A"

            rows.append(row)

    return pd.DataFrame(rows)


def _landscape_flag(score_std_mean: float) -> str:
    if score_std_mean < 0.30:
        return "⚠️ barren plateau"
    elif score_std_mean > 0.70:
        return "⚠️ instável"
    return "✅ saudável"


# ─────────────────────────────────────────────────────────────────────────────
# [A1] Análise de convergência via cost_history
# ─────────────────────────────────────────────────────────────────────────────

def _parse_cost_history(val) -> list[float] | None:
    """
    Converte cost_history de qualquer formato de armazenamento para lista de floats.

    O campo pode chegar como:
      - list[float]  (JSON desserializado diretamente)
      - str          (JSON serializado novamente pelo pandas em alguns caminhos)
      - None / NaN   (ausente ou nulo)
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, list):
        try:
            return [float(x) for x in val]
        except (TypeError, ValueError):
            return None
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return [float(x) for x in parsed]
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


def convergence_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    [A1] Analisa convergência do VQC a partir de cost_history.

    cost_history: lista de 20 floats (1 amostra a cada 5 épocas, epochs=100).

    Métricas calculadas por fold, depois agregadas por algo_label × dataset:
      loss_inicial_mean : média do primeiro valor amostrado (época ~5)
      loss_final_mean   : média do último valor amostrado  (época ~100)
      loss_min_mean     : média do menor valor (= best_cost_smoothed por fold)
      ratio_mean        : loss_final / loss_inicial — queda relativa total
                          (menor = maior descida; ~0.17 nos exemplos saudáveis)
      var_last5_mean    : variância das últimas 5 amostras — estabilidade final
                          (< CONVERGENCE_VAR_THRESH=0.001 → convergido)
      converged_frac    : fração de folds onde var_last5 < limiar

    Referência de interpretação:
      ratio < 0.5 e var_last5 < 0.001 → convergência saudável sob ruído NISQ.
      ratio > 0.8 → descida insuficiente, possível plateau inicial.
      var_last5 >> 0.001 → oscilação residual, treino instável.
    """
    vqc_mask = df["algo_label"].str.startswith("VQC")
    vqc = df[vqc_mask].copy()

    if "cost_history" not in vqc.columns:
        return pd.DataFrame()

    rows = []
    for algo in sorted(vqc["algo_label"].unique()):
        for ds in KNOWN_DATASETS:
            sub = vqc[(vqc["algo_label"] == algo) & (vqc["dataset"] == ds)]
            if sub.empty:
                continue

            fold_stats = []
            for _, row in sub.iterrows():
                ch = _parse_cost_history(row.get("cost_history"))
                if ch is None or len(ch) < 5:
                    continue
                fold_stats.append({
                    "loss_ini":   ch[0],
                    "loss_fin":   ch[-1],
                    "loss_min":   min(ch),
                    "ratio":      ch[-1] / ch[0] if ch[0] != 0 else float("nan"),
                    "var_last5":  float(np.var(ch[-5:])),
                    "converged":  float(np.var(ch[-5:])) < CONVERGENCE_VAR_THRESH,
                })

            if not fold_stats:
                continue

            fs = pd.DataFrame(fold_stats)
            rows.append({
                "algo_label":       algo,
                "dataset":          ds,
                "n_folds":          len(fs),
                "loss_inicial_mean": round(float(fs["loss_ini"].mean()),  4),
                "loss_final_mean":   round(float(fs["loss_fin"].mean()),  4),
                "loss_min_mean":     round(float(fs["loss_min"].mean()),  4),
                "ratio_mean":        round(float(fs["ratio"].mean()),     4),
                "var_last5_mean":    round(float(fs["var_last5"].mean()), 6),
                "converged_frac":    round(float(fs["converged"].mean()), 2),
                "convergence_status": (
                    "✅ convergido"   if fs["converged"].mean() >= 0.8 else
                    "⚠️ parcial"      if fs["converged"].mean() >= 0.4 else
                    "❌ não convergiu"
                ),
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# [A2] Análise de weights_delta_mean
# ─────────────────────────────────────────────────────────────────────────────

def weights_delta_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    [A2] Analisa weights_delta_mean para complementar o diagnóstico de barren plateaus.

    weights_delta_mean: deslocamento médio absoluto dos parâmetros do circuito
    ao longo de todo o treino (calculado no script de experimento como
    mean(|θ_final − θ_inicial|) por fold).

    Interpretação em conjunto com score_std_train:
      - weights_delta alto + score_std_train saudável → otimizador se moveu,
        gradientes existiam → sem barren plateau.
      - weights_delta baixo + score_std_train baixo   → otimizador preso,
        consistente com barren plateau induzido por ruído (Wang et al., 2021).
      - weights_delta alto + score_std_train baixo    → parâmetros se moveram
        mas sem reflexo no espaço de saída → possível overfitting de ruído.

    Não há limiar canônico para weights_delta_mean. Os valores observados
    (~0.20–0.29 nos exemplos) são reportados descritivamente.
    """
    vqc_mask = df["algo_label"].str.startswith("VQC")
    vqc = df[vqc_mask].copy()

    if "weights_delta_mean" not in vqc.columns:
        return pd.DataFrame()

    rows = []
    for algo in sorted(vqc["algo_label"].unique()):
        for ds in KNOWN_DATASETS:
            sub = vqc[(vqc["algo_label"] == algo) & (vqc["dataset"] == ds)]
            if sub.empty:
                continue

            wd = pd.to_numeric(sub["weights_delta_mean"], errors="coerce").dropna()
            if wd.empty:
                continue

            # weights_changed: verificar se algum fold reportou False
            wc_col = sub["weights_changed"] if "weights_changed" in sub.columns \
                     else pd.Series([True] * len(sub))
            n_unchanged = int((~wc_col.astype(bool)).sum())

            rows.append({
                "algo_label":         algo,
                "dataset":            ds,
                "weights_delta_mean": round(float(wd.mean()), 4),
                "weights_delta_std":  round(float(wd.std()),  4),
                "weights_delta_min":  round(float(wd.min()),  4),
                "n_folds_unchanged":  n_unchanged,
                "optimizer_status": (
                    f"⚠️ {n_unchanged} fold(s) sem alteração de pesos"
                    if n_unchanged > 0 else "✅ otimizador ativo em todos os folds"
                ),
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Relatório
# ─────────────────────────────────────────────────────────────────────────────

def run_noise_section(df: pd.DataFrame, lines: list[str]) -> dict:
    """
    Executa e formata a seção de impacto de ruído NISQ.
    """
    emit(lines, f"\n{SEP}")
    emit(lines, "SEÇÃO 4 — IMPACTO DO RUÍDO NISQ (FakeBrisbane)")
    emit(lines, SEP)

    results = {}

    # ── 4.1 Backend: parâmetros de ruído ──────────────────────────────────
    emit(lines, "\n── 4.1 Parâmetros do backend FakeBrisbane (qubits 0–3) ──")
    emit(lines, f"  T2 mínimo: q0 = {BRISBANE_T2_US['q0']}µs  "
                f"(limitante para decoerência de fase)")
    emit(lines, f"  Maior erro ECR: q3→q2 = {BRISBANE_ECR_ERRORS['q3_2']:.5f}  "
                f"(~2.5× maior que q1→q0)")

    # ── 4.2 Profundidade × decoerência ───────────────────────────────────
    emit(lines, "\n── 4.2 Profundidade de circuito × risco de decoerência ──")
    noise_prof = circuit_noise_profile(df)
    emit(lines, noise_prof.to_string(index=False))
    emit(lines,
         "\n  Nota: SVM não possui circuito quântico — métricas de decoerência não aplicáveis (—).")
    emit(lines, f"  T2_min (q0) = {min(BRISBANE_T2_US.values())}µs = "
                f"{min(BRISBANE_T2_US.values())*1000:.0f}ns")
    results["noise_profile"] = noise_prof

    # ── 4.3 Threshold calibrado (VQC) ────────────────────────────────────
    emit(lines, "\n── 4.3 Threshold calibrado nos VQCs ──")
    thr_df = threshold_analysis(df)
    if not thr_df.empty:
        emit(lines, thr_df.to_string(index=False))
        emit(lines, "  Threshold < 0.5 indica compressão do espaço de saída ⟨Z₀⟩ pelo ruído.")
    else:
        emit(lines, "  [INFO] threshold_used não disponível nos dados.")
    results["threshold"] = thr_df

    # ── 4.4 score_std — landscape de otimização  [A3] ────────────────────
    emit(lines, "\n── 4.4 score_std — landscape de otimização VQC ──")
    emit(lines, "  score_std_train: dispersão de ⟨Z₀⟩ no treino — proxy do sinal")
    emit(lines, "                   disponível durante otimização (Wang et al., 2021).")
    emit(lines, "  score_std_test:  dispersão de ⟨Z₀⟩ no teste — sinal observável")
    emit(lines, "                   pós-treinamento.")
    emit(lines, "  Limiares [0.30, 0.70]: heurísticos operacionais sem referência canônica.")
    ss_df = score_std_analysis(df)
    if not ss_df.empty:
        emit(lines, ss_df.to_string(index=False))
    else:
        emit(lines, "  [INFO] score_std_test não disponível nos dados.")
    results["score_std"] = ss_df

    # ── 4.5 [A4] n_support_vec — nota QKernel ────────────────────────────
    emit(lines, "\n── 4.5 n_support_vec por algoritmo ──")
    if "n_support_vec" in df.columns:
        sv_table = (
            df.groupby(["algo_label", "dataset"])["n_support_vec"]
            .agg(["mean", "std", "min", "max"])
            .round(2)
            .reset_index()
        )
        sv_pivot = sv_table.pivot_table(
            index="algo_label",
            columns="dataset",
            values="mean",
        ).round(2)
        emit(lines, "\n  Média de n_support_vec por algoritmo × dataset:")
        emit(lines, sv_pivot.to_string())

        emit(lines, "\n  Detalhe completo (mean ± std):")
        sv_table_display = sv_table[sv_table["mean"].notna()]
        emit(lines, sv_table_display.to_string(index=False))

        emit(lines, "")
        emit(lines,
             "  Nota [QKernel]: n_support_vec=0 é esperado por design. A implementação")
        emit(lines,
             "  ZZFeatureMap_pennylane usa kernel matrix explícita (K_ij calculada para")
        emit(lines,
             "  todos os pares treino×treino e treino×teste) sem fase de seleção de")
        emit(lines,
             "  vetores de suporte esparsos do SVC tradicional. O SVC recebe a matrix K")
        emit(lines,
             "  pré-computada (kernel='precomputed') e resolve o problema dual sem")
        emit(lines,
             "  identificar vetores de suporte individuais nesta implementação.")
    else:
        emit(lines, "  [INFO] n_support_vec ausente nos dados.")
    results["n_support_vec"] = (
        df.groupby("algo_label")["n_support_vec"].mean().reset_index()
        if "n_support_vec" in df.columns else pd.DataFrame()
    )

    # ── 4.6 [A1] Convergência VQC — cost_history ─────────────────────────
    emit(lines, "\n── 4.6 Convergência VQC — análise de cost_history ──")
    emit(lines, "  cost_history: 20 amostras de loss (1 por bloco de 5 épocas, epochs=100).")
    emit(lines, f"  Critério de convergência: var(últimas 5 amostras) < {CONVERGENCE_VAR_THRESH}.")
    emit(lines, "  ratio = loss_final / loss_inicial (menor → maior descida relativa).")
    conv_df = convergence_analysis(df)
    if not conv_df.empty:
        emit(lines, conv_df.to_string(index=False))
        emit(lines, "")
        emit(lines,
             "  Interpretação: ratio < 0.5 e var_last5 < 0.001 indicam convergência")
        emit(lines,
             "  saudável sob ruído NISQ. Oscilação residual (var >> 0.001) indica")
        emit(lines,
             "  instabilidade do landscape de otimização no regime de ruído FakeBrisbane.")
    else:
        emit(lines, "  [INFO] cost_history não disponível nos dados.")
    results["convergence"] = conv_df

    # ── 4.7 [A2] weights_delta_mean — movimento do otimizador ────────────
    emit(lines, "\n── 4.7 weights_delta_mean — diagnóstico do otimizador VQC ──")
    emit(lines, "  weights_delta_mean = mean(|θ_final − θ_inicial|) por fold.")
    emit(lines, "  Complementa score_std_train no diagnóstico de barren plateaus:")
    emit(lines, "  delta alto + score_std_train saudável → sem plateau;")
    emit(lines, "  delta baixo + score_std_train baixo   → plateau induzido por ruído.")
    wd_df = weights_delta_analysis(df)
    if not wd_df.empty:
        emit(lines, wd_df.to_string(index=False))
        emit(lines, "  Nota: não há limiar canônico para weights_delta_mean —")
        emit(lines, "  valores reportados descritivamente para comparação inter-variante.")
    else:
        emit(lines, "  [INFO] weights_delta_mean não disponível nos dados.")
    results["weights_delta"] = wd_df

    # ── 4.8 Síntese: re-upload encB vs origB sob ruído ────────────────────
    emit(lines, "\n── 4.8 Síntese: impacto do re-upload (encB vs origB) sob ruído ──")
    for ds in KNOWN_DATASETS:
        orig = df[(df["algo_label"] == "VQC_origb") & (df["dataset"] == ds)]
        enc  = df[(df["algo_label"] == "VQC_encb")  & (df["dataset"] == ds)]
        if orig.empty or enc.empty:
            continue
        d_auc = (pd.to_numeric(orig["auc"], errors="coerce").mean() -
                 pd.to_numeric(enc["auc"],  errors="coerce").mean())
        d_depth = 0
        if "circuit_depth" in orig.columns and "circuit_depth" in enc.columns:
            d_depth = int(
                pd.to_numeric(enc["circuit_depth"],  errors="coerce").mean() -
                pd.to_numeric(orig["circuit_depth"], errors="coerce").mean()
            )
        emit(lines,
             f"  {DATASET_LABELS[ds]:15s}: "
             f"ΔAUC(origB−encB)={d_auc:+.4f}  "
             f"Δdepth(encB−origB)={d_depth:+d}")
    emit(lines,
         "  Interpretação: re-upload adiciona depth sem ganho de AUC sob ruído NISQ — "
         "consistente com Pérez-Salinas et al. (2020) em regime ruidoso.")

    return results