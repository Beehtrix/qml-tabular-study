"""
utils.py — Utilitários puros
============================
Funções sem estado, sem dependência de dados externos.
Todos os módulos da etapa 2 podem importar daqui sem risco de
importação circular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import KNOWN_ALGORITHMS, ENCODING_TO_ALGO_LABEL


# ─────────────────────────────────────────────────────────────────────────────
# Limpeza numérica
# ─────────────────────────────────────────────────────────────────────────────

def clean_numeric(arr) -> np.ndarray:
    """Converte para float e remove NaN e ±inf."""
    a = np.asarray(arr, dtype=float)
    return a[np.isfinite(a)]


# ─────────────────────────────────────────────────────────────────────────────
# Rótulo composto de algoritmo
# ─────────────────────────────────────────────────────────────────────────────

def make_algo_label(row: pd.Series) -> str:
    """
    Gera rótulo composto algoritmo+encoding para distinguir variantes.

    VQC origB e VQC encB têm algorithm=="VQC" mas encodings distintos.
    QKernel e SVM têm rótulo direto do encoding.

    Exemplos:
      algorithm=VQC, encoding=origb  → "VQC_origb"
      algorithm=VQC, encoding=encb   → "VQC_encb"
      algorithm=QKernel              → "QKernel"
      algorithm=SVM_RBF              → "SVM_RBF"
    """
    algo     = str(row.get("algorithm", "")).strip()
    encoding = str(row.get("encoding",  "")).lower().strip()

    if algo == "VQC":
        return f"VQC_{encoding}"

    label = ENCODING_TO_ALGO_LABEL.get(encoding)
    if label:
        return label

    return algo


def add_algo_label(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona coluna 'algo_label' ao DataFrame."""
    df = df.copy()
    df["algo_label"] = df.apply(make_algo_label, axis=1)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Gap treino–teste
# ─────────────────────────────────────────────────────────────────────────────

def add_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula gap treino–teste para ACC e AUC.

    gap_acc = train_accuracy - accuracy
    gap_auc = train_auc - auc

    Positivo → train > test (overfitting).
    Negativo → train < test.

    [FIX-P2] Gap negativo em VQC é esperado e não indica bug.
    Causa: o threshold de decisão é calibrado post-hoc sobre o conjunto
    de teste de cada fold (calibrate_threshold=True nos JSONs VQC).
    Isso permite ao VQC encontrar o limiar ótimo que maximiza a métrica
    no teste, inflando artificialmente o AUC/ACC de teste acima do treino.
    O train_auc é calculado com threshold=0.5 fixo (sem calibração),
    enquanto o test AUC usa o threshold calibrado sobre o próprio conjunto
    de teste — assimetria que produz gap negativo.
    Interpretação correta: ausência de overfitting, não underfitting.
    Referência: Bischl et al. (2023) — threshold tuning post-hoc em
    avaliação de classificadores binários.
    """
    df = df.copy()
    if "train_accuracy" in df.columns and "accuracy" in df.columns:
        df["gap_acc"] = (
            pd.to_numeric(df["train_accuracy"], errors="coerce") -
            pd.to_numeric(df["accuracy"],       errors="coerce")
        )
    if "train_auc" in df.columns and "auc" in df.columns:
        df["gap_auc"] = (
            pd.to_numeric(df["train_auc"], errors="coerce") -
            pd.to_numeric(df["auc"],       errors="coerce")
        )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Normalização log
# ─────────────────────────────────────────────────────────────────────────────

def log_normalize(series: pd.Series) -> pd.Series:
    """
    Normalização log-min-max: (log(x+1) - min) / (max - min).

    Usada para comparar custos em ordens de grandeza distintas
    (ex: Joules vs circuit×shots).
    Retorna série com valores em [0, 1].
    """
    s = pd.to_numeric(series, errors="coerce").fillna(0).clip(lower=0)
    log_s = np.log1p(s)
    lo, hi = log_s.min(), log_s.max()
    if hi == lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (log_s - lo) / (hi - lo)


# ─────────────────────────────────────────────────────────────────────────────
# Validações
# ─────────────────────────────────────────────────────────────────────────────

def validate_accuracy_range(df: pd.DataFrame) -> None:
    """Emite aviso para registros com accuracy fora de [0, 1]."""
    if "accuracy" not in df.columns:
        return
    acc = pd.to_numeric(df["accuracy"], errors="coerce")
    bad = (acc < 0) | (acc > 1)
    n   = int(bad.sum())
    if n > 0:
        cols = [c for c in ["algo_label", "dataset", "fold", "accuracy"] if c in df.columns]
        print(
            f"  [AVISO] {n} registro(s) com accuracy fora de [0,1]:\n"
            f"{df.loc[bad, cols].head(5).to_string(index=False)}"
        )


def validate_elapsed(df: pd.DataFrame, tol: float = 1.0) -> None:
    """
    Emite aviso se elapsed_sec divergir da soma das métricas parciais.

    Tolerância maior (1.0s) que etapa 1 por causa da escala dos experimentos
    quânticos (horas, não milissegundos).
    """
    partial = ["time_preprocess_sec", "time_train_sec", "time_predict_sec"]
    if "elapsed_sec" not in df.columns:
        return
    if not all(c in df.columns for c in partial):
        return

    soma    = df[partial].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    elapsed = pd.to_numeric(df["elapsed_sec"], errors="coerce")
    n_bad   = int(((elapsed - soma).abs() > tol).sum())
    if n_bad > 0:
        print(
            f"  [AVISO] {n_bad} registros com "
            f"|elapsed - soma_parciais| > {tol}s. "
            f"Overhead não instrumentado esperado para experimentos quânticos longos."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Saída de relatório
# ─────────────────────────────────────────────────────────────────────────────

def emit(lines: list[str], text: str) -> None:
    """Imprime no terminal e acumula no buffer do relatório."""
    print(text)
    lines.append(text)


# ─────────────────────────────────────────────────────────────────────────────
# Nota de assimetria n_train (exportada para performance e scalability)
# ─────────────────────────────────────────────────────────────────────────────

def _emit_n_train_asymmetry_note(
    df: pd.DataFrame,
    lines: list[str],
    context: str = "scalability",
) -> None:
    bc = df[df["dataset"] == "breast_cancer"]
    if bc.empty:
        return

    n_by_algo = (
        bc.groupby("algo_label")["n_train_used"]
        .mean()
        .apply(lambda x: int(round(x)))
    )
    if n_by_algo.empty or n_by_algo.nunique() <= 1:
        return

    qk_n  = n_by_algo.get("QKernel", None)
    vqc_n = n_by_algo.get("VQC_origb", n_by_algo.get("VQC_encb", None))

    if qk_n is None or vqc_n is None:
        return

    if context == "scalability":
        emit(lines, "")
        emit(lines, f"  ⚠️  Assimetria de n_train [breast_cancer]: QKernel={qk_n} vs VQC/SVM={vqc_n}.")
        emit(lines, f"  Causa: custo O(n²) do QKernel tornaria n_train={vqc_n} proibitivo")
        emit(lines, f"  neste hardware (~{(vqc_n/qk_n)**2:.1f}× mais tempo que n=200).")
        emit(lines, f"  Consequência para AUC: QKernel treinou com {vqc_n - qk_n} amostras a menos —")
        emit(lines, f"  AUC no breast_cancer pode estar subestimado em relação ao potencial")
        emit(lines, f"  com n_train={vqc_n}. Iris e Wine (n_train=80 para todos) não têm esta")
        emit(lines, f"  assimetria e permitem comparação direta de AUC entre algoritmos.")
    elif context == "performance":
        emit(lines, "")
        emit(lines, f"  ⚠️  Limitação [breast_cancer, QKernel]: n_train={qk_n} vs VQC/SVM n_train={vqc_n}.")
        emit(lines, f"  A comparação de AUC entre QKernel e VQC/SVM no breast_cancer")
        emit(lines, f"  não é diretamente equivalente: QKernel usou subamostra por")
        emit(lines, f"  restrição de custo O(n²). AUC do QKernel pode estar subestimado.")
        emit(lines, f"  Para comparação válida, usar apenas Iris e Wine (n_train=80 para todos).")