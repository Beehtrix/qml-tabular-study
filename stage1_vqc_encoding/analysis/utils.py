"""
utils.py — Utilitários puros
============================
Funções sem estado e sem dependência de dados externos.
Todos os outros módulos podem importar daqui sem risco de importação circular.
"""

from __future__ import annotations

import re
from collections import Counter
import numpy as np
import pandas as pd

from config import KNOWN_ENCODINGS, KNOWN_PREPS


# ─────────────────────────────────────────────────────────────────────────────
# Limpeza numérica
# ─────────────────────────────────────────────────────────────────────────────

def clean_numeric(arr) -> np.ndarray:
    """
    Converte para float e remove NaN e ±inf.

    np.isfinite filtra os três casos problemáticos:
      - NaN  → valores ausentes ou falhas de parse
      - +inf → timeouts de simulação quântica reportados como inf
      - -inf → improvável, mas defensivamente removido

    Correção-4: versão anterior usava ~np.isnan (não filtrava inf).
    """
    a = np.asarray(arr, dtype=float)
    return a[np.isfinite(a)]


def mode(arr):
    """
    Calcula a moda de um array.

    Retorna:
      - valor único da moda, se existir
      - np.nan para array vazio
      - menor valor em caso de empate (comportamento determinístico)

    Implementação baseada em Counter para evitar dependência de scipy.stats.mode,
    cujo comportamento mudou entre versões do SciPy.
    """
    a = clean_numeric(arr)

    if len(a) == 0:
        return np.nan

    counts = Counter(a)
    max_count = max(counts.values())

    modes = [k for k, v in counts.items() if v == max_count]

    return min(modes)

def coerce_noise_levels(series: pd.Series) -> pd.Series:
    """
    Normaliza noise_level para float64.

    Garante que 0 (int) e 0.0 (float) sejam tratados como o mesmo valor
    nos merges — evita falha silenciosa de pareamento por type mismatch.
    """
    return pd.to_numeric(series, errors="coerce")


# ─────────────────────────────────────────────────────────────────────────────
# Saída de relatório
# ─────────────────────────────────────────────────────────────────────────────

def _emit(lines: list[str], text: str) -> None:
    """Imprime no terminal e acumula no buffer do relatório."""
    print(text)
    lines.append(text)


# ─────────────────────────────────────────────────────────────────────────────
# Parse de metadados de experimento
# ─────────────────────────────────────────────────────────────────────────────

def parse_prep_from_key(key: str, df: pd.DataFrame | None = None) -> str | None:
    """
    Extrai o prep de um experimento.

    Estratégia:
      1. Consulta a coluna 'prep' do DataFrame (fonte primária).
      2. Fallback: busca por regex na chave gerada por detect_key.

    Retorna None se prep não for reconhecido em KNOWN_PREPS.
    """
    if df is not None and "prep" in df.columns:
        val = str(df["prep"].iloc[0]).lower()
        if val in KNOWN_PREPS:
            return val
    for prep in KNOWN_PREPS:
        if re.search(rf'_{re.escape(prep)}(_\d+q)?$', key):
            return prep
    return None


def parse_encoding_from_key(key: str, df: pd.DataFrame | None = None) -> str | None:
    """
    Extrai o encoding de um experimento.

    Estratégia:
      1. Consulta a coluna 'encoding' do DataFrame (fonte primária).
      2. Fallback: procura partes da chave que estejam em KNOWN_ENCODINGS.

    Retorna None se encoding não for reconhecido em KNOWN_ENCODINGS.
    """
    if df is not None and "encoding" in df.columns:
        return str(df["encoding"].iloc[0]).lower()
    for part in key.split("_"):
        if part.lower() in KNOWN_ENCODINGS:
            return part.lower()
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Validações
# ─────────────────────────────────────────────────────────────────────────────

def validate_accuracy_range(df: pd.DataFrame) -> None:
    """
    Valida se accuracy está no intervalo [0,1].

    Emite aviso para registros inválidos, mas não interrompe a execução.
    Usado por loader.py após concatenação dos experimentos.
    """
    if "accuracy" not in df.columns:
        return

    acc_num = pd.to_numeric(df["accuracy"], errors="coerce")

    out_of_range = (acc_num < 0) | (acc_num > 1)
    n_invalid = out_of_range.sum()

    if n_invalid > 0:
        cols = [
            c for c in ["algorithm", "dataset", "fold", "accuracy"]
            if c in df.columns
        ]

        bad = df.loc[out_of_range, cols].head(5)

        print(
            f"  [AVISO] {n_invalid} registro(s) com accuracy fora "
            f"de [0,1]. Primeiros {len(bad)}:\n"
            f"{bad.to_string(index=False)}\n"
            f"  Verifique o pipeline de geração dos JSONs."
        )


def check_group_balance(
    group_sizes: list[int],
    threshold: float = 3.0,
) -> str | None:

    """
    Verifica se os grupos estão balanceados para ANOVA.

    Retorna uma string de aviso se a razão max/min exceder o threshold,
    ou se algum grupo tiver zero observações.
    Retorna None se os grupos estiverem balanceados.
    """
    if not group_sizes or min(group_sizes) == 0:
        return "[AVISO] Grupo com zero observações detectado."
    ratio = max(group_sizes) / min(group_sizes)
    if ratio > threshold:
        return (
            f"[AVISO DE BALANCEAMENTO] Grupos desiguais "
            f"(n={group_sizes}, razão={ratio:.1f}x). ANOVA pode ser enviesada."
        )
    return None


def normalize_noise_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que noise_level seja float64 no DataFrame.

    Aplica antes de merges que usam noise_level como chave,
    evitando falha silenciosa por int vs float (Correção-1).
    """
    if "noise_level" in df.columns:
        df = df.copy()
        df["noise_level"] = pd.to_numeric(df["noise_level"], errors="coerce").round(6)
    return df
