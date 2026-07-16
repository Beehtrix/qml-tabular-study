"""
descriptives.py — Estatísticas Descritivas
===========================================
Responsabilidade principal: calcular estatísticas descritivas e
utilitários auxiliares para sumarização e avaliação da heterogeneidade
entre datasets.

FUNÇÕES PRINCIPAIS
──────────────────
  descriptive_stats   — dict com n, média, mediana, DP, IC 95%, min, max
  print_desc          — formata dict para o relatório
  time_desc_table     — tabela de descritivas de tempo agrupada por coluna
  extract_accuracy    — extrai accuracy de um algoritmo num DataFrame
  extract_by_noise    — extrai accuracy estratificada por noise_level

NOTAS DE DESIGN
───────────────
  - clean_numeric() é chamado internamente — o chamador não precisa
    pré-limpar os arrays.
  - Todas as funções retornam valores NaN (não levantam exceção) quando
    n < 2 ou array vazio — o chamador decide como tratar.
  - time_desc_table aceita group_col genérico: pode agrupar por
    "algorithm", "exp_key", "noise_level" ou qualquer outra coluna.

COMPATIBILIDADE COM OS JSONs
─────────────────────────────
  Os JSONs têm noise_levels = {0.0, 0.001, 0.005, 0.01, 0.05} e
  colunas de tempo opcionais (time_train_sec, time_predict_sec,
  time_preprocess_sec ausentes em dell/nitro/rpi — apenas elapsed_sec).
  extract_by_noise usa .unique() e nunca assume quais valores existem.
  time_desc_table verifica presença da coluna antes de acessá-la.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from config import SEP, SEP2
from utils import clean_numeric, _emit


# ─────────────────────────────────────────────────────────────────────────────
# Descritivas univariadas
# ─────────────────────────────────────────────────────────────────────────────

def descriptive_stats(values, label: str = "") -> dict:
    """
    Calcula estatísticas descritivas completas para um array de valores.

    Parâmetros
    ----------
    values : array-like
        Valores numéricos. NaN e ±inf são removidos internamente.
    label : str
        Rótulo identificador (ex: nome do experimento), incluído no dict.

    Retorna
    -------
    dict com campos:
        label, n, n_valid, mean, median, std, variance, sem,
        ci95_low, ci95_high, min, max

    Campos são NaN quando n_valid < 2 (CI, DP, SEM não definidos para n=1).
    Não levanta exceção para array vazio — retorna dict com NaN em tudo.
    """
    n = len(np.asarray(values).flatten())
    clean = clean_numeric(values)
    nc = len(clean)

    if nc == 0:
        return dict(
            label=label, n=n, n_valid=0,
            mean=float("nan"), median=float("nan"),
            std=float("nan"), variance=float("nan"), sem=float("nan"),
            ci95_low=float("nan"), ci95_high=float("nan"),
            min=float("nan"), max=float("nan"),
        )

    mean = float(np.mean(clean))
    median = float(np.median(clean))
    std = float(np.std(clean, ddof=1)) if nc >= 2 else float("nan")
    var = float(np.var(clean, ddof=1)) if nc >= 2 else float("nan")
    sem_v = float(stats.sem(clean)) if nc >= 2 else float("nan")

    if nc >= 2:
        ci_low, ci_high = stats.t.interval(
            0.95, df=nc - 1, loc=mean, scale=sem_v
        )
        ci_low, ci_high = float(ci_low), float(ci_high)
    else:
        ci_low = ci_high = float("nan")

    return dict(
        label=label, n=n, n_valid=nc,
        mean=mean, median=median,
        std=std, variance=var, sem=sem_v,
        ci95_low=ci_low, ci95_high=ci_high,
        min=float(np.min(clean)), max=float(np.max(clean)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Formatação para o relatório
# ─────────────────────────────────────────────────────────────────────────────

def print_desc(d: dict) -> None:
    """
    Imprime dict de descriptive_stats formatado como tabela no terminal.

    Layout:
        Métrica            Valor
        --------------------------------
        n                      30
        n válidos              28
        Média            0.923456
        ...
    """
    print(f"    {'Métrica':<20} {'Valor':>12}")
    print(f"    {'-' * 34}")
    rows = [
        ("n", "n"),
        ("n_valid", "n válidos"),
        ("mean", "Média"),
        ("median", "Mediana"),
        ("std", "Desvio Padrão"),
        ("variance", "Variância"),
        ("sem", "Erro Padrão"),
        ("ci95_low", "IC 95% inferior"),
        ("ci95_high", "IC 95% superior"),
        ("min", "Mínimo"),
        ("max", "Máximo"),
    ]
    for key, lbl in rows:
        v = d.get(key, float("nan"))
        if isinstance(v, float):
            print(f"    {lbl:<20} {v:>12.6f}")
        else:
            print(f"    {lbl:<20} {v!s:>12}")


# ─────────────────────────────────────────────────────────────────────────────
# Tabela de tempo agrupada
# ─────────────────────────────────────────────────────────────────────────────

def time_desc_table(
        df: pd.DataFrame,
        group_col: str,
        metric: str,
) -> pd.DataFrame:
    """
    Gera tabela de descritivas de uma métrica de tempo agrupada por coluna.

    Uso típico:
        time_desc_table(df, "algorithm", "time_train_sec")
        time_desc_table(vqc_df, "exp_key", "time_train_sec")
        time_desc_table(vqc_df, "noise_level", "elapsed_sec")

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame com a métrica e a coluna de agrupamento.
    group_col : str
        Coluna pela qual agrupar (ex: "algorithm", "exp_key").
    metric : str
        Coluna numérica a sumarizar (ex: "time_train_sec").

    Retorna
    -------
    pd.DataFrame vazio se a métrica não existir ou não houver dados.
    Colunas: [group_col, "n", "mean", "median", "std", "min", "max"]

    Nota: NaN e ±inf são removidos internamente por clean_numeric().
    Grupos com zero valores válidos são omitidos silenciosamente.
    """
    if metric not in df.columns or group_col not in df.columns:
        return pd.DataFrame()

    rows = []
    for grp, sub in df.groupby(group_col, sort=True):
        vals = clean_numeric(
            pd.to_numeric(sub[metric], errors="coerce").values
        )
        if len(vals) == 0:
            continue
        rows.append({
            group_col: grp,
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Extração de accuracy
# ─────────────────────────────────────────────────────────────────────────────

def extract_accuracy(df: pd.DataFrame, algorithm: str) -> np.ndarray:
    """
    Extrai todos os valores de accuracy de um algoritmo num DataFrame.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame de um único experimento (frames[key]).
    algorithm : str
        Ex: "VQC", "SVM".

    Retorna
    -------
    np.ndarray com todos os valores de accuracy (inclui todos os noise_levels).
    Para análises estratificadas por noise_level, use extract_by_noise().

    Levanta ValueError se não houver registros para o algoritmo.
    """
    sub = df[df["algorithm"] == algorithm]["accuracy"]
    if sub.empty:
        raise ValueError(f"Nenhum resultado para algoritmo '{algorithm}'")
    return clean_numeric(pd.to_numeric(sub, errors="coerce").values)


def extract_by_noise(
        df: pd.DataFrame,
        algorithm: str,
        metric: str = "accuracy",
) -> dict[float, np.ndarray]:
    """
    Extrai uma métrica estratificada por noise_level para um algoritmo.

    Uso principal: comparação de encodings por nível de ruído (MÉDIO-E5),
    e resumo executivo estratificado (MÉDIO-D5).

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame de um único experimento.
    algorithm : str
        Ex: "VQC".
    metric : str
        Coluna a extrair (padrão: "accuracy"). Aceita "f1",
        "time_train_sec", etc.

    Retorna
    -------
    dict[float, np.ndarray]
        Chave: noise_level (float arredondado a 6 casas).
        Valor: array de valores limpos para aquele noise_level.
        Dict vazio se noise_level não existir ou métrica ausente.

    Os noise_levels são ordenados crescentemente.
    Noise_levels com zero valores válidos são omitidos.
    """
    sub = df[df["algorithm"] == algorithm]

    if "noise_level" not in sub.columns or metric not in sub.columns:
        return {}

    result: dict[float, np.ndarray] = {}
    for nl in sorted(sub["noise_level"].dropna().unique()):
        nl_f = round(float(nl), 6)
        mask = np.isclose(sub["noise_level"].values, nl_f)
        vals = clean_numeric(
            pd.to_numeric(sub[mask][metric], errors="coerce").values
        )
        if len(vals) > 0:
            result[nl_f] = vals

    return result


def get_noise_levels(df: pd.DataFrame, algorithm: str) -> list[float]:
    """
    Retorna noise_levels únicos e ordenados para um algoritmo num DataFrame.

    Utilitário para iterar sobre noise_levels sem repetir lógica de
    extração. Retorna lista vazia se noise_level estiver ausente.
    """
    sub = df[df["algorithm"] == algorithm]
    if "noise_level" not in sub.columns:
        return []
    return sorted(
        round(float(nl), 6)
        for nl in sub["noise_level"].dropna().unique()
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tabela resumo executivo (multi-experimento)
# ─────────────────────────────────────────────────────────────────────────────
def _single_meta(df: pd.DataFrame, col: str, fallback: str = "?") -> str:
    if col not in df.columns:
        return fallback
    unique = df[col].dropna().unique()
    if len(unique) == 1:
        return str(unique[0])
    # Mais de um valor: frame heterogêneo — retorna aviso legível
    return f"[MIXED:{','.join(str(v) for v in unique)}]"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de relatório
# ─────────────────────────────────────────────────────────────────────────────

def emit_desc(
        values,
        label: str,
        lines: list[str],
        prefix: str = "  ── Descritivas",
) -> dict:
    """
    Calcula e emite descritivas de um array no relatório.

    Wrapper conveniente:
        descriptive_stats() + print_desc() + append em lines.

    Retorna o dict de descritivas para reutilização posterior.
    """

    _emit(lines, f"\n{prefix}: {label} ──")

    d = descriptive_stats(values, label)

    # Formata as mesmas linhas que print_desc imprime, mas para o buffer
    rows = [
        ("n", "n", d.get("n")),
        ("n_valid", "n válidos", d.get("n_valid")),
        ("mean", "Média", d.get("mean")),
        ("median", "Mediana", d.get("median")),
        ("std", "Desvio Padrão", d.get("std")),
        ("variance", "Variância", d.get("variance")),
        ("sem", "Erro Padrão", d.get("sem")),
        ("ci95_low", "IC 95% inferior", d.get("ci95_low")),
        ("ci95_high", "IC 95% superior", d.get("ci95_high")),
        ("min", "Mínimo", d.get("min")),
        ("max", "Máximo", d.get("max")),
    ]
    header = f"    {'Métrica':<20} {'Valor':>12}"
    sep = f"    {'-' * 34}"
    formatted = [header, sep]
    for _, lbl, v in rows:
        if isinstance(v, float):
            formatted.append(f"    {lbl:<20} {v:>12.6f}")
        else:
            formatted.append(f"    {lbl:<20} {v!s:>12}")

    for line in formatted:
        print(line)  # terminal
        lines.append(line)  # buffer do relatório

    return d


def emit_summary_table(
        frames: dict[str, pd.DataFrame],
        algorithm: str,
        lines: list[str],
) -> pd.DataFrame:
    """
    Emite tabela resumo executivo de accuracy estratificada por dataset e
    noise_level.

    Deve receber frames já filtrados por máquina para evitar
    mistura de hardwares distintos.
    """

    _emit(lines, (
        f"\n{SEP}\n"
        f"  RESUMO EXECUTIVO — ACCURACY [{algorithm}]\n"
        f"{SEP}"
    ))

    _emit(lines, (
        "  [Estratificado por dataset e noise_level]\n"
        "  Os IC95% são reportados apenas dentro de cada dataset. "
        "  As linhas agregadas entre datasets não apresentam IC95% por não satisfazerem a hipótese de independência entre observações. "
    ))

    df_s = build_summary_rows_by_dataset(frames, algorithm)

    if df_s.empty:
        _emit(lines, "  [AVISO] Nenhum dado encontrado.")
        return

    display_cols = [
        "exp_key",
        "machine",
        "n_qubits",
        "encoding",
        "prep",
        "dataset",
        "noise_level",
        "n",
        "mean",
        "median",
        "std",
        "ci95_low",
        "ci95_high",
    ]

    display_cols = [c for c in display_cols if c in df_s.columns]

    out = df_s[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
    )

    print(out)
    lines.append(out)

    _emit(lines, (
        "\n  Teste de heterogeneidade entre datasets "
        "(Kruskal–Wallis):"
    ))

    for key, df in sorted(frames.items()):
        if algorithm not in df["algorithm"].values:
            continue

        res = dataset_heterogeneity_test(df, algorithm)

        if "error" in res:
            _emit(lines, f"    {key}: {res['error']}")
            continue

        _emit(
            lines,
            f"    {key}: H = {res['statistic']:.4f}, "
            f"p = {res['p_value']:.4f}"
        )
    return df_s

# ─────────────────────────────────────────────────────────────────────────────
# Resumo de accuracy por encoding (colapsando noise_levels)
# ─────────────────────────────────────────────────────────────────────────────

def build_encoding_summary(
        frames: dict[str, pd.DataFrame],
        algorithm: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcula accuracy média de cada configuração colapsando todos os
    noise_levels — uma linha por (encoding, prep) e uma linha por encoding.

    Retorna
    -------
    df_by_prep : pd.DataFrame
    Uma linha por (encoding, prep). Colunas: encoding, prep, n, mean,
    median, std, min e max. Intervalos de confiança não são reportados
    por agregarem resultados de múltiplos datasets.

    df_by_enc : pd.DataFrame
    Uma linha por encoding (prep colapsado), com as mesmas métricas
    descritivas.

    Uso: exibido no resumo executivo logo após a tabela estratificada
    por noise_level, para dar uma visão agregada de qual encoding performa
    melhor independentemente de ruído e pré-processamento.

    AVISO METODOLÓGICO: esta função agrega resultados de múltiplos
    noise_levels e múltiplos datasets. Portanto, os intervalos de confiança
    não são reportados, pois a agregação viola a hipótese de independência
    das observações necessária para sua interpretação. Esta tabela deve ser
    utilizada apenas como resumo descritivo. As comparações principais devem
    ser realizadas na tabela estratificada por dataset e noise_level.
    """

    # Agrupa todos os valores de accuracy por (encoding, prep)
    acc_by_enc_prep: dict[tuple[str, str], list[np.ndarray]] = {}
    acc_by_enc: dict[str, list[np.ndarray]] = {}

    for key, df in sorted(frames.items()):
        if algorithm not in df["algorithm"].values:
            continue

        sub = df[df["algorithm"] == algorithm]
        encoding = _single_meta(df, "encoding")
        prep = _single_meta(df, "prep")

        arr = clean_numeric(
            pd.to_numeric(sub["accuracy"], errors="coerce").values
        )
        if len(arr) == 0:
            continue

        key_ep = (encoding, prep)
        acc_by_enc_prep.setdefault(key_ep, []).append(arr)
        acc_by_enc.setdefault(encoding, []).append(arr)

    # ── Tabela com prep separado ──────────────────────────────────────────────
    rows_prep = []
    for (enc, prep), arrays in sorted(acc_by_enc_prep.items()):
        vals = np.concatenate(arrays)
        d = descriptive_stats(vals, f"{enc}_{prep}")
        rows_prep.append({
            "encoding": enc,
            "prep": prep,
            "n": d["n_valid"],
            "mean": d["mean"],
            "median": d["median"],
            "std": d["std"],
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "min": d["min"],
            "max": d["max"],
        })
    df_by_prep = pd.DataFrame(rows_prep)

    # ── Tabela colapsando prep ────────────────────────────────────────────────
    rows_enc = []
    for enc, arrays in sorted(acc_by_enc.items()):
        vals = np.concatenate(arrays)
        d = descriptive_stats(vals, enc)
        rows_enc.append({
            "encoding": enc,
            "n": d["n_valid"],
            "mean": d["mean"],
            "median": d["median"],
            "std": d["std"],
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "min": d["min"],
            "max": d["max"],
        })
    df_by_enc = pd.DataFrame(rows_enc)

    return df_by_prep, df_by_enc

# ── NOVAS FUNÇÕES: estratificação por dataset ──────────────────────────────

def extract_by_dataset(df, algorithm, metric="accuracy"):
    sub = df[df["algorithm"] == algorithm]
    if "dataset" not in sub.columns or metric not in sub.columns:
        return {}
    result = {}
    for ds in sorted(sub["dataset"].dropna().unique()):
        vals = clean_numeric(pd.to_numeric(sub[sub["dataset"] == ds][metric], errors="coerce").values)
        if len(vals) > 0:
            result[str(ds)] = vals
    return result


def extract_by_dataset_noise(df, algorithm, metric="accuracy"):
    sub = df[df["algorithm"] == algorithm]
    required = {"dataset", "noise_level", metric}
    if not required.issubset(sub.columns):
        return {}
    result = {}
    for ds in sorted(sub["dataset"].dropna().unique()):
        sub_ds = sub[sub["dataset"] == ds]
        for nl in sorted(sub_ds["noise_level"].dropna().unique()):
            nl_f = round(float(nl), 6)
            mask = np.isclose(sub_ds["noise_level"].values, nl_f)
            vals = clean_numeric(pd.to_numeric(sub_ds[mask][metric], errors="coerce").values)
            if len(vals) > 0:
                result[(str(ds), nl_f)] = vals
    return result


def dataset_heterogeneity_test(df, algorithm, metric="accuracy"):
    groups = extract_by_dataset(df, algorithm, metric)
    if len(groups) < 2:
        return {"error": "menos de 2 datasets encontrados"}
    stat, p = stats.kruskal(*groups.values())
    return {"test": "Kruskal-Wallis","statistic": float(stat), "p_value": float(p), "datasets": list(groups.keys()),
            "n_per_dataset": {k: len(v) for k, v in groups.items()}}


def build_summary_rows_by_dataset(frames, algorithm):
    rows = []
    for key, df in sorted(frames.items()):
        if algorithm not in df["algorithm"].values:
            continue
        machine  = _single_meta(df, "machine")
        n_qubits = _single_meta(df, "n_qubits")
        encoding = _single_meta(df, "encoding")
        prep     = _single_meta(df, "prep")

        for (ds, nl), vals in sorted(extract_by_dataset_noise(df, algorithm, "accuracy").items()):
            d = descriptive_stats(vals, f"{key}_{ds}_{nl}")
            rows.append({
                "exp_key": key, "machine": machine, "n_qubits": n_qubits,
                "encoding": encoding, "prep": prep, "dataset": ds,
                # CORREÇÃO: noise_level salvo como float para permitir
                # filtragem numérica no CSV. Formatação para exibição
                # é responsabilidade do to_string() no chamador.
                "noise_level": round(nl, 6),
                "n": d["n_valid"], "mean": d["mean"], "median": d["median"],
                "std": d["std"], "ci95_low": d["ci95_low"], "ci95_high": d["ci95_high"],
            })

        for nl, vals in sorted(extract_by_noise(df, algorithm, "accuracy").items()):
            d = descriptive_stats(vals, f"{key}_agregado_{nl}")
            rows.append({
                "exp_key": key, "machine": machine, "n_qubits": n_qubits,
                "encoding": encoding, "prep": prep,
                "dataset": "Todos os datasets (sem IC95%)",
                # CORREÇÃO: idem — float no DataFrame, não string.
                "noise_level": round(nl, 6),
                "n": d["n_valid"], "mean": d["mean"], "median": d["median"],
                "std": d["std"], "ci95_low": float("nan"), "ci95_high": float("nan"),
            })
    return pd.DataFrame(rows)

def sigma_total_by_noise_groups(
        frames: dict[str, pd.DataFrame],
        algorithm: str,
) -> pd.DataFrame:
    """
    Calcula média e DP real (within+between noise_level) por (encoding, prep).
    Retorna DataFrame com colunas: encoding, prep, mean, std_total
    """
    from collections import defaultdict
    groups = defaultdict(list)  # (encoding, prep) -> [array_por_noise_level]

    for key, df in sorted(frames.items()):
        if algorithm not in df["algorithm"].values:
            continue
        sub = df[df["algorithm"] == algorithm]
        encoding = _single_meta(df, "encoding")
        prep     = _single_meta(df, "prep")

        for nl in sorted(sub["noise_level"].dropna().unique()):
            mask = np.isclose(sub["noise_level"].values, float(nl))
            vals = clean_numeric(
                pd.to_numeric(sub[mask]["accuracy"], errors="coerce").values
            )
            if len(vals) > 0:
                groups[(encoding, prep)].append(vals)

    rows = []
    for (enc, prep), arrays in sorted(groups.items()):
        means = np.array([np.mean(a) for a in arrays])
        ns    = np.array([len(a) for a in arrays])
        vars_ = np.array([np.var(a, ddof=1) for a in arrays])
        grand = np.average(means, weights=ns)
        N = ns.sum()
        within = np.sum((ns - 1) * vars_)
        between = np.sum(ns * (means - grand) ** 2)
        std_total = np.sqrt((within + between) / (N - 1))
        rows.append({
            "encoding": enc, "prep": prep,
            "mean": float(grand), "std_total": float(std_total),
        })
    return pd.DataFrame(rows)