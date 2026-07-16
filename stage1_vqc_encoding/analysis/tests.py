"""
tests.py — Testes Estatísticos
===============================
Todos os testes inferenciais usados no projeto.

Responsabilidade única: receber arrays numpy ou DataFrames já filtrados
e retornar dicts com estatísticas. Sem efeitos colaterais, sem I/O,
sem lógica de negócio de experimento.

TESTES DISPONÍVEIS
──────────────────
  ttest_independent      — t de Welch (amostras independentes, exploratório)
  ttest_paired_aligned   — t pareado entre dois JSONs distintos (confirmatório)
                           usa INTER_JSON_PAIR_KEYS = [dataset, fold, noise_level]
  ttest_paired_vqc       — t pareado VQC vs clássico intra-DataFrame (confirmatório)
                           usa VQC_PAIR_KEYS = [dataset, fold]
                           DEVE ser chamado com df já filtrado por noise_level
  mannwhitney_test       — Mann-Whitney U (não-paramétrico, para métricas de tempo)
  wilcoxon_paired_test   — Wilcoxon signed-rank pareado (não-paramétrico,
                           confirmatório para medidas pareadas)
                           usa VQC_PAIR_KEYS = [dataset, fold]
                           DEVE ser chamado com df já filtrado por noise_level
  anova_oneway           — ANOVA one-way (paramétrica, accuracy — exploratório)
  kruskal_wallis         — Kruskal-Wallis (não-paramétrico, tempo)
  holm_bonferroni        — correção de múltiplas comparações (step-down)

TAMANHOS DE EFEITO
──────────────────
  cohens_d               — para t independente (pooled SD)
  cohens_d_paired        — para t pareado (SD das diferenças)
  rank_biserial_r        — para Mann-Whitney

NOTAS DE DESIGN
───────────────
  - Todas as funções chamam clean_numeric() internamente —
    não é responsabilidade do chamador pré-limpar os arrays.
  - Funções retornam None quando dados são insuficientes (n < 2),
    permitindo que o chamador decida como tratar o caso.
  - "seed" é SEMPRE omitido das chaves de pareamento:
    seeds são independentes por design entre experimentos.
  - ttest_paired_vqc NUNCA deve receber df com noise_levels misturados:
    a estratificação é pré-condição, não responsabilidade desta função.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from scipy import stats

from config import ALPHA, INTER_JSON_PAIR_KEYS, VQC_PAIR_KEYS
from utils import clean_numeric


# ─────────────────────────────────────────────────────────────────────────────
# Interpretação de resultados
# ─────────────────────────────────────────────────────────────────────────────

def interpret_d(d: float) -> str:
    """
    Interpreta Cohen's d pelo critério de Cohen (1988).

    Limiares: |d| < 0.2 desprezível, < 0.5 pequeno, < 0.8 médio, ≥ 0.8 grande.
    """
    ad = abs(d)
    if ad < 0.2: return "desprezível"
    if ad < 0.5: return "pequeno"
    if ad < 0.8: return "médio"
    return "grande"


def interpret_r(r: float) -> str:
    """
    Interpreta rank-biserial r pelo critério de Cohen adaptado.

    Limiares: |r| < 0.1 desprezível, < 0.3 pequeno, < 0.5 médio, ≥ 0.5 grande.
    """
    ar = abs(r)
    if ar < 0.1: return "desprezível"
    if ar < 0.3: return "pequeno"
    if ar < 0.5: return "médio"
    return "grande"


def interpret_p(p: float, alpha: float = ALPHA) -> str:
    return "SIGNIFICATIVO ✓" if p < alpha else "não significativo"


# ─────────────────────────────────────────────────────────────────────────────
# Tamanhos de efeito
# ─────────────────────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cohen's d para amostras independentes (pooled SD).

    Pooled SD = sqrt((var_a + var_b) / 2).
    Retorna 0.0 se ambos os grupos têm média igual e variância zero.
    Retorna NaN se variância é zero mas médias diferem (indeterminado).
    """
    n_a, n_b = len(a), len(b)
    pooled = np.sqrt(
        ((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1))
        / (n_a + n_b - 2)
    )        
    if pooled == 0:
        return 0.0 if np.isclose(np.mean(a), np.mean(b)) else float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled)


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cohen's d para amostras pareadas (SD das diferenças).

    d = mean(a - b) / std(a - b, ddof=1).
    Correto para t pareado — usar cohens_d aqui seria erro metodológico.
    """
    diff = a - b
    s    = np.std(diff, ddof=1)
    if s == 0:
        return 0.0 if np.isclose(np.mean(diff), 0) else float("nan")
    return float(np.mean(diff) / s)


def rank_biserial_r(u: float, n1: int, n2: int) -> float:
    """
    Rank-biserial r a partir da estatística U de Mann-Whitney.

    r = 1 - 2U / (n1 * n2).
    r > 0 → primeiro grupo tende a valores maiores.
    r < 0 → segundo grupo tende a valores maiores.
    """
    return float(1 - 2 * u / (n1 * n2))

def shapiro_paired(a: np.ndarray, b: np.ndarray) -> dict | None:
    """
    Shapiro-Wilk sobre as diferenças pareadas (a - b).
    Verifica a suposição de normalidade do teste t pareado.
    """
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) < 3:
        return None
    stat, p = stats.shapiro(diff)
    return dict(statistic=float(stat), p=float(p), normal=p >= ALPHA, n=len(diff))

# ─────────────────────────────────────────────────────────────────────────────
# t de Welch — amostras independentes (exploratório)
# ─────────────────────────────────────────────────────────────────────────────

def ttest_independent(a: np.ndarray, b: np.ndarray) -> dict | None:
    """
    t de Welch para amostras independentes.

    USO: exploratório — ignora estrutura de folds e noise_level.
    A análise confirmatória é sempre ttest_paired_aligned ou ttest_paired_vqc.

    Retorna None se qualquer grupo tiver n < 2.
    """
    a_c, b_c = clean_numeric(a), clean_numeric(b)
    if len(a_c) < 2 or len(b_c) < 2:
        return None

    t, p = stats.ttest_ind(a_c, b_c, equal_var=False)
    d    = cohens_d(a_c, b_c)

    return dict(
        t=float(t), p=float(p),
        cohen_d=d,
        effect=interpret_d(d),
        sig=interpret_p(p),
        n_a=len(a_c),
        n_b=len(b_c),
    )


# ─────────────────────────────────────────────────────────────────────────────
# t pareado — entre dois JSONs distintos (confirmatório)
# ─────────────────────────────────────────────────────────────────────────────

def ttest_paired_aligned(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    algorithm: str,
    pair_keys: list[str] | None = None,
    metric: str = "accuracy",
) -> dict | None:
    """
    Teste t pareado entre DOIS DataFrames distintos.

    Usado para comparar encodings (prep fixo) ou preps (encoding fixo).
    Chaves de pareamento padrão: INTER_JSON_PAIR_KEYS = [dataset, fold, noise_level].

    Por que noise_level nas chaves:
      VQC tem noise=0.0 e noise=0.001. Comparar encodings deve ser feito
      sob o mesmo canal quântico — mesmo fold E mesmo ruído = condição
      experimental equivalente.

    Por que seed NÃO está nas chaves:
      Seeds são independentes por design entre JSONs distintos.
      Incluir seed zeraria os pares silenciosamente no merge.

    Agregação por mediana antes do merge:
      Garante no máximo 1 linha por combinação de chaves, tratando
      duplicatas residuais após deduplicação no loader.

    Parâmetros
    ----------
    df_a, df_b : pd.DataFrame
        DataFrames de dois JSONs distintos da mesma máquina.
    algorithm : str
        Ex: "VQC". Filtra antes do pareamento.
    pair_keys : list[str] | None
        Se None, usa INTER_JSON_PAIR_KEYS do config.
    metric : str
        Coluna de métrica a comparar (padrão: "accuracy").

    Retorna
    -------
    dict com t, p, cohen_d, effect, sig, n_pairs, pair_keys_used.
    None se pareamento produzir < 2 pares.
    """
    if pair_keys is None:
        pair_keys = INTER_JSON_PAIR_KEYS

    sub_a = df_a[df_a["algorithm"] == algorithm].copy()
    sub_b = df_b[df_b["algorithm"] == algorithm].copy()

    available = [k for k in pair_keys if k in sub_a.columns and k in sub_b.columns]
    if not available:
        return None

    sub_a = sub_a.dropna(subset=[metric])
    sub_b = sub_b.dropna(subset=[metric])

    # Normaliza noise_level para evitar int vs float no merge.
    for sub in (sub_a, sub_b):
        if "noise_level" in sub.columns:
            sub["noise_level"] = (
                pd.to_numeric(sub["noise_level"], errors="coerce").round(6)
            )

    # Agrega por mediana: garante 1 linha por combinação de chaves.
    sub_a = sub_a.groupby(available, as_index=False)[metric].median()
    sub_b = sub_b.groupby(available, as_index=False)[metric].median()

    try:
        merged = pd.merge(
            sub_a[available + [metric]],
            sub_b[available + [metric]],
            on=available,
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
    except pd.errors.MergeError as e:
        print(f"  [AVISO] ttest_paired_aligned: merge falhou após agregação: {e}")
        return None

    if len(merged) < 2:
        return None

    a_vals = merged[f"{metric}_a"].values
    b_vals = merged[f"{metric}_b"].values
    shapiro_res = shapiro_paired(a_vals, b_vals)

    t, p   = stats.ttest_rel(a_vals, b_vals)
    d      = cohens_d_paired(a_vals, b_vals)

    return dict(
        t=float(t), p=float(p),
        cohen_d=d,
        effect=interpret_d(d),
        sig=interpret_p(p),
        n_pairs=len(merged),
        pair_keys_used=available,
        shapiro=shapiro_res,
    )

# ─────────────────────────────────────────────────────────────────────────────
# t pareado — VQC vs clássico intra-DataFrame (confirmatório)
# ─────────────────────────────────────────────────────────────────────────────

def ttest_paired_vqc(
    df: pd.DataFrame,
    algo_a: str,
    algo_b: str,
    pair_keys: list[str] | None = None,
    metric: str = "accuracy",
    expected_folds: int | None = None,
) -> dict | None:
    """
    Teste t pareado VQC vs clássico dentro do MESMO DataFrame.

    PRÉ-CONDIÇÃO OBRIGATÓRIA (CRÍTICO-C5):
      df deve estar filtrado por noise_level ANTES de chamar esta função.
      Misturar noise=0.0 e noise=0.001 num único teste colapsaria
      condições experimentais distintas.

    Chaves de pareamento padrão: VQC_PAIR_KEYS = [dataset, fold].
      noise_level omitido: clássicos têm noise_level como metadado do VQC
      co-registrado, não como ruído aplicado a eles. A filtragem prévia
      por noise_level no df de entrada garante a estratificação correta.
      seed omitido: seeds independentes por algoritmo por design.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame já filtrado por noise_level (by_machine[mach] combinado).
    algo_a : str
        Primeiro algoritmo (ex: "VQC").
    algo_b : str
        Segundo algoritmo (ex: "SVM").
    pair_keys : list[str] | None
        Se None, usa VQC_PAIR_KEYS do config.
    metric : str
        Coluna de métrica a comparar (padrão: "accuracy").
    expected_folds : int | None
        Se fornecido, emite aviso quando n_pairs < expected_folds.

    Retorna
    -------
    dict com t, p, cohen_d, effect, sig, n_pairs, pair_keys_used.
    None se pareamento produzir < 2 pares.
    """
    if pair_keys is None:
        pair_keys = VQC_PAIR_KEYS

    sub_a = df[df["algorithm"] == algo_a].copy()
    sub_b = df[df["algorithm"] == algo_b].copy()

    avail = [k for k in pair_keys if k in sub_a.columns and k in sub_b.columns]
    if not avail:
        return None

    sub_a = sub_a.dropna(subset=[metric])
    sub_b = sub_b.dropna(subset=[metric])

    # Tentativa de merge direto (um_para_um).
    try:
        merged = pd.merge(
            sub_a[avail + [metric]].rename(columns={metric: f"{metric}_a"}),
            sub_b[avail + [metric]].rename(columns={metric: f"{metric}_b"}),
            on=avail,
            validate="one_to_one",
        )
    except pd.errors.MergeError:
        # Fallback: agrega por mediana e tenta novamente.
        n_before_a, n_before_b = len(sub_a), len(sub_b)
        sub_a = (
            sub_a.groupby(avail, as_index=False)[metric]
            .median()
            .rename(columns={metric: f"{metric}_a"})
        )
        sub_b = (
            sub_b.groupby(avail, as_index=False)[metric]
            .median()
            .rename(columns={metric: f"{metric}_b"})
        )
        print(
            f"  [AVISO] ttest_paired_vqc duplicatas no merge {algo_a} vs {algo_b}: "
            f"agregação por mediana ({n_before_a}→{len(sub_a)} A; "
            f"{n_before_b}→{len(sub_b)} B). "
            f"Verifique se a filtragem por noise_level foi aplicada antes da chamada."
        )
        try:
            merged = pd.merge(sub_a, sub_b, on=avail, validate="one_to_one")
        except pd.errors.MergeError as e2:
            print(f"  [AVISO] ttest_paired_vqc fallback também falhou: {e2}. Abortando.")
            return None

    if len(merged) < 2:
        return None

    if expected_folds is not None and len(merged) < expected_folds:
        print(
            f"  [AVISO] ttest_paired_vqc {algo_a} vs {algo_b}: "
            f"apenas {len(merged)} pares de {expected_folds} esperados."
        )

    a_vals = merged[f"{metric}_a"].values
    b_vals = merged[f"{metric}_b"].values
    t, p   = stats.ttest_rel(a_vals, b_vals)
    d      = cohens_d_paired(a_vals, b_vals)

    return dict(
        t=float(t), p=float(p),
        cohen_d=d,
        effect=interpret_d(d),
        sig=interpret_p(p),
        n_pairs=len(merged),
        pair_keys_used=avail,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Mann-Whitney U — não-paramétrico (tempo)
# ─────────────────────────────────────────────────────────────────────────────

def mannwhitney_test(a: np.ndarray, b: np.ndarray) -> dict | None:
    """
    Mann-Whitney U (two-sided).

    Preferível ao t-test para métricas de tempo: distribuição assimétrica,
    cauda longa, presença de outliers de simulação quântica.

    O teste infere diferença estocástica de distribuição (P(A>B) ≠ 0.5),
    NÃO necessariamente diferença de medianas. A razão de medianas reportada
    em quantum_vs_classical é estatística descritiva complementar.

    r > 0 → primeiro grupo (a) tende a valores maiores.

    Retorna None se qualquer grupo tiver n < 2.
    """
    a_c, b_c = clean_numeric(a), clean_numeric(b)
    if len(a_c) < 2 or len(b_c) < 2:
        return None

    u, p = stats.mannwhitneyu(a_c, b_c, alternative="two-sided")
    r    = rank_biserial_r(float(u), len(a_c), len(b_c))

    return dict(
        U=float(u), p=float(p),
        r=r,
        effect=interpret_r(r),
        sig=interpret_p(p),
        n_a=len(a_c),
        n_b=len(b_c),
    )

# ─────────────────────────────────────────────────────────────────────────────
# Wilcoxon signed-rank — não-paramétrico PAREADO (tempo)
# ─────────────────────────────────────────────────────────────────────────────

def wilcoxon_paired_test(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float = ALPHA,
) -> dict | None:
    """
    Wilcoxon signed-rank test para duas amostras PAREADAS.

    Substitui Mann-Whitney para métricas de tempo VQC vs clássico:
    VQC e clássico compartilham o mesmo (dataset, fold), portanto
    os tempos são dependentes — Wilcoxon explora essa estrutura e
    é mais poderoso que MWU nesse cenário.

    Pré-condição: a[i] e b[i] devem referir-se ao MESMO par
    (dataset, fold). Use _paired_time_vectors em classical.py para
    garantir o alinhamento antes de chamar esta função.

    Effect size: rank biserial de Kerby (2014).
      r = 1 - (2 * W) / (n * (n+1) / 2)
      |r| < 0.1 desprezível, 0.1 pequeno, 0.3 médio, 0.5 grande.

    Retorna None se n < 2 ou todas as diferenças forem zero
    (Wilcoxon é indefinido nesse caso).
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    mask  = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_c   = a_arr[mask]
    b_c   = b_arr[mask]
    if len(a_c) < 2:
        return None

    diffs = a_c - b_c
    if np.all(diffs == 0):
        return None  # teste indefinido: sem informação de ranking

    try:
        stat, p = stats.wilcoxon(a_c, b_c, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return None

    n        = len(a_c)
    max_stat = n * (n + 1) / 2
    r        = float(1 - (2 * stat) / max_stat) if max_stat > 0 else float("nan")

    return dict(
        statistic=float(stat),
        p=float(p),
        n_pairs=n,
        r=r,
        effect=interpret_r(r),
        sig=interpret_p(p, alpha),
    )

# ─────────────────────────────────────────────────────────────────────────────
# ANOVA one-way — paramétrica (accuracy, exploratório)
# ─────────────────────────────────────────────────────────────────────────────

def anova_oneway(*groups: np.ndarray) -> dict:
    """
    ANOVA one-way de Fisher.

    Adequada para accuracy (aprox. normal por CLT com k-fold).
    NÃO modela estrutura aninhada (folds dentro de datasets dentro de
    noise_levels) — resultados são exploratórios.
    Análise confirmatória: t pareados das seções de encoding/prep.

    Retorna dict com F, p, sig.
    Se < 2 grupos com dados suficientes, retorna F=NaN, p=NaN.
    """
    clean = [clean_numeric(g) for g in groups]
    valid = [g for g in clean if len(g) > 0]

    if len(valid) < 2:
        return dict(F=float("nan"), p=float("nan"), sig="grupos insuficientes")

    f, p = stats.f_oneway(*valid)
    return dict(F=float(f), p=float(p), sig=interpret_p(p))


# ─────────────────────────────────────────────────────────────────────────────
# Kruskal-Wallis — não-paramétrico (tempo)
# ─────────────────────────────────────────────────────────────────────────────

def kruskal_wallis(*groups: np.ndarray) -> dict:
    """
    Kruskal-Wallis H (alternativa não-paramétrica à ANOVA).

    Preferível para métricas de tempo: distribuição assimétrica,
    heterocedasticidade, outliers de simulação quântica.

    Retorna dict com H, p, sig.
    Se < 2 grupos com dados suficientes, retorna H=NaN, p=NaN.
    """
    clean = [clean_numeric(g) for g in groups]
    valid = [g for g in clean if len(g) > 0]

    if len(valid) < 2:
        return dict(H=float("nan"), p=float("nan"), sig="grupos insuficientes")

    h, p = stats.kruskal(*valid)
    return dict(H=float(h), p=float(p), sig=interpret_p(p))


# ─────────────────────────────────────────────────────────────────────────────
# Correção de múltiplas comparações — Holm-Bonferroni
# ─────────────────────────────────────────────────────────────────────────────

def holm_bonferroni(
    p_values: list[float],
    labels: list[str],
    alpha: float = ALPHA,
) -> list[dict]:
    """
    Correção de Holm-Bonferroni (step-down) para múltiplas comparações.

    Mais poderosa que Bonferroni simples ao controlar FWER de forma
    step-down: ordena p-valores crescentes, aplica threshold α/(n-rank)
    e para de rejeitar H0 na primeira falha.

    Parâmetros
    ----------
    p_values : list[float]
        Lista de p-valores dos testes coletados.
    labels : list[str]
        Rótulos correspondentes (um por p-valor).
    alpha : float
        Nível de significância nominal (padrão: ALPHA do config).

    Retorna
    -------
    list[dict] com campos:
        label, p_original, threshold, rejected_H0
    Ordenada pela ordem original de entrada (não por ranking).

    Nota: results = [None]*n evita a armadilha de [{}]*n que cria
    uma lista com o mesmo dict compartilhado por todas as posições.
    """
    n     = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])

    results: list[dict | None] = [None] * n
    reject = True

    for rank, i in enumerate(order):
        threshold = alpha / (n - rank)
        if reject and p_values[i] <= threshold:
            rej = True
        else:
            reject = False
            rej    = False
        results[i] = {
            "label":       labels[i],
            "p_original":  round(p_values[i], 6),
            "threshold":   threshold,
            "rejected_H0": rej,
        }

    return results  # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Formatação de resultados para o relatório
# ─────────────────────────────────────────────────────────────────────────────

def print_ttest(res: dict, paired: bool = False) -> None:
    label = "Cohen's d"
    """Imprime resultado de t-test (independente ou pareado) tabulado."""
    kind = "t pareado" if paired else "t Welch (independente)"
    print(f"    {'Tipo':<24} {kind}")
    print(f"    {'t':<24} {res.get('t', float('nan')):>10.4f}")
    print(f"    {'p-valor':<24} {res.get('p', float('nan')):>10.6f}  →  {res.get('sig', '?')}")
    print(f"    {label:<24} {res.get('cohen_d', float('nan')):>10.4f}")
    if "n_pairs" in res:
        print(f"    {'n pares':<24} {res['n_pairs']:>10}")
    elif "n_a" in res:
        print(f"    {'n (A, B)':<24} {res['n_a']:>5}, {res['n_b']:>4}")


def print_mannwhitney(res: dict) -> None:
    """Imprime resultado de Mann-Whitney U tabulado."""
    print(f"    {'Tipo':<24} Mann-Whitney U (ranks)")
    print(f"    {'U':<24} {res.get('U', float('nan')):>10.1f}")
    print(f"    {'p-valor':<24} {res.get('p', float('nan')):>10.6f}  →  {res.get('sig', '?')}")
    print(
        f"    {'r (rank-biserial)':<24} {res.get('r', float('nan')):>10.4f}  →  "
        f"efeito {res.get('effect', '?')}  (r>0: 1º grupo tende a valores maiores)"
    )
    if "n_a" in res:
        print(f"    {'n (A, B)':<24} {res['n_a']:>5}, {res['n_b']:>4}")
