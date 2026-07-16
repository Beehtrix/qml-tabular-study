"""
quantum_vs_classical/classical.py — Comparação VQC vs Clássicos
================================================================
Responsabilidade única: executar a seção de comparação entre o
algoritmo quântico (VQC) e os algoritmos clássicos co-registrados,
estratificada por noise_level (CRÍTICO-C5).

ESTRUTURA DA SEÇÃO
──────────────────
  12.1  Tabela resumo geral (todos os noise_levels — descritivo).
        n_real = registros únicos por (dataset, fold) — clássicos
        são co-registrados 5× (1 por noise_level do VQC). n_real
        evita inflação do n nas descritivas dos clássicos.
  12.2  Testes pareados estratificados por noise_level.
        VQC-limpo (noise=0.0) e VQC-ruidoso (noise>0) separados.
        cls_m calculado sobre registros deduplicados por (dataset, fold).
  12.3  Razão de tempo mediana: VQC / clássico por noise_level.
        Tempo dos clássicos filtrado pelo primeiro noise_level para
        evitar replicação espúria (tempo clássico não varia com ruído VQC).
  12.4  Comparação por dataset.
  12.5  VQC vs melhor clássico por dataset.
  12.6  Correção de Holm-Bonferroni em DOIS pools separados:
        12.6a — accuracy e F1  (t pareado)
        12.6b — métricas de tempo (Mann-Whitney)
        Misturar hipóteses de famílias diferentes num único pool
        Holm viola a premissa de homogeneidade do FWER.

CRÍTICO-C5 (estratificação por noise_level)
────────────────────────────────────────────
VQC tem noise_level como variável experimental (canal DepolarizingChannel).
Clássicos têm noise_level como metadado co-registrado do VQC (não é ruído
aplicado a eles, mas indicador do contexto experimental).

Misturar noise=0.0 e noise=0.001...0.05 num único teste t pareado
colapsaria condições experimentais distintas num único número.

Solução: filtrar o DataFrame pelo noise_level do VQC ANTES do pareamento.
VQC_PAIR_KEYS = [dataset, fold] — sem noise_level, pois a estratificação
já está feita na entrada da função.

CLÁSSICOS REPLICADOS POR NOISE_LEVEL
──────────────────────────────────────
Cada (algo, dataset, fold) clássico aparece 5× no JSON combinado
(uma linha por noise_level do VQC), com accuracy idêntica em todas.
Isso é um artefato de co-registro: o mesmo resultado clássico é
associado a cada condição de ruído do VQC para facilitar o pareamento.

Consequência: qualquer agregação de clássicos sem filtro por noise_level
ou sem deduplicação por (dataset, fold) produz:
  - n inflado em 5×
  - médias corretas (accuracy idêntica nas 5 réplicas)
  - ICs incorretos (SE = std/sqrt(n) subestimado por fator sqrt(5))

Solução aplicada neste módulo:
  - 12.1: n_real = dedup por (dataset, fold); n_registros = total bruto
  - 12.2: cls_vals = dedup por (dataset, fold) antes de calcular cls_m
  - 12.3: tempo dos clássicos filtrado pelo primeiro noise_level

COMPATIBILIDADE COM OS JSONs
──────────────────────────────
  noise_levels = {0.0, 0.001, 0.005, 0.01, 0.05} — detectados via .unique().
  time_* ausente em parte dos JSONs — verificado antes de usar.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (
    SEP, SEP2,
    CLASSICAL_ALGORITHMS,
    VQC_PAIR_KEYS,
    ALPHA,
)
from utils import _emit, clean_numeric
from descriptives import descriptive_stats
from tests import (
    ttest_paired_vqc,
    wilcoxon_paired_test,
    holm_bonferroni,
    print_ttest,
    print_mannwhitney,
    interpret_p,
)
from loader import build_combined_df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers internos
# ─────────────────────────────────────────────────────────────────────────────

def _detect_winning_key(
    frames: dict[str, pd.DataFrame],
    vqc_algorithm: str,
) -> str | None:
    """
    Detecta heuristicamente a configuração VQC com maior accuracy média
    para uso como entrada da Seção 12 (comparação quântico vs clássico).

    IMPORTANTE: este critério é DESCRITIVO, não estatístico.
    Não equivale ao vencedor da análise de encoding/prep (Seção de pares),
    que usa t pareado por (dataset, fold, noise_level) com correção
    Holm-Bonferroni. Para reproduzir exatamente os resultados do TCC,
    passe winning_key explicitamente ao chamar quantum_vs_classical_section().

    Critério: mean(accuracy) sobre registros únicos de
    (dataset, fold, noise_level) do VQC. Agrega todos os noise_levels
    — mais discriminativo que noise=0.0 isolado, que satura em
    datasets simples como Iris.

    Como make_seed é determinístico por (dataset, algorithm, noise_level,
    fold) e cada JSON corresponde a uma única configuração, cada combinação
    aparece exatamente uma vez por frame. A deduplicação abaixo é
    puramente defensiva e não altera o resultado em uso normal.

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
    vqc_algorithm : str
        Ex: "VQC".

    Retorna
    -------
    str  — chave do frame vencedor.
    None — se nenhum frame contiver dados do VQC.

    Em caso de empate exato, retorna o primeiro na ordem do dict
    (determinístico).
    """
    best_key: str | None = None
    best_mean: float = -1.0

    dedup_keys = ["dataset", "fold", "noise_level"]

    for key, df in frames.items():
        sub = df[df["algorithm"] == vqc_algorithm].copy()
        if sub.empty or "accuracy" not in sub.columns:
            continue

        avail = [k for k in dedup_keys if k in sub.columns]
        if avail:
            sub = sub.drop_duplicates(subset=avail)

        vals = clean_numeric(
            pd.to_numeric(sub["accuracy"], errors="coerce").values
        )
        if len(vals) == 0:
            continue

        mean_acc = float(np.mean(vals))
        if mean_acc > best_mean:
            best_mean = mean_acc
            best_key = key

    return best_key


def _dedup_classical(
    combined: pd.DataFrame,
    algo: str,
    subset: list[str] | None = None,
) -> pd.DataFrame:
    """
    Retorna registros de um clássico deduplicados por (dataset, fold).

    Clássicos são co-registrados 5× (1 por noise_level do VQC).
    Para descritivas de accuracy e F1, todas as réplicas têm o mesmo
    valor — manter apenas uma evita inflação de n e distorção de ICs.

    Parâmetros
    ----------
    combined : pd.DataFrame
        DataFrame combinado da máquina.
    algo : str
        Nome do algoritmo clássico (ex: "SVM").
    subset : list[str] | None
        Colunas de deduplicação. Padrão: ["dataset", "fold"].

    Retorna
    -------
    pd.DataFrame deduplicado (1 linha por dataset×fold).
    """
    if subset is None:
        subset = [k for k in ["dataset", "fold"] if k in combined.columns]
    sub = combined[combined["algorithm"] == algo]
    if subset:
        sub = sub.drop_duplicates(subset=subset)
    return sub


def _cls_time_for_noise(
    combined: pd.DataFrame,
    algo: str,
    ref_noise: float,
) -> pd.DataFrame:
    """
    Retorna registros de tempo de um clássico para um noise_level de referência.

    O tempo dos clássicos não varia com o ruído do VQC (é co-registrado).
    Filtrar por um único noise_level evita replicação espúria de tempos.

    Parâmetros
    ----------
    combined : pd.DataFrame
    algo : str
    ref_noise : float
        noise_level de referência (tipicamente noise_levels_vqc[0] = 0.0).

    Retorna
    -------
    pd.DataFrame filtrado por algo e noise_level ≈ ref_noise.
    """

    mask_algo  = combined["algorithm"] == algo
    if "noise_level" in combined.columns:
        mask_noise = np.isclose(combined["noise_level"].fillna(-1).values, ref_noise)
        return combined[mask_algo & mask_noise]
    return combined[mask_algo]

def _paired_time_vectors(
    combined: pd.DataFrame,
    vqc_sub: pd.DataFrame,
    algo: str,
    metric: str,
    ref_noise: float | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Retorna (vqc_times, cls_times) alinhados por (dataset, fold).

    O alinhamento garante que vqc_times[i] e cls_times[i] referem-se
    ao mesmo par (dataset, fold) — requisito do Wilcoxon signed-rank.

    Parâmetros
    ----------
    combined   : DataFrame combinado da máquina.
    vqc_sub    : Subconjunto do VQC já filtrado pelo noise_level desejado.
    algo       : Nome do algoritmo clássico.
    metric     : Ex: "time_train_sec".
    ref_noise  : noise_level de referência para filtrar os clássicos
                 (evita replicação espúria).

    Retorna
    -------
    Tupla (vqc_arr, cls_arr) com mesmo comprimento, ou None se < 2 pares.
    """
    if metric not in combined.columns:
        return None

    pair_keys = [k for k in ["dataset", "fold"] if k in combined.columns]
    if not pair_keys:
        return None

    # Clássico: filtrado por ref_noise para evitar replicação 5×.
    if ref_noise is not None:
        cls_sub = _cls_time_for_noise(combined, algo, ref_noise)
    else:
        cls_sub = combined[combined["algorithm"] == algo]

    # Seleciona apenas colunas necessárias e renomeia para merge.
    vqc_t = (
        vqc_sub[pair_keys + [metric]]
        .groupby(pair_keys, as_index=False)[metric]
        .median()
        .rename(columns={metric: "_vqc"})
        .dropna(subset=["_vqc"])
    )
    cls_t = (
        cls_sub[pair_keys + [metric]]
        .assign(**{metric: pd.to_numeric(cls_sub[metric], errors="coerce")})
        .dropna(subset=[metric])
        .groupby(pair_keys, as_index=False)[metric]
        .median()
        .rename(columns={metric: "_cls"})
    )

    merged = pd.merge(vqc_t, cls_t, on=pair_keys, how="inner")
    if len(merged) < 2:
        return None

    vqc_arr = clean_numeric(pd.to_numeric(merged["_vqc"], errors="coerce").values)
    cls_arr = clean_numeric(pd.to_numeric(merged["_cls"], errors="coerce").values)

    if len(vqc_arr) < 2:
        return None

    return vqc_arr, cls_arr

# ─────────────────────────────────────────────────────────────────────────────
# Seção principal
# ─────────────────────────────────────────────────────────────────────────────

def quantum_vs_classical_section(
    frames: dict[str, pd.DataFrame],
    vqc_algorithm: str,
    lines: list[str],
    out_dir: str,
    winning_key: str | None = None,
) -> None:
    """
    Executa e reporta a comparação VQC vs algoritmos clássicos.

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
    vqc_algorithm : str
        Ex: "VQC".
    lines : list[str]
        Buffer do relatório.
    out_dir : str
        Diretório de saída para CSVs.
    winning_key : str | None
        Chave da configuração VQC a usar. Se None, detecta automaticamente
        pela maior accuracy média — critério heurístico descritivo.
        Para reproduzir os resultados do TCC, passe a chave explicitamente.
    """
    _emit(lines, f"\n{SEP}\n  SEÇÃO 12 — COMPARAÇÃO QUÂNTICO vs CLÁSSICO\n{SEP}")
    _emit(lines, (
        f"  accuracy/f1 : t PAREADO por {VQC_PAIR_KEYS}, ESTRATIFICADO por noise_level\n"
        "  tempo       : Wilcoxon signed-rank PAREADO por (dataset, fold)\n"
        "  Razão tempo : median(VQC) / median(clássico) — robusta a outliers\n\n"
        "  CRÍTICO-C5: VQC tem noise_level como variável experimental.\n"
        "  Clássicos têm noise_level apenas como metadado co-registrado.\n"
        "  A estratificação filtra o VQC por noise_level ANTES do pareamento.\n"
        "  Assim, VQC-limpo (noise=0.0) e VQC-ruidoso (noise>0) são comparados\n"
        "  separadamente — sem colapso de condições experimentais distintas.\n\n"
        "  CLÁSSICOS REPLICADOS: cada (algo, dataset, fold) aparece 5× no\n"
        "  DataFrame combinado (co-registro por noise_level do VQC). Descritivas\n"
        "  de clássicos usam n_real = dedup por (dataset, fold) para evitar\n"
        "  inflação de n e distorção de ICs."
    ))

    # ── Seleção da configuração VQC ───────────────────────────────────────────
    if winning_key is not None:
        if winning_key not in frames:
            _emit(lines, f"  [ERRO] winning_key='{winning_key}' não encontrada em frames.")
            _emit(lines, f"  Chaves disponíveis: {sorted(frames.keys())}")
            return
        frames = {winning_key: frames[winning_key]}
        _emit(lines, f"  Configuração VQC: '{winning_key}' (especificada pelo chamador).")
    else:
        detected = _detect_winning_key(frames, vqc_algorithm)
        if detected is None:
            _emit(lines, (
                f"  [ERRO] Nenhum frame contém dados de '{vqc_algorithm}'. "
                "Seção 12 abortada."
            ))
            return
        frames = {detected: frames[detected]}
        _emit(lines, (
            f"  Configuração VQC detectada automaticamente: '{detected}'\n"
            f"  Critério: maior mean(accuracy) por (dataset, fold, noise_level) — HEURÍSTICO.\n"
            f"  Para reproduzir os resultados do TCC, passe winning_key='<chave>' explicitamente."
        ))

    combined = build_combined_df(frames)

    if vqc_algorithm not in combined["algorithm"].values:
        _emit(lines, f"  [AVISO] '{vqc_algorithm}' não encontrado no DataFrame combinado.")
        return

    available_classical = [
        a for a in CLASSICAL_ALGORITHMS
        if a in combined["algorithm"].values
    ]
    if not available_classical:
        _emit(lines, "  [AVISO] Nenhum algoritmo clássico encontrado.")
        return

    _emit(lines, f"  Clássicos encontrados: {available_classical}")

    # ── Noise_levels do VQC (para estratificação) ─────────────────────────────
    if "algo_type" in combined.columns:
        vqc_all = combined[
            (combined["algorithm"] == vqc_algorithm) &
            (combined["algo_type"] == "quantum")
        ]
    else:
        vqc_all = combined[combined["algorithm"] == vqc_algorithm]

    noise_levels_vqc = sorted(
        round(float(nl), 6)
        for nl in vqc_all["noise_level"].dropna().unique()
    ) if "noise_level" in vqc_all.columns else [None]

    # noise_level de referência para tempo dos clássicos (evita replicação).
    ref_noise_cls = noise_levels_vqc[0] if noise_levels_vqc and noise_levels_vqc[0] is not None else None

    # Folds esperados (heurística para aviso de pares incompletos).
    expected_folds: int | None = None
    if "fold" in combined.columns and "dataset" in combined.columns:
        expected_folds = (
            combined["fold"].nunique() * combined["dataset"].nunique()
        )

    # Pools separados de p-valores por família de hipótese.
    all_p_accuracy: list[float] = []
    all_p_labels_accuracy: list[str] = []
    all_effects_accuracy: list[dict] = []

    all_p_tempo: list[float] = []
    all_p_labels_tempo: list[str] = []
    all_effects_tempo: list[dict] = []
    all_algos = [vqc_algorithm] + available_classical

    # ── 12.1 Tabela resumo geral ──────────────────────────────────────────────
    _emit(lines, f"\n  {SEP2}\n  12.1 — Resumo: Accuracy, F1, Tempo por Algoritmo\n  {SEP2}")
    _emit(lines, (
        "  [Inclui todos os noise_levels — descritiva geral]\n"
        "  n_registros = total bruto no DataFrame combinado.\n"
        "  n_real      = dedup por (dataset, fold) — exclui replicação de co-registro.\n"
        "  ICs e médias de clássicos devem ser interpretados com n_real."
    ))

    rows_sum = []
    for algo in all_algos:
        sub = combined[combined["algorithm"] == algo]

        # n_real: remove réplicas de co-registro nos clássicos.
        if algo != vqc_algorithm:
            dedup_cols = [k for k in ["dataset", "fold"] if k in sub.columns]
            n_real = sub.drop_duplicates(subset=dedup_cols).shape[0] if dedup_cols else len(sub)
        else:
            n_real = len(sub)

        r = {
            "algoritmo":    algo,
            "n_registros":  len(sub),
            "n_real":       n_real,
        }

        for m in ("accuracy", "f1", "time_train_sec", "time_predict_sec",
                  "time_preprocess_sec"):
            if m in sub.columns:
                if algo != vqc_algorithm:
                    dedup_cols = [k for k in ["dataset", "fold"] if k in sub.columns]
                    vals_src = sub.drop_duplicates(subset=dedup_cols) if dedup_cols else sub
                else:
                    vals_src = sub
                vals = clean_numeric(pd.to_numeric(vals_src[m], errors="coerce").values)
                r[f"{m}_mean"]   = float(np.mean(vals))   if len(vals) else float("nan")
                r[f"{m}_median"] = float(np.median(vals)) if len(vals) else float("nan")
                r[f"{m}_std"]    = (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
                )
            else:
                r[f"{m}_mean"] = r[f"{m}_median"] = r[f"{m}_std"] = float("nan")
        rows_sum.append(r)

    df_sum = pd.DataFrame(rows_sum)
    out = df_sum.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
    )
    print(out)
    lines.append(out)
    df_sum.to_csv(os.path.join(out_dir, "qvsc_summary_all.csv"), index=False)
    _emit(lines, "  [CSV: qvsc_summary_all.csv]")

    # ── 12.2 Testes pareados estratificados por noise_level ───────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  12.2 — Testes Pareados: {vqc_algorithm} vs Clássicos\n"
        f"  {SEP2}\n"
        f"  Pareamento: {VQC_PAIR_KEYS}\n"
        "  Estratificado por noise_level (CRÍTICO-C5).\n"
        "  cls_m calculado sobre n_real (dedup por dataset×fold).\n\n"
        "  [Limitação]: t pareado por (dataset, fold) é mais correto que t\n"
        "  independente, mas folds de CV não são completamente independentes\n"
        "  (Bouckaert, 2003). Resultado defensável — ver Schuld et al. (2019)\n"
        "  e Havlíček et al. (2019) para uso equivalente em QML aplicado.\n"
        "  Análise confirmatória ideal: Dietterich 5×2cv paired t-test (1998)."
    ))

    for nl in noise_levels_vqc:
        nl_label = f"noise={nl:.3f}" if nl is not None else "todos"
        _emit(lines, f"\n  ══ {nl_label} ══")

        if nl is not None:
            vqc_mask = (
                (combined["algorithm"] == vqc_algorithm) &
                np.isclose(combined["noise_level"].fillna(-1).values, nl)
            )
            cls_mask = (
                ~combined["algorithm"].isin([vqc_algorithm]) &
                np.isclose(combined["noise_level"].fillna(-1).values, nl)
            )
            df_nl = combined[vqc_mask | cls_mask].copy()
        else:
            df_nl = combined.copy()

        vqc_sub_nl = df_nl[df_nl["algorithm"] == vqc_algorithm]

        for algo in available_classical:
            _emit(lines, f"\n  ── {vqc_algorithm} [{nl_label}] vs {algo} ──")

            for metric, mlabel in [("accuracy", "Accuracy"), ("f1", "F1-score")]:
                if metric not in df_nl.columns:
                    continue

                res = ttest_paired_vqc(
                    df_nl,
                    vqc_algorithm,
                    algo,
                    pair_keys=VQC_PAIR_KEYS,
                    metric=metric,
                    expected_folds=expected_folds,
                )
                if res is None:
                    _emit(lines, f"  {mlabel}: pareamento falhou (< 2 pares).")
                    continue

                vqc_vals = clean_numeric(
                    pd.to_numeric(vqc_sub_nl[metric], errors="coerce").values
                )
                vqc_m = float(np.mean(vqc_vals)) if len(vqc_vals) else float("nan")

                cls_dedup = _dedup_classical(combined, algo)
                cls_vals  = clean_numeric(
                    pd.to_numeric(cls_dedup[metric], errors="coerce").values
                )
                cls_m  = float(np.mean(cls_vals)) if len(cls_vals) else float("nan")
                if np.isclose(vqc_m, cls_m, atol=1e-6):
                    winner = "empate"
                elif vqc_m > cls_m:
                    winner = vqc_algorithm
                else:
                    winner = algo

                _emit(lines, (
                    f"  {mlabel} (t pareado, n={res['n_pairs']} pares):\n"
                    f"    {vqc_algorithm}: {vqc_m:.4f} | {algo}: {cls_m:.4f}"
                    f" (n_real={len(cls_vals)})\n"
                    f"    t={res['t']:.4f}  p={res['p']:.6f} ({res['sig']})"
                    f"  d={res['cohen_d']:.4f} ({res['effect']})  → Melhor: {winner}"
                ))
                all_p_accuracy.append(res["p"])
                all_p_labels_accuracy.append(
                    f"{vqc_algorithm}[{nl_label}]_vs_{algo}_{metric}_paired"
                )
                all_effects_accuracy.append({
                    "cohen_d": res["cohen_d"],
                    "effect":  res["effect"],
                })

            for metric, mlabel in [
                ("time_train_sec",   "Treino"),
                ("time_predict_sec", "Predição"),
            ]:
                if metric not in combined.columns:
                    continue

                paired = _paired_time_vectors(
                    combined, vqc_sub_nl, algo, metric, ref_noise_cls
                )
                if paired is None:
                    _emit(lines, f"  {mlabel} (Wilcoxon): pares insuficientes.")
                    continue

                vqc_t, cls_t = paired
                wc = wilcoxon_paired_test(vqc_t, cls_t)
                if wc is None:
                    _emit(lines, f"  {mlabel} (Wilcoxon): teste indefinido (diffs=0).")
                    continue

                _emit(lines, (
                    f"  {mlabel} (Wilcoxon signed-rank, n={wc['n_pairs']} pares):\n"
                    f"    median {vqc_algorithm}: {np.median(vqc_t):.4f}s"
                    f" | median {algo}: {np.median(cls_t):.6f}s"
                    f" (noise_ref={f'{ref_noise_cls:.3f}' if ref_noise_cls is not None else 'N/A'})\n"
                    f"    W={wc['statistic']:.0f}  p={wc['p']:.6f} ({wc['sig']})"
                    f"  r={wc['r']:.4f} ({wc['effect']})"
                ))
                all_p_tempo.append(wc["p"])
                all_p_labels_tempo.append(
                    f"{vqc_algorithm}[{nl_label}]_vs_{algo}_{metric}_wilcoxon"
                )
                all_effects_tempo.append({
                    "r":      wc["r"],
                    "effect": wc["effect"],
                })

    # ── 12.3 Razão de tempo ───────────────────────────────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  12.3 — Razão de Tempo: {vqc_algorithm} / Clássico\n"
        f"  {SEP2}\n"
        "  Razão por MEDIANA (robusta a outliers). log10(razão) para ordens de magnitude.\n"
        "  Razão > 1 → VQC mais lento.\n"
        "  Nota: descritiva — inferência via Wilcoxon signed-rank (seção 12.2).\n"
        "  Calculada por noise_level (CRÍTICO-C5). JSONs sem time_* omitidos.\n"
        f"  Tempo dos clássicos filtrado por noise_level de referência"
        f" ({f'{ref_noise_cls:.3f}' if ref_noise_cls is not None else 'N/A'}) para"
        f" evitar replicação espúria."
    ))

    ratio_rows = []
    for nl in noise_levels_vqc:
        nl_label = f"{nl:.3f}" if nl is not None else "all"
        if nl is not None:
            vqc_nl = combined[
                (combined["algorithm"] == vqc_algorithm) &
                np.isclose(combined["noise_level"].fillna(-1).values, nl)
            ]
        else:
            vqc_nl = combined[combined["algorithm"] == vqc_algorithm]

        for algo in available_classical:
            if ref_noise_cls is not None:
                cls_time_sub = _cls_time_for_noise(combined, algo, ref_noise_cls)
            else:
                cls_time_sub = combined[combined["algorithm"] == algo]

            r = {"noise_level": nl_label, "clássico": algo}

            for metric, mlabel in [
                ("time_train_sec",   "Treino"),
                ("time_predict_sec", "Predição"),
            ]:
                if metric not in combined.columns:
                    r[f"{mlabel}_med_ratio"]   = float("nan")
                    r[f"{mlabel}_log10_ratio"] = float("nan")
                    continue

                vt = clean_numeric(pd.to_numeric(vqc_nl[metric], errors="coerce").values)
                ct = clean_numeric(pd.to_numeric(cls_time_sub[metric], errors="coerce").values)

                med_v = float(np.median(vt)) if len(vt) else float("nan")
                med_c = float(np.median(ct)) if len(ct) else float("nan")

                med_ratio   = med_v / med_c if med_c > 0 else float("nan")
                log10_ratio = (
                    float(np.log10(med_ratio)) if med_ratio > 0 else float("nan")
                )

                r[f"{mlabel}_median_{vqc_algorithm}"] = med_v
                r[f"{mlabel}_median_cls"]           = med_c
                r[f"{mlabel}_med_ratio"]               = med_ratio
                r[f"{mlabel}_log10_ratio"]             = log10_ratio

            ratio_rows.append(r)

    if ratio_rows:
        df_r = pd.DataFrame(ratio_rows)
        out  = df_r.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
        )
        print(out)
        lines.append(out)
        df_r.to_csv(os.path.join(out_dir, "qvsc_time_ratios.csv"), index=False)
        _emit(lines, "  [CSV: qvsc_time_ratios.csv]")
    else:
        _emit(lines, "  [AVISO] Colunas time_* ausentes — razão de tempo não calculada.")

    # ── 12.4 Comparação por dataset ───────────────────────────────────────────
    _emit(lines, f"\n  {SEP2}\n  12.4 — Comparação por Dataset\n  {SEP2}")
    datasets = (
        sorted(combined["dataset"].dropna().unique())
        if "dataset" in combined.columns else []
    )

    if not datasets:
        _emit(lines, "  [AVISO] Coluna 'dataset' ausente.")
    else:
        rows_ds = []
        for ds in datasets:
            ds_df = combined[combined["dataset"] == ds]
            for algo in all_algos:
                sub = ds_df[ds_df["algorithm"] == algo]
                if sub.empty:
                    continue

                if algo != vqc_algorithm:
                    dedup_cols = [k for k in ["fold"] if k in sub.columns]
                    vals_src = sub.drop_duplicates(subset=dedup_cols) if dedup_cols else sub
                else:
                    vals_src = sub

                r = {"dataset": ds, "algoritmo": algo, "n_real": len(vals_src)}
                for m in ("accuracy", "f1", "time_train_sec", "time_predict_sec"):
                    if m in vals_src.columns:
                        vals          = clean_numeric(pd.to_numeric(vals_src[m], errors="coerce").values)
                        r[f"{m}_mean"]   = float(np.mean(vals))   if len(vals) else float("nan")
                        r[f"{m}_median"] = float(np.median(vals)) if len(vals) else float("nan")
                    else:
                        r[f"{m}_mean"] = r[f"{m}_median"] = float("nan")
                rows_ds.append(r)

        df_ds = pd.DataFrame(rows_ds)
        out   = df_ds.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
        )
        print(out)
        lines.append(out)
        df_ds.to_csv(os.path.join(out_dir, "qvsc_per_dataset.csv"), index=False)
        _emit(lines, "  [CSV: qvsc_per_dataset.csv]")

    # ── 12.5 VQC vs melhor clássico por dataset ───────────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  12.5 — {vqc_algorithm} vs Melhor Clássico por Dataset\n"
        f"  {SEP2}\n"
        "  Melhor clássico identificado por média de accuracy no dataset (n_real).\n"
        "  VQC reportado por noise_level (CRÍTICO-C5)."
    ))

    if not datasets:
        _emit(lines, "  [AVISO] Coluna dataset ausente.")
    else:
        _emit(lines, (
            f"\n  {'dataset':>14} {'noise':>7} {'best_cls':>18} {'cls_acc':>8} "
            f"{'VQC_mean':>10} {'VQC_std':>9} {'delta':>8} {'dir':>4}"
        ))
        _emit(lines, f"  {'-'*86}")

        noise_ds_rows = []
        for ds in datasets:
            ds_df = combined[combined["dataset"] == ds]

            best_cls, best_acc_ds = None, -1.0
            for algo in available_classical:
                sub = ds_df[ds_df["algorithm"] == algo]
                dedup_cols = [k for k in ["fold"] if k in sub.columns]
                sub_dedup  = sub.drop_duplicates(subset=dedup_cols) if dedup_cols else sub
                vals = clean_numeric(
                    pd.to_numeric(sub_dedup["accuracy"], errors="coerce").values
                )
                m_acc = float(np.mean(vals)) if len(vals) else float("nan")
                if not np.isnan(m_acc) and m_acc > best_acc_ds:
                    best_cls, best_acc_ds = algo, m_acc

            for nl in noise_levels_vqc:
                if nl is not None:
                    vqc_ds = ds_df[
                        (ds_df["algorithm"] == vqc_algorithm) &
                        np.isclose(ds_df["noise_level"].fillna(-1).values, nl)
                    ]
                else:
                    vqc_ds = ds_df[ds_df["algorithm"] == vqc_algorithm]

                vqc_vals = clean_numeric(
                    pd.to_numeric(vqc_ds["accuracy"], errors="coerce").values
                )
                if len(vqc_vals) == 0 or best_cls is None:
                    continue

                mean_vqc = float(np.mean(vqc_vals))
                std_vqc  = (
                    float(np.std(vqc_vals, ddof=1))
                    if len(vqc_vals) > 1 else float("nan")
                )
                delta = mean_vqc - best_acc_ds
                nl_s  = f"{nl:.3f}" if nl is not None else "all"

                _emit(lines, (
                    f"  {ds:>14} {nl_s:>7} {best_cls:>18} {best_acc_ds:>8.4f} "
                    f"{mean_vqc:>10.4f} {std_vqc:>9.4f} {delta:>+8.4f} "
                    f"{'↑' if delta > 0 else '↓':>4}"
                ))
                noise_ds_rows.append(dict(
                    dataset=ds,
                    noise_level=nl_s,
                    best_classical=best_cls,
                    cls_acc=best_acc_ds,
                    vqc_mean=mean_vqc,
                    vqc_std=std_vqc,
                    delta=delta,
                ))

        if noise_ds_rows:
            pd.DataFrame(noise_ds_rows).to_csv(
                os.path.join(out_dir, "qvsc_best_cls_per_dataset.csv"), index=False
            )
            _emit(lines, "  [CSV: qvsc_best_cls_per_dataset.csv]")

    # ── 12.6 Holm-Bonferroni — dois pools separados ───────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        "  12.6 — Correção de Múltiplas Comparações (Holm-Bonferroni)\n"
        f"  {SEP2}\n"
        "  Dois pools SEPARADOS por família de hipótese:\n"
        "    12.6a — Accuracy e F1  (t pareado)\n"
        "    12.6b — Métricas de Tempo (Wilcoxon signed-rank)\n"
        "  Misturar famílias num único pool viola a premissa de homogeneidade\n"
        "  do FWER (hipóteses de performance ≠ hipóteses de tempo).\n"
        f"  α nominal = {ALPHA}. Threshold efetivo varia por posição (step-down)."
    ))

    # ── 12.6a Accuracy e F1 ───────────────────────────────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  12.6a — Holm-Bonferroni: Accuracy e F1\n"
        f"  {SEP2}\n"
        f"  Total de testes: {len(all_p_accuracy)}"
    ))

    if len(all_p_accuracy) < 2:
        _emit(lines, "  [AVISO] Menos de 2 p-valores de accuracy. Correção não aplicada.")
    else:
        hb_acc = holm_bonferroni(all_p_accuracy, all_p_labels_accuracy)

        _emit(lines, (
            f"\n  {'Comparação':<52} {'p_orig':>8} {'threshold':>10} "
            f"{'H0 rejeit.':>11} {'effect':>10}"
        ))

        _emit(lines, f"  {'-'*97}")
        for r, eff in sorted(
            zip(hb_acc, all_effects_accuracy),
            key=lambda x: x[0]["p_original"]
        ):
            rej_str = "SIM ✓" if r["rejected_H0"] else "não"
            eff_str = f"{eff['cohen_d']:.4f} ({eff['effect']})"
            _emit(lines, (
                f"  {r['label']:<52} {r['p_original']:>8.6f} "
                f"{r['threshold']:>10.6f} {rej_str:>11} {eff_str:>10}"
            ))
        pd.DataFrame(hb_acc).to_csv(
            os.path.join(out_dir, "qvsc_holm_bonferroni_accuracy.csv"), index=False
        )
        _emit(lines, "  [CSV: qvsc_holm_bonferroni_accuracy.csv]")


    # Nota fora do else — emitida independentemente do resultado concreto
    _emit(lines, (
        "\n  Nota metodológica (12.6a):\n"
        "  Ausência de rejeição de H0 após Holm-Bonferroni indica que as diferenças\n"
        "  observadas em accuracy/F1 não são estatisticamente distinguíveis do acaso\n"
        "  ao nível α=0.05, dado o número de pares disponíveis. Isso não implica\n"
        "  equivalência absoluta — pode refletir baixo poder estatístico (n de pares\n"
        "  limitado por dataset×fold). Interprete em conjunto com 12.6b (tempo):\n"
        "  paridade preditiva com custo computacional superior é o perfil típico\n"
        "  de VQC em hardware NISQ simulado."
    ))

    # ── 12.6b Métricas de Tempo ───────────────────────────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  12.6b — Holm-Bonferroni: Métricas de Tempo\n"
        f"  {SEP2}\n"
        f"  Total de testes: {len(all_p_tempo)}"
    ))

    if len(all_p_tempo) < 2:
        _emit(lines, "  [AVISO] Menos de 2 p-valores de tempo. Correção não aplicada.")
    else:
        hb_tempo = holm_bonferroni(all_p_tempo, all_p_labels_tempo)

        _emit(lines, (
            f"\n  {'Comparação':<52} {'p_orig':>8} {'threshold':>10} "
            f"{'H0 rejeit.':>11} {'effect':>10}"
        ))
        _emit(lines, f"  {'-'*97}")
        for r, eff in sorted(
            zip(hb_tempo, all_effects_tempo),
            key=lambda x: x[0]["p_original"]
        ):
            rej_str = "SIM ✓" if r["rejected_H0"] else "não"
            eff_str = f"{eff['r']:.4f} ({eff['effect']})"
            _emit(lines, (
                f"  {r['label']:<52} {r['p_original']:>8.6f} "
                f"{r['threshold']:>10.6f} {rej_str:>11} {eff_str:>10}"
            ))

        pd.DataFrame(hb_tempo).to_csv(
            os.path.join(out_dir, "qvsc_holm_bonferroni_tempo.csv"), index=False
        )
        _emit(lines, "  [CSV: qvsc_holm_bonferroni_tempo.csv]")