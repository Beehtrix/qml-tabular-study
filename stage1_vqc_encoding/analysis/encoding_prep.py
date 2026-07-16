"""
encoding_prep.py — Análise de Pares de Encoding e Pré-Processamento
====================================================================
Responsabilidade única: dado um par de JSONs metodologicamente válido
(gerado por build_pairs/pairs.py), executar toda a análise comparativa
entre eles e emitir o bloco correspondente no relatório.

FLUXO DE UMA ANÁLISE DE PAR
─────────────────────────────────────
  1. Verificar confundidores (máquina, n_qubits).
  2. Descritivas gerais (todos os noise_levels, exploratório).
  3. t de Welch independente (exploratório, ignora folds e noise_level).
  4. t pareado confirmatório (INTER_JSON_PAIR_KEYS: dataset/fold/noise_level).
  5. Delta por noise_level via t pareado alinhado por fold (MÉDIO-E5).
  6. Salvar CSV de deltas.
  7. Conclusão.

PRINCÍPIO CVU
─────────────
Pares chegam aqui já validados por build_pairs/pairs.py.
pair_type="encoding" → prep fixo, encoding varia.
pair_type="prep"     → encoding fixo, prep varia.

CRÍTICO-B5 (noise_level no pareamento)
───────────────────────────────────────
INTER_JSON_PAIR_KEYS inclui noise_level: comparar encodings sob o mesmo
nível de ruído garante que a diferença observada é do encoding, não do
canal quântico. Seeds omitidas por serem independentes entre JSONs.

MÉDIO-E5 (t pareado por fold no delta)
───────────────────────────────────────
O delta por noise_level usa t pareado alinhado por fold, não t
independente. Mesmo fold = mesma partição treino/teste = par natural.
Fallback para t independente com aviso explícito quando há < 2 pares.

COMPATIBILIDADE COM OS JSONs
──────────────────────────────
  noise_levels = {0.0, 0.001, 0.005, 0.01, 0.05}
  O código usa .unique() — não assume quais valores existem.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from config import INTER_JSON_PAIR_KEYS, SEP, SEP2, ALPHA
from utils import _emit, parse_encoding_from_key, parse_prep_from_key
from descriptives import descriptive_stats, print_desc, extract_accuracy, extract_by_noise, emit_desc, _single_meta

from tests import (
    ttest_independent,
    ttest_paired_aligned,
    cohens_d,
    cohens_d_paired,
    interpret_p,
    interpret_d,
    print_ttest,
    holm_bonferroni
)


# ─────────────────────────────────────────────────────────────────────────────
# Verificação de confundidores
# ─────────────────────────────────────────────────────────────────────────────

def _warn_confounders(
    key_a: str,
    key_b: str,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    lines: list[str],
) -> None:
    """
    Emite avisos quando máquina ou n_qubits diferem entre os dois JSONs.

    Máquinas distintas → hardware diferente, backend quântico diferente,
    topologia de conectividade diferente. Comparação inválida.

    n_qubits distintos → circuitos com dimensionalidades diferentes.
    Diferença de accuracy pode ser do espaço de Hilbert, não do encoding.

    Nota: build_pairs/ já agrupa por máquina (by_machine[mach]), então
    esta verificação é uma segunda linha de defesa — não deve disparar
    em uso normal do main.py.
    """
    ma = _single_meta(df_a, "machine")
    mb = _single_meta(df_b, "machine")
    qa = _single_meta(df_a, "n_qubits")
    qb = _single_meta(df_b, "n_qubits")

    if ma != mb:
        _emit(lines,
            f"  [⚠ CONFUNDIDOR] Máquinas distintas: '{ma}' vs '{mb}'. "
            f"Hardware e backend divergem — comparação inválida.")
    if str(qa) != str(qb):
        _emit(lines,
            f"  [⚠ CONFUNDIDOR] n_qubits distintos: {qa} vs {qb}. "
            f"Espaços de Hilbert diferentes — não comparáveis diretamente.")


# ─────────────────────────────────────────────────────────────────────────────
# Delta por noise_level (MÉDIO-E5)
# ─────────────────────────────────────────────────────────────────────────────

def _delta_by_noise(
    key_a: str,
    key_b: str,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    algorithm: str,
    lines: list[str],
    out_dir: str,
) -> None:
    """
    Calcula e reporta o delta de accuracy por noise_level entre dois JSONs.

    MÉDIO-E5: usa t pareado alinhado por fold dentro de cada noise_level.
    Fallback para t independente com aviso quando < 2 pares por fold.

    Salva CSV com os deltas em out_dir.
    """
    _emit(lines, (
        "\n  ── Delta por Nível de Ruído (CONFIRMATÓRIO — t pareado por fold) ──\n"
        "  [Mesmo fold = mesma partição treino/teste → par natural]\n"
        "  [v4 usava ttest_ind (independente), que violava a estrutura de k-fold]"
    ))

    na = extract_by_noise(df_a, algorithm)
    nb = extract_by_noise(df_b, algorithm)
    common = sorted(set(na) & set(nb))

    if not common:
        _emit(lines, "  [AVISO] Nenhum noise_level em comum entre os dois JSONs.")
        return

    _emit(lines, (
        f"\n  {'Ruído':>8} {'n_pares':>8} {'Média A':>10} {'Média B':>10} "
        f"{'Delta':>10} {'p-valor':>10} {'Sig':>22} {'Cohen d':>9}"
    ))
    _emit(lines, f"  {'-'*84}")

    rows = []
    fold_keys = ["dataset", "fold"]

    for nl in common:
        # Subsets filtrados por noise_level.
        df_a_nl = df_a[
            (df_a["algorithm"] == algorithm) &
            np.isclose(df_a["noise_level"].values, nl)
        ].copy()
        df_b_nl = df_b[
            (df_b["algorithm"] == algorithm) &
            np.isclose(df_b["noise_level"].values, nl)
        ].copy()

        avail_fold = [k for k in fold_keys
                      if k in df_a_nl.columns and k in df_b_nl.columns]

        # Agrega por mediana para eliminar duplicatas residuais.
        if avail_fold:
            
            # Mediana por (dataset, fold): colapsa múltiplos seeds dentro do mesmo
            # noise_level. Seeds são independentes por design — mediana é robusta
            # a outliers de inicialização de parâmetros quânticos.
            df_a_nl = df_a_nl.groupby(avail_fold, as_index=False)["accuracy"].median()
            df_b_nl = df_b_nl.groupby(avail_fold, as_index=False)["accuracy"].median()
            try:
                merged = pd.merge(
                    df_a_nl[avail_fold + ["accuracy"]],
                    df_b_nl[avail_fold + ["accuracy"]],
                    on=avail_fold,
                    suffixes=("_a", "_b"),
                    validate="one_to_one",
                )
            except pd.errors.MergeError:
                merged = pd.DataFrame()
        else:
            merged = pd.DataFrame()

        mean_a = float(np.mean(na[nl]))
        mean_b = float(np.mean(nb[nl]))
        delta  = mean_b - mean_a

        if len(merged) >= 2:
            a_paired = merged["accuracy_a"].values
            b_paired = merged["accuracy_b"].values
            t_nl, p_nl = stats.ttest_rel(a_paired, b_paired)
            d_nl       = cohens_d_paired(a_paired, b_paired)
            n_pares    = len(merged)
        else:
            _emit(lines,
                f"  [AVISO] noise={nl:.3f}: menos de 2 pares por fold "
                f"(n_a={len(na[nl])}, n_b={len(nb[nl])}). "
                f"Usando t independente como fallback.")
            if len(na[nl]) >= 2 and len(nb[nl]) >= 2:
                _, p_nl = stats.ttest_ind(na[nl], nb[nl], equal_var=False)
                d_nl    = cohens_d(na[nl], nb[nl])
            else:
                p_nl = d_nl = float("nan")
            n_pares = min(len(na[nl]), len(nb[nl]))

        _emit(lines, (
            f"  {nl:>8.3f} {n_pares:>8} {mean_a:>10.6f} {mean_b:>10.6f}"
            f" {delta:>+10.6f} {float(p_nl):>10.6f} {interpret_p(p_nl):>22}"
            f" {float(d_nl):>9.4f}"
        ))
        rows.append(dict(
            noise_level=round(float(nl), 3),
            n_pairs=n_pares,
            mean_A=mean_a,
            mean_B=mean_b,
            delta=delta,
            p_value=float(p_nl),
            cohen_d=float(d_nl),
            significant=bool(float(p_nl) < ALPHA) if not np.isnan(p_nl) else False,
        ))

    if rows:
        sa = re.sub(r"[^\w]", "_", key_a)
        sb = re.sub(r"[^\w]", "_", key_b)
        csv_name = f"deltas_{sa}_vs_{sb}.csv"
        df_deltas = pd.DataFrame(rows)
        df_deltas["noise_level"] = df_deltas["noise_level"].map(lambda x: f"{x:.3f}")
        df_deltas.to_csv(os.path.join(out_dir, csv_name), index=False)
        _emit(lines, f"  [CSV: {csv_name}]")
     
        # Holm — rows acessível aqui, dentro de _delta_by_noise
        p_vals = [r["p_value"] for r in rows if not np.isnan(r["p_value"])]
        labels = [f"noise={r['noise_level']}" for r in rows if not np.isnan(r["p_value"])]
        if len(p_vals) >= 2:
            hb = holm_bonferroni(p_vals, labels)
            _emit(lines, f"\n  Correção Holm-Bonferroni ({len(p_vals)} testes por noise_level):")
            for h in hb:
                rej = "SIM ✓" if h["rejected_H0"] else "não"
                _emit(lines, (
                    f"  {h['label']:<14} p={h['p_original']:.6f}"
                    f"  threshold={h['threshold']:.6f}  H0 rejeitada: {rej}"
                ))
            return hb
        # Não há testes suficientes para aplicar Holm-Bonferroni.
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Análise principal de um par
# ─────────────────────────────────────────────────────────────────────────────

def analyze_pair(
    key_a: str,
    key_b: str,
    frames: dict[str, pd.DataFrame],
    algorithm: str,
    lines: list[str],
    out_dir: str,
    pair_type: str = "encoding",
)  -> dict | None:
    """
    Executa análise comparativa completa entre dois JSONs.

    Parâmetros
    ----------
    key_a, key_b : str
        Chaves dos dois JSONs em frames. Devem ser um par válido CVU
        (gerado por build_encoding_pairs ou build_prep_pairs).
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
    algorithm : str
        Ex: "VQC".
    lines : list[str]
        Buffer do relatório.
    out_dir : str
        Diretório de saída para CSVs.
    pair_type : str
        "encoding" — prep fixo, encoding varia.
        "prep"     — encoding fixo, prep varia.

    Estrutura do bloco emitido:
      1. Cabeçalho com variável isolada e variável controlada.
      2. Avisos de confundidor (máquina/n_qubits).
      3. Descritivas gerais (todos os noise_levels).
      4. t Welch exploratório.
      5. t pareado confirmatório (INTER_JSON_PAIR_KEYS).
      6. Delta por noise_level (t pareado por fold).
      7. Conclusão.
    """
    label_tipo = "ENCODING" if pair_type == "encoding" else "PRÉ-PROCESSAMENTO"
    _emit(lines, (
        f"\n{SEP}\n"
        f"  COMPARAÇÃO DE {label_tipo}: {key_a} vs {key_b} [{algorithm}]\n"
        f"{SEP}"
    ))

    if key_a not in frames:
        _emit(lines, f"  [AVISO] '{key_a}' não encontrado em frames.")
        return
    if key_b not in frames:
        _emit(lines, f"  [AVISO] '{key_b}' não encontrado em frames.")
        return

    df_a = frames[key_a]
    df_b = frames[key_b]

    enc_a  = parse_encoding_from_key(key_a, df_a)
    enc_b  = parse_encoding_from_key(key_b, df_b)
    prep_a = parse_prep_from_key(key_a, df_a)
    prep_b = parse_prep_from_key(key_b, df_b)

    if pair_type == "encoding":
        _emit(lines, (
            f"  Variável isolada : ENCODING ({enc_a} ↔ {enc_b})\n"
            f"  Controlada       : prep={prep_a} (idêntico nos dois JSONs)"
        ))
    else:
        _emit(lines, (
            f"  Variável isolada : PRÉ-PROCESSAMENTO ({prep_a} ↔ {prep_b})\n"
            f"  Controlada       : encoding={enc_a} (idêntico nos dois JSONs)"
        ))

    _warn_confounders(key_a, key_b, df_a, df_b, lines)

    # ── Extração de accuracy ──────────────────────────────────────────────────
    try:
        acc_a = extract_accuracy(df_a, algorithm)
        acc_b = extract_accuracy(df_b, algorithm)
    except ValueError as e:
        _emit(lines, f"  [AVISO] {e}")
        return

    # ── Descritivas gerais ────────────────────────────────────────────────────
    for lbl, arr in [(key_a, acc_a), (key_b, acc_b)]:
        emit_desc(arr, lbl, lines, prefix="  ── Descritivas (todos os noise_levels)")
    # ── t Welch exploratório ──────────────────────────────────────────────────
    _emit(lines, (
        "\n  ── Teste t Welch (EXPLORATÓRIO) ──\n"
        "  [Ignora estrutura de folds e noise_level. Ver pareado abaixo.]"
    ))
    res_t = ttest_independent(acc_a, acc_b)
    if res_t is None:
        _emit(lines, "  [AVISO] Amostras insuficientes para t de Welch.")
    else:
        ttest_lines = [
            f"    {'Tipo':<24} t Welch (independente)",
            f"    {'t':<24} {res_t['t']:>10.4f}",
            f"    {'p-valor':<24} {res_t['p']:>10.6f}  →  {res_t['sig']}",
            f"    {'Cohens d':<24} {res_t['cohen_d']:>10.4f}  →  efeito {res_t['effect']}",
            f"    {'n (A, B)':<24} {res_t['n_a']:>5}, {res_t['n_b']:>4}",
        ]
        for line in ttest_lines:
            print(line)
            lines.append(line)

    # ── t pareado confirmatório ───────────────────────────────────────────────
    _emit(lines, (
        f"\n  ── Teste t Pareado (CONFIRMATÓRIO) ──\n"
        f"  Chaves: {INTER_JSON_PAIR_KEYS}\n"
        f"  [noise_level incluído: comparação feita por nível de ruído]\n"
        f"  [seed excluído: seeds independentes entre JSONs por design]"
    ))
    res_tp = ttest_paired_aligned(df_a, df_b, algorithm)
    if res_tp is None:
        _emit(lines, "  [AVISO] Pareamento insuficiente (< 2 pares).")
    else:
        ttest_lines = [
            f"    {'Tipo':<24} t pareado",
            f"    {'t':<24} {res_tp['t']:>10.4f}",
            f"    {'p-valor':<24} {res_tp['p']:>10.6f}  →  {res_tp['sig']}",
            f"    {'Cohens d':<24} {res_tp['cohen_d']:>10.4f}  →  efeito {res_tp['effect']}",
            f"    {'n pares':<24} {res_tp['n_pairs']:>10}",
            f"    {'chaves usadas':<24} {', '.join(res_tp['pair_keys_used'])}",
        ]
        if res_tp.get("shapiro") is not None:
            sh = res_tp["shapiro"]
            flag = "✓ normal" if sh["normal"] else "⚠ não-normal (ver nota TCL)"
            ttest_lines.append(
                f"    {'Shapiro-Wilk (diffs)':<24} p={sh['p']:.4f}  →  {flag}  (n={sh['n']})"
            )
        for line in ttest_lines:
            print(line)
            lines.append(line)

    # ── Delta por noise_level ─────────────────────────────────────────────────
    holm_results = _delta_by_noise(key_a, key_b, df_a, df_b, algorithm, lines, out_dir)
        
    # ── Conclusão ─────────────────────────────────────────────────────────────
    mean_a = float(np.mean(acc_a))
    mean_b = float(np.mean(acc_b))

    if np.isclose(mean_a, mean_b, atol=1e-6):
        winner_key = None
        winner_label = "empate"
    else:
        winner_key = key_b if mean_b > mean_a else key_a
        winner_label = winner_key
    best_mean = max(mean_a, mean_b)

    significant = (
        res_tp is not None
        and res_tp["p"] < ALPHA
    )

    conclusion = (
        f"\n  ── Conclusão ──\n"
        f"  → Welch:   "
    )
    if res_t:
        conclusion += (
            f"p={res_t['p']:.4f} ({res_t['sig']}), "
            f"d={res_t['cohen_d']:.4f} ({res_t['effect']}) [exploratório]\n"
        )
    else:
        conclusion += "dados insuficientes\n"

    if res_tp:
        conclusion += (
            f"  → Pareado: p={res_tp['p']:.4f} ({res_tp['sig']}), "
            f"n={res_tp['n_pairs']} pares [confirmatório]\n"
        )

    conclusion += f"  → Melhor: {winner_label} (média={best_mean:.4f})"
    if holm_results:
        n_rej   = sum(1 for h in holm_results if h["rejected_H0"])
        n_total = len(holm_results)
        conclusion += (
            f"\n  → Após Holm: {n_rej} de {n_total} noise_levels "
            f"rejeitaram H0 (α={ALPHA})"
        )
    _emit(lines, conclusion)

    # ── Retorno estruturado ───────────────────────────────────────────────────
    return {
        "winner_key": winner_key,
        "pair_type": pair_type,
        "key_a": key_a,
        "key_b": key_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "significant": significant,
        "p_paired": res_tp["p"] if res_tp is not None else None,
        "cohen_d": res_tp["cohen_d"] if res_tp is not None else None,
    }