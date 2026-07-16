"""
anova.py — ANOVA One-Way e Kruskal-Wallis
==========================================
Responsabilidade única: ANOVA de accuracy e Kruskal-Wallis de tempo,
estratificadas por noise_level × n_qubits.

ANÁLISE GLOBAL vs ESTRATIFICADA
────────────────────────────────
  ANOVA global (secundária): mistura os 5 noise_levels. Emite aviso
  explícito de confundidor — serve apenas como referência rápida.

  ANOVA estratificada (primária — MÉDIO-D5): controla noise_level e
  n_qubits antes de comparar encodings/preps. É a análise válida.

KRUSKAL-WALLIS PARA TEMPO
─────────────────────────
  Métricas de tempo têm distribuição assimétrica (cauda longa, outliers
  de simulação quântica). KW é preferível à ANOVA para esse caso.
  Aplicado sobre time_train_sec e time_predict_sec quando disponíveis.

  Nota: alguns JSONs (dell, nitro, rpi) não têm colunas time_*,
  apenas elapsed_sec. O módulo verifica presença antes de agrupar.

COMPATIBILIDADE COM OS JSONs
─────────────────────────────
  noise_levels = {0.0, 0.001, 0.005, 0.01, 0.05} — detectados via .unique().
  n_qubits pode variar entre máquinas (2 vs 4) — detectados via .unique().
  Grupos com zero registros são silenciosamente omitidos.

DEPENDÊNCIAS
────────────
  scikit-posthocs >= 0.7 — necessário para post-hoc de Dunn.
  Listado em requirements.txt. Instalar com:
      pip install scikit-posthocs
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scikit_posthocs as sp

from config import SEP, SEP2, TIME_METRICS, KNOWN_PREPS
from utils import _emit, parse_prep_from_key, clean_numeric, check_group_balance
from descriptives import extract_accuracy, extract_by_noise
from tests import anova_oneway, kruskal_wallis


# ─────────────────────────────────────────────────────────────────────────────
# ANOVA principal
# ─────────────────────────────────────────────────────────────────────────────

def anova_section(
    frames: dict[str, pd.DataFrame],
    algorithm: str,
    lines: list[str],
) -> None:
    """
    Executa ANOVA one-way e Kruskal-Wallis para os experimentos da máquina.

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
        Nunca passar frames global — misturaria máquinas.
    algorithm : str
        Ex: "VQC".
    lines : list[str]
        Buffer do relatório.

    Seções emitidas:
      1. ANOVA global (secundária, aviso de confundidor).
      2. ANOVA por prep (secundária).
      3. ANOVA estratificada por noise_level × n_qubits (primária).
      4. Kruskal-Wallis para time_train_sec e time_predict_sec.
      5. Post-hoc Dunn (Bonferroni) quando KW significativo e > 2 grupos.
    """
    _emit(lines, f"\n{SEP}\n  ANOVA ONE-WAY — ENCODINGS E PREPROCESSAMENTOS [{algorithm}]\n{SEP}")
    _emit(lines, (
        "  ANOVA: paramétrica, para accuracy (aprox. normal por CLT com k-fold).\n"
        "  Kruskal-Wallis: não-paramétrica, para métricas de TEMPO (cauda longa).\n\n"
        "  [Limitação — CRÍTICO]: Folds de k-fold NÃO são observações independentes\n"
        "  (Bouckaert, 2003; Nadeau & Bengio, 2003). ANOVA one-way viola premissa\n"
        "  de independência ao tratar cada fold como unidade separada.\n"
        "  ANOVA aqui é EXCLUSIVAMENTE exploratória — não usar como evidência\n"
        "  confirmatória. Análise confirmatória: t pareado (seções de encoding/prep).\n\n"
        "  MÉDIO-D5: ANOVA global mistura os 5 noise_levels como se fossem o\n"
        "  mesmo grupo — ruído é confundidor. A ANOVA estratificada abaixo é\n"
        "  a análise primária."
    ))

    # ── Coleta grupos por experimento ─────────────────────────────────────────
    groups_all:    list[np.ndarray] = []
    labels_all:    list[str]        = []
    groups_by_prep: dict[str, list[np.ndarray]] = {p: [] for p in KNOWN_PREPS}
    nqubits_set:   set[int]         = set()

    for key, df in sorted(frames.items()):
        if algorithm not in df["algorithm"].values:
            continue
        try:
            arr = extract_accuracy(df, algorithm)
        except ValueError as e:
            _emit(lines, f"  [AVISO] {e}. Pulando '{key}'.")
            continue

        groups_all.append(arr)
        labels_all.append(key)

        if "n_qubits" in df.columns:
            for nq in df["n_qubits"].dropna().unique():
                nqubits_set.add(int(nq))

        prep = parse_prep_from_key(key, df)
        if prep in groups_by_prep:
            groups_by_prep[prep].append(arr)

    if len(groups_all) < 2:
        _emit(lines, "  [AVISO] Menos de 2 grupos com dados. ANOVA não aplicada.")
        return

    # ── Aviso de n_qubits misto ───────────────────────────────────────────────
    if len(nqubits_set) > 1:
        _emit(lines, (
            f"  [⚠ CONFUNDIDOR] ANOVA global mistura n_qubits={sorted(nqubits_set)}. "
            f"Use análise estratificada abaixo."
        ))

    # ── ANOVA global (secundária) ─────────────────────────────────────────────
    _emit(lines, (
        f"\n  ANOVA global ({len(groups_all)} grupos: {', '.join(labels_all)})\n"
        "  [⚠ SECUNDÁRIA: mistura todos os noise_levels e n_qubits — ver estratificada]"
    ))
    res = anova_oneway(*groups_all)
    gs  = [len(g) for g in groups_all]
    _emit(lines, f"  F={res['F']:.4f}  p={res['p']:.6f}  → {res['sig']}")
    bw = check_group_balance(gs)
    if bw:
        _emit(lines, f"  {bw}")

    # ── ANOVA por prep (secundária) ───────────────────────────────────────────
    for prep, arrs in groups_by_prep.items():
        if len(arrs) < 2:
            continue
        r  = anova_oneway(*arrs)
        gs = [len(g) for g in arrs]
        _emit(lines, (
            f"\n  ANOVA prep='{prep}' ({len(arrs)} grupos) "
            f"[⚠ mistura noise_levels]"
        ))
        _emit(lines, f"  F={r['F']:.4f}  p={r['p']:.6f}  → {r['sig']}")
        bw = check_group_balance(gs)
        if bw:
            _emit(lines, f"  {bw}")

    # ── ANOVA estratificada: noise_level × n_qubits (primária) ───────────────
    all_noise: set[float] = set()
    for df in frames.values():
        if "noise_level" in df.columns:
            for v in df["noise_level"].dropna().unique():
                all_noise.add(round(float(v), 6))

    if not all_noise:
        _emit(lines, "\n  [AVISO] noise_level ausente — ANOVA estratificada não aplicada.")
    else:
        n_tests = len(all_noise) * (len(nqubits_set) or 1)
        _emit(lines, (
            f"\n  {SEP2}\n"
            f"  ANOVA ESTRATIFICADA: noise_level × n_qubits [ANÁLISE PRIMÁRIA]\n"
            f"  {SEP2}\n"
            f"  {len(all_noise)} noise_levels × {len(nqubits_set) or 1} configurações "
            f"= {n_tests} testes simultâneos.\n"
            "  Ruído controlado → comparação de encoding sem confundidor.\n"
            f"  [AVISO] {n_tests} comparações simultâneas — interpretar p-valores "
            f"com correção de Bonferroni (α/{n_tests}) ou Benjamini-Hochberg."
        ))

        nq_iter = sorted(nqubits_set) if nqubits_set else [None]

        for nq in nq_iter:
            for nl in sorted(all_noise):
                sg: list[np.ndarray] = []
                sl: list[str]        = []

                for key, df in sorted(frames.items()):
                    if algorithm not in df["algorithm"].values:
                        continue
                    if "noise_level" not in df.columns:
                        continue

                    sub = df[df["algorithm"] == algorithm]

                    if nq is not None and "n_qubits" in df.columns:
                        sub = sub[sub["n_qubits"] == nq]

                    sub = sub[np.isclose(sub["noise_level"].values, nl)]

                    if len(sub) > 0:
                        arr = clean_numeric(
                            pd.to_numeric(sub["accuracy"], errors="coerce").values
                        )
                        if len(arr) > 0:
                            sg.append(arr)
                            sl.append(key)

                if len(sg) < 2:
                    continue

                r   = anova_oneway(*sg)
                gs  = [len(g) for g in sg]
                nq_s = f"n_qubits={nq} | " if nq is not None else ""
                _emit(lines, (
                    f"  {nq_s}noise={nl:.3f}  "
                    f"[{', '.join(f'{l}(n={n})' for l, n in zip(sl, gs))}]"
                    f"  →  F={r['F']:.4f}  p={r['p']:.6f}  {r['sig']}"
                ))
                bw = check_group_balance(gs)
                if bw:
                    _emit(lines, f"    {bw}")

    # ── Kruskal-Wallis para tempo ─────────────────────────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        "  Kruskal-Wallis — Métricas de Tempo (entre configurações)\n"
        f"  {SEP2}\n"
        "  Não-paramétrico: adequado para distribuições de tempo com cauda longa.\n"
        "  Nota: KW testa diferença estocástica (P(A>B) ≠ 0.5), não de medianas."
    ))

    for metric, mlabel in [
        ("time_train_sec",   "Treino"),
        ("time_predict_sec", "Predição"),
    ]:
        time_groups: list[np.ndarray] = []
        time_labels: list[str]        = []

        for key, df in sorted(frames.items()):
            if algorithm not in df["algorithm"].values:
                continue
            if metric not in df.columns:
                continue
            vals = clean_numeric(
                pd.to_numeric(
                    df[df["algorithm"] == algorithm][metric],
                    errors="coerce",
                ).values
            )
            if len(vals) > 0:
                time_groups.append(vals)
                time_labels.append(key)

        if len(time_groups) < 2:
            _emit(lines, (
                f"\n  KW {mlabel}: dados insuficientes ou coluna ausente em "
                f">= {2 - len(time_groups)} configurações."
            ))
            continue

        kw = kruskal_wallis(*time_groups)
        _emit(lines, (
            f"\n  KW {mlabel} ({len(time_groups)} grupos: {', '.join(time_labels)})\n"
            f"  H={kw['H']:.4f}  p={kw['p']:.6f}  → {kw['sig']}"
        ))

        # Post-hoc de Dunn com Bonferroni apenas se KW significativo e > 2 grupos.
        if kw["p"] < 0.05 and len(time_groups) > 2:
            data_ph   = np.concatenate(time_groups)
            labels_ph = np.concatenate([
                np.full(len(g), lbl)
                for g, lbl in zip(time_groups, time_labels)
            ])
            dunn = sp.posthoc_dunn(
                pd.DataFrame({"val": data_ph, "grp": labels_ph}),
                val_col="val", group_col="grp", p_adjust="bonferroni"
            )
            out_dunn = dunn.to_string(float_format=lambda x: f"{x:.4f}")
            _emit(lines, "  Post-hoc Dunn (Bonferroni):")
            print(out_dunn)
            lines.append(out_dunn)