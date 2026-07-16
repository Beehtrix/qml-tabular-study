"""
timing_section.py — Complexidade Computacional: Tempo
======================================================
Responsabilidade única: seção 11 do relatório — descritivas e testes
sobre as métricas de tempo (preprocess, train, predict, elapsed).

COMPATIBILIDADE COM OS JSONs
──────────────────────────────
  Alguns JSONs (dell, nitro, rpi) NÃO têm time_train_sec, time_predict_sec
  ou time_preprocess_sec — apenas elapsed_sec. O módulo verifica presença
  de cada coluna antes de acessá-la.

  A variável time_train_sec de VQC NÃO é comparável com a de clássicos
  (LEVE-J): VQC inclui loop de otimização variacional; clássico inclui
  apenas sklearn.fit().

LEVE-F5 (estratificação de tempo do VQC por noise_level)
─────────────────────────────────────────────────────────
  DepolarizingChannel aumenta overhead de simulação em default.mixed.
  Misturar noise=0.0 e noise>0 distorceria médias e medianas de treino.
  As descritivas de tempo do VQC são estratificadas por noise_level.

LEVE-I (elapsed_sec como métrica macro)
────────────────────────────────────────
  elapsed_sec pode incluir overhead não instrumentado (retry de circuito,
  alocação de memória). As métricas parciais são mais precisas para
  decomposição. elapsed é reportado mas não usado para comparação.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import SEP, SEP2, TIME_METRICS
from utils import _emit, clean_numeric
from descriptives import time_desc_table
from tests import mannwhitney_test, print_mannwhitney
from loader import build_combined_df


def timing_section(
    frames: dict[str, pd.DataFrame],
    vqc_algorithm: str,
    lines: list[str],
    out_dir: str,
) -> None:
    """
    Seção 11 — Complexidade Computacional: Tempo.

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
    """
    _emit(lines, f"\n{SEP}\n  SEÇÃO 11 — COMPLEXIDADE COMPUTACIONAL: TEMPO\n{SEP}")
    _emit(lines, (
        "  Métricas:\n"
        "    time_preprocess_sec : pré-processamento dos dados\n"
        "    time_train_sec      : otimização variacional (VQC) / sklearn.fit() (clássico)\n"
        "    time_predict_sec    : inferência no conjunto de teste\n"
        "    elapsed_sec         : tempo total (inclui overhead não instrumentado)\n\n"
        "  LEVE-I : elapsed_sec é métrica MACRO — use as parciais para decomposição.\n"
        "  LEVE-J : time_train_sec NÃO é comparável entre VQC e clássicos.\n"
        "  MÉDIO-4: noise_level nos clássicos é metadado co-registrado do VQC.\n"
        "  LEVE-F5: tempo VQC estratificado por noise_level (DepolarizingChannel\n"
        "           aumenta overhead de simulação — misturar distorceria métricas).\n\n"
        "  Testes: Mann-Whitney U (não-paramétrico — tempo tem cauda longa).\n"
        "  Nota: alguns JSONs (dell/nitro/rpi) não têm time_*, apenas elapsed_sec."
    ))

    combined = build_combined_df(frames)

    # ── 11.1 Descritivas por algoritmo ───────────────────────────────────────
    _emit(lines, f"\n  {SEP2}\n  11.1 — Descritivas por Algoritmo\n  {SEP2}")

    for metric, mlabel in TIME_METRICS.items():
        if metric not in combined.columns:
            _emit(lines, f"\n  ── {mlabel} ──\n  [coluna '{metric}' ausente nos JSONs desta máquina]")
            continue

        _emit(lines, f"\n  ── {mlabel} ──")
        tbl = time_desc_table(combined, "algorithm", metric)
        if tbl.empty:
            _emit(lines, "  (sem dados)")
            continue

        out = tbl.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
        )
        print(out)
        lines.append(out)
        tbl.to_csv(
            os.path.join(out_dir, f"time_{metric}_by_algorithm.csv"),
            index=False,
        )
        _emit(lines, f"  [CSV: time_{metric}_by_algorithm.csv]")

    # ── 11.2 Tempo do VQC estratificado por noise_level (LEVE-F5) ────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  11.2 — Tempo por Configuração [{vqc_algorithm}] — Estratificado por noise_level\n"
        f"  {SEP2}\n"
        "  LEVE-F5: DepolarizingChannel aumenta overhead de simulação.\n"
        "  Descritivas separadas por noise_level evitam distorção de médias."
    ))

    # Coleta subsets VQC de todos os experimentos.
    vqc_rows = []
    for key, df in frames.items():
        if vqc_algorithm not in df["algorithm"].values:
            continue
        if "algo_type" in df.columns:
            sub = df[
                (df["algorithm"] == vqc_algorithm) &
                (df["algo_type"] == "quantum")
            ].copy()
        else:
            sub = df[df["algorithm"] == vqc_algorithm].copy()
        if sub.empty:
            continue
        sub["exp_key"] = key
        vqc_rows.append(sub)

    if not vqc_rows:
        _emit(lines, f"  [AVISO] Sem dados de {vqc_algorithm}.")
    else:
        vqc_df = pd.concat(vqc_rows, ignore_index=True)

        noise_levels_vqc: list[float] = []
        if "noise_level" in vqc_df.columns:
            noise_levels_vqc = sorted(
                round(float(nl), 6)
                for nl in vqc_df["noise_level"].dropna().unique()
            )

        for metric, mlabel in TIME_METRICS.items():
            if metric not in vqc_df.columns:
                continue

            _emit(lines, f"\n  ── {mlabel} — {vqc_algorithm} por configuração ──")

            if not noise_levels_vqc:
                # Sem noise_level — tabela simples por exp_key.
                tbl = time_desc_table(vqc_df, "exp_key", metric).rename(
                    columns={"exp_key": "config"}
                )
                if not tbl.empty:
                    out = tbl.to_string(
                        index=False,
                        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
                    )
                    print(out)
                    lines.append(out)
            else:
                # Tabela com coluna de noise_level.
                rows_nl = []
                for nl in noise_levels_vqc:
                    sub_nl = vqc_df[np.isclose(vqc_df["noise_level"].values, nl)]
                    for key_grp, sub_key in sub_nl.groupby("exp_key"):
                        vals = clean_numeric(
                            pd.to_numeric(sub_key[metric], errors="coerce").values
                        )
                        if len(vals) == 0:
                            continue
                        rows_nl.append({
                            "config":      key_grp,
                            "noise_level": f"{nl:.3f}",
                            "n":           len(vals),
                            "mean":        float(np.mean(vals)),
                            "median":      float(np.median(vals)),
                            "std": (
                                float(np.std(vals, ddof=1))
                                if len(vals) > 1 else float("nan")
                            ),
                        })

                if rows_nl:
                    tbl_nl = pd.DataFrame(rows_nl)
                    out = tbl_nl.to_string(
                        index=False,
                        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
                    )
                    print(out)
                    lines.append(out)
                    csv_name = f"time_{metric}_{vqc_algorithm}_by_noise.csv"
                    tbl_nl.to_csv(os.path.join(out_dir, csv_name), index=False)
                    _emit(lines, f"  [CSV: {csv_name}]")

    # ── 11.3 Impacto do noise_level no tempo de treino ────────────────────────
    _emit(lines, (
        f"\n  {SEP2}\n"
        f"  11.3 — Impacto do Noise Level no Tempo de Treino [{vqc_algorithm}]\n"
        f"  {SEP2}\n"
        "  Hipótese: DepolarizingChannel aumenta overhead em default.mixed.\n"
        "  Filtrado por algo_type=='quantum' (MÉDIO-4)."
    ))

    if "algo_type" in combined.columns:
        vqc_combined = combined[
            (combined["algorithm"] == vqc_algorithm) &
            (combined["algo_type"] == "quantum")
        ].copy()
    else:
        vqc_combined = combined[combined["algorithm"] == vqc_algorithm].copy()

    if vqc_combined.empty or "time_train_sec" not in combined.columns:
        _emit(lines, "  [AVISO] time_train_sec ausente ou sem dados de VQC quântico.")
    elif "noise_level" not in vqc_combined.columns:
        _emit(lines, "  [AVISO] Coluna noise_level ausente.")
    else:
        tbl = (
            vqc_combined.groupby("noise_level")["time_train_sec"]
            .agg(
                n="count",
                mean="mean",
                median="median",
                std=lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
            )
            .reset_index()
        )

        _emit(lines, (
            f"  {'noise':>8} {'n':>6} {'mean (s)':>10} {'median (s)':>12} {'std':>10}"
        ))
        _emit(lines, f"  {'-'*52}")
        for _, r in tbl.iterrows():
            _emit(lines, (
                f"  {r['noise_level']:>8.3f} {int(r['n']):>6} "
                f"{r['mean']:>10.4f} {r['median']:>12.4f} {r['std']:>10.4f}"
            ))

        # Mann-Whitney: noise=0.0 vs todos os demais agrupados.
        noise_vals = sorted(tbl["noise_level"].unique())
        if len(noise_vals) >= 2:
            t0 = clean_numeric(
                pd.to_numeric(
                    vqc_combined[
                        np.isclose(vqc_combined["noise_level"].values, noise_vals[0])
                    ]["time_train_sec"],
                    errors="coerce",
                ).values
            )
            t_rest = clean_numeric(
                pd.to_numeric(
                    vqc_combined[
                        ~np.isclose(vqc_combined["noise_level"].values, noise_vals[0])
                    ]["time_train_sec"],
                    errors="coerce",
                ).values
            )
            if len(t0) >= 2 and len(t_rest) >= 2:
                mw = mannwhitney_test(t0, t_rest)
                if mw:
                    _emit(lines, (
                        f"\n  Mann-Whitney: noise={noise_vals[0]:.3f} vs ruído>0\n"
                        f"    median limpo={np.median(t0):.4f}s"
                        f" | median ruidoso={np.median(t_rest):.4f}s\n"
                        f"    U={mw['U']:.0f}  p={mw['p']:.6f} ({mw['sig']})"
                        f"  r={mw['r']:.4f} ({mw['effect']})"
                    ))

        csv_name = f"time_train_noise_{vqc_algorithm}.csv"
        tbl["noise_level"] = tbl["noise_level"].map(lambda x: f"{x:.3f}")
        tbl.to_csv(os.path.join(out_dir, csv_name), index=False)
        _emit(lines, f"  [CSV: {csv_name}]")
