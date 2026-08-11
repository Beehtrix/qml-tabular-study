"""
main.py — Orquestrador Principal
=================================
Uso: python main.py [--json_dir DIR] [--out_dir DIR] [--algorithm VQC]

Fluxo de execução por máquina:
  1. load_jsons()                 → frames (global) + by_machine (por máquina)
  2. build_summary_rows()         → resumo executivo de accuracy (início)
  3. log_comparison_plan()        → plano CVU + pares válidos
  4. analyze_pair() por encoding  → seções de encoding
  5. analyze_pair() por prep      → seções de prep
  6. anova_section()              → ANOVA + Kruskal-Wallis
  7. timing_section()             → seção 11 de tempo
  8. quantum_vs_classical_section() → seção 12

INVARIANTE DE MÁQUINA
──────────────────────
Todas as análises de encoding, prep, ANOVA e timing iteram sobre
by_machine[mach], NÃO sobre frames global. Isso garante que JSONs de
máquinas distintas nunca sejam comparados.

A seção 12 (VQC vs clássico) também é executada por máquina —
cada máquina tem seus próprios clássicos co-registrados.

ESTRUTURA DE SAÍDA
───────────────────
  out_dir/
    <mach>/                        ← subpasta por máquina
      qml_report_<alg>_<mach>_<ts>.txt
      summary_VQC_<mach>.csv
      deltas_*.csv
      qvsc_*.csv
      time_*.csv

  Uma máquina → uma pasta → todos os seus arquivos juntos, sem bagunça.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from config import DEFAULT_ALGORITHM, SEP, SEP2
from utils import _emit , parse_prep_from_key
from loader import load_jsons, build_combined_df
from descriptives import emit_summary_table, build_summary_rows_by_dataset, build_encoding_summary, sigma_total_by_noise_groups, extract_accuracy
from build_pairs.pairs import log_comparison_plan
from encoding_prep import analyze_pair
from anova import anova_section
from timing_section import timing_section
from quantum_vs_classical.classical import quantum_vs_classical_section
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSON_DIR = ROOT_DIR / "results"
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "analysis"
# ─────────────────────────────────────────────────────────────────────────────
# Ponto de entrada
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="QML Statistical Analysis — Modular v1"
    )
    parser.add_argument(
        "--json_dir",  default=str(DEFAULT_JSON_DIR),
        help="Diretório raiz com os JSONs results_*.json (padrão: results/)"
    )
    parser.add_argument(
        "--out_dir",   default=str(DEFAULT_OUT_DIR),
        help="Diretório raiz de saída para relatório e CSVs (padrão: artifacts/analysis/)"
    )
    parser.add_argument(
        "--algorithm", default=DEFAULT_ALGORITHM,
        help=f"Algoritmo quântico a analisar (padrão: {DEFAULT_ALGORITHM})"
    )

    parser.add_argument(
        "--winning_key", default=None,
        help=(
            "Chave do experimento VQC vencedor para a seção 12 "
            "(ex: 'mac_origb_qu_prep_4q'). "
            "Se omitido, todos os VQCs da máquina são usados — "
            "resultado pode misturar configurações distintas."
        )
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'='*78}")
    print(f"  QML Statistical Analysis — Modular v1 | {args.algorithm}")
    print(f"  JSON dir : {args.json_dir}")
    print(f"  Out dir  : {args.out_dir}")
    print(f"{'='*78}\n")

    # ── Carregamento ──────────────────────────────────────────────────────────
    frames, by_machine = load_jsons(args.json_dir)
    machines = sorted(by_machine.keys())
    print(f"\nMáquinas: {machines}")
    print(f"Experimentos: {sorted(frames.keys())}\n")

    # ── Nome do relatório raiz (inclui todas as máquinas) — apenas log ────────
    mach_str = "_".join(machines) if machines else "unknown"
    print(f"  Iniciando análise para: {mach_str}\n")

    # ══════════════════════════════════════════════════════════════════════════
    # Iteração por máquina — cada uma ganha sua própria subpasta
    # ══════════════════════════════════════════════════════════════════════════
    for mach in machines:
        mach_frames = by_machine[mach]

        # Subpasta exclusiva desta máquina: qml_report/<mach>/
        mach_dir = os.path.join(args.out_dir, mach)
        os.makedirs(mach_dir, exist_ok=True)

        # Relatório desta máquina dentro da sua subpasta.
        rpath = os.path.join(
            mach_dir,
            f"qml_report_{args.algorithm}_{mach}_{ts}.txt",
        )
        print(f"  [{mach.upper()}] Relatório: {rpath}\n")

        lines: list[str] = [
            f"QML Statistical Analysis — Modular v1 | {args.algorithm}",
            f"Máquinas: {machines}",
            f"Experimentos: {sorted(mach_frames.keys())}",
            f"Gerado em: {ts}",
        ]

        _emit(lines, f"\n{'#'*78}")
        _emit(lines, f"  MÁQUINA: {mach.upper()}")
        _emit(lines, f"  Experimentos: {sorted(mach_frames.keys())}")
        _emit(lines, f"{'#'*78}")

        # ── Resumo executivo ──────────────────────────────────────────────────
        df_summary = emit_summary_table(
            mach_frames,
            args.algorithm,
            lines,
        )
        df_by_prep, df_by_enc = build_encoding_summary(mach_frames, args.algorithm)

        if not df_by_prep.empty:
            _emit(lines, (
                f"\n  ── Accuracy por Encoding × Prep "
                f"(todos os noise_levels colapsados) ──"
            ))
            out_prep = df_by_prep.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
            )
            print(out_prep)
            lines.append(out_prep)
            csv_prep = f"summary_encoding_prep_{args.algorithm}_{mach}.csv"
            df_by_prep.to_csv(os.path.join(mach_dir, csv_prep), index=False)
            _emit(lines, f"  [CSV: {csv_prep}]")

        if not df_by_enc.empty:
            _emit(lines, (
                f"\n  ── Accuracy por Encoding "
                f"(prep e noise_levels colapsados) ──"
            ))
            out_enc = df_by_enc.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x),
            )
            print(out_enc)
            lines.append(out_enc)
            csv_enc = f"summary_encoding_{args.algorithm}_{mach}.csv"
            df_by_enc.to_csv(os.path.join(mach_dir, csv_enc), index=False)
            _emit(lines, f"  [CSV: {csv_enc}]")

        df_sigma = sigma_total_by_noise_groups(mach_frames, args.algorithm)
        _emit(lines, "\n  ── DP real (within+between noise_level) por Encoding×Prep ──")
        _emit(lines, df_sigma.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        # ── Plano de comparações CVU ──────────────────────────────────────────
        encoding_pairs, prep_pairs = log_comparison_plan(
            mach_frames, mach, lines
        )

        # ── Análises de encoding ──────────────────────────────────────────────
        if not encoding_pairs:
            _emit(lines, (
                f"\n[AVISO — {mach}] Nenhum par de encoding encontrado.\n"
                "  Verifique se há ≥ 2 encodings distintos com o mesmo prep."
            ))
        else:
            _emit(lines, f"\n{'='*78}\n  ANÁLISES DE ENCODING — {mach.upper()}\n{'='*78}")
            for ka, kb in encoding_pairs:
                analyze_pair(
                    ka, kb, mach_frames,
                    args.algorithm, lines, mach_dir,
                    pair_type="encoding",
                )
        # ── Análises de pré-processamento ────────────────────────────────────
        prep_wins = Counter()
        winning_key = None

        if not prep_pairs:
            _emit(lines, (
                f"\n[AVISO — {mach}] Nenhum par de prep encontrado.\n"
                "  Verifique se há ≥ 2 preps distintos com o mesmo encoding."
            ))
        else:
            _emit(lines, f"\n{'=' * 78}\n  ANÁLISES DE PRÉ-PROCESSAMENTO — {mach.upper()}\n{'=' * 78}")
            for ka, kb in prep_pairs:
                result = analyze_pair(
                    ka, kb, mach_frames,
                    args.algorithm, lines, mach_dir,
                    pair_type="prep",
                )
                if result and result["winner_key"] is not None:
                    winner_prep = parse_prep_from_key(
                        result["winner_key"],
                        mach_frames[result["winner_key"]],
                    )
                    prep_wins[winner_prep] += 1

        if prep_wins:
            winning_prep = prep_wins.most_common(1)[0][0]

            # Entre todas as chaves com o prep vencedor, escolhe a de maior média
            candidates = {
                k: extract_accuracy(mach_frames[k], args.algorithm)
                for k in mach_frames
                if parse_prep_from_key(k, mach_frames[k]) == winning_prep
            }
            # derivar winning_key: qualquer chave com esse prep (ex: o de origb, maior média global)
            winning_key = max(
                candidates,
                key=lambda k: float(np.mean(extract_accuracy(mach_frames[k], args.algorithm)))
            )

            _emit(lines, (
                f"\n  [Winning Key] Prep vencedor: '{winning_prep}' "
                f"({prep_wins[winning_prep]} vitória(s) de {len(prep_pairs)} par(es)).\n"
                f"  [Winning Key] Chave selecionada (maior média): '{winning_key}'"
            ))
        else:
            _emit(lines, (
                "\n  [Winning Key] Nenhum prep se destacou consistentemente "
                "(todos os pares empataram)."
            ))

        # ── ANOVA ─────────────────────────────────────────────────────────────
        anova_section(mach_frames, args.algorithm, lines)

        # ── Timing ────────────────────────────────────────────────────────────
        timing_section(mach_frames, args.algorithm, lines, mach_dir)   # ← mach_dir

        # ── VQC vs Clássicos ──────────────────────────────────────────────────
        selected_key = args.winning_key or winning_key

        quantum_vs_classical_section(
            mach_frames, args.algorithm, lines, mach_dir,  # ← mach_dir
            winning_key=selected_key,
        )
        
        # ── Salva relatório desta máquina ─────────────────────────────────────
        with open(rpath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"\n  [{mach.upper()}] Relatório salvo em: {rpath}")

    print(f"\n{'='*78}")
    print(f"  Análise concluída. Saída em: {args.out_dir}/")
    for mach in machines:
        print(f"    {args.out_dir}/{mach}/")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()
