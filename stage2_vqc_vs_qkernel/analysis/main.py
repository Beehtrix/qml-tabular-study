"""
etapa2/main_etapa2.py — Orquestrador da Etapa 2
================================================
Ponto de entrada único. Carrega dados, executa todas as seções
de análise e salva relatório + CSVs em artifacts/analysis/.

Uso:
    python stage2_vqc_vs_qkernel/analysis/main.py

Argumentos:
    --json_dir   Diretório com os JSONs results_*.json da etapa 2
    --output_dir Diretório de saída (default: artifacts/analysis)
    --plots      Se passado, gera plots (requer matplotlib)
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from loader import load_results
from config import SEP, SEP2
from utils import emit

from performance    import run_performance_section
from cost_breakdown import run_cost_section
from scalability    import run_scalability_section
from noise_impact   import run_noise_section

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSON_DIR = ROOT_DIR / "results" / "Etapa2"
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "analysis"


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Análise Etapa 2 — TCC QML")
    p.add_argument(
        "--json_dir",
        default=str(DEFAULT_JSON_DIR),
        help="Diretório com os JSONs results_*.json da etapa 2 (padrão: results/Etapa2)",
    )
    p.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUT_DIR),
        help="Diretório de saída para relatório e CSVs (padrão: artifacts/analysis)",
    )
    p.add_argument(
        "--plots",
        action="store_true",
        help="Gerar plots (requer matplotlib instalado)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines: list[str] = []

    # ── Cabeçalho ─────────────────────────────────────────────────────────
    emit(lines, SEP)
    emit(lines, "RELATÓRIO ETAPA 2 — COMPARAÇÃO INTER-ALGORITMO")
    emit(lines, "SVM × VQC (origB / encB) × QKernel | FakeBrisbane | Nitro 5")
    emit(lines, f"Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    emit(lines, SEP)

    # ── Carregamento ──────────────────────────────────────────────────────
    df = load_results(args.json_dir)

    emit(lines, f"\nAlgoritmos carregados: {sorted(df['algo_label'].unique())}")
    emit(lines, f"Datasets: {sorted(df['dataset'].unique())}")
    emit(lines, f"Total de registros: {len(df)}")

    # ── Seções de análise ─────────────────────────────────────────────────
    results: dict = {}

    results["performance"]  = run_performance_section(df, lines)
    results["cost"]         = run_cost_section(df, lines)
    results["scalability"]  = run_scalability_section(df, lines)
    results["noise"]        = run_noise_section(df, lines)

    # ── Plots (opcional) ──────────────────────────────────────────────────
    if args.plots:
        _generate_plots(df, results, args.output_dir)

    # ── Persistência ──────────────────────────────────────────────────────
    _save_outputs(results, lines, args.output_dir, ts)

    emit(lines, f"\n{SEP}")
    emit(lines, f"✅ Relatório salvo em: {args.output_dir}")
    emit(lines, SEP)


# ─────────────────────────────────────────────────────────────────────────────
# Persistência
# ─────────────────────────────────────────────────────────────────────────────

def _save_outputs(
    results: dict,
    lines: list[str],
    output_dir: str,
    ts: str,
) -> None:
    """Salva relatório TXT e CSVs individuais."""

    # Relatório principal
    report_path = os.path.join(output_dir, f"report_etapa2_{ts}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  [SALVO] {report_path}")

    # CSVs individuais
    csv_map = {
        "auc_summary":       results.get("performance", {}).get("auc_table"),
        "acc_summary":       results.get("performance", {}).get("acc_table"),
        "gap_summary":       results.get("performance", {}).get("gap_table"),
        "wilcoxon":          results.get("performance", {}).get("wilcoxon"),
        "cost_summary":      results.get("cost", {}).get("cost_summary"),
        "cost_normalized":   results.get("cost", {}).get("cost_normalized"),
        "pareto_energy":     results.get("cost", {}).get("pareto_energy"),
        "pareto_qinf":       results.get("cost", {}).get("pareto_qinf"),
        "scalability_table": results.get("scalability", {}).get("scalability_table"),
        "qkernel_proj":      results.get("scalability", {}).get("qkernel_projections"),
        "noise_profile":     results.get("noise", {}).get("noise_profile"),
        "threshold":         results.get("noise", {}).get("threshold"),
        "score_std":         results.get("noise", {}).get("score_std"),
    }

    for name, obj in csv_map.items():
        if obj is None:
            continue
        if isinstance(obj, pd.DataFrame):
            path = os.path.join(output_dir, f"{name}_{ts}.csv")
            obj.to_csv(path, index=False)
            print(f"  [SALVO] {path}")
        elif hasattr(obj, "to_frame"):
            path = os.path.join(output_dir, f"{name}_{ts}.csv")
            obj.to_frame().to_csv(path)
            print(f"  [SALVO] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plots (esqueleto — implementar em plots/etapa2/)
# ─────────────────────────────────────────────────────────────────────────────

def _generate_plots(df: pd.DataFrame, results: dict, output_dir: str) -> None:
    """
    Gera todos os plots da etapa 2.

    Plots previstos (a implementar em plots/etapa2/):
      - pareto/         scatter AUC × E_real e AUC × Q_inf por dataset
      - cost_breakdown/ barras empilhadas E_real / Q_inf / Q_train / Vol
      - scalability/    curva O(n²) QKernel vs O(n) VQC projetada
      - noise/          heatmap depth × gate_error; boxplot score_std
      - confusion/      matrizes de confusão fold 4 (y_test/y_pred dos JSONs)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [AVISO] matplotlib não instalado — plots ignorados.")
        return

    plot_dir = os.path.join(Path(__file__).resolve().parent, "plots", "etapa2")

    os.makedirs(os.path.join(plot_dir, "pareto"),         exist_ok=True)
    os.makedirs(os.path.join(plot_dir, "cost_breakdown"), exist_ok=True)
    os.makedirs(os.path.join(plot_dir, "scalability"),    exist_ok=True)
    os.makedirs(os.path.join(plot_dir, "noise"),          exist_ok=True)
    os.makedirs(os.path.join(plot_dir, "confusion"),      exist_ok=True)

    print("  [INFO] Plots: diretórios criados. Implementação em plots/etapa2/.")


if __name__ == "__main__":
    main()
