"""
main.py — Orquestrador da Etapa 3
===================================
Ponto de entrada único. Carrega os 3 JSONs, executa todas as análises
e salva relatório + CSVs em artifacts/analysis/.

Uso:
    python stage3_real_hardware/analysis/main.py

Argumentos:
    --json_dir   Diretório com os 3 JSONs da Etapa 3
    --output_dir Diretório de saída (default: artifacts/analysis)

Outputs gerados (todos com sufixo <timestamp>):
    report_etapa3_<ts>.txt       — relatório completo de texto
    metrics_<ts>.csv             — acc/auc/f1 por backend + deltas
    scores_<ts>.csv              — decision scores por amostra (formato longo)
    scores_stats_<ts>.csv        — estatísticas descritivas dos scores
    score_shift_<ts>.csv         — shift ponto a ponto entre pares de backends
    t1t2_<ts>.csv                — T1/T2 por qubit e backend simulado
    confusion_<ts>.csv           — matrizes de confusão achatadas (TN/FP/FN/TP)
    cost_<ts>.csv                — custos computacionais por backend
    misclassified_<ts>.csv       — amostras com predição alterada (fake→real)
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from loader  import load_all
from analysis import run_all
from config  import SEP, BACKEND_ORDER, BACKEND_LABELS

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSON_DIR = ROOT_DIR / "results" / "Etapa3"
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "analysis"


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Análise Etapa 3 — TCC QML")
    p.add_argument(
        "--json_dir",
        default=str(DEFAULT_JSON_DIR),
        help="Diretório com os 3 JSONs da Etapa 3 (padrão: results/Etapa3)",
    )
    p.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUT_DIR),
        help="Diretório de saída para relatório e CSVs (padrão: artifacts/analysis)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Derivação de CSVs extras a partir dos resultados
# ─────────────────────────────────────────────────────────────────────────────

def _build_scores_stats(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas descritivas dos scores por backend."""
    return (
        scores_df.groupby(["backend_key", "backend"])["score"]
        .agg(["mean", "median", "std", "min", "max"])
        .round(6)
        .reset_index()
        .rename(columns={
            "mean":   "score_mean",
            "median": "score_median",
            "std":    "score_std",
            "min":    "score_min",
            "max":    "score_max",
        })
    )


def _build_score_shift(experiments: dict) -> pd.DataFrame:
    """Shift ponto a ponto (A − B) para os 3 pares de backends."""
    BK_BRISBANE  = "fake_brisbane_full_test"
    BK_MARRAKESH = "fake_marrakesh_full_test"
    BK_REAL      = "ibm_real"

    pairs = [
        (BK_REAL,     BK_MARRAKESH, "IBM real − FakeMarrakesh"),
        (BK_REAL,     BK_BRISBANE,  "IBM real − FakeBrisbane"),
        (BK_MARRAKESH,BK_BRISBANE,  "FakeMarrakesh − FakeBrisbane"),
    ]
    rows = []
    for key_a, key_b, label in pairs:
        if key_a not in experiments or key_b not in experiments:
            continue
        s_a = np.array(experiments[key_a]["decision_scores"])
        s_b = np.array(experiments[key_b]["decision_scores"])
        if len(s_a) != len(s_b):
            continue
        diff = s_a - s_b
        rows.append({
            "par":             label,
            "backend_a":       BACKEND_LABELS.get(key_a, key_a),
            "backend_b":       BACKEND_LABELS.get(key_b, key_b),
            "delta_mean":      round(float(diff.mean()),          6),
            "delta_median":    round(float(np.median(diff)),      6),
            "delta_std":       round(float(diff.std()),           6),
            "delta_max_abs":   round(float(np.abs(diff).max()),   6),
            "delta_max_abs_idx": int(np.abs(diff).argmax()),
        })
    return pd.DataFrame(rows)


def _build_confusion_flat(confusion: dict) -> pd.DataFrame:
    """Matrizes de confusão em formato achatado (uma linha por backend)."""
    rows = []
    for bk in BACKEND_ORDER:
        if bk not in confusion:
            continue
        cm = confusion[bk]
        tn, fp, fn, tp = cm.ravel()
        total = int(tn + fp + fn + tp)
        rows.append({
            "backend_key":   bk,
            "backend_label": BACKEND_LABELS.get(bk, bk),
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "n_total":   total,
            "n_correct": int(tn + tp),
            "accuracy":  round((tn + tp) / total, 6) if total > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def _build_misclassified(experiments: dict) -> pd.DataFrame:
    """
    Amostras com predição alterada entre FakeMarrakesh e IBM real.
    Vazio se nenhuma amostra mudou.
    """
    BK_MARRAKESH = "fake_marrakesh_full_test"
    BK_REAL      = "ibm_real"

    if BK_REAL not in experiments or BK_MARRAKESH not in experiments:
        return pd.DataFrame()

    rec_real = experiments[BK_REAL]
    rec_fake = experiments[BK_MARRAKESH]

    y_test      = rec_real["y_test"]
    y_pred_real = rec_real["y_pred"]
    y_pred_fake = rec_fake["y_pred"]
    scores_real = rec_real["decision_scores"]
    scores_fake = rec_fake["decision_scores"]
    thr         = rec_real.get("threshold_used")

    rows = []
    for i, (y_true, yp_r, yp_f) in enumerate(zip(y_test, y_pred_real, y_pred_fake)):
        if yp_r != yp_f:
            rows.append({
                "sample_idx":    i,
                "y_true":        y_true,
                "pred_fake":     yp_f,
                "pred_real":     yp_r,
                "score_fake":    round(scores_fake[i], 6),
                "score_real":    round(scores_real[i], 6),
                "delta_score":   round(scores_real[i] - scores_fake[i], 6),
                "margin_fake":   round(abs(scores_fake[i]), 6),
                "threshold":     thr,
                "error_type":    "FP" if yp_r == 1 and y_true == 0 else "FN",
            })
    return pd.DataFrame(rows)


def _build_metrics_with_deltas(metrics_df: pd.DataFrame, deltas: dict) -> pd.DataFrame:
    """
    Concatena tabela de métricas com DataFrame de deltas para export único.
    Deltas adicionados como linhas separadas com is_delta=True.
    """
    pair_labels = {
        "real_vs_fake_marrakesh": "IBM real − FakeMarrakesh",
        "real_vs_fake_brisbane":  "IBM real − FakeBrisbane",
        "marrakesh_vs_brisbane":  "FakeMarrakesh − FakeBrisbane",
    }
    metrics_out = metrics_df.copy()
    metrics_out["is_delta"] = False

    delta_rows = []
    for pair_key, d in deltas.items():
        delta_rows.append({
            "Backend":        pair_labels.get(pair_key, pair_key),
            "Acurácia":       round(d.get("accuracy", float("nan")), 6),
            "AUC":            round(d.get("auc",      float("nan")), 6),
            "F1-score":       round(d.get("f1",       float("nan")), 6),
            "Train Acurácia": float("nan"),
            "Train AUC":      float("nan"),
            "is_delta":       True,
        })

    return pd.concat(
        [metrics_out, pd.DataFrame(delta_rows)],
        ignore_index=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Persistência
# ─────────────────────────────────────────────────────────────────────────────

def _save_outputs(
    experiments: dict,
    results: dict,
    lines: list[str],
    output_dir: str,
    ts: str,
) -> None:
    """Salva relatório TXT e todos os CSVs."""

    # Relatório principal
    report_path = os.path.join(output_dir, f"report_etapa3_{ts}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [SALVO] {report_path}")

    # ── CSVs diretos dos resultados ───────────────────────────────────────
    scores_stats_df  = _build_scores_stats(results["scores_df"])
    score_shift_df   = _build_score_shift(experiments)
    confusion_flat   = _build_confusion_flat(results["confusion"])
    misclassified_df = _build_misclassified(experiments)
    metrics_full_df  = _build_metrics_with_deltas(
        results["metrics_df"], results["deltas"]
    )

    csv_map: dict[str, pd.DataFrame | None] = {
        "metrics":       metrics_full_df,
        "scores":        results["scores_df"],
        "scores_stats":  scores_stats_df,
        "score_shift":   score_shift_df,
        "t1t2":          results["t1t2_df"] if not results["t1t2_df"].empty else None,
        "confusion":     confusion_flat,
        "cost":          results["cost_df"],
        "misclassified": misclassified_df if not misclassified_df.empty else None,
    }

    for name, df in csv_map.items():
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            print(f"  [SKIP]  {name} — DataFrame vazio ou None")
            continue
        path = os.path.join(output_dir, f"{name}_{ts}.csv")
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"  [SALVO] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines: list[str] = []

    # ── Cabeçalho ─────────────────────────────────────────────────────────
    lines.append(SEP)
    lines.append("RELATÓRIO ETAPA 3 — HARDWARE REAL vs SIMULADORES")
    lines.append("VQC origB | Wine fold 0 | FakeBrisbane / FakeMarrakesh / IBM Marrakesh")
    lines.append(f"Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(SEP)

    # ── Carregamento ──────────────────────────────────────────────────────
    experiments = load_all(args.json_dir)

    present = [b for b in BACKEND_ORDER if b in experiments]
    lines.append(f"\nBackends carregados: {present}")
    lines.append(f"Total de backends: {len(experiments)}/3")

    # ── Análise completa ──────────────────────────────────────────────────
    results = run_all(experiments)

    # Adiciona o conteúdo do run_all ao buffer de linhas principal
    # (run_all já imprime; aqui capturamos para o relatório)
    lines.extend(results["lines"])

    # ── Persistência ──────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  Salvando outputs em: {args.output_dir}")
    print(SEP)

    _save_outputs(experiments, results, lines, args.output_dir, ts)

    print(f"\n{SEP}")
    print(f"  ✅ Relatório completo salvo em: {args.output_dir}")
    print(SEP)


if __name__ == "__main__":
    main()
