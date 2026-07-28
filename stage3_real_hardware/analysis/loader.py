"""
loader.py — Carregamento dos JSONs da Etapa 3
"""
from __future__ import annotations
import glob, json, os, sys
from pathlib import Path
from typing import Any
import pandas as pd

from config import (
    JSON_GLOB_ALL, KNOWN_BACKENDS, BACKEND_LABELS, BACKEND_ORDER,
    QUANTUM_COST_COLS_OPTIONAL, NAT_DEDUP_KEYS, ELAPSED_TOL,
    TARGET_DATASET, TARGET_FOLD, TARGET_ENCODING, TARGET_ALGORITHM,
    SCORE_FIELD_FAKE, SCORE_FIELD_REAL, BASELINE_SUBDICT,
    SCORE_FIELD_FAKE_IN_REAL, SEP,
)


def _is_real_json(record: dict) -> bool:
    return str(record.get("noise_type", "")).lower() == "ibm_real"


def _extract_t1t2(record: dict) -> dict[str, dict] | None:
    t1t2_raw = record.get("backend_info", {}).get("T1_T2_us", None)
    if t1t2_raw is None:
        return None
    return {q: {"T1_us": float(v["T1_us"]), "T2_us": float(v["T2_us"])}
            for q, v in t1t2_raw.items()}


def _build_rich_fake(record: dict) -> dict[str, Any]:
    return {
        "record":          record,
        "decision_scores": record.get(SCORE_FIELD_FAKE, []),
        "y_test":          record.get("y_test", []),
        "y_pred":          record.get("y_pred", []),
        "cost_history":    record.get("cost_history", None),
        "weights_trained": record.get("weights_trained", None),
        "t1t2":            _extract_t1t2(record),
    }


def _build_rich_real(record: dict) -> dict[str, Any]:
    baseline = record.get(BASELINE_SUBDICT, {})
    return {
        "record":                   record,
        "decision_scores":          record.get(SCORE_FIELD_REAL, []),
        "decision_scores_fake_ref": baseline.get(SCORE_FIELD_FAKE_IN_REAL, []),
        "y_test":                   record.get("y_test", baseline.get("y_test", [])),
        "y_pred_real":              record.get("y_pred_real", []),
        "y_pred_fake_ref":          baseline.get("y_pred_fake", []),
        "t1t2":                     None,
    }


def _build_flat_row(record: dict) -> dict[str, Any]:
    is_real = _is_real_json(record)
    noise   = str(record.get("noise_type", "")).lower().strip()
    if is_real:
        accuracy = record.get("accuracy_real", float("nan"))
        auc      = record.get("auc_real",      float("nan"))
        f1       = record.get("f1_real",       float("nan"))
    else:
        accuracy = record.get("accuracy", float("nan"))
        auc      = record.get("auc",      float("nan"))
        f1       = record.get("f1",       float("nan"))

    return {
        "backend_key":   noise,
        "backend_label": BACKEND_LABELS.get(noise, noise),
        "is_real":       is_real,
        "experiment_id": record.get("experiment_id"),
        "timestamp":     record.get("timestamp"),
        "machine":       str(record.get("machine", "")).lower().strip(),
        "noise_type":    noise,
        "dataset":       str(record.get("dataset", "")).lower().strip(),
        "fold":          int(record.get("fold", 0)),
        "encoding":      str(record.get("encoding", "")).lower().strip(),
        "algorithm":     str(record.get("algorithm", "")).lower().strip(),
        "n_qubits":      record.get("n_qubits"),
        "n_layers":      record.get("n_layers"),
        "shots":         record.get("shots"),
        "circuit_depth": record.get("circuit_depth"),
        "n_params":      record.get("n_params"),
        "accuracy": accuracy, "auc": auc, "f1": f1,
        "train_accuracy":  record.get("train_accuracy",  float("nan")),
        "train_auc":       record.get("train_auc",       float("nan")),
        "train_loss_best": record.get("train_loss_best", float("nan")),
        "delta_accuracy":  record.get("delta_accuracy",  float("nan")),
        "delta_auc":       record.get("delta_auc",       float("nan")),
        "score_std_test":  record.get("score_std_test",  float("nan")),
        "cost_real_joules":           record.get("cost_real_joules",           float("nan")),
        "cost_quantum_circuit_shots": record.get("cost_quantum_circuit_shots", 0),
        "cost_quantum_training":      record.get("cost_quantum_training",      0),
        "cost_theoretical_volume":    record.get("cost_theoretical_volume",    0),
        "cost_note":                  record.get("cost_note", None),
        "time_train_sec":   record.get("time_train_sec",   float("nan")),
        "time_predict_sec": record.get("time_predict_sec", float("nan")),
        "elapsed_sec":      record.get("elapsed_sec",      float("nan")),
        "accuracy_fake_ref": record.get(BASELINE_SUBDICT, {}).get("accuracy", float("nan")) if is_real else float("nan"),
        "auc_fake_ref":      record.get(BASELINE_SUBDICT, {}).get("auc",      float("nan")) if is_real else float("nan"),
    }


def _validate_record(record: dict, filepath: str) -> list[str]:
    warnings = []
    stem  = Path(filepath).stem
    noise = str(record.get("noise_type", "")).lower()
    if noise not in KNOWN_BACKENDS:
        warnings.append(f"{stem}: noise_type='{noise}' não está em KNOWN_BACKENDS.")
    if str(record.get("dataset", "")).lower() != TARGET_DATASET:
        warnings.append(f"{stem}: dataset='{record.get('dataset')}' — esperado '{TARGET_DATASET}'.")
    if record.get("fold") != TARGET_FOLD:
        warnings.append(f"{stem}: fold={record.get('fold')} — esperado {TARGET_FOLD}.")
    if str(record.get("encoding", "")).lower() != TARGET_ENCODING:
        warnings.append(f"{stem}: encoding='{record.get('encoding')}' — esperado '{TARGET_ENCODING}'.")
    if str(record.get("algorithm", "")).lower() != TARGET_ALGORITHM.lower():
        warnings.append(f"{stem}: algorithm='{record.get('algorithm')}' — esperado '{TARGET_ALGORITHM}'.")
    if not _is_real_json(record):
        elapsed  = record.get("elapsed_sec", 0) or 0
        t_train  = record.get("time_train_sec", 0) or 0
        t_pred   = record.get("time_predict_sec", 0) or 0
        expected = t_train + t_pred
        if elapsed > 0 and abs(elapsed - expected) > ELAPSED_TOL:
            warnings.append(f"{stem}: elapsed_sec={elapsed:.1f}s vs train+predict={expected:.1f}s.")
    if _is_real_json(record):
        for req in ("accuracy_real", "auc_real", "decision_scores_real", BASELINE_SUBDICT):
            if req not in record:
                warnings.append(f"{stem}: campo obrigatório '{req}' ausente no JSON real.")
    return warnings


def load_results(json_dir: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    pattern = os.path.join(json_dir, JSON_GLOB_ALL)
    files   = sorted(f for f in glob.glob(pattern) if f.endswith(".json"))
    if not files:
        sys.exit(f"[ERRO] Nenhum JSON encontrado em: {json_dir}")

    print(f"\n{SEP}")
    print(f"  LOADER ETAPA 3 — {len(files)} arquivo(s) em {json_dir}")
    print(SEP)

    rows, rich_dict = [], {}
    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            data = data[0]

        warnings = _validate_record(data, fpath)
        for w in warnings:
            print(f"  [AVISO] {w}")

        noise      = str(data.get("noise_type", "")).lower().strip()
        is_real    = _is_real_json(data)
        backend_lbl = BACKEND_LABELS.get(noise, noise)
        kind_str   = "REAL" if is_real else "sim."
        acc_key    = "accuracy_real" if is_real else "accuracy"

        print(f"  ✓ {Path(fpath).name}")
        print(f"    → backend={backend_lbl} ({kind_str}) | "
              f"acc={data.get(acc_key, '?')} | "
              f"auc={data.get('auc_real' if is_real else 'auc', '?')}")

        rows.append(_build_flat_row(data))
        rich_dict[noise] = _build_rich_real(data) if is_real else _build_rich_fake(data)

    df = pd.DataFrame(rows)

    # Deduplicação por backend_key (noise_type) — evita problema com
    # experiment_id='test_fold0' duplicado nos dois JSONs fake
    before = len(df)
    df = df.drop_duplicates(subset=["backend_key"])
    removed = before - len(df)
    if removed > 0:
        print(f"\n  [INFO] {removed} duplicata(s) removida(s) via backend_key.")

    order_map  = {b: i for i, b in enumerate(BACKEND_ORDER)}
    df["_ord"] = df["backend_key"].map(order_map).fillna(99)
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    df["fold"]    = df["fold"].astype(int)
    df["is_real"] = df["is_real"].astype(bool)
    for col in ("n_qubits","n_layers","shots","circuit_depth","n_params"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    print(f"\n  Total de registros carregados: {len(df)}")
    print(f"\n  {'Backend':<30} {'Acc':>6} {'AUC':>6} {'F1':>6} {'Real?':>6}")
    print(f"  {'-'*55}")
    for _, row in df.iterrows():
        print(f"  {row['backend_label']:<30} "
              f"{row['accuracy']:>6.4f} {row['auc']:>6.4f} {row['f1']:>6.4f} "
              f"{'REAL' if row['is_real'] else 'sim':>6}")

    real_rows = df[df["is_real"]]
    if not real_rows.empty:
        note = real_rows.iloc[0].get("cost_note", "")
        if note:
            print(f"\n  [NOTA CUSTO] {note}")

    print(f"\n{SEP}\n")
    return df, rich_dict


def load_all(json_dir: str) -> dict[str, Any]:
    df_flat, rich_dict = load_results(json_dir)
    experiments: dict[str, Any] = {}

    for noise, entry in rich_dict.items():
        raw     = entry["record"]
        is_real = _is_real_json(raw)
        baseline = raw.get(BASELINE_SUBDICT, {}) if is_real else {}

        if is_real:
            accuracy = raw.get("accuracy_real", float("nan"))
            auc      = raw.get("auc_real",      float("nan"))
            f1       = raw.get("f1_real",       float("nan"))
        else:
            accuracy = raw.get("accuracy", float("nan"))
            auc      = raw.get("auc",      float("nan"))
            f1       = raw.get("f1",       float("nan"))

        y_pred = entry.get("y_pred_real") or entry.get("y_pred", [])

        experiments[noise] = {
            "backend_key":   noise,
            "backend_label": BACKEND_LABELS.get(noise, noise),
            "is_real":       is_real,
            "experiment_id": raw.get("experiment_id"),
            "timestamp":     raw.get("timestamp"),
            "machine":       str(raw.get("machine", "")).lower().strip(),
            "accuracy": accuracy, "auc": auc, "f1": f1,
            "decision_scores":          entry["decision_scores"],
            "y_test":                   entry["y_test"],
            "y_pred":                   y_pred,
            "backend_info_t1t2":        entry.get("t1t2", None),
            "accuracy_fake_ref":        baseline.get("accuracy",      float("nan")) if is_real else float("nan"),
            "auc_fake_ref":             baseline.get("auc",           float("nan")) if is_real else float("nan"),
            "delta_accuracy":           raw.get("delta_accuracy",     float("nan")),
            "delta_auc":                raw.get("delta_auc",          float("nan")),
            "decision_scores_fake_ref": entry.get("decision_scores_fake_ref", []),
            "y_pred_fake_ref":          entry.get("y_pred_fake_ref",  []),
            "train_accuracy":  raw.get("train_accuracy")  if not is_real else None,
            "train_auc":       raw.get("train_auc")       if not is_real else None,
            "train_loss_best": raw.get("train_loss_best") if not is_real else None,
            "time_train_sec":  raw.get("time_train_sec")  if not is_real else None,
            "cost_history":    entry.get("cost_history"),
            "weights_trained": entry.get("weights_trained"),
            "score_std_test":  raw.get("score_std_test")  if not is_real else None,
            "cost_real_joules":           raw.get("cost_real_joules",           float("nan")),
            "cost_quantum_circuit_shots": raw.get("cost_quantum_circuit_shots", 0),
            "cost_quantum_training":      raw.get("cost_quantum_training",      0),
            "cost_theoretical_volume":    raw.get("cost_theoretical_volume",    0),
            "ibm_cost_is_host_only":      bool(raw.get("cost_note", "")),
            "cost_note":                  raw.get("cost_note", ""),
            "time_predict_sec": raw.get("time_predict_sec", float("nan")),
            "elapsed_sec":      raw.get("elapsed_sec",      float("nan")),
            "threshold_used":   raw.get("threshold_used"),
            "circuit_depth":    raw.get("circuit_depth"),
            "n_params":         raw.get("n_params"),
            "n_qubits":         raw.get("n_qubits"),
            "n_layers":         raw.get("n_layers"),
            "shots":            raw.get("shots"),
        }

    return experiments
