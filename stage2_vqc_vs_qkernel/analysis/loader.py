"""
loader.py — Carregamento dos JSONs da Etapa 2
==============================================
Responsabilidade única: ler os JSONs do disco, validar metadados,
construir o DataFrame combinado com rótulo de algoritmo composto.

DIFERENÇAS EM RELAÇÃO AO LOADER DA ETAPA 1
───────────────────────────────────────────
- Não organiza por máquina: todos os JSONs são do nitro + fake_brisbane
- Não usa build_pairs: unidade de comparação é algoritmo, não encoding
- Adiciona coluna 'algo_label' para distinguir VQC origB de VQC encB
- Trata colunas ausentes em SVM (sem circuit_depth, score_std, etc.)

ESTRUTURA DE SAÍDA
──────────────────
load_results(json_dir) → pd.DataFrame

  DataFrame combinado com todos os folds de todos os algoritmos.
  Colunas garantidas:
    - algo_label:  rótulo composto (VQC_origb, VQC_encb, QKernel, SVM_RBF, SVM_LINEAR)
    - dataset:     iris | wine | breast_cancer
    - fold:        0–4
    - algorithm:   VQC | QKernel | SVM_RBF | SVM_LINEAR
    - encoding:    origb | encb | zzfeaturemap | svm_rbf | svm_linear
    - accuracy, auc, train_accuracy, train_auc, f1
    - gap_acc, gap_auc  (calculados pelo loader)
    - cost_real_joules, cost_quantum_circuit_shots,
      cost_quantum_training, cost_theoretical_volume
    - time_train_sec, time_predict_sec, elapsed_sec
    - n_train_used, n_test_used
    - experiment_id  (se presente no JSON)
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

from config import (
    JSON_GLOB,
    KNOWN_ALGORITHMS,
    KNOWN_ENCODINGS,
    KNOWN_DATASETS,
    TARGET_MACHINE,
    TARGET_NOISE,
    NAT_DEDUP_KEYS,
    ELAPSED_TOL,
    QUANTUM_ONLY_COLS,
    VQC_ONLY_COLS,
)
from utils import (
    add_algo_label,
    add_gaps,
    validate_accuracy_range,
    validate_elapsed,
)


# ─────────────────────────────────────────────────────────────────────────────
# Leitura de um único JSON
# ─────────────────────────────────────────────────────────────────────────────

def _load_single(filepath: str) -> pd.DataFrame:
    """
    Lê um JSON (lista de registros) e retorna DataFrame normalizado.

    Normalizações:
      - encoding, algorithm, dataset, machine → lowercase strip
      - noise_level → float64
      - n_qubits → Int64 (nullable)
      - colunas de custo ausentes → 0 (SVM não tem campos quânticos)
    """
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    # Aceita tanto lista de registros quanto registro único
    if isinstance(data, dict):
        data = [data]

    df = pd.DataFrame(data)

    # ── Normalização de strings ────────────────────────────────────────────
    for col in ("encoding", "algorithm", "dataset", "machine", "prep", "algo_type"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    # ── Normalização numérica ─────────────────────────────────────────────
    if "noise_level" in df.columns:
        df["noise_level"] = pd.to_numeric(df["noise_level"], errors="coerce").round(6)

    if "n_qubits" in df.columns:
        df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce").astype("Int64")

    # ── Colunas de custo ausentes em SVM → 0 ──────────────────────────────
    quantum_cost_cols = [
        "cost_quantum_circuit_shots",
        "cost_quantum_training",
        "cost_theoretical_volume",
    ]
    for col in quantum_cost_cols:
        if col not in df.columns:
            df[col] = 0

    if "cost_real_joules" not in df.columns:
        df["cost_real_joules"] = float("nan")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Validação de metadados
# ─────────────────────────────────────────────────────────────────────────────

def _validate_record(df: pd.DataFrame, filepath: str) -> list[str]:
    """
    Valida metadados de um DataFrame carregado.

    Retorna lista de avisos (vazia se tudo OK).
    Não interrompe o carregamento — apenas documenta problemas.
    """
    warnings = []
    stem = Path(filepath).stem

    if df.empty:
        warnings.append(f"{stem}: DataFrame vazio")
        return warnings

    sample = df.iloc[0]

    machine = str(sample.get("machine", "")).lower()
    if machine not in (TARGET_MACHINE, "classical"):
        warnings.append(
            f"{stem}: machine='{machine}' — esperado '{TARGET_MACHINE}'. "
            f"JSON carregado mas pode contaminar análise."
        )

    noise = str(sample.get("noise_type", "")).lower()
    if noise not in (TARGET_NOISE, "none", ""):
        warnings.append(
            f"{stem}: noise_type='{noise}' — esperado '{TARGET_NOISE}' ou 'none'."
        )

    encoding = str(sample.get("encoding", "")).lower()
    if encoding not in KNOWN_ENCODINGS:
        warnings.append(
            f"{stem}: encoding='{encoding}' não está em KNOWN_ENCODINGS={KNOWN_ENCODINGS}."
        )

    algo = str(sample.get("algorithm", "")).lower().strip()
    known_lower = tuple(a.lower() for a in KNOWN_ALGORITHMS)
    if algo not in known_lower:
        warnings.append(
            f"{stem}: algorithm='{algo}' não está em KNOWN_ALGORITHMS={KNOWN_ALGORITHMS}."
        )

    # Validação estrutural: adapta-se a JSONs com 1 ou N registros
    n_rows = len(df)
    if n_rows == 0:
        warnings.append(f"{stem}: arquivo vazio.")
    elif n_rows == 1: 
        pass # JSON por experimento — estrutura normal

    else:
        n_folds = df["fold"].nunique() if "fold" in df.columns else 0
        n_datasets = df["dataset"].nunique() if "dataset" in df.columns else 0
        if n_folds != 5 or n_datasets != 3:
            warnings.append(
                f"{stem}: {n_folds} folds × {n_datasets} datasets "
                f"— esperado 5×3 (se arquivo multi-fold) ou 1 registro (se por experimento)."  
            ) 

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento principal
# ─────────────────────────────────────────────────────────────────────────────

def load_results(json_dir: str) -> pd.DataFrame:
    """
    Carrega todos os JSONs do diretório e retorna DataFrame combinado.

    Parâmetros
    ----------
    json_dir : str
        Diretório contendo os arquivos results_*.json da etapa 2.

    Retorna
    -------
    pd.DataFrame
        DataFrame com todos os registros, colunas normalizadas,
        'algo_label' e 'gap_acc'/'gap_auc' calculados.

    Interrompe execução se nenhum arquivo for encontrado.
    """
    pattern = os.path.join(json_dir, JSON_GLOB)
    files   = sorted(glob.glob(pattern))

    if not files:
        sys.exit(f"[ERRO] Nenhum arquivo encontrado: {pattern}")

    print(f"\n{'='*60}")
    print(f"  LOADER ETAPA 2 — {len(files)} arquivo(s) em {json_dir}")
    print(f"{'='*60}")

    dfs = []
    for fpath in files:
        df = _load_single(fpath)

        warnings = _validate_record(df, fpath)
        for w in warnings:
            print(f"  [AVISO] {w}")

        algo    = df["algorithm"].iloc[0] if "algorithm" in df.columns else "?"
        enc     = df["encoding"].iloc[0]  if "encoding"  in df.columns else "?"
        n_rows  = len(df)
        print(f"  ✓ {Path(fpath).name}")
        print(f"    → algorithm={algo} | encoding={enc} | {n_rows} registros")

        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    # ── Deduplicação ──────────────────────────────────────────────────────
    if "experiment_id" in combined.columns:
        before = len(combined)
        combined = combined.drop_duplicates(subset=["experiment_id"])
        removed = before - len(combined)
        if removed > 0:
            print(f"\n  [INFO] {removed} duplicatas removidas via experiment_id.")
    else:
        available = [k for k in NAT_DEDUP_KEYS if k in combined.columns]
        if available:
            before = len(combined)
            combined = combined.drop_duplicates(subset=available)
            removed = before - len(combined)
            if removed > 0:
                print(f"\n  [INFO] {removed} duplicatas removidas via {available}.")

    # ── Enriquecimento ────────────────────────────────────────────────────
    combined = add_algo_label(combined)
    combined = add_gaps(combined)

    # ── Validações finais ─────────────────────────────────────────────────
    validate_accuracy_range(combined)
    validate_elapsed(combined, tol=ELAPSED_TOL)

    # ── Resumo ────────────────────────────────────────────────────────────
    print(f"\n  Total de registros carregados: {len(combined)}")
    if "algo_label" in combined.columns:
        counts = combined.groupby(["algo_label", "dataset"]).size().unstack(fill_value=0)
        print(f"\n  Registros por algoritmo × dataset:")
        print(counts.to_string())

    print(f"{'='*60}\n")

    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de filtragem
# ─────────────────────────────────────────────────────────────────────────────

def filter_algo(df: pd.DataFrame, algo_label: str) -> pd.DataFrame:
    """Filtra DataFrame para um único algo_label."""
    return df[df["algo_label"] == algo_label].copy()


def filter_dataset(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Filtra DataFrame para um único dataset."""
    return df[df["dataset"] == dataset].copy()

QUANTUM_ALGOS  = {"vqc", "qkernel"}
CLASSICAL_ALGOS = {"svm_rbf", "svm_linear"}

def get_quantum(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna registros quânticos. Usa algo_type se presente,
    senão infere pelo campo algorithm."""
    if "algo_type" in df.columns and df["algo_type"].notna().any():
        mask = df["algo_type"] == "quantum"
    else:
        mask = df["algorithm"].str.lower().isin(QUANTUM_ALGOS)
    result = df[mask].copy()
    if result.empty:
        print("  [AVISO] get_quantum(): nenhum registro quântico encontrado.")
    return result

def get_classical(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna registros clássicos. Usa algo_type se presente,
    senão infere pelo campo algorithm."""
    if "algo_type" in df.columns and df["algo_type"].notna().any():
        mask = df["algo_type"] == "classical"
    else:
        mask = df["algorithm"].str.lower().isin(CLASSICAL_ALGOS)
    result = df[mask].copy()
    if result.empty:
        print("  [AVISO] get_classical(): nenhum registro clássico encontrado.")
    return result
