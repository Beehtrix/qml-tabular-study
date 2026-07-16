"""
loader.py — Carregamento e organização dos JSONs por máquina
=============================================================
Responsabilidade única: ler os JSONs do disco, validar metadados,
organizar por máquina e construir o DataFrame combinado.

ESTRUTURA DE SAÍDA
──────────────────
load_jsons() retorna dois objetos:

  frames: dict[str, pd.DataFrame]
    Chave  → string identificadora única do experimento
             formato: "<machine>_<encoding>_<prep>_<n_qubits>q"
             ex: "mac_origa_minmax_4q"
    Valor  → DataFrame com todos os registros daquele JSON

  by_machine: dict[str, dict[str, pd.DataFrame]]
    Chave  → nome da máquina (ex: "mac", "nitro")
    Valor  → sub-dict com as mesmas chaves/valores de `frames`,
             mas filtrado para esta máquina

  Todas as análises de encoding e prep devem iterar sobre `by_machine`
  — não sobre `frames` diretamente — para garantir que comparações
  entre JSONs de máquinas diferentes sejam bloqueadas em tempo de
  construção de pares (build_pairs/).

INVARIANTE DE MÁQUINA
─────────────────────
Comparar encodings ou preps de máquinas distintas é metodologicamente
inválido: hardware, backend quântico, topologia de conectividade e
calibração diferem. O loader agrupa por máquina para que
encoding_prep.py e pairs/ nunca recebam JSONs de máquinas diferentes
no mesmo grupo de comparação.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from config import (
    JSON_GLOB,
    KNOWN_ENCODINGS,
    KNOWN_PREPS,
    MACHINE_CONFIGS,
    NAT_DEDUP_KEYS,
    ELAPSED_TOL,
    QUANTUM_ONLY_COLS,
)
from descriptives import _single_meta

from utils import (
    normalize_noise_col,
    parse_encoding_from_key,
    parse_prep_from_key,
    validate_accuracy_range,
)

# ─────────────────────────────────────────────────────────────────────────────
# Identificação de chave única por JSON
# ─────────────────────────────────────────────────────────────────────────────

def detect_key(filepath: str) -> str:
    """
    Gera a chave identificadora de um JSON a partir de seus metadados.

    Formato: "<machine>_<encoding>_<prep>_<n_qubits>q"
    Ex: "mac_origa_minmax_2q", "nitro_encb_qu_prep_4q"

    Estratégia de leitura:
      1. Busca o primeiro registro com algo_type=="quantum" para garantir
         que os metadados do circuito (encoding, prep, n_qubits) sejam
         extraídos de um registro VQC, não de um clássico co-registrado.
      2. Fallback para o primeiro registro do JSON se não houver quântico.

    Avisos emitidos:
      - encoding ou prep fora de KNOWN_ENCODINGS / KNOWN_PREPS
      - n_qubits ausente ou não numérico
      - machine ausente

    Retorna o stem do arquivo como fallback de último recurso.
    """
    try:
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)

        if not data:
            raise ValueError("JSON vazio")

        # Prefere registro quântico para extrair metadados do circuito.
        sample = next(
            (r for r in data if str(r.get("algo_type", "")).lower() == "quantum"),
            data[0],
        )

        machine  = str(sample.get("machine",  "unknown")).lower().strip()
        encoding = str(sample.get("encoding", "unknown")).lower().strip()
        prep     = str(sample.get("prep",     "unknown")).lower().strip()
        n_qubits = sample.get("n_qubits", "?")

        # Validações com aviso explícito.
        warnings: list[str] = []
        if encoding not in KNOWN_ENCODINGS:
            warnings.append(f"encoding='{encoding}' não está em {KNOWN_ENCODINGS}")
        if prep not in KNOWN_PREPS:
            warnings.append(f"prep='{prep}' não está em {KNOWN_PREPS}")
        if machine == "unknown":
            warnings.append("campo 'machine' ausente")
        try:
            int(n_qubits)
        except (ValueError, TypeError):
            warnings.append(f"n_qubits='{n_qubits}' não é inteiro")

        if warnings:
            stem = Path(filepath).stem
            for w in warnings:
                print(
                    f"  [AVISO] detect_key('{stem}'): {w}. "
                    f"Este JSON será excluído de comparações CVU."
                )

        return f"{machine}_{encoding}_{prep}_{n_qubits}q"

    except Exception as e:
        stem = Path(filepath).stem
        print(f"  [AVISO] detect_key fallback para '{stem}': {e}")
        return stem


# ─────────────────────────────────────────────────────────────────────────────
# Leitura e validação de um único JSON
# ─────────────────────────────────────────────────────────────────────────────

def _load_single_json(filepath: str) -> pd.DataFrame:
    """
    Lê um JSON e retorna DataFrame com colunas normalizadas.

    Normalizações aplicadas:
      - encoding → lowercase
      - noise_level → float64 arredondado em 6 casas (evita int vs float no merge)
      - n_qubits → int quando possível

    Não valida conteúdo de accuracy ou tempos — isso é feito em
    build_combined_df após a concatenação.
    """
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    
    # Normalização de encoding/prep
    if "encoding" in df.columns:
        df["encoding"] = (
            df["encoding"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

    if "prep" in df.columns:
        df["prep"] = (
            df["prep"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

    if "noise_level" in df.columns:
        df = normalize_noise_col(df)

    if "n_qubits" in df.columns:
        df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce").astype("Int64")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento de todos os JSONs
# ─────────────────────────────────────────────────────────────────────────────

def load_jsons(
    json_dir: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, pd.DataFrame]]]:
    """
    Carrega todos os JSONs do diretório e organiza por máquina.

    Retorna
    -------
    frames : dict[str, pd.DataFrame]
        Todos os experimentos, indexados por chave única.
        Ex: {"mac_origa_minmax_2q": df1, "nitro_encb_qu_prep_4q": df2, ...}

    by_machine : dict[str, dict[str, pd.DataFrame]]
        Experimentos agrupados por máquina.
        Ex: {"mac": {"mac_origa_minmax_2q": df1, ...},
             "nitro": {"nitro_encb_qu_prep_4q": df2, ...}}

    Comportamento em caso de chave duplicada:
        Adiciona sufixo numérico (_2, _3, ...) e emite aviso.
        Chaves duplicadas indicam JSONs redundantes — verifique o pipeline.

    Comportamento em caso de config inválida:
        JSON é carregado normalmente, mas recebe aviso de que ficará
        fora de comparações CVU (build_pairs/ valida encoding/prep).
    """
    pattern = os.path.join(json_dir, JSON_GLOB)
    files   = sorted(glob.glob(pattern))

    if not files:
        sys.exit(f"[ERRO] Nenhum arquivo encontrado: {pattern}")

    frames:     dict[str, pd.DataFrame]              = {}
    by_machine: dict[str, dict[str, pd.DataFrame]]   = defaultdict(dict)

    for fpath in files:
        key = detect_key(fpath)

        # Resolve colisão de chaves.
        if key in frames:
            suffix  = 2
            new_key = f"{key}_{suffix}"
            while new_key in frames:
                suffix  += 1
                new_key  = f"{key}_{suffix}"
            print(
                f"  [AVISO] Chave '{key}' duplicada — '{Path(fpath).name}' "
                f"renomeado para '{new_key}'. Verifique se são experimentos distintos."
            )
            key = new_key

        df = _load_single_json(fpath)

        machine = (
            str(df["machine"].iloc[0]).strip().lower()
            if "machine" in df.columns and not df.empty
            else "Unknown"
        )       

        # Valida se (encoding, prep) desta chave é uma config conhecida.
        enc  = parse_encoding_from_key(key, df)
        prep = parse_prep_from_key(key, df)

        machine_norm = (
            str(machine).lower().strip()
            if machine is not None
            else "unknown"
        )

        valid_configs = MACHINE_CONFIGS.get(machine_norm, [])

        if (enc, prep) not in valid_configs:
            print(
                f"  [AVISO] '{key}': config ({enc}, {prep}) não está em "
                f"MACHINE_CONFIGS. JSON carregado, mas excluído de pares CVU."
            )

        frames[key] = df

        # Extrai nome da máquina (primeiro segmento da chave).
        by_machine[machine][key] = df

        # Log de carregamento.
        n_rows   = len(df)
        n_qubits = _single_meta(df, "n_qubits")
        
        config_desc = (
            "config valida"
            if (enc, prep) in valid_configs
            else "config não catalogada"
        )
        print(f"  ✓ {Path(fpath).name}")
        print(f"    → chave='{key}' | {n_rows} linhas | machine={machine} | "
              f"n_qubits={n_qubits} | {config_desc}")

    print(f"\n  Máquinas detectadas: {sorted(by_machine.keys())}")
    for mach, mframes in sorted(by_machine.items()):
        print(f"    {mach}: {len(mframes)} JSONs → {sorted(mframes.keys())}")

    return frames, dict(by_machine)


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame combinado
# ─────────────────────────────────────────────────────────────────────────────

def build_combined_df(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Concatena DataFrames de múltiplos JSONs em um único DataFrame.

    Deve ser chamado por máquina (passando by_machine[mach]) para evitar
    misturar registros de máquinas distintas. Chamadas com `frames` global
    são permitidas apenas para análises que explicitamente documentam
    que comparam entre máquinas.

    Etapas:
      1. Concatenação com tag exp_key por JSON de origem.
      2. Deduplicação via experiment_id (primário) ou NAT_DEDUP_KEYS (fallback).
      3. Validação de accuracy em [0, 1].
      4. Validação de elapsed_sec vs soma das métricas parciais.

    Notas sobre deduplicação:
      - experiment_id é a chave canônica — use se o pipeline gerar.
      - NAT_DEDUP_KEYS omite 'seed': seeds independentes por design.
        Incluir seed impediria deduplicação de registros que diferem
        apenas em seed mas representam o mesmo experimento (CRÍTICO-B5).
    """
    dfs = []
    for key, df in frames.items():
        d = df.copy()
        d["exp_key"] = key
        dfs.append(d)

    combined = pd.concat(dfs, ignore_index=True)

    # ── Deduplicação ──────────────────────────────────────────────────────────
    if "experiment_id" in combined.columns:
        n_total  = len(combined)
        n_unique = combined["experiment_id"].nunique()
        if n_unique < n_total:
            print(
                f"  [AVISO] {n_total - n_unique} experiment_ids duplicados "
                f"({n_total} → {n_unique}). Verifique o pipeline."
            )
        before   = len(combined)
        combined = combined.drop_duplicates(subset=["experiment_id"])
        removed  = before - len(combined)
        if removed > 0:
            print(f"  [INFO] {removed} linhas removidas via experiment_id.")

    else:
        available = [k for k in NAT_DEDUP_KEYS if k in combined.columns]
        if available:
            before   = len(combined)
            combined = combined.drop_duplicates(subset=available)
            removed  = before - len(combined)
            if removed > 0:
                print(
                    f"  [INFO] {removed} duplicatas removidas via "
                    f"{available}."
                )

    # ── Validações de qualidade ───────────────────────────────────────────────
    validate_accuracy_range(combined)
    _validate_elapsed(combined)

    return combined


def _validate_elapsed(combined: pd.DataFrame) -> None:
    """
    Emite aviso se elapsed_sec divergir da soma das métricas parciais.

    Diferença > ELAPSED_TOL indica overhead externo (ex: retry de circuito,
    alocação de memória) não capturado pelas métricas individuais.
    Não remove registros — apenas documenta para o relatório.
    """
    partial_cols = ["time_preprocess_sec", "time_train_sec", "time_predict_sec"]
    if "elapsed_sec" not in combined.columns:
        return
    if not all(c in combined.columns for c in partial_cols):
        return

    time_sum = (
        combined[partial_cols]
        .apply(pd.to_numeric, errors="coerce")
        .sum(axis=1)
    )
    elapsed  = pd.to_numeric(combined["elapsed_sec"], errors="coerce")
    bad_mask = (elapsed - time_sum).abs() > ELAPSED_TOL
    n_bad    = int(bad_mask.sum())

    if n_bad > 0:
        print(
            f"  [AVISO] {n_bad} registros com "
            f"|elapsed - (preprocess+train+predict)| > {ELAPSED_TOL}s. "
            f"elapsed pode incluir overhead não instrumentado."
        )
