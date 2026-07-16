"""
build_pairs/pairs.py — Geração de pares de comparação (princípio CVU)
======================================================================
Responsabilidade única: dado o sub-dict de frames de UMA máquina,
produzir as listas de pares metodologicamente válidos para:

  - Comparação de ENCODING  (prep fixo,     encoding varia)
  - Comparação de PREP      (encoding fixo, prep varia)

PRINCÍPIO CVU (Controle de Variável Única)
──────────────────────────────────────────
Cada comparação deve variar exatamente UMA variável independente.
Variáveis independentes neste experimento: encoding e prep.
 
  Pares de encoding válidos (prep fixo):
    minmax:  origa↔origb, origa↔enca, origa↔encb,
             origb↔enca,  origb↔encb, enca↔encb
    qu_prep: origa↔origb, origa↔enca, origa↔encb,
             origb↔enca,  origb↔encb, enca↔encb
    Total esperado por máquina: 12 pares
 
  Pares de prep válidos (encoding fixo):
    origa: minmax↔qu_prep
    origb: minmax↔qu_prep
    enca:  minmax↔qu_prep
    encb:  minmax↔qu_prep
    Total esperado por máquina: 4 pares

INVARIANTE DE ENTRADA
─────────────────────
Todas as funções aqui recebem frames de UMA única máquina
(by_machine[mach]). Nunca frames global — isso é responsabilidade
do chamador (main.py / encoding_prep.py).

Misturar frames de máquinas distintas é bloqueado em main.py,
não aqui. Este módulo confia que o contrato foi respeitado.

PARES INVÁLIDOS
───────────────
Dois casos violam CVU e são documentados mas nunca executados:
  1. encoding E prep idênticos  → mesmo experimento, não há variável
  2. encoding E prep diferentes → confunde duas variáveis simultaneamente

log_invalid_pairs() registra esses casos para auditoria no relatório.
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from config import SEP, SEP2, KNOWN_ENCODINGS, KNOWN_PREPS
from utils import (
    _emit,
    parse_encoding_from_key,
    parse_prep_from_key,
)

# ─────────────────────────────────────────────────────────────────────────────
# Pares de ENCODING (prep fixo, encoding varia)
# ─────────────────────────────────────────────────────────────────────────────

def build_encoding_pairs(
    frames: dict[str, pd.DataFrame],
) -> list[tuple[str, str]]:
    """
    Gera pares de comparação de ENCODING dentro de uma máquina.

    Regra CVU: prep_a == prep_b  E  enc_a != enc_b.

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
        Nunca passar frames global.

    Retorna
    -------
    Lista de tuplas (key_a, key_b) ordenadas lexicograficamente.
    Lista vazia se não houver pares válidos (ex: apenas 1 prep disponível).
 
    Exemplos de pares esperados com 8 JSONs completos por máquina
    (C(4,2)=6 combinações de encoding × 2 preps = 12 pares total):
      ("mac_enca_minmax_2q",  "mac_enca_qu_prep_2q")
      ("mac_encb_minmax_2q",  "mac_encb_qu_prep_2q")
      ("mac_origa_minmax_2q", "mac_origa_qu_prep_2q")
      ("mac_origb_minmax_2q", "mac_origb_qu_prep_2q")
    """

    keys  = sorted(frames.keys())
    pairs = []

    for a, b in combinations(keys, 2):
        enc_a  = parse_encoding_from_key(a, frames[a])
        enc_b  = parse_encoding_from_key(b, frames[b])
        prep_a = parse_prep_from_key(a, frames[a])
        prep_b = parse_prep_from_key(b, frames[b])

        # CVU: prep idêntico, encoding diferente.
        if enc_a != enc_b and prep_a == prep_b:
            pairs.append((a, b))

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Pares de PREP (encoding fixo, prep varia)
# ─────────────────────────────────────────────────────────────────────────────

def build_prep_pairs(
    frames: dict[str, pd.DataFrame],
) -> list[tuple[str, str]]:
    """
    Gera pares de comparação de PRÉ-PROCESSAMENTO dentro de uma máquina.

    Regra CVU: enc_a == enc_b  E  prep_a != prep_b.

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina (by_machine[mach]).
        Nunca passar frames global.

    Retorna
    -------
    Lista de tuplas (key_a, key_b) ordenadas lexicograficamente.
    Lista vazia se não houver pares válidos (ex: apenas 1 prep disponível).

    Exemplos de pares esperados com 8 JSONs completos por máquina:
      ("mac_enca_minmax_2q",    "mac_enca_qu_prep_2q")
      ("mac_encb_minmax_2q",    "mac_encb_qu_prep_2q")
      ("mac_origa_minmax_2q",   "mac_origa_qu_prep_2q")
      ("mac_origb_minmax_2q",   "mac_origb_qu_prep_2q")

    """
    keys  = sorted(frames.keys())
    pairs = []

    for a, b in combinations(keys, 2):
        enc_a  = parse_encoding_from_key(a, frames[a])
        enc_b  = parse_encoding_from_key(b, frames[b])
        prep_a = parse_prep_from_key(a, frames[a])
        prep_b = parse_prep_from_key(b, frames[b])

        # CVU: encoding idêntico, prep diferente.
        if enc_a == enc_b and prep_a != prep_b:
            pairs.append((a, b))

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Auditoria de pares inválidos
# ─────────────────────────────────────────────────────────────────────────────

def log_invalid_pairs(
    frames: dict[str, pd.DataFrame],
    lines: list[str],
) -> None:
    """
    Registra pares inválidos (violam CVU) no relatório para auditoria.

    Casos inválidos documentados mas NUNCA executados na análise:
      - encoding E prep idênticos  → mesmo experimento
      - encoding E prep diferentes → confunde duas variáveis (viola CVU)

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina.
    lines : list[str]
        Buffer do relatório (acumulado por _emit).
    """
    keys    = sorted(frames.keys())
    invalid = []

    for a, b in combinations(keys, 2):
        enc_a  = parse_encoding_from_key(a, frames[a])
        enc_b  = parse_encoding_from_key(b, frames[b])
        prep_a = parse_prep_from_key(a, frames[a])
        prep_b = parse_prep_from_key(b, frames[b])

        if enc_a == enc_b and prep_a == prep_b:
            reason = "encoding E prep idênticos (mesmo experimento)"
        elif enc_a != enc_b and prep_a != prep_b:
            reason = "encoding E prep diferem simultaneamente — viola CVU"
        else:
            continue  # par válido — já capturado pelas funções acima

        invalid.append((a, b, reason))

    if invalid:
        _emit(lines, f"\n  {SEP2}")
        _emit(lines, "  PARES INVÁLIDOS EXCLUÍDOS (violam CVU)")
        _emit(lines, f"  {SEP2}")
        for a, b, reason in invalid:
            _emit(lines, f"  ✗ {a} vs {b}")
            _emit(lines, f"    Motivo: {reason}")


# ─────────────────────────────────────────────────────────────────────────────
# Log do plano de comparações
# ─────────────────────────────────────────────────────────────────────────────

def log_comparison_plan(
    frames: dict[str, pd.DataFrame],
    machine: str,
    lines: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Registra o plano completo de comparações CVU no relatório e retorna
    os pares de encoding e prep para uso pelas seções de análise.

    Fluxo esperado em main.py:
        encoding_pairs, prep_pairs = log_comparison_plan(
            by_machine[mach], mach, lines
        )

    Parâmetros
    ----------
    frames : dict[str, pd.DataFrame]
        Sub-dict de UMA máquina.
    machine : str
        Nome da máquina (ex: "mac"), usado apenas para o log.
    lines : list[str]
        Buffer do relatório.

    Retorna
    -------
    encoding_pairs : list[tuple[str, str]]
    prep_pairs     : list[tuple[str, str]]
    """

    encoding_pairs = build_encoding_pairs(frames)
    prep_pairs     = build_prep_pairs(frames)

    _emit(lines, f"\n{SEP}")
    _emit(lines, f"  PLANO DE COMPARAÇÕES — MÁQUINA: {machine.upper()}")
    _emit(lines, f"  Princípio CVU: cada comparação varia UMA variável independente.")
    _emit(lines, SEP)

    _emit(lines, f"\n  Pares de ENCODING ({len(encoding_pairs)}) — prep fixo:")
    if encoding_pairs:
        for a, b in encoding_pairs:
            prep = parse_prep_from_key(a, frames[a])
            enc_a = parse_encoding_from_key(a, frames[a])
            enc_b = parse_encoding_from_key(b, frames[b])
            _emit(lines, f"  ✓ {a} vs {b}  [{enc_a} ↔ {enc_b} | prep={prep}]")
    else:
        _emit(lines, "  (nenhum par encontrado — verifique se há ≥2 encodings por prep)")

    _emit(lines, f"\n  Pares de PRÉ-PROCESSAMENTO ({len(prep_pairs)}) — encoding fixo:")
    if prep_pairs:
        for a, b in prep_pairs:
            enc  = parse_encoding_from_key(a, frames[a])
            prep_a = parse_prep_from_key(a, frames[a])
            prep_b = parse_prep_from_key(b, frames[b])
            _emit(lines, f"  ✓ {a} vs {b}  [{prep_a} ↔ {prep_b} | encoding={enc}]")
    else:
        _emit(lines, "  (nenhum par encontrado — verifique se há ≥2 preps por encoding)")

    log_invalid_pairs(frames, lines)

    return encoding_pairs, prep_pairs
