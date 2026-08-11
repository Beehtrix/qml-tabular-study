"""
generate-circuit-bell.py — TCC QML
Gera a imagem do circuito quântico básico (Estado de Bell) usado na
fundamentação teórica, seção de Circuitos Quânticos.

Circuito gerado:
  - Estado de Bell |Φ+⟩: H no qubit 0 seguido de CNOT(0→1)
    Representa a equação: |00⟩ --H⊗I--> 1/√2(|00⟩+|10⟩) --CNOT--> 1/√2(|00⟩+|11⟩)

Output:
    figures/artifacts/circuit_bell_fundamento.png

Usage:
    python generate-circuit-bell.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(fig: Figure, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✅ Salvo: {path}")


# ── Circuito de Bell via Qiskit ───────────────────────────────────────────────

def gen_bell_circuit():
    """
    Gera o circuito de Bell utilizando o Qiskit para produzir
    a figura empregada na fundamentação teórica do TCC.
    """
    try:
        from qiskit import QuantumCircuit
    except ImportError:
        raise SystemExit(
            "[ERRO] Qiskit não instalado.\n"
            "Execute: pip install qiskit matplotlib pylatexenc"
        )

    qc = QuantumCircuit(2, 2)
    qc.h(0)             # Hadamard no qubit 0
    qc.cx(0, 1)         # CNOT: controle=0, alvo=1
    qc.measure([0, 1], [0, 1])

    fig, ax = plt.subplots(figsize=(6, 3))
    qc.draw(output="mpl", ax=ax, style="clifford")
    fig.suptitle(
        r"Circuito de Bell — $|\Phi^+\rangle = \frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "circuit_bell_fundamento.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"🔧 Gerando circuito de Bell em: {OUT_DIR}\n")

    gen_bell_circuit()

    print(f"\n🎉 Circuito salvo em: {OUT_DIR}")


if __name__ == "__main__":
    main()
