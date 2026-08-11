"""
generate_circuits_vqc.py — TCC QML
Gera as imagens dos 8 circuitos VQC usados nos experimentos do TCC,
organizados por número de qubits e estratégia de encoding.

Circuitos gerados (via Qiskit):

  2 qubits:
    1. OrigA   — RX+RY, encoding único antes das camadas treináveis
    2. OrigB   — RX+RZ, encoding único antes das camadas treináveis
    3. Encoding A — RX+RY com re-upload a cada layer
    4. Encoding B — RX+RZ com re-upload a cada layer

  4 qubits:
    5. OrigA   — RX+RY, encoding único antes das camadas treináveis
    6. OrigB   — RX+RZ, encoding único antes das camadas treináveis
    7. Encoding A — RX+RY com re-upload a cada layer
    8. Encoding B — RX+RZ com re-upload a cada layer

Parâmetros fixos (espelham os scripts de experimento):
  N_LAYERS = 2
  Ansatz   = CNOT (emaranhamento linear) + Rot(φ,θ,ω) = RZ·RY·RZ por qubit
  Ruído    : NÃO representado — circuito ideal para visualização estrutural

Nota sobre pré-processamento:
  O pipeline StandardScaler → SelectKBest → MinMaxScaler([0, π]) é aplicado
  nos dados antes de alimentar o circuito, mas não altera a estrutura
  topológica — portanto não é representado aqui.
  Os ângulos são mostrados como parâmetros simbólicos (x[i], w[i]).

Usage:
    python generate_circuits_vqc.py

Output:
    figures/artifacts/
        circuit_vqc_2q_origA.png
        circuit_vqc_2q_origB.png
        circuit_vqc_2q_encA.png
        circuit_vqc_2q_encB.png
        circuit_vqc_4q_origA.png
        circuit_vqc_4q_origB.png
        circuit_vqc_4q_encA.png
        circuit_vqc_4q_encB.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from qiskit.circuit import QuantumCircuit, ParameterVector
except ImportError:
    raise SystemExit(
        "[ERRO] Qiskit não instalado.\n"
        "Execute: pip install qiskit qiskit-aer matplotlib pylatexenc"
    )

# ── Configuração ───────────────────────────────────────────────────────────────

N_LAYERS = 2

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

def save_fig(fig: plt.Figure, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✅ Salvo: {path}")


def draw_circuit(
    qc: QuantumCircuit,
    title: str,
    filename: str,
) -> None:
    """
    Renderiza o circuito Qiskit como figura matplotlib e salva.

    Usa o modo de figura automático do Qiskit (ax=None) para que o
    tamanho seja determinado pelo próprio renderizador, evitando
    espaço em branco excessivo. O título é adicionado via fig.suptitle
    com padding mínimo.
    """
    # Deixa o Qiskit criar a figura no tamanho certo
    fig = qc.draw(
        output="mpl",
        style="clifford",
        fold=-1,
        plot_barriers=True,
        initial_state=False,
        idle_wires=True,
    )

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, filename)


# ── Blocos de circuito reutilizáveis ───────────────────────────────────────────

def add_encoding_origA(
    qc: QuantumCircuit,
    x: ParameterVector,
    n_qubits: int,
) -> None:
    """
    Encoding ÚNICO aplicado antes das camadas treináveis (sem re-upload).
    RX(x[i % len(x)]) seguido de RY(x[(i+1) % len(x)]) por qubit.
    Espelha exatamente o loop do PennyLane nos scripts de experimento.
    """
    for i in range(n_qubits):
        qc.rx(x[i % len(x)], i)
        qc.ry(x[(i + 1) % len(x)], i)

def add_encoding_origB(
    qc: QuantumCircuit,
    x: ParameterVector,
    n_qubits: int,
) -> None:
    """
    Encoding ÚNICO aplicado antes das camadas treináveis (sem re-upload).
    RX(x[i % len(x)]) seguido de RZ(x[(i+1) % len(x)]) por qubit.
    Espelha exatamente o loop do PennyLane nos scripts de experimento.
    """
    for i in range(n_qubits):
        qc.rx(x[i % len(x)], i)
        qc.rz(x[(i + 1) % len(x)], i)

def add_encoding_A(
    qc: QuantumCircuit,
    x: ParameterVector,
    n_qubits: int,
) -> None:
    """
    Encoding A — re-upload a cada layer.
    RX(x[i % len(x)]) + RY(x[(i+1) % len(x)]) por qubit.
    Pérez-Salinas et al., 2020.
    """
    for i in range(n_qubits):
        qc.rx(x[i % len(x)], i)
        qc.ry(x[(i + 1) % len(x)], i)


def add_encoding_B(
    qc: QuantumCircuit,
    x: ParameterVector,
    n_qubits: int,
) -> None:
    """
    Encoding B — re-upload a cada layer.
    RX(x[i % len(x)]) + RZ(x[(i+1) % len(x)]) por qubit.
    """
    for i in range(n_qubits):
        qc.rx(x[i % len(x)], i)
        qc.rz(x[(i + 1) % len(x)], i)


def add_entanglement(qc: QuantumCircuit, n_qubits: int) -> None:
    """
    Emaranhamento linear: CNOT(i → i+1) para i in [0, n_qubits-2].
    Espelha o loop do PennyLane: for i in range(N_QUBITS - 1): qml.CNOT
    """
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)


def add_rot_layer(
    qc: QuantumCircuit,
    weights: ParameterVector,
    n_qubits: int,
    layer: int,
) -> None:
    """
    Camada variacional Rot = RZ·RY·RZ (decomposição Euleriana, SU(2) arbitrário).
    Equivalente ao qml.Rot(φ, θ, ω) do PennyLane.
    Índice: weights[layer * n_qubits * 3 + i * 3 + k], k ∈ {0,1,2} = {φ,θ,ω}
    """
    for i in range(n_qubits):
        base = layer * n_qubits * 3 + i * 3
        qc.rz(weights[base + 0], i)   # φ
        qc.ry(weights[base + 1], i)   # θ
        qc.rz(weights[base + 2], i)   # ω


# ── Construtores dos 4 arquiteturas ───────────────────────────────────────────────
LABEL_ENCODING = "Encoding"
LABEL_LAYER    = lambda l: f"Camada {l + 1}"
LABEL_MEASURE  = "Measure"

def build_origA(n_qubits: int) -> QuantumCircuit:
    """
    OrigA: dados inseridos UMA VEZ antes das camadas treináveis.
    Estrutura: Encode(RX+RY) → [CNOT + Rot(RZ·RY·RZ)] × N_LAYERS → Medição q0
    """
    x       = ParameterVector("x", n_qubits)
    weights = ParameterVector("w", N_LAYERS * n_qubits * 3)

    qc = QuantumCircuit(n_qubits, 1)
    qc.name = f"VQC-OrigA ({n_qubits}q)"

    # Encoding único — barreira rotulada para leitura clara
    qc.barrier(label=LABEL_ENCODING)
    add_encoding_origA(qc, x, n_qubits)

    # Camadas treináveis
    for layer in range(N_LAYERS):
        qc.barrier(label=LABEL_LAYER(layer))
        add_entanglement(qc, n_qubits)
        add_rot_layer(qc, weights, n_qubits, layer)

    qc.barrier(label=LABEL_MEASURE)
    qc.measure(0, 0)
    return qc


def build_origB(n_qubits: int) -> QuantumCircuit:
    """
    OrigB: dados inseridos UMA VEZ antes das camadas treináveis.
    Estrutura: Encode(RX+RZ) → [CNOT + Rot(RZ·RY·RZ)] × N_LAYERS → Medição q0
    """
    x       = ParameterVector("x", n_qubits)
    weights = ParameterVector("w", N_LAYERS * n_qubits * 3)

    qc = QuantumCircuit(n_qubits, 1)
    qc.name = f"VQC-OrigB ({n_qubits}q)"

    # Encoding único — barreira rotulada para leitura clara
    qc.barrier(label=LABEL_ENCODING)
    add_encoding_origB(qc, x, n_qubits)

    # Camadas treináveis
    for layer in range(N_LAYERS):
        qc.barrier(label=LABEL_LAYER(layer))
        add_entanglement(qc, n_qubits)
        add_rot_layer(qc, weights, n_qubits, layer)

    qc.barrier(label=LABEL_MEASURE)
    qc.measure(0, 0)
    return qc


def build_encA(n_qubits: int) -> QuantumCircuit:
    """
    EncA: RX+RY com re-upload a cada layer.
    Estrutura: [Encode(RX+RY) → CNOT → Rot(RZ·RY·RZ)] × N_LAYERS → Medição q0
    Barreiras internas omitidas nos 4q para evitar sobreposição visual.
    """
    x       = ParameterVector("x", n_qubits)
    weights = ParameterVector("w", N_LAYERS * n_qubits * 3)

    qc = QuantumCircuit(n_qubits, 1)
    qc.name = f"VQC-EncA ({n_qubits}q)"

    for layer in range(N_LAYERS):
        # Barreira de layer — label simplificado para não sobrecarregar 4q
        qc.barrier(label=LABEL_LAYER(layer))
        add_encoding_A(qc, x, n_qubits)
        add_entanglement(qc, n_qubits)
        add_rot_layer(qc, weights, n_qubits, layer)

    qc.barrier(label=LABEL_MEASURE)
    qc.measure(0, 0)
    return qc


def build_encB(n_qubits: int) -> QuantumCircuit:
    """
    EncB: RX+RZ com re-upload a cada layer.
    Estrutura: [Encode(RX+RZ) → CNOT → Rot(RZ·RY·RZ)] × N_LAYERS → Medição q0
    """
    x       = ParameterVector("x", n_qubits)
    weights = ParameterVector("w", N_LAYERS * n_qubits * 3)

    qc = QuantumCircuit(n_qubits, 1)
    qc.name = f"VQC-EncB ({n_qubits}q)"

    for layer in range(N_LAYERS):
        qc.barrier(label=LABEL_LAYER(layer))
        add_encoding_B(qc, x, n_qubits)
        add_entanglement(qc, n_qubits)
        add_rot_layer(qc, weights, n_qubits, layer)

    qc.barrier(label=LABEL_MEASURE)
    qc.measure(0, 0)
    return qc


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"🔧 Gerando 8 circuitos VQC (Qiskit) em: {OUT_DIR}\n")

    configs = [
        # (n_qubits, builder, label, suffix)
        (2, build_origA,    "OrigA — RX+RY sem re-upload", "2q_origA"),
        (2, build_origB,    "OrigB — RX+RZ sem re-upload", "2q_origB"),
        (2, build_encA,     "EncA  — RX+RY com re-upload", "2q_encA"),
        (2, build_encB,     "EncB  — RX+RZ com re-upload", "2q_encB"),
        (4, build_origA,    "OrigA — RX+RY sem re-upload", "4q_origA"),
        (4, build_origB,    "OrigB — RX+RZ sem re-upload", "4q_origB"),
        (4, build_encA,     "EncA  — RX+RY com re-upload", "4q_encA"),
        (4, build_encB,     "EncB  — RX+RZ com re-upload", "4q_encB"),
    ]

    for n_qubits, builder, enc_label, suffix in configs:
        qc = builder(n_qubits)

        title = (
            f"VQC — {enc_label}\n"
            f"{n_qubits} qubits  |  {N_LAYERS} layers  |  "
            f"Ansatz: CNOT + Rot(RZ·RY·RZ)  |  Observable: Z(q0)"
        )
        filename = f"circuit_vqc_{suffix}.png"
        print(f"  → {filename}  (depth={qc.depth()})")
        draw_circuit(qc, title, filename)

    print(f"\n🎉 Circuitos salvos em: {OUT_DIR}")
    print("\nArquivos gerados:")
    for f in sorted(OUT_DIR.glob("circuit_vqc_*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()