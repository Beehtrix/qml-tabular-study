"""
qml_nitro_qkernel_brisbane_v2.py — TCC QML | QUANTUM KERNEL | FakeBrisbane FULL NOISE
========================================================================================
Versão: v2  (baseada na v1 + análise de custo em 4 níveis — alinhada com SVM v3 e VQC v6)

MUDANÇAS EM RELAÇÃO À v1:
──────────────────────────

  [FIX-K1] Análise de custo em 4 níveis — padronização Pareto AUC × custo
            v1 não registrava nenhuma métrica de custo. v2 adiciona quatro
            métricas de custo por fold, alinhadas com SVM v3 e VQC v6:

            NÍVEL 1 — Custo Real Observado (E = t × P_TDP)
              cost_real_joules = time_total_fold_sec × CPU_TDP_WATTS
              Onde P_TDP = 45 W (Intel Core i5-10300H, TDP oficial Intel).
              time_total_fold_sec = time_preprocess + time_kernel +
                                    time_svc_train + time_predict
              Referência: consumo térmico projetado, amplamente usado em
              papers de comparação clássico × quântico (Schuld et al., 2019;
              Benedetti et al., 2019).

            NÍVEL 2a — Quantum Inference Cost (circuit_calls × SHOTS)
              cost_quantum_circuit_shots = circuit_calls_inference × SHOTS
              circuit_calls_inference = (n_train*(n_train+1)//2) + (n_test*n_train)
                K_train: matriz simétrica → n_train*(n_train+1)/2 pares únicos
                K_test:  n_test × n_train pares
              Comparável entre SVM (0), VQC (n_train+n_test) e QKernel.
              QKernel é O(n²) — custo dominante na comparação Pareto.
              SHOTS = 512 (limite prático para simulação local).

            NÍVEL 2b — Quantum Training Cost
              cost_quantum_training = 0
              QKernel não usa gradiente — SVC é analítico após kernel pré-computado.
              (Contraste com VQC: EPOCHS × BATCH × (2×N_params+1) × SHOTS)
              SVM = 0 (solução analítica), QKernel = 0 (kernel pré-computado).
              Declarar no TCC: custo de treinamento do QKernel está inteiramente
              contido no custo de computação da matriz kernel (Nível 2a).

            NÍVEL 3 — Structural Quantum Complexity (circuit volume)
              cost_theoretical_volume = circuit_calls_inference × depth_cu × N_QUBITS
              depth_cu = circuit_depth_compute_uncompute_approx ≈ 2 × depth_feature_map
              O circuito executado é compute-uncompute U(x2)·U†(x1) — profundidade
              real ≈ 2× o ZZFeatureMap simples. (Nielsen & Chuang, 2010)
              Agnóstico de shots — mede complexidade estrutural pura.

  [FIX-K2] Timers padronizados com perf_counter() — alinhado com SVM v3 e VQC v6
            v1 usava time.time() (wall-clock). v2 usa time.perf_counter() para:
              time_preprocess_sec  — StandardScaler → SelectKBest → MinMaxScaler
              time_kernel_sec      — computação das matrizes K_train e K_test
              time_svc_train_sec   — SVC.fit() sobre kernel pré-computado
              time_predict_sec     — SVC.predict() + predict_proba() sobre K_test
            time_total_fold_sec = soma dos 4 timers acima.

  [FIX-K3] train_accuracy e train_auc adicionados
            Consistência com SVM v3 e VQC v6 para tabela diagnóstica:
              train_acc ↑ / test_acc ↑ / train_auc ↑ / test_auc ↑ → aprendizado real
              train_acc ↑ / test_acc ↓ / train_auc ↑ / test_auc ↓ → overfitting
            QKernel: train_acc calculado com SVC.predict() sobre K_train_diag
            (diagonal da matriz kernel = K(xi, xi) ≈ 1.0 com ruído).

  [FIX-K4] Log-normalização dos 4 campos de custo para análise Pareto
            Idêntica ao SVM v3 e VQC v6 — compute_log_normalized_costs().
            Normalização aplicada sobre TODOS os folds ao final do pipeline.
            Para Pareto inter-modelos, combinar JSONs antes de normalizar.

  [FIX-K5] breast_cancer incluído com BC_MAX_TRAIN=200 (subsample estratificado)
            v1 excluía breast_cancer. v2 inclui com subsample para viabilidade:
              n_train=200: K_train = 200×201/2 = 20.100 pares → ~4-6h/fold
              n_train=455: K_train = 455×456/2 = 103.740 pares → >2 dias total
            Declarar no TCC como limitação estrutural do QKernel O(n²):
              SVM: n_train=455 | VQC: n_train≈364 | QKernel: n_train=200
            Assimetria metodológica declarável — confirma limitação de escala
            do QKernel em ambiente NISQ (Havlíček et al. 2019; Schuld & Killoran 2019).

  [FIX-K6] NOISE_TAG atualizado para fake_brisbane_full_v6
            Alinhamento com VQC v6 — mesmo snapshot de calibração FakeBrisbane.

MANTIDO DE v1:
──────────────
  ZZFeatureMap manual em PennyLane (Havlíček et al. 2019)
  Circuito compute-uncompute K(x1,x2) = |<φ(x1)|φ(x2)>|²
  SVC com kernel pré-computado + Platt scaling
  Subsample estratificado para breast_cancer
  Simetria K_train para reduzir avaliações

Nota sobre assimetria metodológica de n_train (declarar no TCC):
  O custo O(n²) do QKernel impõe limitação prática de escala que o SVM
  clássico e o VQC não têm na mesma magnitude. Esta é uma das conclusões
  centrais do TCC e está alinhada com a literatura:
  Havlíček et al. (2019) e Schuld & Killoran (2019) apontam o custo
  quadrático como um dos desafios abertos do QML em escala.

Referências:
  - Havlíček et al. (2019). Supervised learning with quantum-enhanced feature spaces.
    Nature 567, 209–212.
  - Schuld & Killoran (2019). Quantum Machine Learning in Feature Hilbert Spaces.
    Physical Review Letters 122, 040504.
  - Pérez-Salinas et al. (2020). Data re-uploading. Quantum, 4, 226.
  - Nielsen & Chuang (2010). Quantum Computation and Quantum Information.
  - Cerezo et al. (2021). Variational quantum algorithms. Nature Rev. Physics.
  - Schuld et al. (2019). Evaluating analytic gradients on quantum hardware. PRA.
  - Fawcett (2006). An introduction to ROC analysis. Pattern Recognition Letters.
  - Géron (2019). Hands-On Machine Learning, 2nd ed. O'Reilly.

Uso:
  python3 qml_nitro_qkernel_brisbane_v2.py
"""

import hashlib, json, sys, time, uuid
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False
    print("[WARN] PennyLane não instalado.")

try:
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    BRISBANE_AVAILABLE = True
except ImportError:
    BRISBANE_AVAILABLE = False
    print("[WARN] qiskit-aer não instalado.")


# ── Configurações ─────────────────────────────────────────────────────────────
MACHINE     = "nitro"
N_QUBITS    = 4
N_REPS      = 2        # repetições do ZZFeatureMap — equivalente a N_LAYERS do VQC
SHOTS       = 512
NOISE_TAG   = "fake_brisbane_full_v6"   # [FIX-K6] alinhado com VQC v6
ALGORITHM   = "QKernel"
MAX_WORKERS = 3
CV_FOLDS    = 5
SVC_C       = 1.0      # sem tuning — comparação justa com VQC e SVM baseline

# [FIX-K1] Parâmetros de custo — declarar no capítulo de Metodologia do TCC
# P_TDP: Intel Core i5-10300H, TDP oficial Intel série H = 45 W
# Fórmula: E = t × P_TDP  (energia em Joules = segundos × Watts)
CPU_TDP_WATTS = 45.0

# [FIX-K5] Limite de amostras de treino para breast_cancer — custo O(n²)
# n_train=455: K_train = 103.740 pares → >2 dias total → inviável
# n_train=200: K_train =  20.100 pares → ~4-6h/fold   → viável
# Declarar no TCC como limitação estrutural do QKernel.
BC_MAX_TRAIN = 200

DATASETS = {
    "iris":          lambda: load_iris(return_X_y=True),
    "wine":          lambda: load_wine(return_X_y=True),
    "breast_cancer": lambda: load_breast_cancer(return_X_y=True),
}


# ── Seed ──────────────────────────────────────────────────────────────────────

def make_seed(ds_name: str, fold: int) -> int:
    key = f"{ds_name}|{ALGORITHM}|{NOISE_TAG}|{fold}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


# ── Dataset (idêntico ao VQC v6 e SVM v3) ────────────────────────────────────

def load_dataset(name: str):
    X, y = DATASETS[name]()
    X, y = np.array(X), np.array(y)
    if len(np.unique(y)) > 2:
        mask = np.isin(y, [0, 1])
        X, y = X[mask], y[mask]
        y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento (idêntico ao VQC v6 e SVM v3) ──────────────────────────

def preprocess(X_train, X_test, y_train):
    """
    Pipeline: StandardScaler → SelectKBest(f_classif, k=N_QUBITS) → MinMaxScaler([0, π])
    Fit EXCLUSIVAMENTE no treino — sem data leakage.
    """
    std = StandardScaler()
    X_train = std.fit_transform(X_train)
    X_test  = std.transform(X_test)

    if X_train.shape[1] > N_QUBITS:
        selector = SelectKBest(f_classif, k=N_QUBITS)
        X_train  = selector.fit_transform(X_train, y_train)
        X_test   = selector.transform(X_test)

    mms     = MinMaxScaler(feature_range=(0, np.pi))
    X_train = mms.fit_transform(X_train)
    X_test  = mms.transform(X_test)
    return X_train, X_test


# ── Log-normalização dos custos — [FIX-K4] ───────────────────────────────────

def compute_log_normalized_costs(results: list) -> list:
    """
    Log-normalização dos 4 campos de custo para análise Pareto.

    [FIX-K4] Idêntica ao SVM v3 e VQC v6.
    Necessário porque as escalas são heterogêneas e assimétricas:
      - cost_quantum_circuit_shots : O(n²) para QKernel → dominante sem log
      - cost_real_joules           : depende de hardware e paralelismo
      - cost_quantum_training      : 0 para QKernel (sem gradiente)
      - cost_theoretical_volume    : quase linear

    Fórmula (Géron, 2019):
      custo'     = log(1 + custo)     np.log1p — estável quando custo=0
      custo_norm = (custo' - min) / (max - min)

    Caso min == max: custo_norm = 0.0 — sem divisão por zero.

    IMPORTANTE: para Pareto inter-modelos, combinar os JSONs do SVM, VQC
    e QKernel antes de normalizar — a normalização deve ser global.
    """
    cost_keys = [
        "cost_real_joules",
        "cost_quantum_circuit_shots",
        "cost_quantum_training",
        "cost_theoretical_volume",
    ]
    for key in cost_keys:
        raw      = np.array([r.get(key, 0) or 0 for r in results], dtype=float)
        log_vals = np.log1p(raw)
        mn, mx   = log_vals.min(), log_vals.max()
        norm     = (
            np.zeros_like(log_vals)
            if mx == mn
            else (log_vals - mn) / (mx - mn)
        )
        for r, v in zip(results, norm):
            r[f"{key}_log_norm"] = round(float(v), 6)
    return results


# ── Noise model (idêntico ao VQC v6) ─────────────────────────────────────────

def _parse_gate_length_ns(raw_value: float) -> float:
    if raw_value < 1e-6:
        return round(raw_value * 1e9, 3)
    else:
        return round(raw_value, 3)


def build_noise_model():
    backend     = FakeBrisbane()
    noise_model = NoiseModel.from_backend(
        backend,
        thermal_relaxation=True,
        gate_error=True,
        readout_error=True,
        temperature=0,
    )

    props = backend.properties()
    backend_info = {
        "backend_name":   "FakeBrisbane",
        "noise_tag":      NOISE_TAG,
        "n_qubits_total": 127,
        "qubits_used":    N_QUBITS,
        "noise_channels": {
            "thermal_relaxation": True,
            "gate_error":         True,
            "readout_error":      True,
            "temperature_K":      0,
        },
    }

    if props:
        t1_t2 = {}
        for i in range(N_QUBITS):
            qp = props.qubit_property(i)
            t1 = qp.get("T1", (None, None))[0]
            t2 = qp.get("T2", (None, None))[0]
            t1_t2[f"q{i}"] = {
                "T1_us": round(t1 * 1e6, 2) if t1 else None,
                "T2_us": round(t2 * 1e6, 2) if t2 else None,
            }
        backend_info["T1_T2_us"] = t1_t2

        gate_errors = {}
        for gate in props.gates:
            if all(q < N_QUBITS for q in gate.qubits):
                for param in gate.parameters:
                    if param.name == "gate_error":
                        key = f"{gate.gate}_q{'_'.join(str(q) for q in gate.qubits)}"
                        gate_errors[key] = round(float(param.value), 8)
        backend_info["gate_errors_used_qubits"] = gate_errors

        gate_times = {}
        for gate in props.gates:
            if all(q < N_QUBITS for q in gate.qubits):
                for param in gate.parameters:
                    if param.name == "gate_length":
                        key = f"{gate.gate}_q{'_'.join(str(q) for q in gate.qubits)}"
                        gate_times[key] = _parse_gate_length_ns(float(param.value))
        backend_info["gate_times_ns"] = gate_times

        readout = {}
        for i in range(N_QUBITS):
            qp  = props.qubit_property(i)
            p01 = qp.get("prob_meas0_prep1", (None, None))[0]
            p10 = qp.get("prob_meas1_prep0", (None, None))[0]
            readout[f"q{i}"] = {
                "p(0|1)": round(p01, 6) if p01 else None,
                "p(1|0)": round(p10, 6) if p10 else None,
            }
        backend_info["readout_errors"] = readout

    return noise_model, backend_info


# ── ZZFeatureMap manual em PennyLane ──────────────────────────────────────────

def _apply_zzfeaturemap(x, reps):
    """
    ZZFeatureMap equivalente ao Qiskit (Havlíček et al. 2019):
      Para cada rep:
        1. H em todos os qubits
        2. RZ(2 * x[i]) em cada qubit i
        3. Para cada par (i, i+1) — entanglement linear:
           CNOT(i, i+1) → RZ(2*(π-x[i])*(π-x[i+1])) em i+1 → CNOT(i, i+1)

    O acoplamento ZZ φ(xi, xj) = (π - xi)(π - xj) cria correlações entre
    features no espaço de Hilbert (Havlíček et al. 2019).
    """
    for _ in range(reps):
        for i in range(N_QUBITS):
            qml.Hadamard(wires=i)
            qml.RZ(2.0 * x[i], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2.0 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
            qml.CNOT(wires=[i, i + 1])


# ── Kernel circuit ────────────────────────────────────────────────────────────

def build_kernel_circuit(noise_model):
    """
    Circuito de fidelidade K(x1, x2) = |<φ(x1)|φ(x2)>|² = P(|0...0⟩)

    Implementação compute-uncompute:
      1. Aplica U(x2) — ZZFeatureMap com x2
      2. Aplica U†(x1) — adjoint do ZZFeatureMap com x1
      3. Mede P(|0...0⟩) — probabilidade do estado zero

    Profundidade real ≈ 2 × ZZFeatureMap simples — declarar no TCC.
    """
    dev = qml.device(
        "qiskit.aer",
        wires=N_QUBITS,
        noise_model=noise_model,
        shots=SHOTS,
    )
    print("  [device] qiskit.aer + FakeBrisbane FULL noise (kernel) ✅", flush=True)

    @qml.qnode(dev, diff_method=None)
    def kernel_circuit(x1, x2):
        _apply_zzfeaturemap(x2, reps=N_REPS)
        qml.adjoint(_apply_zzfeaturemap)(x1, reps=N_REPS)
        return qml.probs(wires=range(N_QUBITS))

    return kernel_circuit


def compute_kernel_value(kernel_circuit, x1, x2) -> float:
    probs = kernel_circuit(
        np.array(x1, dtype=np.float64),
        np.array(x2, dtype=np.float64),
    )
    return float(probs[0])


def compute_kernel_matrix(kernel_circuit, X_a, X_b=None) -> np.ndarray:
    """
    Computa K[i,j] = K(X_a[i], X_b[j]).
    Se X_b=None, matriz simétrica K[i,j] = K(X_a[i], X_a[j]).
    Aproveita simetria para reduzir avaliações em K_train.
    """
    symmetric = X_b is None
    if symmetric:
        X_b = X_a

    n_a, n_b = len(X_a), len(X_b)
    K = np.zeros((n_a, n_b))

    total = (n_a * (n_a + 1)) // 2 if symmetric else n_a * n_b
    done  = 0

    for i in range(n_a):
        j_start = i if symmetric else 0
        for j in range(j_start, n_b):
            K[i, j] = compute_kernel_value(kernel_circuit, X_a[i], X_b[j])
            if symmetric:
                K[j, i] = K[i, j]
            done += 1
            if done % 50 == 0:
                print(f"    [{done}/{total}] kernel entries computadas", flush=True)

    return K


# ── Métricas do circuito ──────────────────────────────────────────────────────

def get_circuit_info() -> dict:
    """
    Extrai circuit_depth do ZZFeatureMap via Qiskit (sem ruído).
    O circuito real executado é compute-uncompute U(x2)·U†(x1),
    com profundidade ≈ 2× este valor — declarar no TCC.
    """
    try:
        from qiskit.circuit.library import ZZFeatureMap
        fm    = ZZFeatureMap(feature_dimension=N_QUBITS, reps=N_REPS, entanglement="linear")
        depth = fm.decompose().depth()
        gates = dict(fm.decompose().count_ops())
    except Exception:
        depth = None
        gates = {}

    depth_cu = depth * 2 if depth else None

    return {
        "feature_map":                            "ZZFeatureMap_pennylane",
        "n_qubits":                               N_QUBITS,
        "n_reps":                                 N_REPS,
        "entanglement":                           "linear",
        "circuit_depth_feature_map":              depth,
        "circuit_depth_compute_uncompute_approx": depth_cu,
        "gate_counts_feature_map":                gates,
    }


# ── Quantum Kernel completo ───────────────────────────────────────────────────

def run_quantum_kernel(X_train, X_test, y_train, y_test,
                       noise_model, seed: int) -> dict:
    if not PENNYLANE_AVAILABLE:
        return {"accuracy": None, "f1": None, "auc": None, "error": "PennyLane indisponível"}
    if not BRISBANE_AVAILABLE:
        return {"accuracy": None, "f1": None, "auc": None, "error": "qiskit-aer indisponível"}

    kernel_circuit = build_kernel_circuit(noise_model)
    circuit_info   = get_circuit_info()

    # depth para custo teórico — usa compute-uncompute (profundidade real)
    depth_cu = circuit_info.get("circuit_depth_compute_uncompute_approx") or 0

    n_train = len(X_train)
    n_test  = len(X_test)

    # [FIX-K1] circuit_calls_inference:
    #   K_train: n_train*(n_train+1)/2 pares únicos (simetria)
    #   K_test:  n_test × n_train pares
    circuit_calls_inference = (n_train * (n_train + 1) // 2) + (n_test * n_train)

    # [FIX-K2] Timer de kernel com perf_counter()
    print(f"  [kernel] Matriz treino ({n_train}×{n_train})...", flush=True)
    t_kernel = time.perf_counter()
    K_train  = compute_kernel_matrix(kernel_circuit, X_train)

    print(f"  [kernel] Matriz teste  ({n_test}×{n_train})...", flush=True)
    K_test       = compute_kernel_matrix(kernel_circuit, X_test, X_train)
    time_kernel  = time.perf_counter() - t_kernel
    print(f"  [kernel] Matrizes prontas em {time_kernel:.1f}s", flush=True)

    # [FIX-K2] Timer de treino SVC com perf_counter()
    svc = SVC(
        kernel="precomputed",
        C=SVC_C,
        random_state=seed,
        probability=True,   # Platt scaling — para y_proba_class1 e auc
    )
    t_svc_train  = time.perf_counter()
    svc.fit(K_train, y_train)
    time_svc_train = time.perf_counter() - t_svc_train

    # [FIX-K3] train_accuracy e train_auc — tabela diagnóstica
    # K(xi, xi) = 1.0 ideal; com ruído ≈ 0.8–0.95 — declarar no TCC
    train_pred  = svc.predict(K_train)
    train_proba = svc.predict_proba(K_train)
    train_acc   = float(accuracy_score(y_train, train_pred))
    try:
        train_auc = float(roc_auc_score(y_train, train_proba[:, 1]))
    except ValueError:
        train_auc = None

    # [FIX-K2] Timer de predição com perf_counter()
    t_pred       = time.perf_counter()
    y_pred       = svc.predict(K_test)
    y_proba      = svc.predict_proba(K_test)
    decision_raw = svc.decision_function(K_test)
    time_predict = time.perf_counter() - t_pred

    acc = float(accuracy_score(y_test, y_pred))
    f1  = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    try:
        auc = float(roc_auc_score(y_test, y_proba[:, 1]))
    except ValueError:
        auc = None

    # ── [FIX-K1] Cálculo dos 4 níveis de custo ───────────────────────────────

    # Nível 2a — Quantum Inference Cost
    # QKernel: O(n²) — custo dominante vs SVM (0) e VQC (n_train+n_test)
    cost_quantum_circuit_shots = circuit_calls_inference * SHOTS

    # Nível 2b — Quantum Training Cost
    # QKernel = 0: sem gradiente, SVC analítico após kernel pré-computado.
    # Custo de treinamento está inteiramente no Nível 2a (matrix computation).
    # Declarar no TCC: contraste com VQC (EPOCHS × BATCH × (2×N_params+1) × SHOTS)
    cost_quantum_training = 0

    # Nível 3 — Structural Quantum Complexity (circuit volume)
    # Usa depth_cu (compute-uncompute ≈ 2× feature map) — profundidade real
    cost_theoretical_volume = (
        circuit_calls_inference * depth_cu * N_QUBITS
        if depth_cu > 0 else 0
    )

    # Nível 1 montado em run_experiment() com time_prep incluído
    return {
        "accuracy":        acc,
        "f1":              f1,
        "auc":             auc,
        # [FIX-K3] métricas de treino para tabela diagnóstica
        "train_accuracy":  train_acc,
        "train_auc":       train_auc,
        "n_support_vec":   int(svc.support_vectors_.shape[0]),
        "y_test":          y_test.tolist(),
        "y_pred":          y_pred.tolist(),
        "y_proba_class1":  y_proba[:, 1].tolist(),   # Platt scaling — calibrado
        "decision_scores": decision_raw.tolist(),     # hiperplano no espaço kernel
        # [FIX-K2] timers com perf_counter()
        "time_kernel_sec":     round(time_kernel, 4),
        "time_svc_train_sec":  round(time_svc_train, 6),
        "time_predict_sec":    round(time_predict, 6),
        # [FIX-K1] custos brutos
        "circuit_calls_inference":    circuit_calls_inference,
        "cost_quantum_circuit_shots": cost_quantum_circuit_shots,  # Nível 2a
        "cost_quantum_training":      cost_quantum_training,        # Nível 2b = 0
        "cost_theoretical_volume":    cost_theoretical_volume,      # Nível 3
        **circuit_info,
    }


# ── Orquestrador ──────────────────────────────────────────────────────────────

def run_experiment(ds_name, fold, tr, te) -> dict:
    seed = make_seed(ds_name, fold)

    X, y = load_dataset(ds_name)
    X_train_full = X[np.array(tr)]
    X_test       = X[np.array(te)]
    y_train_full = y[np.array(tr)]
    y_test       = y[np.array(te)]

    # [FIX-K2] Timer de pré-processamento com perf_counter()
    t_prep = time.perf_counter()
    X_train_full, X_test = preprocess(X_train_full, X_test, y_train_full)
    time_prep = time.perf_counter() - t_prep

    # [FIX-K5] Subsample estratificado breast_cancer — custo O(n²)
    if ds_name == "breast_cancer" and len(X_train_full) > BC_MAX_TRAIN:
        rng  = np.random.default_rng(seed)
        idx0 = np.where(y_train_full == 0)[0]
        idx1 = np.where(y_train_full == 1)[0]
        n0   = int(BC_MAX_TRAIN * len(idx0) / len(y_train_full))
        n1   = BC_MAX_TRAIN - n0
        sel  = np.concatenate([
            rng.choice(idx0, min(n0, len(idx0)), replace=False),
            rng.choice(idx1, min(n1, len(idx1)), replace=False),
        ])
        X_train = X_train_full[sel]
        y_train = y_train_full[sel]
        print(f"  [subsample] breast_cancer treino: {len(sel)} amostras "
              f"(0:{n0}, 1:{n1}) — limitação O(n²)", flush=True)
    else:
        X_train = X_train_full
        y_train = y_train_full

    # Reconstrói noise model no processo filho (não serializável via pickle)
    noise_model, backend_info_local = build_noise_model()

    t0 = time.perf_counter()
    try:
        metrics = run_quantum_kernel(
            X_train, X_test, y_train, y_test, noise_model, seed
        )
        metrics["error"] = None
    except Exception as exc:
        metrics = {
            "accuracy": None, "f1": None, "auc": None,
            "train_accuracy": None, "train_auc": None,
            "n_support_vec": None,
            "y_test": None, "y_pred": None,
            "y_proba_class1": None, "decision_scores": None,
            "time_kernel_sec": None, "time_svc_train_sec": None,
            "time_predict_sec": None,
            "circuit_calls_inference": None,
            "cost_quantum_circuit_shots": None,
            "cost_quantum_training": None,
            "cost_theoretical_volume": None,
            "error": str(exc),
        }
        print(f"[ERRO] {ds_name}/fold={fold}: {exc}", file=sys.stderr, flush=True)

    # [FIX-K2] time_total_fold_sec — base para custo real
    # prep + kernel + svc_train + predict
    time_total_fold = (
        time_prep
        + (metrics.get("time_kernel_sec")    or 0)
        + (metrics.get("time_svc_train_sec") or 0)
        + (metrics.get("time_predict_sec")   or 0)
    )

    # [FIX-K1] Nível 1 — Custo Real: E = time_total_fold × P_TDP
    cost_real_joules = round(time_total_fold * CPU_TDP_WATTS, 6)

    return {
        "experiment_id":       str(uuid.uuid4())[:8],
        "machine":             MACHINE,
        "encoding":            "zzfeaturemap",
        "prep":                "qu_prep",
        "noise_type":          NOISE_TAG,
        "noise_level":         None,
        "backend_info":        backend_info_local,
        "n_qubits":            N_QUBITS,
        "n_reps":              N_REPS,
        "svc_C":               SVC_C,
        "shots":               SHOTS,
        # [FIX-K1] rastreabilidade metodológica
        "cpu_tdp_watts":       CPU_TDP_WATTS,
        "bc_max_train":        BC_MAX_TRAIN,
        "seed":                seed,
        "timestamp":           datetime.now().isoformat(),
        "dataset":             ds_name,
        "algorithm":           ALGORITHM,
        "algo_type":           "quantum",
        "fold":                fold,
        "elapsed_sec":         round(time.perf_counter() - t0, 3),
        "time_preprocess_sec": round(time_prep, 6),
        "n_train_used":        len(X_train),
        "n_test_used":         len(X_test),
        # [FIX-K2] tempo total do fold
        "time_total_fold_sec": round(time_total_fold, 6),
        # [FIX-K1] Nível 1 — custo real
        "cost_real_joules":    cost_real_joules,
        **metrics,
    }


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline():
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not PENNYLANE_AVAILABLE or not BRISBANE_AVAILABLE:
        print("❌ Instale: pip install pennylane pennylane-qiskit qiskit qiskit-aer qiskit-ibm-runtime")
        sys.exit(1)

    _, backend_info = build_noise_model()
    print("✅ Noise model FakeBrisbane FULL carregado (v2)")
    print(f"   Canais: {backend_info['noise_channels']}")
    print(f"   CPU_TDP_WATTS = {CPU_TDP_WATTS}W (Intel Core i5-10300H, TDP oficial)")
    print(f"   SHOTS = {SHOTS} | BC_MAX_TRAIN = {BC_MAX_TRAIN}")
    print(f"   Custo real: E = t × P_TDP")
    print(f"   Custo Q inferência: (n²/2 + n_test×n_train) × {SHOTS} shots")
    print(f"   Custo Q treino: 0 (QKernel sem gradiente — SVC analítico)")
    print(f"   Custo teórico: calls × depth_cu × {N_QUBITS} qubits")

    tasks = []
    for ds_name in DATASETS:
        X, y  = load_dataset(ds_name)
        skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            tasks.append((ds_name, fold_idx, tr.tolist(), te.tolist()))

    total = len(tasks)
    print(f"\n🚀 {MACHINE} | ZZFeatureMap | QKernel+SVC | noise={NOISE_TAG}")
    print(f"   {total} experimentos (3 datasets × {CV_FOLDS} folds) | workers={MAX_WORKERS}")
    print(f"   breast_cancer: subsample={BC_MAX_TRAIN} amostras/fold (estratificado)")
    print(f"   Assimetria metodológica: SVM=455 | VQC≈364 | QKernel=200 (breast_cancer)")
    print(f"   Declarar no TCC: custo O(n²) impõe limitação prática de escala\n")

    all_results = []
    done        = 0
    t_pipeline  = time.time()

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_experiment, *task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            all_results.append(result)
            done += 1
            acc     = f"{result['accuracy']:.4f}"      if result.get("accuracy")      is not None else "ERRO"
            auc     = f"{result['auc']:.4f}"           if result.get("auc")           is not None else "N/A"
            tr_acc  = f"{result.get('train_accuracy', 0):.4f}" if result.get("train_accuracy") is not None else "?"
            tr_auc  = f"{result.get('train_auc', 0):.4f}"     if result.get("train_auc")     is not None else "?"
            cost_j  = f"{result.get('cost_real_joules', 0):.1f}J"
            cost_q  = result.get("cost_quantum_circuit_shots", 0)
            gap_acc = (result.get("train_accuracy") or 0) - (result.get("accuracy") or 0)
            gap_flag = " ⚠️ overfit?" if gap_acc > 0.1 else ""
            print(
                f"[{done:>3}/{total}] {result['dataset']:<14} fold={result['fold']} "
                f"acc={acc} (train={tr_acc}{gap_flag})  auc={auc} (train={tr_auc})  "
                f"n_train={result['n_train_used']}  "
                f"E={cost_j}  Q_inf={cost_q}  Q_train=0  "
                f"t_kernel={result.get('time_kernel_sec','?')}s  "
                f"t_total={result.get('time_total_fold_sec','?')}s  "
                f"elapsed={result['elapsed_sec']}s  "
                f"pipeline={(time.time()-t_pipeline)/3600:.2f}h",
                flush=True,
            )

    # [FIX-K4] Log-normalização global — aplicada após todos os folds
    all_results = compute_log_normalized_costs(all_results)

    _print_summary(all_results)

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = results_dir / f"results_{MACHINE}_QKernel_qu_prep_{NOISE_TAG}_{ts}.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Salvo em: {out}")
    print(f"   Tempo total: {(time.time()-t_pipeline)/3600:.2f}h")
    print(f"   Resultados: {len(all_results)} experimentos")


def _print_summary(results: list):
    print("\n" + "="*70)
    print("RESUMO DIAGNÓSTICO — QKernel v2 (5-fold CV)")
    print("="*70)

    for ds in DATASETS:
        subset = [r for r in results if r.get("dataset") == ds
                  and r.get("accuracy") is not None]
        if not subset:
            continue

        accs   = [r["accuracy"]       for r in subset]
        aucs   = [r["auc"]            for r in subset if r.get("auc")           is not None]
        tatrs  = [r["train_accuracy"] for r in subset if r.get("train_accuracy") is not None]
        taucs  = [r["train_auc"]      for r in subset if r.get("train_auc")     is not None]
        c_real = [r["cost_real_joules"]            for r in subset if r.get("cost_real_joules")            is not None]
        c_qinf = [r["cost_quantum_circuit_shots"]  for r in subset if r.get("cost_quantum_circuit_shots")  is not None]
        c_vol  = [r["cost_theoretical_volume"]     for r in subset if r.get("cost_theoretical_volume")     is not None]
        t_ker  = [r["time_kernel_sec"]             for r in subset if r.get("time_kernel_sec")             is not None]
        t_pred = [r["time_predict_sec"]            for r in subset if r.get("time_predict_sec")            is not None]

        gap_acc = np.mean(tatrs) - np.mean(accs) if tatrs else None
        gap_auc = np.mean(taucs) - np.mean(aucs) if taucs and aucs else None

        print(f"\n{ds}:")
        print(f"  ACC  test : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        if tatrs:
            flag = " ⚠️ overfit?" if gap_acc and gap_acc > 0.1 else " ✅"
            print(f"  ACC  train: {np.mean(tatrs):.4f} ± {np.std(tatrs):.4f}  gap={gap_acc:+.4f}{flag}")
        if aucs:
            print(f"  AUC  test : {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        if taucs:
            print(f"  AUC  train: {np.mean(taucs):.4f}  gap={gap_auc:+.4f}" if gap_auc is not None else "  AUC  train: n/a")
        if t_ker:
            print(f"  t_kernel  : {np.mean(t_ker):.1f}s ± {np.std(t_ker):.1f}s")
        if t_pred:
            print(f"  t_pred    : {np.mean(t_pred)*1000:.2f}ms")

        print(f"\n  ── Custos (médias por fold) ──")
        if c_real:
            print(f"  E_real     : {np.mean(c_real):.2f}J ± {np.std(c_real):.2f}J  [P_TDP={CPU_TDP_WATTS}W]")
        if c_qinf:
            n_tr = int(np.mean([r["n_train_used"] for r in subset]))
            n_te = int(np.mean([r["n_test_used"]  for r in subset]))
            print(f"  Q_inf      : {np.mean(c_qinf):.0f} circuit×shots")
            print(f"               [(n_train²/2 + n_test×n_train)×{SHOTS}]")
            print(f"               n_train≈{n_tr}, n_test≈{n_te}")
        print(f"  Q_train    : 0  (QKernel sem gradiente — SVC analítico)")
        if c_vol:
            print(f"  Vol_teórico: {np.mean(c_vol):.0f} calls×depth_cu×qubits")

    # [FIX-K4] Resumo Pareto
    print("\n── Custos log-normalizados (base Pareto AUC × custo) ────────────")
    print(f"  {'Dataset':<14} {'AUC':>6}  {'Cost_Real':>10}  {'Cost_Qinf':>10}  {'Cost_Qtrain':>12}  {'Cost_Vol':>10}")
    print(f"  {'':─<14} {'':─>6}  {'(log-norm)':>10}  {'(log-norm)':>10}  {'(log-norm)':>12}  {'(log-norm)':>10}")
    for ds in DATASETS:
        subset = [r for r in results if r.get("dataset") == ds and r.get("auc") is not None]
        if not subset:
            continue
        print(
            f"  {ds:<14} "
            f"{np.mean([r['auc'] for r in subset]):>6.4f}  "
            f"{np.mean([r['cost_real_joules_log_norm'] for r in subset]):>10.4f}  "
            f"{np.mean([r['cost_quantum_circuit_shots_log_norm'] for r in subset]):>10.4f}  "
            f"{np.mean([r['cost_quantum_training_log_norm'] for r in subset]):>12.4f}  "
            f"{np.mean([r['cost_theoretical_volume_log_norm'] for r in subset]):>10.4f}"
        )
    print(f"\n  Nota: cost_quantum_training = 0.0 para QKernel por design.")
    print(f"        log-norm calculada sobre todos os folds deste pipeline.")
    print(f"        Para Pareto inter-modelos, combinar com SVM v3 e VQC v6.")

    print("\nTabela diagnóstica (train_acc / test_acc / train_auc / test_auc):")
    print("  ↑ ↑ ↑ ↑ → aprendizado real")
    print("  ↑ ↓ ↑ ↓ → overfitting")
    print("  ↓ ↓ ↓ ↓ → não convergiu")
    print("  ↓ ↓ ↑ ↑ → threshold bias (noise deslocou kernel)")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    run_pipeline()
