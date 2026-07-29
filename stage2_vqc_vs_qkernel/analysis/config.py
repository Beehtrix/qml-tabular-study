"""
config.py — Constantes globais da Etapa 2
==========================================
Etapa 2: comparação inter-algoritmo (SVM × VQC origB × VQC encB × QKernel)
sob ruído NISQ simulado (FakeBrisbane) no hardware Nitro 5.

Pergunta de pesquisa:
  Qual algoritmo oferece melhor trade-off AUC × custo computacional
  e é mais viável para execução em hardware quântico real?

Diferenças estruturais em relação à Etapa 1:
  - Unidade de comparação: algoritmo (não encoding/prep)
  - Todos os experimentos: nitro + fake_brisbane_full_v6
  - Inclui modelos clássicos (SVM) como baseline
  - Inclui QKernel (ZZFeatureMap) — ausente na etapa 1
  - Eixos de análise: AUC, custo quântico, escalabilidade, impacto de ruído
"""

# ── Arquivos ───────────────────────────────────────────────────────────────
JSON_GLOB = "results_*.json"

# ── Máquina e backend ──────────────────────────────────────────────────────
TARGET_MACHINE   = "nitro"
TARGET_NOISE     = "fake_brisbane_full_v6"
TARGET_PREP      = "qu_prep"
CPU_TDP_WATTS    = 45.0

# ── Algoritmos ────────────────────────────────────────────────────────────
#
# Identificadores canônicos conforme campo "algorithm" nos JSONs.
# Ordem define a sequência padrão em tabelas e plots.
KNOWN_ALGORITHMS = ("VQC", "QKernel", "SVM_RBF", "SVM_LINEAR")

QUANTUM_ALGORITHMS   = ("VQC", "QKernel")
CLASSICAL_ALGORITHMS = ("SVM_RBF", "SVM_LINEAR")

# Label legível para plots e relatórios
ALGORITHM_LABELS = {
    "VQC_origb": "VQC origB",
    "VQC_encb":  "VQC encB",
    "QKernel":   "QKernel",
    "SVM_RBF":   "SVM-RBF",
    "SVM_LINEAR":"SVM-Linear",
}

# ── Encodings ─────────────────────────────────────────────────────────────
#
# Encodings presentes nos JSONs da etapa 2.
# VQC origB: RX+RZ sem re-upload
# VQC encB:  RX+RZ com re-upload
# QKernel:   ZZFeatureMap (PennyLane)
# SVM:       encoding = nome do kernel (svm_rbf, svm_linear)
KNOWN_ENCODINGS = ("origb", "encb", "zzfeaturemap", "svm_rbf", "svm_linear")

# Mapeamento encoding → rótulo de algoritmo composto
# Usado para distinguir VQC origB de VQC encB na mesma análise
ENCODING_TO_ALGO_LABEL = {
    "origb":        "VQC_origb",
    "encb":         "VQC_encb",
    "zzfeaturemap": "QKernel",
    "svm_rbf":      "SVM_RBF",
    "svm_linear":   "SVM_LINEAR",
}

# ── Datasets ───────────────────────────────────────────────────────────────
KNOWN_DATASETS = ("iris", "wine", "breast_cancer")

DATASET_LABELS = {
    "iris":          "Iris",
    "wine":          "Wine",
    "breast_cancer": "Breast Cancer",
}

# ── Métricas de performance ────────────────────────────────────────────────
PERFORMANCE_METRICS = {
    "auc":            "AUC (test)",
    "accuracy":       "Acurácia (test)",
    "train_auc":      "AUC (train)",
    "train_accuracy": "Acurácia (train)",
    "f1":             "F1-score (test)",
}

# ── Métricas de custo ──────────────────────────────────────────────────────
#
# cost_real_joules:            energia elétrica real (CPU TDP × tempo)
# cost_quantum_circuit_shots:  Q_inf — circuitos de inferência × shots
# cost_quantum_training:       Q_train — circuitos de treino × shots (0 para QKernel/SVM)
# cost_theoretical_volume:     volume quântico teórico (calls × depth × qubits)
COST_COLS = {
    "cost_real_joules":           "Energia real (J)",
    "cost_quantum_circuit_shots": "Q_inf (circuit×shots)",
    "cost_quantum_training":      "Q_train (circuit×shots)",
    "cost_theoretical_volume":    "Vol teórico",
}

# Colunas de custo usadas na fronteira Pareto
PARETO_COST_COLS = (
    "cost_real_joules",
    "cost_quantum_circuit_shots",
    "cost_theoretical_volume",
)

# ── Métricas de tempo ──────────────────────────────────────────────────────
TIME_METRICS = {
    "time_train_sec":   "Treino (s)",
    "time_predict_sec": "Predição (s)",
    "elapsed_sec":      "Tempo total (s)",
}

# ── Campos exclusivos de modelos quânticos ─────────────────────────────────
#
# Presentes em VQC/QKernel, ausentes em SVM.
# Usados para filtragem e validação de registros quânticos.
QUANTUM_ONLY_COLS = (
    "n_qubits",
    "circuit_depth",
    "cost_quantum_circuit_shots",
    "cost_quantum_training",
    "cost_theoretical_volume",
)

# Presentes apenas em VQC (não em QKernel)
VQC_ONLY_COLS = (
    "weights_changed",
    "weights_delta_mean",
    "score_std_test",
    "score_std_train",
    "epochs",
    "n_layers",
    "n_params",
    "threshold_calibrated",
    "threshold_used",
    "cost_history",
)

# ── Chaves de pareamento estatístico ──────────────────────────────────────
#
# ALGO_PAIR_KEYS — pareamento inter-algoritmo (5 folds × 3 datasets).
# "noise_level" omitido: SVM tem noise_type="none" (null no campo),
# quânticos têm noise_type="fake_brisbane_full_v6".
# Parear por noise_level zeraria os pares SVM vs quântico.
ALGO_PAIR_KEYS = ["dataset", "fold"]

# ── Deduplicação ───────────────────────────────────────────────────────────
#
# experiment_id é a chave canônica (preferencial).
# NAT_DEDUP_KEYS é o fallback quando experiment_id está ausente.
# "algorithm" incluído explicitamente para evitar colisão VQC vs QKernel
# com mesmo dataset/fold/machine.
NAT_DEDUP_KEYS = [
    "dataset", "algorithm", "encoding", "machine", "fold",
]

# ── Parâmetros estatísticos ────────────────────────────────────────────────
ALPHA              = 0.05   # nível de significância
BALANCE_RATIO_WARN = 3.0    # razão max/min grupos antes de avisar
ELAPSED_TOL        = 300.0    # tolerância (s) para validação elapsed vs parciais
                             # 5 min — experimentos quânticos têm overhead de serialização(horas)

# ── Separadores de relatório ──────────────────────────────────────────────
SEP  = "=" * 78
SEP2 = "-" * 78

# ── Escalabilidade QKernel ─────────────────────────────────────────────────
#
# Parâmetros para projeção O(n²) em scalability.py
# n_train observado nos experimentos (subamostra breast_cancer)
QKERNEL_BC_N_TRAIN_OBSERVED = 200
QKERNEL_BC_N_TRAIN_FULL     = 456   # n_train_used
QKERNEL_SHOTS               = 512
