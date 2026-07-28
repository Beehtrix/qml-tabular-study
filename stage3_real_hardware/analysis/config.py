"""
config.py — Constantes globais da Etapa 3
==========================================
"""

# ── Arquivos ───────────────────────────────────────────────────────────────
JSON_GLOB     = "*.json"
JSON_GLOB_ALL = "*.json"

# ── Mapeamentos canônicos (noise_type dos JSONs) ──────────────────────────
KNOWN_BACKENDS = {
    "fake_brisbane_full_test",
    "fake_marrakesh_full_test",
    "ibm_real",
}

BACKEND_ORDER = [
    "fake_brisbane_full_test",
    "fake_marrakesh_full_test",
    "ibm_real",
]

BACKEND_LABELS = {
    "fake_brisbane_full_test":  "FakeBrisbane (sim.)",
    "fake_marrakesh_full_test": "FakeMarrakesh (sim.)",
    "ibm_real":                 "IBM Marrakesh (real)",
}

# ── Campos de decision scores ──────────────────────────────────────────────
SCORE_FIELD_FAKE         = "decision_scores"
SCORE_FIELD_REAL         = "decision_scores_real"
BASELINE_SUBDICT         = "baseline_fake_marrakesh"
SCORE_FIELD_FAKE_IN_REAL = "decision_scores_fake"

# ── Validação de metadados ─────────────────────────────────────────────────
TARGET_DATASET   = "wine"
TARGET_FOLD      = 0
TARGET_ENCODING  = "origb"
TARGET_ALGORITHM = "VQC"

# ── Tolerância elapsed (s) ────────────────────────────────────────────────
ELAPSED_TOL = 60.0

# ── Custo quântico — colunas opcionais ────────────────────────────────────
QUANTUM_COST_COLS_OPTIONAL = [
    "cost_quantum_circuit_shots",
    "cost_quantum_training",
    "cost_theoretical_volume",
]

# ── Deduplicação ──────────────────────────────────────────────────────────
NAT_DEDUP_KEYS      = ["experiment_id"]
FALLBACK_DEDUP_KEYS = ["noise_type", "machine", "dataset", "fold"]

# ── Metadados experimentais ────────────────────────────────────────────────
KNOWN_MACHINES = ("nitro", "ibm_marrakesh")
ALGORITHM      = "VQC"
ENCODING       = "origb"
DATASET        = "wine"
FOLD           = 0
N_QUBITS       = 4
N_LAYERS       = 2
N_PARAMS       = 24
CIRCUIT_DEPTH  = 9
SHOTS          = 512
KNOWN_DATASETS = ("wine",)

# ── Separadores ──────────────────────────────────────────────────────────
SEP  = "=" * 78
SEP2 = "-" * 78
