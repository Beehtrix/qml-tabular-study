"""
config.py — Constantes globais e chaves de pareamento
======================================================
Todas as constantes usadas pelos outros módulos vivem aqui.
Alterar aqui propaga para todo o projeto.
"""

# ── Arquivos ───────────────────────────────────────────────────────────────
JSON_GLOB         = "results_*.json"
DEFAULT_ALGORITHM = "VQC"

# ── Valores conhecidos de encoding e prep ─────────────────────────────────
#
# Usados por detect_key (loader.py) para validar metadados dos JSONs,
# e por parse_encoding_from_key / parse_prep_from_key (utils.py) para
# identificar a configuração de cada experimento.
#
# encoding:
#   origa =  RX+RY, sem re-upload
#   origb =  RX+RZ, sem re-upload
#   enca  =  RX+RY, com re-upload
#   encb  =  RX+RZ, com re-upload
#
# prep:
#   minmax   → MinMaxScaler([0, π]) direto
#   qu_prep  → StandardScaler → SelectKBest(k=N_QUBITS) → MinMaxScaler([0, π])

KNOWN_ENCODINGS       = ("origa", "origb", "enca", "encb")
KNOWN_PREPS           = ("minmax", "qu_prep")
CLASSICAL_ALGORITHMS  = ("SVM", "RandomForest", "LogisticRegression")

# ── Configurações válidas por máquina ─────────────────────────────────────
#
# Estrutura canônica usada por loader.py e encoding_prep.py
# para garantir que todas as análises sejam organizadas por:
#
#   máquina → encoding → prep
#
# Cada máquina deve possuir exatamente as 8 combinações:
#   4 encodings × 2 preps
#
# Isso evita inferência dinâmica baseada apenas nos arquivos encontrados.
MACHINE_CONFIGS = {
    "mac": [
        ("origa", "minmax"),
        ("origa", "qu_prep"),
        ("origb", "minmax"),
        ("origb", "qu_prep"),        
        ("enca",  "minmax"),
        ("enca",  "qu_prep"),
        ("encb",  "minmax"),
        ("encb",  "qu_prep"),
    ],

    "nitro": [
        ("origa", "minmax"),
        ("origa", "qu_prep"),
        ("origb", "minmax"),        
        ("origb", "qu_prep"),
        ("enca",  "minmax"),
        ("enca",  "qu_prep"),
        ("encb",  "minmax"),
        ("encb",  "qu_prep"),
    ],

    "dell": [
        ("origa", "minmax"),
        ("origa", "qu_prep"),
        ("origb", "minmax"),        
        ("origb", "qu_prep"),
        ("enca",  "minmax"),
        ("enca",  "qu_prep"),
        ("encb",  "minmax"),
        ("encb",  "qu_prep"),
    ],

    "rpi": [
        ("origa", "minmax"),
        ("origa", "qu_prep"),
        ("origb", "minmax"),        
        ("origb", "qu_prep"),
        ("enca",  "minmax"),
        ("enca",  "qu_prep"),
        ("encb",  "minmax"),
        ("encb",  "qu_prep"),
    ],
}

# ── Chaves de pareamento ───────────────────────────────────────────────────
#
# INTER_JSON_PAIR_KEYS — testes t pareados ENTRE dois JSONs distintos.
#   Usado em: comparação de encoding (prep fixo) e prep (encoding fixo).
#
#   "seed" OMITIDO: seeds são independentes por design entre experimentos.
#   Incluir seed zeraria os pares silenciosamente no merge.
#
#   "noise_level" INCLUÍDO: VQC tem noise=0.0 e noise=0.001.
#   Comparar encodings deve ser feito sob o mesmo nível de ruído —
#   mesmo fold E mesmo canal quântico = condição comparável.
INTER_JSON_PAIR_KEYS = ["dataset", "fold", "noise_level"]

# VQC_PAIR_KEYS — testes t pareados VQC vs clássico INTRA-DataFrame.
#   Usado em: quantum_vs_classical_section.
#
#   "noise_level" OMITIDO: clássicos carregam noise_level como metadado
#   do VQC co-registrado, não como ruído aplicado a eles.
#   A estratificação por noise_level é feita ANTES do pareamento (CRÍTICO-C5).
#
#   "seed" OMITIDO: seeds independentes por algoritmo por design.
VQC_PAIR_KEYS = ["dataset", "fold"]

# ── Chave natural de deduplicação ─────────────────────────────────────────
#
# Usada como fallback em build_combined_df quando experiment_id está ausente.
#
# "seed" OMITIDO INTENCIONALMENTE: seeds são independentes por design
# (CRÍTICO-B5). Incluir seed impediria a deduplicação de registros que
# diferem apenas em seed mas representam o mesmo experimento.
NAT_DEDUP_KEYS = [
    "dataset", "algorithm", "encoding", "prep",
    "n_qubits", "machine", "fold", "noise_level",
]

# ── Campos exclusivos de registros quânticos ──────────────────────────────
#
# Presentes em algo_type=="quantum", ausentes em clássicos.
# Usados para validação e filtragem de registros VQC.
QUANTUM_ONLY_COLS = ["weights_changed", "weights_delta_mean", "n_layers", "epochs"]

# ── Métricas de tempo ─────────────────────────────────────────────────────
#
# Dicionário label → descrição legível.
# TODAS as seções que iteram sobre métricas de tempo devem usar este dict
# para garantir consistência. Não hardcode "time_train_sec" em outros módulos.
TIME_METRICS = {
    "time_preprocess_sec": "Pré-processamento (s)",
    "time_train_sec":      "Treino (s)",
    "time_predict_sec":    "Predição (s)",
    "elapsed_sec":         "Tempo total (s)",
}

# ── Separadores de relatório ──────────────────────────────────────────────
SEP  = "=" * 78
SEP2 = "-" * 78

# ── Parâmetros estatísticos ───────────────────────────────────────────────
ALPHA              = 0.05   # nível de significância nominal por teste individual.
			    # ATENÇÃO: com comparações múltiplas (N encodings × preps
			    # × datasets × métricas), aplicar correção de
			    # Benjamini-Hochberg (FDR) ou Bonferroni antes de
			    # interpretar p-valores (Dietterich, 1998).

GROUP_SIZE_RATIO_WARN = 3.0  # razão máxima entre tamanhos de grupo (n_max/n_min)
                              # usada para alertar ANOVA com grupos desiguais.
                              # Lix et al. (1996) mostram que ANOVA one-way é
                              # razoavelmente robusta até ~3× com variâncias homogêneas.

ELAPSED_TOL        = 0.05   # tolerância (s) para validação elapsed vs soma parcial.
                            # 0.05 s acomoda overhead de scheduling/GC em hardware
                            # heterogêneo (ex: RPi). Valor <0.01 gera falsos positivos
                            # em dispositivos com clock management agressivo.
