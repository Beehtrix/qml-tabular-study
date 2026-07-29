"""
svm_classical_baseline_v3.py — TCC QML | BASELINE CLÁSSICO | SVM-RBF + SVM-Linear
================================================================================
Baseline clássico para comparação direta com QKernel e VQC (encB v5).

MUDANÇAS EM RELAÇÃO À v2:
──────────────────────────

  [FIX-C3] Análise de custo em 3 níveis — padronização Pareto AUC × custo
            v2 registrava apenas tempos. v3 adiciona três métricas de custo
            por fold, alinhadas com a metodologia do TCC:

            NÍVEL 1 — Custo Real Observado (E = t × P_TDP)
              cost_real_joules = time_total_fold_sec × CPU_TDP_WATTS
              Onde P_TDP = 45 W (Intel Core i5-10300H, TDP oficial Intel).
              Referência: consumo térmico projetado, usado como proxy
              conservador de consumo computacional.
              papers de comparação clássico × quântico (Schuld et al., 2021;
              Benedetti et al., 2019).
              NOTA METODOLÓGICA: P_TDP representa o consumo máximo sustentado
              da CPU. O custo real pode ser menor dependendo da carga efetiva,
              mas P_TDP é o valor conservador e mais comparável entre hardware.

            NÍVEL 2 — Custo Quântico Projetado (circuit_calls × shots)
              cost_quantum_circuit_shots = 0   ← SVM não executa circuitos
              Por definição: SVM clássico não depende de backend quântico,
              não usa shots e não executa nenhum circuito paramétrico.
              Função como baseline clássico mínimo e referência Pareto de
              custo quântico — âncora inferior do eixo de custo quântico.
              SHOTS = 512 (limite prático para QKernel O(n²) em simulação
              local; breast_cancer gera ≈33.8M execuções com 512 shots).

            NÍVEL 3 — Custo Teórico / Circuit Volume (calls × depth × qubits)
              cost_theoretical_volume = 0   ← SVM não tem circuito
              Proxy de circuit volume, métrica estabelecida para hardware NISQ
              (Nielsen & Chuang, 2010; Cerezo et al., 2021). O produto
              circuit_calls × depth × qubits é proporcional ao volume total
              de decoerência acumulada no circuito — quanto maior, mais o
              ruído NISQ degrada o resultado. SVM = 0 confirma ausência de
              qualquer custo de decoerência, funcionando como referência
              Pareto mínima também nesse eixo.

  [FIX-C4] Log-normalização dos 3 eixos de custo para análise Pareto
            Os três custos têm escalas com distribuição assimétrica:
              cost_quantum_circuit_shots : O(n²) para QKernel → explode
              cost_real_joules           : depende de hardware/paralelismo
              cost_theoretical_volume    : quase linear
            Normalização min-max direta "achataria" diferenças reais.
            Solução: log-normalização antes do min-max (Géron, 2019):
              custo' = log(1 + custo)     [np.log1p — estável em custo=0]
              custo_norm = (custo' - min) / (max - min)
            Campos gerados: cost_*_log_norm (calculados sobre todos os folds
            ao final do pipeline — os valores brutos são preservados).

  [FIX-C5] time_total_fold_sec adicionado
            Soma de time_preprocess_sec + time_train_sec + time_predict_sec
            por fold. Base para o custo real (E = time_total_fold_sec × P_TDP).

MUDANÇAS EM RELAÇÃO À v1 (mantidas de v2):
──────────────────────────────────────────
  [FIX-C1] Métricas de tempo: time_preprocess_sec, time_train_sec, time_predict_sec
  [FIX-C2] train_accuracy e train_auc para tabela diagnóstica completa

Consistência garantida com qml_nitro_qkernel_brisbane_v2.py e VQC encB v5:
  • Mesmos datasets, load_dataset(), preprocess(), folds, seeds
  • SVC_C = 1.0, N_FEATURES = 4, CV_FOLDS = 5, random_state=42
  • CPU_TDP_WATTS = 45.0, SHOTS = 512 — declarar no TCC

Referências:
  - Cortes & Vapnik, "Support-vector networks", Machine Learning 20, 273–297 (1995)
  - Platt, "Probabilistic outputs for support vector machines" (1999)
  - Fawcett, "An introduction to ROC analysis", Pattern Recognition Letters (2006)
  - Nielsen & Chuang, "Quantum Computation and Quantum Information" (2010)
  - Schuld et al., "Supervised quantum machine learning models are kernel methods" (2021)
  - Cerezo et al., "Variational quantum algorithms", Nature Reviews Physics (2021)
  - Géron, "Hands-On Machine Learning", 2nd ed., O'Reilly (2019)

Uso:
  python3 svm_classical_baseline_v3.py
"""

import hashlib, json, sys, time, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ── Configurações — espelho exato dos scripts quânticos ───────────────────────
MACHINE    = "classical"
N_FEATURES = 4        # mesmo N_QUBITS dos experimentos quânticos
SVC_C      = 1.0      # mesmo SVC_C do QKernel — comparação justa
CV_FOLDS   = 5        # mesmo StratifiedKFold
NOISE_TAG  = "none"   # sem ruído — declarar no TCC como diferença estrutural

# [FIX-C3] Parâmetros de custo — declarar no capítulo de Metodologia do TCC
# P_TDP: Intel Core i5-10300H, TDP oficial Intel série H = 45 W
# Fórmula: E = t × P_TDP  (energia em Joules = segundos × Watts)
CPU_TDP_WATTS = 45.0

# SHOTS: limite prático para QKernel O(n²) em simulação local
# breast_cancer → n_train ≈ 364 → 364²/2 × 512 ≈ 33.8M execuções
# Valor espelhado nos scripts QKernel e VQC para comparação justa
SHOTS = 512

KERNELS = ["rbf", "linear"]

DATASETS = {
    "iris":          lambda: load_iris(return_X_y=True),
    "wine":          lambda: load_wine(return_X_y=True),
    "breast_cancer": lambda: load_breast_cancer(return_X_y=True),
}


# ── Seed — esquema idêntico ao QKernel e VQC ─────────────────────────────────

def make_seed(ds_name: str, algorithm: str, fold: int) -> int:
    key = f"{ds_name}|{algorithm}|{NOISE_TAG}|{fold}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


# ── Dataset — idêntico ao QKernel e VQC ──────────────────────────────────────

def load_dataset(name: str):
    X, y = DATASETS[name]()
    X, y = np.array(X), np.array(y)
    if len(np.unique(y)) > 2:
        mask = np.isin(y, [0, 1])
        X, y = X[mask], y[mask]
        y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento — idêntico ao QKernel e VQC ────────────────────────────

def preprocess(X_train, X_test, y_train):
    """
    Pipeline exato do preprocess() dos scripts quânticos:
      StandardScaler → SelectKBest(f_classif, k=N_FEATURES) → MinMaxScaler([0, π])
    Fit sempre exclusivo no treino — sem data leakage.
    """
    std     = StandardScaler()
    X_train = std.fit_transform(X_train)
    X_test  = std.transform(X_test)

    if X_train.shape[1] > N_FEATURES:
        selector = SelectKBest(f_classif, k=N_FEATURES)
        X_train  = selector.fit_transform(X_train, y_train)
        X_test   = selector.transform(X_test)

    mms     = MinMaxScaler(feature_range=(0, np.pi))
    X_train = mms.fit_transform(X_train)
    X_test  = mms.transform(X_test)

    return X_train, X_test


# ── Log-normalização dos custos — [FIX-C4] ───────────────────────────────────

def compute_log_normalized_costs(results: list) -> list:
    """
    Log-normalização dos 3 eixos de custo para análise Pareto.

    [FIX-C4] Necessário porque as escalas são heterogêneas e assimétricas:
      - cost_quantum_circuit_shots : O(n²) para QKernel → explode sem log
      - cost_real_joules           : depende de hardware e paralelismo
      - cost_theoretical_volume    : quase linear → comprimido sem log

    Fórmula (Géron, 2019):
      custo'     = log(1 + custo)          np.log1p — estável quando custo=0
      custo_norm = (custo' - min) / (max - min)

    Caso min == max (e.g. SVM com todos os custos quânticos = 0):
      custo_norm = 0.0 para todos — correto, sem divisão por zero.

    Os valores brutos são preservados. Campos gerados com sufixo _log_norm
    são calculados sobre TODOS os folds do pipeline (não por fold isolado),
    garantindo que a normalização seja global e comparável entre modelos.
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


# ── SVM clássico ──────────────────────────────────────────────────────────────

def run_svm(X_train, X_test, y_train, y_test,
            kernel: str, seed: int, time_prep: float) -> dict:
    """
    SVC com kernel RBF ou Linear.

    [FIX-C1] Timers com perf_counter() — consistência com VQC v5.
    [FIX-C2] train_accuracy e train_auc para tabela diagnóstica completa.
    [FIX-C3] 3 níveis de custo:
               Nível 1 — E = time_total_fold_sec × P_TDP  (custo real, Joules)
               Nível 2 — circuit_calls × SHOTS = 0        (SVM sem circuitos)
               Nível 3 — calls × depth × qubits = 0       (SVM sem circuit volume)

    [FIX-C3] Por que SVM = 0 nos custos quânticos (Níveis 2 e 3):
      O SVM clássico não executa nenhum circuito quântico, não depende de
      backend quântico e não consome shots. Portanto:
        - cost_quantum_circuit_shots  = 0  (sem circuit_calls, sem shots)
        - cost_theoretical_volume     = 0  (sem depth, sem qubits)
      Isso posiciona o SVM como baseline clássico mínimo e referência Pareto
      inferior no eixo de custo quântico — comparação justa com QKernel e VQC
      que obrigatoriamente têm circuit_calls > 0.

    Nota sobre semântica dos scores:
      • decision_scores  : distância ao hiperplano, ℝ irrestrito — diferente
                           do VQC (expval ∈ [-1,+1]) e QKernel (espaço kernel
                           pré-computado). Comparação direta de valores brutos inválida.
      • y_proba_class1   : Platt scaling — calibrado. VQC usa sigmoid não calibrado.
      • auc e train_auc  : comparação válida por ranking (Fawcett 2006).
    """
    svc = SVC(
        kernel=kernel,
        C=SVC_C,
        random_state=seed,
        probability=True,   # Platt scaling — para predict_proba e auc
    )

    # [FIX-C1] Timer de treino com perf_counter()
    t_train = time.perf_counter()
    svc.fit(X_train, y_train)
    time_train = time.perf_counter() - t_train

    # [FIX-C2] Métricas de treino — sem custo extra de circuitos
    train_pred  = svc.predict(X_train)
    train_proba = svc.predict_proba(X_train)
    train_acc   = float(accuracy_score(y_train, train_pred))
    try:
        train_auc = float(roc_auc_score(y_train, train_proba[:, 1]))
    except ValueError:
        train_auc = None

    # [FIX-C1] Timer de predição com perf_counter()
    t_pred = time.perf_counter()
    y_pred       = svc.predict(X_test)
    y_proba      = svc.predict_proba(X_test)
    decision_raw = svc.decision_function(X_test)
    time_predict = time.perf_counter() - t_pred

    acc = float(accuracy_score(y_test, y_pred))
    f1  = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    try:
        auc = float(roc_auc_score(y_test, y_proba[:, 1]))
    except ValueError:
        auc = None

    # [FIX-C5] Tempo total do fold (prep + train + predict)
    # Custo Real inclui Pre processamento, treinamento e inferencia/predicao
    time_total_fold = time_prep + time_train + time_predict

    # [FIX-C3] Nível 1: E = t × P_TDP
    # P_TDP = CPU_TDP_WATTS = 45 W (Intel Core i5-10300H, TDP oficial)
    cost_real_joules = round(time_total_fold * CPU_TDP_WATTS, 6)

    return {
        "accuracy":        acc,
        "f1":              f1,
        "auc":             auc,
        # [FIX-C2] Métricas de treino para tabela diagnóstica
        "train_accuracy":  train_acc,
        "train_auc":       train_auc,
        "n_support_vec":   int(svc.support_vectors_.shape[0]),
        "y_test":          y_test.tolist(),
        "y_pred":          y_pred.tolist(),
        "y_proba_class1":  y_proba[:, 1].tolist(),
        "decision_scores": decision_raw.tolist(),
        # [FIX-C1] Tempos com perf_counter()
        "time_train_sec":   round(time_train, 6),
        "time_predict_sec": round(time_predict, 6),
        # [FIX-C5] Tempo total do fold
        "time_total_fold_sec": round(time_total_fold, 6),
        # [FIX-C3] Nível 1 — Custo Real: E = time_total_fold_sec × P_TDP
        "cost_real_joules": cost_real_joules,
        # [FIX-C3] Nível 2 — Custo Quântico Projetado: circuit_calls × SHOTS
        # SVM = 0: não executa circuitos, não usa shots, sem backend quântico.
        # Âncora inferior do eixo de custo quântico na fronteira de Pareto.
        "cost_quantum_circuit_shots": 0,
        # [FIX-C3] Nível 2.5 — Custo de Treinamento Quântico
        # SVM = 0: não possui otimização variacional nem parameter-shift.
        "cost_quantum_training": 0,
        # [FIX-C3] Nível 3 — Custo Teórico / Circuit Volume: calls × depth × qubits
        # Proxy de circuit volume (Nielsen & Chuang, 2010; Cerezo et al., 2021).
        # SVM = 0: sem circuito paramétrico, sem decoerência acumulada.
        # Âncora inferior do eixo de circuit volume na fronteira de Pareto.
        "cost_theoretical_volume": 0,
    }


# ── Orquestrador ──────────────────────────────────────────────────────────────

def run_experiment(ds_name: str, kernel: str, fold: int,
                   tr: list, te: list) -> dict:
    algorithm = f"SVM_{kernel.upper()}"
    seed      = make_seed(ds_name, algorithm, fold)

    X, y = load_dataset(ds_name)
    X_train = X[np.array(tr)]
    X_test  = X[np.array(te)]
    y_train = y[np.array(tr)]
    y_test  = y[np.array(te)]

    # [FIX-C1] Timer de pré-processamento com perf_counter()
    t_prep = time.perf_counter()
    X_train, X_test = preprocess(X_train, X_test, y_train)
    time_prep = time.perf_counter() - t_prep

    t0 = time.perf_counter()
    try:
        # [FIX-C5] time_prep passado para run_svm() — necessário para time_total_fold
        metrics = run_svm(X_train, X_test, y_train, y_test, kernel, seed, time_prep)
        metrics["error"] = None
    except Exception as exc:
        metrics = {
            "accuracy": None, "f1": None, "auc": None,
            "train_accuracy": None, "train_auc": None,
            "n_support_vec": None,
            "y_test": None, "y_pred": None,
            "y_proba_class1": None, "decision_scores": None,
            "time_train_sec": None, "time_predict_sec": None,
            "time_total_fold_sec": None,
            "cost_real_joules": None,
            "cost_quantum_circuit_shots": None,
            "cost_theoretical_volume": None,
            "error": str(exc),
        }
        print(f"[ERRO] {ds_name}/{kernel}/fold={fold}: {exc}", file=sys.stderr)

    return {
        "experiment_id":       str(uuid.uuid4())[:8],
        "machine":             MACHINE,
        "encoding":            f"SVM_{kernel.upper()}",
        "prep":                "qu_prep",
        "noise_type":          NOISE_TAG,
        "noise_level":         None,
        "backend_info":        {"backend_name": "classical", "noise_tag": NOISE_TAG},
        "n_features":          N_FEATURES,
        "svc_C":               SVC_C,
        "kernel":              kernel,
        "seed":                seed,
        # [FIX-C3] Parâmetros de custo — rastreabilidade metodológica
        "cpu_tdp_watts":       CPU_TDP_WATTS,
        "shots_reference":     SHOTS,
        "timestamp":           datetime.now().isoformat(),
        "dataset":             ds_name,
        "algorithm":           algorithm,
        "algo_type":           "classical",
        "fold":                fold,
        "elapsed_sec":         round(time.perf_counter() - t0, 6),
        # [FIX-C1] Tempo de pré-processamento — mesmo campo do VQC v5
        "time_preprocess_sec": round(time_prep, 6),
        # breast_cancer: 455 amostras completas (vs 200 do QKernel — custo O(n²))
        # Vantagem estrutural do baseline clássico — declarar no TCC.
        "n_train_used":        len(X_train),
        "n_test_used":         len(X_test),
        **metrics,
    }


def run_pipeline():
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for ds_name in DATASETS:
        X, y = load_dataset(ds_name)
        skf  = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            for kernel in KERNELS:
                tasks.append((ds_name, kernel, fold_idx, tr.tolist(), te.tolist()))

    total = len(tasks)
    print(f"🚀 Baseline Clássico v3 | SVM-RBF + SVM-Linear")
    print(f"   {total} experimentos (3 datasets × 2 kernels × {CV_FOLDS} folds)")
    print(f"   Preprocessamento: StandardScaler → SelectKBest(k={N_FEATURES}) → MinMaxScaler([0,π])")
    print(f"   SVC_C={SVC_C} | sem tuning — espelho do QKernel")
    print(f"   Timers: perf_counter() — consistente com VQC v5")
    print(f"   Custo real: E = t × P_TDP | P_TDP={CPU_TDP_WATTS}W (i5-10300H, TDP oficial)")
    print(f"   Custo quântico projetado: circuit_calls × SHOTS={SHOTS} | SVM=0 (sem circuitos)")
    print(f"   Custo teórico (circuit volume): calls × depth × qubits | SVM=0 (sem circuito)")
    print(f"   Log-normalização: log(1+x) → min-max | aplicada ao final sobre todos os folds\n")

    all_results = []
    done        = 0
    t_pipeline  = time.time()   # wall-clock para total — intencional (igual ao VQC)

    for task in tasks:
        result = run_experiment(*task)
        all_results.append(result)
        done += 1
        acc      = f"{result['accuracy']:.4f}"      if result.get("accuracy")      is not None else "ERRO"
        auc      = f"{result['auc']:.4f}"           if result.get("auc")           is not None else "N/A"
        tr_acc   = f"{result.get('train_accuracy', 0):.4f}" if result.get("train_accuracy") is not None else "?"
        tr_auc   = f"{result.get('train_auc', 0):.4f}"     if result.get("train_auc")     is not None else "?"
        gap_acc  = (result.get("train_accuracy") or 0) - (result.get("accuracy") or 0)
        gap_flag = " ⚠️ overfit?" if gap_acc > 0.1 else ""
        cost_j   = f"{result.get('cost_real_joules', 0):.4f}J" if result.get("cost_real_joules") is not None else "?"
        print(
            f"[{done:>2}/{total}] {result['dataset']:<14} {result['kernel']:<6} "
            f"fold={result['fold']}  acc={acc} (train={tr_acc}{gap_flag})  "
            f"auc={auc} (train_auc={tr_auc})  "
            f"n_sv={result.get('n_support_vec','?')}  "
            f"t_total={result.get('time_total_fold_sec','?')}s  "
            f"E={cost_j}  "
            f"Q_shots=0  Vol=0",
            flush=True,
        )

    # [FIX-C4] Log-normalização global — aplicada após todos os folds
    all_results = compute_log_normalized_costs(all_results)

    # Resumo por dataset e kernel — com tabela diagnóstica e custos
    print("\n── Resumo ───────────────────────────────────────────────────────")
    for ds_name in DATASETS:
        for kernel in KERNELS:
            exps = [r for r in all_results
                    if r["dataset"] == ds_name and r["kernel"] == kernel
                    and r.get("accuracy") is not None]
            if not exps:
                continue
            accs    = [r["accuracy"]           for r in exps]
            aucs    = [r["auc"]                for r in exps if r.get("auc")           is not None]
            tatrs   = [r["train_accuracy"]     for r in exps if r.get("train_accuracy") is not None]
            taucs   = [r["train_auc"]          for r in exps if r.get("train_auc")     is not None]
            t_train = [r["time_train_sec"]     for r in exps if r.get("time_train_sec") is not None]
            t_pred  = [r["time_predict_sec"]   for r in exps if r.get("time_predict_sec") is not None]
            t_total = [r["time_total_fold_sec"] for r in exps if r.get("time_total_fold_sec") is not None]
            c_real  = [r["cost_real_joules"]   for r in exps if r.get("cost_real_joules") is not None]
            gap_acc = np.mean(tatrs) - np.mean(accs) if tatrs else None
            gap_auc = np.mean(taucs) - np.mean(aucs) if taucs and aucs else None
            flag    = " ⚠️ overfit?" if gap_acc and gap_acc > 0.1 else " ✅"
            print(
                f"  {ds_name:<14} SVM-{kernel.upper():<6}  "
                f"acc={np.mean(accs):.4f}±{np.std(accs):.4f} (train={np.mean(tatrs):.4f} gap={gap_acc:+.4f}{flag})  "
                f"auc={np.mean(aucs):.4f}±{np.std(aucs):.4f} (train={np.mean(taucs):.4f} gap={gap_auc:+.4f})"
            )
            if t_train:
                print(
                    f"    t_train={np.mean(t_train)*1000:.2f}ms ± {np.std(t_train)*1000:.2f}ms  "
                    f"t_pred={np.mean(t_pred)*1000:.2f}ms ± {np.std(t_pred)*1000:.2f}ms  "
                    f"t_total={np.mean(t_total)*1000:.2f}ms"
                )
            if c_real:
                print(
                    f"    E(real)={np.mean(c_real)*1000:.4f}mJ ± {np.std(c_real)*1000:.4f}mJ  "
                    f"[P_TDP={CPU_TDP_WATTS}W]  Q_shots=0  Vol=0  (SVM sem circuitos)"
                )

    # [FIX-C4] Resumo Pareto — custos log-normalizados
    print("\n── Custos log-normalizados (base Pareto AUC × custo) ────────────")
    print(f"  {'Dataset':<14} {'Kernel':<10} {'AUC':>6}  {'Cost_Real':>10}  {'Cost_Q':>10}  {'Cost_Vol':>10}")
    print(f"  {'':─<14} {'':─<10} {'':─>6}  {'(log-norm)':>10}  {'(log-norm)':>10}  {'(log-norm)':>10}")
    for ds_name in DATASETS:
        for kernel in KERNELS:
            exps = [r for r in all_results
                    if r["dataset"] == ds_name and r["kernel"] == kernel
                    and r.get("auc") is not None]
            if not exps:
                continue
            print(
                f"  {ds_name:<14} SVM-{kernel.upper():<6} "
                f"{np.mean([r['auc'] for r in exps]):>6.4f}  "
                f"{np.mean([r['cost_real_joules_log_norm'] for r in exps]):>10.4f}  "
                f"{np.mean([r['cost_quantum_circuit_shots_log_norm'] for r in exps]):>10.4f}  "
                f"{np.mean([r['cost_theoretical_volume_log_norm'] for r in exps]):>10.4f}"
            )
    print(f"\n  Nota: cost_Q e cost_Vol = 0.0 para SVM por design.")
    print(f"        Log-norm global calculada sobre todos os folds do pipeline.")
    print(f"        Para análise Pareto completa, combinar com resultados QKernel e VQC.")

    # Tabela diagnóstica de referência (mesma do VQC v5)
    print("\nTabela diagnóstica (train_acc / test_acc / train_auc / test_auc):")
    print("  ↑ ↑ ↑ ↑ → aprendizado real")
    print("  ↑ ↓ ↑ ↓ → overfitting")
    print("  ↓ ↓ ↓ ↓ → não convergiu")
    print("  ↓ ↓ ↑ ↑ → threshold bias (n/a para SVM — hiperplano fixo)")

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    for kernel in KERNELS:
        subset = [r for r in all_results if r["kernel"] == kernel]
        out = results_dir / f"results_classical_SVM_{kernel.upper()}_v3_{ts}.json"
        with open(out, "w") as f:
            json.dump(subset, f, indent=2, ensure_ascii=False)
        print(f"✅ Salvo em: {out}  ({len(subset)} registros)")
    print(f"   Tempo total (wall-clock sequencial): {time.time() - t_pipeline:.3f}s")
    print(f"   Total de experimentos: {len(all_results)} ({len(KERNELS)} arquivos × {len(all_results)//len(KERNELS)} registros cada)")


if __name__ == "__main__":
    run_pipeline()
