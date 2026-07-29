"""
vqc_encB_sskmm.py — TCC QML | Etapa 1
  Encoding : encB — RX+RZ com re-upload
  Prep     : SSKMM — StandardScaler → SelectKBest(k=n_qubits) → MinMaxScaler([0, π])

Uso:
  python vqc_encB_sskmm.py --config configs/machine_mac.yaml
  python vqc_encB_sskmm.py --config configs/machine_nitro.yaml
"""

import argparse
import hashlib
import json
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

try:
    import pennylane as qml
    from pennylane import numpy as pnp
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False
    print("[WARN] PennyLane não instalado.")


# ── Config via CLI ─────────────────────────────────────────────────────────────

def load_config() -> dict:
    parser = argparse.ArgumentParser(
        description="VQC Etapa 1 — encB (RX+RZ com re-upload) + SSKMM"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Caminho para o YAML de configuração da máquina "
             "(ex: configs/machine_mac.yaml)",
    )
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── Constantes de experimento (fixas para este script) ────────────────────────

ENCODING     = "encB"         # RX+RZ com re-upload
PREP         = "qu_prep"      # StandardScaler → SelectKBest → MinMaxScaler([0, π])
N_LAYERS     = 2
EPOCHS       = 20
LR           = 0.1
BACKEND      = "default.mixed"
NOISE_LEVELS = [0.0, 0.001, 0.005, 0.01, 0.05]
CV_FOLDS     = 5

DATASETS = {
    "iris":          lambda: load_iris(return_X_y=True),
    "wine":          lambda: load_wine(return_X_y=True),
    "breast_cancer": lambda: load_breast_cancer(return_X_y=True),
}

CLASSICAL_MODELS = {
    "SVM":                lambda seed: SVC(kernel="rbf", C=1.0, random_state=seed),
    "RandomForest":       lambda seed: RandomForestClassifier(n_estimators=100, random_state=seed),
    "LogisticRegression": lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
}


# ── Seed determinística ────────────────────────────────────────────────────────

def make_seed(ds_name: str, algorithm: str, noise_level: float, fold: int) -> int:
    """
    Seed reproduzível por experimento — derivada de MD5 parametrizado
    por dataset, algoritmo, nível de ruído e fold (Equação 24 do TCC).
    Garante invariância entre plataformas e execuções.
    """
    key = f"{ds_name}|{algorithm}|{noise_level}|{fold}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_dataset(name: str):
    """
    Carrega e binariza o dataset.
    Iris  (50/50/50): descarta classe 2 → 100 amostras balanceadas (50/50).
    Wine  (59/71/48): descarta classe 2 → 130 amostras (59/71).
    Breast Cancer: originalmente binário, sem alteração.
    """
    X, y = DATASETS[name]()
    X, y = np.array(X), np.array(y)
    if len(np.unique(y)) > 2:
        mask = np.isin(y, [0, 1])
        X, y = X[mask], y[mask]
        y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento SSKMM ───────────────────────────────────────────────────

def preprocess(X_train, X_test, y_train, n_qubits: int):
    """
    Pipeline SSKMM (Seção b.1 do TCC):
      1. StandardScaler: média 0, variância 1 — remove diferenças de escala
         entre features antes da seleção estatística.
      2. SelectKBest(f_classif, k=n_qubits): seleciona os k atributos mais
         relevantes pelo critério ANOVA F-value. Fit com y_train do treino
         — sem data leakage.
      3. MinMaxScaler([0, π]): mapeia para intervalo de rotação das gates.

    A etapa de seleção reduz a dimensionalidade para exatamente n_qubits
    features, garantindo alinhamento com o número de qubits disponíveis.
    """
    # 1. StandardScaler
    std     = StandardScaler()
    X_train = std.fit_transform(X_train)
    X_test  = std.transform(X_test)

    # 2. SelectKBest — só reduz se necessário
    if X_train.shape[1] > n_qubits:
        selector = SelectKBest(f_classif, k=n_qubits)
        X_train  = selector.fit_transform(X_train, y_train)
        X_test   = selector.transform(X_test)

    # 3. MinMaxScaler([0, π])
    mms     = MinMaxScaler(feature_range=(0, np.pi))
    X_train = mms.fit_transform(X_train)
    X_test  = mms.transform(X_test)

    return X_train, X_test


# ── Modelos clássicos ──────────────────────────────────────────────────────────

def run_classical(algorithm, X_train, X_test, y_train, y_test, seed) -> dict:
    model = CLASSICAL_MODELS[algorithm](seed)

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    time_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    time_predict = time.perf_counter() - t0

    return {
        "accuracy":          float(accuracy_score(y_test, y_pred)),
        "f1":                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "time_train_sec":    round(time_train, 4),
        "time_predict_sec":  round(time_predict, 4),
    }


# ── Circuito VQC ──────────────────────────────────────────────────────────────

def _build_circuit(noise_level: float, n_qubits: int):
    """
    Encoding encB: RX(x_i) + RZ(x_{i+1 mod d}) reinseridos no início de
    cada camada variacional (re-upload, Equação 12 do TCC).

    Re-upload aumenta a expressividade do circuito ao reinjetar os dados
    clássicos entre camadas treináveis (Pérez-Salinas et al., 2020).
    Aumenta a profundidade efetiva do circuito em relação ao encoding orig.

    Ansatz: CNOT em cadeia (ladder) + Rot(φ,θ,ω) = RZ·RY·RZ por qubit,
    cobrindo SU(2) completo com 3 parâmetros por qubit por camada.

    Saída: expval(PauliZ(0)) ∈ [−1, +1].

    Canal depolarizante (Equação 21 do TCC) inserido após cada gate
    quando noise_level > 0.
    """
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x, weights):
        for layer in range(N_LAYERS):
            # Encoding com re-upload — reinserido no início de cada camada
            for i in range(n_qubits):
                qml.RX(x[i % len(x)], wires=i)
                if noise_level > 0.0:
                    qml.DepolarizingChannel(noise_level, wires=i)
                qml.RZ(x[(i + 1) % len(x)], wires=i)   # encB usa RZ (não RY)
                if noise_level > 0.0:
                    qml.DepolarizingChannel(noise_level, wires=i)

            # Emaranhamento: CNOT em cadeia (ladder)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                if noise_level > 0.0:
                    qml.DepolarizingChannel(noise_level, wires=i)

            # Rotações treináveis: Rot = RZ(ω)·RY(θ)·RZ(φ) — parametrização SU(2)
            for i in range(n_qubits):
                qml.Rot(weights[layer, i, 0],
                        weights[layer, i, 1],
                        weights[layer, i, 2],
                        wires=i)
                if noise_level > 0.0:
                    qml.DepolarizingChannel(noise_level, wires=i)

        return qml.expval(qml.PauliZ(0))

    return circuit


def run_quantum(X_train, X_test, y_train, y_test,
                noise_level: float, n_qubits: int, seed: int) -> dict:
    if not PENNYLANE_AVAILABLE:
        return {"accuracy": None, "f1": None, "error": "PennyLane indisponível"}

    circuit = _build_circuit(noise_level, n_qubits)

    rng     = np.random.default_rng(seed)
    weights = pnp.array(
        rng.uniform(0, 2 * np.pi, size=(N_LAYERS, n_qubits, 3)),
        requires_grad=True,
    )
    weights_before = np.array(weights).copy()

    # Labels {-1, +1} — compatível com MSE sobre expval(PauliZ) (Equação 30 do TCC)
    y_pm  = np.where(y_train == 1, 1.0, -1.0)
    BATCH = min(16, len(X_train))

    def cost(w, X_s, y_s):
        preds = pnp.stack([circuit(np.array(x, dtype=np.float64), w) for x in X_s])
        return pnp.mean((preds - y_s) ** 2)

    opt     = qml.AdamOptimizer(stepsize=LR)
    t_train = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        idx     = rng.choice(len(X_train), BATCH, replace=False)
        X_s     = np.array(X_train[idx], dtype=np.float64)
        y_s     = np.array(y_pm[idx],    dtype=np.float64)
        cost_fn = lambda w: cost(w, X_s, y_s)
        weights, cost_val = opt.step_and_cost(cost_fn, weights)
        if epoch % 5 == 0:
            print(f"    epoch {epoch:>3}/{EPOCHS}  cost={float(cost_val):.4f}", flush=True)

    time_train    = time.perf_counter() - t_train
    weights_after = np.array(weights).copy()
    changed       = not np.allclose(weights_before, weights_after)
    delta         = float(np.abs(weights_after - weights_before).mean())
    print(f"    weights mudaram: {changed}  |  delta médio: {delta:.4f}", flush=True)

    t0    = time.perf_counter()
    raw   = np.array([float(circuit(np.array(x, dtype=np.float64), weights)) for x in X_test])
    time_predict = time.perf_counter() - t0

    # Limiar de decisão: sinal de expval(Z) → classe {0, 1}
    y_pred = (raw > 0.0).astype(int)

    return {
        "accuracy":           float(accuracy_score(y_test, y_pred)),
        "f1":                 float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "weights_changed":    changed,
        "weights_delta_mean": delta,
        "time_train_sec":     round(time_train, 4),
        "time_predict_sec":   round(time_predict, 4),
    }


# ── Experimento único ──────────────────────────────────────────────────────────

def run_experiment(ds_name, algorithm, noise_level, fold, tr, te, n_qubits) -> dict:
    seed   = make_seed(ds_name, algorithm, noise_level, fold)
    tr, te = np.array(tr), np.array(te)

    t0     = time.perf_counter()
    t_prep = time.perf_counter()
    X, y            = load_dataset(ds_name)
    X_train, X_test = preprocess(X[tr], X[te], y[tr], n_qubits)
    y_train, y_test = y[tr], y[te]
    time_prep       = time.perf_counter() - t_prep

    try:
        if algorithm in CLASSICAL_MODELS:
            metrics   = run_classical(algorithm, X_train, X_test, y_train, y_test, seed)
            algo_type = "classical"
        else:
            metrics   = run_quantum(X_train, X_test, y_train, y_test,
                                    noise_level, n_qubits, seed)
            algo_type = "quantum"
    except Exception as exc:
        import traceback
        traceback.print_exc()
        metrics   = {"accuracy": None, "f1": None, "error": str(exc)}
        algo_type = "classical" if algorithm in CLASSICAL_MODELS else "quantum"
        print(f"[ERRO] {ds_name}/{algorithm}/noise={noise_level}/fold={fold}: {exc}",
              file=sys.stderr, flush=True)

    return {
        "experiment_id":       str(uuid.uuid4())[:8],
        "encoding":            ENCODING,
        "prep":                PREP,
        "n_qubits":            n_qubits,
        "n_layers":            N_LAYERS   if algo_type == "quantum" else None,
        "epochs":              EPOCHS     if algo_type == "quantum" else None,
        "seed":                seed,
        "timestamp":           datetime.now().isoformat(),
        "dataset":             ds_name,
        "algorithm":           algorithm,
        "algo_type":           algo_type,
        "noise_level":         noise_level,
        "fold":                fold,
        "elapsed_sec":         round(time.perf_counter() - t0, 3),
        "time_preprocess_sec": round(time_prep, 4),
        **metrics,
    }


# ── Pipeline principal ─────────────────────────────────────────────────────────

def run_pipeline(cfg: dict):
    machine     = cfg["machine"]
    n_qubits    = cfg["n_qubits"]
    max_workers = cfg["max_workers"]

    algorithms  = list(CLASSICAL_MODELS.keys()) + ["VQC"]
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for ds_name in DATASETS:
        X, y  = load_dataset(ds_name)
        skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        folds = list(skf.split(X, y))
        for noise in NOISE_LEVELS:
            for algo in algorithms:
                for fold_idx, (tr, te) in enumerate(folds):
                    tasks.append((ds_name, algo, noise, fold_idx, tr, te, n_qubits))

    total = len(tasks)
    print(f"🚀 {machine} | {n_qubits}q | encoding={ENCODING} | prep={PREP} | "
          f"workers={max_workers} | experimentos={total}", flush=True)

    all_results = []
    done        = 0
    t_pipeline  = time.perf_counter()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_experiment, *task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            all_results.append(result)
            done += 1
            acc   = f"{result['accuracy']:.4f}" if result.get("accuracy") is not None else "ERRO"
            print(f"[{done:>4}/{total}] {result['dataset']} | {result['algorithm']} | "
                  f"noise={result['noise_level']} | fold={result['fold']} | "
                  f"acc={acc} | {result['elapsed_sec']}s | "
                  f"total={(time.perf_counter()-t_pipeline)/3600:.2f}h", flush=True)

    out = results_dir / (
        f"results_{machine}_{ENCODING}_{PREP}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Salvo em: {out}")
    print(f"   Tempo total: {(time.perf_counter()-t_pipeline)/3600:.2f}h")


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    cfg = load_config()
    run_pipeline(cfg)
