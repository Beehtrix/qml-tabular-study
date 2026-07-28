"""
qml_test_marrakesh_origB_wine_fold0.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Teste rápido — 1 fold, wine, origB (RX+RZ sem re-upload), FakeMarrakesh

Objetivo:
  Validar pipeline antes de rodar no IBM real.
  Estrutura idêntica ao qml_nitro_origB_brisbane_v6.py,
  simplificada para 1 fold e saída de diagnóstico clara.

Configuração:
  • Dataset  : wine (binarizado: classes 0 e 1)
  • Fold     : 0 (StratifiedKFold, random_state=42)
  • Qubits   : 4
  • Layers   : 2
  • Epochs   : 100
  • LR       : 0.05
  • Shots    : 512
  • Backend  : qiskit.aer + FakeMarrakesh FULL noise
  • Encoding : origB — RX+RZ sem re-upload
  • Prep     : StandardScaler → SelectKBest(k=4) → MinMaxScaler([0, π])
  • Threshold: Youden's J (calibrado no treino)
"""

import hashlib, json, time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

try:
    import pennylane as qml
    from pennylane import numpy as pnp
except ImportError:
    raise SystemExit("❌ PennyLane não instalado. pip install pennylane")

try:
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
except ImportError:
    raise SystemExit("❌ Instale: pip install qiskit qiskit-aer qiskit-ibm-runtime")


# ── Configurações ─────────────────────────────────────────────────────────────
MACHINE    = "nitro"
N_QUBITS   = 4
N_LAYERS   = 2
EPOCHS     = 100
LR         = 0.05
SHOTS      = 512
ENCODING   = "origB"
PREP       = "qu_prep"
NOISE_TAG  = "fake_marrakesh_full_test"
FOLD_IDX   = 0
CV_FOLDS   = 5
N_PARAMS   = N_LAYERS * N_QUBITS * 3   # 24
CPU_TDP_WATTS = 45.0
CALIBRATE_THRESHOLD = True


# ── Seed ──────────────────────────────────────────────────────────────────────
def make_seed(ds_name: str, fold: int) -> int:
    key = f"{ds_name}|VQC|{NOISE_TAG}|{fold}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


# ── Dataset ───────────────────────────────────────────────────────────────────
def load_wine_binary():
    X, y = load_wine(return_X_y=True)
    X, y = np.array(X), np.array(y)
    mask = np.isin(y, [0, 1])
    X, y = X[mask], y[mask]
    y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento ─────────────────────────────────────────────────────────
def preprocess(X_train, X_test, y_train):
    std     = StandardScaler()
    X_train = std.fit_transform(X_train)
    X_test  = std.transform(X_test)

    if X_train.shape[1] > N_QUBITS:
        sel     = SelectKBest(f_classif, k=N_QUBITS)
        X_train = sel.fit_transform(X_train, y_train)
        X_test  = sel.transform(X_test)

    mms     = MinMaxScaler(feature_range=(0, np.pi))
    X_train = mms.fit_transform(X_train)
    X_test  = mms.transform(X_test)
    return X_train, X_test


# ── Noise model ───────────────────────────────────────────────────────────────
def build_noise_model():
    backend     = FakeMarrakesh()
    noise_model = NoiseModel.from_backend(
        backend,
        thermal_relaxation=True,
        gate_error=True,
        readout_error=True,
        temperature=0,
    )
    props = backend.properties()
    info  = {"backend": "FakeMarrakesh", "noise_tag": NOISE_TAG}

    if props:
        t1t2 = {}
        for i in range(N_QUBITS):
            qp = props.qubit_property(i)
            t1 = qp.get("T1", (None, None))[0]
            t2 = qp.get("T2", (None, None))[0]
            t1t2[f"q{i}"] = {
                "T1_us": round(t1 * 1e6, 2) if t1 else None,
                "T2_us": round(t2 * 1e6, 2) if t2 else None,
            }
        info["T1_T2_us"] = t1t2

    return noise_model, info


# ── Circuito ──────────────────────────────────────────────────────────────────
def build_circuit(noise_model):
    dev = qml.device("qiskit.aer", wires=N_QUBITS,
                     noise_model=noise_model, shots=SHOTS)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x, weights):
        # Encoding único — RX+RZ sem re-upload
        for i in range(N_QUBITS):
            qml.RX(x[i % len(x)], wires=i)
            qml.RZ(x[(i + 1) % len(x)], wires=i)

        # Layers variacionais
        for layer in range(N_LAYERS):
            for i in range(N_QUBITS - 1):
                qml.CNOT(wires=[i, i + 1])
            for i in range(N_QUBITS):
                qml.Rot(weights[layer, i, 0],
                        weights[layer, i, 1],
                        weights[layer, i, 2], wires=i)
        return qml.expval(qml.PauliZ(0))

    return circuit


# ── Threshold Youden's J ──────────────────────────────────────────────────────
def find_threshold(scores, y):
    fpr, tpr, thresholds = roc_curve(y, scores)
    j       = tpr - fpr
    best    = int(np.argmax(j))
    return float(thresholds[best])


# ── Métricas do circuito ──────────────────────────────────────────────────────
def get_circuit_depth(circuit_fn, x_sample, weights):
    try:
        specs = qml.specs(circuit_fn)(
            np.array(x_sample, dtype=np.float64), weights
        )
        if hasattr(specs, "resources"):
            return int(specs.resources.depth)
        elif isinstance(specs, dict):
            res = specs.get("resources", None)
            if res and hasattr(res, "depth"):
                return int(res.depth)
    except Exception as e:
        print(f"  [specs warning] {e}")
    return None


# ── VQC ───────────────────────────────────────────────────────────────────────
def run_vqc(X_train, X_test, y_train, y_test, noise_model, seed):
    circuit = build_circuit(noise_model)

    rng     = np.random.default_rng(seed)
    weights = pnp.array(
        rng.uniform(0, 2 * np.pi, size=(N_LAYERS, N_QUBITS, 3)),
        requires_grad=True,
    )
    weights_before = np.array(weights).copy()

    # Profundidade
    depth = get_circuit_depth(circuit, X_train[0], weights)
    print(f"  circuit_depth = {depth}")

    y_pm  = np.where(y_train == 1, 1.0, -1.0)
    BATCH = min(32, len(X_train))

    def cost(w, X_s, y_s):
        preds = pnp.stack([
            circuit(np.array(x, dtype=np.float64), w) for x in X_s
        ])
        return pnp.mean((preds - y_s) ** 2)

    opt          = qml.AdamOptimizer(stepsize=LR)
    cost_history = []
    best_cost    = float("inf")
    best_weights = np.array(weights).copy()
    recent       = []

    print(f"\n  Treinando — {EPOCHS} epochs, batch={BATCH}...")
    t_train = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        idx     = rng.choice(len(X_train), BATCH, replace=False)
        X_s     = np.array(X_train[idx], dtype=np.float64)
        y_s     = np.array(y_pm[idx],    dtype=np.float64)
        weights, cost_val = opt.step_and_cost(
            lambda w: cost(w, X_s, y_s), weights
        )
        recent.append(float(cost_val))

        if epoch % 5 == 0:
            smooth = float(np.mean(recent))
            cost_history.append(round(smooth, 6))
            recent = []
            if smooth < best_cost:
                best_cost    = smooth
                best_weights = np.array(weights).copy()
            print(f"    epoch {epoch:>3}/{EPOCHS}  "
                  f"cost_smooth={smooth:.4f}  best={best_cost:.4f}",
                  flush=True)

    time_train = time.perf_counter() - t_train
    print(f"\n  Treino concluído em {time_train:.1f}s")

    weights_final   = pnp.array(best_weights, requires_grad=False)
    weights_changed = not np.allclose(weights_before, best_weights)
    delta           = float(np.abs(best_weights - weights_before).mean())
    print(f"  weights_changed={weights_changed}  delta_mean={delta:.4f}")

    # Inferência de treino (threshold)
    print("\n  Inferência no treino (threshold Youden)...")
    t_ti    = time.perf_counter()
    tr_raw  = np.array([
        float(circuit(np.array(x, dtype=np.float64), weights_final))
        for x in X_train
    ])
    time_train_inf = time.perf_counter() - t_ti

    try:
        train_auc = float(roc_auc_score(y_train, tr_raw))
    except ValueError:
        train_auc = None

    threshold  = find_threshold(tr_raw, y_train) if CALIBRATE_THRESHOLD else 0.0
    train_pred = (tr_raw > threshold).astype(int)
    train_acc  = float(accuracy_score(y_train, train_pred))
    train_loss = float(np.mean((tr_raw - y_pm) ** 2))
    print(f"  threshold_youden={threshold:.4f}  train_acc={train_acc:.4f}  train_auc={train_auc:.4f}")

    # Inferência de teste
    print("\n  Inferência no teste...")
    t_pred = time.perf_counter()
    raw    = np.array([
        float(circuit(np.array(x, dtype=np.float64), weights_final))
        for x in X_test
    ])
    time_predict = time.perf_counter() - t_pred

    y_pred = (raw > threshold).astype(int)

    try:
        auc = float(roc_auc_score(y_test, raw))
    except ValueError:
        auc = None

    acc = float(accuracy_score(y_test, y_pred))
    f1  = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    # Custos
    n_train = len(X_train)
    n_test  = len(X_test)
    circuit_calls_inference  = n_train + n_test
    cost_quantum_circuit_shots = circuit_calls_inference * SHOTS
    cost_quantum_training      = EPOCHS * BATCH * (2 * N_PARAMS + 1) * SHOTS
    cost_theoretical_volume    = (
        circuit_calls_inference * depth * N_QUBITS if depth else 0
    )
    time_total = time_train + time_train_inf + time_predict
    cost_real_joules = round(time_total * CPU_TDP_WATTS, 4)

    return {
        # Métricas principais
        "accuracy":             acc,
        "f1":                   f1,
        "auc":                  auc,
        "train_accuracy":       train_acc,
        "train_auc":            train_auc,
        "train_loss_best":      train_loss,
        "threshold_used":       threshold,
        # Convergência
        "cost_history":         cost_history,
        "best_cost_smoothed":   round(best_cost, 6),
        "score_std_test":       round(float(np.std(raw)), 6),
        "score_std_train":      round(float(np.std(tr_raw)), 6),
        "weights_changed":      weights_changed,
        "weights_delta_mean":   delta,
        # Pesos treinados — necessário para carregar no Script 2 (IBM real)
        "weights_trained":      best_weights.tolist(),
        # Predições
        "y_test":               y_test.tolist(),
        "y_pred":               y_pred.tolist(),
        "decision_scores":      raw.tolist(),
        # Circuito
        "circuit_depth":        depth,
        "n_params":             N_PARAMS,
        # Tempos
        "time_train_sec":            round(time_train, 4),
        "time_train_inference_sec":  round(time_train_inf, 4),
        "time_predict_sec":          round(time_predict, 4),
        "time_total_sec":            round(time_total, 4),
        # Custos
        "cost_real_joules":              cost_real_joules,
        "cost_quantum_circuit_shots":    cost_quantum_circuit_shots,
        "cost_quantum_training":         cost_quantum_training,
        "cost_theoretical_volume":       cost_theoretical_volume,
        "circuit_calls_inference":       circuit_calls_inference,
    }


# ── Pipeline ──────────────────────────────────────────────────────────────────
def run():
    print("=" * 60)
    print("TESTE — origB | wine | fold 0 | FakeMarrakesh")
    print("=" * 60)

    # Dataset
    X, y  = load_wine_binary()
    skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))
    tr, te = folds[FOLD_IDX]

    X_train_raw, X_test_raw = X[tr], X[te]
    y_train,     y_test     = y[tr], y[te]

    print(f"\n  Dataset : wine (binarizado, classes 0+1)")
    print(f"  Fold    : {FOLD_IDX}  "
          f"(n_train={len(y_train)}, n_test={len(y_test)})")
    print(f"  Classes : train={dict(zip(*np.unique(y_train, return_counts=True)))}  "
          f"test={dict(zip(*np.unique(y_test, return_counts=True)))}")

    # Pré-processamento
    t_prep  = time.perf_counter()
    X_train, X_test = preprocess(X_train_raw, X_test_raw, y_train)
    time_prep = time.perf_counter() - t_prep
    print(f"  X_train shape após prep: {X_train.shape}")

    # Noise model
    print("\n  Carregando FakeMarrakesh noise model...")
    noise_model, backend_info = build_noise_model()
    print(f"  ✅ FakeMarrakesh carregado")
    if "T1_T2_us" in backend_info:
        print(f"  T1/T2: {backend_info['T1_T2_us']}")

    # Seed
    seed = 2145432785  # wine|VQC|fake_brisbane_full_v6|0 — alinhado com Etapa 2
    print(f"  seed = {seed}")

    # VQC
    t0      = time.perf_counter()
    metrics = run_vqc(X_train, X_test, y_train, y_test, noise_model, seed)
    elapsed = time.perf_counter() - t0

    # Resultado
    print("\n" + "=" * 60)
    print("RESULTADO")
    print("=" * 60)
    print(f"  accuracy       : {metrics['accuracy']:.4f}")
    print(f"  f1             : {metrics['f1']:.4f}")
    print(f"  auc (test)     : {metrics['auc']:.4f}" if metrics['auc'] else "  auc: n/a")
    print(f"  train_accuracy : {metrics['train_accuracy']:.4f}")
    print(f"  train_auc      : {metrics['train_auc']:.4f}" if metrics['train_auc'] else "  train_auc: n/a")
    print(f"  threshold      : {metrics['threshold_used']:.4f}")
    print(f"  score_std_test : {metrics['score_std_test']:.4f}  "
          + ("⚠️ COLAPSO" if metrics['score_std_test'] < 0.1 else "✅ saudável"))
    print(f"  circuit_depth  : {metrics['circuit_depth']}")
    print(f"\n  Tempos:")
    print(f"    treino       : {metrics['time_train_sec']:.1f}s")
    print(f"    inf. treino  : {metrics['time_train_inference_sec']:.1f}s")
    print(f"    inf. teste   : {metrics['time_predict_sec']:.1f}s")
    print(f"    total fold   : {metrics['time_total_sec']:.1f}s")
    print(f"    elapsed      : {elapsed:.1f}s")
    print(f"\n  Custos:")
    print(f"    E_real       : {metrics['cost_real_joules']:.2f}J  "
          f"[P_TDP={CPU_TDP_WATTS}W]")
    print(f"    Q_inf        : {metrics['cost_quantum_circuit_shots']} circuit×shots")
    print(f"    Q_train      : {metrics['cost_quantum_training']} circuit×shots")
    print(f"    Vol_teórico  : {metrics['cost_theoretical_volume']} calls×depth×qubits")
    print(f"\n  y_test : {metrics['y_test']}")
    print(f"  y_pred : {metrics['y_pred']}")
    print(f"  scores : {[round(s, 3) for s in metrics['decision_scores']]}")

    # Salvar JSON
    result = {
        "experiment_id":   "test_fold0",
        "machine":         MACHINE,
        "encoding":        ENCODING,
        "prep":            PREP,
        "noise_type":      NOISE_TAG,
        "dataset":         "wine",
        "algorithm":       "VQC",
        "algo_type":       "quantum",
        "fold":            FOLD_IDX,
        "n_qubits":        N_QUBITS,
        "n_layers":        N_LAYERS,
        "epochs":          EPOCHS,
        "shots":           SHOTS,
        "seed":            seed,
        "timestamp":       datetime.now().isoformat(),
        "elapsed_sec":     round(elapsed, 3),
        "time_preprocess_sec": round(time_prep, 4),
        "backend_info":    backend_info,
        **metrics,
    }

    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"test_marrakesh_origB_wine_fold0_{ts}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Salvo em: {out}")


if __name__ == "__main__":
    run()
