"""
qml_ibm_real_origB_wine_fold0.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Script 2 — Inferência no IBM real com pesos pré-treinados

Fluxo:
  Script 1 (FakeMarrakesh) → treinou e salvou pesos no JSON
  Script 2 (IBM real)     → carrega pesos, roda APENAS inferência

Configuração:
  • Dataset  : wine (binarizado, fold 0 — idêntico ao Script 1)
  • Backend  : ibm_marrakesh (hardware real)
  • Qubits   : 4
  • Layers   : 2
  • Shots    : 512
  • Encoding : origB — RX+RZ sem re-upload
  • Prep     : StandardScaler → SelectKBest(k=4) → MinMaxScaler([0, π])
  • Pesos    : carregados do JSON do Script 1 (FakeMarrakesh)
  • Threshold: carregado do JSON do Script 1 (Youden's J)

Uso:
  1. Exporte o token IBM antes de rodar:
       export IBM_QUANTUM_TOKEN="seu_token_aqui"
  2. Gere os pesos com qml_test_marrakesh_origB_wine_fold0.py e informe o JSON:
       export IBM_WEIGHTS_PATH="stage3_real_hardware/results/<arquivo>.json"
  3. python3 qml_ibm_real_origB_wine_fold0.py

  Opcional — teste com 1 amostra antes de rodar tudo:
       DEBUG_MODE = True  (ver configuração abaixo)

Requisitos:
  pip install pennylane pennylane-qiskit qiskit qiskit-ibm-runtime
"""

import json, os, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

try:
    import pennylane as qml
    from pennylane import numpy as pnp
except ImportError:
    raise SystemExit("❌ pip install pennylane pennylane-qiskit")

try:
    from qiskit_ibm_runtime import QiskitRuntimeService
except ImportError:
    raise SystemExit("❌ pip install qiskit-ibm-runtime")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURAR AQUI
# ══════════════════════════════════════════════════════════════════════════════

# Token lido da variável de ambiente — nunca hardcoded no código
# Para definir: export IBM_QUANTUM_TOKEN="seu_token_aqui"
IBM_TOKEN = os.environ.get("IBM_QUANTUM_TOKEN", "")

# Caminho para o JSON gerado pelo Script 1 (FakeMarrakesh).
# A variável explícita evita depender de um caminho ou arquivo pessoal.
IBM_WEIGHTS_PATH = os.environ.get("IBM_WEIGHTS_PATH", "")
JSON_WEIGHTS_PATH = Path(IBM_WEIGHTS_PATH).expanduser() if IBM_WEIGHTS_PATH else None

# DEBUG_MODE = True  → roda apenas 1 amostra para validar o pipeline
# DEBUG_MODE = False → roda todas as 26 amostras (experimento completo)
DEBUG_MODE = False

# ══════════════════════════════════════════════════════════════════════════════

N_QUBITS      = 4
N_LAYERS      = 2
SHOTS         = 512
ENCODING      = "origB"
PREP          = "qu_prep"
FOLD_IDX      = 0
CV_FOLDS      = 5
CPU_TDP_WATTS = 45.0


# ── Validação do token ────────────────────────────────────────────────────────
def validate_token():
    if not IBM_TOKEN:
        raise SystemExit(
            "❌ Token IBM não encontrado.\n"
            "   Execute antes de rodar o script:\n"
            "   export IBM_QUANTUM_TOKEN=\"seu_token_aqui\""
        )
    print(f"  ✅ Token carregado da variável de ambiente IBM_QUANTUM_TOKEN")


def validate_weights_path():
    if JSON_WEIGHTS_PATH is None:
        raise SystemExit(
            "❌ Caminho dos pesos não informado.\n"
            "   Execute: export IBM_WEIGHTS_PATH=\"stage3_real_hardware/results/<arquivo>.json\""
        )
    if not JSON_WEIGHTS_PATH.is_file():
        raise SystemExit(f"❌ Arquivo de pesos não encontrado: {JSON_WEIGHTS_PATH}")


# ── Dataset ───────────────────────────────────────────────────────────────────
def load_wine_binary():
    X, y = load_wine(return_X_y=True)
    X, y = np.array(X), np.array(y)
    mask = np.isin(y, [0, 1])
    X, y = X[mask], y[mask]
    y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento (idêntico ao Script 1) ─────────────────────────────────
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


# ── Carregar pesos do JSON ────────────────────────────────────────────────────
def load_weights_from_json(path: Path) -> tuple:
    if not path.exists():
        raise FileNotFoundError(
            f"❌ JSON não encontrado: {path}\n"
            f"   Verifique JSON_WEIGHTS_PATH no topo do script."
        )

    with open(path) as f:
        data = json.load(f)

    if "weights_trained" not in data:
        raise KeyError(
            "❌ O JSON não contém 'weights_trained'.\n"
            "   Confirme que o Script 1 foi rodado na versão corrigida\n"
            "   (qml_test_marrakesh_origB_wine_fold0.py)."
        )

    weights_np = np.array(data["weights_trained"])
    threshold  = float(data["threshold_used"])

    baseline = {
        "accuracy":             data.get("accuracy"),
        "auc":                  data.get("auc"),
        "train_accuracy":       data.get("train_accuracy"),
        "train_auc":            data.get("train_auc"),
        "score_std_test":       data.get("score_std_test"),
        "circuit_depth":        data.get("circuit_depth"),
        "y_test":               data.get("y_test"),
        "y_pred_fake":          data.get("y_pred"),
        "decision_scores_fake": data.get("decision_scores"),
    }

    print(f"  ✅ Pesos carregados: shape={weights_np.shape}")
    print(f"  threshold (Youden, FakeMarrakesh) = {threshold:.4f}")
    print(f"  Baseline FakeMarrakesh:")
    print(f"    accuracy = {baseline['accuracy']:.4f}")
    print(f"    auc      = {baseline['auc']:.4f}")

    return weights_np, threshold, baseline


# ── Circuito IBM real ─────────────────────────────────────────────────────────
def build_circuit_ibm(service):
    """
    Circuito origB idêntico ao Script 1 — sem DepolarizingChannel.
    O ruído real do hardware é aplicado automaticamente pelo chip.
    diff_method='parameter-shift' necessário para shots finitos.
    """
    print("\n  Conectando ao ibm_marrakesh...")
    backend = service.backend("ibm_marrakesh")
    print(f"  ✅ Backend : {backend.name}")
    print(f"  Status    : {backend.status()}")

    dev = qml.device(
        "qiskit.remote",
        wires=N_QUBITS,
        backend=backend,
        shots=SHOTS,
    )

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x, weights):
        # Encoding único — RX+RZ sem re-upload (origB)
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


# ── Inferência ────────────────────────────────────────────────────────────────
def run_inference(circuit, X_test, weights_np, threshold, debug=False):
    weights = pnp.array(weights_np, requires_grad=False)

    X_run = X_test[:1] if debug else X_test
    label = "DEBUG (1 amostra)" if debug else f"{len(X_run)} amostras"

    print(f"\n  Inferência no IBM real — {label}")
    print(f"  shots={SHOTS} | threshold={threshold:.4f}")
    # Nota: cada amostra requer uma execução independente do circuito.
    # O provider pode agrupar internamente em jobs — não necessariamente 1 amostra = 1 job.
    if not debug:
        est_min_low  = len(X_run) * 20 / 60
        est_min_high = len(X_run) * 35 / 60
        print(f"  Estimativa: ~{est_min_low:.1f}–{est_min_high:.1f} min (fila + execução)\n")

    raw    = []
    t_pred = time.perf_counter()

    for i, x in enumerate(X_run):
        t_sample = time.perf_counter()
        score    = float(circuit(np.array(x, dtype=np.float64), weights))
        elapsed  = time.perf_counter() - t_sample
        raw.append(score)
        print(f"  [{i+1:>2}/{len(X_run)}] score={score:+.4f}  "
              f"pred={'1' if score > threshold else '0'}  t={elapsed:.1f}s",
              flush=True)

    time_predict = time.perf_counter() - t_pred
    raw    = np.array(raw)
    y_pred = (raw > threshold).astype(int)

    return raw, y_pred, time_predict


# ── Comparação com baseline ───────────────────────────────────────────────────
def compare_results(y_test, y_pred_real, raw_real, y_pred_fake, raw_fake, threshold):
    acc_real = float(accuracy_score(y_test, y_pred_real))
    f1_real  = float(f1_score(y_test, y_pred_real, average="weighted", zero_division=0))
    try:
        auc_real = float(roc_auc_score(y_test, raw_real))
    except ValueError:
        auc_real = None

    acc_fake = float(accuracy_score(y_test, y_pred_fake))
    try:
        auc_fake = float(roc_auc_score(y_test, raw_fake))
    except ValueError:
        auc_fake = None

    print("\n" + "=" * 60)
    print("COMPARAÇÃO — FakeMarrakesh vs IBM real")
    print("=" * 60)
    print(f"  {'Métrica':<20} {'FakeMarrakesh':>14} {'IBM real':>14} {'Δ':>10}")
    print(f"  {'─'*20} {'─'*14} {'─'*14} {'─'*10}")

    def row(label, v_fake, v_real):
        if v_fake is not None and v_real is not None:
            delta = v_real - v_fake
            flag  = "✅" if abs(delta) < 0.05 else "⚠️"
            print(f"  {label:<20} {v_fake:>14.4f} {v_real:>14.4f} {delta:>+10.4f} {flag}")
        else:
            print(f"  {label:<20} {'n/a':>14} {'n/a':>14}")

    row("accuracy", acc_fake, acc_real)
    row("auc",      auc_fake, auc_real)

    print(f"\n  threshold usado     : {threshold:.4f}  (Youden's J do FakeMarrakesh)")
    print(f"  score_std (real)    : {np.std(raw_real):.4f}"
          + ("  ⚠️ COLAPSO" if np.std(raw_real) < 0.1 else "  ✅ saudável"))
    print(f"\n  Scores FakeMarrakesh : {[round(s, 3) for s in raw_fake]}")
    print(f"  Scores IBM real     : {[round(s, 3) for s in raw_real.tolist()]}")
    print(f"\n  y_test              : {list(y_test)}")
    print(f"  y_pred FakeMarrakesh : {list(y_pred_fake)}")
    print(f"  y_pred IBM real     : {list(y_pred_real)}")

    return {
        "accuracy_real":        acc_real,
        "f1_real":              f1_real,
        "auc_real":             auc_real,
        "accuracy_fake":        acc_fake,
        "auc_fake":             auc_fake,
        "delta_accuracy": (
            round(acc_real - acc_fake, 4)
            if acc_fake is not None else None
        ),
        "delta_auc": (
            round(auc_real - auc_fake, 4)
            if (auc_real is not None and auc_fake is not None) else None
        ),
        "score_std_real":       float(np.std(raw_real)),
        "decision_scores_real": raw_real.tolist(),
        "y_pred_real":          y_pred_real.tolist(),
    }


# ── Pipeline principal ────────────────────────────────────────────────────────
def run():
    mode_label = "DEBUG (1 amostra)" if DEBUG_MODE else "COMPLETO (26 amostras)"
    print("=" * 60)
    print(f"IBM REAL — origB | wine | fold 0 | ibm_marrakesh | {mode_label}")
    print("=" * 60)

    # 0. Validar token
    validate_token()
    validate_weights_path()

    # 1. Carregar pesos do Script 1
    print(f"\n  Carregando pesos de:\n  {JSON_WEIGHTS_PATH}")
    weights_np, threshold, baseline = load_weights_from_json(JSON_WEIGHTS_PATH)

    # 2. Dataset — fold idêntico ao Script 1
    X, y  = load_wine_binary()
    skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))
    tr, te = folds[FOLD_IDX]

    X_train_raw, X_test_raw = X[tr], X[te]
    y_train, y_test         = y[tr], y[te]
    print(f"\n  Fold {FOLD_IDX}: n_train={len(y_train)}, n_test={len(y_test)}")

    # 3. Pré-processamento — fit no treino, transform no teste
    # CRÍTICO: mesmo fit do Script 1 — X_test idêntico ao treinamento
    X_train, X_test = preprocess(X_train_raw, X_test_raw, y_train)
    print(f"  X_test shape: {X_test.shape}")

    # 4. Conectar IBM e construir circuito
    print(f"\n  Autenticando no IBM Quantum...")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=IBM_TOKEN)
    circuit = build_circuit_ibm(service)

    # 5. Inferência no IBM real
    t0 = time.perf_counter()
    raw_real, y_pred_real, time_predict = run_inference(
        circuit, X_test, weights_np, threshold, debug=DEBUG_MODE
    )
    elapsed = time.perf_counter() - t0

    # 6. Comparação (apenas no modo completo)
    if DEBUG_MODE:
        print(f"\n  ✅ DEBUG concluído em {elapsed:.1f}s")
        print(f"  Score da amostra 0: {raw_real[0]:+.4f}")
        print(f"  Predição: {'1' if y_pred_real[0] else '0'} | "
              f"Real: {y_test[0]}")
        print(f"\n  Se o score retornou um número válido, o pipeline está ok.")
        print(f"  Mude DEBUG_MODE = False para rodar o experimento completo.")
        return

    y_test_np   = np.array(y_test)
    y_pred_fake = np.array(baseline["y_pred_fake"])
    raw_fake    = np.array(baseline["decision_scores_fake"])

    comparison = compare_results(
        y_test_np, y_pred_real, raw_real,
        y_pred_fake, raw_fake, threshold
    )

    print(f"\n  Tempo inferência IBM real : {time_predict:.1f}s")
    print(f"  Tempo total               : {elapsed:.1f}s")
    cost_real = round(time_predict * CPU_TDP_WATTS, 4)
    print(f"  Custo E_real              : {cost_real:.2f}J  [P_TDP={CPU_TDP_WATTS}W]")
    print(f"  Nota: custo refere-se ao host local (submissão/comunicação),")
    print(f"        não ao processador quântico IBM.")

    # 7. Salvar JSON
    result = {
        "experiment_id":          "ibm_real_wine_fold0",
        "machine":                "ibm_marrakesh",
        "encoding":               ENCODING,
        "prep":                   PREP,
        "noise_type":             "ibm_real",
        "dataset":                "wine",
        "algorithm":              "VQC",
        "algo_type":              "quantum",
        "fold":                   FOLD_IDX,
        "n_qubits":               N_QUBITS,
        "n_layers":               N_LAYERS,
        "shots":                  SHOTS,
        "threshold_used":         threshold,
        "timestamp":              datetime.now().isoformat(),
        "elapsed_sec":            round(elapsed, 3),
        "time_predict_sec":       round(time_predict, 4),
        "cost_real_joules":       cost_real,
        "cost_note":              "Custo do host local (submissão/comunicação). Não representa energia do processador quântico IBM.",
        "weights_source":         str(JSON_WEIGHTS_PATH),
        "baseline_fake_marrakesh": baseline,
        **comparison,
    }

    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"ibm_real_marrakesh_origB_wine_fold0_{ts}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Salvo em: {out}")


if __name__ == "__main__":
    run()
