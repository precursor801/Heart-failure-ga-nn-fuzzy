"""Main pipeline entry point for the Group 7 Heart Failure project (Leader).

Stages
------
1. Data preparation (data_prep.py): verify the shared 80/20 split, impute with
   training medians, min-max scale with training bounds (no leakage).
2. Logistic Regression baselines (two): scikit-learn defaults, and
   class_weight="balanced" for the 13.5% death imbalance.
3. Random-weight NN baseline: 6-4-1 sigmoid network with 33 weights drawn
   uniformly from [-5, 5]; shows what the NN achieves without GA training.
4. Full 5-seed pipeline (when teammate modules exist):
      nn_model.py       predict_risk(X, weights) -> np.ndarray (n,)
      ga_trainer.py     train_ga(X_train, y_train, seed=...) -> dict with
                        keys "best_weights", "bsf_history", "acp_history"
      fuzzy_system.py   advise(risk, ef, creatinine) -> (score, label)
      evaluation.py     evaluate(y_true, y_pred, y_prob=...) -> dict
   The leader adapts these calls if a teammate's final API differs.

Outputs go to results/ so teammates can build charts without re-running GA.

Usage
-----
    python main.py                # leader stage + full pipeline if modules exist
    python main.py --mode leader  # data prep + baselines + random-weight NN only
    python main.py --mode full    # full integrated pipeline (needs all modules)
    python main.py --quick        # full pipeline with only the first seed
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import data_prep
from data_prep import FEATURES, RESULTS_DIR, SEEDS

N_INPUTS = 6
N_HIDDEN = 4
N_WEIGHTS = 33  # 6*4 + 4 + 4*1 + 1
RANDOM_NN_BOUND = 5.0

METRIC_KEYS = [
    "accuracy",
    "death_recall",
    "precision",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
]

TEAMMATE_MODULES = ("nn_model", "ga_trainer", "fuzzy_system", "evaluation")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Compute the project scorecard for binary death prediction."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "death_recall": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "predicted_deaths": int(y_pred.sum()),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
    return metrics


def summarize_runs(runs: list[dict]) -> dict:
    """Mean and standard deviation of each numeric metric across runs."""
    summary = {}
    for key in METRIC_KEYS:
        values = [float(r[key]) for r in runs if key in r and r[key] is not None]
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=0)),
            }
    return summary


# ---------------------------------------------------------------------------
# Stage 2: logistic regression baselines
# ---------------------------------------------------------------------------
def train_logistic_baselines(data: dict) -> dict:
    """Fit default and class_weight='balanced' logistic regression baselines."""
    configs = [
        ("logistic_default", None),
        ("logistic_balanced", "balanced"),
    ]
    results = {}
    for name, class_weight in configs:
        model = LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
        )
        model.fit(data["X_train"], data["y_train"])
        risk = model.predict_proba(data["X_test"])[:, 1]
        pred = (risk >= 0.5).astype(int)
        metrics = classification_metrics(data["y_test"], pred, risk)
        metrics["class_weight"] = class_weight
        metrics["intercept"] = float(model.intercept_[0])
        metrics["coefficients"] = {
            feature: float(coef)
            for feature, coef in zip(FEATURES, model.coef_[0])
        }
        results[name] = metrics
    return results


# ---------------------------------------------------------------------------
# Stage 3: random-weight neural network baseline
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def decode_nn_weights(weights) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Decode 33 genes: W1 (6x4), b1 (4), W2 (4x1), b2 (1), row-major."""
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != N_WEIGHTS:
        raise ValueError(f"Expected {N_WEIGHTS} weights, got {w.size}")
    W1 = w[0:24].reshape(N_INPUTS, N_HIDDEN)
    b1 = w[24:28]
    W2 = w[28:32].reshape(N_HIDDEN, 1)
    b2 = float(w[32])
    return W1, b1, W2, b2


def nn_forward(X, weights) -> np.ndarray:
    """Forward pass of the 6-4-1 sigmoid network; returns risk in [0, 1]."""
    W1, b1, W2, b2 = decode_nn_weights(weights)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != N_INPUTS:
        raise ValueError(f"Expected {N_INPUTS} input features, got {X.shape[1]}")
    hidden = _sigmoid(X @ W1 + b1)
    return _sigmoid(hidden @ W2 + b2).ravel()


def random_weight_nn_baseline(data: dict, seeds=SEEDS) -> dict:
    """Evaluate the 6-4-1 NN with random U[-5, 5] weights on the test set."""
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        weights = rng.uniform(-RANDOM_NN_BOUND, RANDOM_NN_BOUND, size=N_WEIGHTS)
        risk = nn_forward(data["X_test"], weights)
        pred = (risk >= 0.5).astype(int)
        metrics = classification_metrics(data["y_test"], pred, risk)
        metrics["seed"] = int(seed)
        metrics["risk_min"] = float(risk.min())
        metrics["risk_mean"] = float(risk.mean())
        metrics["risk_max"] = float(risk.max())
        metrics["risk_std"] = float(risk.std())
        # "Not stuck" check: outputs strictly between 0.05 and 0.95.
        metrics["risk_not_saturated"] = int(
            np.sum((risk > 0.05) & (risk < 0.95))
        )
        metrics["n_test"] = int(len(risk))
        runs.append(metrics)
    return {"per_seed": runs, "summary": summarize_runs(runs)}


# ---------------------------------------------------------------------------
# Stage 1-3 orchestration (leader-owned deliverables)
# ---------------------------------------------------------------------------
def run_leader_stage(data: dict) -> dict:
    """Run data summary, logistic baselines and random-weight NN baseline."""
    baselines = train_logistic_baselines(data)
    random_nn = random_weight_nn_baseline(data)
    results = {
        "split": data["summary"],
        "logistic_baselines": baselines,
        "random_weight_nn": random_nn,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "leader_results.json").write_text(
        json.dumps(_jsonable(results), indent=2), encoding="utf-8"
    )
    _write_leader_csv(baselines, random_nn)
    _print_leader_report(data, baselines, random_nn)
    return results


def _write_leader_csv(baselines: dict, random_nn: dict) -> Path:
    path = RESULTS_DIR / "leader_baselines.csv"
    fieldnames = [
        "model",
        "seed",
        "accuracy",
        "death_recall",
        "precision",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "predicted_deaths",
    ]
    rows = []
    for name, metrics in baselines.items():
        rows.append(
            {
                "model": name,
                "seed": "",
                **{k: f"{metrics[k]:.6f}" if isinstance(metrics[k], float) else metrics[k] for k in METRIC_KEYS},
                "predicted_deaths": metrics["predicted_deaths"],
            }
        )
    for metrics in random_nn["per_seed"]:
        rows.append(
            {
                "model": "random_weight_nn",
                "seed": metrics["seed"],
                **{k: f"{metrics[k]:.6f}" if isinstance(metrics[k], float) else metrics[k] for k in METRIC_KEYS},
                "predicted_deaths": metrics["predicted_deaths"],
            }
        )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_leader_report(data: dict, baselines: dict, random_nn: dict) -> None:
    print("\n=== Leader baseline results (held-out test set) ===")
    header = f"{'model':<22}{'acc':>8}{'recall':>8}{'prec':>8}{'f1':>8}{'bal_acc':>9}{'roc_auc':>9}{'pr_auc':>8}"
    print(header)
    print("-" * len(header))
    for name, m in baselines.items():
        print(
            f"{name:<22}{m['accuracy']:>8.3f}{m['death_recall']:>8.3f}"
            f"{m['precision']:>8.3f}{m['f1']:>8.3f}"
            f"{m['balanced_accuracy']:>9.3f}{m['roc_auc']:>9.3f}"
            f"{m['pr_auc']:>8.3f}"
        )
    summary = random_nn["summary"]
    print(
        f"{'random_weight_nn':<22}"
        f"{summary['accuracy']['mean']:>8.3f}"
        f"{summary['death_recall']['mean']:>8.3f}"
        f"{summary['precision']['mean']:>8.3f}"
        f"{summary['f1']['mean']:>8.3f}"
        f"{summary['balanced_accuracy']['mean']:>9.3f}"
        f"{summary['roc_auc']['mean']:>9.3f}"
        f"{summary['pr_auc']['mean']:>8.3f}"
    )
    print(
        "random_weight_nn: mean over "
        f"{len(random_nn['per_seed'])} seeds; std "
        f"acc={summary['accuracy']['std']:.3f}, "
        f"recall={summary['death_recall']['std']:.3f}, "
        f"f1={summary['f1']['std']:.3f}, "
        f"bal_acc={summary['balanced_accuracy']['std']:.3f}"
    )
    per_seed = random_nn["per_seed"]
    print(
        "random-weight NN risk range over seeds: "
        f"min={min(r['risk_min'] for r in per_seed):.4f}, "
        f"max={max(r['risk_max'] for r in per_seed):.4f}; "
        "not-saturated outputs (0.05<risk<0.95) per seed: "
        + ", ".join(
            f"{r['risk_not_saturated']}/{r['n_test']}" for r in per_seed
        )
    )
    print(f"[main] saved {RESULTS_DIR / 'leader_results.json'}")
    print(f"[main] saved {RESULTS_DIR / 'leader_baselines.csv'}")


# ---------------------------------------------------------------------------
# Stage 4: full integrated pipeline (teammate modules)
# ---------------------------------------------------------------------------
def _load_teammate_modules() -> tuple[dict, list[str]]:
    missing = [
        name for name in TEAMMATE_MODULES if importlib.util.find_spec(name) is None
    ]
    if missing:
        return {}, missing
    return {name: importlib.import_module(name) for name in TEAMMATE_MODULES}, []


def run_full_pipeline(data: dict, seeds=SEEDS) -> dict:
    """Run the 5-seed GA -> NN -> fuzzy pipeline and save all outputs."""
    modules, missing = _load_teammate_modules()
    if missing:
        raise FileNotFoundError(
            "Full pipeline needs teammate modules: "
            + ", ".join(f"{m}.py" for m in missing)
        )
    nn_model = modules["nn_model"]
    ga_trainer = modules["ga_trainer"]
    fuzzy_system = modules["fuzzy_system"]
    evaluation = modules["evaluation"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    prediction_rows = []
    convergence_rows = []

    for seed in seeds:
        ga_result = ga_trainer.train_ga(
            data["X_train"], data["y_train"], seed=seed
        )
        weights = np.asarray(ga_result["best_weights"], dtype=float)
        bsf_history = [float(v) for v in ga_result["bsf_history"]]
        acp_history = [float(v) for v in ga_result["acp_history"]]
        if len(weights) != N_WEIGHTS:
            raise ValueError(f"GA returned {len(weights)} weights, expected {N_WEIGHTS}")

        risk_test = np.asarray(
            nn_model.predict_risk(data["X_test"], weights), dtype=float
        ).ravel()
        if risk_test.size != len(data["y_test"]):
            raise ValueError("nn_model.predict_risk returned wrong length")
        pred_test = (risk_test >= 0.5).astype(int)
        metrics = evaluation.evaluate(
            data["y_test"], pred_test, y_prob=risk_test
        )

        scores = []
        labels = []
        for risk_i, ef_i, cr_i in zip(
            risk_test, data["test_ef"], data["test_creatinine"]
        ):
            score_i, label_i = fuzzy_system.advise(
                float(risk_i), float(ef_i), float(cr_i)
            )
            scores.append(float(score_i))
            labels.append(str(label_i))
        scores_arr = np.asarray(scores, dtype=float)
        labels_arr = np.asarray(labels)

        advice_groups = []
        for label in sorted(set(labels)):
            mask = labels_arr == label
            advice_groups.append(
                {
                    "label": str(label),
                    "count": int(mask.sum()),
                    "deaths": int(data["y_test"][mask].sum()),
                    "death_rate": (
                        float(data["y_test"][mask].mean())
                        if mask.any()
                        else None
                    ),
                }
            )

        for i, (pid, outcome, risk_i, pred_i, score_i, label_i) in enumerate(
            zip(
                data["ids_test"],
                data["y_test"],
                risk_test,
                pred_test,
                scores_arr,
                labels_arr,
            )
        ):
            prediction_rows.append(
                {
                    "seed": int(seed),
                    "ID": int(pid),
                    "outcome": int(outcome),
                    "risk": f"{float(risk_i):.8f}",
                    "predicted": int(pred_i),
                    "advice_score": f"{float(score_i):.4f}",
                    "advice_label": str(label_i),
                }
            )
        for generation, (bsf, acp) in enumerate(
            zip(bsf_history, acp_history), start=1
        ):
            convergence_rows.append(
                {
                    "seed": int(seed),
                    "generation": generation,
                    "bsf": f"{bsf:.8f}",
                    "acp": f"{acp:.8f}",
                }
            )

        runs.append(
            {
                "seed": int(seed),
                "test_metrics": metrics,
                "advice_score_min": float(scores_arr.min()),
                "advice_score_mean": float(scores_arr.mean()),
                "advice_score_max": float(scores_arr.max()),
                "advice_groups": advice_groups,
                "risk_min": float(risk_test.min()),
                "risk_max": float(risk_test.max()),
                "risk_std": float(risk_test.std()),
                "best_weights": [float(w) for w in weights],
                "bsf_final": bsf_history[-1],
                "acp_final": acp_history[-1],
                "bsf_monotonic": bool(
                    all(
                        b >= a - 1e-12
                        for a, b in zip(bsf_history, bsf_history[1:])
                    )
                ),
            }
        )

    flat_runs = [r["test_metrics"] for r in runs]
    summary = summarize_runs(flat_runs)
    results = {
        "seeds": [int(s) for s in seeds],
        "runs": runs,
        "summary": summary,
    }

    (RESULTS_DIR / "full_results.json").write_text(
        json.dumps(_jsonable(results), indent=2), encoding="utf-8"
    )
    _write_csv(RESULTS_DIR / "full_predictions.csv", prediction_rows)
    _write_csv(RESULTS_DIR / "ga_convergence.csv", convergence_rows)
    _print_full_report(results)
    return results


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_full_report(results: dict) -> None:
    print("\n=== Full pipeline: GA-trained NN + fuzzy logic (test set) ===")
    header = f"{'metric':<18}{'mean':>9}{'std':>9}"
    print(header)
    print("-" * len(header))
    for key in METRIC_KEYS:
        if key in results["summary"]:
            entry = results["summary"][key]
            print(f"{key:<18}{entry['mean']:>9.4f}{entry['std']:>9.4f}")
    for run in results["runs"]:
        print(
            f"\nseed {run['seed']}: "
            f"BSF final={run['bsf_final']:.4f}, "
            f"BSF monotonic={run['bsf_monotonic']}, "
            f"risk range=[{run['risk_min']:.3f}, {run['risk_max']:.3f}]"
        )
        for group in run["advice_groups"]:
            rate = (
                f"{group['death_rate']:.1%}"
                if group["death_rate"] is not None
                else "n/a"
            )
            print(
                f"  {group['label']:<10} n={group['count']:>3} "
                f"deaths={group['deaths']:>2} death_rate={rate}"
            )
    print(f"\n[main] saved {RESULTS_DIR / 'full_results.json'}")
    print(f"[main] saved {RESULTS_DIR / 'full_predictions.csv'}")
    print(f"[main] saved {RESULTS_DIR / 'ga_convergence.csv'}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _jsonable(obj):
    """Recursively convert numpy/pandas types to plain JSON-serializable data."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Group 7 Heart Failure project main pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "leader", "full"),
        default="auto",
        help="auto = leader stage + full pipeline if teammate files exist",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run the full pipeline with only the first locked seed",
    )
    args = parser.parse_args(argv)

    data = data_prep.prepare_data()
    data_prep.save_data_summary(data)

    if args.mode in ("auto", "leader"):
        run_leader_stage(data)

    if args.mode in ("auto", "full"):
        _, missing = _load_teammate_modules()
        if missing:
            if args.mode == "full":
                raise FileNotFoundError(
                    "Full pipeline needs teammate modules: "
                    + ", ".join(f"{m}.py" for m in missing)
                )
            print(
                "\n[full] Integrated 5-seed pipeline skipped; awaiting teammate "
                "modules: " + ", ".join(f"{m}.py" for m in missing)
            )
        else:
            seeds = SEEDS[:1] if args.quick else SEEDS
            run_full_pipeline(data, seeds=seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
