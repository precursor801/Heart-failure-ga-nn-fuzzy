"""Main pipeline entry point for the Group 7 Heart Failure project (Leader).

Stages
------
1. Data preparation (data_prep.py): verify the shared 80/20 split, impute with
   training medians, min-max scale with training bounds (no leakage).
2. Logistic Regression baselines (two): scikit-learn defaults, and
   class_weight="balanced" for the 13.5% death imbalance.
3. Random-weight NN baseline: 6-4-1 sigmoid network with 33 weights drawn
   uniformly from [-5, 5]; shows what the NN achieves without GA training.
4. Full 5-seed pipeline (when teammate modules exist), running both standard
   MSE (death_weight=1.0) and weighted-death-error GA variants:
      nn_model.py       predict_risk(X, weights) -> np.ndarray (n,)
      ga_trainer.py     train_ga(X_train, y_train, seed=..., death_weight=1.0)
                        -> dict with "best_weights", "bsf_history", "acp_history"
      fuzzy_system.py   advise(risk, ef, creatinine) -> (score, label)
      evaluation.py     evaluate(y_true, y_pred, y_prob=...) -> dict
   The leader adapts these calls if a teammate's final API differs.

Outputs go to results/ so teammates can build charts without re-running GA.

Usage
-----
    python main.py                        # leader stage + full pipeline if modules exist
    python main.py --mode leader          # data prep + baselines + random-weight NN only
    python main.py --mode full            # full integrated pipeline (standard + weighted)
    python main.py --mode full --quick    # full pipeline with only the first locked seed
    python main.py --mode full --variant weighted --death-weight 6.4
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import inspect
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
STD_DDOF = 1  # Sample std across multi-seed runs (n=5); 0.0 when n<=1.

METRIC_KEYS = [
    "accuracy",
    "death_recall",
    "precision",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
]

ADVICE_LABELS = ("Continue", "Observe", "Discuss")
_ADVICE_LABEL_ALIASES = {
    "continue": "Continue",
    "continue current care": "Continue",
    "observe": "Observe",
    "observe and reassess later": "Observe",
    "discuss": "Discuss",
    "discuss with the doctor now": "Discuss",
}

# Reference patients logged in full-pipeline runs:
#   182755 = Solution Design walkthrough patient (train split)
#   191838 = Heart_Failure_6_Features.xlsx Hand check patient (test split)
HAND_CHECK_IDS = (182755, 191838)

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


def summarize_runs(runs: list[dict], ddof: int = STD_DDOF) -> dict:
    """Mean and standard deviation of each numeric metric across runs."""
    summary = {}
    for key in METRIC_KEYS:
        values = [float(r[key]) for r in runs if key in r and r[key] is not None]
        if values:
            effective_ddof = ddof if len(values) > 1 else 0
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=effective_ddof)),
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
            random_state=SEEDS[0],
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
        "std_ddof": STD_DDOF,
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


def _supports_param(fn, param_name: str) -> bool:
    """Return True if callable accepts param_name or arbitrary **kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == param_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _default_weighted_death_weight(y_train: np.ndarray) -> float:
    """Balanced class weight ratio (n_survivors / n_deaths) on training split."""
    y = np.asarray(y_train, dtype=int)
    n_deaths = int(np.sum(y == 1))
    n_survivors = int(np.sum(y == 0))
    if n_deaths == 0:
        raise ValueError("Training split has zero deaths; cannot compute death_weight")
    return float(n_survivors / n_deaths)


def _normalize_advice_label(label: str) -> str:
    """Map canonical short or Solution Design full labels to ADVICE_LABELS."""
    key = " ".join(str(label).strip().lower().split())
    if key in _ADVICE_LABEL_ALIASES:
        return _ADVICE_LABEL_ALIASES[key]
    raise ValueError(
        f"Unknown fuzzy advice label {label!r}; expected one of "
        f"{ADVICE_LABELS} (or full phrases from Solution Design Section 6)"
    )


def _validate_metrics(metrics: dict, seed: int, variant: str) -> dict:
    """Ensure evaluation.evaluate() returns all required finite METRIC_KEYS."""
    if not isinstance(metrics, dict):
        raise TypeError(
            f"evaluation.evaluate() must return a dict, got {type(metrics).__name__}"
        )
    missing = [k for k in METRIC_KEYS if k not in metrics]
    if missing:
        raise KeyError(
            f"evaluation.evaluate() for {variant} seed {seed} is missing "
            f"required metric key(s): {missing}. Expected keys: {METRIC_KEYS}"
        )
    for key in METRIC_KEYS:
        val = metrics[key]
        if val is None or not np.isfinite(float(val)):
            raise ValueError(
                f"Metric {key!r} for {variant} seed {seed} is non-finite: {val!r}"
            )
    return metrics


def _run_ga_variant(
    ga_trainer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    variant: str,
    death_weight: float,
    supports_death_weight: bool,
) -> dict:
    """Invoke ga_trainer.train_ga with or without death_weight as supported."""
    if supports_death_weight:
        return ga_trainer.train_ga(
            X_train, y_train, seed=seed, death_weight=death_weight
        )
    if variant != "standard":
        raise TypeError(
            "ga_trainer.train_ga() does not accept a 'death_weight' parameter, "
            f"so variant {variant!r} cannot be run."
        )
    return ga_trainer.train_ga(X_train, y_train, seed=seed)


def _evaluate_hand_check_patients(
    data: dict,
    weights: np.ndarray,
    nn_model,
    fuzzy_system,
    patient_ids=HAND_CHECK_IDS,
) -> dict:
    """Evaluate reference walkthrough patients under training-split scaling."""
    checks = {}
    for pid in patient_ids:
        raw, scaled = data_prep.scale_patient(pid, data)
        risk = float(
            np.asarray(nn_model.predict_risk(scaled.reshape(1, -1), weights), dtype=float)
            .ravel()[0]
        )
        score, raw_label = fuzzy_system.advise(
            risk, float(raw["EF"]), float(raw["Creatinine"])
        )
        checks[str(pid)] = {
            "ID": int(pid),
            "split": str(raw["split"]),
            "outcome": int(raw["outcome"]),
            "EF": float(raw["EF"]),
            "Creatinine": float(raw["Creatinine"]),
            "risk": risk,
            "predicted": int(risk >= 0.5),
            "advice_score": float(score),
            "advice_label": _normalize_advice_label(raw_label),
        }
    return checks


def run_full_pipeline(
    data: dict,
    seeds=SEEDS,
    variants: tuple[str, ...] = ("standard", "weighted"),
    death_weight: float | None = None,
    modules: dict | None = None,
    results_dir: Path | None = None,
    strict_variants: bool = False,
) -> dict:
    """Run the 5-seed GA -> NN -> fuzzy pipeline and save all outputs.

    Parameters
    ----------
    variants : tuple of ("standard", "weighted")
        "standard" trains with death_weight=1.0; "weighted" trains with
        balanced death_weight (n_survivors / n_deaths on train, or custom
        ``death_weight``). If ``ga_trainer.train_ga`` does not yet accept
        ``death_weight`` and ``strict_variants`` is False, "weighted" is
        skipped with a warning so early integration checks still succeed.
    modules : dict | None
        Optional pre-loaded module mapping (used by automated tests).
    results_dir : Path | None
        Output directory override (defaults to ``data_prep.RESULTS_DIR``).
    """
    if modules is None:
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

    out_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    supports_dw = _supports_param(ga_trainer.train_ga, "death_weight")
    weighted_dw = (
        _default_weighted_death_weight(data["y_train"])
        if death_weight is None
        else float(death_weight)
    )
    if weighted_dw <= 0 or not np.isfinite(weighted_dw):
        raise ValueError(f"death_weight must be positive and finite, got {weighted_dw}")

    variant_specs: list[tuple[str, float]] = []
    for variant in variants:
        if variant == "standard":
            variant_specs.append(("standard", 1.0))
        elif variant == "weighted":
            if not supports_dw:
                if strict_variants:
                    raise TypeError(
                        "Requested weighted variant, but ga_trainer.train_ga() "
                        "does not accept a 'death_weight' parameter."
                    )
                print(
                    "[full] warning: ga_trainer.train_ga() has no 'death_weight' "
                    "parameter; skipping 'weighted' variant."
                )
                continue
            variant_specs.append(("weighted", weighted_dw))
        else:
            raise ValueError(f"Unknown variant {variant!r}; expected 'standard' or 'weighted'")

    if not variant_specs:
        raise ValueError("No runnable GA variants selected")

    variant_results = {}
    prediction_rows = []
    convergence_rows = []

    for variant, dw in variant_specs:
        runs = []
        for seed in seeds:
            ga_result = _run_ga_variant(
                ga_trainer,
                data["X_train"],
                data["y_train"],
                seed=seed,
                variant=variant,
                death_weight=dw,
                supports_death_weight=supports_dw,
            )
            for req_key in ("best_weights", "bsf_history", "acp_history"):
                if req_key not in ga_result:
                    raise KeyError(
                        f"ga_trainer.train_ga() missing required key {req_key!r}"
                    )

            weights = np.asarray(ga_result["best_weights"], dtype=float).ravel()
            if weights.size != N_WEIGHTS:
                raise ValueError(
                    f"GA returned {weights.size} weights, expected {N_WEIGHTS}"
                )
            if not np.isfinite(weights).all():
                raise ValueError(
                    f"GA returned non-finite weights for {variant} seed {seed}"
                )

            bsf_history = [float(v) for v in ga_result["bsf_history"]]
            acp_history = [float(v) for v in ga_result["acp_history"]]
            if not bsf_history or not acp_history:
                raise ValueError(
                    f"GA returned empty history for {variant} seed {seed}"
                )
            if len(bsf_history) != len(acp_history):
                raise ValueError(
                    f"BSF length ({len(bsf_history)}) != ACP length "
                    f"({len(acp_history)}) for {variant} seed {seed}"
                )
            if not (np.isfinite(bsf_history).all() and np.isfinite(acp_history).all()):
                raise ValueError(
                    f"Non-finite fitness in GA history for {variant} seed {seed}"
                )

            risk_test = np.asarray(
                nn_model.predict_risk(data["X_test"], weights), dtype=float
            ).ravel()
            if risk_test.size != len(data["y_test"]):
                raise ValueError(
                    f"nn_model.predict_risk returned {risk_test.size} values, "
                    f"expected {len(data['y_test'])}"
                )
            if not np.isfinite(risk_test).all():
                raise ValueError(
                    f"nn_model.predict_risk returned non-finite values for {variant} seed {seed}"
                )
            if risk_test.min() < 0.0 or risk_test.max() > 1.0:
                raise ValueError(
                    f"nn_model.predict_risk values outside [0, 1] "
                    f"([{risk_test.min():.4f}, {risk_test.max():.4f}])"
                )

            pred_test = (risk_test >= 0.5).astype(int)
            metrics = _validate_metrics(
                evaluation.evaluate(data["y_test"], pred_test, y_prob=risk_test),
                seed=int(seed),
                variant=variant,
            )

            scores = []
            labels = []
            for risk_i, ef_i, cr_i in zip(
                risk_test, data["test_ef"], data["test_creatinine"]
            ):
                score_i, label_i = fuzzy_system.advise(
                    float(risk_i), float(ef_i), float(cr_i)
                )
                score_val = float(score_i)
                if not np.isfinite(score_val) or not (0.0 <= score_val <= 100.0):
                    raise ValueError(
                        f"fuzzy_system.advise returned score {score_val!r} outside [0, 100]"
                    )
                scores.append(score_val)
                labels.append(_normalize_advice_label(label_i))
            scores_arr = np.asarray(scores, dtype=float)
            labels_arr = np.asarray(labels)

            # Preserve all 3 advice tiers in clinical escalation order even if count == 0.
            advice_groups = []
            for label in ADVICE_LABELS:
                mask = labels_arr == label
                advice_groups.append(
                    {
                        "label": label,
                        "count": int(mask.sum()),
                        "deaths": int(data["y_test"][mask].sum()),
                        "death_rate": (
                            float(data["y_test"][mask].mean())
                            if mask.any()
                            else None
                        ),
                    }
                )

            for pid, outcome, ef_i, cr_i, risk_i, pred_i, score_i, label_i in zip(
                data["ids_test"],
                data["y_test"],
                data["test_ef"],
                data["test_creatinine"],
                risk_test,
                pred_test,
                scores_arr,
                labels_arr,
            ):
                prediction_rows.append(
                    {
                        "variant": variant,
                        "seed": int(seed),
                        "ID": int(pid),
                        "outcome": int(outcome),
                        "EF": f"{float(ef_i):.2f}",
                        "Creatinine": f"{float(cr_i):.4f}",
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
                        "variant": variant,
                        "seed": int(seed),
                        "generation": generation,
                        "bsf": f"{bsf:.8f}",
                        "acp": f"{acp:.8f}",
                    }
                )

            runs.append(
                {
                    "variant": variant,
                    "death_weight": float(dw),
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
                    "generations": len(bsf_history),
                    "bsf_final": bsf_history[-1],
                    "acp_final": acp_history[-1],
                    "bsf_monotonic": bool(
                        all(
                            b >= a - 1e-12
                            for a, b in zip(bsf_history, bsf_history[1:])
                        )
                    ),
                    "hand_check": _evaluate_hand_check_patients(
                        data, weights, nn_model, fuzzy_system
                    ),
                }
            )

        flat_runs = [r["test_metrics"] for r in runs]
        variant_results[variant] = {
            "death_weight": float(dw),
            "runs": runs,
            "summary": summarize_runs(flat_runs),
        }

    primary_variant = variant_specs[0][0]
    results = {
        "seeds": [int(s) for s in seeds],
        "std_ddof": STD_DDOF,
        "advice_labels": list(ADVICE_LABELS),
        "primary_variant": primary_variant,
        "variants": variant_results,
        # Top-level aliases mirror primary_variant for backwards compatibility.
        "runs": variant_results[primary_variant]["runs"],
        "summary": variant_results[primary_variant]["summary"],
    }

    (out_dir / "full_results.json").write_text(
        json.dumps(_jsonable(results), indent=2), encoding="utf-8"
    )
    _write_csv(out_dir / "full_predictions.csv", prediction_rows)
    _write_csv(out_dir / "ga_convergence.csv", convergence_rows)
    _print_full_report(results, out_dir)
    return results


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_full_report(results: dict, out_dir: Path = RESULTS_DIR) -> None:
    for variant, block in results["variants"].items():
        dw = block["death_weight"]
        print(
            f"\n=== Full pipeline [{variant}, death_weight={dw:.4f}]: "
            "GA-trained NN + fuzzy logic (test set) ==="
        )
        header = f"{'metric':<18}{'mean':>9}{'std':>9}"
        print(header)
        print("-" * len(header))
        for key in METRIC_KEYS:
            if key in block["summary"]:
                entry = block["summary"][key]
                print(f"{key:<18}{entry['mean']:>9.4f}{entry['std']:>9.4f}")
        for run in block["runs"]:
            print(
                f"\nseed {run['seed']}: "
                f"BSF final={run['bsf_final']:.4f} ({run['generations']} gens), "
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
    print(f"\n[main] saved {out_dir / 'full_results.json'}")
    print(f"[main] saved {out_dir / 'full_predictions.csv'}")
    print(f"[main] saved {out_dir / 'ga_convergence.csv'}")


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
        "--variant",
        choices=("both", "standard", "weighted"),
        default="both",
        help="GA fitness variant(s) to run in full mode (default: both)",
    )
    parser.add_argument(
        "--death-weight",
        type=float,
        default=None,
        help="Weight multiplier on death errors for the 'weighted' GA variant "
        "(default: balanced training ratio n_survivors / n_deaths ~= 6.4016)",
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
            variants = (
                ("standard", "weighted")
                if args.variant == "both"
                else (args.variant,)
            )
            run_full_pipeline(
                data,
                seeds=seeds,
                variants=variants,
                death_weight=args.death_weight,
                strict_variants=(args.variant == "weighted"),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
