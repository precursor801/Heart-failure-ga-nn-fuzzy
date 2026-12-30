"""Automated leader tests for data_prep.py and main.py.

Verifies:
1. Data split integrity and train-only imputation/scaling (no leakage).
2. Hand-check reference math for Patient 182755 (Design §7) and Patient 191838 (Excel).
3. Leader baseline reproducibility and ddof=1 summary statistics.
4. Full Stage 4 integration (standard + weighted GA variants, CSV/JSON outputs,
   clinical advice ordering with zero-count preservation, and contract error checks)
   using in-memory mock teammate modules so no teammate files are created.
"""

from __future__ import annotations

import csv
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import data_prep
import main


def _table10_example_weights() -> np.ndarray:
    """Pack Solution Design Table 10 illustrative weights into 33 row-major genes."""
    # Table 10 lists weights grouped by hidden neuron h1..h4 (each has 6 input weights).
    by_neuron = np.array(
        [
            [0.8, -0.9, 1.1, 1.3, 0.6, -0.8],
            [-0.6, 0.4, 0.6, -0.5, -0.7, 0.9],
            [0.5, 0.7, -0.4, 0.8, 0.3, -0.6],
            [1.2, -0.3, 0.9, 0.7, 0.5, -0.4],
        ],
        dtype=float,
    )
    W1 = by_neuron.T  # shape (6, 4), row-major matches main.decode_nn_weights
    b1 = np.array([-0.5, 0.2, -0.3, 0.1], dtype=float)
    W2 = np.array([1.5, -0.8, 1.1, 0.9], dtype=float)
    b2 = np.array([-1.2], dtype=float)
    return np.concatenate([W1.ravel(), b1, W2, b2])


def _make_mock_modules(
    *,
    support_death_weight: bool = True,
    use_full_labels: bool = False,
    collapse_to_two_tiers: bool = False,
    bad_metric_key: bool = False,
    bad_label: bool = False,
    bad_score: bool = False,
) -> dict:
    """Build in-memory mock teammate modules matching the README contracts."""
    nn_mod = types.SimpleNamespace(predict_risk=main.nn_forward)

    def _train_impl(X_train, y_train, seed=42, death_weight=1.0):
        rng = np.random.default_rng(int(seed) + int(round(death_weight * 100)))
        weights = rng.uniform(-1.0, 1.0, size=main.N_WEIGHTS)
        # Monotonic non-decreasing BSF and slightly lower ACP over 10 mock gens
        bsf = np.linspace(0.70, 0.82, 10)
        acp = bsf - 0.05
        return {
            "best_weights": weights,
            "bsf_history": bsf.tolist(),
            "acp_history": acp.tolist(),
        }

    if support_death_weight:
        ga_mod = types.SimpleNamespace(train_ga=_train_impl)
    else:
        def _train_no_dw(X_train, y_train, seed=42):
            return _train_impl(X_train, y_train, seed=seed, death_weight=1.0)

        ga_mod = types.SimpleNamespace(train_ga=_train_no_dw)

    def _advise(risk, ef, creatinine):
        if bad_score:
            return 150.0, "Discuss"
        if bad_label:
            return 50.0, "EscalateImmediately"
        score = float(np.clip(risk * 100.0, 0.0, 100.0))
        if collapse_to_two_tiers:
            # Force zero patients in Discuss to test zero-count tier preservation
            score = min(score, 60.0)
        if score < 25.0:
            label = "Continue current care" if use_full_labels else "Continue"
        elif score < 75.0:
            label = "Observe and reassess later" if use_full_labels else "Observe"
        else:
            label = "Discuss with the doctor now" if use_full_labels else "Discuss"
        return score, label

    fuzzy_mod = types.SimpleNamespace(advise=_advise)

    def _evaluate(y_true, y_pred, y_prob=None):
        metrics = main.classification_metrics(y_true, y_pred, y_score=y_prob)
        if bad_metric_key:
            metrics["recall"] = metrics.pop("death_recall")
        return metrics

    eval_mod = types.SimpleNamespace(evaluate=_evaluate)

    return {
        "nn_model": nn_mod,
        "ga_trainer": ga_mod,
        "fuzzy_system": fuzzy_mod,
        "evaluation": eval_mod,
    }


class TestLeaderPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = data_prep.prepare_data(verbose=False)
        cls.example_weights = _table10_example_weights()

    def test_data_prep_split_and_no_leakage(self):
        self.assertEqual(self.data["X_train"].shape, (940, 6))
        self.assertEqual(self.data["X_test"].shape, (236, 6))
        self.assertEqual(int(self.data["y_train"].sum()), 127)
        self.assertEqual(int(self.data["y_test"].sum()), 32)
        self.assertEqual(
            len(set(self.data["ids_train"]) & set(self.data["ids_test"])), 0
        )
        self.assertAlmostEqual(self.data["medians"]["Blood calcium"], 8.5, places=6)
        self.assertGreaterEqual(float(self.data["X_train"].min()), 0.0)
        self.assertLessEqual(float(self.data["X_train"].max()), 1.0)
        self.assertTrue(np.isfinite(self.data["X_test"]).all())

    def test_hand_check_182755_and_191838(self):
        train_df, test_df = data_prep.load_raw_split()
        both = pd.concat([train_df, test_df], ignore_index=True)
        full_mins = np.array([both[f].min() for f in data_prep.FEATURES], dtype=float)
        full_maxs = np.array([both[f].max() for f in data_prep.FEATURES], dtype=float)

        # Patient 182755 (Solution Design Section 7; in train split)
        raw_182755, scaled_train_182755 = data_prep.scale_patient(182755, self.data)
        self.assertEqual(raw_182755["split"], "train")
        self.assertEqual(raw_182755["outcome"], 1)

        raw_vec = np.array([raw_182755[f] for f in data_prep.FEATURES], dtype=float)
        scaled_full_182755 = (raw_vec - full_mins) / (full_maxs - full_mins)
        risk_full = float(main.nn_forward(scaled_full_182755, self.example_weights)[0])
        risk_train = float(main.nn_forward(scaled_train_182755, self.example_weights)[0])
        self.assertAlmostEqual(risk_full, 0.5867, places=3)
        self.assertAlmostEqual(risk_train, 0.5855, places=3)

        # Patient 191838 (Excel Hand check sheet; in test split)
        raw_191838 = data_prep.get_patient(191838)
        self.assertEqual(raw_191838["split"], "test")
        raw_vec_2 = np.array([raw_191838[f] for f in data_prep.FEATURES], dtype=float)
        scaled_full_191838 = (raw_vec_2 - full_mins) / (full_maxs - full_mins)
        risk_191838 = float(main.nn_forward(scaled_full_191838, self.example_weights)[0])
        self.assertAlmostEqual(risk_191838, 0.650, places=3)

    def test_summarize_runs_uses_sample_std(self):
        runs = [{"accuracy": 0.4}, {"accuracy": 0.6}]
        summary = main.summarize_runs(runs)
        self.assertAlmostEqual(summary["accuracy"]["mean"], 0.5, places=9)
        self.assertAlmostEqual(
            summary["accuracy"]["std"], float(np.std([0.4, 0.6], ddof=1)), places=9
        )
        single = main.summarize_runs([{"accuracy": 0.4}])
        self.assertEqual(single["accuracy"]["std"], 0.0)

    def test_full_pipeline_both_variants_with_mocks(self):
        mocks = _make_mock_modules(
            support_death_weight=True,
            use_full_labels=True,
            collapse_to_two_tiers=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            results = main.run_full_pipeline(
                self.data,
                seeds=data_prep.SEEDS[:2],
                variants=("standard", "weighted"),
                modules=mocks,
                results_dir=out_dir,
            )

            self.assertEqual(results["std_ddof"], 1)
            self.assertEqual(set(results["variants"].keys()), {"standard", "weighted"})
            self.assertAlmostEqual(results["variants"]["standard"]["death_weight"], 1.0)
            self.assertAlmostEqual(
                results["variants"]["weighted"]["death_weight"], 813 / 127, places=6
            )

            # Check clinical order & zero-count tier preservation
            first_run = results["variants"]["standard"]["runs"][0]
            labels = [g["label"] for g in first_run["advice_groups"]]
            self.assertEqual(labels, ["Continue", "Observe", "Discuss"])
            discuss_group = first_run["advice_groups"][2]
            self.assertEqual(discuss_group["count"], 0)
            self.assertIsNone(discuss_group["death_rate"])

            # Check reference hand-check patients are recorded
            self.assertEqual(first_run["hand_check"]["182755"]["split"], "train")
            self.assertEqual(first_run["hand_check"]["191838"]["split"], "test")

            # Verify files on disk
            saved_json = json.loads((out_dir / "full_results.json").read_text(encoding="utf-8"))
            self.assertIn("variants", saved_json)

            with (out_dir / "full_predictions.csv").open(encoding="utf-8") as fh:
                pred_rows = list(csv.DictReader(fh))
            # 2 variants * 2 seeds * 236 test rows
            self.assertEqual(len(pred_rows), 2 * 2 * 236)
            for col in ("variant", "seed", "ID", "outcome", "EF", "Creatinine", "risk", "advice_label"):
                self.assertIn(col, pred_rows[0])

            with (out_dir / "ga_convergence.csv").open(encoding="utf-8") as fh:
                conv_rows = list(csv.DictReader(fh))
            # 2 variants * 2 seeds * 10 mock generations
            self.assertEqual(len(conv_rows), 2 * 2 * 10)

    def test_full_pipeline_fallback_without_death_weight(self):
        mocks = _make_mock_modules(support_death_weight=False)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            results = main.run_full_pipeline(
                self.data,
                seeds=data_prep.SEEDS[:1],
                variants=("standard", "weighted"),
                modules=mocks,
                results_dir=out_dir,
                strict_variants=False,
            )
            self.assertEqual(list(results["variants"].keys()), ["standard"])

            with self.assertRaises(TypeError):
                main.run_full_pipeline(
                    self.data,
                    seeds=data_prep.SEEDS[:1],
                    variants=("weighted",),
                    modules=mocks,
                    results_dir=out_dir,
                    strict_variants=True,
                )

    def test_contract_validation_catches_bad_teammate_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with self.assertRaises(KeyError):
                main.run_full_pipeline(
                    self.data,
                    seeds=data_prep.SEEDS[:1],
                    variants=("standard",),
                    modules=_make_mock_modules(bad_metric_key=True),
                    results_dir=out_dir,
                )
            with self.assertRaises(ValueError):
                main.run_full_pipeline(
                    self.data,
                    seeds=data_prep.SEEDS[:1],
                    variants=("standard",),
                    modules=_make_mock_modules(bad_label=True),
                    results_dir=out_dir,
                )
            with self.assertRaises(ValueError):
                main.run_full_pipeline(
                    self.data,
                    seeds=data_prep.SEEDS[:1],
                    variants=("standard",),
                    modules=_make_mock_modules(bad_score=True),
                    results_dir=out_dir,
                )


if __name__ == "__main__":
    unittest.main()
