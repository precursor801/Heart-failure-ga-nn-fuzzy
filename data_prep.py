"""Data preparation for the Group 7 Heart Failure project (Member 1 / Leader).

The shared stratified 80/20 split is stored in Data/:
    heart_failure_train_80.csv -> 940 patients, 127 deaths (13.5%)
    heart_failure_test_20.csv  -> 236 patients,  32 deaths (13.6%)

The split is verified (shapes, 13.5% death share, disjoint patient IDs) and is
never re-shuffled, so every member trains and tests on the same patients.

Preprocessing is fitted on the training split only (no leakage):
    1. Missing feature values are imputed with training-set medians.
    2. The six features are min-max scaled to [0, 1] using training-set bounds.

Public API:
    FEATURES, ID_COLUMN, TARGET, SEEDS
    load_raw_split() -> (train_df, test_df)
    verify_split(train_df, test_df) -> summary dict
    prepare_data() -> dict of numpy arrays and preprocessing metadata
    get_patient(patient_id) -> raw patient record
    scale_patient(patient_id, data=None) -> (raw record, scaled feature vector)
    save_data_summary(data, path=None) -> writes results/data_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "results"
TRAIN_PATH = DATA_DIR / "heart_failure_train_80.csv"
TEST_PATH = DATA_DIR / "heart_failure_test_20.csv"

FEATURES = [
    "age",
    "EF",
    "Creatinine",
    "Urea nitrogen",
    "Anion gap",
    "Blood calcium",
]
ID_COLUMN = "ID"
TARGET = "outcome"

# Locked random seeds for all stochastic parts of the project (5 GA runs and
# the random-weight NN baseline).
SEEDS = [42, 123, 456, 789, 2024]

EXPECTED_TRAIN_ROWS = 940
EXPECTED_TEST_ROWS = 236
EXPECTED_TOTAL_DEATHS = 159
TARGET_DEATH_RATE = 0.135
DEATH_RATE_TOLERANCE = 0.005  # +/- 0.5 percentage point around 13.5%


def load_raw_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the shared 80/20 split CSVs without modifying them."""
    missing = [str(p) for p in (TRAIN_PATH, TEST_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split file(s): {', '.join(missing)}")
    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)


def verify_split(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Validate the shared split; raise ValueError on any integrity problem."""
    required = [ID_COLUMN, *FEATURES, TARGET]
    for name, df in (("train", train), ("test", test)):
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            raise ValueError(f"{name} split is missing columns: {missing_cols}")
        if df[TARGET].isna().any():
            raise ValueError(f"{name} split has blank outcome values")
        if not set(df[TARGET].unique()).issubset({0, 1}):
            raise ValueError(f"{name} split has non-binary outcome values")
        if df[ID_COLUMN].duplicated().any():
            raise ValueError(f"{name} split has duplicate patient IDs")

    overlap = set(train[ID_COLUMN]) & set(test[ID_COLUMN])
    if overlap:
        raise ValueError(f"Patient IDs appear in both splits: {sorted(overlap)[:5]}")

    if len(train) != EXPECTED_TRAIN_ROWS or len(test) != EXPECTED_TEST_ROWS:
        raise ValueError(
            "Unexpected split shapes: "
            f"train={len(train)} (expected {EXPECTED_TRAIN_ROWS}), "
            f"test={len(test)} (expected {EXPECTED_TEST_ROWS})"
        )

    total_deaths = int(train[TARGET].sum() + test[TARGET].sum())
    if total_deaths != EXPECTED_TOTAL_DEATHS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_DEATHS} total deaths, found {total_deaths}"
        )

    rates = {
        "train": float(train[TARGET].mean()),
        "test": float(test[TARGET].mean()),
        "overall": total_deaths / (len(train) + len(test)),
    }
    for split_name, rate in rates.items():
        if abs(rate - TARGET_DEATH_RATE) > DEATH_RATE_TOLERANCE:
            raise ValueError(
                f"{split_name} death rate {rate:.4%} is not close to 13.5%"
            )
    if abs(rates["train"] - rates["test"]) > 0.01:
        raise ValueError(
            f"Split does not look stratified: train={rates['train']:.4%}, "
            f"test={rates['test']:.4%}"
        )

    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_deaths": int(train[TARGET].sum()),
        "test_deaths": int(test[TARGET].sum()),
        "train_death_rate": round(rates["train"], 6),
        "test_death_rate": round(rates["test"], 6),
        "overall_death_rate": round(rates["overall"], 6),
        "missing_train": {
            k: int(v) for k, v in train[FEATURES].isna().sum().items() if v > 0
        },
        "missing_test": {
            k: int(v) for k, v in test[FEATURES].isna().sum().items() if v > 0
        },
        "seeds": list(SEEDS),
        "features": list(FEATURES),
    }


def prepare_data(verbose: bool = True) -> dict:
    """Load, verify, impute and scale the shared split (fit on train only)."""
    train, test = load_raw_split()
    summary = verify_split(train, test)

    medians = train[FEATURES].median()
    mins = train[FEATURES].min()
    maxs = train[FEATURES].max()
    if (maxs <= mins).any():
        raise ValueError("Degenerate feature range in training split")

    train_imputed = train[FEATURES].fillna(medians)
    test_imputed = test[FEATURES].fillna(medians)

    X_train = ((train_imputed - mins) / (maxs - mins)).to_numpy(dtype=float)
    X_test = ((test_imputed - mins) / (maxs - mins)).to_numpy(dtype=float)

    if np.isnan(X_train).any() or np.isnan(X_test).any():
        raise ValueError("NaN values remain after imputation and scaling")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Non-finite values remain after scaling")
    if X_train.min() < 0.0 or X_train.max() > 1.0:
        raise ValueError("Training features outside [0, 1] after scaling")
    # The test split can fall slightly outside [0, 1] where a test patient is
    # more extreme than any training patient (e.g. lower anion gap). Keep the
    # training-fit bounds as-is (no clipping) to match the design.

    data = {
        "features": list(FEATURES),
        "X_train": X_train,
        "y_train": train[TARGET].to_numpy(dtype=int),
        "X_test": X_test,
        "y_test": test[TARGET].to_numpy(dtype=int),
        "ids_train": train[ID_COLUMN].to_numpy(dtype=int),
        "ids_test": test[ID_COLUMN].to_numpy(dtype=int),
        # Raw (unscaled) values for the fuzzy layer: EF and creatinine are
        # capped/interpreted in clinical units, not scaled units.
        "train_ef": train_imputed["EF"].to_numpy(dtype=float),
        "train_creatinine": train_imputed["Creatinine"].to_numpy(dtype=float),
        "test_ef": test_imputed["EF"].to_numpy(dtype=float),
        "test_creatinine": test_imputed["Creatinine"].to_numpy(dtype=float),
        "train_raw": train,
        "test_raw": test,
        "medians": {k: float(v) for k, v in medians.items()},
        "mins": {k: float(v) for k, v in mins.items()},
        "maxs": {k: float(v) for k, v in maxs.items()},
        "summary": summary,
    }

    if verbose:
        print(
            f"[data_prep] train {summary['train_rows']} rows / "
            f"{summary['train_deaths']} deaths ({summary['train_death_rate']:.2%}), "
            f"test {summary['test_rows']} rows / "
            f"{summary['test_deaths']} deaths ({summary['test_death_rate']:.2%})"
        )
        print(
            "[data_prep] imputed with train medians: "
            f"train={summary['missing_train'] or 'none'}, "
            f"test={summary['missing_test'] or 'none'}"
        )
        print(f"[data_prep] locked seeds: {SEEDS}")
    return data


def _all_patients() -> pd.DataFrame:
    train, test = load_raw_split()
    train = train.assign(split="train")
    test = test.assign(split="test")
    return pd.concat([train, test], ignore_index=True)


def get_patient(patient_id: int) -> dict:
    """Return the raw record for one patient ID (from train or test split)."""
    both = _all_patients()
    rows = both[both[ID_COLUMN] == patient_id]
    if rows.empty:
        raise KeyError(f"Patient ID {patient_id} not found in dataset")
    if len(rows) > 1:
        raise ValueError(f"Patient ID {patient_id} appears more than once")
    record = rows.iloc[0].to_dict()
    return {
        k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()
    }


def scale_patient(patient_id: int, data: dict | None = None) -> tuple[dict, np.ndarray]:
    """Return (raw record, scaled 6-feature vector) using training bounds."""
    if data is None:
        data = prepare_data(verbose=False)
    raw = get_patient(patient_id)
    values = np.array([raw[f] for f in FEATURES], dtype=float)
    medians = np.array([data["medians"][f] for f in FEATURES], dtype=float)
    mins = np.array([data["mins"][f] for f in FEATURES], dtype=float)
    maxs = np.array([data["maxs"][f] for f in FEATURES], dtype=float)
    values = np.where(np.isnan(values), medians, values)
    scaled = (values - mins) / (maxs - mins)
    return raw, scaled


def save_data_summary(data: dict, path: Path | None = None) -> Path:
    """Write the data split and preprocessing summary to results/."""
    path = RESULTS_DIR / "data_summary.json" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": data["summary"],
        "feature_order": data["features"],
        "medians_fit_on_train": data["medians"],
        "mins_fit_on_train": data["mins"],
        "maxs_fit_on_train": data["maxs"],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    prepared = prepare_data()
    out_path = save_data_summary(prepared)
    print(f"[data_prep] saved summary -> {out_path}")
    raw_182755, scaled_182755 = scale_patient(182755, prepared)
    print(
        "[data_prep] patient 182755 raw: "
        + ", ".join(f"{f}={raw_182755[f]}" for f in FEATURES)
    )
    print(
        "[data_prep] patient 182755 scaled (train bounds): "
        + ", ".join(f"{f}={v:.4f}" for f, v in zip(FEATURES, scaled_182755))
    )
