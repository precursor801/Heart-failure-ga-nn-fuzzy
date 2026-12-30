# Heart Failure Risk Prediction: GA-Trained Neural Network with Fuzzy Logic Advice

**CI S1 G1 — Group 7**

Hybrid computational intelligence system that predicts in-hospital mortality risk for ICU heart failure patients and converts that risk into caregiver advice.

| Role | Technique | What it does |
|---|---|---|
| Search | Genetic Algorithm (GA) | Finds the 33 weights and biases of the neural network on the training data (no backpropagation). |
| Learn | Neural Network (NN) | Maps 6 scaled clinical features to a continuous mortality risk in `[0, 1]`. |
| Reason | Fuzzy Logic (FL) | Combines NN risk, raw ejection fraction (EF) and capped creatinine into an advice score (0–100) and label: **Continue**, **Observe**, or **Discuss**. |

## Dataset

- Source: Zhou et al. (2021), ICU heart failure mortality dataset derived from MIMIC-III, Dryad DOI: [10.5061/dryad.0p2ngf1zd](https://datadryad.org/dataset/doi:10.5061/dryad.0p2ngf1zd)
- 1,176 patients after removing the record with a blank outcome; 159 in-hospital deaths (13.5%) vs 1,017 survivors.
- Six input features: `age`, `EF`, `Creatinine`, `Urea nitrogen`, `Anion gap`, `Blood calcium`.
- Shared stratified 80/20 split (never re-shuffled):
  - `Data/heart_failure_train_80.csv` — 940 patients, 127 deaths (13.51%)
  - `Data/heart_failure_test_20.csv` — 236 patients, 32 deaths (13.56%)
  - `Data/Heart_Failure_6_Features.xlsx` — raw feature workbook and reference calculations

### Preprocessing (no leakage)

Fit on the training split only:

1. Impute missing feature values with training-set medians (the single missing test-set blood calcium is filled with 8.5).
2. Min-max scale the six features to `[0, 1]` using training-set min/max. Test values may fall slightly outside `[0, 1]` where a test patient is more extreme than any training patient (e.g., anion gap).

## System Pipeline

```
Data split -> preprocessing -> GA-trained 6-4-1 NN (risk 0-1) -> fuzzy system -> caregiver advice
                                        |
                                 risk >= 0.5 -> predicted death (classification metrics)
```

### Neural network

- Topology: 6 inputs -> 4 hidden neurons (sigmoid) -> 1 output (sigmoid)
- 33 parameters: `W1` 6x4 (24), `b1` (4), `W2` 4x1 (4), `b2` (1)
- Weight layout (row-major / input-major): genes 1-24 -> `W1.reshape(6, 4)` (row = input feature, col = hidden neuron), 25-28 -> `b1`, 29-32 -> `W2.reshape(4, 1)`, 33 -> `b2`.
  - Note on Solution Design Table 10: Table 10 lists example weights grouped by hidden neuron (`h1`..`h4`), which are the **columns** of `W1` (i.e. `W1 = np.array([h1_w, h2_w, h3_w, h4_w]).T`, then `W1.ravel()`).
  - To prevent encoding mismatches, `ga_trainer.py` should import and call `nn_model.predict_risk` directly instead of reimplementing the forward pass.

### Genetic algorithm

- Real-valued chromosome of 33 genes in `[-5, 5]`
- Population 60, 200 generations
- Fitness `1 / (1 + MSE)` on training data only
- Tournament selection (size 3), arithmetic crossover (p = 0.9), Gaussian mutation (per-gene p = 0.1, sigma = 0.5), elitism top 2
- Optional weighting of death errors

### Fuzzy system

- Zero-order Sugeno, 3 inputs: NN risk (0-1), raw EF (15-75%), creatinine capped at 3.5 mg/dL
- Triangular membership functions, 27 expert rules (AND = min)
- Output singletons: Continue = 0, Observe = 50, Discuss = 100
- Weighted-average defuzzification; thresholds: `< 25` Continue, `25 to < 75` Observe, `>= 75` Discuss

## Repository Structure

```
data_prep.py        Split verification, train-only imputation/scaling, locked seeds (Leader)
main.py             Pipeline entry point, logistic baselines, random-weight NN,
                    full-pipeline integration (standard + weighted GA) and exports (Leader)
test_pipeline.py    Automated checks for data prep, hand-check math, and Stage 4 contracts
requirements.txt    Python package dependencies
results/            Saved outputs used by all members for tables and charts
  data_summary.json
  leader_results.json
  leader_baselines.csv
Data/               Shared dataset and fixed train/test split
Documentaions/      Proposal, workflow guide and solution design (not tracked in git)
```

Teammate modules to be added at the repository root:

| File | Owner | Responsibility |
|---|---|---|
| `nn_model.py` | Member 2 | 6-4-1 forward pass, 33 weights, risk >= 0.5 check |
| `ga_trainer.py` | Member 3 | GA training over 5 seeds, BSF/ACP histories |
| `fuzzy_system.py` | Member 4 | Membership functions, 27 rules, advice score and label |
| `evaluation.py` | Member 5 | Scorecard, 4-model comparison, charts, summary |

## Locked Random Seeds

All stochastic parts use the same 5 seeds, defined in `data_prep.py`:

```python
SEEDS = [42, 123, 456, 789, 2024]
```

Every member must use these seeds and the shared files in `results/`; do not re-split the data or re-run GA with different seeds.

## Running

Install dependencies with:

```bash
pip install -r requirements.txt
```

```bash
# Data verification/summary only
python data_prep.py

# Leader stage: data prep + logistic baselines + random-weight NN
python main.py --mode leader

# Full integrated pipeline once teammate modules exist (5 seeds, standard + weighted GA)
python main.py --mode full

# Quick single-seed integration check (full pipeline only)
python main.py --mode full --quick

# Run only weighted GA with a custom death-error weight
python main.py --mode full --variant weighted --death-weight 6.4

# Run leader unit & mock-integration tests
python -m unittest test_pipeline.py -v
```

`python main.py` with no flags runs the leader stage and also runs the full pipeline automatically if all four teammate modules are present.

### Expected module interfaces (leader maintains `main.py`)

```python
# nn_model.py
predict_risk(X, weights) -> np.ndarray  # shape (n,), finite risk in [0, 1]

# ga_trainer.py
# death_weight=1.0 is standard MSE; main.py also runs a weighted variant
# using balanced train ratio n_survivors / n_deaths (~6.4016) by default.
train_ga(X_train, y_train, seed=..., death_weight=1.0) -> {
    "best_weights": array-like (33,),
    "bsf_history": array-like (200,),
    "acp_history": array-like (200,),
}

# fuzzy_system.py
# Canonical labels: "Continue", "Observe", "Discuss"
# (Full phrases from Solution Design Section 6 are also normalized by main.py.)
advise(risk, ef, creatinine) -> (score, label)  # score in [0, 100]

# evaluation.py
# Must return a dict containing all 7 keys below:
#   "accuracy", "death_recall", "precision", "f1",
#   "balanced_accuracy", "roc_auc", "pr_auc"
evaluate(y_true, y_pred, y_prob=...) -> dict
```

Shared conventions across `main.py` and `evaluation.py`:

- Multi-seed `mean ± std` uses **sample standard deviation (`ddof=1`)** across the 5 locked seeds (`0.0` for single-seed `--quick` runs).
- `results/full_predictions.csv` includes `variant, seed, ID, outcome, EF, Creatinine, risk, predicted, advice_score, advice_label` so Member 4 and Member 5 can plot advice distributions and compare standard vs. weighted GA directly from `results/` without re-running GA.
- `results/full_results.json` always reports all three advice tiers in clinical order (`Continue`, `Observe`, `Discuss`), including zero-count tiers.
- If a teammate's final function names/signatures differ, the leader adapts the calls in `main.py`.

## Current Results

Leader-owned baselines on the held-out 20% test set (236 patients, 32 deaths):

| Model | Accuracy | Death recall | Precision | F1 | Balanced accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (default) | 0.869 | 0.031 | 1.000 | 0.061 | 0.516 | 0.752 | 0.396 |
| Logistic Regression (`class_weight="balanced"`) | 0.725 | 0.562 | 0.261 | 0.356 | 0.656 | 0.739 | 0.395 |
| Random-weight NN (5-seed mean) | 0.333 | 0.700 | 0.132 | 0.218 | 0.488 | 0.504 | 0.171 |

Notes:

- The default logistic baseline predicts only 1 death (1/32 deaths caught), showing why recall/F1/balanced accuracy matter alongside accuracy.
- The balanced baseline catches 18/32 deaths with 51 false positives.
- Random-weight NN risk outputs are not stuck at 0 or 1, but performance is poor without GA training (accuracy varies 0.136-0.568 across seeds).
- Full GA + NN + fuzzy results are not yet available; they depend on the teammate modules.

Saved outputs: `results/data_summary.json`, `results/leader_results.json`, `results/leader_baselines.csv`.

## Hand-Check Reference

Patient ID `182755` (actual outcome = 1, died; located in the **training** split):

- Raw: age 78, EF 55%, creatinine 1.30 mg/dL, urea nitrogen 32.73, anion gap 12.55, blood calcium 8.32
- Example weights from Solution Design Table 10:
  - Using full-dataset scaling ranges (as shown for illustration in Table 9): NN risk = `0.5867` (`0.587` rounded, >= 0.5 -> predicted death)
  - Using training-split scaling bounds (`data_prep.scale_patient(182755)`): NN risk = `0.5855` (small difference because training-split `Anion gap` min is `6.8889` vs. full-dataset min `6.6364`)
- Fuzzy inputs: risk 0.587, EF 55, creatinine 1.30 -> advice score `64.0` -> `Observe` (`Observe and reassess later`)

Test-split reference patient: Patient ID `191838` (actual outcome = 1, died; located in the **test** split and used in `Data/Heart_Failure_6_Features.xlsx`'s `Hand check` sheet, example-weight risk = `0.650`). Both `182755` and `191838` are logged under `hand_check` in `results/full_results.json`.

## Group Members

Group 7 (CI S1 G1), five members; names and matric IDs are withheld from this public repository.

| Role | Responsibility |
|---|---|
| Member 1 (Leader) | Data preparation, baseline models, pipeline integration, report |
| Member 2 | Neural network model and forward pass |
| Member 3 | Genetic algorithm trainer and convergence analysis |
| Member 4 | Fuzzy inference system |
| Member 5 | Evaluation, comparison table, charts and summary |

## References

1. Zhou et al. (2021). ICU heart failure mortality dataset (derived from MIMIC-III). Dryad Digital Repository. https://datadryad.org/dataset/doi:10.5061/dryad.0p2ngf1zd
2. MIMIC-III Clinical Database, MIT Laboratory for Computational Physiology.
3. scikit-learn: machine learning library used for logistic regression baselines and metrics.
