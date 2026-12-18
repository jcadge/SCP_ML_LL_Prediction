# Hessam Polymers

This repository contains the data-processing, machine-learning, uncertainty-analysis, prediction, and optimization workflow used to study and predict polymer repeat-unit properties.

The primary target is **LL**, a limiting length/property reported in `data/computed_LL.txt`. The code:

1. converts monomer-level descriptors into repeat-unit features;
2. creates train, validation, and test splits;
3. compares four-feature combinations and a seven-feature model;
4. trains Random Forest (RF), Gradient Boosting (GB), and multivariate linear regression (MLR) baselines;
5. ranks models and identifies the strongest candidates;
6. calculates permutation and SHAP feature importance;
7. predicts LL for every repeat unit in the combinatorial library;
8. optimizes descriptor space for high predicted LL.

Run Python scripts from the repository root unless a command below says otherwise. Scripts use paths beginning with `./data`, `./models`, and `./figures`.

## Scientific workflow

```text
Monomer and repeat-unit input data
             |
             v
Descriptor calculation / LPP calculation
             |
             v
process_data.py
             |
             v
Training data: data/cleaned_data.csv
Prediction data: data/cleaned_data_for_prediction.csv
             |
             v
generate_splits.py
             |
             v
train / validation / test splits
             |
             v
generate_models.py + get_mlr_models.py
             |
             v
Pickled models and performance CSVs
             |
             v
Model ranking (CV + holdout stability)
             |
             v
Top RF and GB models
             |
             +----------------------------+
             v                            v
feature_importance.py              get_predictions.py
             |                            |
             v                            v
PFI / SHAP outputs                predictions_v2.csv
                                           |
                                           v
optimization.py
```

## Target and descriptors

The ML target is `LL`.

| Descriptor | Meaning used in this repository |
|---|---|
| `Num_Monomers` | Number of monomers in the repeat unit |
| `Repeat_Unit_Length` | Sum of the monomer lengths in `data/lengths.txt` |
| `Linear_Abs_Dipole_Density` | Absolute sum of monomer dipoles divided by repeat-unit length |
| `Max_HOMO` | Least-negative HOMO energy among the monomers |
| `Hole_Tunneling_Barrier` | Difference between the maximum and minimum HOMO values |
| `Through_Bond_Coupling` | Negative geometric mean of the absolute monomer transmission values |
| `LPP` | Planarity persistence length, supplied by the LPP calculation |

The seven-model descriptor set is `Max_HOMO`, `Hole_Tunneling_Barrier`, `Through_Bond_Coupling`, `LPP`, `Linear_Abs_Dipole_Density`, `Repeat_Unit_Length`, and `Num_Monomers`.

## Setup

Python 3 is required. A virtual environment is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository pins packages in `requirements.txt`, including pandas, NumPy, SciPy, scikit-learn, SHAP, matplotlib, seaborn, plotly, and pymoo.

## Quick start: use the committed results

The repository already contains processed data, trained models, rankings, importance results, figures, and predictions.

- Training and split data: `data/cleaned_data_with_splits.csv`
- Combinatorial prediction data: `data/cleaned_data_for_prediction.csv`
- Full predictions: `data/predictions_v2.csv`
- RF/GB/MLR performance: `models/*_model_results.csv`
- Ranked top-five results: `models/top5_*_model_results.csv`
- Trained RF/GB/MLR models: `models/*.pkl`
- PFI and SHAP tables/plots: `importances/`
- Overall figures: `figures/`

These files can be inspected directly (e.g. with pandas or an image viewer) without rerunning the pipeline.

## Full reproducible pipeline

### A. Generate repeat-unit combinations

`data/all_repeat_unit_combinations.txt` enumerates candidate repeat units (one per colon-separated line), generated from the monomer names up to a selected repeat-unit length. This file is already committed; the code that generated it is not included in this repository, so regenerate it only if the candidate monomer set or maximum repeat-unit length changes, using equivalent combinatorial logic.

### B. Calculate planarity persistence length

The LPP workflow requires dimer torsional potential `.xvg` files under `data/flatness/<monomer1>_<monomer2>/`.

Run:

```bash
python lpp_from_dimers.py
```

This creates `data/LPP_all_combinations.txt`. The script:

- expands each repeat unit over a specified polymer degree;
- reads dimer torsional distributions;
- convolves adjacent dimer distributions;
- calculates the chain length at which the flat-chain probability falls below a threshold;
- writes successful calculations to the output file.

`data/LPP.txt` contains known LPP values for the training repeat units. `Calculate_LPP/flatness/` is a copy of the external flatness-input area and is not used directly by the main script.

### C. Process descriptors

```bash
python process_data.py
```

Inputs:

- `data/all_repeat_unit_combinations.txt`
- `data/dipole.txt`
- `data/lengths.txt`
- `data/HOMO.txt`
- `data/transmission.txt`
- `data/LPP_all_combinations.txt`

Output:

- `data/cleaned_data_for_prediction.csv`

The script does not add `LL` values to the combinatorial library because those values are predictions rather than measured values.

For the training set, `data/computed_LL.txt` supplies measured/known LL values and `data/cleaned_data.csv` is the prepared training table with derived descriptor columns.

### D. Create splits and feature sets

```bash
python generate_splits.py
python feature_analysis.py
```

`generate_splits.py` creates:

- `feature_sets.txt`: the 20 combinations of four features that contain `Max_HOMO`;
- `data/cleaned_data_with_splits.csv`: stratified train/validation/test membership;
- `data/cleaned_data_with_splits_extrapolation.csv`: alternate split with the highest LL values reserved for test;
- `figures/LL_distribution_by_set.png`;
- `figures/LL_distribution_by_set_extrapolation.png`.

The committed `feature_sets.txt` also contains an additional set 21, which uses all seven descriptors. If you rerun `generate_splits.py`, append that seven-feature set before rerunning model generation if set 21 is required.

The default split is 70% train, 20% validation, and 10% test. The minimum and maximum LL values are forced into training. The split uses quantile bins where possible and is reproducible with random seed 42.

`feature_analysis.py` generates:

- `figures/correlation_map.png`;
- `figures/feature_ranges.png`.

### E. Train models

Train RF and GB models:

```bash
python generate_models.py
```

For every entry in `feature_sets.txt`, the script:

- uses 5-fold cross-validation for randomized hyperparameter search;
- evaluates candidates against validation RMSE;
- combines CV RMSE and validation RMSE with equal 0.5 weights;
- evaluates the final model on test data;
- calculates leave-one-out and 5-fold metrics;
- writes model plots and `.pkl` files to `models/`.

Train MLR baselines:

```bash
python get_mlr_models.py
```

MLR uses standardized feature values and Linear Regression. The code exports performance and plots but, because the scaler is fitted inside the training loop, users must retain or refit the scaler before applying an MLR pickle to raw data.

### F. Rank models

Model ranking combines the RF and GB result tables (`models/rf_model_results.csv` and `models/gb_model_results.csv`) and ranks candidates using cross-validation and holdout-stability metrics rather than only test RMSE, since the test set is small. The ranked top five per model type are committed as:

- `models/top5_rf_model_results.csv`
- `models/top5_gb_model_results.csv`

These tables are precomputed and used directly by `feature_importance.py` and `get_predictions.py`. The ranking code itself is not included in this repository; if you retrain models and need to regenerate these tables, apply the same combined CV/holdout-stability ranking to the new `rf_model_results.csv` and `gb_model_results.csv` outputs.

### G. Calculate feature importance

```bash
python feature_importance.py
```

The script uses:

- permutation feature importance (PFI) on the test set;
- SHAP values for the test set;
- the top RF and GB models from the ranking tables.

Outputs are written to `importances/<MODEL>-<NUMBER>_<METHOD>.csv` and the corresponding `.png` files.

### H. Predict the candidate library

```bash
python get_predictions.py
```

This script loads the top-ranked RF and GB models and writes `data/predictions_v2.csv`.

GB predictions include:

- individual top-model predictions;
- `GB_mean_prediction`;
- `GB_prediction_sd`, a between-model standard deviation.

RF predictions include:

- individual top-model predictions;
- each forest's individual-tree standard deviation;
- `RF_mean_prediction`;
- `RF_prediction_sd`, a between-model standard deviation;
- `RF_mean_tree_sd`, mean within-forest tree disagreement.

Model 21 is loaded for comparison but excluded from the ensemble mean and ensemble disagreement columns.

### I. Optimize predicted LL

The default model in `optimization.py` is `RF-21`. To change it, edit:

```python
MODEL_NAME = "RF-21"
```

For example, use `GB-14` or another available `RF-*`/`GB-*` model. Then run:

```bash
python optimization.py
```

The script:

- reads the observed descriptor bounds;
- allows 20% extrapolation outside those bounds;
- prevents selected lower bounds from becoming negative for physical descriptors;
- rounds `Num_Monomers` to an integer;
- uses a pymoo genetic algorithm to maximize predicted LL;
- writes `optimization_results/optimization_candidates_<MODEL>.csv`;
- writes `optimization_results/optimization_convergence_<MODEL>.png`.

Because the optimization is descriptor-space optimization rather than a chemically generated polymer sequence, inspect candidate descriptors and confirm physical validity before synthesizing or selecting a candidate.

## Python scripts

| File | Purpose |
|---|---|
| `process_data.py` | Builds repeat-unit features and prediction input |
| `lpp_from_dimers.py` | Computes LPP from dimer torsional potentials |
| `generate_splits.py` | Generates feature sets and train/validation/test splits |
| `feature_analysis.py` | Generates correlation and descriptor-range plots |
| `generate_models.py` | Trains and evaluates RF and GB models |
| `get_mlr_models.py` | Trains MLR baselines |
| `feature_importance.py` | Calculates PFI and SHAP outputs for top models |
| `get_predictions.py` | Applies top RF/GB models to the candidate library |
| `optimization.py` | Performs descriptor-space genetic-algorithm optimization |

## Data files

### Raw and supporting inputs

| File | Description |
|---|---|
| `data/computed_LL.txt` | Training repeat units and measured/computed LL values |
| `data/all_repeat_unit_combinations.txt` | Candidate repeat units as colon-separated identifiers |
| `data/HOMO.txt` | Monomer HOMO values |
| `data/dipole.txt` | Monomer dipole values |
| `data/lengths.txt` | Monomer length values |
| `data/transmission.txt` | Monomer transmission values |
| `data/flatness.txt` | Flatness descriptor values |
| `data/LPP.txt` | Known LPP values for training repeat units |
| `data/LPP_all_combinations.txt` | Calculated LPP values for all candidate repeat units |
| `data/flatness/` | Dimer torsional-potential `.xvg` input files |

### Processed and generated outputs

| File | Description |
|---|---|
| `data/cleaned_data.csv` | Prepared training table with LL and descriptors |
| `data/cleaned_data_for_prediction.csv` | All candidate repeat units with descriptors and empty LL |
| `data/cleaned_data_with_splits.csv` | Training table with `Set` column |
| `data/cleaned_data_with_splits_extrapolation.csv` | Alternate extrapolation-oriented split |
| `data/predictions_v2.csv` | Candidate-library predictions and uncertainty columns |
| `feature_sets.txt` | Feature combinations searched by the models |

Text feature files use `Name: value` format. Repeat-unit text files use `RepeatUnit: value` format.

## Model and result naming

- `RF-*` is a Random Forest model.
- `GB-*` is a Gradient Boosting model.
- `MLR-*` is a multivariate linear regression model.
- The number is the feature-set number in `feature_sets.txt`.
- `*_model_results.csv` contains train, validation, test, LOO, and K-fold metrics.
- `top5_*_model_results.csv` contains the five ranked models and feature lists.
- `*.pkl` is a serialized scikit-learn model.
- `*_KFOLD.png` and `*_LOO.png` show cross-validation results.
- `*_PFI.csv/png` contains permutation feature-importance data.
- `*_SHAP.csv/png` contains SHAP values and plots.

## Reproducibility and interpretation

- Random seeds are set to 42 in splitting and model-search code.
- Models should be compared by cross-validation and validation metrics before considering test performance; the test set is a final holdout.
- Ensemble standard deviations describe model disagreement or tree disagreement, not a calibrated confidence interval.
- No model is guaranteed to extrapolate safely outside the observed descriptor ranges.
- Optimization outputs are search candidates only and should be checked against monomer chemistry and the feasibility of constructing a repeat unit.
- Run the scripts from the repository root because relative paths are used throughout.
