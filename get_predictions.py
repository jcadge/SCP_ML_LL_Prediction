import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import ast
from tqdm import tqdm
import time

# Set paths and constants
DATA_PATH = Path("data")
MODELS_PATH = Path("models")
PREDICTION_DATA_FILE = DATA_PATH / "cleaned_data_for_prediction.csv"

# load the data to predict on
df_prediction = pd.read_csv(PREDICTION_DATA_FILE, index_col=0)

def get_best_models_list(path_to_models: Path):
    df = pd.read_csv(path_to_models)
    indices = df["model_num"].values.tolist()
    return indices

def load_model(model_path: Path):
    with open(model_path, "rb") as f:
        loaded_model = pickle.load(f)
    return loaded_model

def get_model_features(model_num: int, best_models_csv: Path):
    model_features_list = pd.read_csv(best_models_csv).set_index("model_num").loc[model_num, "features"]
    model_features_list = ast.literal_eval(model_features_list)
    return model_features_list

def main():
    start_time = time.time()

    # ============================================================
    # Gradient Boosting
    # ============================================================
    model_type = "GB"
    best_models_csv = MODELS_PATH / f"top5_{model_type.lower()}_model_results.csv"
    best_models_list = get_best_models_list(best_models_csv)

    gb_prediction_columns = []

    for model_num in tqdm(
        best_models_list,
        desc=f"Predicting with {model_type} models"
    ):
        model_path = MODELS_PATH / f"{model_type}-{model_num}.pkl"

        loaded_model = load_model(model_path)

        model_features_list = get_model_features(
            model_num,
            best_models_csv
        )

        features = df_prediction[model_features_list]
        X_pred = features.to_numpy()

        predictions = loaded_model.predict(X_pred)

        column_name = f"predictions_{model_type}-{model_num}"
        df_prediction[column_name] = predictions
        
        if model_num != 21:
            gb_prediction_columns.append(column_name)

    # Ensemble prediction across the top 5 GB models
    df_prediction["GB_mean_prediction"] = (
        df_prediction[gb_prediction_columns].mean(axis=1)
    )

    # Model disagreement
    df_prediction["GB_prediction_sd"] = (
        df_prediction[gb_prediction_columns].std(axis=1, ddof=1)
    )

    gb_time = time.time() - start_time
    print(
        f"GB model predictions completed in {gb_time:.2f} seconds."
    )

    # ============================================================
    # Random Forest
    # ============================================================
    rf_start = time.time()

    model_type = "RF"
    best_models_csv = MODELS_PATH / f"top5_{model_type.lower()}_model_results.csv"
    best_models_list = get_best_models_list(best_models_csv)

    rf_prediction_columns = []
    rf_tree_sd_columns = []

    for model_num in tqdm(
        best_models_list,
        desc=f"Predicting with {model_type} models"
    ):
        model_path = MODELS_PATH / f"{model_type}-{model_num}.pkl"

        loaded_model = load_model(model_path)

        model_features_list = get_model_features(
            model_num,
            best_models_csv
        )

        features = df_prediction[model_features_list]
        X_pred = features.to_numpy()

        # Overall RF prediction
        predictions = loaded_model.predict(X_pred)

        prediction_column = f"predictions_{model_type}-{model_num}"
        df_prediction[prediction_column] = predictions
        if model_num != 21:
            rf_prediction_columns.append(prediction_column)

        # --------------------------------------------------------
        # Predictions from each individual tree
        # --------------------------------------------------------
        tree_predictions = np.array([
            tree.predict(X_pred)
            for tree in loaded_model.estimators_
        ])

        # shape:
        # (n_trees, n_prediction_samples)

        tree_sd = np.std(
            tree_predictions,
            axis=0,
            ddof=1
        )

        tree_sd_column = f"tree_sd_{model_type}-{model_num}"

        df_prediction[tree_sd_column] = tree_sd
        rf_tree_sd_columns.append(tree_sd_column)

    # Ensemble prediction from top 5 RF models
    df_prediction["RF_mean_prediction"] = (
        df_prediction[rf_prediction_columns].mean(axis=1)
    )

    # Disagreement between the 5 complete RF models
    df_prediction["RF_prediction_sd"] = (
        df_prediction[rf_prediction_columns].std(axis=1, ddof=1)
    )

    # Mean within-forest tree disagreement
    df_prediction["RF_mean_tree_sd"] = (
        df_prediction[rf_tree_sd_columns].mean(axis=1)
    )

    rf_time = time.time() - rf_start

    print(
        f"RF model predictions completed in {rf_time:.2f} seconds."
    )

    # ============================================================
    # Save
    # ============================================================
    output_file = DATA_PATH / "predictions_v2.csv"

    df_prediction.to_csv(
        output_file,
        index=False
    )

    total_time = time.time() - start_time

    print(
        f"All model predictions completed in "
        f"{total_time:.2f} seconds. "
        f"Predictions saved to {output_file}."
    )

if __name__ == "__main__":
    main()