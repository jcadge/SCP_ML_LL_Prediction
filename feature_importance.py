from pathlib import Path
import pickle
import time
from unittest import result
import pandas as pd
from matplotlib import pyplot as plt
import ast
from tqdm import tqdm

from sklearn.inspection import permutation_importance
import shap

import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = Path("./models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path("./data")
IMPORTANCES_DIR = Path("./importances")
IMPORTANCES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "cleaned_data_with_splits.csv", index_col=0)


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


def run_pfi(loaded_model, X_test, y_test, model_type, model_num):
    result = permutation_importance(
        loaded_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
        scoring="neg_mean_squared_error"
    )
    sorted_importances_idx = result.importances_mean.argsort()
    importances = pd.DataFrame(
        result.importances[sorted_importances_idx].T,
        columns=X_test.columns[sorted_importances_idx],
    )

    importances.to_csv(IMPORTANCES_DIR / f"{model_type}-{model_num}_PFI.csv", index=False)

    # generate plot
    ax = importances.plot.box(vert=False, whis=10, figsize=(8, 6))
    ax.set_title(f"{model_type}-{model_num}\nPermutation Importances (test set)")
    ax.axvline(x=0, color="k", linestyle="--")
    ax.set_xlabel("Decrease in accuracy score")
    ax.figure.tight_layout()
    plt.savefig(IMPORTANCES_DIR / f"{model_type}-{model_num}_PFI.png")
    plt.close()


def run_shap(loaded_model, X_test, y_test, model_type, model_num, model_features_list):
    explainer = shap.Explainer(loaded_model.predict, X_test)
    shap_values = explainer(X_test)
    shap_values.feature_names = model_features_list
    feature_labels = model_features_list

    shap_df = pd.DataFrame(shap_values.values, columns=feature_labels)
    shap_df.to_csv(IMPORTANCES_DIR / f"{model_type}-{model_num}_SHAP.csv", index=False)

    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(IMPORTANCES_DIR / f"{model_type}-{model_num}_SHAP.png")
    plt.close()


def main():
    start_time = time.time()

    # get the feature importance for the GB models first
    model_type = "GB"
    best_models_csv = MODELS_DIR / f"top5_{model_type.lower()}_model_results.csv"
    best_models_list = get_best_models_list(best_models_csv)

    for model_num in tqdm(best_models_list, desc=f"Predicting with {model_type} models"):
        model_path = MODELS_DIR / f"{model_type}-{model_num}.pkl"
    
        # load the model pickle file
        loaded_model = load_model(model_path)
    
        # get the features used in the model from the best model list
        model_features_list = get_model_features(model_num, best_models_csv)

        test_df = df[df["Set"] == "test"]

        X_test = test_df[model_features_list]
        y_test = test_df["LL"]

        # run PFI
        run_pfi(loaded_model, X_test, y_test, model_type, model_num)

        # run SHAP
        run_shap(loaded_model, X_test, y_test, model_type, model_num, model_features_list)

    gb_model_time_elapsed = time.time() - start_time
    print(f"GB model feature importance calculation time: {gb_model_time_elapsed:.2f} seconds")

    rf_start_time = time.time()

    # get the feature importance for the RF models next
    model_type = "RF"
    best_models_csv = MODELS_DIR / f"top5_{model_type.lower()}_model_results.csv"
    best_models_list = get_best_models_list(best_models_csv)

    for model_num in tqdm(best_models_list, desc=f"Predicting with {model_type} models"):
        model_path = MODELS_DIR / f"{model_type}-{model_num}.pkl"
    
        # load the model pickle file
        loaded_model = load_model(model_path)
    
        # get the features used in the model from the best model list
        model_features_list = get_model_features(model_num, best_models_csv)

        test_df = df[df["Set"] == "test"]

        X_test = test_df[model_features_list]
        y_test = test_df["LL"]

        # run PFI
        run_pfi(loaded_model, X_test, y_test, model_type, model_num)

        # run SHAP
        run_shap(loaded_model, X_test, y_test, model_type, model_num, model_features_list)

    rf_model_time_elapsed = time.time() - rf_start_time
    print(f"RF model feature importance calculation time: {rf_model_time_elapsed:.2f} seconds")

    total_time_elapsed = time.time() - start_time
    print(f"Total feature importance calculation time: {total_time_elapsed:.2f} seconds")


if __name__ == "__main__":
    main()