import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tqdm import tqdm

import pickle
import time

import warnings
warnings.filterwarnings("ignore")


MODELS_DIR = Path("./models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path("./data")


def find_best_rf_model(X_train, y_train, X_val, y_val):
    # set up randomized grid search
    n_estimators = [100, 300, 500]
    max_features = [1.0, 0.75, 0.5]
    max_depth = [None, 5, 10, 20]
    min_samples_split = [2, 5, 10]
    min_samples_leaf = [1, 2, 5]
    max_samples = [0.5, 0.75, 1.0]

    random_grid = {'n_estimators': n_estimators,
               'max_features': max_features,
               'max_depth': max_depth,
               'min_samples_split': min_samples_split,
               'min_samples_leaf': min_samples_leaf,
               'max_samples': max_samples}
    
    rf = RandomForestRegressor()
    rf_random = RandomizedSearchCV(estimator= rf, param_distributions=random_grid, n_iter = 100, scoring='neg_root_mean_squared_error', cv=5, random_state=42, n_jobs = -1)
    rf_random.fit(X_train, y_train)

    # Pull cross-validation RMSE values from the randomized search results.
    # `mean_test_score` is negative RMSE because of sklearn's "maximize score" convention.
    cv_rmses = -rf_random.cv_results_["mean_test_score"]  # convert neg RMSE -> RMSE
    params_list = rf_random.cv_results_["params"]  # hyperparameter sets evaluated in CV

    # Track the best model using a combined metric (CV + validation RMSE).
    best_model = None
    best_combined_rmse = np.inf
    best_cv_rmse = None
    best_val_rmse = None

    # Weights for combining CV and holdout validation performance.
    cv_weight = 0.5
    val_weight = 0.5

    # Refit a model for each tested parameter set, then score on validation data.
    for params, cv_rmse in zip(params_list, cv_rmses):
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        # Compute validation RMSE for this parameter set.
        val_pred = model.predict(X_val)
        val_rmse = root_mean_squared_error(y_val, val_pred)

        # Combined objective: lower is better.
        combined_rmse = cv_weight * cv_rmse + val_weight * val_rmse

        # Update best-tracking variables when improvement is found.
        if combined_rmse < best_combined_rmse:
            best_combined_rmse = combined_rmse
            best_cv_rmse = cv_rmse
            best_val_rmse = val_rmse
            best_model = model

    # Report selected model performance.
    print(f"Best CV RMSE: {best_cv_rmse:.4f}")
    print(f"Best validation RMSE: {best_val_rmse:.4f}")
    print(f"Best combined RMSE: {best_combined_rmse:.4f}")

    # Return the model chosen by the combined criterion.
    return best_model


def find_best_gb_model(X_train, y_train, X_val, y_val):
    # set up randomized grid search
    n_estimators = [100, 200, 500]
    learning_rate = [0.01, 0.05, 0.1]
    max_depth = [1, 2, 3]
    min_samples_leaf = [1, 2, 5]
    subsample = [0.75, 1.0]
    max_features = [1.0]

    random_grid = {'n_estimators': n_estimators,
                'learning_rate': learning_rate,
               'max_features': max_features,
               'max_depth': max_depth,
               'min_samples_leaf': min_samples_leaf,
               'subsample': subsample,
               }
    
    gb = GradientBoostingRegressor()
    gb_random = RandomizedSearchCV(estimator= gb, param_distributions=random_grid, n_iter = 100, scoring='neg_root_mean_squared_error', cv=5, random_state=42, n_jobs = -1)
    gb_random.fit(X_train, y_train)

    # Pull cross-validation RMSE values from the randomized search results.
    # `mean_test_score` is negative RMSE because of sklearn's "maximize score" convention.
    cv_rmses = -gb_random.cv_results_["mean_test_score"]  # convert neg RMSE -> RMSE
    params_list = gb_random.cv_results_["params"]  # hyperparameter sets evaluated in CV

    # Track the best model using a combined metric (CV + validation RMSE).
    best_model = None
    best_combined_rmse = np.inf
    best_cv_rmse = None
    best_val_rmse = None

    # Weights for combining CV and holdout validation performance.
    cv_weight = 0.5
    val_weight = 0.5

    # Refit a model for each tested parameter set, then score on validation data.
    for params, cv_rmse in zip(params_list, cv_rmses):
        model = GradientBoostingRegressor(**params, random_state=42)
        model.fit(X_train, y_train)

        # Compute validation RMSE for this parameter set.
        val_pred = model.predict(X_val)
        val_rmse = root_mean_squared_error(y_val, val_pred)

        # Combined objective: lower is better.
        combined_rmse = cv_weight * cv_rmse + val_weight * val_rmse

        # Update best-tracking variables when improvement is found.
        if combined_rmse < best_combined_rmse:
            best_combined_rmse = combined_rmse
            best_cv_rmse = cv_rmse
            best_val_rmse = val_rmse
            best_model = model

    # Report selected model performance.
    print(f"Best CV RMSE: {best_cv_rmse:.2f}")
    print(f"Best validation RMSE: {best_val_rmse:.2f}")
    print(f"Best combined RMSE: {best_combined_rmse:.2f}")

    # Return the model chosen by the combined criterion.
    return best_model


def plot_model(y_train, y_train_pred, y_val, y_val_pred, y_test, y_test_pred, fs, model_type, model_num, test_rmse, test_mae):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_train, y_train_pred, label="Train", s=120, edgecolor='black')
    plt.scatter(y_val, y_val_pred, label="Validation", s=120, edgecolor='black', marker="^")
    plt.scatter(y_test, y_test_pred, label="Test", s=120, edgecolor='black', marker="s")

    plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], color='black', linewidth=2, label='Ideal Line')  # y=x ideal line
    # Plot the MAE error lines
    plt.plot([y_train.min(), y_train.max()], [y_train.min() + mean_absolute_error(y_train, y_train_pred), y_train.max() + mean_absolute_error(y_train, y_train_pred)], color='gray', linestyle='dashed')
    plt.plot([y_train.min(), y_train.max()], [y_train.min() - mean_absolute_error(y_train, y_train_pred), y_train.max() - mean_absolute_error(y_train, y_train_pred)], color='gray', linestyle='dashed')

    plt.xlabel("True LL")
    plt.ylabel("Predicted LL")
    features_text = "\n".join(fs)
    plt.title(f"Features:\n{features_text}\n\nTest RMSE: {test_rmse:.2f}, Test MAE: {test_mae:.2f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(MODELS_DIR / f"{model_type}-{model_num}.png")


def run_loo(X_train, y_train, y_train_pred, best_gb_model, model_type, model_num):
    # start the leave one out analysis
    ytests = []
    ypreds = []

    plt.figure(figsize=(6, 6))
    plt.scatter(y_train, y_train_pred, label="Train", s=120, edgecolor='black')

    loo = LeaveOneOut()
    for train,test in loo.split(X_train):
        X_train_loo, X_test_loo = X_train[train], X_train[test]
        y_train_loo, y_test_loo = y_train[train], y_train[test]
        best_gb_model.fit(X_train_loo, y_train_loo)
        y_pred_loo = best_gb_model.predict(X_test_loo)
        plt.scatter(y_test_loo, y_pred_loo, facecolors='none', s=100, edgecolors='black')

        ytests += list(y_test_loo)
        ypreds += list(y_pred_loo)

    # aggregate over the pooled LOO predictions: averaging per-point "RMSE" values
    # collapses to the absolute error (i.e. MAE), so compute RMSE from all errors at once
    loo_rmse = root_mean_squared_error(ytests, ypreds)
    loo_mae = mean_absolute_error(ytests, ypreds)

    print(f"Leave one out MAE: {loo_mae:.2f}")
    print(f"Leave one out RMSE: {loo_rmse:.2f}")

    plt.plot([min(y_train), max(y_train)], [min(y_train), max(y_train)], color='black')
    plt.xlabel("True LL")
    plt.ylabel("Predicted LL")
    plt.title(f"LOO RMSE: {loo_rmse:.4f}, LOO MAE: {loo_mae:.4f}")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig(MODELS_DIR / f"{model_type}-{model_num}_LOO.png")

    return loo_rmse, loo_mae


def run_kfold(X_train, y_train, best_gb_model, model_type, model_num):
    # start the k-fold cross validation analysis
    # First, run the k-fold cross validation
    k_fold = KFold(n_splits=5, shuffle=True, random_state=42)

    # Get the default color cycle
    matplotlibcolors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # Extract the first five colors, one for each fold
    colors = matplotlibcolors[:5]

    # Plot the k-fold resulr
    fig, axs = plt.subplots(1, 5, figsize=(20, 7), sharey=True)

    maes = []
    rmses = []
    
    for i, (train_index, test_index) in zip(colors,k_fold.split(X_train)):
        X_train_k, X_test_k = X_train[train_index], X_train[test_index]
        y_train_k, y_test_k = y_train[train_index], y_train[test_index]
        best_gb_model.fit(X_train_k, y_train_k)
        y_train_pred = best_gb_model.predict(X_train_k)
        y_pred_k = best_gb_model.predict(X_test_k)
        axs[colors.index(i)].scatter(y_train_k, y_train_pred, facecolors=i, edgecolors="k", s=120, label='Train')
        axs[colors.index(i)].scatter(y_test_k, y_pred_k, facecolors='none', edgecolors=i, s=100, label='k-fold')
        axs[colors.index(i)].set_xlabel("True LL")
        axs[colors.index(i)].set_ylabel("Predicted LL")
        axs[colors.index(i)].plot([min(y_train), max(y_train)], [min(y_train), max(y_train)], color='black')
        axs[colors.index(i)].set_title(f'k-fold {colors.index(i)}')
        axs[colors.index(i)].legend()
        mae = mean_absolute_error(y_test_k, y_pred_k)
        maes.append(mae)
        rmse = root_mean_squared_error(y_test_k, y_pred_k)
        rmses.append(rmse)
        axs[colors.index(i)].text(0.95, 0.05, f'k-fold MAE: {mae:.2f}\nk-fold RMSE: {rmse:.2f}', transform=axs[colors.index(i)].transAxes, fontsize=12, verticalalignment='bottom', horizontalalignment='right')

    fig.suptitle(f'k-Fold Cross Validation Results: Average MAE = {np.array(maes).mean():.2f}; Average RMSE = {np.array(rmses).mean():.2f}')

    plt.tight_layout()
    plt.savefig(MODELS_DIR / f"{model_type}-{model_num}_KFOLD.png")

    # also return the fold-to-fold RMSE spread as a stability measure for model ranking
    return np.array(rmses).mean(), np.array(rmses).std(), np.array(maes).mean()


def main():
    start_time = time.time()
    # load the data with the split information
    df = pd.read_csv(DATA_DIR / "cleaned_data_with_splits.csv", index_col=0)

    # import the feature sets
    with open("feature_sets.txt", "r") as f:
        feature_sets = [line.strip().split(", ") for line in f.readlines()]
    print("\n" + "="*80)
    print("Feature sets loaded:")
    for i, fs in enumerate(feature_sets):
        print(f"  Set {i+1}: {fs}")
    print("="*80 + "\n")

    rf_model_results = []

    # iterate through the feature sets and train the random forest models
    for fs in tqdm(feature_sets, desc="Training random forest models"):
        model_type = "RF"
        model_num = feature_sets.index(fs) + 1
        
        print(f"\n{'='*80}")
        print(f"Training {model_type} model {model_num} with features: {fs}")
        print(f"{'='*80}")
        X_train = df[df["Set"] == "train"][fs].values
        y_train = df[df["Set"] == "train"]["LL"].values
        X_val = df[df["Set"] == "validation"][fs].values
        y_val = df[df["Set"] == "validation"]["LL"].values
        X_test = df[df["Set"] == "test"][fs].values
        y_test = df[df["Set"] == "test"]["LL"].values

        # find the best random forest model
        best_rf_model = find_best_rf_model(X_train, y_train, X_val, y_val)

        # save the model as a pickle file for later use
        with open(MODELS_DIR / f"{model_type}-{model_num}.pkl", "wb") as f:
            pickle.dump(best_rf_model, f)

        # get the y_train_pred and y_val_pred for the best model
        y_train_pred = best_rf_model.predict(X_train)
        y_val_pred = best_rf_model.predict(X_val)
        train_rmse = root_mean_squared_error(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_rmse = root_mean_squared_error(y_val, y_val_pred)
        val_mae = mean_absolute_error(y_val, y_val_pred)
        print(f"\nTrain RMSE: {train_rmse:.2f}, Train MAE: {train_mae:.2f}")
        print(f"Validation RMSE: {val_rmse:.2f}, Validation MAE: {val_mae:.2f}")

        # evaluate the best model on the test set
        y_test_pred = best_rf_model.predict(X_test)
        test_rmse = root_mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        print(f"\nTest RMSE: {test_rmse:.2f}, Test MAE: {test_mae:.2f}")

        # plot the results for the best model
        plot_model(y_train, y_train_pred, y_val, y_val_pred, y_test, y_test_pred, fs, model_type, model_num, test_rmse, test_mae)

        # run the leave one out analysis for the best model
        loo_rmse, loo_mae = run_loo(X_train, y_train, y_train_pred, best_rf_model, model_type, model_num)
        print(f"\nLeave one out RMSE: {loo_rmse:.2f}, Leave one out MAE: {loo_mae:.2f}")

        # run the k-fold cross validation analysis for the best model
        kfold_rmse, kfold_rmse_std, kfold_mae = run_kfold(X_train, y_train, best_rf_model, model_type, model_num)
        print(f"k-Fold Cross Validation RMSE: {kfold_rmse:.2f}, k-Fold Cross Validation MAE: {kfold_mae:.2f}\n")

        # store the results for the best model
        rf_model_results.append({
            "model_type": model_type,
            "model_num": model_num,
            "features": fs,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
            "val_rmse": val_rmse,
            "val_mae": val_mae,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "loo_rmse": loo_rmse,
            "loo_mae": loo_mae,
            "kfold_rmse": kfold_rmse,
            "kfold_rmse_std": kfold_rmse_std,
            "kfold_mae": kfold_mae
        })

    # save the results for all random forest models to a CSV file
    rf_results_df = pd.DataFrame(rf_model_results)
    rf_results_df.to_csv(MODELS_DIR / "rf_model_results.csv", index=False)

    rf_time_taken = time.time() - start_time
    print("\n" + "="*80)
    print(f"Random Forest model training and evaluation completed in {rf_time_taken:.2f} seconds.")
    print("="*80 + "\n")

    start_time = time.time()

    # iterate through the feature sets and train the gradient boosting models
    gb_model_results = []

    for fs in tqdm(feature_sets, desc="Training gradient boosting models"):
        model_type = "GB"
        model_num = feature_sets.index(fs) + 1
        
        print(f"\n{'='*80}")
        print(f"Training {model_type} model {model_num} with features: {fs}")
        print(f"{'='*80}")
        X_train = df[df["Set"] == "train"][fs].values
        y_train = df[df["Set"] == "train"]["LL"].values
        X_val = df[df["Set"] == "validation"][fs].values
        y_val = df[df["Set"] == "validation"]["LL"].values
        X_test = df[df["Set"] == "test"][fs].values
        y_test = df[df["Set"] == "test"]["LL"].values

        # find the best gradient boosting model
        best_gb_model = find_best_gb_model(X_train, y_train, X_val, y_val)

        # save the model as a pickle file for later use
        with open(MODELS_DIR / f"{model_type}-{model_num}.pkl", "wb") as f:
            pickle.dump(best_gb_model, f)

        # get the y_train_pred and y_val_pred for the best model
        y_train_pred = best_gb_model.predict(X_train)
        y_val_pred = best_gb_model.predict(X_val)
        train_rmse = root_mean_squared_error(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_rmse = root_mean_squared_error(y_val, y_val_pred)
        val_mae = mean_absolute_error(y_val, y_val_pred)
        print(f"\nTrain RMSE: {train_rmse:.2f}, Train MAE: {train_mae:.2f}")
        print(f"Validation RMSE: {val_rmse:.2f}, Validation MAE: {val_mae:.2f}")

        # evaluate the best model on the test set
        y_test_pred = best_gb_model.predict(X_test)
        test_rmse = root_mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        print(f"\nTest RMSE: {test_rmse:.2f}, Test MAE: {test_mae:.2f}")

        # plot the results for the best model
        plot_model(y_train, y_train_pred, y_val, y_val_pred, y_test, y_test_pred, fs, model_type, model_num, test_rmse, test_mae)

        # run the leave one out analysis for the best model
        loo_rmse, loo_mae = run_loo(X_train, y_train, y_train_pred, best_gb_model, model_type, model_num)
        print(f"\nLeave one out RMSE: {loo_rmse:.2f}, Leave one out MAE: {loo_mae:.2f}")

        # run the k-fold cross validation analysis for the best model
        kfold_rmse, kfold_rmse_std, kfold_mae = run_kfold(X_train, y_train, best_gb_model, model_type, model_num)
        print(f"k-Fold Cross Validation RMSE: {kfold_rmse:.2f}, k-Fold Cross Validation MAE: {kfold_mae:.2f}\n")

        # store the results for the best model
        gb_model_results.append({
            "model_type": model_type,
            "model_num": model_num,
            "features": fs,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
            "val_rmse": val_rmse,
            "val_mae": val_mae,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "loo_rmse": loo_rmse,
            "loo_mae": loo_mae,
            "kfold_rmse": kfold_rmse,
            "kfold_rmse_std": kfold_rmse_std,
            "kfold_mae": kfold_mae
        })

    # save the results for all gradient boosting models to a CSV file
    gb_results_df = pd.DataFrame(gb_model_results)
    gb_results_df.to_csv(MODELS_DIR / "gb_model_results.csv", index=False)

    gb_time_taken = time.time() - start_time
    print("\n" + "="*80)
    print(f"Gradient Boosting model training and evaluation completed in {gb_time_taken:.2f} seconds.")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()