import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import itertools

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedShuffleSplit


DATA_DIR = Path("./data")
FIGURES_DIR = Path("./figures")
FIGURES_DIR.mkdir(exist_ok=True)


def generate_unordered_sets(features: pd.DataFrame):
    unique_feature_sets = [list(subset) for subset in itertools.combinations(features.columns, 4)]

    print(f"Found {len(unique_feature_sets)} unique feature sets.")

    # Remove any sets which do not contain the "Max_HOMO" feature
    feature_sets = [fs for fs in unique_feature_sets if "Max_HOMO" in fs]

    print(f"{len(feature_sets)} unique feature sets remain containing 'Max_HOMO'.")

    # Write to a file
    with open("feature_sets.txt", "w") as f:
        for fs in feature_sets:
            f.write(", ".join(fs) + "\n")


def stratified_split_indices(y, indices, n_holdout, random_state=42):
    y_sub = y[indices]

    # Try finer -> coarser bins until stratified split is feasible
    for q in range(8, 1, -1):
        try:
            bins = pd.qcut(y_sub, q=q, labels=False, duplicates="drop")
            counts = np.bincount(bins)
            if np.all(counts >= 2):
                sss = StratifiedShuffleSplit(
                    n_splits=1, test_size=n_holdout, random_state=random_state
                )
                keep_rel, holdout_rel = next(sss.split(indices, bins))
                return indices[keep_rel], indices[holdout_rel]
        except Exception:
            pass


def split_data(df, y, test_size=0.2, random_state=42):
    features = df.drop(columns=["LL", "Monomer_List", "Monomer_Pairs"])
    X = features.values
    
    # 70% train, 20% validation, 10% test
    # Ensure val/test do not extrapolate in target space (y-range inside train y-range)

    idx = np.arange(len(y))
    extreme_idx = np.unique([np.argmin(y), np.argmax(y)])  # force min/max y into train
    remaining_idx = np.setdiff1d(idx, extreme_idx)

    n_total = len(y)
    n_test = int(round(0.10 * n_total))
    n_val = int(round(0.20 * n_total))

    # Step 1: split test from remaining data
    train_val_idx, test_idx = stratified_split_indices(y, remaining_idx, n_test, random_state=42)

    # Step 2: split validation from train_val
    train_core_idx, val_idx = stratified_split_indices(y, train_val_idx, n_val, random_state=42)

    # Add extremes back to train
    train_idx = np.concatenate([train_core_idx, extreme_idx])

    # Build arrays
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    # Keep compatibility with downstream cells
    X_train_val = X[np.concatenate([train_idx, val_idx])]
    y_train_val = y[np.concatenate([train_idx, val_idx])]

    # Add split membership to the original dataframe
    df["Set"] = "unassigned"
    set_col = df.columns.get_loc("Set")

    df.iloc[train_idx, set_col] = "train"
    df.iloc[val_idx, set_col] = "validation"
    df.iloc[test_idx, set_col] = "test"

    print(df["Set"].value_counts())

    return df

def split_data_with_extrpolation_test(df, y, test_size=0.2, random_state=42):
    features = df.drop(columns=["LL", "Monomer_List", "Monomer_Pairs"])
    X = features.values

    # 70% train, 20% validation, 10% test extrapolation examples
    # Only ensure the train and validation sets do not extrapolate in target space (y-range inside train y-range)

    # select the top 10% of y values for the test set
    n_total = len(y)
    n_test = int(round(0.10 * n_total))
    test_idx = np.argsort(y)[-n_test:]

    remaining_idx = np.setdiff1d(np.arange(n_total), test_idx)

    n_val = int(round(0.20 * n_total))
    train_val_idx, val_idx = stratified_split_indices(y, remaining_idx, n_val, random_state=42)
    train_idx = np.setdiff1d(remaining_idx, val_idx)

    # Build arrays
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    # Keep compatibility with downstream cells
    X_train_val = X[np.concatenate([train_idx, val_idx])]
    y_train_val = y[np.concatenate([train_idx, val_idx])]

    # Add split membership to the original dataframe
    df["Set"] = "unassigned"
    set_col = df.columns.get_loc("Set")

    df.iloc[train_idx, set_col] = "train"
    df.iloc[val_idx, set_col] = "validation"
    df.iloc[test_idx, set_col] = "test"

    print(df["Set"].value_counts())

    return df


def plot_split_distributions(df: pd.DataFrame, filename: str = "LL_distribution_by_set.png"):
    sns.histplot(data=df, x="LL", hue="Set", multiple="stack", bins=10)
    plt.xlabel("LL")
    plt.savefig(FIGURES_DIR / filename)


def main():
    data = DATA_DIR / "cleaned_data.csv"

    df = pd.read_csv(data, index_col=0)
    y = df["LL"].values

    # Split A: Stratified split with no extrapolation in validation/test sets
    # generate unordered feature sets
    features = df.drop(columns=["LL", "Monomer_List", "Monomer_Pairs"])
    generate_unordered_sets(features)

    # split the data into train, validation, and test sets
    df_splits = split_data(df, y)
    df_splits.to_csv(DATA_DIR / "cleaned_data_with_splits.csv")

    plot_split_distributions(df_splits)

    # Split B: Stratified split with extrapolation in test set
    df_splits_extrapolation = split_data_with_extrpolation_test(df, y)
    df_splits_extrapolation.to_csv(DATA_DIR / "cleaned_data_with_splits_extrapolation.csv")
    plot_split_distributions(df_splits_extrapolation, filename="LL_distribution_by_set_extrapolation.png")


if __name__ == "__main__":
    main()
