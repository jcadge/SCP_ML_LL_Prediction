import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

FIGURES_DIR = Path("./figures")
FIGURES_DIR.mkdir(exist_ok=True)

def read_data(data_file) -> pd.DataFrame:
    """
    Reads the CSV data file and returns a DataFrame with unnecessary columns removed.

    Args:
        data_file (str): Path to the CSV file.

    Returns:
        pd.DataFrame: DataFrame with the data.
    """
    df = pd.read_csv(data_file, index_col=0)
    df = df.copy().drop(columns=["Monomer_List", "Monomer_Pairs"])
    return df


def make_correlation_map(df: pd.DataFrame):
    """
    Creates a correlation heatmap of the features in the DataFrame, highlighting the 'LL' feature.
    
    Args:
        df (pd.DataFrame): DataFrame containing the features.
        
    Returns:
        None
    """
    df_corr = df.corr(method="spearman")

    # mask upper triangle (including diagonal)
    mask = np.triu(np.ones_like(df_corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        df_corr,
        annot=True,
        cmap="RdBu",
        vmin=-1,
        vmax=1,
        mask=mask,
        ax=ax
    )

    # Highlight LL tick labels
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        if lbl.get_text() == "LL":
            lbl.set_color("crimson")
            lbl.set_fontweight("bold")

    # Highlight LL row and column with boxes
    ll_idx = df_corr.columns.get_loc("LL")
    n = df_corr.shape[0]
    # ax.add_patch(plt.Rectangle((0, ll_idx), n, 1, fill=False, edgecolor="gold", lw=2.5))
    ax.add_patch(plt.Rectangle((ll_idx, 0), 1, n, fill=False, edgecolor="k", lw=3))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_map.png")


def get_feature_ranges(df: pd.DataFrame):
    """
    Creates boxplots for each feature in the DataFrame (except 'LL') and annotates them with max, min, mean, and median values.

    Args:
        df (pd.DataFrame): DataFrame containing the features.

    Returns:
        None
    """
    df = df.copy().drop(columns=["LL"])
    fig, axes = plt.subplots(1, len(df.columns), figsize=(20, 6))
    for ax, col in zip(axes, df.columns):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(
            rf"$\bf{{{col.replace('_', r'\_')}}}$"
            f"\n"
            f"Max: {df[col].max():.2f}\n"
            f"Min: {df[col].min():.2f}\n"
            f"Mean: {df[col].mean():.2f}\n"
            f"Median: {df[col].median():.2f}"
        )
        ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_ranges.png")


def main():
    DATA_DIR = Path("./data")

    data = DATA_DIR / "cleaned_data.csv"
    df = read_data(data)

    make_correlation_map(df)
    get_feature_ranges(df)


if __name__ == "__main__":
    main()
