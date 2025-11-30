#!/usr/bin/env python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

HOME = Path.home()
BASE_DIR = HOME / "Documents" / "Thesis_2025"
DATA_DIR = BASE_DIR / "processed_electronics"
FIG_DIR = BASE_DIR / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_TARGET = 200_000
VAL_TARGET   = 50_000
TEST_TARGET  = 50_000

RANDOM_STATE = 42

DEBUG = True


def debug(msg: str):
    """Print debug messages if DEBUG is True."""
    if DEBUG:
        print(msg)


def load_full_splits():
    """Load full 5-core splits and add some helper columns."""
    paths = {
        "train": DATA_DIR / "electronics_5core_train.csv",
        "val":   DATA_DIR / "electronics_5core_val.csv",
        "test":  DATA_DIR / "electronics_5core_test.csv",
    }

    dfs = {}
    for split, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Expected file not found: {path}")
        print(f"[load_full_splits] Reading {split} from {path}")
        df = pd.read_csv(path)

        
        if "split" not in df.columns:
            df["split"] = split
        else:
            df["split"] = split  

       
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
        df["year"] = df["dt"].dt.year

        
        df["text"] = df["text"].fillna("")
        df["review_length"] = df["text"].str.split().apply(len)

        dfs[split] = df

        debug(
            f"  {split}: {len(df):,} rows, "
            f"{df['user_id'].nunique():,} users, "
            f"{df['parent_asin'].nunique():,} items, "
            f"years {df['year'].min()}–{df['year'].max()}"
        )

    df_all = pd.concat(dfs.values(), ignore_index=True)
    print(f"[load_full_splits] Combined dataset: {len(df_all):,} reviews\n")
    return dfs, df_all


def stratified_subsample(df: pd.DataFrame,
                         label_col: str,
                         n_target: int,
                         random_state: int = 42) -> pd.DataFrame:
    """
    Draw a label-stratified subsample of approximately n_target rows.

    - Preserves original label proportions as closely as possible.
    - If n_target >= len(df), returns df unchanged.
    """
    n = len(df)
    if n_target is None or n_target >= n:
        print(f"[stratified_subsample] Requested {n_target}, but dataset has only {n:,}. Using full split.")
        return df.copy()

    print(f"[stratified_subsample] Sampling ~{n_target:,} rows "
          f"from {n:,} rows (labels in '{label_col}').")

    
    label_counts = df[label_col].value_counts().sort_index()
    proportions = label_counts / n
    desired = (proportions * n_target).round().astype(int)

    
    diff = n_target - desired.sum()
    if diff != 0:
        
        for label in desired.sort_values(ascending=False).index:
            if diff == 0:
                break
            if diff > 0:
                desired[label] += 1
                diff -= 1
            elif diff < 0 and desired[label] > 0:
                desired[label] -= 1
                diff += 1

    
    rng = np.random.default_rng(random_state)
    parts = []
    for label, n_label in desired.items():
        df_label = df[df[label_col] == label]
        if n_label > len(df_label):
            n_label = len(df_label)
        debug(f"    label={label}: taking {n_label:,} of {len(df_label):,}")
        parts.append(df_label.sample(n=n_label, random_state=random_state))

    subset = pd.concat(parts, ignore_index=True)
    subset = subset.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    
    final_counts = subset[label_col].value_counts().sort_index()
    print("[stratified_subsample] Final subset size:", len(subset))
    print("[stratified_subsample] Label distribution:")
    print(final_counts.to_string())
    print()
    return subset


def create_subsets(dfs_full: dict):
    """Create stratified subsets for train/val/test and save them to CSV."""
    print("[create_subsets] Creating stratified temporal subsets...")

    subset_sizes = {
        "train": TRAIN_TARGET,
        "val":   VAL_TARGET,
        "test":  TEST_TARGET,
    }

    subsets = {}
    for split, df in dfs_full.items():
        size = subset_sizes[split]
        print(f"\n[create_subsets] --- {split.upper()} split ---")
        subset = stratified_subsample(df, label_col="label", n_target=size,
                                      random_state=RANDOM_STATE)
        out_path = DATA_DIR / f"electronics_subset_{split}.csv"
        subset.to_csv(out_path, index=False)
        print(f"[create_subsets] Saved {split} subset to {out_path} ({len(subset):,} rows)")
        subsets[split] = subset

    # Combine subsets (for overall descriptives)
    df_subset_all = pd.concat(subsets.values(), ignore_index=True)
    all_path = DATA_DIR / "electronics_subset_all.csv"
    df_subset_all.to_csv(all_path, index=False)
    print(f"\n[create_subsets] Saved combined subset to {all_path} ({len(df_subset_all):,} rows)\n")

    return subsets, df_subset_all

def make_overview_table(df_all: pd.DataFrame):
    """Overview for the subset (users, items, reviews, years, label dist)."""
    print("[make_overview_table] Creating dataset overview table for subset...")

    n_users = df_all["user_id"].nunique()
    n_items = df_all["parent_asin"].nunique()
    n_reviews = len(df_all)

    years = df_all["year"]
    year_min = int(years.min())
    year_max = int(years.max())

    n_pos = (df_all["label"] == 1).sum()
    n_neg = (df_all["label"] == 0).sum()
    prop_pos = n_pos / n_reviews

    overview = pd.DataFrame(
        [
            {
                "n_users": n_users,
                "n_items": n_items,
                "n_reviews": n_reviews,
                "year_min": year_min,
                "year_max": year_max,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "prop_positive": prop_pos,
            }
        ]
    )

    csv_path = DATA_DIR / "subset_dataset_overview.csv"
    tex_path = DATA_DIR / "subset_dataset_overview_table.tex"
    overview.to_csv(csv_path, index=False)

    with open(tex_path, "w") as f:
        f.write(
            overview.to_latex(
                index=False,
                float_format="%.3f",
                caption="Overview of the Electronics 5-core subset used for the experiments.",
                label="tab:subset_electronics_overview",
            )
        )

    print("  Saved subset overview CSV to:", csv_path)
    print("  Saved subset overview LaTeX table to:", tex_path)
    print("\nSubset overview (console preview):")
    print(overview.to_string(index=False))
    print()
    return csv_path, tex_path


def make_split_stats_table(subsets: dict):
    """Per-split stats for the subset."""
    print("[make_split_stats_table] Creating split-level statistics table for subset...")

    rows = []
    for split, df in subsets.items():
        n = len(df)
        n_pos = (df["label"] == 1).sum()
        n_neg = (df["label"] == 0).sum()
        avg_len = df["review_length"].mean()
        std_len = df["review_length"].std()
        rows.append(
            {
                "split": split,
                "n_reviews": n,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "prop_positive": n_pos / n,
                "avg_review_length": avg_len,
                "std_review_length": std_len,
            }
        )

    stats_df = pd.DataFrame(rows)
    csv_path = DATA_DIR / "subset_split_stats.csv"
    tex_path = DATA_DIR / "subset_split_stats_table.tex"

    stats_df.to_csv(csv_path, index=False)
    with open(tex_path, "w") as f:
        f.write(
            stats_df.to_latex(
                index=False,
                float_format="%.3f",
                caption="Label distribution and average review length per split (subset).",
                label="tab:subset_split_stats",
            )
        )

    print("  Saved subset split stats CSV to:", csv_path)
    print("  Saved subset split stats LaTeX table to:", tex_path)
    print("\nSubset split stats (console preview):")
    print(stats_df.to_string(index=False))
    print()
    return csv_path, tex_path


def make_length_bucket_table(df_all: pd.DataFrame):
    """Length buckets vs label for the subset."""
    print("[make_length_bucket_table] Creating length-bucket statistics table for subset...")

    bins = [0, 20, 50, 100, 200, np.inf]
    labels = ["0–19", "20–49", "50–99", "100–199", "200+"]

    df_all = df_all.copy()
    df_all["length_bucket"] = pd.cut(
        df_all["review_length"], bins=bins, labels=labels, right=False
    )

    ct = pd.crosstab(df_all["length_bucket"], df_all["label"])
    ct.columns = ["negative", "positive"]
    ct["total"] = ct["negative"] + ct["positive"]
    ct["prop_positive"] = ct["positive"] / ct["total"]

    csv_path = DATA_DIR / "subset_length_bucket_stats.csv"
    tex_path = DATA_DIR / "subset_length_bucket_table.tex"

    ct.to_csv(csv_path)
    with open(tex_path, "w") as f:
        f.write(
            ct.to_latex(
                float_format="%.3f",
                caption="Review length buckets and sentiment distribution (subset).",
                label="tab:subset_length_buckets",
            )
        )

    print("  Saved subset length bucket CSV to:", csv_path)
    print("  Saved subset length bucket LaTeX table to:", tex_path)
    print("\nSubset length bucket stats (console preview):")
    print(ct)
    print()
    return csv_path, tex_path


def subset_rating_distribution(df_all: pd.DataFrame):
    print("[subset_rating_distribution] Generating rating distribution figure for subset...")
    plt.figure()
    df_all["rating"].hist(bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    plt.xlabel("Star rating")
    plt.ylabel("Number of reviews")
    plt.title("Distribution of star ratings (subset)")
    plt.tight_layout()
    out_path = FIG_DIR / "subset_rating_distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("  Saved figure to:", out_path)
    return out_path


def subset_review_length_distribution(df_all: pd.DataFrame):
    print("[subset_review_length_distribution] Generating review length distribution figure for subset...")
    plt.figure()
    df_all["review_length"].hist(bins=100)
    plt.xlabel("Review length (tokens)")
    plt.ylabel("Number of reviews")
    plt.title("Distribution of review lengths (subset)")
    plt.tight_layout()
    out_path = FIG_DIR / "subset_review_length_distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("  Saved figure to:", out_path)
    return out_path


def subset_reviews_over_time(df_all: pd.DataFrame):
    print("[subset_reviews_over_time] Generating temporal figures for subset...")
    df_all = df_all.copy()

    year_counts = df_all.groupby("year").size().reset_index(name="n_reviews")

    year_label = df_all.groupby(["year", "label"]).size().unstack(fill_value=0)
    year_label["total"] = year_label[0] + year_label[1]
    year_label["prop_positive"] = year_label[1] / year_label["total"]
    year_label = year_label.reset_index()

    
    plt.figure()
    plt.plot(year_counts["year"], year_counts["n_reviews"], marker="o")
    plt.xlabel("Year")
    plt.ylabel("Number of reviews")
    plt.title("Subset reviews over time")
    plt.tight_layout()
    out_counts = FIG_DIR / "subset_reviews_over_time.png"
    plt.savefig(out_counts, dpi=300)
    plt.close()
    print("  Saved figure to:", out_counts)

    
    plt.figure()
    plt.plot(year_label["year"], year_label["prop_positive"], marker="o")
    plt.xlabel("Year")
    plt.ylabel("Proportion positive")
    plt.title("Proportion of positive reviews over time (subset)")
    plt.tight_layout()
    out_prop = FIG_DIR / "subset_positive_share_over_time.png"
    plt.savefig(out_prop, dpi=300)
    plt.close()
    print("  Saved figure to:", out_prop)

    
    csv_path = DATA_DIR / "subset_yearly_label_stats.csv"
    year_label[["year", 0, 1, "prop_positive"]].to_csv(csv_path, index=False)
    print("  Saved subset yearly label stats CSV to:", csv_path)

    return out_counts, out_prop, csv_path


def subset_class_distribution_by_split(subsets: dict):
    print("[subset_class_distribution_by_split] Generating class distribution by split (subset)...")

    splits = []
    pos_props = []
    neg_props = []

    for split, df in subsets.items():
        n = len(df)
        n_pos = (df["label"] == 1).sum()
        n_neg = (df["label"] == 0).sum()
        splits.append(split)
        pos_props.append(n_pos / n)
        neg_props.append(n_neg / n)

    x = np.arange(len(splits))
    width = 0.35

    plt.figure()
    plt.bar(x - width / 2, pos_props, width, label="Positive")
    plt.bar(x + width / 2, neg_props, width, label="Negative")
    plt.xticks(x, splits)
    plt.ylabel("Proportion")
    plt.title("Class distribution by split (subset)")
    plt.legend()
    plt.tight_layout()
    out_path = FIG_DIR / "subset_class_distribution_by_split.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("  Saved figure to:", out_path)
    return out_path


def make_flowchart_figure():
    """
    Create a simple method pipeline flowchart:

    Full 5-core splits -> Filtering & labels -> Stratified subset
    -> TF-IDF / DistilBERT -> Training (5 seeds) -> Evaluation & temporal analysis
    """
    print("[make_flowchart_figure] Generating method pipeline flowchart...")

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")

    
    def box(x, y, text):
        rect = plt.Rectangle((x, y), 1.6, 0.8, fill=False, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + 0.8, y + 0.4, text, ha="center", va="center", fontsize=9)

   
    y = 0.6
    xs = [0.2, 2.1, 4.0, 5.9, 7.8, 9.7]

    texts = [
        "Electronics\n5-core\n(train/val/test)",
        "Filtering &\nlabel mapping\n(1–2 vs 4–5★)",
        "Stratified\nsubset\n(this thesis)",
        "Features:\nTF–IDF / DistilBERT",
        "Model training\n5 seeds per model",
        "Evaluation &\ntemporal analysis\n(test quantiles)",
    ]

    for x, t in zip(xs, texts):
        box(x, y, t)

    
    for i in range(len(xs) - 1):
        x1 = xs[i] + 1.6
        x2 = xs[i + 1]
        ax.annotate(
            "",
            xy=(x2, y + 0.4),
            xytext=(x1, y + 0.4),
            arrowprops=dict(arrowstyle="->", lw=1.2),
        )

    out_path = FIG_DIR / "method_pipeline_subset.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("  Saved flowchart figure to:", out_path)
    return out_path

def main():
    print("=== 01_prepare_subset.py ===\n")
    print("BASE_DIR:", BASE_DIR)
    print("DATA_DIR:", DATA_DIR)
    print("FIG_DIR :", FIG_DIR)
    print()

    dfs_full, df_full_all = load_full_splits()

    debug("[main] Full data sample:")
    debug(df_full_all.head().to_string())

    subsets, df_subset_all = create_subsets(dfs_full)

    debug("[main] Subset combined sample:")
    debug(df_subset_all.head().to_string())

    make_overview_table(df_subset_all)
    make_split_stats_table(subsets)
    make_length_bucket_table(df_subset_all)

    subset_rating_distribution(df_subset_all)
    subset_review_length_distribution(df_subset_all)
    subset_reviews_over_time(df_subset_all)
    subset_class_distribution_by_split(subsets)

    make_flowchart_figure()

    print("\n=== Finished")
    print("Data in:", DATA_DIR)
    print("Figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
