
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)
from sklearn.calibration import calibration_curve

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from tqdm.auto import tqdm

DEBUG = False 

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_electronics"
FIG_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

if DEBUG:
    LOGREG_TRAIN_SUBSAMPLE = 20_000
    DISTIL_TRAIN_SUBSAMPLE = 10_000
    DISTIL_VAL_SUBSAMPLE = 2_000
else:
    LOGREG_TRAIN_SUBSAMPLE = 200_000
    DISTIL_TRAIN_SUBSAMPLE = 200_000
    DISTIL_VAL_SUBSAMPLE = 50_000

MAX_FEATURES = 50_000

MAX_SEQ_LEN = 256
BATCH_SIZE = 16
DISTIL_EPOCHS = 2
DISTIL_LR = 2e-5

N_ECE_BINS = 10

RANDOM_SEED = 42
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def set_seed(seed: int = 42):
    print(f"[set_seed] Using seed = {seed}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[device] Using Apple MPS (Metal GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[device] Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("[device] Using CPU")
    return device


def stratified_sample(df: pd.DataFrame, n_samples: int, label_col: str = "label") -> pd.DataFrame:
    """Stratified subsample by label."""
    n_samples = min(n_samples, len(df))
    print(f"[stratified_sample] Sampling ~{n_samples} rows stratified by '{label_col}'")
    counts = df[label_col].value_counts()
    rows = []
    for label, count in counts.items():
        frac = n_samples * (count / len(df))
        k = int(round(frac))
        k = min(k, count)
        print(f"  label={label}: taking {k} of {count}")
        rows.append(df[df[label_col] == label].sample(n=k, random_state=RANDOM_SEED))
    subset = pd.concat(rows).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    print("[stratified_sample] Final stratified subset size:", len(subset))
    print(subset[label_col].value_counts(), "\n")
    return subset


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = N_ECE_BINS) -> float:
    """Expected Calibration Error for binary probs."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probs, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        conf = probs[mask].mean()
        acc = y_true[mask].mean()
        ece += np.abs(acc - conf) * (mask.sum() / len(probs))
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    mcc = matthews_corrcoef(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, probs)
    except ValueError:
        auc = float("nan")
    brier = brier_score_loss(y_true, probs)
    ece = compute_ece(probs, y_true, n_bins=N_ECE_BINS)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "mcc": mcc,
        "auc": auc,
        "brier": brier,
        "ece": ece,
    }


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / e_x.sum(axis=axis, keepdims=True)


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int = MAX_SEQ_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

        print("[ReviewDataset] Tokenising data...")
        self.encodings = self.tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def build_temporal_quantiles(df_test: pd.DataFrame, n_quantiles: int = 4):
    """Return dict of quantile_name -> index array (positions in df_test)."""
    order = np.argsort(df_test["timestamp"].values)
    q_size = len(order) // n_quantiles
    quantiles = {}
    for i in range(n_quantiles):
        if i < n_quantiles - 1:
            idx = order[i * q_size:(i + 1) * q_size]
        else:
            idx = order[i * q_size:]
        quantiles[f"Q{i+1}"] = idx
    return quantiles


def plot_reliability_diagram(y_true, probs, model_name, out_path: Path):
    prob_pos = probs
    fop, mpv = calibration_curve(y_true, prob_pos, n_bins=N_ECE_BINS, strategy="uniform")

    plt.figure()
    plt.plot(mpv, fop, "s-", label="Empirical")
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    plt.xlabel("Predicted probability (positive)")
    plt.ylabel("Empirical positive fraction")
    plt.title(f"Reliability diagram – {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved reliability diagram to: {out_path}")


def plot_confusion_matrices(y_true, y_pred_lr, y_pred_db, out_path: Path):
    cm_lr = confusion_matrix(y_true, y_pred_lr)
    cm_db = confusion_matrix(y_true, y_pred_db)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, cm, title in zip(axes, [cm_lr, cm_db], ["LogReg", "DistilBERT"]):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices to {out_path}")


def plot_temporal_metric(log_df, distil_df, metric: str, out_path: Path, ylabel: str = None):
    ylabel = ylabel or metric
    plt.figure()
    plt.plot(log_df["quantile"], log_df[metric], marker="o", label="LogReg")
    plt.plot(distil_df["quantile"], distil_df[metric], marker="o", label="DistilBERT")
    plt.xlabel("Temporal quantile (test)")
    plt.ylabel(ylabel)
    plt.title(f"{metric} over temporal quantiles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved temporal {metric} plot to {out_path}")


def plot_main_comparison(log_df, distil_df, out_path: Path):
    """Bar chart comparing macro-F1, MCC and ECE on the test set."""
    metrics = ["macro_f1", "mcc", "ece"]
    labels = ["Macro-F1 (↑)", "MCC (↑)", "ECE (↓)"]
    log_vals = [log_df[m].mean() for m in metrics]
    distil_vals = [distil_df[m].mean() for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure()
    plt.bar(x - width / 2, log_vals, width, label="LogReg")
    plt.bar(x + width / 2, distil_vals, width, label="DistilBERT")
    plt.xticks(x, labels)
    plt.ylabel("Score")
    plt.title("Model comparison on test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved main comparison bar chart to {out_path}")


def plot_length_bucket_performance(df_test, y_pred_lr, y_pred_db, out_path: Path, results_dir: Path = RESULTS_DIR):
    """Compare macro-F1 by review-length bucket for both models."""
    if "review_length" not in df_test.columns:
        df_test["review_length"] = df_test["text"].fillna("").str.split().apply(len)

    bins = [0, 20, 50, 100, 200, np.inf]
    labels = ["0–19", "20–49", "50–99", "100–199", "200+"]

    df = df_test.copy()
    df["length_bucket"] = pd.cut(df["review_length"], bins=bins, labels=labels, right=False)

    rows = []
    for bucket in labels:
        mask = df["length_bucket"] == bucket
        n = mask.sum()
        if n < 50:
            continue  
        y_true = df.loc[mask, "label"].values
        y_lr = y_pred_lr[mask.values]
        y_db = y_pred_db[mask.values]
        rows.append(
            {
                "bucket": bucket,
                "n": n,
                "logreg_macro_f1": f1_score(y_true, y_lr, average="macro"),
                "distil_macro_f1": f1_score(y_true, y_db, average="macro"),
            }
        )

    bucket_df = pd.DataFrame(rows)
    csv_path = results_dir / "length_bucket_performance.csv"
    bucket_df.to_csv(csv_path, index=False)
    print("Saved length-bucket performance to", csv_path)

    plt.figure()
    x = np.arange(len(bucket_df))
    width = 0.35
    plt.bar(x - width / 2, bucket_df["logreg_macro_f1"], width, label="LogReg")
    plt.bar(x + width / 2, bucket_df["distil_macro_f1"], width, label="DistilBERT")
    plt.xticks(x, bucket_df["bucket"])
    plt.ylabel("Macro-F1")
    plt.title("Macro-F1 by review length bucket")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved length-bucket performance plot to {out_path}")


def run_logreg_experiment(train_df, val_df, test_df, temporal_idx: dict):
    print("\n=== LOGISTIC REGRESSION EXPERIMENT ===\n")

    train_sub = stratified_sample(train_df, LOGREG_TRAIN_SUBSAMPLE, label_col="label")

    print("[LogReg] Fitting TF–IDF vectorizer on train texts...")
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
    )
    X_train = vectorizer.fit_transform(train_sub["text"].fillna(""))
    X_val = vectorizer.transform(val_df["text"].fillna(""))
    X_test = vectorizer.transform(test_df["text"].fillna(""))

    y_train = train_sub["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    print(f"[LogReg] TF–IDF shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}\n")

    C_grid = [0.1, 1.0]
    tuning_records = []

    print("[LogReg] Hyperparameter search over C values:")
    best_C = None
    best_val_macro_f1 = -1.0
    best_model = None

    for C in C_grid:
        print(f"  > C = {C}")
        clf = LogisticRegression(
            C=C,
            penalty="l2",
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0

        val_probs = clf.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        metrics = compute_metrics(y_val, val_preds, val_probs)
        metrics["C"] = C
        metrics["train_time_sec"] = train_time
       
        metrics["val_accuracy"] = metrics["accuracy"]
        metrics["val_macro_f1"] = metrics["macro_f1"]
        tuning_records.append(metrics)

        print(f"  [Val (C={C})] Metrics:")
        for k in ["accuracy", "macro_f1", "mcc", "auc", "brier", "ece"]:
            print(f"    {k:<10}: {metrics[k]:.4f}")
        print(f"\n    Training time: {train_time:.1f} seconds\n")

        if metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = metrics["macro_f1"]
            best_C = C
            best_model = clf

    tuning_df = pd.DataFrame(tuning_records)
    print("Hyperparameter tuning results (LogReg):")
    print(tuning_df[["C", "val_macro_f1", "val_accuracy", "train_time_sec"]], "\n")

    print(f"[LogReg] Selected C = {best_C} (val macro-F1 = {best_val_macro_f1:.4f})\n")

    t0 = time.time()
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    _ = time.time() - t0 

    metrics_test = compute_metrics(y_test, test_preds, test_probs)
    metrics_test["seed"] = RANDOM_SEED
    metrics_test["train_time_sec"] = tuning_df.loc[tuning_df["C"] == best_C, "train_time_sec"].iloc[0]

    print("[LogReg] === Final run seed 42 ===")
    print(f"  Training time (seed 42): {metrics_test['train_time_sec']:.1f} seconds")
    print("  [TEST (seed=42)] Metrics:")
    for k in ["accuracy", "macro_f1", "mcc", "auc", "brier", "ece"]:
        print(f"    {k:<10}: {metrics_test[k]:.4f}")
    print()

    plot_reliability_diagram(y_test, test_probs, "LogReg", FIG_DIR / "reliability_diagram_logreg.png")

    temporal_records = []
    for q_name, idx in temporal_idx.items():
        probs_q = test_probs[idx]
        y_q = y_test[idx]
        preds_q = (probs_q >= 0.5).astype(int)
        m_q = compute_metrics(y_q, preds_q, probs_q)
        m_q["quantile"] = q_name
        m_q["seed"] = RANDOM_SEED
        temporal_records.append(m_q)
        print(f"  [TEST {q_name} (seed=42)] Metrics:")
        for k in ["accuracy", "macro_f1", "mcc", "auc", "brier", "ece"]:
            print(f"    {k:<10}: {m_q[k]:.4f}")
        print()

    test_df = pd.DataFrame([metrics_test])
    test_df.to_csv(RESULTS_DIR / "logreg_test_metrics.csv", index=False)
    temporal_df = pd.DataFrame(temporal_records)
    temporal_df.to_csv(RESULTS_DIR / "logreg_test_temporal_metrics.csv", index=False)

    print("Saved LogReg metrics table to", RESULTS_DIR / "logreg_test_metrics.csv")
    print("\n", test_df.describe().round(6), "\n")
    print("Saved LogReg temporal metrics to", RESULTS_DIR / "logreg_test_temporal_metrics.csv", "\n")

    return y_test, test_preds, test_probs, temporal_df


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_examples = 0

    for batch in tqdm(loader, desc="Train epoch", leave=False):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_examples += bs

    return total_loss / n_examples


def evaluate_distilbert(model, loader, device):
    model.eval()
    total_loss = 0.0
    n_examples = 0
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            bs = labels.size(0)
            total_loss += loss.item() * bs
            n_examples += bs

            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    probs = softmax_np(logits, axis=1)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = compute_metrics(labels, preds, probs)
    metrics["loss"] = total_loss / n_examples
    return metrics, labels, probs, preds


def run_distilbert_experiment(train_df, val_df, test_df, temporal_idx: dict, device):
    print("=== DISTILBERT EXPERIMENT ===\n")

    if DEBUG:
        print("[DistilBERT] DEBUG mode: using stratified subsets.")

    train_used = stratified_sample(train_df, DISTIL_TRAIN_SUBSAMPLE, label_col="label")
    val_used = stratified_sample(val_df, DISTIL_VAL_SUBSAMPLE, label_col="label")

    print(f"[DistilBERT] Train used: {len(train_used):,} rows")
    print(f"[DistilBERT] Val used:   {len(val_used):,} rows")
    print(f"[DistilBERT] Test size:  {len(test_df):,} rows\n")

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    )
    model.to(device)

    print("[DistilBERT] Building datasets and dataloaders...")
    train_ds = ReviewDataset(train_used["text"].fillna(""), train_used["label"].values, tokenizer)
    val_ds = ReviewDataset(val_used["text"].fillna(""), val_used["label"].values, tokenizer)
    test_ds = ReviewDataset(test_df["text"].fillna(""), test_df["label"].values, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=DISTIL_LR)

    print("\n[DistilBERT] Training config:")
    print(f"  Epochs    : {DISTIL_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  LR        : {DISTIL_LR}")
    print(f"  Train size: {len(train_ds)}")
    print(f"  Val size  : {len(val_ds)}\n")

    history = []
    t_start = time.time()
    for epoch in range(1, DISTIL_EPOCHS + 1):
        print(f"--- DistilBERT Epoch {epoch}/{DISTIL_EPOCHS} ---")
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics, _, _, _ = evaluate_distilbert(model, val_loader, device)
        print(f"  [Epoch {epoch}] Train loss: {train_loss:.4f}")
        print(f"  [Epoch {epoch}] Val loss  : {val_metrics['loss']:.4f}")
        print(f"  [Epoch {epoch}] Val acc   : {val_metrics['accuracy']:.4f}")
        print(f"  [Epoch {epoch}] Val macroF: {val_metrics['macro_f1']:.4f}\n")
        epoch_rec = {"epoch": epoch, "train_loss": train_loss}
        epoch_rec.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(epoch_rec)

    train_time_total = time.time() - t_start

    print("[DistilBERT] Final evaluation on TEST")
    test_metrics, y_test, test_probs, test_preds = evaluate_distilbert(model, test_loader, device)
    test_metrics["seed"] = RANDOM_SEED
    test_metrics["train_time_sec"] = train_time_total

    print("  [TEST (DistilBERT)] Metrics:")
    for k in ["accuracy", "macro_f1", "mcc", "auc", "brier", "ece"]:
        print(f"    {k:<10}: {test_metrics[k]:.4f}")
    print(f"    seed        : {RANDOM_SEED}")
    print(f"    loss        : {test_metrics['loss']:.4f}")
    print(f"    train_time_sec: {train_time_total:.1f}\n")

    plot_reliability_diagram(y_test, test_probs, "DistilBERT", FIG_DIR / "reliability_diagram_distilbert.png")

    temporal_records = []
    for q_name, idx in temporal_idx.items():
        probs_q = test_probs[idx]
        y_q = y_test[idx]
        preds_q = (probs_q >= 0.5).astype(int)
        m_q = compute_metrics(y_q, preds_q, probs_q)
        m_q["quantile"] = q_name
        m_q["seed"] = RANDOM_SEED
        temporal_records.append(m_q)

        print(f"  [TEST {q_name} (DistilBERT)] Metrics:")
        for k in ["accuracy", "macro_f1", "mcc", "auc", "brier", "ece"]:
            print(f"    {k:<10}: {m_q[k]:.4f}")
        print()

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(RESULTS_DIR / "distilbert_val_history.csv", index=False)

    test_df = pd.DataFrame([test_metrics])
    test_df.to_csv(RESULTS_DIR / "distilbert_test_metrics.csv", index=False)

    temporal_df = pd.DataFrame(temporal_records)
    temporal_df.to_csv(RESULTS_DIR / "distilbert_test_temporal_metrics.csv", index=False)

    print("Saved DistilBERT metrics table to", RESULTS_DIR / "distilbert_test_metrics.csv")
    print("\n", test_df.describe().round(6), "\n")
    print("Saved DistilBERT temporal metrics to", RESULTS_DIR / "distilbert_test_temporal_metrics.csv", "\n")

    return y_test, test_preds, test_probs, temporal_df


def main():
    print("=== 02_run_experiments.py ===\n")
    print(f"DEBUG mode: {DEBUG}")
    set_seed(RANDOM_SEED)
    device = get_device()
    print("Results directory:", RESULTS_DIR, "\n")

    train_path = DATA_DIR / "electronics_subset_train.csv"
    val_path = DATA_DIR / "electronics_subset_val.csv"
    test_path = DATA_DIR / "electronics_subset_test.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    print("=== Loading subset splits ===")
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        years = pd.to_datetime(df["timestamp"], unit="ms").dt.year
        print(
            f"[{name}] {len(df):,} rows, {df['user_id'].nunique():,} users, "
            f"{df['parent_asin'].nunique():,} items, years {years.min()}–{years.max()}, "
            f"prop_positive={df['label'].mean():.3f}"
        )
    print()

    print("=== Creating temporal quantiles on TEST ===")
    temporal_idx = build_temporal_quantiles(test_df, n_quantiles=4)
    for q_name, idx in temporal_idx.items():
        years = pd.to_datetime(test_df.iloc[idx]["timestamp"], unit="ms").dt.year
        prop_pos = test_df.iloc[idx]["label"].mean()
        print(
            f"  {q_name}: {len(idx):,} reviews, years {years.min()}–{years.max()}, "
            f"prop_positive={prop_pos:.3f}"
        )
    print()

    y_test_lr, y_pred_lr, probs_lr, temporal_lr = run_logreg_experiment(
        train_df, val_df, test_df, temporal_idx
    )

    y_test_db, y_pred_db, probs_db, temporal_db = run_distilbert_experiment(
        train_df, val_df, test_df, temporal_idx, device
    )

    assert np.array_equal(y_test_lr, y_test_db), "Test labels mismatch between pipelines."

    plot_confusion_matrices(
        y_test_lr,
        y_pred_lr,
        y_pred_db,
        FIG_DIR / "confusion_matrices_logreg_distilbert.png",
    )

    plot_temporal_metric(
        temporal_lr, temporal_db, "macro_f1", FIG_DIR / "temporal_macro_f1.png", ylabel="Macro-F1"
    )
    plot_temporal_metric(
        temporal_lr, temporal_db, "ece", FIG_DIR / "temporal_ece.png", ylabel="ECE"
    )

    logreg_metrics_df = pd.read_csv(RESULTS_DIR / "logreg_test_metrics.csv")
    distil_metrics_df = pd.read_csv(RESULTS_DIR / "distilbert_test_metrics.csv")
    plot_main_comparison(
        logreg_metrics_df, distil_metrics_df, FIG_DIR / "main_model_comparison.png"
    )

    plot_length_bucket_performance(
        test_df,
        y_pred_lr,
        y_pred_db,
        FIG_DIR / "length_bucket_performance.png",
        results_dir=RESULTS_DIR,
    )

    print("\n=== Finished 02_run_experiments.py ===")


if __name__ == "__main__":
    main()
