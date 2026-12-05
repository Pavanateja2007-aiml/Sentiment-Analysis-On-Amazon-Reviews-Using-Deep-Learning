"""
Model 6 - DistilBERT fine-tuned for sentiment classification (PyTorch + Hugging Face).

Data:   Amazon Reviews 2023 review files (*.jsonl or *.jsonl.gz) in DATA_DIR.
Labels: rating 4-5 -> positive (1), rating 1-2 -> negative (0), rating 3 dropped.
Output: metrics.json, predictions.csv, per_category_accuracy.csv, fine-tuned model
        (saved in OUTPUT_DIR as a Hugging Face model directory)

Note: DistilBERT is much slower than the Keras models. On a CPU-only laptop, lower
      MAX_SAMPLES (e.g. 20_000) first to check the pipeline end to end.
"""
import glob
import gzip
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ----------------------------- Configuration -----------------------------
DATA_DIR = r"D:\Research Paper\Sentiment Analyser Research\archive (1)"
CATEGORY_MAP_FILE = os.path.join(DATA_DIR, "asin2category.json")
OUTPUT_DIR = os.path.join(DATA_DIR, "results", "06_distilbert")

MODEL_NAME = "distilbert-base-uncased"
TEXT_FIELD = "text"
RATING_FIELD = "rating"
MAX_SAMPLES = 50_000       # total reviews to use (split evenly across files); None = all
MAX_LEN = 128
EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42


# ----------------------------- Data loading -----------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_reviews(data_dir, max_samples=None):
    files = sorted(
        f for pattern in ("*.jsonl", "*.jsonl.gz")
        for f in glob.glob(os.path.join(data_dir, "**", pattern), recursive=True)
        if "meta" not in os.path.basename(f).lower()
    )
    if not files:
        raise FileNotFoundError(f"No review .jsonl or .jsonl.gz files found in {data_dir}")

    per_file_limit = None if max_samples is None else max(1, max_samples // len(files))
    records = []
    for path in files:
        kept = 0
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if per_file_limit is not None and kept >= per_file_limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                text, rating = rec.get(TEXT_FIELD), rec.get(RATING_FIELD)
                if not text or rating is None:
                    continue
                records.append({
                    "text": str(text),
                    "rating": float(rating),
                    "asin": rec.get("parent_asin") or rec.get("asin"),
                    "source": os.path.splitext(os.path.splitext(os.path.basename(path))[0])[0],
                })
                kept += 1

    df = pd.DataFrame(records)
    df = df[df["rating"] != 3].copy()
    if df.empty:
        raise ValueError("No usable reviews after filtering.")
    df["label"] = (df["rating"] >= 4).astype(int)  # 1 = positive, 0 = negative

    if os.path.exists(CATEGORY_MAP_FILE):
        with open(CATEGORY_MAP_FILE, encoding="utf-8") as fh:
            asin_to_category = json.load(fh)
        df["category"] = df["asin"].map(asin_to_category).fillna(df["source"])
    else:
        df["category"] = df["source"]
    return df.reset_index(drop=True)


def split_data(df):
    train_df, temp_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=SEED)
    return train_df, val_df, test_df


class ReviewDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = list(texts)
        self.labels = list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], int(self.labels[idx])


def make_collate(tokenizer):
    """Tokenizes a batch of raw text with dynamic padding (fast on short batches)."""
    def collate(batch):
        texts, labels = zip(*batch)
        encoding = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        encoding["labels"] = torch.tensor(labels, dtype=torch.long)
        return dict(encoding)
    return collate


# ----------------------------- Training -----------------------------
@torch.no_grad()
def mean_loss(model, loader, device):
    model.eval()
    total = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += model(**batch).loss.item()
    return total / len(loader)


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.array(probs)


def train(model, train_loader, val_loader, device):
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            if step % 500 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"avg_loss={running_loss / step:.4f}")

        val_loss = mean_loss(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={running_loss / len(train_loader):.4f} "
              f"val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(OUTPUT_DIR)
            print("  saved best checkpoint")


# ----------------------------- Evaluation -----------------------------
def save_results(test_df, probs, threshold=0.5):
    y_true = test_df["label"].to_numpy()
    y_pred = (probs >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix [[TN, FP], [FN, TP]]": cm.tolist(),
        "test_size": int(len(y_true)),
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    preds_df = test_df[["category", "label"]].rename(columns={"label": "y_true"}).copy()
    preds_df["y_pred"] = y_pred
    preds_df["prob_positive"] = probs
    preds_df["correct"] = (preds_df["y_true"] == preds_df["y_pred"]).astype(int)
    preds_df.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False)

    per_category = (
        preds_df.groupby("category")
        .agg(accuracy=("correct", "mean"), count=("correct", "size"))
        .reset_index()
        .sort_values("count", ascending=False)
    )
    per_category.to_csv(os.path.join(OUTPUT_DIR, "per_category_accuracy.csv"), index=False)

    print("\n=== Test results ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    return metrics


# ----------------------------- Main -----------------------------
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_reviews(DATA_DIR, MAX_SAMPLES)
    print(f"Usable reviews: {len(df):,}")
    print(df["label"].map({0: "negative", 1: "positive"}).value_counts())

    train_df, val_df, test_df = split_data(df)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2).to(device)

    collate = make_collate(tokenizer)
    train_loader = DataLoader(
        ReviewDataset(train_df["text"], train_df["label"]),
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(
        ReviewDataset(val_df["text"], val_df["label"]),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(
        ReviewDataset(test_df["text"], test_df["label"]),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    train(model, train_loader, val_loader, device)

    best_model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(device)
    tokenizer.save_pretrained(OUTPUT_DIR)
    probs = predict_probs(best_model, test_loader, device)
    save_results(test_df, probs)


if __name__ == "__main__":
    main()
