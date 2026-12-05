"""
Model 5 - CNN + BiLSTM + Attention for sentiment classification.

Pipeline: Embedding -> Conv1D (local features) -> MaxPool -> BiLSTM (sequence context)
          -> Attention pooling (weights each time step) -> Dense -> sigmoid

Data:   Amazon Reviews 2023 review files (*.jsonl or *.jsonl.gz) in DATA_DIR.
Labels: rating 4-5 -> positive (1), rating 1-2 -> negative (0), rating 3 dropped.
Output: metrics.json, predictions.csv, per_category_accuracy.csv, model.keras
"""
import glob
import gzip
import json
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# ----------------------------- Configuration -----------------------------
DATA_DIR = r"D:\Research Paper\Sentiment Analyser Research\archive (1)"
CATEGORY_MAP_FILE = os.path.join(DATA_DIR, "asin2category.json")
OUTPUT_DIR = os.path.join(DATA_DIR, "results", "05_cnn_lstm_attention")

TEXT_FIELD = "text"
RATING_FIELD = "rating"
MAX_SAMPLES = 200_000      # total reviews to use (split evenly across files); None = all
MAX_WORDS = 20_000
MAX_LEN = 200
EMBED_DIM = 128
CONV_FILTERS = 128
CONV_KERNEL = 5
LSTM_UNITS = 128
EPOCHS = 10
BATCH_SIZE = 64
SEED = 42


# ----------------------------- Data loading -----------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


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


def vectorize(fit_texts, texts_to_encode):
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(fit_texts)
    encoded = [
        pad_sequences(tokenizer.texts_to_sequences(t), maxlen=MAX_LEN,
                      padding="post", truncating="post")
        for t in texts_to_encode
    ]
    return tokenizer, encoded


# ----------------------------- Attention layer -----------------------------
@tf.keras.utils.register_keras_serializable(package="sentiment")
class AttentionPooling(layers.Layer):
    """Learns a score per time step, softmaxes over time, and returns the weighted sum."""

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        scores = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=[[2], [0]]))  # (batch, time, 1)
        weights = tf.nn.softmax(scores, axis=1)                             # attention over time
        return tf.reduce_sum(inputs * weights, axis=1)                      # (batch, features)


# ----------------------------- Model -----------------------------
def build_model():
    inputs = layers.Input(shape=(MAX_LEN,))
    x = layers.Embedding(MAX_WORDS, EMBED_DIM)(inputs)
    x = layers.Conv1D(CONV_FILTERS, CONV_KERNEL, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Bidirectional(
        layers.LSTM(LSTM_UNITS, return_sequences=True, dropout=0.2))(x)
    x = AttentionPooling()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return compile_model(models.Model(inputs, outputs))


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_callbacks():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return [
        callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, "model.keras"),
                                  monitor="val_loss", save_best_only=True),
    ]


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
    df = load_reviews(DATA_DIR, MAX_SAMPLES)
    print(f"Usable reviews: {len(df):,}")
    print(df["label"].map({0: "negative", 1: "positive"}).value_counts())

    train_df, val_df, test_df = split_data(df)
    tokenizer, (X_train, X_val, X_test) = vectorize(
        train_df["text"], [train_df["text"], val_df["text"], test_df["text"]])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "tokenizer.json"), "w", encoding="utf-8") as fh:
        fh.write(tokenizer.to_json())

    model = build_model()
    model.summary()
    model.fit(
        X_train, train_df["label"].values,
        validation_data=(X_val, val_df["label"].values),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=make_callbacks(), verbose=1,
    )

    best_model = models.load_model(os.path.join(OUTPUT_DIR, "model.keras"))
    probs = best_model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    save_results(test_df, probs)


if __name__ == "__main__":
    main()
