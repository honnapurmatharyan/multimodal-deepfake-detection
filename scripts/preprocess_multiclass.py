# preprocess_multiclass.py
"""
Robust multiclass preprocessing for fake.csv.

- Reads the CSV (tries multiple encodings, fallback decode-with-replace).
- Builds 'text_input' = title + " — " + text (or falls back to first non-label column).
- Keeps original multiclass labels from 'type' (or 'label') and assigns stable label_id values.
- Performs stratified train/val/test split (defaults: 80/10/10).
- Writes:
    C:\Projects\deepfake_edit_edit\data\text\train.csv
    ...\val.csv
    ...\test.csv
    ...\label_id_map.json

Usage:
    python .\scripts\preprocess_multiclass.py --input "text\fake.csv" --outdir "data\text"
"""
import os
import argparse
import json
import re
import unicodedata
import html
from io import StringIO
from collections import OrderedDict, Counter

import pandas as pd
from sklearn.model_selection import train_test_split


def try_read_csv(path):
    """Try reading CSV with several encodings, fallback to decode-with-replace."""
    encodings = ("utf-8", "latin1", "cp1252", "utf-16")
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, engine="python")
        except Exception:
            continue
    # final fallback: read bytes and decode with replacement
    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    return pd.read_csv(StringIO(text))


def clean_text(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = html.unescape(s)
    # common mojibake fixes seen in your dataset
    s = s.replace("â€™", "'").replace("â€¦", "...").replace("â€", '"').replace("�", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_text_input(df: pd.DataFrame) -> pd.DataFrame:
    if "title" in df.columns and "text" in df.columns:
        df["text_input"] = (df["title"].fillna("") + " — " + df["text"].fillna("")).astype(str)
    else:
        # fallback: choose first non-label column
        candidates = [c for c in df.columns if c.lower() not in ("uuid", "type", "label")]
        if not candidates:
            raise RuntimeError("No suitable text columns found in CSV.")
        df["text_input"] = df[candidates[0]].astype(str)
    df["text_input"] = df["text_input"].apply(clean_text)
    return df


def detect_and_map_labels(df: pd.DataFrame):
    if "type" in df.columns:
        df["label"] = df["type"].astype(str).str.strip()
    elif "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip()
    else:
        raise RuntimeError("Label column not found. Expected 'type' or 'label' in CSV.")

    counts = Counter(df["label"])
    # create stable label_id map ordered by frequency (most common gets id 0)
    sorted_labels = [lab for lab, _ in counts.most_common()]
    label_id_map = OrderedDict((lab, i) for i, lab in enumerate(sorted_labels))
    df["label_id"] = df["label"].map(label_id_map)
    return df, label_id_map


def write_splits(train_df, val_df, test_df, outdir, label_id_map):
    os.makedirs(outdir, exist_ok=True)
    cols = ["uuid", "text_input", "label", "label_id"]
    for extra in ("domain_rank", "spam_score", "published"):
        if extra in train_df.columns:
            cols.append(extra)

    train_df[cols].to_csv(os.path.join(outdir, "train.csv"), index=False)
    val_df[cols].to_csv(os.path.join(outdir, "val.csv"), index=False)
    test_df[cols].to_csv(os.path.join(outdir, "test.csv"), index=False)

    with open(os.path.join(outdir, "label_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_id_map, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Preprocess multiclass text CSV for embedding/classifier training.")
    parser.add_argument("--input", default="text/fake.csv", help="Input CSV path")
    parser.add_argument("--outdir", default="data/text", help="Output directory for splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--test-size", type=float, default=0.10, help="Test set fraction")
    parser.add_argument("--val-size", type=float, default=0.10, help="Validation set fraction")
    args = parser.parse_args()

    print("Reading:", args.input)
    df = try_read_csv(args.input)
    print("Loaded rows:", len(df), "columns:", list(df.columns))

    # keep only english rows if language column present
    if "language" in df.columns:
        before = len(df)
        df = df[df["language"].fillna("").str.lower() == "english"]
        print(f"Filtered non-English rows: {before} -> {len(df)}")

    df = build_text_input(df)
    # drop rows with empty text_input
    before = len(df)
    df = df[df["text_input"].str.strip().str.len() > 0].copy()
    print(f"Dropped empty text rows: {before} -> {len(df)}")

    df, label_id_map = detect_and_map_labels(df)
    print("Detected labels (sample up to 50):", list(label_id_map.keys())[:50])
    if len(label_id_map) < 2:
        raise RuntimeError(f"Need at least 2 distinct classes for supervised training. Found: {label_id_map}")

    # stratified split by label_id
    test_size = args.test_size
    val_size = args.val_size
    if test_size + val_size >= 1.0:
        raise ValueError("test-size + val-size must be < 1.0")

    train_df, temp_df = train_test_split(df, test_size=(test_size + val_size),
                                         stratify=df["label_id"], random_state=args.seed)
    val_relative = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(temp_df, test_size=val_relative,
                                       stratify=temp_df["label_id"], random_state=args.seed)

    write_splits(train_df, val_df, test_df, args.outdir, label_id_map)

    print("Saved splits to", args.outdir)
    print("Label -> ID map:", label_id_map)
    print("Counts (train/val/test):", len(train_df), len(val_df), len(test_df))


if __name__ == "__main__":
    main()
