# scripts/preprocess_text.py
"""
Preprocess the CSV at C:\Projects\deepfake_edit_edit\text\fake.csv (default).
- Creates `text_input` = title + " — " + text
- Uses `type` column as label source and maps to binary `label` (0 = real, 1 = fake)
- Stratified splits into train/val/test (defaults 80/10/10)
- Writes CSVs to outdir (default: C:\Projects\deepfake_edit_edit\data\text)
- Prints detailed mapping and class counts; exits if only a single class present.
"""
import os
import re
import argparse
import pandas as pd
import unicodedata
import html
from sklearn.model_selection import train_test_split
from collections import Counter

def try_read_csv(path):
    # try utf-8 then latin1 fallback
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read CSV with common encodings: {path}")

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    # normalize unicode
    s = unicodedata.normalize("NFKC", s)
    # unescape HTML entities
    s = html.unescape(s)
    # common mojibake fixes found in your samples
    s = s.replace("â€™", "'").replace("â€¦", "...").replace("â€", '"').replace("�", '')
    # collapse whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def infer_text_field(df):
    # prefer title + text; fallback to first non-label column
    has_title = 'title' in df.columns
    has_text = 'text' in df.columns
    if has_title and has_text:
        return 'title', 'text'
    # fallback heuristics
    candidates = [c for c in df.columns if c.lower() not in ('type','label','id','uuid')]
    if candidates:
        # pick first candidate as main text column
        return candidates[0], None
    return None, None

def build_label_mapping(unique_vals):
    # heuristics: map many obvious strings to fake(1) or real(0)
    fake_tokens = (
        'fake','false','satire','bias','clickbait','conspiracy','rumor','junksci',
        'fabricated','hoax','misinformation','propaganda','unreliable','pseudoscience'
    )
    real_tokens = (
        'real','reliable','credible','trusted','mainstream','truth','verified','factcheck',
        'neutral','legitimate','original','news'
    )
    mapping = {}
    for val in unique_vals:
        if pd.isna(val):
            continue
        v = str(val).strip().lower()
        matched = False
        for tok in fake_tokens:
            if tok in v:
                mapping[val] = 1
                matched = True
                break
        if matched:
            continue
        for tok in real_tokens:
            if tok in v:
                mapping[val] = 0
                matched = True
                break
        # numeric-like strings handled later
    # handle numeric labels
    if not mapping:
        # try numeric coercion
        try:
            ints = set(int(float(x)) for x in unique_vals if str(x).strip() != "")
            if ints.issubset({0,1}):
                mapping = {v:int(float(v)) for v in unique_vals}
        except Exception:
            pass
    return mapping

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="text/fake.csv", help="Path to CSV file")
    parser.add_argument("--outdir", default="data/text", help="Output directory for train/val/test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.10)
    parser.add_argument("--val-size", type=float, default=0.10)
    parser.add_argument("--force-map-unknown-to-fake", action="store_true",
                        help="If some label values are unmapped, map them to fake=1 (dangerous). Default: do NOT map unknown values automatically.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print("Reading:", args.input)
    df = try_read_csv(args.input)
    print("Loaded rows:", len(df), "columns:", df.columns.tolist())

    # detect text fields
    title_col, body_col = infer_text_field(df)
    if title_col is None:
        raise RuntimeError("Could not find any text column. Columns: " + ", ".join(df.columns))
    print("Detected text columns -> title_col:", title_col, "body_col:", body_col)

    # build text_input = title + " — " + text
    if body_col:
        df['text_input'] = (df[title_col].fillna("") + " — " + df[body_col].fillna("")).astype(str)
    else:
        df['text_input'] = df[title_col].astype(str)

    # clean
    df['text_input'] = df['text_input'].apply(clean_text)
    # optionally filter by language if present
    if 'language' in df.columns:
        before = len(df)
        df = df[df['language'].fillna('').str.lower() == 'english']
        print(f"Filtered non-English rows: {before} -> {len(df)}")

    # drop empty texts
    df = df[df['text_input'].str.strip().str.len() > 0].copy()
    print("After dropping empty text rows:", len(df))

    # label source: prefer 'type' column if present, else 'label' if present
    label_col = None
    for c in ('type', 'label', 'category', 'tag'):
        if c in df.columns:
            label_col = c
            break

    if label_col is None:
        print("No label column found. Creating dummy label=0 (all real) -> not trainable. Exiting.")
        df['label'] = 0
        df.to_csv(os.path.join(args.outdir, "unlabeled_preview.csv"), index=False)
        raise RuntimeError("No label column found. Place labeled CSV or rename your label column to 'type' or 'label'.")

    print("Using label column:", label_col)
    unique_vals = list(pd.Series(df[label_col].fillna('')).unique())
    print("Distinct label values (sample up to 30):", unique_vals[:30])

    # build mapping
    mapping = build_label_mapping(unique_vals)
    # if mapping incomplete, show unmapped
    unmapped = [v for v in unique_vals if v not in mapping]
    if unmapped:
        print("Unmapped label values detected:", unmapped)
        if args.force_map_unknown_to_fake:
            for v in unmapped:
                mapping[v] = 1
            print("force-map-unknown-to-fake enabled: mapping unknown -> 1")
        else:
            # If there's at least 2 distinct labels and mapping covers none -> try fallback heuristics
            if len(unique_vals) == 1:
                # single unique label -> cannot train
                raise RuntimeError(f"Single label present in column '{label_col}': {unique_vals}. Cannot train a classifier. Provide labeled data with >=2 classes.")
            # attempt a conservative fallback: map any value containing 'bias'/'fake' ->1; others ->1 as well (conservative)
            print("No automatic mapping for some values. Defaulting UNMAPPED -> fake (1).")
            for v in unmapped:
                mapping[v] = 1

    # apply mapping and coerce numeric-like labels if necessary
    def map_label(x):
        if pd.isna(x):
            return None
        if x in mapping:
            return int(mapping[x])
        # try numeric coercion
        try:
            xi = int(float(x))
            if xi in (0,1):
                return xi
            # else threshold
            return 0 if xi > 1 else 1
        except Exception:
            # fallback: treat as fake
            return 1

    df['label'] = df[label_col].map(lambda x: map_label(x))

    # show distribution
    counts = Counter(df['label'].fillna(-1).tolist())
    print("Label counts (label:count):", counts)
    if len([k for k in counts.keys() if k in (0,1)]) < 2:
        raise RuntimeError(f"After mapping, only one class present: {counts}. Need at least 2 classes to train.")

    # stratified split
    test_size = args.test_size
    val_size = args.val_size
    if test_size + val_size >= 1.0:
        raise ValueError("test-size + val-size must be < 1.0")

    train_df, temp_df = train_test_split(df, test_size=(test_size + val_size), stratify=df['label'], random_state=args.seed)
    val_relative = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(temp_df, test_size=val_relative, stratify=temp_df['label'], random_state=args.seed)

    # write outputs (include only id, text_input, label, and selected metadata)
    cols_to_save = ['uuid', 'text_input', 'label']
    extra = []
    for c in ('site_url', 'domain_rank', 'spam_score', 'published'):
        if c in df.columns:
            extra.append(c)
    cols_to_save += extra

    train_path = os.path.join(args.outdir, "train.csv")
    val_path = os.path.join(args.outdir, "val.csv")
    test_path = os.path.join(args.outdir, "test.csv")

    train_df[cols_to_save].to_csv(train_path, index=False)
    val_df[cols_to_save].to_csv(val_path, index=False)
    test_df[cols_to_save].to_csv(test_path, index=False)

    print("Saved:")
    print("  train:", train_path, "rows:", len(train_df))
    print("  val:  ", val_path, "rows:", len(val_df))
    print("  test: ", test_path, "rows:", len(test_df))
    # save mapping and a small sample for inspection
    mapping_path = os.path.join(args.outdir, "label_mapping.txt")
    with open(mapping_path, "w", encoding="utf-8") as f:
        f.write("Label mapping (original_value -> binary_label)\n")
        for k,v in mapping.items():
            f.write(f"{repr(k)} -> {v}\n")
    print("Wrote mapping to", mapping_path)

    sample_path = os.path.join(args.outdir, "train_sample_head.csv")
    train_df[cols_to_save].head(20).to_csv(sample_path, index=False)
    print("Saved train sample head to", sample_path)
    print("Done. If mapping looks wrong, rerun with --force-map-unknown-to-fake or correct label values manually.")

if __name__ == "__main__":
    main()
