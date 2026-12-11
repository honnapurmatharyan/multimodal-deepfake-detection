# collapse_labels.py
import pandas as pd, os, json
from sklearn.model_selection import train_test_split

INFILE = "text/fake.csv"
OUTDIR = "data/text_collapsed"
os.makedirs(OUTDIR, exist_ok=True)

print("Reading:", INFILE)
df = pd.read_csv(INFILE, encoding="utf-8", engine="c")

# combine title + text
df["text_input"] = (df["title"].fillna("") + " — " + df["text"].fillna("")).astype(str)
df = df[df["language"].fillna("").str.lower() == "english"]
df = df[df["text_input"].str.strip().str.len() > 0]

# collapse mapping
collapse_map = {
    "bs": "fake",
    "bias": "fake",
    "conspiracy": "fake",
    "fake": "fake",
    "hate": "harmful",
    "state": "harmful",
    "junksci": "harmful",
    "satire": "satire"
}
df["label"] = df["type"].map(collapse_map)
df = df[df["label"].notna()]

# assign numeric IDs
label_order = sorted(df["label"].unique())
label_id_map = {lab: i for i, lab in enumerate(label_order)}
df["label_id"] = df["label"].map(label_id_map)

# stratified split
train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["label_id"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label_id"], random_state=42)

cols = ["uuid", "text_input", "label", "label_id"]
for split, data in [("train", train_df), ("val", val_df), ("test", test_df)]:
    out = os.path.join(OUTDIR, f"{split}.csv")
    data[cols].to_csv(out, index=False)
    print(f"Saved {split}:", len(data))

with open(os.path.join(OUTDIR, "label_id_map.json"), "w", encoding="utf-8") as f:
    json.dump(label_id_map, f, indent=2)

print("Label map:", label_id_map)
print("Done. Output dir:", OUTDIR)
