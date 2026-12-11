"""Fine-tune only the classifier head of the video model on data/frames crops.

The original Colab full fine-tune (AUC 0.985) was lost; this rebuilds a working
detector locally on CPU by freezing the SigLIP backbone and training the final
linear layer. Features are extracted once (classifier temporarily swapped for
Identity, so whatever pooling the architecture uses is preserved exactly).

Split is grouped by video id (the parent folder of each crop) — crops from the
same video never appear in both train and val, avoiding the leakage that
produced fake-perfect metrics in earlier experiments.

Outputs:
  models/video_model_ft/           drop-in replacement checkpoint
  outputs/video_val_probs.csv      per-crop val probabilities (fusion input)
  metrics/video_metrics.json       AUC / accuracy on the grouped val split
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models/video_model"
DST = ROOT / "models/video_model_ft"
SEED = 42
BATCH = 32
VAL_FRAC = 0.2

# label ids follow the checkpoint's id2label: {0: Fake, 1: Real}
LABEL_ID = {"fake": 0, "real": 1}


def collect_samples():
    samples = []  # (path, label_id, video_id)
    for cls, lid in LABEL_ID.items():
        for p in (ROOT / "data/frames" / cls).rglob("*.jpg"):
            samples.append((p, lid, f"{cls}/{p.parent.name}"))
    return samples


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    processor = AutoImageProcessor.from_pretrained(str(SRC))
    model = AutoModelForImageClassification.from_pretrained(str(SRC))
    model.eval()

    samples = collect_samples()
    vids = sorted({v for _, _, v in samples})
    random.shuffle(vids)
    val_vids = set(vids[: int(len(vids) * VAL_FRAC)])
    print(f"{len(samples)} crops from {len(vids)} videos "
          f"({len(val_vids)} videos held out for validation)")

    # --- extract pooled features with the classifier bypassed ---
    clf_in = model.classifier.in_features
    orig_classifier = model.classifier
    model.classifier = nn.Identity()

    feats, labels, is_val = [], [], []
    with torch.no_grad():
        for i in range(0, len(samples), BATCH):
            batch = samples[i:i + BATCH]
            imgs = [Image.open(p).convert("RGB") for p, _, _ in batch]
            inputs = processor(images=imgs, return_tensors="pt")
            feats.append(model(**inputs).logits)
            labels += [l for _, l, _ in batch]
            is_val += [v in val_vids for _, _, v in batch]
            if (i // BATCH) % 20 == 0:
                print(f"  features {i}/{len(samples)}", flush=True)

    X = torch.cat(feats)
    y = torch.tensor(labels)
    val_mask = torch.tensor(is_val)
    print(f"features: {tuple(X.shape)} | train={int((~val_mask).sum())} val={int(val_mask.sum())}")

    # --- train linear head ---
    head = nn.Linear(clf_in, 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    Xtr, ytr = X[~val_mask], y[~val_mask]
    for epoch in range(300):
        opt.zero_grad()
        loss = loss_fn(head(Xtr), ytr)
        loss.backward()
        opt.step()
        if epoch % 100 == 0:
            print(f"  epoch {epoch} loss {loss.item():.4f}")

    # --- evaluate on grouped val split (prob of class 0 = Fake) ---
    head.eval()
    with torch.no_grad():
        probs_fake = torch.softmax(head(X[val_mask]), dim=1)[:, 0].numpy()
    y_val = y[val_mask].numpy()
    y_is_fake = (y_val == 0).astype(int)
    auc = roc_auc_score(y_is_fake, probs_fake)
    acc = accuracy_score(y_is_fake, (probs_fake >= 0.5).astype(int))
    print(f"\nVAL (grouped by video): AUC={auc:.4f} Accuracy={acc:.4f}")

    # --- persist metrics, fusion input CSV, and checkpoint ---
    (ROOT / "metrics").mkdir(exist_ok=True)
    with open(ROOT / "metrics/video_metrics.json", "w") as f:
        json.dump({"AUC": auc, "Accuracy": acc,
                   "eval": "head-only fine-tune, val grouped by video id",
                   "n_val_crops": int(val_mask.sum())}, f, indent=4)

    val_paths = [str(samples[i][0].relative_to(ROOT)) for i in range(len(samples)) if is_val[i]]
    pd.DataFrame({"file": val_paths, "label_true": y_is_fake, "prob_fake": probs_fake}) \
        .to_csv(ROOT / "outputs/video_val_probs.csv", index=False)

    model.classifier = nn.Linear(clf_in, 2)
    model.classifier.load_state_dict(head.state_dict())
    model.save_pretrained(str(DST))
    processor.save_pretrained(str(DST))
    print(f"saved checkpoint -> {DST}")
    print("Now point config.yaml video.model_path at models/video_model_ft")

    # restore (in case of interactive reuse)
    model.classifier = orig_classifier


if __name__ == "__main__":
    main()
