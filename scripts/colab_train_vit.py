# colab_train_vit.py — full fine-tune of the video deepfake detector on Colab GPU.
#
# Usage on Colab (GPU runtime, e.g. T4):
#   from google.colab import drive; drive.mount('/content/drive')   # STRONGLY recommended
#   !unzip -q frames.zip -d frames
#   !pip install -q transformers datasets accelerate scikit-learn
#   !python colab_train_vit.py
#
# Safeguards vs the 2026-06 run that lost the model:
#   * checkpoints + final zip are written to Google Drive when mounted
#   * split is grouped by video id (same protocol/seed as
#     scripts/finetune_vit_head_local.py) so the AUC is comparable to the
#     local head-only baseline of 0.827 — target is >= 0.85
#   * only frames/fake and frames/real are scanned (debug dirs/logs ignored)

import glob
import os
import random
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

BASE_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
SEED = 42
VAL_FRAC = 0.2
EPOCHS = 3
LR = 2e-5
BATCH = 16

DRIVE_DIR = "/content/drive/MyDrive/deepfake_vit"
BASELINE_AUC = 0.827
TARGET_AUC = 0.85

# label ids follow the checkpoint's id2label: {0: Fake, 1: Real}
LABEL_ID = {"fake": 0, "real": 1}


def collect_samples():
    """(path, label_id, video_id) — video_id matches the local script exactly."""
    samples = []
    for cls, lid in LABEL_ID.items():
        for p in sorted(glob.glob(f"frames/{cls}/**/*.jpg", recursive=True)):
            vid = f"{cls}/{os.path.basename(os.path.dirname(p))}"
            samples.append((p, lid, vid))
    return samples


def grouped_split(samples):
    """Same protocol as finetune_vit_head_local.py: sort ids, seed 42, first 20% = val."""
    vids = sorted({v for _, _, v in samples})
    random.seed(SEED)
    random.shuffle(vids)
    val_vids = set(vids[: int(len(vids) * VAL_FRAC)])
    train = [s for s in samples if s[2] not in val_vids]
    val = [s for s in samples if s[2] in val_vids]
    return train, val


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image

        path, label, _ = self.samples[i]
        img = Image.open(path).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": pixel_values, "labels": label}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    p_fake = probs[:, 0]
    y_fake = (np.array(labels) == 0).astype(int)
    return {
        "auc": roc_auc_score(y_fake, p_fake),
        "accuracy": accuracy_score(labels, np.argmax(logits, axis=1)),
    }


def main():
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        print("WARNING: no GPU — switch Colab runtime to GPU before training.")
    if not os.path.exists("frames/fake") or not os.path.exists("frames/real"):
        print("Extract frames.zip first: !unzip -q frames.zip -d frames")
        return

    drive_ok = os.path.isdir("/content/drive/MyDrive")
    if drive_ok:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        ckpt_dir = f"{DRIVE_DIR}/checkpoints"
        print(f"Google Drive mounted — checkpoints/artifacts persist in {DRIVE_DIR}")
    else:
        ckpt_dir = "./checkpoints"
        print("WARNING: Drive NOT mounted — a disconnect will lose everything.")
        print("Recommended: from google.colab import drive; drive.mount('/content/drive')")

    samples = collect_samples()
    train_s, val_s = grouped_split(samples)
    n_vids = len({v for _, _, v in samples})
    print(f"{len(samples)} crops / {n_vids} videos -> "
          f"train {len(train_s)} crops, val {len(val_s)} crops (grouped, seed {SEED})")

    processor = AutoImageProcessor.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(BASE_MODEL_ID)

    args = TrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH * 2,
        learning_rate=LR,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
        report_to="none",
        seed=SEED,
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=CropDataset(train_s, processor),
        eval_dataset=CropDataset(val_s, processor),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # --- final val metrics: crop-level (comparable to baseline) + video-level ---
    pred = trainer.predict(CropDataset(val_s, processor))
    probs = torch.softmax(torch.tensor(pred.predictions), dim=1).numpy()
    p_fake = probs[:, 0]
    y_fake = np.array([1 if lab == 0 else 0 for _, lab, _ in val_s])

    crop_auc = roc_auc_score(y_fake, p_fake)
    crop_acc = accuracy_score(y_fake, (p_fake >= 0.5).astype(int))

    df = pd.DataFrame({
        "file": [os.path.basename(p) for p, _, _ in val_s],
        "video_id": [v for _, _, v in val_s],
        "label_true": y_fake,          # 1 = fake (repo CSV convention)
        "prob_fake": p_fake,
    })
    by_vid = df.groupby("video_id").agg(label_true=("label_true", "first"),
                                        prob_fake=("prob_fake", "mean"))
    video_auc = roc_auc_score(by_vid["label_true"], by_vid["prob_fake"])

    df.drop(columns=["video_id"]).to_csv("video_val_probs.csv", index=False)

    out_dir = "./video_model"
    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir)
    shutil.make_archive("video_model", "zip", ".", out_dir)

    if drive_ok:
        shutil.copy("video_model.zip", f"{DRIVE_DIR}/video_model.zip")
        shutil.copy("video_val_probs.csv", f"{DRIVE_DIR}/video_val_probs.csv")
        print(f"Artifacts copied to {DRIVE_DIR} (survives disconnect).")

    print("\n================ RESULTS ================")
    print(f"crop-level  AUC={crop_auc:.4f} acc={crop_acc:.4f}  "
          f"(baseline head-only: {BASELINE_AUC})")
    print(f"video-level AUC={video_auc:.4f}  ({len(by_vid)} val videos)")
    verdict = "TARGET MET" if crop_auc >= TARGET_AUC else "below target"
    print(f"target >= {TARGET_AUC}: {verdict}")
    print("=========================================")
    print("Download BOTH files (also on Drive if mounted):")
    print("  video_model.zip  +  video_val_probs.csv")


if __name__ == "__main__":
    main()
