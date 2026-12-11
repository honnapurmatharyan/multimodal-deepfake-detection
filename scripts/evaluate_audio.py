import os
import argparse
import json
import csv
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

class EmbDataset(Dataset):
    def __init__(self, files):
        self.files = files
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        return d["emb"].astype("float32"), int(d["label"].item()), self.files[idx]

def collate(batch):
    embs, labels, fnames = zip(*batch)
    return torch.tensor(np.stack(embs)), torch.tensor(labels, dtype=torch.long), list(fnames)

class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.net(x)

def main():
    emb_dir = os.path.join("data", "embeddings")
    model_path = os.path.join("outputs", "clf_ep6.pt")
    
    if not os.path.exists(emb_dir) or not os.path.exists(model_path):
        print(f"Directory {emb_dir} or {model_path} not found.")
        return

    # Use the exact same process and random seed to recreate the validation dataset
    files = [os.path.join(emb_dir, f) for f in os.listdir(emb_dir) if f.endswith(".npz")]
    files.sort()  # Make sure standard sorting is applied before deterministic split
    if not files:
        print("No .npz files found in audio embeddings directory.")
        return

    train_f, val_f = train_test_split(files, test_size=0.2, random_state=42)
    val_ds = EmbDataset(val_f)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate)

    in_dim = np.load(train_f[0])["emb"].shape[0]
    model = MLP(in_dim)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    preds = []
    true = []
    video_names = []

    with torch.no_grad():
        for embs, labels, fnames in val_dl:
            # Get probability of class 1 (Fake)
            p = torch.softmax(model(embs), dim=1)[:, 1].cpu().numpy()
            preds.extend(p)
            true.extend(labels.numpy())
            video_names.extend(fnames)
            
    auc = roc_auc_score(true, preds)
    pred_labels = np.array(preds) > 0.5
    acc = accuracy_score(true, pred_labels)
    f1 = f1_score(true, pred_labels)
    
    print(f"Audio Eval: AUC={auc:.4f}, Accuracy={acc:.4f}, F1-Score={f1:.4f}")
    
    os.makedirs("metrics", exist_ok=True)
    with open(os.path.join("metrics", "audio_metrics.json"), "w") as f:
        json.dump({"AUC": auc, "Accuracy": acc, "F1": f1}, f, indent=4)
        
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "audio_val_probs.csv"), "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label_true", "prob_fake"])
        for fname, label, p in zip(video_names, true, preds):
            writer.writerow([os.path.basename(fname), label, p])
            
    print("Saved audio metrics to metrics/audio_metrics.json and outputs/audio_val_probs.csv")

if __name__ == "__main__":
    main()
