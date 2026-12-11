# scripts/train_audio_clf_from_cache.py
import os, argparse, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

class EmbDataset(Dataset):
    def __init__(self, files): self.files = files
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        return d["emb"].astype("float32"), int(d["label"].item())

def collate(batch):
    embs, labels = zip(*batch)
    return torch.tensor(np.stack(embs)), torch.tensor(labels, dtype=torch.long)

class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 2)
        )
    def forward(self, x): return self.net(x)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    files = [os.path.join(args.emb_dir, f) for f in os.listdir(args.emb_dir) if f.endswith(".npz")]
    assert files, "No .npz files found."
    os.makedirs(args.out_dir, exist_ok=True)

    train_f, val_f = train_test_split(files, test_size=0.2, random_state=42)
    train_ds, val_ds = EmbDataset(train_f), EmbDataset(val_f)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate)

    in_dim = np.load(train_f[0])["emb"].shape[0]
    model = MLP(in_dim).to("cuda" if torch.cuda.is_available() else "cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    device = next(model.parameters()).device

    for ep in range(1, args.epochs + 1):
        model.train()
        for embs, labels in tqdm(train_dl, desc=f"Epoch {ep} train"):
            embs, labels = embs.to(device), labels.to(device)
            opt.zero_grad()
            loss = loss_fn(model(embs), labels)
            loss.backward(); opt.step()
        model.eval(); preds, true = [], []
        with torch.no_grad():
            for embs, labels in val_dl:
                embs = embs.to(device)
                p = torch.softmax(model(embs), dim=1)[:, 1].cpu().numpy()
                preds.extend(p); true.extend(labels.numpy())
        auc = roc_auc_score(true, preds)
        print(f"Epoch {ep} AUC={auc:.4f}")
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"clf_ep{ep}.pt"))
    print("Training complete, models saved in", args.out_dir)

if __name__ == "__main__":
    main()
