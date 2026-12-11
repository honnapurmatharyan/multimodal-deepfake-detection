# train_text_multiclass.py
"""
CPU-friendly feature-extract + small-head training for multiclass text.
Saves:
 - embeddings_{split}.npz  (uuids, embeddings)
 - probs_{split}.csv       (uuid,label,label_id,p_0,...,p_K)
 - head_best.pt            (if --train-head)
 - scaler_train.json       (mean/std for embeddings)
 - label_id_map.json copied to output dir
"""
import os
import json
import argparse
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# ---------- Dataset ----------
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.uuids = df['uuid'].astype(str).tolist()
        self.texts = df['text_input'].astype(str).tolist()
        self.labels = df['label_id'].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx],
                             truncation=True,
                             padding='max_length',
                             max_length=self.max_len,
                             return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'uuid': self.uuids[idx],
            'label_str': None
        }

def collate_fn(batch):
    input_ids = torch.stack([b['input_ids'] for b in batch])
    attention_mask = torch.stack([b['attention_mask'] for b in batch])
    labels = torch.stack([b['label'] for b in batch])
    uuids = [b['uuid'] for b in batch]
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels, 'uuids': uuids}

# ---------- Utilities ----------
def mean_pool(last_hidden, mask):
    mask = mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts

def extract_embeddings(model, dataloader, device):
    model.eval()
    all_emb = []
    all_uuids = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extract"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = out.last_hidden_state  # (B, L, D)
            emb = mean_pool(last_hidden, attention_mask)  # (B, D)
            all_emb.append(emb.cpu().numpy())
            all_uuids.extend(batch['uuids'])
    all_emb = np.vstack(all_emb)
    return all_uuids, all_emb

# ---------- Head ----------
class Head(nn.Module):
    def __init__(self, in_dim, num_labels, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels)
        )
    def forward(self, x):
        return self.net(x)

def train_head(emb_tr, y_tr, emb_val, y_val, device, num_labels,
               epochs=8, batch_size=64, lr=1e-3):
    tr_ds = torch.utils.data.TensorDataset(torch.tensor(emb_tr, dtype=torch.float32),
                                           torch.tensor(y_tr, dtype=torch.long))
    val_ds = torch.utils.data.TensorDataset(torch.tensor(emb_val, dtype=torch.float32),
                                            torch.tensor(y_val, dtype=torch.long))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = Head(emb_tr.shape[1], num_labels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_f1 = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device); yb = yb.to(device)
            logits = model(xb)
            loss = nn.CrossEntropyLoss()(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        # eval
        model.eval()
        preds = []
        trues = []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                trues.extend(yb.cpu().numpy().tolist())
        acc = accuracy_score(trues, preds)
        p,r,f1,_ = precision_recall_fscore_support(trues, preds, average='macro', zero_division=0)
        print(f"[Head] Epoch {ep+1}/{epochs} val f1={f1:.4f} acc={acc:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = model.state_dict()
    model.load_state_dict(best_state)
    return model

# ---------- Save helpers ----------
def save_probs_and_embeddings(uuids, embeddings, labels_str, labels_id, label_id_map,
                              head_model, out_dir, split_name, device):
    os.makedirs(out_dir, exist_ok=True)
    num_labels = len(label_id_map)
    # compute probs
    if head_model is not None:
        head_model.eval()
        with torch.no_grad():
            logits = head_model(torch.tensor(embeddings, dtype=torch.float32).to(device)).cpu().numpy()
            # stable softmax
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
    else:
        probs = np.ones((len(embeddings), num_labels), dtype=np.float32) / float(num_labels)
    # write csv
    cols = ['uuid','label','label_id'] + [f"p_{i}" for i in range(num_labels)]
    import csv
    csv_path = os.path.join(out_dir, f"probs_{split_name}.csv")
    with open(csv_path, "w", encoding="utf-8", newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for u, ls, lid, rowp in zip(uuids, labels_str, labels_id, probs):
            row = [u, ls, int(lid)] + rowp.tolist()
            w.writerow(row)
    npz_path = os.path.join(out_dir, f"embeddings_{split_name}.npz")
    np.savez_compressed(npz_path, uuids=np.array(uuids), embeddings=embeddings.astype(np.float32))
    print(f"Wrote {csv_path} and {npz_path}")

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/text_collapsed")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", default="outputs/text_model")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-head", action="store_true")
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cpu")  # force CPU for this script unless user changes

    print("Loading tokenizer & model:", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    transformer = AutoModel.from_pretrained(args.model_name).to(device)
    transformer.eval()

    # load data
    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"), encoding='utf-8', engine='c')
    val_df = pd.read_csv(os.path.join(args.data_dir, "val.csv"), encoding='utf-8', engine='c')
    test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"), encoding='utf-8', engine='c')

    # load label map if exists
    label_map_path = os.path.join(args.data_dir, "label_id_map.json")
    if os.path.exists(label_map_path):
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_id_map = json.load(f)
    else:
        labs = sorted(list(set(train_df['label'].tolist())))
        label_id_map = {lab:i for i,lab in enumerate(labs)}
    num_labels = len(label_id_map)
    print("Num labels:", num_labels, "Label map:", label_id_map)

    ds_train = TextDataset(train_df, tokenizer, max_len=args.max_len)
    ds_val = TextDataset(val_df, tokenizer, max_len=args.max_len)
    ds_test = TextDataset(test_df, tokenizer, max_len=args.max_len)
    dl_tr = DataLoader(ds_train, batch_size=args.batch_size, collate_fn=collate_fn)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, collate_fn=collate_fn)
    dl_te = DataLoader(ds_test, batch_size=args.batch_size, collate_fn=collate_fn)

    # extract embeddings
    uuids_tr, emb_tr = extract_embeddings(transformer, dl_tr, device)
    uuids_val, emb_val = extract_embeddings(transformer, dl_val, device)
    uuids_te, emb_te = extract_embeddings(transformer, dl_te, device)

    # standardize embeddings (fit on train)
    scaler = StandardScaler().fit(emb_tr)
    emb_tr_s = scaler.transform(emb_tr)
    emb_val_s = scaler.transform(emb_val)
    emb_te_s = scaler.transform(emb_te)
    # save scaler params
    scaler_path = os.path.join(args.output_dir, "scaler_train.json")
    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump({"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist()}, f)
    print("Saved scaler to", scaler_path)

    # prepare labels arrays
    y_tr = train_df['label_id'].astype(int).values
    y_val = val_df['label_id'].astype(int).values
    y_te = test_df['label_id'].astype(int).values

    head_model = None
    if args.train_head:
        print("Training head on top of embeddings...")
        head_model = train_head(emb_tr_s, y_tr, emb_val_s, y_val, device, num_labels,
                                epochs=args.head_epochs, batch_size=64, lr=args.head_lr)
        torch.save(head_model.state_dict(), os.path.join(args.output_dir, "head_best.pt"))
        print("Saved head_best.pt")

    # write outputs
    save_probs_and_embeddings(uuids_tr, emb_tr_s, train_df['label'].tolist(), y_tr, label_id_map, head_model, args.output_dir, "train", device)
    save_probs_and_embeddings(uuids_val, emb_val_s, val_df['label'].tolist(), y_val, label_id_map, head_model, args.output_dir, "val", device)
    save_probs_and_embeddings(uuids_te, emb_te_s, test_df['label'].tolist(), y_te, label_id_map, head_model, args.output_dir, "test", device)

    # copy label map
    with open(os.path.join(args.output_dir, "label_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_id_map, f, indent=2, ensure_ascii=False)

    print("Done. Outputs:", args.output_dir)

if __name__ == "__main__":
    main()
