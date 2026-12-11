# scripts/train_multiclass.py
"""
Train multi-class text classifier and save embeddings for fusion.
- Uses distilbert-base-uncased by default
- Freezes backbone by default (fast on CPU). Use --unfreeze to fine-tune.
- Saves: model checkpoints, test_predictions.csv, embeddings (npy) and uuids (txt)
"""
import os, argparse, json, numpy as np, pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}

def mean_pooling(last_hidden_state, attention_mask):
    # last_hidden_state: (batch, seq_len, hidden)
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = torch.sum(masked, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/text")
    p.add_argument("--model-name", default="distilbert-base-uncased")
    p.add_argument("--output-dir", default="outputs/text_model/multiclass")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--unfreeze", action="store_true", help="Unfreeze backbone for full fine-tuning (slow on CPU)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data_files = {"train": os.path.join(args.data_dir, "train.csv"),
                  "validation": os.path.join(args.data_dir, "val.csv"),
                  "test": os.path.join(args.data_dir, "test.csv")}
    ds = load_dataset("csv", data_files=data_files)
    # find text column
    text_col = [c for c in ds['train'].column_names if c not in ('label','label_str','uuid')][0]

    # load mapping for label_str if exists
    mapping_path = os.path.join(args.data_dir, "label_mapping.json")
    label_map = None
    if os.path.exists(mapping_path):
        with open(mapping_path,'r',encoding='utf-8') as f:
            label_map = json.load(f)
    num_labels = len(set(ds['train']['label']))
    print("Num labels:", num_labels)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    def preprocess_fn(examples):
        return tokenizer(examples[text_col], truncation=True, padding=False, max_length=args.max_len)
    tokenized = ds.map(preprocess_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)

    if not args.unfreeze:
        for n,p_ in model.named_parameters():
            # keep classifier head trainable, freeze others
            if "classifier" not in n and "pre_classifier" not in n and "distilbert" in n:
                p_.requires_grad = False
        print("Backbone frozen for feature-extract mode.")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=3,
        seed=args.seed,
        fp16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    print("Training done. Evaluating on test set...")
    res = trainer.predict(tokenized["test"])
    metrics = compute_metrics(res)
    print("Test metrics:", metrics)

    # save test predictions with probs
    probs = torch.softmax(torch.tensor(res.predictions), dim=1).numpy()
    preds = probs.argmax(axis=1)
    df_test = pd.read_csv(data_files["test"])
    # map preds back to label_str if mapping exists
    inv_map = None
    try:
        if label_map:
            inv_map = {int(v):k for k,v in label_map.items()}
    except Exception:
        inv_map = None

    df_test["pred_label"] = preds
    df_test["prob_max"] = probs.max(axis=1)
    # add per-class probs columns
    for i in range(probs.shape[1]):
        df_test[f"prob_{i}"] = probs[:,i]
    if inv_map:
        df_test["pred_label_str"] = df_test["pred_label"].map(inv_map)
        df_test["label_str"] = df_test["label"].map(inv_map)
    out_preds = os.path.join(args.output_dir, "test_predictions.csv")
    df_test.to_csv(out_preds, index=False)
    print("Saved test predictions to", out_preds)

    # produce embeddings (mean pooling of last hidden states) for test set
    print("Producing embeddings for test set...")
    model.eval()
    test_tokenized = tokenized["test"]
    batch_size = args.batch_size
    all_emb = []
    all_uuids = []
    device = torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else "cpu")
    model.to(device)
    for i in range(0, len(test_tokenized), batch_size):
        batch = test_tokenized[i:i+batch_size]
        inputs = {k:torch.tensor(v).to(device) for k,v in batch.items() if k in ("input_ids","attention_mask")}
        with torch.no_grad():
            outputs = model.base_model(**inputs)  # base_model returns last_hidden_state
            last_hidden = outputs.last_hidden_state  # (B, L, H)
            emb = mean_pooling(last_hidden, inputs['attention_mask']).cpu().numpy()
            all_emb.append(emb)
        # get uuids
        # datasets returns original columns as batch['uuid']
        if 'uuid' in batch:
            all_uuids.extend(batch['uuid'])
        else:
            all_uuids.extend([f"idx_{i+j}" for j in range(len(emb))])
    if all_emb:
        all_emb = np.vstack(all_emb)
        emb_path = os.path.join(args.output_dir, "test_embeddings.npy")
        np.save(emb_path, all_emb)
        uuids_path = os.path.join(args.output_dir, "test_embeddings_uuids.txt")
        with open(uuids_path,'w',encoding='utf-8') as f:
            for u in all_uuids:
                f.write(str(u) + "\n")
        print("Saved embeddings to", emb_path, "and uuids to", uuids_path)
    print("All done.")

if __name__ == "__main__":
    main()
