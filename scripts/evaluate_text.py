import os
import json
import csv
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

def main():
    probs_file = os.path.join("outputs", "text_model", "probs_test.csv")
    
    if not os.path.exists(probs_file):
        print(f"Probabilities file not found: {probs_file}")
        return

    true_labels = []
    fake_probs = []

    with open(probs_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # text model label_id: 0 (Fake), 1 (Harmful), 2 (Satire)
            # Binary classification mapping: Fake = 1, Not Fake = 0
            # Wait, binary metrics usually use 1 for positive class. 
            # Our "positive" class is Fake. So we flag true_label if label_id == '0'.
            # The probability of that positive class is 'p_0'.
            is_fake = 1 if row["label_id"] == "0" else 0
            p_fake = float(row["p_0"])
            
            true_labels.append(is_fake)
            fake_probs.append(p_fake)
            
    true_labels = np.array(true_labels)
    fake_probs = np.array(fake_probs)
    
    if len(true_labels) == 0:
        print("No validation text found in valid CSV format.")
        return
        
    auc = roc_auc_score(true_labels, fake_probs)
    pred_labels = fake_probs > 0.5
    acc = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels)
    
    print(f"Text Eval (Fake vs Rest): AUC={auc:.4f}, Accuracy={acc:.4f}, F1-Score={f1:.4f}")
    
    os.makedirs("metrics", exist_ok=True)
    with open(os.path.join("metrics", "text_metrics.json"), "w") as f:
        json.dump({"AUC": auc, "Accuracy": acc, "F1": f1}, f, indent=4)

    # Note: text already has a prob file, we don't need to re-dump probs.
    # However we could dump it into outputs/text_val_probs.csv for unified format in roc script.
    with open(os.path.join("outputs", "text_val_probs.csv"), "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label_true", "prob_fake"])
        with open(probs_file, "r") as pf:
            reader = csv.DictReader(pf)
            for row in reader:
                is_fake = 1 if row["label_id"] == "0" else 0
                writer.writerow([row["uuid"], is_fake, row["p_0"]])
                
    print("Saved text metrics to metrics/text_metrics.json and outputs/text_val_probs.csv")

if __name__ == "__main__":
    main()
