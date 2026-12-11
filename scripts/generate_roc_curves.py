import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

def load_probs(filepath):
    true_labels = []
    fake_probs = []
    
    if not os.path.exists(filepath):
        return None, None
        
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            true_labels.append(int(row["label_true"]))
            fake_probs.append(float(row["prob_fake"]))
            
    return np.array(true_labels), np.array(fake_probs)

def main():
    plt.figure(figsize=(10, 8))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label="Random Guess (AUC = 0.5000)")

    # Dictionary of all models and their associated CSVs generated in Stage 1
    models = {
        "Audio (WavLM + MLP)": os.path.join("outputs", "audio_val_probs.csv"),
        "Text (DistilBERT)": os.path.join("outputs", "text_val_probs.csv"),
        "Video (Siglip ViT)": os.path.join("outputs", "video_val_probs.csv") # May not exist yet until Colab completes
    }
    
    colors = {
        "Audio (WavLM + MLP)": "darkorange",
        "Text (DistilBERT)": "green",
        "Video (Siglip ViT)": "royalblue"
    }

    print("Generating ROC curves...")
    
    for model_name, filepath in models.items():
        y_true, y_prob = load_probs(filepath)
        if y_true is None:
            print(f"[{model_name}] Skip: File {filepath} not found.")
            continue
            
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=colors[model_name], lw=2, 
                 label=f'{model_name} (AUC = {roc_auc:.4f})')
        print(f"[{model_name}] Plotted ROC curve with AUC = {roc_auc:.4f}")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) - Deepfake Detection', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)

    os.makedirs("metrics", exist_ok=True)
    out_path = os.path.join("metrics", "roc_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved ROC chart to {out_path}")

if __name__ == "__main__":
    main()
