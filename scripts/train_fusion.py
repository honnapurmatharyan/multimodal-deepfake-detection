import os
import argparse
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report

def main():
    parser = argparse.ArgumentParser(description="Train Late Fusion Meta-Classifier")
    parser.add_argument("--data", type=str, default="outputs/unified_val_probs.csv", help="Path to unified probabilities CSV")
    parser.add_argument("--out_model", type=str, default="models/fusion_model.pkl", help="Output path for the trained model")
    parser.add_argument("--out_plot", type=str, default="outputs/fusion_roc.png", help="Output path for ROC plot")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Error: {args.data} not found. You must run generate_unified_data.py first to create the unified multi-modal validation set.")
        return

    print(f"Loading unified validation data from {args.data}")
    df = pd.read_csv(args.data)
    
    # Check for missing columns
    required_cols = ['label_true', 'p_video', 'p_audio', 'p_text']
    for col in required_cols:
        if col not in df.columns:
            print(f"Error: Missing required column '{col}' in data.")
            return

    # Drop rows where ALL modalities are strictly NaN (shouldn't happen, but good safeguard)
    df = df.dropna(subset=['p_video', 'p_audio', 'p_text'], how='all')

    print(f"Dataset Size: {len(df)} samples")
    print("Modality availability:")
    print(f"  Video present: {df['p_video'].notna().sum()} / {len(df)}")
    print(f"  Audio present: {df['p_audio'].notna().sum()} / {len(df)}")
    print(f"  Text present:  {df['p_text'].notna().sum()} / {len(df)}")

    X = df[['p_video', 'p_audio', 'p_text']].astype(float)
    y = df['label_true'].astype(int)

    # 80/20 train-test split for the meta-classifier
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\n--- Training HistGradientBoostingClassifier ---")
    # HistGradientBoosting natively handles NaN values via decision trees without requiring imputation
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42, l2_regularization=0.1)
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test  Accuracy: {test_acc:.4f}")

    # Generate probabilities for ROC comparison (Handling NaNs using fillna(0.5) just for baseline metric charting)
    baseline_video = X_test['p_video'].fillna(0.5)
    baseline_audio = X_test['p_audio'].fillna(0.5)
    baseline_text  = X_test['p_text'].fillna(0.5)
    
    y_pred_probs = model.predict_proba(X_test)[:, 1]

    # Calculate AUCs
    try:
        auc_video = roc_auc_score(y_test, baseline_video)
        auc_audio = roc_auc_score(y_test, baseline_audio)
        auc_text  = roc_auc_score(y_test, baseline_text)
        auc_fusion= roc_auc_score(y_test, y_pred_probs)
        
        print(f"\n--- AUC Comparisons ---")
        print(f"Video Only: {auc_video:.4f}")
        print(f"Audio Only: {auc_audio:.4f}")
        print(f"Text  Only: {auc_text:.4f}")
        print(f"Fusion:     {auc_fusion:.4f}")
        
        # Plot ROC curves
        fpr_v, tpr_v, _ = roc_curve(y_test, baseline_video)
        fpr_a, tpr_a, _ = roc_curve(y_test, baseline_audio)
        fpr_t, tpr_t, _ = roc_curve(y_test, baseline_text)
        fpr_f, tpr_f, _ = roc_curve(y_test, y_pred_probs)
        
        plt.figure(figsize=(8,6))
        plt.plot(fpr_v, tpr_v, label=f'Video (AUC = {auc_video:.3f})', linestyle='--', alpha=0.7)
        plt.plot(fpr_a, tpr_a, label=f'Audio (AUC = {auc_audio:.3f})', linestyle=':', alpha=0.7)
        plt.plot(fpr_t, tpr_t, label=f'Text  (AUC = {auc_text:.3f})', linestyle='-.', alpha=0.7)
        plt.plot(fpr_f, tpr_f, label=f'Fusion (AUC = {auc_fusion:.3f})', linewidth=2, color='red')
        plt.plot([0,1], [0,1], color='gray', linestyle='--')
        plt.title('Multi-Modal Fusion ROC Curve Comparison')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(args.out_plot), exist_ok=True)
        plt.savefig(args.out_plot, dpi=300)
        print(f"\nROC curve saved to: {args.out_plot}")

        os.makedirs("metrics", exist_ok=True)
        with open("metrics/fusion_metrics.json", "w") as f:
            json.dump({
                "AUC": auc_fusion,
                "Accuracy": test_acc,
                "AUC_video_only_baseline": auc_video,
                "AUC_audio_only_baseline": auc_audio,
                "AUC_text_only_baseline": auc_text,
                "train_data": args.data,
                "n_test": int(len(y_test)),
            }, f, indent=4)
        print("Metrics saved to: metrics/fusion_metrics.json")
    except Exception as e:
        print(f"Could not calculate ROC: {e}")

    # Save model
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    with open(args.out_model, 'wb') as f:
        pickle.dump(model, f)
    print(f"Fusion meta-classifier saved to: {args.out_model}")

if __name__ == "__main__":
    main()
