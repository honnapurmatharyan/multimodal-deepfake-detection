# colab_evaluate_video.py
# Usage on Colab: 
# !unzip frames.zip -d frames
# !unzip video_model.zip -d video_model
# !pip install transformers torch torchvision pillow pandas tqdm scikit-learn
# !python colab_evaluate_video.py

import os
import torch
import glob
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import json
import csv

class FrameDataset(Dataset):
    def __init__(self, frame_paths, processor):
        self.frame_paths = frame_paths
        self.processor = processor
        
    def __len__(self):
        return len(self.frame_paths)
        
    def __getitem__(self, idx):
        path = self.frame_paths[idx]
        try:
            img = Image.open(path).convert("RGB")
            inputs = self.processor(images=img, return_tensors="pt")
            
            # Ground truth from path structure: frames/fake/... or frames/real/...
            # Let 1 = fake, 0 = real
            label = 1 if "fake" in path.lower() else 0
            
            # squeeze the tensor so DataLoader can batch it
            pixel_values = inputs["pixel_values"].squeeze(0)
            return pixel_values, label, path
        except Exception as e:
            # return None if failed
            return torch.zeros((3, 224, 224)), -1, path

def main():
    # Load from local directory instead of Hugging Face!
    model_dir = "video_model/video_model" if os.path.exists("video_model/video_model") else "video_model"
    
    if not os.path.exists("frames"):
        print("Please extract frames.zip to a folder named 'frames' first.")
        return
        
    if not os.path.exists(model_dir):
        print(f"Directory '{model_dir}' not found. Please extract video_model.zip!")
        return
        
    print(f"Loading custom fine-tuned model from {model_dir}...")
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    model.eval()
    
    # Determine which index is 'fake'
    id2label = model.config.id2label
    fake_idx = 0 # As per config.json
    for k, v in id2label.items():
        if "fake" in v.lower():
            fake_idx = int(k)
            break
            
    print(f"Model maps Fake to class index: {fake_idx}")
    
    # Gather files
    all_files = glob.glob("frames/**/*.jpg", recursive=True) + glob.glob("frames/**/*.png", recursive=True)
    if not all_files:
        print("No image files found in the 'frames' directory.")
        return
        
    print(f"Found {len(all_files)} total frames for evaluation.")
    
    dataset = FrameDataset(all_files, processor)
    # Using small num_workers and batch size for safety, adjust for colab
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    true_labels = []
    preds = []
    file_names = []
    
    with torch.no_grad():
        for pixel_values, labels, paths in tqdm(dataloader, desc="Evaluating"):
            # filter out broken images
            valid_idx = labels != -1
            if not valid_idx.any():
                continue
                
            pixel_values = pixel_values[valid_idx].to(device)
            labels = labels[valid_idx]
            
            outputs = model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=1)
            
            # extract probability of fake class
            fake_probs = probs[:, fake_idx].cpu().numpy()
            
            preds.extend(fake_probs)
            true_labels.extend(labels.numpy())
            
            for i in range(len(paths)):
                if valid_idx[i]:
                    file_names.append(paths[i])
                    
    auc = roc_auc_score(true_labels, preds)
    pred_labels = [1 if p > 0.5 else 0 for p in preds]
    acc = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels)
    
    print(f"\n--- Video Metrics ---")
    print(f"AUC: {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Save CSV
    with open("video_val_probs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label_true", "prob_fake"])
        for path, true_label, p in zip(file_names, true_labels, preds):
            writer.writerow([os.path.basename(path), true_label, p])
            
    print("Saved output to 'video_val_probs.csv'. Please download it and place it in the 'outputs' directory locally.")

if __name__ == "__main__":
    main()
