import os
import glob
import pandas as pd
import torch
import csv
from datasets import Dataset, Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
from tqdm import tqdm

def main():
    if not os.path.exists("video_model"):
        print("Error: Trained 'video_model' not found. Ensure it was saved.")
        return
        
    print("Loading fine-tuned model...")
    processor = AutoImageProcessor.from_pretrained("video_model")
    model = AutoModelForImageClassification.from_pretrained("video_model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    id2label = model.config.id2label
    fake_idx = 0
    for k, v in id2label.items():
        if "fake" in v.lower():
            fake_idx = int(k)
            break

    print("Re-assembling test split...")
    all_files = glob.glob("frames/**/*.jpg", recursive=True) + glob.glob("frames/**/*.png", recursive=True)
    data = []
    for path in all_files:
        normalized_path = path.replace("\\", "/") 
        label = 0 if "fake" in normalized_path.lower() else 1
        data.append({"image": path, "label": label})
        
    df = pd.DataFrame(data)
    dataset = Dataset.from_pandas(df).cast_column("image", Image())
    # MUST use same seed 42 to get the exact same test set
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    test_ds = dataset["test"]
    
    def transforms(examples):
        images = examples["image"]
        if not isinstance(images, list): images = [images]
        inputs = processor([x.convert("RGB") for x in images], return_tensors="pt")
        inputs["labels"] = examples["label"]
        return inputs
        
    prepared_ds = test_ds.with_transform(transforms)

    true_labels = []
    fake_probs = []
    file_names = []
    
    print("Extracting CSV probabilities...")
    for i in tqdm(range(len(prepared_ds))):
        sample = prepared_ds[i]
        pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
        label = sample["labels"]
        path = test_ds[i]["image"]
        
        with torch.no_grad():
             outputs = model(pixel_values=pixel_values)
             probs = torch.softmax(outputs.logits, dim=1)
             
        p_fake = float(probs[0, fake_idx].cpu().item())
        ground_truth_for_csv = 1 if label == 0 else 0
        
        true_labels.append(ground_truth_for_csv)
        fake_probs.append(p_fake)
        file_names.append(path)
        
    with open("video_val_probs.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label_true", "prob_fake"])
        for path, true_label, p in zip(file_names, true_labels, fake_probs):
            if isinstance(path, dict) and "path" in path:
                filename = os.path.basename(path["path"])
            else:
                filename = os.path.basename(str(path))
            writer.writerow([filename, true_label, p])
            
    print("✅ Probability extraction complete. Please download 'video_val_probs.csv'!")

if __name__ == "__main__":
    main()
