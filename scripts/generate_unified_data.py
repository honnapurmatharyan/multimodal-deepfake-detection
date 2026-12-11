import os
import sys
import time
import json
import random
import csv
import subprocess
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers import AutoTokenizer, AutoModel, pipeline
import torchaudio

ROOT = Path(__file__).resolve().parent.parent

from core.preprocessor import extract_audio, extract_frames
from core.orchestrator import VideoScorer, AudioScorer, TextScorer
import yaml

def load_config():
    config_path = ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=200, help="Number of videos to sample")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load video index
    index_path = ROOT / "data" / "video_index.csv"
    if not index_path.exists():
        print("Could not find video_index.csv")
        return

    records = []
    with open(index_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)

    print(f"Total videos in index: {len(records)}")
    
    # Stratified Sampling setup
    fake_records = [r for r in records if r["label"].lower() == "fake"]
    real_records = [r for r in records if r["label"].lower() == "real"]
    
    half_samples = args.num_samples // 2
    random.seed(42)  # reproducible subset
    chosen = random.sample(fake_records, min(half_samples, len(fake_records))) + \
             random.sample(real_records, min(half_samples, len(real_records)))

    print(f"Evaluating on {len(chosen)} Unified Samples")

    print("\n--- Initializing Modality Models ---")
    config = load_config()
    video_scorer = VideoScorer(device, config.get("video", {}))
    audio_scorer = AudioScorer(device, config.get("audio", {}))
    text_scorer = TextScorer(device, config.get("text", {}))

    outputs_dir = ROOT / "outputs"
    os.makedirs(outputs_dir, exist_ok=True)
    out_csv = outputs_dir / "unified_val_probs.csv"

    # Temp dir for extracted audio
    temp_dir = ROOT / "temp_audio"
    os.makedirs(temp_dir, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "label_true", "p_video", "p_audio", "p_text"])

        progress = tqdm(chosen, desc="Processing videos")
        for row in progress:
            v_id = row["video_id"]
            video_path = str(row["video_path"])
            label_true = 1 if row["label"].lower() == "fake" else 0
            
            # Resolve relative paths from ROOT
            full_video_path = ROOT / video_path
            if not full_video_path.exists():
                continue
            video_path = str(full_video_path)
            
            # --- VIDEO MODALITY ---
            frames = extract_frames(video_path)
            p_video = video_scorer.score(frames)

            # --- AUDIO/TEXT MODALITY ---
            audio_path = str(temp_dir / f"{v_id}.wav")
            extracted = extract_audio(video_path, audio_path)
            
            p_audio = float('nan')
            p_text  = float('nan')
            if extracted:
                p_audio = audio_scorer.score(audio_path)
                p_text  = text_scorer.score(audio_path)
                os.remove(audio_path) # Cleanup

            writer.writerow([v_id, label_true, p_video, p_audio, p_text])
            f.flush()

    print(f"\n[SUCCESS] Synthesized Unified Multi-Modal Validation set saved to {out_csv}")

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
