# scripts/cache_wavlm_embeddings.py
import os, argparse, soundfile as sf, numpy as np, torch
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMModel
import librosa

def load_labels(csv_path):
    pairs = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            path, label = line.strip().split(",", 1)
            pairs.append((path.strip(), int(label.strip())))
    return pairs

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--max_sec", type=float, default=6.0)
    parser.add_argument("--model_name", default="microsoft/wavlm-base-plus")
    args = parser.parse_args()

    pairs = load_labels(args.labels)
    ensure_dir(args.out_dir)

    print("Loading model:", args.model_name)
    feat = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    model = WavLMModel.from_pretrained(args.model_name)
    model.eval()

    max_samples = int(args.max_sec * args.sr)
    for path, label in tqdm(pairs, desc="files"):
        try:
            wav, sr = sf.read(path)
        except Exception as e:
            print(f"skip {path}: {e}")
            continue
        if wav.ndim > 1: wav = wav.mean(axis=1)
        if sr != args.sr:
            wav = librosa.resample(wav.astype("float32"), orig_sr=sr, target_sr=args.sr)
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        else:
            wav = np.pad(wav, (0, max_samples - len(wav)))
        inputs = feat(wav.tolist(), sampling_rate=args.sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(inputs["input_values"]).last_hidden_state
        emb = out.mean(dim=1).squeeze(0).cpu().numpy()
        name = os.path.basename(path).replace(".", "_")
        save_path = os.path.join(args.out_dir, f"{name}.npz")
        np.savez_compressed(save_path, emb=emb, label=label, src=path)
    print("Done, embeddings saved to", args.out_dir)

if __name__ == "__main__":
    main()
