"""Spot-check the video ViT + fusion on a sample of real and fake FF++ videos.

Loads models once, scores N videos per class, prints per-video scores and a
summary. FF++ videos have no audio track, so audio/text are NaN — this checks
exactly the degraded path the fusion must handle (video-only input).

Usage: python scripts/spot_check_videos.py [n_per_class]
"""

import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from core.orchestrator import VideoScorer
from core.preprocessor import extract_frames


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    random.seed(42)

    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = VideoScorer(device, config.get("video", {}))
    with open(ROOT / config["fusion"]["model_path"], "rb") as f:
        fusion = pickle.load(f)
    threshold = config["fusion"].get("threshold", 0.5)
    num_frames = config.get("video", {}).get("num_frames", 5)

    reals = sorted((ROOT / "vids/original_sequences").rglob("*.mp4"))
    fakes = sorted((ROOT / "vids/manipulated_sequences").rglob("*.mp4"))
    sample = [(p, "real") for p in random.sample(reals, min(n, len(reals)))] + \
             [(p, "fake") for p in random.sample(fakes, min(n, len(fakes)))]

    results = []
    for path, label in sample:
        frames = extract_frames(str(path), num_frames=num_frames)
        p_video = scorer.score(frames)
        X = np.array([[p_video, np.nan, np.nan]])
        conf_fake = float(fusion.predict_proba(X)[0, 1])
        verdict = "fake" if conf_fake >= threshold else "real"
        ok = "OK " if verdict == label else "MISS"
        results.append((label, verdict, ok))
        print(f"{ok} true={label:4s} verdict={verdict:4s} "
              f"p_video={p_video:.3f} fused={conf_fake:.3f} {path.name}")

    for cls in ("real", "fake"):
        rows = [r for r in results if r[0] == cls]
        correct = sum(1 for r in rows if r[2] == "OK ")
        print(f"SUMMARY {cls}: {correct}/{len(rows)} correct (video-only path, audio/text=NaN)")


if __name__ == "__main__":
    main()
