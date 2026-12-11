"""Build a simulated joint training set for the fusion meta-classifier.

No dataset in this project has all three modalities for the same sample
(FF++ videos have no audio track, audio/text corpora have no video), so a
joint table can't be measured directly. Instead, for each synthetic example
with label y we draw each modality's probability from that modality's
empirical validation distribution for class y:

  video: mean of 5 draws from video_val_probs (matches 5-frame mean at inference)
  audio: 1 draw from audio_val_probs
  text:  1 draw from text_val_probs

Missing-modality patterns mirror inference reality:
  - p=0.30 the video has no audio track  -> audio AND text NaN
  - p=0.15 speech unintelligible         -> text NaN
  - p=0.05 no face / unreadable video    -> video NaN

Assumes modalities are independent given the label — stated limitation.

Usage: python scripts/generate_fusion_training_data.py
       then: python scripts/train_fusion.py --data outputs/fusion_train_simulated.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
N_SAMPLES = 20000
SEED = 42


def main():
    rng = np.random.default_rng(SEED)

    pools = {}
    for mod in ("video", "audio", "text"):
        df = pd.read_csv(ROOT / f"outputs/{mod}_val_probs.csv")
        pools[mod] = {
            y: df.loc[df.label_true == y, "prob_fake"].to_numpy() for y in (0, 1)
        }
        print(f"{mod}: {len(df)} rows (real={len(pools[mod][0])}, fake={len(pools[mod][1])})")

    rows = []
    for _ in range(N_SAMPLES):
        y = int(rng.integers(0, 2))
        p_video = float(rng.choice(pools["video"][y], size=5).mean())
        p_audio = float(rng.choice(pools["audio"][y]))
        p_text = float(rng.choice(pools["text"][y]))

        if rng.random() < 0.30:          # no audio track
            p_audio = np.nan
            p_text = np.nan
        elif rng.random() < 0.15:        # audio present, transcript unusable
            p_text = np.nan
        if rng.random() < 0.05:          # video unreadable / no face
            p_video = np.nan
            if np.isnan(p_audio):        # never emit an all-NaN row
                continue

        rows.append((y, p_video, p_audio, p_text))

    out = pd.DataFrame(rows, columns=["label_true", "p_video", "p_audio", "p_text"])
    out_path = ROOT / "outputs/fusion_train_simulated.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows -> {out_path}")
    print("Label balance:", out.label_true.value_counts().to_dict())
    print("NaN rates:", out[["p_video", "p_audio", "p_text"]].isna().mean().round(3).to_dict())


if __name__ == "__main__":
    main()
