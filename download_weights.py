"""Fetch trained model weights from Hugging Face Hub into the local layout
expected by config.yaml. Run once after cloning."""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

# Hub repo holding this project's trained weights.
HF_REPO_ID = "AUA27/deepfake-multimodal-weights"

ROOT = Path(__file__).resolve().parent

# (path inside HF repo, local destination relative to project root)
WEIGHTS = [
    ("video_model_colab_ft/model.safetensors", "models/video_model_colab_ft/model.safetensors"),
    ("video_model_colab_ft/config.json", "models/video_model_colab_ft/config.json"),
    ("video_model_colab_ft/preprocessor_config.json", "models/video_model_colab_ft/preprocessor_config.json"),
    ("fusion_model.pkl", "models/fusion_model.pkl"),
    ("clf_ep6_torchscript.pt", "outputs/clf_ep6_torchscript.pt"),
    ("text_model/head_best.pt", "outputs/text_model/head_best.pt"),
]


def main():
    if "CHANGE_ME" in HF_REPO_ID:
        sys.exit(
            "HF_REPO_ID is not set yet — edit download_weights.py with the "
            "Hugging Face repo that hosts the weights."
        )

    for remote, local in WEIGHTS:
        dest = ROOT / local
        if dest.exists():
            print(f"[skip] {local} already present")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[get ] {remote} -> {local}")
        cached = hf_hub_download(repo_id=HF_REPO_ID, filename=remote)
        dest.write_bytes(Path(cached).read_bytes())

    print("\nAll weights in place. Run: python detect.py --input test/fake.mp4")


if __name__ == "__main__":
    main()
