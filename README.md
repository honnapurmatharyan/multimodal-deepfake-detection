# 🔎 Multi-Modal Deepfake Detection

**A research prototype that compares video, audio, and transcript signals to flag possible media manipulation.**

> **Research use only.** Scores are model estimates, not proof of authenticity or manipulation. Review the limitations before relying on a result.

This repository contains a Streamlit app, a command-line interface, pretrained model download scripts, and a Docker setup. GitHub stores the source and runs lightweight checks; the live Python app needs a Python or Docker host. [GitHub Pages cannot run Python servers](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site).

## What it analyzes

| Signal | What the model checks |
|---|---|
| **Video** | Five sampled frames are face-cropped with MTCNN and scored by a fine-tuned SigLIP model. |
| **Audio** | WavLM embeddings are scored for synthetic-speech cues. |
| **Transcript** | Whisper transcribes speech; a DistilBERT head scores claim content. This is an indirect signal, not a voice-authenticity test. |
| **Combined** | A HistGradientBoosting classifier combines available modality scores and returns a verdict with a fake score. |

```mermaid
flowchart LR
    V[Video] --> VF[Sample frames and score faces]
    A[Audio] --> AF[WavLM speech score]
    A --> T[Whisper transcript]
    T --> TF[DistilBERT claim score]
    VF --> F[Gradient-boosting fusion]
    AF --> F
    TF --> F
    F --> R[Verdict and evidence report]
```

The fusion stage is score-level model fusion, **not a cross-modal attention network**. If a signal is missing or cannot be analyzed, the detector attempts to use the remaining signals.

## Quick start

### Windows

Install [Python 3.11](https://www.python.org/downloads/) and FFmpeg first. Then run these commands in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps facenet-pytorch
python download_weights.py
streamlit run app.py
```

### Linux or macOS

Install Python 3.11 and FFmpeg with your package manager, then:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps facenet-pytorch
python download_weights.py
streamlit run app.py
```

The first setup downloads about **375 MB of detector checkpoints**. The first analysis also downloads backbone models from Hugging Face and can take several minutes, especially on CPU. CUDA is used automatically when available. Use `ffmpeg -version` to confirm FFmpeg is on your `PATH`.

The app accepts MP4, MOV, AVI, or MKV files up to 200 MB. It displays per-signal scores and lets you download a JSON report.

### Command-line analysis

```bash
python detect.py --input path/to/video.mp4 --output report.json
```

Options: `--input` (required), `--output` (defaults to `report.json`), and `--config` (defaults to `config.yaml`).

## Example report

Values below are illustrative. `null` means that a signal was unavailable.

```json
{
  "video_score": 0.72,
  "audio_score": 0.18,
  "text_score": null,
  "fused_verdict": "fake",
  "confidence": 0.67
}
```

`confidence` is the fusion model's fake score; it is **not calibrated confidence**. The transcript score describes claim-content classification and should not be read as an audio deepfake probability.

## Evaluation results

Reported metrics from the upstream project’s evaluation:

| Modality | Dataset | AUC | Accuracy |
|---|---|---:|---:|
| Video | FaceForensics++ (c23) | 0.861 per frame / 0.939 per video | 0.752 |
| Audio | WaveFake + JSUT | 0.999 | 0.992 |
| Transcript | FibVID claims | 0.909 | 0.969 |
| Fusion | Simulated joint data | 0.998 | 0.978 |

These are dataset-specific benchmark results, not guarantees for arbitrary uploads. The fusion result used simulated joint data, and the source datasets have domain differences that can inflate some modality scores. Additional metric files are in [`metrics/`](metrics/).

## Deploy the app

### Streamlit Community Cloud

Connect the GitHub repository at [share.streamlit.io](https://share.streamlit.io/), select `app.py`, and choose Python 3.11 in the deployment settings. The included `requirements.txt`, `packages.txt`, and `.streamlit/config.toml` provide the app and FFmpeg setup. Model checkpoints download automatically on the first analysis.

Community Cloud does not install the optional `facenet-pytorch` package because its dependency pins conflict with this project's PyTorch version; the app falls back to full-frame scoring. For face cropping that more closely matches the training pipeline, use the Docker setup below.

### Docker host

The included `Dockerfile` installs Python, FFmpeg, project dependencies, and the face cropper. Build and run locally:

```bash
docker build -t multimodal-deepfake .
docker run --rm -p 8501:8501 multimodal-deepfake
```

The app listens on port **8501**. The container downloads checkpoint files and backbone models when needed. Do not commit model files to Git.

> Hosted deployments receive uploaded videos for analysis. Check the provider's terms before sending sensitive media. CPU plans may be slow or lack enough memory for full analysis.

## GitHub repository

This project is set up for GitHub with a `.gitignore` for model weights, checkpoints, virtual environments, and media files. The GitHub Actions workflow compiles the Python source and guards against committing large model or media files.

To push updates from a clone:

```bash
git add .
git commit -m "Describe your change"
git push
```

GitHub Pages only serves static sites; use Streamlit Community Cloud or a Docker host for the interactive detector.

## Known limitations

- **Audio domain bias:** the real speech data is Japanese while much of the synthetic speech data is English, so the audio model may learn language or dataset cues.
- **Simulated fusion data:** the combined classifier was trained on simulated modality combinations, not a fully paired dataset of real-world videos.
- **Video generalization:** performance can drop on generators, compression levels, and recording conditions not represented in training.
- **Transcript signal:** the text head classifies claim content; it does not determine whether a voice is cloned.
- **No attention mechanism:** this repository uses a gradient-boosting score fusion model, not a trained cross-modal attention model.

Use results as one investigative signal and verify important findings independently.

## Training and data

Scripts for model training and evaluation are in [`scripts/`](scripts/). The datasets are not included. FaceForensics++ requires a signed EULA; WaveFake and JSUT have their own usage terms.

## Attribution and licensing

The detector implementation is adapted from [AUA27/Multi-Model_Deepfake_Detection](https://github.com/aua27/Multi-Model_Deepfake_Detection). Its README describes the code as MIT licensed, but the repository currently has no separate license file. The downloaded checkpoints have separate terms documented in the [model card](https://huggingface.co/AUA27/deepfake-multimodal-weights). Review those terms before redistributing this project or its weights.
