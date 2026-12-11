"""Streamlit interface for multimodal video deepfake analysis."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st

from core.orchestrator import run_analysis

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_MB = 200

st.set_page_config(page_title="Deepfake Check", page_icon="🔎", layout="centered")
st.title("🔎 Deepfake Check")
st.write("Review a video using visual, audio, and transcript signals.")
st.info(
    "This research prototype provides estimates, not proof. Its model scores can be "
    "wrong on new generators, languages, compression, or unfamiliar content."
)
st.caption(
    "For a hosted deployment, uploaded videos are processed on the hosting provider's server. "
    "Avoid uploading sensitive media unless you trust that provider."
)

uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"])
if uploaded:
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Please use a video smaller than {MAX_UPLOAD_MB} MB.")
        st.stop()
    st.video(uploaded)

    if st.button("Analyze video", type="primary", use_container_width=True):
        temp_path = None
        try:
            (ROOT / "temp_audio").mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=ROOT / "temp_audio", suffix=Path(uploaded.name).suffix, delete=False
            ) as handle:
                handle.write(uploaded.getvalue())
                temp_path = Path(handle.name)

            with st.spinner("Loading models and analyzing the video. The first run may take a few minutes…"):
                required_weights = [
                    ROOT / "models" / "video_model_colab_ft" / "model.safetensors",
                    ROOT / "models" / "video_model_colab_ft" / "config.json",
                    ROOT / "models" / "video_model_colab_ft" / "preprocessor_config.json",
                    ROOT / "models" / "fusion_model.pkl",
                    ROOT / "outputs" / "clf_ep6_torchscript.pt",
                    ROOT / "outputs" / "text_model" / "head_best.pt",
                ]
                if not all(path.exists() for path in required_weights):
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "download_weights.py")],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode:
                        raise RuntimeError(result.stderr or result.stdout or "Could not download model weights")
                report = run_analysis(str(temp_path), str(ROOT / "config.yaml"))

            st.subheader("Analysis")
            verdict = report.get("fused_verdict", "unknown")
            if verdict == "fake":
                st.error("The combined model score indicates possible manipulation.")
            elif verdict == "real":
                st.success("The combined model score indicates lower evidence of manipulation.")
            else:
                st.warning("The system could not combine enough model signals for a verdict.")

            left, mid, right = st.columns(3)
            for column, label, key in [
                (left, "Visual fake score", "video_score"),
                (mid, "Audio fake score", "audio_score"),
                (right, "Transcript score", "text_score"),
            ]:
                value = report.get(key)
                column.metric(label, f"{value:.1%}" if isinstance(value, (float, int)) and math.isfinite(value) else "Unavailable")

            confidence = report.get("confidence")
            if isinstance(confidence, (float, int)) and math.isfinite(confidence):
                st.caption(f"Fused fake score: {confidence:.1%} (model score, not a calibrated probability)")
            clean_report = {
                key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                for key, value in report.items()
            }
            st.download_button(
                "Download JSON report",
                data=json.dumps(clean_report, indent=2),
                file_name="deepfake_report.json",
                mime="application/json",
            )
            with st.expander("How to read these signals"):
                st.write(
                    "Each score is a model estimate for its modality. The transcript signal "
                    "scores claim content; it does not directly prove that a voice is synthetic. "
                    "Missing audio or faces can make a modality unavailable."
                )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.caption("Check the setup guide, model weights, and FFmpeg installation, then try again.")
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
else:
    st.caption("Supported formats: MP4, MOV, AVI, MKV. Maximum upload: 200 MB.")
