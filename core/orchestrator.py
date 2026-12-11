import os
import tempfile
import yaml
from pathlib import Path
import json
import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers import AutoTokenizer, AutoModel, pipeline
import torchaudio
import pickle
import numpy as np

from .preprocessor import extract_audio, extract_frames

ROOT = Path(__file__).resolve().parent.parent
_SCORER_CACHE = {}

class VideoScorer:
    def __init__(self, device, config):
        self.device = device
        model_path = ROOT / config.get("model_path", "models/video_model")
        if not (model_path / "model.safetensors").exists():
            print("Video model not found, skipping video modality.")
            self.model = None
            return
            
        self.processor = AutoImageProcessor.from_pretrained(str(model_path))
        self.model = AutoModelForImageClassification.from_pretrained(str(model_path)).to(device)
        self.model.eval()

        with open(model_path / "config.json") as f:
            cfg = json.load(f)
        id2label = cfg.get("id2label", {})
        self.fake_idx = 0
        for k, v in id2label.items():
            if "fake" in v.lower():
                self.fake_idx = int(k)
                break

    def score(self, frames) -> float:
        if self.model is None or not frames:
            return float('nan')
        try:
            inputs = self.processor(images=frames, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            p_fake = float(probs[:, self.fake_idx].mean().cpu().item())
            return p_fake
        except Exception as e:
            print(f"Video scoring failed: {e}")
            return float('nan')

class AudioScorer:
    def __init__(self, device, config):
        self.device = device
        try:
            from transformers import AutoFeatureExtractor, WavLMModel
            wavlm_model = config.get("wavlm_model", "microsoft/wavlm-base-plus")
            self.processor = AutoFeatureExtractor.from_pretrained(wavlm_model)
            self.wavlm = WavLMModel.from_pretrained(wavlm_model).to(device)
            self.wavlm.eval()
        except Exception as e:
            print(f"WavLM not found/failed: {e}")
            self.wavlm = None
            
        ts_model_path = ROOT / config.get("mlp_checkpoint", "outputs/clf_ep6_torchscript.pt")
        if not ts_model_path.exists():
            print("Audio MLP model not found")
            self.mlp = None
            return
        
        self.mlp = torch.jit.load(str(ts_model_path), map_location=self.device)
        self.mlp.eval()

    def score(self, audio_path: str) -> float:
        if self.mlp is None or self.wavlm is None or not os.path.exists(audio_path):
            return float('nan')
        try:
            import soundfile as sf
            wav, sr = sf.read(audio_path)
            waveform = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
            if sr != 16000:
                waveform = torchaudio.functional.resample(waveform, sr, 16000)
            inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").to(self.device)
            with torch.no_grad():
                wavlm_out = self.wavlm(**inputs)
                emb = wavlm_out.last_hidden_state.mean(dim=1)
                logits = self.mlp(emb)
            probs = torch.softmax(logits, dim=1)
            p_fake = float(probs[0, 1].cpu().item())
            return p_fake
        except Exception as e:
            print(f"Audio scoring failed: {e}")
            return float('nan')

class TextScorer:
    def __init__(self, device, config):
        self.device = device
        stt_model = config.get("stt_model", "openai/whisper-tiny")
        chunk_length_s = config.get("chunk_length_s", 30)
        try:
            self.stt = pipeline("automatic-speech-recognition", model=stt_model, device=self.device, chunk_length_s=chunk_length_s)
        except Exception as e:
            print(f"STT Pipeline init failed: {e}")
            self.stt = None
            
        head_path = ROOT / config.get("text_head", "outputs/text_model/head_best.pt")
        if not head_path.exists():
            print("Text Head not found")
            self.head = None
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
            self.base_model = AutoModel.from_pretrained('distilbert-base-uncased').to(self.device)
            self.base_model.eval()

            state_dict = torch.load(head_path, map_location=self.device)
            weight_keys = [k for k in state_dict.keys() if 'weight' in k]
            bias_keys = [k for k in state_dict.keys() if 'bias' in k]
            self.head = nn.Sequential()
            for i, (wk, bk) in enumerate(zip(weight_keys, bias_keys)):
                w = state_dict[wk]
                b = state_dict[bk]
                linear = nn.Linear(w.shape[1], w.shape[0]).to(self.device)
                linear.weight = nn.Parameter(w.to(self.device))
                linear.bias = nn.Parameter(b.to(self.device))
                self.head.add_module(f"linear_{i}", linear)
                if i < len(weight_keys) - 1:
                    self.head.add_module(f"relu_{i}", nn.ReLU())
            self.head.eval()
        except Exception as e:
            print(f"Text Model init failed: {e}")
            self.head = None

    def score(self, audio_path: str) -> float:
        if self.stt is None or self.head is None or not os.path.exists(audio_path):
            return float('nan')
        try:
            res = self.stt(audio_path)
            transcript = res["text"].strip()
            if not transcript:
                return float('nan')

            inputs = self.tokenizer(transcript, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                out = self.base_model(**inputs)
                emb = out.last_hidden_state[:, 0, :]
                logits = self.head(emb)
            probs = torch.softmax(logits, dim=1)
            p_fake = float(probs[0, 1].cpu().item())
            return p_fake
        except Exception as e:
            print(f"Text scoring failed: {e}")
            return float('nan')

def run_analysis(video_path: str, config_path: str = "config.yaml"):
    config_file = ROOT / config_path
    if not config_file.exists():
        raise FileNotFoundError(f"Config file {config_path} not found.")
    
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    device_cfg = config.get("device", "auto")
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)

    print(f"Initializing orchestrator on {device}...")
    
    cache_key = (str(device), json.dumps(config, sort_keys=True))
    if cache_key not in _SCORER_CACHE:
        _SCORER_CACHE[cache_key] = (
            VideoScorer(device, config.get("video", {})),
            AudioScorer(device, config.get("audio", {})),
            TextScorer(device, config.get("text", {})),
        )
    video_scorer, audio_scorer, text_scorer = _SCORER_CACHE[cache_key]
    
    num_frames = config.get("video", {}).get("num_frames", 5)
    
    print("Extracting media...")
    frames = extract_frames(video_path, num_frames=num_frames)
    
    temp_audio_dir = ROOT / "temp_audio"
    temp_audio_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=temp_audio_dir, suffix=".wav", delete=False) as temp_audio:
        audio_path = temp_audio.name

    try:
        has_audio = extract_audio(video_path, audio_path)

        print("Running inference...")
        p_video = video_scorer.score(frames)

        p_audio = float('nan')
        p_text = float('nan')
        if has_audio:
            p_audio = audio_scorer.score(audio_path)
            p_text = text_scorer.score(audio_path)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    report = {
        "video_score": p_video,
        "audio_score": p_audio,
        "text_score": p_text,
        "fused_verdict": "unknown",
        "confidence": 0.0
    }
    
    fusion_model_path = ROOT / config.get("fusion", {}).get("model_path", "models/fusion_model.pkl")
    if fusion_model_path.exists():
        try:
            with open(fusion_model_path, "rb") as f:
                fusion_model = pickle.load(f)
            
            # Predict expects 2D array
            X = np.array([[p_video, p_audio, p_text]])
            probs = fusion_model.predict_proba(X)
            # Assuming class 1 is Fake
            conf_fake = float(probs[0, 1])
            threshold = config.get("fusion", {}).get("threshold", 0.5)
            
            report["confidence"] = conf_fake
            report["fused_verdict"] = "fake" if conf_fake >= threshold else "real"
        except Exception as e:
            print(f"Fusion model error: {e}")
    else:
        print("Fusion model not found, skipping fusion.")

    return report
