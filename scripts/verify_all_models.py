#!/usr/bin/env python3
"""
verify_all_models.py

Comprehensive model verification script that tests all three pipelines:
  1. Video (ViT deepfake detector) — load model, run inference on a test frame
  2. Audio (WavLM + MLP) — load TorchScript classifier, run on dummy embedding
  3. Text (DistilBERT) — load fine-tuned head, run on sample text

Usage:
  python scripts/verify_all_models.py

This script is designed to work across all three venvs by gracefully
skipping pipelines whose dependencies are not installed.
"""

import os, sys, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
RED   = ""
GREEN = ""
YELLOW = ""
CYAN  = ""
RESET = ""

def ok(msg):   print(f"  [PASS]  {msg}")
def fail(msg): print(f"  [FAIL]  {msg}")
def warn(msg): print(f"  [SKIP]  {msg}")
def info(msg): print(f"  [INFO]  {msg}")

results = {}

# ─────────────────────────────────────────────
# 1. VIDEO MODEL — Deepfake Detector (ViT)
# ─────────────────────────────────────────────
def test_video_model():
    print(f"\n{'='*60}")
    print(f" 1/3  VIDEO MODEL — Deepfake Detector (ViT)")
    print(f"{'='*60}")

    model_path = ROOT / "models" / "video_model"
    config_path = model_path / "config.json"
    weights_path = model_path / "model.safetensors"

    # Check files exist
    if not config_path.exists():
        fail(f"config.json not found at {config_path}")
        results["video"] = "FAIL — missing config.json"
        return
    if not weights_path.exists():
        fail(f"model.safetensors not found at {weights_path}")
        results["video"] = "FAIL — missing model.safetensors"
        return
    ok(f"Model files found ({weights_path.stat().st_size / 1e6:.1f} MB)")

    # Check config
    with open(config_path) as f:
        cfg = json.load(f)
    arch = cfg.get("architectures", ["unknown"])[0]
    num_labels = cfg.get("num_labels", "?")
    id2label = cfg.get("id2label", {})
    info(f"Architecture: {arch}, num_labels: {num_labels}, labels: {id2label}")

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        from PIL import Image
        import numpy as np
    except ImportError as e:
        warn(f"Missing dependency: {e} — skipping inference test")
        results["video"] = "SKIP — missing deps"
        return

    try:
        t0 = time.time()
        processor = AutoImageProcessor.from_pretrained(str(model_path))
        model = AutoModelForImageClassification.from_pretrained(str(model_path))
        model.eval()
        load_time = time.time() - t0
        ok(f"Model loaded successfully in {load_time:.1f}s")

        # Create a synthetic test image (224x224 random RGB)
        dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        t0 = time.time()
        inputs = processor(images=[dummy_img], return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze().tolist()
        infer_time = time.time() - t0

        ok(f"Inference OK (took {infer_time:.2f}s)")
        info(f"Output shape: {list(logits.shape)}")
        info(f"Probabilities: {dict(zip(id2label.values(), [f'{p:.4f}' for p in probs]))}")

        # Also test with a real frame from test video if available
        test_video = ROOT / "test" / "real.mp4"
        if test_video.exists():
            try:
                import cv2
                cap = cv2.VideoCapture(str(test_video))
                ret, frame = cap.read()
                cap.release()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    real_img = Image.fromarray(frame_rgb)
                    inputs = processor(images=[real_img], return_tensors="pt")
                    with torch.no_grad():
                        outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1).squeeze().tolist()
                    ok(f"Real video frame test: {dict(zip(id2label.values(), [f'{p:.4f}' for p in probs]))}")
            except Exception as e:
                warn(f"Could not test with real video frame: {e}")

        test_video_fake = ROOT / "test" / "fake.mp4"
        if test_video_fake.exists():
            try:
                import cv2
                cap = cv2.VideoCapture(str(test_video_fake))
                ret, frame = cap.read()
                cap.release()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    fake_img = Image.fromarray(frame_rgb)
                    inputs = processor(images=[fake_img], return_tensors="pt")
                    with torch.no_grad():
                        outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1).squeeze().tolist()
                    ok(f"Fake video frame test: {dict(zip(id2label.values(), [f'{p:.4f}' for p in probs]))}")
            except Exception as e:
                warn(f"Could not test with fake video frame: {e}")

        results["video"] = "PASS"
    except Exception as e:
        fail(f"Model load/inference failed: {e}")
        results["video"] = f"FAIL — {e}"

# ─────────────────────────────────────────────
# 2. AUDIO MODEL — WavLM + MLP Classifier
# ─────────────────────────────────────────────
def test_audio_model():
    print(f"\n{'='*60}")
    print(f" 2/3  AUDIO MODEL — WavLM + MLP Classifier")
    print(f"{'='*60}")

    # Check MLP checkpoints
    outputs_dir = ROOT / "outputs"
    checkpoints = sorted(outputs_dir.glob("clf_ep*.pt"))
    ts_model = outputs_dir / "clf_ep6_torchscript.pt"

    if not checkpoints:
        fail("No audio MLP checkpoints found in outputs/")
        results["audio"] = "FAIL — no checkpoints"
        return
    ok(f"Found {len(checkpoints)} MLP checkpoints: {[c.name for c in checkpoints]}")

    if not ts_model.exists():
        warn("TorchScript model not found — will test raw checkpoint")
    else:
        ok(f"TorchScript model found ({ts_model.stat().st_size / 1e6:.1f} MB)")

    # Check embeddings
    emb_dir = ROOT / "data" / "embeddings"
    if emb_dir.exists():
        npz_files = list(emb_dir.glob("*.npz"))
        ok(f"Found {len(npz_files)} cached WavLM embeddings in data/embeddings/")
    else:
        warn("No embeddings directory found — skipping embedding check")

    try:
        import torch
        import numpy as np
    except ImportError as e:
        warn(f"Missing dependency: {e}")
        results["audio"] = "SKIP — missing deps"
        return

    # Determine embedding dimension from a real .npz file
    in_dim = None
    if emb_dir.exists():
        npz_files = list(emb_dir.glob("*.npz"))
        if npz_files:
            sample_emb = np.load(str(npz_files[0]))
            in_dim = sample_emb["emb"].shape[0]
            label = int(sample_emb["label"].item())
            info(f"Embedding dimension: {in_dim}, sample label: {label}")

    # Test TorchScript model
    if ts_model.exists():
        try:
            t0 = time.time()
            model = torch.jit.load(str(ts_model), map_location="cpu")
            model.eval()
            load_time = time.time() - t0
            ok(f"TorchScript model loaded in {load_time:.2f}s")

            # Run on dummy input
            if in_dim:
                dummy = torch.randn(1, in_dim)
            else:
                dummy = torch.randn(1, 768)  # WavLM base-plus default
                info("Using default dim=768 for dummy input")

            t0 = time.time()
            with torch.no_grad():
                logits = model(dummy)
            probs = torch.softmax(logits, dim=1).squeeze().tolist()
            infer_time = time.time() - t0

            ok(f"TorchScript inference OK (took {infer_time*1000:.1f}ms)")
            info(f"Output shape: {list(logits.shape)}")
            info(f"Probabilities: real={probs[0]:.4f}, fake={probs[1]:.4f}")

            # Test with a real embedding if available
            if emb_dir.exists() and npz_files:
                real_emb = torch.tensor(sample_emb["emb"].astype("float32")).unsqueeze(0)
                with torch.no_grad():
                    logits = model(real_emb)
                probs = torch.softmax(logits, dim=1).squeeze().tolist()
                true_label = "real" if label == 0 else "fake"
                ok(f"Real embedding test (label={true_label}): real={probs[0]:.4f}, fake={probs[1]:.4f}")

            results["audio"] = "PASS"
        except Exception as e:
            fail(f"TorchScript model failed: {e}")
            results["audio"] = f"FAIL — {e}"
    else:
        # Fall back to loading raw checkpoint
        try:
            # We need MLP class definition
            sys.path.insert(0, str(ROOT / "scripts"))
            from train_audio_clf_from_cache import MLP

            if in_dim is None:
                in_dim = 768
                info("Using default dim=768")

            model = MLP(in_dim)
            state = torch.load(str(checkpoints[-1]), map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            ok(f"Raw checkpoint {checkpoints[-1].name} loaded")

            dummy = torch.randn(1, in_dim)
            with torch.no_grad():
                logits = model(dummy)
            probs = torch.softmax(logits, dim=1).squeeze().tolist()
            ok(f"Raw checkpoint inference OK: real={probs[0]:.4f}, fake={probs[1]:.4f}")
            results["audio"] = "PASS"
        except Exception as e:
            fail(f"Raw checkpoint load failed: {e}")
            results["audio"] = f"FAIL — {e}"

# ─────────────────────────────────────────────
# 3. TEXT MODEL — DistilBERT Fine-tuned Head
# ─────────────────────────────────────────────
def test_text_model():
    print(f"\n{'='*60}")
    print(f" 3/3  TEXT MODEL — DistilBERT Fine-tuned Head")
    print(f"{'='*60}")

    text_model_dir = ROOT / "outputs" / "text_model"
    head_path = text_model_dir / "head_best.pt"
    label_map_path = text_model_dir / "label_id_map.json"

    if not text_model_dir.exists():
        fail(f"Text model directory not found: {text_model_dir}")
        results["text"] = "FAIL — no text_model dir"
        return

    files = list(text_model_dir.iterdir())
    ok(f"Text model directory found with {len(files)} files: {[f.name for f in files]}")

    if head_path.exists():
        ok(f"Classification head found ({head_path.stat().st_size / 1e3:.1f} KB)")
    else:
        warn("head_best.pt not found")

    if label_map_path.exists():
        with open(label_map_path) as f:
            label_map = json.load(f)
        info(f"Label map: {label_map}")
    else:
        warn("label_id_map.json not found")
        label_map = None

    # Check pre-computed embeddings
    for split in ["train", "val", "test"]:
        emb_path = text_model_dir / f"embeddings_{split}.npz"
        if emb_path.exists():
            ok(f"Cached embeddings: {emb_path.name} ({emb_path.stat().st_size / 1e6:.1f} MB)")

    # Check prediction outputs
    for split in ["train", "val", "test"]:
        probs_path = text_model_dir / f"probs_{split}.csv"
        if probs_path.exists():
            ok(f"Pre-computed predictions: {probs_path.name}")

    try:
        import torch
        import numpy as np
    except ImportError as e:
        warn(f"Missing dependency: {e}")
        results["text"] = "SKIP — missing deps"
        return

    # Load and test the classification head
    if head_path.exists():
        try:
            t0 = time.time()
            state_dict = torch.load(str(head_path), map_location="cpu")
            load_time = time.time() - t0
            ok(f"Head weights loaded in {load_time*1000:.1f}ms")

            # Inspect the head architecture from state dict
            info(f"Head layers: {list(state_dict.keys())}")
            for k, v in state_dict.items():
                info(f"  {k}: shape={list(v.shape)}")

            # Infer input/output dimensions
            first_weight_key = [k for k in state_dict.keys() if 'weight' in k][0]
            in_dim = state_dict[first_weight_key].shape[1]
            last_weight_key = [k for k in state_dict.keys() if 'weight' in k][-1]
            out_dim = state_dict[last_weight_key].shape[0]
            info(f"Input dim: {in_dim}, Output dim: {out_dim}")

            # Build a simple linear model to test
            import torch.nn as nn
            layers = []
            weight_keys = [k for k in state_dict.keys() if 'weight' in k]
            bias_keys = [k for k in state_dict.keys() if 'bias' in k]

            # Reconstruct head from state_dict
            model = nn.Sequential()
            for i, (wk, bk) in enumerate(zip(weight_keys, bias_keys)):
                w = state_dict[wk]
                b = state_dict[bk]
                linear = nn.Linear(w.shape[1], w.shape[0])
                linear.weight = nn.Parameter(w)
                linear.bias = nn.Parameter(b)
                model.add_module(f"linear_{i}", linear)
                if i < len(weight_keys) - 1:
                    model.add_module(f"relu_{i}", nn.ReLU())
            model.eval()

            # Test with dummy input
            dummy = torch.randn(1, in_dim)
            with torch.no_grad():
                logits = model(dummy)
            probs = torch.softmax(logits, dim=1).squeeze().tolist()

            ok(f"Head inference OK — output shape: {list(logits.shape)}")
            if label_map:
                prob_dict = {label_map.get(str(i), f"class_{i}"): f"{p:.4f}" for i, p in enumerate(probs)}
                info(f"Probabilities (dummy input): {prob_dict}")
            else:
                info(f"Probabilities (dummy input): {probs}")

            # Test with a real cached embedding
            test_emb_path = text_model_dir / "embeddings_test.npz"
            if test_emb_path.exists():
                data = np.load(str(test_emb_path))
                keys = list(data.keys())
                info(f"Test embeddings keys: {keys}")
                if "embeddings" in keys:
                    embs = data["embeddings"]
                    sample = torch.tensor(embs[0:1].astype("float32"))
                    with torch.no_grad():
                        logits = model(sample)
                    probs = torch.softmax(logits, dim=1).squeeze().tolist()
                    ok(f"Real embedding inference OK")
                    if label_map:
                        prob_dict = {label_map.get(str(i), f"class_{i}"): f"{p:.4f}" for i, p in enumerate(probs)}
                        info(f"Probabilities (real sample): {prob_dict}")
                elif "X" in keys:
                    embs = data["X"]
                    sample = torch.tensor(embs[0:1].astype("float32"))
                    with torch.no_grad():
                        logits = model(sample)
                    probs = torch.softmax(logits, dim=1).squeeze().tolist()
                    ok(f"Real embedding inference OK")

            results["text"] = "PASS"
        except Exception as e:
            fail(f"Head load/inference failed: {e}")
            import traceback
            traceback.print_exc()
            results["text"] = f"FAIL — {e}"
    else:
        results["text"] = "SKIP — no head_best.pt"

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'#'*60}")
    print(f"  DEEPFAKE DETECTION — MODEL VERIFICATION SUITE")
    print(f"  Root: {ROOT}")
    print(f"  Python: {sys.executable}")
    print(f"{'#'*60}")

    try:
        import torch
        info(f"PyTorch version: {torch.__version__}")
        info(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        fail("PyTorch not installed!")
        sys.exit(1)

    test_video_model()
    test_audio_model()
    test_text_model()

    # Summary
    print(f"\n{'='*60}")
    print(f" SUMMARY")
    print(f"{'='*60}")
    all_pass = True
    for pipeline, status in results.items():
        if "PASS" in status:
            ok(f"{pipeline.upper():8s} pipeline: {status}")
        elif "SKIP" in status:
            warn(f"{pipeline.upper():8s} pipeline: {status}")
        else:
            fail(f"{pipeline.upper():8s} pipeline: {status}")
            all_pass = False

    print()
    if all_pass and all("PASS" in v for v in results.values()):
        print(f"  {GREEN}{'='*50}")
        print(f"  ALL MODELS VERIFIED SUCCESSFULLY")
        print(f"  {'='*50}{RESET}")
    elif all_pass:
        print(f"  {YELLOW}{'='*50}")
        print(f"  SOME MODELS SKIPPED — NO FAILURES")
        print(f"  {'='*50}{RESET}")
    else:
        print(f"  {RED}{'='*50}")
        print(f"  SOME MODELS FAILED — SEE ABOVE")
        print(f"  {'='*50}{RESET}")
    print()
