#!/usr/bin/env python3
"""
preprocess_videos.py
Reads the manifest CSV produced by verify_structure.py (video_index.csv) and:
 - extracts frames (every `frame_skip` frames)
 - runs face detection (MTCNN) on each extracted frame
 - saves cropped faces under: data/frames/<label>/<video_id>/face_<frame_idx>_<faceidx>.jpg
 - writes a CSV preprocess_log.csv with basic stats per video.

Usage:
    python scripts/preprocess_videos.py --manifest data/video_index.csv --out_root data/frames --frame_skip 10
Notes:
 - Requires: opencv-python, facenet-pytorch, torch, pillow, pandas, tqdm
 - If facenet-pytorch is missing, the script can optionally run with --no_faces (only extract frames).
"""
import argparse
import csv
import os
from pathlib import Path
from tqdm import tqdm
import cv2
from PIL import Image
import pandas as pd

def import_mtcnn():
    try:
        from facenet_pytorch import MTCNN
        import torch
        return MTCNN, torch
    except Exception as e:
        return None, None

def safe_makedirs(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def extract_frames_and_faces(video_row, out_root, frame_skip=10, mtcnn=None, max_frames_per_video=None):
    video_path = Path(video_row["video_path"])
    label = video_row.get("label", "unknown")
    video_id = video_row["video_id"]
    out_dir = Path(out_root) / label / video_id
    safe_makedirs(out_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video_id": video_id, "status": "error_open", "num_frames": 0, "num_faces": 0}

    frame_idx = 0
    saved_frames = 0
    saved_faces = 0
    pbar = None
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        pbar = tqdm(total=total_frames // frame_skip + 1, desc=f"{video_id}", leave=False)
    except Exception:
        pass

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            # convert BGR -> RGB PIL
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            # run face detector if available
            if mtcnn is not None:
                try:
                    crops = mtcnn(pil, save_path=None)  # returns cropped tensors or PIL depending on implementation
                    # facenet_pytorch.MTCNN returns:
                    # - PIL.Image when single face and return_prob False? or tensor. We'll try a few cases.
                    faces = []
                    if crops is None:
                        faces = []
                    elif isinstance(crops, list) or isinstance(crops, tuple):
                        faces = crops
                    else:
                        # single face tensor or PIL image -> wrap
                        faces = [crops]

                    for fi, face in enumerate(faces):
                        # face may be torch.Tensor -> convert to PIL
                        try:
                            if hasattr(face, "permute"):
                                # it's a tensor
                                import torchvision.transforms as T
                                face_img = T.ToPILImage()(face.cpu().detach())
                            elif not isinstance(face, Image.Image):
                                # fallback: convert numpy
                                import numpy as np
                                arr = np.array(face)
                                face_img = Image.fromarray(arr)
                            else:
                                face_img = face
                        except Exception:
                            face_img = None

                        if face_img is not None:
                            fname = out_dir / f"face_{frame_idx:06d}_{fi}.jpg"
                            face_img.save(str(fname))
                            saved_faces += 1
                except Exception as e:
                    # face detection failed for this frame; skip
                    pass
            else:
                # save the raw frame (if face detection is disabled)
                fname = out_dir / f"frame_{frame_idx:06d}.jpg"
                pil.save(str(fname))
                saved_frames += 1

            if pbar is not None:
                pbar.update(1)

            if max_frames_per_video and saved_frames >= max_frames_per_video:
                break
        frame_idx += 1

    cap.release()
    if pbar is not None:
        pbar.close()

    return {"video_id": video_id, "status": "ok", "num_frames": frame_idx, "num_faces": saved_faces}

def main(args):
    manifest = Path(args.manifest)
    if not manifest.exists():
        raise SystemExit(f"Manifest not found: {manifest}")

    df = pd.read_csv(manifest)
    out_root = Path(args.out_root)
    safe_makedirs(out_root)

    MTCNN, torch = import_mtcnn()
    mtcnn = None
    if args.no_faces:
        print("Running in --no_faces mode (only frames will be saved)")
        mtcnn = None
    else:
        if MTCNN is None:
            print("facenet_pytorch or torch not available. Install via: pip install facenet-pytorch torch torchvision")
            if not args.force:
                raise SystemExit("Install facenet-pytorch or run with --no_faces to skip face detection.")
        else:
            device = "cpu"
            mtcnn = MTCNN(keep_all=True, image_size=args.face_size, device=device)

    logs = []
    rows = list(df.to_dict(orient="records"))
    for r in tqdm(rows, desc="videos"):
        res = extract_frames_and_faces(r, out_root, frame_skip=args.frame_skip, mtcnn=mtcnn, max_frames_per_video=args.max_frames)
        logs.append({
            "video_id": res["video_id"],
            "video_path": r["video_path"],
            "label": r.get("label", "unknown"),
            "status": res.get("status", ""),
            "num_frames_in_video": res.get("num_frames", 0),
            "num_faces_saved": res.get("num_faces", 0)
        })

    log_df = pd.DataFrame(logs)
    log_out = Path(args.log_csv)
    log_out.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(log_out, index=False)
    print(f"Wrote preprocess log to {log_out}")
    print(log_df[["label", "status", "num_faces_saved"]].groupby(["label", "status"]).sum())

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default="data/video_index.csv", help="Manifest CSV from verify_structure.py")
    p.add_argument("--out_root", type=str, default="data/frames", help="Where to save frames/faces (organized by label/video_id)")
    p.add_argument("--frame_skip", type=int, default=10, help="Save one frame every `frame_skip` frames")
    p.add_argument("--face_size", type=int, default=224, help="Cropped face size (square)")
    p.add_argument("--no_faces", action="store_true", help="If set, do not run face detection; only save frames")
    p.add_argument("--force", action="store_true", help="Force run even if facenet_pytorch unavailable (useful for testing with --no_faces)")
    p.add_argument("--max_frames", type=int, default=None, help="Max frames to process per video (useful for quick tests)")
    p.add_argument("--log_csv", type=str, default="data/preprocess_log.csv", help="CSV log summary output")
    args = p.parse_args()
    main(args)
