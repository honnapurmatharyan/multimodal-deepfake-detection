import os
import subprocess
import cv2
from PIL import Image

# The video model was trained on tight MTCNN face crops (scripts/mtcnn_extract_all.py),
# so inference must crop faces the same way or scores degrade badly.
try:
    from facenet_pytorch import MTCNN
    _mtcnn = MTCNN(keep_all=True, device="cpu")
except Exception as e:
    print(f"facenet-pytorch unavailable ({e}); falling back to full frames.")
    _mtcnn = None


def _crop_face(rgb_frame):
    """Return the highest-confidence face crop from an RGB array, or None."""
    if _mtcnn is None:
        return None
    boxes, probs = _mtcnn.detect(rgb_frame)
    if boxes is None or len(boxes) == 0:
        return None
    best = max(zip(boxes, probs), key=lambda bp: bp[1] if bp[1] is not None else 0)
    x1, y1, x2, y2 = [int(v) for v in best[0]]
    h, w = rgb_frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    face = rgb_frame[y1:y2, x1:x2]
    return face if face.size > 0 else None

def extract_audio(video_path: str, out_audio_path: str) -> bool:
    """Extracts audio from video using ffmpeg."""
    try:
        if os.path.exists(out_audio_path):
            os.remove(out_audio_path)
        # Suppress ffmpeg output
        cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", out_audio_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def extract_frames(video_path: str, num_frames=3) -> list:
    """Extracts evenly spaced frames and crops them to the dominant face.

    Falls back to full frames only if no face is found in any sampled frame
    (the classifier was trained on face crops, so full frames are a last resort).
    """
    faces, fulls = [], []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return faces

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 30 # fallback

    step = max(1, total_frames // (num_frames + 1))

    for i in range(num_frames):
        target = step * (i + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            fulls.append(Image.fromarray(frame_rgb))
            face = _crop_face(frame_rgb)
            if face is not None:
                faces.append(Image.fromarray(face))

    cap.release()
    if faces:
        return faces
    print("No faces detected in sampled frames; using full frames.")
    return fulls
