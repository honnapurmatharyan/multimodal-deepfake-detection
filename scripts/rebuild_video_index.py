import os
import csv
from pathlib import Path

ROOT = Path("C:/Projects/deepfake_edit")
VIDS_DIR = ROOT / "vids"
OUT_FILE = ROOT / "data" / "video_index.csv"

def rebuild_index():
    print(f"Rebuilding video index at {OUT_FILE}...")
    
    videos = []
    
    # Fake videos
    fake_dir = VIDS_DIR / "manipulated_sequences"
    if fake_dir.exists():
        for file in fake_dir.rglob("*.mp4"):
            rel_path = file.relative_to(ROOT)
            # Use forward slashes for cross-platform compatibility
            videos.append({
                "video_id": file.stem,
                "video_path": str(rel_path).replace("\\", "/"),
                "label": "fake",
                "filesize_bytes": file.stat().st_size
            })
            
    # Real videos
    real_dir = VIDS_DIR / "original_sequences"
    if real_dir.exists():
        for file in real_dir.rglob("*.mp4"):
            rel_path = file.relative_to(ROOT)
            videos.append({
                "video_id": file.stem,
                "video_path": str(rel_path).replace("\\", "/"),
                "label": "real",
                "filesize_bytes": file.stat().st_size
            })
            
    # Write to CSV
    os.makedirs(OUT_FILE.parent, exist_ok=True)
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "video_path", "label", "filesize_bytes"])
        writer.writeheader()
        writer.writerows(videos)
        
    print(f"Index rebuilt. Found {len(videos)} videos (fake: {len([v for v in videos if v['label'] == 'fake'])}, real: {len([v for v in videos if v['label'] == 'real'])}).")

if __name__ == "__main__":
    rebuild_index()
