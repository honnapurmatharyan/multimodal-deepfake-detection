# mtcnn_extract_all.py
# Usage: python scripts\mtcnn_extract_all.py --manifest data/video_index.csv --out_root data/frames --max_videos 200 --max_faces_per_video 200 --frame_step 30

import argparse, os, csv
from pathlib import Path
from facenet_pytorch import MTCNN
import cv2
from PIL import Image

def ensure(p): os.makedirs(p, exist_ok=True)

def extract_for_video(vid_path, out_dir, mtcnn, frame_step=30, max_faces=200):
    cap = cv2.VideoCapture(vid_path)
    i=0; saved=0
    while saved < max_faces:
        ret, frame = cap.read()
        if not ret: break
        if i % frame_step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, probs = mtcnn.detect(rgb)
            if boxes is not None:
                # save all detected boxes (or top-k by prob)
                for j,b in enumerate(boxes):
                    x1,y1,x2,y2 = [int(v) for v in b]
                    face = rgb[y1:y2, x1:x2]
                    if face.size == 0: continue
                    img = Image.fromarray(face)
                    outp = os.path.join(out_dir, f'face_{i:06d}_{j}.jpg')
                    img.save(outp)
                    saved += 1
                    if saved >= max_faces: break
        i += 1
    cap.release()
    return saved, i

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='data/video_index.csv')
    p.add_argument('--out_root', default='data/frames')
    p.add_argument('--frame_step', type=int, default=30)
    p.add_argument('--max_videos', type=int, default=None)
    p.add_argument('--max_faces_per_video', type=int, default=200)
    args = p.parse_args()

    mtcnn = MTCNN(keep_all=True, device='cpu')
    rows=[]
    with open(args.manifest, newline='', encoding='utf8') as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            if args.max_videos and idx >= args.max_videos: break
            vid_path = r['video_path']
            label = r.get('label','fake')
            vid_id = r['video_id']
            out_dir = os.path.join(args.out_root, label, vid_id)
            ensure(out_dir)
            saved, frames_read = extract_for_video(vid_path, out_dir, mtcnn, frame_step=args.frame_step, max_faces=args.max_faces_per_video)
            print(f"{vid_id}: frames_read={frames_read} saved_faces={saved}")
            rows.append((vid_id, vid_path, label, frames_read, saved))
    # write log
    logp = os.path.join(args.out_root,'mtcnn_extract_log.csv')
    with open(logp,'w',newline='',encoding='utf8') as lf:
        import csv as _csv
        w = _csv.writer(lf)
        w.writerow(['video_id','video_path','label','frames_read','faces_saved'])
        for r in rows:
            w.writerow(r)
    print("Done. Wrote log to", logp)
