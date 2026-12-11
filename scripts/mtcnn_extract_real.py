# mtcnn_extract_real.py
import argparse, csv, os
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/video_index.csv')
    parser.add_argument('--out_root', default='data/frames')
    parser.add_argument('--frame_step', type=int, default=30)
    parser.add_argument('--max_faces_per_video', type=int, default=200)
    args = parser.parse_args()

    mtcnn = MTCNN(keep_all=True, device='cpu')
    rows=[]
    import pandas as pd
    m = pd.read_csv(args.manifest)
    real_rows = m[m['label'].astype(str).str.lower()=='real']
    if real_rows.empty:
        print('No real-labelled rows found in manifest.')
        return
    for _, r in real_rows.iterrows():
        vid_id = r['video_id']
        vid_path = r['video_path']
        out_dir = os.path.join(args.out_root, 'real', vid_id)
        ensure(out_dir)
        saved, frames_read = extract_for_video(vid_path, out_dir, mtcnn, frame_step=args.frame_step, max_faces=args.max_faces_per_video)
        print(f"{vid_id}: frames_read={frames_read} saved_faces={saved}")
        rows.append((vid_id, vid_path, 'real', frames_read, saved))
    logp = os.path.join(args.out_root, 'mtcnn_extract_real_log.csv')
    import csv as _csv
    with open(logp,'w',newline='',encoding='utf8') as lf:
        w=_csv.writer(lf); w.writerow(['video_id','video_path','label','frames_read','faces_saved'])
        for r in rows: w.writerow(r)
    print('Done. Wrote', logp)

if __name__ == '__main__':
    main()
