import sys
import os
import argparse
import time
import csv
import cv2
import numpy as np
from ultralytics import YOLO
parser = argparse.ArgumentParser()
parser.add_argument('--tracker', required=True, choices=['sort', 'deepsort', 'bytetrack', 'ocsort', 'botsort'])
parser.add_argument('--seq', default='v_1LwtoLPw2TU_c006')
parser.add_argument('--split', default='train')
parser.add_argument('--conf', type=float, default=0.3)
parser.add_argument('--model', default='yolov8n.pt', choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'])
parser.add_argument('--show', action='store_true')
args = parser.parse_args()
MODEL_TAG = args.model.replace('.pt', '')
FOLDER_SUFFIX = '' if MODEL_TAG == 'yolov8n' else f'_{MODEL_TAG}'
DATASET_ROOT = f'D:\\Bakalor_dataset\\sportsmot_publish\\dataset\\{args.split}'
IMG_DIR = os.path.join(DATASET_ROOT, args.seq, 'img1')
OUTPUT_DIR = os.path.join('D:\\bakalaurs\\results', f'{args.tracker}{FOLDER_SUFFIX}')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f'{args.seq}.txt')
FPS_DIR = 'D:\\bakalaurs\\results\\fps'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FPS_DIR, exist_ok=True)
if args.tracker == 'sort':
    sys.path.insert(0, 'D:\\bakalaurs\\sort')
    from sort import Sort
    tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
elif args.tracker == 'deepsort':
    from deep_sort_realtime.deepsort_tracker import DeepSort
    tracker = DeepSort(max_age=30, n_init=3, nn_budget=100, embedder='mobilenet')
elif args.tracker == 'bytetrack':
    from boxmot import ByteTrack
    tracker = ByteTrack(track_thresh=0.25, track_buffer=30, match_thresh=0.8, frame_rate=30)
elif args.tracker == 'ocsort':
    from copy import deepcopy
    from collections import deque
    from boxmot.motion.kalman_filters.aabb import xysr_kf as _xysr

    def _patched_unfreeze(self):
        if self.attr_saved is not None:
            new_history = deepcopy(list(self.history_obs))
            self.__dict__ = self.attr_saved
            self.history_obs = deque(list(self.history_obs)[:-1], maxlen=self.max_obs)
            occur = [int(d is None) for d in new_history]
            indices = np.where(np.array(occur) == 0)[0]
            index1, index2 = (indices[-2], indices[-1])
            box1, box2 = (new_history[index1], new_history[index2])
            x1, y1, s1, r1 = box1
            w1, h1 = (np.sqrt(s1 * r1), np.sqrt(s1 / r1))
            x2, y2, s2, r2 = box2
            w2, h2 = (np.sqrt(s2 * r2), np.sqrt(s2 / r2))
            time_gap = index2 - index1
            dx, dy = ((x2 - x1) / time_gap, (y2 - y1) / time_gap)
            dw, dh = ((w2 - w1) / time_gap, (h2 - h1) / time_gap)
            for i in range(index2 - index1):
                x, y = (x1 + (i + 1) * dx, y1 + (i + 1) * dy)
                w, h = (w1 + (i + 1) * dw, h1 + (i + 1) * dh)
                h_s = h.item() if hasattr(h, 'item') else float(h)
                s, r = (w * h, w / h_s)
                new_box = np.array([x, y, s, r]).reshape((4, 1))
                self.update(new_box)
                if not i == index2 - index1 - 1:
                    self.predict()
                    self.history_obs.pop()
            self.history_obs.pop()
    _xysr.KalmanFilterXYSR.unfreeze = _patched_unfreeze
    from boxmot import OcSort
    tracker = OcSort()
elif args.tracker == 'botsort':
    from boxmot import BotSort
    from pathlib import Path
    tracker = BotSort(reid_weights=Path('osnet_x0_25_msmt17.pt'), device='0', half=False)
model = YOLO(args.model)
_dummy = np.zeros((640, 640, 3), dtype=np.uint8)
model(_dummy, conf=args.conf, classes=[0], verbose=False)
frames = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith('.jpg')])
total = len(frames)
print(f'\nTracker  : {args.tracker.upper()}')
print(f'Modelis  : {args.model}')
print(f'Secība   : {args.seq}')
print(f'Kadri    : {total}')
print(f'Izeja    : {OUTPUT_FILE}\n')

def id_color(tid):
    rng = np.random.default_rng(int(tid) % 1000)
    return tuple((int(c) for c in rng.integers(60, 230, 3)))
results_lines = []
frame_times = []
for frame_idx, fname in enumerate(frames, start=1):
    img_path = os.path.join(IMG_DIR, fname)
    img = cv2.imread(img_path)
    if img is None:
        print(f'  [BRĪDINĀJUMS] Nevar nolasīt: {fname}')
        continue
    t0 = time.perf_counter()
    yolo_out = model(img, conf=args.conf, classes=[0], verbose=False)[0]
    boxes = yolo_out.boxes
    tracks = []
    if args.tracker == 'sort':
        if boxes is not None and len(boxes):
            dets = np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()])
        else:
            dets = np.empty((0, 5))
        raw = tracker.update(dets)
        for row in raw:
            x1, y1, x2, y2, tid = row
            tracks.append((x1, y1, x2, y2, tid))
    elif args.tracker == 'deepsort':
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            det_list = []
            for (x1, y1, x2, y2), cf in zip(xyxy, confs):
                det_list.append(([x1, y1, x2 - x1, y2 - y1], float(cf), 'person'))
        else:
            det_list = []
        raw = tracker.update_tracks(det_list, frame=img)
        for t in raw:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = t.to_ltrb()
            tracks.append((x1, y1, x2, y2, t.track_id))
    elif args.tracker in ('bytetrack', 'ocsort', 'botsort'):
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy().reshape(-1, 1)
            cls = np.zeros((len(xyxy), 1))
            dets = np.hstack([xyxy, confs, cls])
        else:
            dets = np.empty((0, 6))
        raw = tracker.update(dets, img)
        for row in raw:
            x1, y1, x2, y2, tid = (row[0], row[1], row[2], row[3], row[4])
            tracks.append((x1, y1, x2, y2, tid))
    frame_times.append(time.perf_counter() - t0)
    for x1, y1, x2, y2, tid in tracks:
        w = x2 - x1
        h = y2 - y1
        results_lines.append(f'{frame_idx},{int(tid)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,-1,-1,-1')
    if args.show:
        vis = img.copy()
        for x1, y1, x2, y2, tid in tracks:
            color = id_color(tid)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(vis, f'ID {int(tid)}', (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(vis, f'{args.tracker.upper()}  {frame_idx}/{total}  fps:{1 / frame_times[-1]:.0f}  tracks:{len(tracks)}', (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(args.tracker.upper(), vis)
        if cv2.waitKey(1) & 255 == ord('q'):
            print('Apturēts ar Q.')
            break
    if frame_idx % 50 == 0 or frame_idx == total:
        avg_fps = 1.0 / (sum(frame_times) / len(frame_times))
        print(f'  [{frame_idx:>4}/{total}]  avg {avg_fps:.1f} fps  tracks/kadrs: {len(tracks)}')
if args.show:
    cv2.destroyAllWindows()
with open(OUTPUT_FILE, 'w') as f:
    f.write('\n'.join(results_lines) + '\n')
avg_fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0.0
fps_file = os.path.join(FPS_DIR, 'fps_summary.csv')
file_exists = os.path.exists(fps_file)
with open(fps_file, 'a', newline='') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(['tracker', 'model', 'sequence', 'fps', 'frames'])
    writer.writerow([args.tracker, MODEL_TAG, args.seq, f'{avg_fps:.2f}', len(frame_times)])
print(f'\nGatavs!  Avg FPS: {avg_fps:.1f}  |  Rindas: {len(results_lines)}')
print(f'Trajektorijas : {OUTPUT_FILE}')
print(f'FPS ieraksts  : {fps_file}')
