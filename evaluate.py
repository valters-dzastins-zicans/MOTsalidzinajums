import argparse
import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
np.asfarray = lambda x, dtype=float: np.asarray(x, dtype=dtype)
import motmetrics as mm
GT_BASE = 'D:\\Bakalor_dataset\\sportsmot_publish\\dataset\\train'
RES_BASE = 'D:\\bakalaurs\\results'

def xywh_to_xyxy(boxes):
    b = boxes.copy()
    b[:, 2] = boxes[:, 0] + boxes[:, 2]
    b[:, 3] = boxes[:, 1] + boxes[:, 3]
    return b

def iou_matrix(gt_boxes, pred_boxes):
    gt = xywh_to_xyxy(gt_boxes)
    pred = xywh_to_xyxy(pred_boxes)
    mat = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            ix1 = max(g[0], p[0])
            iy1 = max(g[1], p[1])
            ix2 = min(g[2], p[2])
            iy2 = min(g[3], p[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (g[2] - g[0]) * (g[3] - g[1]) + (p[2] - p[0]) * (p[3] - p[1]) - inter
            mat[i, j] = inter / union if union > 0 else 0.0
    return mat

def match_by_iou(iou_mat, threshold):
    if iou_mat.size == 0:
        return []
    r, c = linear_sum_assignment(-iou_mat)
    return [(int(ri), int(ci)) for ri, ci in zip(r, c) if iou_mat[ri, ci] >= threshold]

def compute_hota(gt_df, res_df, alphas=None):
    if alphas is None:
        alphas = np.arange(0.05, 0.99, 0.05)
    all_frames = sorted(gt_df['frame'].unique())
    all_gt_ids = sorted(gt_df['id'].astype(int).unique())
    all_pred_ids = sorted(res_df['id'].astype(int).unique())
    gt_id_map = {v: i for i, v in enumerate(all_gt_ids)}
    pred_id_map = {v: i for i, v in enumerate(all_pred_ids)}
    num_gt_ids = len(all_gt_ids)
    num_pred_ids = len(all_pred_ids)
    potential_matches_count = np.zeros((num_gt_ids, num_pred_ids))
    gt_id_count = np.zeros((num_gt_ids, 1))
    pred_id_count = np.zeros((1, num_pred_ids))
    frame_data = []
    for frame in all_frames:
        gt_f = gt_df[gt_df['frame'] == frame]
        res_f = res_df[res_df['frame'] == frame]
        gt_boxes = gt_f[['x', 'y', 'w', 'h']].values.astype(float)
        pred_boxes = res_f[['x', 'y', 'w', 'h']].values.astype(float)
        gt_ids_t = np.array([gt_id_map[int(v)] for v in gt_f['id'].values], dtype=int)
        pred_ids_t = np.array([pred_id_map[int(v)] for v in res_f['id'].values], dtype=int)
        n_gt = len(gt_boxes)
        n_pred = len(pred_boxes)
        if n_gt == 0 or n_pred == 0:
            sim = np.zeros((n_gt, n_pred))
        else:
            sim = iou_matrix(gt_boxes, pred_boxes)
        frame_data.append((gt_ids_t, pred_ids_t, sim))
        if n_gt > 0 and n_pred > 0:
            sim_iou_denom = sim.sum(0)[np.newaxis, :] + sim.sum(1)[:, np.newaxis] - sim
            sim_iou = np.zeros_like(sim)
            mask = sim_iou_denom > np.finfo(float).eps
            sim_iou[mask] = sim[mask] / sim_iou_denom[mask]
            potential_matches_count[np.ix_(gt_ids_t, pred_ids_t)] += sim_iou
        gt_id_count[gt_ids_t] += 1
        pred_id_count[0, pred_ids_t] += 1
    global_alignment_score = potential_matches_count / np.maximum(1, gt_id_count + pred_id_count - potential_matches_count)
    hota_tp = np.zeros(len(alphas))
    hota_fp = np.zeros(len(alphas))
    hota_fn = np.zeros(len(alphas))
    loc_a = np.zeros(len(alphas))
    matches_counts = [np.zeros((num_gt_ids, num_pred_ids)) for _ in alphas]
    for gt_ids_t, pred_ids_t, sim in frame_data:
        n_gt = len(gt_ids_t)
        n_pred = len(pred_ids_t)
        if n_gt == 0:
            for a in range(len(alphas)):
                hota_fp[a] += n_pred
            continue
        if n_pred == 0:
            for a in range(len(alphas)):
                hota_fn[a] += n_gt
            continue
        score_mat = global_alignment_score[np.ix_(gt_ids_t, pred_ids_t)] * sim
        match_rows, match_cols = linear_sum_assignment(-score_mat)
        for a, alpha in enumerate(alphas):
            mask = sim[match_rows, match_cols] >= alpha - np.finfo(float).eps
            r = match_rows[mask]
            c = match_cols[mask]
            num_matches = len(r)
            hota_tp[a] += num_matches
            hota_fn[a] += n_gt - num_matches
            hota_fp[a] += n_pred - num_matches
            if num_matches > 0:
                loc_a[a] += sim[r, c].sum()
                for ri, ci in zip(gt_ids_t[r], pred_ids_t[c]):
                    matches_counts[a][ri, ci] += 1
    det_a = hota_tp / np.maximum(1, hota_tp + hota_fn + hota_fp)
    loc_a = np.maximum(1e-10, loc_a) / np.maximum(1e-10, hota_tp)
    ass_a = np.zeros(len(alphas))
    for a in range(len(alphas)):
        mc = matches_counts[a]
        jaccard = mc / np.maximum(1, gt_id_count + pred_id_count - mc)
        tp = hota_tp[a]
        ass_a[a] = np.sum(mc * jaccard) / max(1, tp)
    hota_per_alpha = np.sqrt(det_a * ass_a)
    hota = float(np.mean(hota_per_alpha))
    return (hota, hota_per_alpha, det_a, ass_a, loc_a)

def load_mot_txt(path, is_gt=False):
    df = pd.read_csv(path, header=None)
    cols = ['frame', 'id', 'x', 'y', 'w', 'h', 'conf', 'cx', 'cy', 'cz'][:len(df.columns)]
    df.columns = cols
    if is_gt and 'conf' in df.columns:
        df = df[df['conf'] == 1]
    return df

def evaluate(seq_name, tracker_name, split='train', silent=False, model='yolov8n'):
    folder_suffix = '' if model == 'yolov8n' else f'_{model}'
    gt_path = os.path.join(GT_BASE.replace('\\train', f'\\{split}'), seq_name, 'gt', 'gt.txt')
    res_path = os.path.join(RES_BASE, f'{tracker_name}{folder_suffix}', f'{seq_name}.txt')
    for label, p in [('GT', gt_path), ('Rezultāti', res_path)]:
        if not os.path.exists(p):
            print(f'[KĻŪDA] {label} fails nav atrasts: {p}')
            return
    gt_df = load_mot_txt(gt_path, is_gt=True)
    res_df = load_mot_txt(res_path, is_gt=False)
    acc = mm.MOTAccumulator(auto_id=True)
    for frame in sorted(gt_df['frame'].unique()):
        gt_f = gt_df[gt_df['frame'] == frame]
        res_f = res_df[res_df['frame'] == frame]
        gt_boxes = gt_f[['x', 'y', 'w', 'h']].values.astype(float)
        res_boxes = res_f[['x', 'y', 'w', 'h']].values.astype(float)
        n_gt = len(gt_boxes)
        n_pred = len(res_boxes)
        if n_gt > 0 and n_pred > 0:
            dist = mm.distances.iou_matrix(gt_boxes, res_boxes, max_iou=0.5)
        elif n_gt == 0 and n_pred == 0:
            dist = np.empty((0, 0))
        elif n_gt == 0:
            dist = np.empty((0, n_pred))
        else:
            dist = np.empty((n_gt, 0))
        acc.update(gt_f['id'].tolist(), res_f['id'].tolist(), dist)
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=['num_frames', 'num_objects', 'num_predictions', 'mota', 'motp', 'idf1', 'num_matches', 'num_misses', 'num_false_positives', 'num_switches', 'num_fragmentations', 'precision', 'recall'], name='result')
    if not silent:
        print('Aprēķina HOTA...')
    hota, hota_per_alpha, det_a, ass_a, loc_a = compute_hota(gt_df, res_df)
    if not silent:
        fmt = {'mota': '{:.1%}'.format, 'motp': '{:.1%}'.format, 'idf1': '{:.1%}'.format, 'precision': '{:.1%}'.format, 'recall': '{:.1%}'.format}
        print('\n' + '=' * 60)
        print(f'  Tracker : {tracker_name.upper()}')
        print(f'  Secība  : {seq_name}')
        print('=' * 60)
        print(mm.io.render_summary(summary, formatters=fmt, namemap=mm.io.motchallenge_metric_names))
        print(f'  HOTA    : {hota:.1%}  DetA: {np.mean(det_a):.1%}  AssA: {np.mean(ass_a):.1%}  LocA: {np.mean(loc_a):.1%}')
        print('=' * 60 + '\n')
    return (summary, hota, det_a, ass_a, loc_a)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', default='v_1LwtoLPw2TU_c006')
    parser.add_argument('--tracker', default='sort', choices=['sort', 'deepsort', 'bytetrack', 'ocsort', 'botsort'])
    parser.add_argument('--model', default='yolov8n', choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'])
    args = parser.parse_args()
    evaluate(args.seq, args.tracker, model=args.model)
