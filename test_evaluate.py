import sys, io, os, tempfile
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
sys.path.insert(0, 'D:\\bakalaurs')
np.asfarray = lambda x, dtype=float: np.asarray(x, dtype=dtype)
import motmetrics as mm
from evaluate import compute_hota, load_mot_txt

def run_test(name, gt_lines, res_lines):
    print(f"\n{'=' * 55}")
    print(f'  TESTS: {name}')
    print(f"{'=' * 55}")
    tmp = tempfile.mkdtemp()
    gt_path = os.path.join(tmp, 'gt.txt')
    res_path = os.path.join(tmp, 'res.txt')
    with open(gt_path, 'w') as f:
        f.write('\n'.join(gt_lines))
    with open(res_path, 'w') as f:
        f.write('\n'.join(res_lines))
    import pandas as pd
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
    s = mh.compute(acc, metrics=['mota', 'motp', 'idf1', 'num_switches', 'num_fragmentations', 'num_false_positives', 'num_misses', 'num_matches'], name='r')
    mota = float(s['mota'].iloc[0])
    idf1 = float(s['idf1'].iloc[0])
    fp = int(s['num_false_positives'].iloc[0])
    fn = int(s['num_misses'].iloc[0])
    idsw = int(s['num_switches'].iloc[0])
    mtch = int(s['num_matches'].iloc[0])
    hota, _, det_a, ass_a, loc_a = compute_hota(gt_df, res_df)
    print(f'  Matches : {mtch}  FP: {fp}  FN: {fn}  IDSW: {idsw}')
    print(f'  MOTA    : {mota * 100:.2f}%')
    print(f'  IDF1    : {idf1 * 100:.2f}%')
    print(f'  HOTA    : {hota * 100:.2f}%')
    print(f'  DetA    : {np.mean(det_a) * 100:.2f}%')
    print(f'  AssA    : {np.mean(ass_a) * 100:.2f}%')
GT = ['1,1,10,10,50,50,1,-1,-1,-1', '1,2,200,10,50,50,1,-1,-1,-1', '2,1,15,10,50,50,1,-1,-1,-1', '2,2,205,10,50,50,1,-1,-1,-1', '3,1,20,10,50,50,1,-1,-1,-1', '3,2,210,10,50,50,1,-1,-1,-1', '4,1,25,10,50,50,1,-1,-1,-1', '4,2,215,10,50,50,1,-1,-1,-1']
RES_A = ['1,1,10,10,50,50,1,-1,-1,-1', '1,2,200,10,50,50,1,-1,-1,-1', '2,1,15,10,50,50,1,-1,-1,-1', '2,2,205,10,50,50,1,-1,-1,-1', '3,1,20,10,50,50,1,-1,-1,-1', '3,2,210,10,50,50,1,-1,-1,-1', '4,1,25,10,50,50,1,-1,-1,-1', '4,2,215,10,50,50,1,-1,-1,-1']
run_test('A — Perfekta izsekošana  [MOTA=100%, HOTA=100%, IDF1=100%]', GT, RES_A)
RES_B = ['1,1,10,10,50,50,1,-1,-1,-1', '1,2,200,10,50,50,1,-1,-1,-1', '2,1,15,10,50,50,1,-1,-1,-1', '2,2,205,10,50,50,1,-1,-1,-1', '3,2,210,10,50,50,1,-1,-1,-1', '4,1,25,10,50,50,1,-1,-1,-1', '4,2,215,10,50,50,1,-1,-1,-1']
run_test('B — 1 FN  [MOTA sagaidāms: 87.5%]', GT, RES_B)
RES_C = ['1,1,10,10,50,50,1,-1,-1,-1', '1,2,200,10,50,50,1,-1,-1,-1', '1,99,500,500,50,50,1,-1,-1,-1', '2,1,15,10,50,50,1,-1,-1,-1', '2,2,205,10,50,50,1,-1,-1,-1', '3,1,20,10,50,50,1,-1,-1,-1', '3,2,210,10,50,50,1,-1,-1,-1', '4,1,25,10,50,50,1,-1,-1,-1', '4,2,215,10,50,50,1,-1,-1,-1']
run_test('C — 1 FP  [MOTA sagaidāms: 87.5%]', GT, RES_C)
RES_D = ['1,1,10,10,50,50,1,-1,-1,-1', '1,2,200,10,50,50,1,-1,-1,-1', '2,1,15,10,50,50,1,-1,-1,-1', '2,2,205,10,50,50,1,-1,-1,-1', '3,2,20,10,50,50,1,-1,-1,-1', '3,1,210,10,50,50,1,-1,-1,-1', '4,2,25,10,50,50,1,-1,-1,-1', '4,1,215,10,50,50,1,-1,-1,-1']
run_test('D — 1 ID switch kadrā 3  [MOTA sagaidāms: 75%]', GT, RES_D)
print('\nVisi testi pabeigti.')
