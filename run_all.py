import sys
import os
import argparse
import subprocess
import time
import pandas as pd
import numpy as np
np.asfarray = lambda x, dtype=float: np.asarray(x, dtype=dtype)
import motmetrics as mm
PYTHON = 'D:\\bakalaurs_env\\Scripts\\python.exe'
TRACKER_SCR = 'D:\\bakalaurs\\run_tracker.py'
SPLITS_DIR = 'D:\\Bakalor_dataset\\sportsmot_publish\\splits_txt'
DATASET_DIR = 'D:\\Bakalor_dataset\\sportsmot_publish\\dataset'
RES_BASE = 'D:\\bakalaurs\\results'
SUMMARY_DIR = 'D:\\bakalaurs\\results\\summary'
FPS_DIR = 'D:\\bakalaurs\\results\\fps'
ALL_TRACKERS = ['sort', 'deepsort', 'bytetrack', 'ocsort', 'botsort']
os.makedirs(SUMMARY_DIR, exist_ok=True)
os.makedirs(FPS_DIR, exist_ok=True)
sys.path.insert(0, 'D:\\bakalaurs')
from evaluate import evaluate

def load_split(split_name):
    path = os.path.join(SPLITS_DIR, f'{split_name}.txt')
    with open(path) as f:
        seqs = [l.strip() for l in f if l.strip()]
    return [s for s in seqs if os.path.exists(os.path.join(DATASET_DIR, split_name, s, 'gt', 'gt.txt'))]

def run_tracker(tracker, seq, split, model='yolov8n', force=False):
    folder_suffix = '' if model == 'yolov8n' else f'_{model}'
    out_file = os.path.join(RES_BASE, f'{tracker}{folder_suffix}', f'{seq}.txt')
    if os.path.exists(out_file) and (not force):
        print(f'    [SKIP] {tracker}{folder_suffix}/{seq} — jau eksistē')
        return True
    cmd = [PYTHON, TRACKER_SCR, '--tracker', tracker, '--seq', seq, '--split', split, '--model', f'{model}.pt']
    print(f'    Palaiž {tracker} ({model}) uz {seq}...')
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f'    [KĻŪDA] {result.stderr[-400:]}')
        return False
    print(f'    Gatavs {elapsed:.0f}s')
    return True

def load_fps(tracker, seq, model='yolov8n'):
    fps_file = os.path.join(FPS_DIR, 'fps_summary.csv')
    if not os.path.exists(fps_file):
        return None
    df = pd.read_csv(fps_file)
    mask = (df['tracker'] == tracker) & (df['sequence'] == seq)
    if 'model' in df.columns:
        mask &= df['model'] == model
    row = df[mask]
    if len(row) == 0:
        return None
    return float(row.iloc[-1]['fps'])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trackers', nargs='+', default=ALL_TRACKERS)
    parser.add_argument('--split', default='train')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--force', action='store_true', help='Pārpalaist pat ja rezultāts jau eksistē')
    parser.add_argument('--model', default='yolov8n', choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'])
    args = parser.parse_args()
    seqs = load_split(args.split)
    if args.limit:
        seqs = seqs[:args.limit]
    print(f'\nSplit    : {args.split}')
    print(f'Modelis  : {args.model}')
    print(f'Secības  : {len(seqs)}')
    print(f'Trackeri : {args.trackers}\n')
    all_rows = []
    for tracker in args.trackers:
        print(f"\n{'=' * 60}")
        print(f'  TRACKER: {tracker.upper()}')
        print(f"{'=' * 60}")
        tracker_rows = []
        for i, seq in enumerate(seqs, 1):
            print(f'\n[{i}/{len(seqs)}] {seq}')
            if not args.eval_only:
                ok = run_tracker(tracker, seq, args.split, model=args.model, force=args.force)
                if not ok:
                    continue
            folder_suffix = '' if args.model == 'yolov8n' else f'_{args.model}'
            res_file = os.path.join(RES_BASE, f'{tracker}{folder_suffix}', f'{seq}.txt')
            if not os.path.exists(res_file):
                print(f'    [IZLAIŽAM] Nav rezultātu faila')
                continue
            try:
                summary, hota, det_a, ass_a, loc_a = evaluate(seq, tracker, split=args.split, silent=True, model=args.model)
                fps = load_fps(tracker, seq, model=args.model)
                row = {'tracker': tracker, 'model': args.model, 'seq': seq, 'HOTA': round(hota * 100, 2), 'DetA': round(np.mean(det_a) * 100, 2), 'AssA': round(np.mean(ass_a) * 100, 2), 'LocA': round(np.mean(loc_a) * 100, 2), 'MOTA': round(float(summary['mota'].iloc[0]) * 100, 2), 'IDF1': round(float(summary['idf1'].iloc[0]) * 100, 2), 'MOTP': round(float(summary['motp'].iloc[0]) * 100, 2), 'IDs': int(summary['num_switches'].iloc[0]), 'FM': int(summary['num_fragmentations'].iloc[0]), 'FP': int(summary['num_false_positives'].iloc[0]), 'FN': int(summary['num_misses'].iloc[0]), 'FPS': round(fps, 2) if fps is not None else None}
                tracker_rows.append(row)
                all_rows.append(row)
                fps_str = f'{fps:.1f}' if fps else 'N/A'
                print(f"    HOTA={row['HOTA']}%  MOTA={row['MOTA']}%  IDF1={row['IDF1']}%  FPS={fps_str}")
            except Exception as e:
                print(f'    [EVAL KĻŪDA] {e}')
                import traceback
                traceback.print_exc()
        if tracker_rows:
            df_t = pd.DataFrame(tracker_rows)
            print(f'\n--- {tracker.upper()} vidējais ({len(df_t)} secības) ---')
            for col in ['HOTA', 'MOTA', 'IDF1']:
                print(f'  {col}: {df_t[col].mean():.2f}%')
            if df_t['FPS'].notna().any():
                print(f"  FPS : {df_t['FPS'].mean():.1f}")
    if not all_rows:
        return
    df = pd.DataFrame(all_rows)
    metric_cols = ['HOTA', 'DetA', 'AssA', 'LocA', 'MOTA', 'IDF1', 'MOTP', 'IDs', 'FM', 'FP', 'FN', 'FPS']
    agg = df.groupby('tracker')[metric_cols].mean().round(2)
    agg = agg.sort_values('HOTA', ascending=False)
    print('\n\n' + '=' * 75)
    print('  GALA KOPSAVILKUMS — vidējais pa visām secībām')
    print('=' * 75)
    print(agg[['HOTA', 'MOTA', 'IDF1', 'FPS', 'IDs', 'FM', 'FP', 'FN']].to_string())
    print('=' * 75)
    model_suffix = '' if args.model == 'yolov8n' else f'_{args.model}'
    detail_path = os.path.join(SUMMARY_DIR, f'summary_{args.split}{model_suffix}.csv')
    final_path = os.path.join(SUMMARY_DIR, f'summary_final{model_suffix}.csv')
    df.to_csv(detail_path, index=False)
    agg.to_csv(final_path)
    print(f'\nDetalizēti  : {detail_path}')
    print(f'Gala tabula : {final_path}')
if __name__ == '__main__':
    main()
