"""Accuracy of saved runs against the dataset's ground truth (not against another run). numpy only.

For each outputs folder (`bench.py run ... --save-outputs`), on every frame it has:
  motion segmentation   per point static / moving vs the ground-truth `sd_labels` of the .npz frame
                        (0 = static, 1 = dynamic), counted over all points of all frames like the paper's metric:
                        IoU = TP / (TP + FP + FN) per class, recall, precision, mIoU of the two classes
  ego-motion            translation error |t_est - t_gt| (cm) and rotation error (deg) of the 4 sweep poses vs
                        `ego_motion_gt`, averaged over sweeps 1..4

The ground truth is read from data/waymo/test/<seq>/<frame>.npz (the Python input frames) with the same crop + ground
removal as the pipeline; frames whose saved points don't match it are skipped and counted.

    python bench.py accuracy results/demo/V0_outputs results/demo/V1_outputs results/demo/V2_outputs
"""
import os

import numpy as np

from tools.compare import frames_of, load_outputs, rot_angle_deg

# crop + ground removal (pcacc_py/configs/waymo/waymo.yaml, pcacc_cpp/include/pcacc/config.hpp)
CROP_XY, CROP_Z_MIN, CROP_Z_MAX, GROUND = 32.0, -2.0, 6.0, 0.04 + 0.3


def load_gt(data_root, frame):
    """'144_0165' -> (points [N,3], sd_labels [N], ego_motion_gt [5,4,4]) after crop + ground removal, or None."""
    seq, fr = frame.split('_', 1)
    path = os.path.join(data_root, 'waymo', 'test', seq, fr + '.npz')
    if not os.path.isfile(path):
        return None
    d = np.load(path, allow_pickle=True)
    raw = d['raw_points']
    keep = ((np.abs(raw[:, 0]) < CROP_XY) & (np.abs(raw[:, 1]) < CROP_XY) & (raw[:, 2] > CROP_Z_MIN) &
            (raw[:, 2] < CROP_Z_MAX) & (raw[:, 2] > GROUND))
    return raw[keep], d['sd_labels'][keep].astype(np.int64), d['ego_motion_gt']


def evaluate(outputs_dir, data_root='data', frames=None):
    """Accumulated confusion counts + ego errors of one run. Returns a dict of metrics."""
    tp = fp = fn = tn = 0
    trans, rot, used, skipped = [], [], 0, 0
    for f in frames if frames is not None else frames_of(outputs_dir):
        out, gt = load_outputs(os.path.join(outputs_dir, f)), load_gt(data_root, f)
        if out is None or gt is None or out['mos_label'] is None or out['points'].shape != gt[0].shape or \
                not np.array_equal(out['points'], gt[0]):
            skipped += 1
            continue
        pred, true = out['mos_label'] == 1, gt[1] == 1
        tp += int((pred & true).sum())
        fp += int((pred & ~true).sum())
        fn += int((~pred & true).sum())
        tn += int((~pred & ~true).sum())
        if out['poses'] is not None:
            p, g = out['poses'], gt[2]
            trans.append(float(np.mean(np.linalg.norm(p[1:, :3, 3] - g[1:, :3, 3], axis=1))) * 100)
            rot.append(float(np.mean([rot_angle_deg(p[t, :3, :3], g[t, :3, :3]) for t in range(1, len(p))])))
        used += 1
    div = lambda a, b: a / b if b else float('nan')
    m = {'frames': used, 'skipped': skipped,
         'dyn_iou': div(tp, tp + fp + fn), 'dyn_recall': div(tp, tp + fn), 'dyn_precision': div(tp, tp + fp),
         'static_iou': div(tn, tn + fn + fp)}
    m['miou'] = (m['dyn_iou'] + m['static_iou']) / 2
    m['ego_trans_cm'] = float(np.mean(trans)) if trans else float('nan')
    m['ego_trans_cm_median'] = float(np.median(trans)) if trans else float('nan')
    m['ego_rot_deg'] = float(np.mean(rot)) if rot else float('nan')
    return m


def print_table(results):
    """results: [(label, metrics)]"""
    print(f'\naccuracy vs ground truth ({results[0][1]["frames"]} frames; moving = dynamic in the dataset labels)')
    print(f'{"run":<8}{"moving IoU":>12}{"recall":>9}{"precision":>11}{"static IoU":>12}{"mIoU":>8}'
          f'{"ego trans":>12}{"ego rot":>10}')
    for label, m in results:
        print(f'{label:<8}{100 * m["dyn_iou"]:>11.2f}%{100 * m["dyn_recall"]:>8.2f}%{100 * m["dyn_precision"]:>10.2f}%'
              f'{100 * m["static_iou"]:>11.2f}%{100 * m["miou"]:>7.2f}%{m["ego_trans_cm"]:>9.2f} cm'
              f'{m["ego_rot_deg"]:>8.3f}°' + (f'   ({m["skipped"]} frames skipped)' if m['skipped'] else ''))
