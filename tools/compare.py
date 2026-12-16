"""Compare the outputs of two runs (e.g. Python V0 vs C++ V1), frame by frame. numpy only.

Works on outputs folders written by `bench.py run ... --save-outputs` (either backend):
<dir>/<seq>_<frame>/{points,poses,mos_label,inst_label,time_indice}.bin (format in tools/binio.py).

Per frame (only frames present in both folders, with identical input points):
  pose_trans_cm    max over the sweeps of |t_a - t_b|                      (ego-motion)
  pose_rot_deg     max over the sweeps of the angle of R_a^T R_b
  mos_agree        fraction of points with the same static / moving label
  moving_a/_b      moving points in each run; only_a / only_b = moving in one run only
  objects_a/_b     number of objects (instance labels > 0)
  inst_ari         adjusted Rand index of the instance labels (partition agreement, numbering-free)
  obj_iou          mean IoU of the objects matched one-to-one (greedy by IoU); unmatched objects count 0
  matched          objects matched with IoU >= 0.5

Used by bench.py (`compare`, `run --compare`), pcacc_py/bench_v0.py (--compare) and tools/viewer.py.
"""
import csv
import os

import numpy as np

from tools.binio import read_bin

FILES = ('points', 'poses', 'mos_label', 'inst_label', 'time_indice', 'rec_points')


def load_outputs(d):
    """One frame folder -> dict of arrays (missing optional files = None). None if there is no points.bin."""
    if not os.path.isfile(os.path.join(d, 'points.bin')):
        return None
    out = {}
    for name in FILES:
        p = os.path.join(d, name + '.bin')
        out[name] = read_bin(p) if os.path.isfile(p) else None
    out['points'] = out['points'][:, :3]
    for name in ('mos_label', 'inst_label', 'time_indice'):      # labels may be stored as float
        if out[name] is not None:
            out[name] = np.rint(out[name]).astype(np.int64).reshape(-1)
    return out


def frames_of(d):
    return sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f, 'points.bin')))


# ----------------------------------------------------------------------------- metrics
def _small_ints(x):
    """True for non-negative integer labels with a small range (object IDs): counted with bincount, not sorting."""
    return x.dtype.kind in 'iu' and len(x) > 0 and int(x.min()) >= 0 and int(x.max()) < 100000


def adjusted_rand(a, b):
    """Adjusted Rand index of two labelings (same value as sklearn.metrics.adjusted_rand_score)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if len(a) < 2:
        return 1.0
    if _small_ints(a) and _small_ints(b):          # O(N) counting; object IDs are 0..K with K ~ 10-100
        nb = int(b.max()) + 1
        nij = np.bincount(a.astype(np.int64) * nb + b, minlength=1).astype(np.float64)
        na, nbv = np.bincount(a).astype(np.float64), np.bincount(b).astype(np.float64)
    else:
        _, ai = np.unique(a, return_inverse=True)
        _, bi = np.unique(b, return_inverse=True)
        nij = np.unique(ai.astype(np.int64) * (bi.max() + 1) + bi, return_counts=True)[1].astype(np.float64)
        na, nbv = np.bincount(ai).astype(np.float64), np.bincount(bi).astype(np.float64)
    c2 = lambda x: x * (x - 1) / 2
    sij, sa, sb = c2(nij).sum(), c2(na).sum(), c2(nbv).sum()
    expected, max_index = sa * sb / c2(float(len(a))), (sa + sb) / 2
    return 1.0 if max_index == expected else float((sij - expected) / (max_index - expected))


def match_objects(inst_a, inst_b):
    """One-to-one matching of the objects of two runs, greedy by IoU over the points.
    Returns (pairs [(label_a, label_b, iou)], labels_a, labels_b)."""
    inst_a, inst_b = np.asarray(inst_a).astype(np.int64), np.asarray(inst_b).astype(np.int64)
    size_a = np.bincount(inst_a[inst_a > 0], minlength=1) if (inst_a > 0).any() else np.zeros(1, np.int64)
    size_b = np.bincount(inst_b[inst_b > 0], minlength=1) if (inst_b > 0).any() else np.zeros(1, np.int64)
    la, lb = np.nonzero(size_a)[0], np.nonzero(size_b)[0]
    if len(la) == 0 or len(lb) == 0:
        return [], la, lb
    both = (inst_a > 0) & (inst_b > 0)
    nb = len(size_b)
    counts = np.bincount(inst_a[both] * nb + inst_b[both], minlength=1)
    keys = np.nonzero(counts)[0]
    inter = counts[keys].astype(np.float64)
    ka, kb = keys // nb, keys % nb
    iou = inter / (size_a[ka] + size_b[kb] - inter)
    pairs, used_a, used_b = [], set(), set()
    for i in np.argsort(-iou, kind='stable'):
        if ka[i] in used_a or kb[i] in used_b:
            continue
        used_a.add(ka[i])
        used_b.add(kb[i])
        pairs.append((int(ka[i]), int(kb[i]), float(iou[i])))
    return pairs, la, lb


def object_agreement(inst_a, inst_b):
    """Per point: True where both runs put the point in matched objects (or both in no object)."""
    pairs, _, _ = match_objects(inst_a, inst_b)
    mapped = np.full(int(inst_a.max(initial=0)) + 1, -1, dtype=np.int64)   # object of a -> matched object of b
    mapped[0] = 0
    for a, b, _ in pairs:
        mapped[a] = b
    return mapped[inst_a] == inst_b


def rot_angle_deg(ra, rb):
    c = (np.trace(ra.T @ rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def frame_metrics(a, b):
    """Metrics of one frame; a / b = dicts from load_outputs()."""
    if a['points'].shape != b['points'].shape or not np.array_equal(a['points'], b['points']):
        return {'input_match': 0, 'n_points_a': len(a['points']), 'n_points_b': len(b['points'])}
    m: dict[str, float] = {'input_match': 1, 'n_points': len(a['points'])}
    pa, pb = a['poses'], b['poses']
    if pa is not None and pb is not None:
        m['pose_trans_cm'] = float(np.abs(pa[:, :3, 3] - pb[:, :3, 3]).max() * 100)
        m['pose_rot_deg'] = max(rot_angle_deg(pa[t, :3, :3], pb[t, :3, :3]) for t in range(len(pa)))
    ma, mb = a['mos_label'], b['mos_label']
    if ma is not None and mb is not None:
        m['mos_agree'] = float((ma == mb).mean())
        m['moving_a'], m['moving_b'] = int((ma == 1).sum()), int((mb == 1).sum())
        m['only_a'], m['only_b'] = int(((ma == 1) & (mb != 1)).sum()), int(((mb == 1) & (ma != 1)).sum())
    ia, ib = a['inst_label'], b['inst_label']
    if ia is not None and ib is not None:
        pairs, la, lb = match_objects(ia, ib)
        m['objects_a'], m['objects_b'] = len(la), len(lb)
        m['inst_ari'] = adjusted_rand(ia, ib)
        n_obj = max(len(la), len(lb))
        m['obj_iou'] = float(sum(p[2] for p in pairs) / n_obj) if n_obj else 1.0
        m['matched'] = sum(p[2] >= 0.5 for p in pairs)
    return m


def compare_dirs(dir_a, dir_b, frames=None):
    """Per-frame metrics for the frames present in both folders: list of dicts with a 'frame' key."""
    common = sorted(set(frames_of(dir_a)) & set(frames_of(dir_b)))
    if frames is not None:
        common = [f for f in common if f in set(frames)]
    rows = []
    for f in common:
        a, b = load_outputs(os.path.join(dir_a, f)), load_outputs(os.path.join(dir_b, f))
        rows.append({'frame': f, **frame_metrics(a, b)})
    return rows


# ----------------------------------------------------------------------------- report
def _stat(rows, k, fn):
    v = [r[k] for r in rows if k in r]
    return fn(v) if v else float('nan')


def print_report(rows, label_a='A', label_b='B', per_frame=False):
    ok = [r for r in rows if r.get('input_match')]
    bad = len(rows) - len(ok)
    print(f'\n{label_a} vs {label_b}: {len(rows)} common frames'
          + (f', {bad} with different input points (skipped)' if bad else ''))
    if not ok:
        return
    if per_frame:
        hdr = f'{"frame":<10}{"pose cm":>9}{"rot deg":>9}{"mos %":>9}{"moving A/B":>17}{"only A/B":>13}' \
              f'{"objects A/B":>13}{"ARI":>8}{"obj IoU":>9}'
        print(hdr)
        for r in ok:
            print(f'{r["frame"]:<10}{r.get("pose_trans_cm", float("nan")):>9.3f}{r.get("pose_rot_deg", float("nan")):>9.4f}'
                  f'{100 * r.get("mos_agree", float("nan")):>9.3f}'
                  f'{str(r.get("moving_a", "")) + "/" + str(r.get("moving_b", "")):>17}'
                  f'{str(r.get("only_a", "")) + "/" + str(r.get("only_b", "")):>13}'
                  f'{str(r.get("objects_a", "")) + "/" + str(r.get("objects_b", "")):>13}'
                  f'{r.get("inst_ari", float("nan")):>8.4f}{r.get("obj_iou", float("nan")):>9.4f}')
    print(f'  ego pose translation diff   max {_stat(ok, "pose_trans_cm", max):.4f} cm, '
          f'median {_stat(ok, "pose_trans_cm", np.median):.4f} cm')
    print(f'  ego pose rotation diff      max {_stat(ok, "pose_rot_deg", max):.4f} deg')
    print(f'  static/moving agreement     min {100 * _stat(ok, "mos_agree", min):.3f} %, '
          f'mean {100 * _stat(ok, "mos_agree", np.mean):.3f} %   '
          f'(moving only in {label_a}: {int(_stat(ok, "only_a", sum))}, only in {label_b}: {int(_stat(ok, "only_b", sum))} points)')
    print(f'  instance ARI                min {_stat(ok, "inst_ari", min):.4f}, mean {_stat(ok, "inst_ari", np.mean):.4f}')
    print(f'  matched-object IoU          min {_stat(ok, "obj_iou", min):.4f}, mean {_stat(ok, "obj_iou", np.mean):.4f}   '
          f'(objects {int(_stat(ok, "objects_a", sum))} in {label_a}, {int(_stat(ok, "objects_b", sum))} in {label_b})')
    worst = sorted(ok, key=lambda r: r.get('mos_agree', 1.0))[:3]
    if worst and worst[0].get('mos_agree', 1.0) < 1.0:
        print('  lowest static/moving agreement: ' +
              ', '.join(f'{r["frame"]} ({100 * r["mos_agree"]:.2f} %)' for r in worst))


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path}')
