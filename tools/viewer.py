"""Benchmark viewer: segmented point clouds + per-stage timing, frame by frame.

Native Open3D window. Left: the point cloud of the current frame, colored by the pipeline's
output (static / moving + object ID, sweep index) or by the difference to another run (static /
moving labels, objects after one-to-one matching); optionally two runs side by side with linked
cameras (e.g. Python V0 | C++ V1). Right: frame controls, frame statistics, the comparison metrics
of the frame (tools/compare.py) and two timing charts (per-stage ms for this frame, e2e over all
frames with the current frame marked).

It only reads files, so any implementation that writes the same formats can be viewed and
compared side by side (Python V0, the C++/CUDA variants V1..V5, laptop or Jetson):

  outputs dir   <dir>/<seq>_<frame>/ with binio .bin files (format in tools/binio.py)
                  points.bin       float32 [N, 3]   input points after crop + ground removal
                  mos_label.bin    int32   [N]      0 = static, 1 = moving
                  inst_label.bin   int32   [N]      0 = no object, 1..K = object ID
                  poses.bin        float32 [T,4,4]  estimated ego poses, sweep t -> anchor
                  time_indice.bin  int32   [N]      sweep index 0..T-1 (optional: enables the
                                                    "sweep" coloring and ego compensation)
                  rec_points.bin   float32 [N, 3]   optional: accumulated point cloud, i.e. every
                                                    sweep in the anchor frame with ego motion AND
                                                    each object's own motion (TubeNet) undone;
                                                    without it moving objects stay smeared
  timing CSV    benchmark CSV, schema variant,device,precision,frame,pass,stage,ms,n_points,
                n_pillars,n_fg_points (frame '000/0005' matches outputs folder '000_0005');
                the median over passes is shown.

Examples:
    python bench.py view                                     # all results/*_outputs + results/*.csv
    python bench.py view results/V0_outputs results/V1_outputs --side-by-side --color motion_diff
    python tools/viewer.py --outputs results/V0_outputs results/V1_outputs --csv results/V*.csv
    python tools/viewer.py --screenshot shot.png --frame 10  # render one frame to PNG and exit

Keys (3D view focused): Left/Right = previous/next frame, Space = play/pause.
"""
import argparse, csv, glob, os, statistics, sys, time, traceback
from typing import Any
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o3d
import open3d.visualization.gui as gui  # pyright: ignore[reportMissingImports]  (compiled module, no stubs)
import open3d.visualization.rendering as rendering  # pyright: ignore[reportMissingImports]
from matplotlib.patches import Rectangle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from tools.binio import read_bin  # noqa: E402
from tools.compare import frame_metrics, frames_of, load_outputs, match_objects, object_agreement  # noqa: E402
STAGES = ['preprocess', 'voxelize', 'h2d', 'pillar_enc', 'backbone', 'ego_motion', 'motion_seg', 'cluster']

# categorical palette (dark-surface steps), fixed order: one hue per stage / per run / per object
HUES = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#0ca30c', '#9085e9', '#e66767']
SURFACE, INK, INK2, GRID = '#1a1a19', '#f0efec', '#c3c2b7', '#3a3a38'
STATIC_RGB = np.array([0.45, 0.45, 0.43])
MOVING_NO_ID_RGB = np.array([1.0, 1.0, 1.0])     # moving but dropped by clustering (< 15 points)
# difference modes: agreement is dimmed, disagreement is bright, drawn larger and boxed
DIFF_RGB = np.array([1.00, 0.22, 0.20])          # moving only in the selected run / object mismatch
OTHER_RGB = np.array([0.20, 0.55, 1.00])         # moving only in the other run
AGREE_RGB = np.array([0.10, 0.80, 0.50])         # box around an object both runs agree on
DIFF_MODES = ('motion_diff', 'object_diff')


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])


HUES_RGB = np.stack([hex_rgb(h) for h in HUES])


# ----------------------------------------------------------------------------- data
class OutputsRun:
    """One outputs directory (one implementation's per-frame results)."""

    def __init__(self, path):
        self.path = path.rstrip('/')
        self.label = os.path.basename(self.path).removesuffix('_outputs') or self.path
        self.frames = frames_of(self.path)
        self._cache = {}

    def load(self, frame):
        if frame not in self._cache:
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[frame] = load_outputs(os.path.join(self.path, frame))
        return self._cache[frame]


class TimingRun:
    """One (variant, precision, device) group from the benchmark CSVs."""

    def __init__(self, key):
        self.variant, self.precision, self.device = key
        dev = self.device.replace('NVIDIA ', '').replace('GeForce ', '')
        self.label = f'{self.variant} {self.precision} | {dev}'
        self.short = f'{self.variant} {self.precision}'
        self.ms = defaultdict(lambda: defaultdict(list))    # frame -> stage -> [ms over passes]
        self.sizes = {}                                     # frame -> (n_points, n_pillars, n_fg)

    def stage_ms(self, frame, stage):
        v = self.ms.get(frame, {}).get(stage)
        return statistics.median(v) if v else None


def load_timing(paths):
    runs = {}
    for p in paths:
        with open(p, newline='') as fh:
            rd = csv.DictReader(fh)
            if not {'variant', 'precision', 'device', 'frame', 'stage', 'ms'} <= set(rd.fieldnames or []):
                continue                    # not a timing CSV (e.g. results/compare_*.csv from bench.py compare)
            for r in rd:
                key = (r['variant'], r['precision'], r['device'])
                run = runs.setdefault(key, TimingRun(key))
                fid = r['frame'].replace('/', '_')
                run.ms[fid][r['stage']].append(float(r['ms']))
                run.sizes[fid] = (int(r['n_points']), int(r['n_pillars']), int(r['n_fg_points']))
    return [runs[k] for k in sorted(runs)]


# ----------------------------------------------------------------------------- coloring
def static_shade(z):
    """Static points: light gray, brighter with height, so the scene reads (walls, poles, cars vs. low clutter)."""
    g = 0.42 + 0.40 * np.clip((np.asarray(z) - 0.3) / 2.5, 0.0, 1.0)
    return np.repeat(g[:, None], 3, axis=1) * np.array([1.0, 1.0, 0.97])


def aligned_labels(inst, ref_inst):
    """Object IDs renumbered to the matching object of another run (same colors on both sides); unmatched objects
    get IDs after the other run's."""
    pairs, la, _ = match_objects(inst, ref_inst)
    lut = np.zeros(int(inst.max(initial=0)) + 1, dtype=np.int64)
    nxt = int(ref_inst.max(initial=0)) + 1
    matched = {a: b for a, b, _ in pairs}
    for a in la:
        lut[a] = matched.get(int(a), 0) or nxt
        nxt += int(a) not in matched
    return lut[inst]


def segmentation_colors(data, align=None):
    """Static = height-shaded gray, moving = white, objects = one hue per object ID (with align: the ID of the
    matching object in that run, so both views of a side-by-side comparison use the same colors)."""
    mos, inst = data['mos_label'], data['inst_label']
    if inst is not None and align is not None and align['inst_label'] is not None and same_input(data, align):
        inst = aligned_labels(inst, align['inst_label'])
    col = static_shade(data['points'][:, 2])
    if mos is not None:
        col[mos == 1] = MOVING_NO_ID_RGB
    if inst is not None:
        m = inst > 0
        col[m] = HUES_RGB[(inst[m] - 1) % len(HUES_RGB)] * object_shade(data['points'][m, 2])
    return col


def object_shade(z):
    """Brightness 0.45 (ground) .. 1.0 (roof) over the object's height: shows its shape instead of a flat blob."""
    z = np.asarray(z, dtype=np.float64)
    if len(z) == 0:
        return np.ones((0, 1))
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    return (0.45 + 0.55 * np.clip((z - lo) / max(hi - lo, 0.3), 0.0, 1.0))[:, None]


def colorize(data, mode, other=None, align=None):
    n = len(data['points'])
    if mode == 'segmentation' and align is not None:
        return segmentation_colors(data, align)
    mos, inst, t = data['mos_label'], data['inst_label'], data['time_indice']
    col = static_shade(data['points'][:, 2]) if n else np.tile(STATIC_RGB, (n, 1))
    if mode == 'segmentation' and mos is not None:
        col[mos == 1] = MOVING_NO_ID_RGB
        if inst is not None:
            m = inst > 0
            col[m] = HUES_RGB[(inst[m] - 1) % len(HUES_RGB)]
    elif mode == 'motion' and mos is not None:
        col[mos == 1] = HUES_RGB[1]
    elif mode == 'sweep' and t is not None:
        tmax = max(int(t.max()), 1)
        ramp = np.stack([hex_rgb('#cde2fb'), hex_rgb('#104281')])       # anchor = light
        a = (t / tmax)[:, None]
        col = ramp[0] * (1 - a) + ramp[1] * a
    elif mode in DIFF_MODES:
        col = segmentation_colors(data, align)       # context as in the segmentation view; differences on top
        if other is not None and same_input(data, other):
            if mode == 'motion_diff' and mos is not None and other['mos_label'] is not None:
                a, b = mos == 1, other['mos_label'] == 1
                if align is not None:            # right view of a side by side: colors name the run, not the side
                    a, b = b, a
                col[a & ~b] = DIFF_RGB           # moving only in the selected (left) run
                col[b & ~a] = OTHER_RGB          # moving only in the other (right) run
            elif mode == 'object_diff' and inst is not None and other['inst_label'] is not None:
                col[~object_agreement(inst, other['inst_label'])] = DIFF_RGB
    return col


def diff_mask(data, other, mode):
    """Points where the two runs disagree (static/moving label, or object after matching); None if not comparable."""
    if mode not in DIFF_MODES or other is None or not same_input(data, other):
        return None
    if mode == 'motion_diff' and data['mos_label'] is not None and other['mos_label'] is not None:
        return (data['mos_label'] == 1) != (other['mos_label'] == 1)
    if mode == 'object_diff' and data['inst_label'] is not None and other['inst_label'] is not None:
        return ~object_agreement(data['inst_label'], other['inst_label'])
    return None


def _boxes(groups, color, pad=0.6, min_size=3.0):
    """One LineSet with an axis-aligned box around each point group."""
    ls = o3d.geometry.LineSet()
    for g in groups:
        lo, hi = g.min(0) - pad, g.max(0) + pad
        grow = np.maximum(min_size - (hi - lo), 0) / 2               # tiny groups still get a visible box
        box = o3d.geometry.AxisAlignedBoundingBox(lo - grow, hi + grow)
        ls += o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
    ls.paint_uniform_color(color)
    return ls


def diff_groups(pts, cell=1.5, max_groups=40):
    """Disagreeing points grouped for the red boxes: points snapped to a `cell` m grid in xy, neighbouring occupied
    cells (8-connected) form one group; the `max_groups` largest groups are returned. Fast on any number of points
    (open3d's cluster_dbscan took ~7 s per view on 57k points and froze the window)."""
    if len(pts) == 0:
        return []
    keys = np.floor(pts[:, :2] / cell).astype(np.int64)
    cells, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(cells)}
    label = np.full(len(cells), -1, dtype=np.int64)
    n = 0
    for start in range(len(cells)):                 # flood fill over cells (hundreds), not over points
        if label[start] >= 0:
            continue
        label[start], stack = n, [start]
        while stack:
            cx, cy = cells[stack.pop()]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = index.get((int(cx) + dx, int(cy) + dy))
                    if j is not None and label[j] < 0:
                        label[j] = n
                        stack.append(j)
        n += 1
    point_label = label[inverse]
    sizes = np.bincount(point_label, minlength=n)
    return [pts[point_label == k] for k in np.argsort(-sizes)[:max_groups]]


def comparable(data, other, placement):
    """Both runs must be drawn with the same geometry to compare them. With identical input points, a run without
    TubeNet (C++) is drawn at the other run's accumulated positions (rec_points): same crisp cloud on both sides,
    only the labels differ. Returns (data to draw, placement, note or None)."""
    if placement != 'accumulated' or other is None or data is None:
        return data, placement, None
    if data.get('rec_points') is not None and other.get('rec_points') is not None:
        return data, placement, None
    donor = data.get('rec_points') if data.get('rec_points') is not None else other.get('rec_points')
    if donor is not None and same_input(data, other) and len(donor) == len(data['points']):
        return {**data, 'rec_points': donor}, placement, 'both runs drawn at the TubeNet positions of the run that has them'
    return data, 'ego', 'drawn ego-motion compensated in both runs (moving objects smeared)'


def same_input(a, b):
    return b is not None and a is not None and a['points'].shape == b['points'].shape and \
        np.array_equal(a['points'], b['points'])


def compensated(data):
    """Points of every sweep moved into the anchor frame with the estimated poses."""
    pts, poses, t = data['points'], data['poses'], data['time_indice']
    if poses is None or t is None:
        return pts
    R, tr = poses[t, :3, :3], poses[t, :3, 3]
    return np.einsum('nij,nj->ni', R, pts) + tr


# how the points of the 5 sweeps are placed
PLACEMENTS = [('Accumulated (ego + object motion)', 'accumulated'),
              ('Ego-motion compensated only (moving objects smeared)', 'ego'),
              ('Raw (sensor frame of each sweep)', 'raw')]


def placed_points(data, placement):
    """Points to draw. 'accumulated' = the pipeline's final point cloud (rec_points: ego motion and,
    for every detected object, its own motion undone by TubeNet), falling back to ego-only
    compensation when a run has no rec_points.bin."""
    if placement == 'accumulated' and data.get('rec_points') is not None and len(data['rec_points']) == len(data['points']):
        return data['rec_points'][:, :3]
    if placement == 'raw':
        return data['points']
    return compensated(data)


def geometries(data, other, mode, placement, anchor_only=False, align=None):
    """What to draw for one run: [(name, geometry, kind)] with kind 'points' | 'big_points' | 'lines', and the
    placed points. Difference modes add the disagreeing points again as large points plus a red box per group,
    and (objects) a green box around every object both runs agree on."""
    pts = placed_points(data, placement)
    col = colorize(data, mode, other, align)
    keep = np.ones(len(pts), bool)
    if anchor_only and data['time_indice'] is not None:
        keep = data['time_indice'] == 0

    def cloud(m):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[m].astype(np.float64)))
        pcd.colors = o3d.utility.Vector3dVector(np.power(col[m], 2.2))   # sRGB -> linear
        return pcd

    out: list[tuple[str, Any, str]] = [('pcd', cloud(keep), 'points')]
    if data['poses'] is not None and placement != 'raw':
        origins = data['poses'][:, :3, 3].astype(np.float64)
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(origins),
                                  o3d.utility.Vector2iVector([[k, k + 1] for k in range(len(origins) - 1)]))
        ls.paint_uniform_color([1.0, 1.0, 1.0])
        out.append(('traj', ls, 'lines'))
    diff = diff_mask(data, other, mode)
    if diff is not None:
        if mode == 'object_diff' and data['inst_label'] is not None:
            inst = data['inst_label']
            agree_obj = [pts[keep & (inst == k)] for k in np.unique(inst[(inst > 0) & ~diff])]
            out.append(('obj_boxes', _boxes([g for g in agree_obj if len(g)], AGREE_RGB, pad=0.2), 'lines'))
        hl = diff & keep
        if hl.any():
            out.append(('diff', cloud(hl), 'big_points'))
            out.append(('diff_boxes', _boxes(diff_groups(pts[hl]), DIFF_RGB), 'lines'))
    return out, pts


def bev_camera(pts, aspect, fov_deg=60.0):
    """Bird's-eye camera (center, eye, up) that fits the xy extent of the points into a view of this aspect."""
    if pts is None or len(pts) == 0:
        lo, hi = np.array([-36.0, -36.0]), np.array([36.0, 36.0])
    else:
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)       # the whole cloud (already cropped to +-32 m per sweep)
    c = (lo + hi) / 2
    half_h = max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 / max(aspect, 1e-3)) * 1.08 + 1.0
    z = half_h / np.tan(np.radians(fov_deg / 2))
    center = np.array([c[0], c[1], 0.0], dtype=np.float32)
    return center, center + np.array([0, 0, z], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32)


def persp_camera(pts):
    center, eye, up = bev_camera(pts, 1.0)
    d = float(eye[2])
    return center, center + np.array([-0.40, -0.21, 0.32], dtype=np.float32) * d, np.array([0, 0, 1], dtype=np.float32)


def safe(default=None):
    """For GUI callbacks: an exception is printed and the window keeps running (otherwise it escapes the Open3D
    event loop and ends the program, e.g. in the middle of a presentation)."""
    def wrap(fn):
        def inner(*a, **k):
            try:
                return fn(*a, **k)
            except Exception:
                traceback.print_exc()
                return default() if callable(default) else default
        inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
        return inner
    return wrap


def exit_now():
    """Window closed: leave right away. Open3D 0.20's own shutdown crashes on this system (Bus error / segfault in
    the renderer teardown, also with the original single-view viewer); there is nothing to save, so skip it."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def select_frames(outputs, timing, common):
    if common and outputs:          # only frames every outputs folder has (for comparisons)
        return sorted(set.intersection(*(set(o.frames) for o in outputs)))
    fr = set()
    for o in outputs:
        fr.update(o.frames)
    for t in timing:
        fr.update(t.ms.keys())
    return sorted(fr)


# ----------------------------------------------------------------------------- charts
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_to_rgb(fig):
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


RUN_COLORS = {'V0': '#e0703a', 'V1': '#3987e5', 'V2': '#1bb37f', 'V3': '#d4a017', 'V4': '#9085e9', 'V5': '#d55181'}


def run_color(label, k=0):
    return RUN_COLORS.get(label, HUES[k % len(HUES)])


def run_name(label, tr):
    if label == 'V0':
        return 'V0 Python'
    return f'{label} C++ {tr.precision.upper()}' if tr is not None else label


def chart_runs(outputs, timing, frames):
    """[(label, TimingRun)] to chart: one per outputs folder shown (V0: the TF32 speed run), else every timing run."""
    if outputs:
        rows = [(o.label, timing_for(o.label, timing, frames)) for o in outputs]
        return [(lab, tr) for lab, tr in rows if tr is not None]
    return [(t.variant, t) for t in timing]


def _font(h_px, k=1.0):
    """Font size (pt at dpi 100) that scales with the chart height, readable on a projector."""
    return max(8.0, min(22.0, h_px / 24.0)) * k


def speed_chart(rows, frames, w_px, h_px):
    """Median latency per stage of each run as stacked bars, labelled with total ms, FPS and speedup vs V0."""
    dpi = 100
    fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=SURFACE)
    _style(ax)
    f = _font(h_px)
    if not rows:
        ax.text(0.5, 0.5, 'no timing CSV for these runs', color=INK2, ha='center', va='center', fontsize=f,
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return fig_to_rgb(fig)
    base = next((median_e2e(tr, frames) for lab, tr in rows if lab == 'V0'), None)
    totals = []
    for y, (lab, tr) in enumerate(rows):
        left = 0.0
        for i, st in enumerate(STAGES):
            v = [tr.stage_ms(fr, st) for fr in frames]
            v = [x for x in v if x]
            if not v:
                continue
            ms = statistics.median(v)
            ax.barh(y, ms, left=left, height=0.62, color=HUES[i], edgecolor=SURFACE, linewidth=1.0)
            left += ms
        e2e = median_e2e(tr, frames) or left
        totals.append(e2e)
        ax.text(left, y, f'  {e2e:.1f} ms  ({1000 / e2e:.0f} FPS)', va='center', color=INK, fontsize=f)
    names = [run_name(lab, tr) + (f'\n{base / (median_e2e(tr, frames) or 1):.1f}x faster' if base and lab != 'V0' else '')
             for lab, tr in rows]
    ax.set_yticks(range(len(rows)), names, fontsize=f * 1.05, linespacing=1.3)
    for t, (lab, _) in zip(ax.get_yticklabels(), rows):
        t.set_color(run_color(lab)); t.set_fontweight('bold')
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) * 1.55)
    ax.tick_params(axis='x', labelsize=f * 0.8)
    ax.set_xlabel(f'milliseconds per frame (median over {len(frames)} frames)', color=INK2, fontsize=f * 0.85)
    ax.set_title('Where the time goes: latency per stage', color=INK, fontsize=f * 1.1, loc='left', pad=f * 4.4)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in HUES[:len(STAGES)]]
    ax.legend(handles, STAGES, ncol=4, fontsize=f * 0.72, frameon=False, labelcolor=INK2,
              loc='lower left', bbox_to_anchor=(0, 1.0), handlelength=1.0, columnspacing=0.9, borderaxespad=0.2)
    fig.tight_layout(pad=0.6)
    return fig_to_rgb(fig)


class FramesChart:
    """End-to-end latency of every frame, one line per run (labelled at the right end), the drives marked. Rendered
    once per size with matplotlib; the current-frame marker (dotted line + dots) is painted onto a copy of that image,
    so stepping through frames costs a few ms instead of a matplotlib redraw."""

    def __init__(self, rows, frames, w_px, h_px):
        self.frames, self.dots = frames, []                 # dots: per run [(x_px, y_px) or None per frame], color
        dpi = 100
        fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=SURFACE)
        _style(ax)
        f = _font(h_px)
        self.radius = max(3, int(f * 0.45))
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.grid(axis='x', visible=False)
        top, series = 1.0, []
        for k, (lab, tr) in enumerate(rows):
            ys = [tr.stage_ms(fr, 'e2e') for fr in frames]
            xs = [i for i, v in enumerate(ys) if v is not None]
            if not xs:
                continue
            c = run_color(lab, k)
            vals = [ys[i] for i in xs]
            top = max(top, max(vals))
            ax.plot(xs, vals, color=c, linewidth=2.6)
            ax.text(xs[-1] + 0.4 + 0.015 * len(frames), vals[-1], f'{run_name(lab, tr)}', color=c, fontsize=f * 0.85,
                    va='center', fontweight='bold')
            series.append((ys, c))
        seqs = [fr.split('_')[0] for fr in frames]          # '000_0005' -> drive (sequence) '000'
        starts = [i for i in range(len(seqs)) if i == 0 or seqs[i] != seqs[i - 1]]
        if len(starts) > 1:
            for i in starts:
                if i:
                    ax.axvline(i - 0.5, color=GRID, linewidth=1.2)
                ax.text(i + 0.5, 1.0, f'seq {seqs[i]}', transform=ax.get_xaxis_transform(), color=INK2,
                        fontsize=f * 0.65, va='top')
        ax.set_xlim(-0.5, max(len(frames) - 1, 1) * 1.28)
        ax.set_ylim(0, top * 1.08)
        ax.tick_params(labelsize=f * 0.8)
        ax.set_xlabel('frame', color=INK2, fontsize=f * 0.85)
        ax.set_ylabel('ms', color=INK2, fontsize=f * 0.85)
        ax.set_title('Latency of every frame (dot = current frame)', color=INK, fontsize=f * 1.1, loc='left')
        fig.tight_layout(pad=0.6)
        fig.canvas.draw()
        H = fig.canvas.get_width_height()[1]
        to_px = lambda x, y: tuple(int(round(v)) for v in ax.transData.transform((x, y)))
        for ys, c in series:
            pts = []
            for i, y in enumerate(ys):
                if y is None:
                    pts.append(None)
                else:
                    px, py = to_px(i, y)
                    pts.append((px, H - py))
            self.dots.append((pts, (hex_rgb(c) * 255).astype(np.uint8)))
        _, y0 = to_px(0, 0)
        _, y1 = to_px(0, top * 1.08)
        self.y_range = (H - y1, H - y0)
        self.x_of = [to_px(i, 0)[0] for i in range(len(frames))]
        self.base = fig_to_rgb(fig)

    def image(self, frame):
        img = self.base.copy()
        if frame not in self.frames:
            return img
        i = self.frames.index(frame)
        h, w = img.shape[:2]
        x = min(max(self.x_of[i], 0), w - 1)
        ya, yb = max(self.y_range[0], 0), min(self.y_range[1], h)
        img[ya:yb:6, max(x - 1, 0):x + 1] = (hex_rgb(INK2) * 255).astype(np.uint8)       # dotted vertical line
        r = self.radius
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = yy ** 2 + xx ** 2 <= r * r
        for pts, color in self.dots:
            if pts[i] is None:
                continue
            px, py = pts[i]
            y_lo, y_hi, x_lo, x_hi = py - r, py + r + 1, px - r, px + r + 1
            if y_lo < 0 or x_lo < 0 or y_hi > h or x_hi > w:
                continue
            patch = img[y_lo:y_hi, x_lo:x_hi]
            patch[disk] = color
        return img


def frames_chart(rows, frames, frame, w_px, h_px):
    """One-off rendering (screenshots): the chart with the current frame marked."""
    return FramesChart(rows, frames, w_px, h_px).image(frame)


# ----------------------------------------------------------------------------- window
MAX_VIEWS = 3


def view_runs(n_outputs, run_i, other_i, side_by_side):
    """Indices of the runs shown next to each other: the selected run, the 'other run', then the rest."""
    if not side_by_side or n_outputs < 2:
        return [run_i]
    return ([run_i, other_i] + [k for k in range(n_outputs) if k not in (run_i, other_i)])[:MAX_VIEWS]


def timing_for(label, timing, frames):
    """The timing run of an outputs folder (same variant name): the one covering most of the shown frames,
    TF32 first for V0 (PyTorch's default, the reference for speedups)."""
    runs = [t for t in timing if t.variant == label]
    fs = set(frames)
    return max(runs, key=lambda t: (len(fs & set(t.ms)), t.precision == 'tf32'), default=None)


def median_e2e(trun, frames):
    v = [trun.stage_ms(f, 'e2e') for f in frames]
    v = [x for x in v if x]
    return statistics.median(v) if v else None


def header_text(label, data, ref_label, ref_data, frame, timing, frames):
    """Overlay of one view: which implementation, its speed (this frame, median, FPS, speedup vs V0) and how
    many of its labels agree with the reference run."""
    tr = timing_for(label, timing, frames)
    what = 'Python (original)' if label == 'V0' else 'C++ TensorRT' + (f' {tr.precision.upper()}' if tr else '')
    lines = [f'{label}  {what}']
    if tr is not None:
        med, now = median_e2e(tr, frames), tr.stage_ms(frame, 'e2e')
        base = timing_for('V0', timing, frames)
        base_med = median_e2e(base, frames) if base is not None else None
        if med:
            lines.append(f'median {med:.1f} ms  ({1000 / med:.1f} FPS)')
        lines.append(f'this frame {now:.1f} ms' if now else 'this frame: no timing')
        if med and base_med and label != 'V0':
            lines.append(f'{base_med / med:.1f}x faster than V0')
    else:
        lines.append('no timing CSV for this run')
    if data is None:
        lines.append('no outputs for this frame')
    elif ref_data is not None and ref_label != label:
        m = frame_metrics(data, ref_data)
        if m['input_match'] and 'mos_agree' in m:
            lines.append(f'labels vs {ref_label}: {100 * m["mos_agree"]:.2f} % same')
            lines.append(f'{int(m["only_a"] + m["only_b"])} points differ, ARI {m["inst_ari"]:.3f}')
            lines.append(f'objects {int(m["objects_a"])} ({ref_label}: {int(m["objects_b"])}), pose {m["pose_trans_cm"]:.1f} cm')
    return '\n'.join(lines)


class Viewer:
    MODES = [('Segmentation (static / object ID)', 'segmentation'), ('Motion (static / moving)', 'motion'),
             ('Sweep index (time)', 'sweep'), ('Difference vs other run: static / moving', 'motion_diff'),
             ('Difference vs other run: objects', 'object_diff')]

    def __init__(self, outputs, timing, start=0, point_size=3.0, side_by_side=False, other=1, common=False):
        self.outputs, self.timing = outputs, timing
        self.frames = select_frames(outputs, timing, common)
        if not self.frames:
            raise SystemExit('no frames to show' + (' in common' if common else ''))
        self.idx = min(max(start, 0), len(self.frames) - 1)
        self.run_i, self.other_i, self.mode = 0, min(max(other, 0), max(len(outputs) - 1, 0)), 'segmentation'
        self.placement, self.anchor_only = 'accumulated', False
        self.playing, self.play_fps, self._last_tick = False, 5.0, 0.0
        self.point_size = point_size
        self._camera_set = False
        self.side_by_side = side_by_side and len(outputs) > 1
        self._active_view, self._synced_mat = 0, None     # camera link of the side-by-side views

        app = gui.Application.instance
        n_views = len(view_runs(len(outputs), 0, min(1, max(len(outputs) - 1, 0)), self.side_by_side))
        # each 3D view needs ~420 px for its header (the window manager clamps this to the screen)
        self.win = app.create_window('PCAccumulation: Python vs C++ viewer', 1300 + 520 * n_views, 1100)
        w, em = self.win, self.win.theme.font_size

        self.views, self.headers = [], []          # [0] = selected run, [1] = other run (side by side)
        for k in range(MAX_VIEWS):
            sw = gui.SceneWidget()
            sw.scene = rendering.Open3DScene(w.renderer)
            sw.scene.set_background([0.07, 0.07, 0.07, 1.0])
            sw.scene.show_axes(False)
            sw.set_on_key(self._on_key)
            sw.set_on_mouse(lambda e, k=k: self._on_mouse(k, e))
            hdr = gui.Label('')
            hdr.background_color = gui.Color(0.0, 0.0, 0.0, 0.55)
            self.views.append(sw)
            self.headers.append(hdr)
        self.scene = self.views[0]
        self.mat = rendering.MaterialRecord()
        self.mat.shader = 'defaultUnlit'
        self.mat.point_size = point_size * w.scaling
        self.big_mat = rendering.MaterialRecord()          # disagreeing points: drawn 4x larger
        self.big_mat.shader = 'defaultUnlit'
        self.big_mat.point_size = 4 * point_size * w.scaling
        self.line_mat = rendering.MaterialRecord()
        self.line_mat.shader = 'unlitLine'
        self.line_mat.line_width = 2 * w.scaling
        self._view_pts = None                             # placed points of view 0 (camera fit)
        self._note = None                                 # how the compared runs are drawn (panel note)
        self._hdr_pref = {}
        self._refit = True                                # fit the camera once the views have their size

        p = self.panel = gui.ScrollableVert(0.4 * em, gui.Margins(em, em, em, em))

        # frame navigation
        p.add_child(self._section('Frame'))
        self.frame_slider = gui.Slider(gui.Slider.INT)
        self.frame_slider.set_limits(0, len(self.frames) - 1)
        self.frame_slider.set_on_value_changed(lambda v: self.goto(int(v)))
        p.add_child(self.frame_slider)
        nav = gui.Horiz(0.3 * em)
        for text, fn in (('<', lambda: self.goto(self.idx - 1)), ('>', lambda: self.goto(self.idx + 1))):
            b = gui.Button(text)
            b.set_on_clicked(fn)
            nav.add_child(b)
        self.play_btn = gui.Button('Play')
        self.play_btn.set_on_clicked(self.toggle_play)
        nav.add_child(self.play_btn)
        nav.add_child(gui.Label(' fps'))
        fps = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        fps.set_limits(0.5, 30)
        fps.double_value = self.play_fps
        fps.set_on_value_changed(lambda v: setattr(self, 'play_fps', float(v)))
        nav.add_child(fps)
        nav.add_stretch()
        p.add_child(nav)
        if len(outputs) > 1:
            dnav = gui.Horiz(0.3 * em)
            for text, step in (('< previous difference', -1), ('next difference >', 1)):
                b = gui.Button(text)
                b.set_on_clicked(lambda st=step: self.goto_difference(st))
                dnav.add_child(b)
            dnav.add_stretch()
            p.add_child(dnav)

        # display options
        p.add_child(self._section('Display'))
        if outputs:
            p.add_child(gui.Label('Point cloud from run'))
            self.run_box = gui.Combobox()
            for o in outputs:
                self.run_box.add_item(o.label)
            self.run_box.set_on_selection_changed(lambda _t, i: self._set('run_i', i))
            p.add_child(self.run_box)
        p.add_child(gui.Label('Color by'))
        self.mode_box = gui.Combobox()
        for text, _ in self.MODES:
            self.mode_box.add_item(text)
        self.mode_box.set_on_selection_changed(lambda _t, i: self._set('mode', self.MODES[i][1]))
        p.add_child(self.mode_box)
        if len(outputs) > 1:
            p.add_child(gui.Label('Other run (difference / side by side)'))
            self.other_box = gui.Combobox()
            for o in outputs:
                self.other_box.add_item(o.label)
            self.other_box.selected_index = self.other_i
            self.other_box.set_on_selection_changed(lambda _t, i: self._set('other_i', i))
            p.add_child(self.other_box)
            self.sbs_box = gui.Checkbox(f'Side by side: run | other run{" | next run" if len(outputs) > 2 else ""} (linked cameras)')
            self.sbs_box.checked = self.side_by_side
            self.sbs_box.set_on_checked(self._set_side_by_side)
            p.add_child(self.sbs_box)
        p.add_child(gui.Label('Points placed'))
        pl = self.placement_box = gui.Combobox()
        for text, _ in PLACEMENTS:
            pl.add_item(text)
        pl.set_on_selection_changed(lambda _t, i: self._set('placement', PLACEMENTS[i][1]))
        p.add_child(pl)
        cb2 = gui.Checkbox('Anchor sweep only')
        cb2.set_on_checked(lambda c: self._set('anchor_only', c))
        p.add_child(cb2)
        ps = gui.Horiz(0.3 * em)
        ps.add_child(gui.Label('Point size'))
        sl = gui.Slider(gui.Slider.DOUBLE)
        sl.set_limits(1, 6)
        sl.double_value = point_size
        sl.set_on_value_changed(self._set_point_size)
        ps.add_child(sl)
        p.add_child(ps)
        views = gui.Horiz(0.3 * em)
        for text, kind in (("Bird's-eye", 'bev'), ('Perspective', 'persp')):
            b = gui.Button(text)
            b.set_on_clicked(lambda k=kind: self.set_view(k))
            views.add_child(b)
        views.add_stretch()
        p.add_child(views)

        # stats + charts
        p.add_child(self._section('This frame'))
        self.info = gui.Label('')
        p.add_child(self.info)
        self.legend = gui.Label('')
        p.add_child(self.legend)
        if len(outputs) > 1:
            p.add_child(self._section('Comparison with the other run'))
            self.cmp_info = gui.Label('')
            p.add_child(self.cmp_info)
        p.add_child(self._section('Runs'))
        self.summary = gui.Label('')
        p.add_child(self.summary)
        self.summary.text = self._summary_text()

        for sw, hdr in zip(self.views, self.headers):
            w.add_child(sw)
            w.add_child(hdr)
        # large charts under the 3D views (sized to the window, rendered at their pixel size)
        self.speed_img, self.frames_img = gui.ImageWidget(), gui.ImageWidget()
        w.add_child(self.speed_img)
        w.add_child(self.frames_img)
        self._chart_rows = chart_runs(outputs, timing, self.frames)
        self._strip_sizes, self._speed_dirty, self._frames_dirty = None, True, True
        w.add_child(p)
        w.set_on_layout(self._on_layout)
        w.set_on_tick_event(self._on_tick)
        w.set_on_close(exit_now)
        self.panel_px = int(34 * em)
        self.goto(self.idx)

    # --- helpers
    @staticmethod
    def _section(text):
        lbl = gui.Label(text.upper())
        lbl.text_color = gui.Color(0.6, 0.6, 0.58)
        return lbl

    @safe(None)
    def _set(self, attr, value):
        setattr(self, attr, value)
        self.refresh(charts=attr == 'run_i')

    @safe(None)
    def _set_point_size(self, v):
        self.mat.point_size = float(v) * self.win.scaling
        self.big_mat.point_size = 4 * float(v) * self.win.scaling
        for sw in self.views:
            for name, mat in (('pcd', self.mat), ('diff', self.big_mat)):
                if sw.scene.has_geometry(name):
                    sw.scene.modify_geometry_material(name, mat)
        self.win.post_redraw()

    @safe(None)
    def goto_difference(self, step):
        """Next / previous frame where the two runs disagree (current difference mode, else static / moving)."""
        mode = self.mode if self.mode in DIFF_MODES else 'motion_diff'
        a, b = self.outputs[self.run_i], self.outputs[self.other_i]
        i = self.idx + step
        while 0 <= i < len(self.frames):
            da, db = a.load(self.frames[i]), b.load(self.frames[i])
            m = diff_mask(da, db, mode) if da is not None and db is not None else None
            if m is not None and m.any():
                self.goto(i)
                return
            i += step
        self.cmp_info.text = f'no {"later" if step > 0 else "earlier"} frame with differences\n' + self.cmp_info.text

    @safe(None)
    def _set_side_by_side(self, on):
        self.side_by_side = bool(on)
        self._active_view = 0
        self.win.set_needs_layout()
        self.refresh()
        self._refit = True                                 # after the next layout (new view aspect)

    @safe(lambda: gui.Widget.EventCallbackResult.IGNORED)
    def _on_mouse(self, k, e):
        """Remember which view the user drives; the default orbit / pan / zoom still runs."""
        self._active_view = k
        return gui.Widget.EventCallbackResult.IGNORED

    def _sync_cameras(self, force=False):
        """Side by side: the view under the mouse drives the other one (one-way copy, no feedback loop)."""
        if not self.side_by_side:
            return False
        n = len(self._runs())
        a = self.views[min(self._active_view, n - 1)]
        mat = np.asarray(a.scene.camera.get_view_matrix())
        if not force and self._synced_mat is not None and np.array_equal(mat, self._synced_mat):
            return False
        for b in self.views[:n]:
            if b is not a:
                b.scene.camera.copy_from(a.scene.camera)
                b.center_of_rotation = a.center_of_rotation
                b.force_redraw()
        self._synced_mat = mat.copy()
        return True

    def _summary_text(self):
        lines = []
        for r in self.timing:
            e2e = [v for f in r.ms for v in r.ms[f].get('e2e', [])]
            if e2e:
                lines.append(f'{r.label}\n  e2e median {statistics.median(e2e):.1f} ms, '
                             f'{1000 / (sum(e2e) / len(e2e)):.2f} FPS, {len(r.ms)} frames')
        return '\n'.join(lines) or 'no timing CSV loaded'

    @safe(None)
    def _on_layout(self, ctx):
        r = self.win.content_rect
        pw = min(self.panel_px, r.width // 2)
        left = r.width - pw
        n = len(self._runs())
        vw = left // n
        strip = min(max(int(0.36 * r.height), 260), 560) if self._chart_rows else 0
        vh = r.height - strip
        sw_ = int(left * 0.56)
        self.speed_img.frame = gui.Rect(r.x, r.y + vh, sw_, strip)
        self.frames_img.frame = gui.Rect(r.x + sw_, r.y + vh, left - sw_, strip)
        self.speed_img.visible = self.frames_img.visible = strip > 0
        sizes = (sw_, left - sw_, strip)
        if strip and sizes != self._strip_sizes:
            self._strip_sizes, self._speed_dirty, self._frames_dirty = sizes, True, True
        for k, (sw, hdr) in enumerate(zip(self.views, self.headers)):
            sw.visible = hdr.visible = k < n
            if k < n:
                sw.frame = gui.Rect(r.x + k * vw, r.y, vw - (2 if k < n - 1 else 0), vh)
                pref = hdr.calc_preferred_size(ctx, gui.Widget.Constraints())
                self._hdr_pref[k] = pref.width                     # (clipping check)
                hdr.frame = gui.Rect(r.x + k * vw + 6, r.y + 6, min(pref.width, vw - 12), pref.height)
        self.panel.frame = gui.Rect(r.get_right() - pw, r.y, pw, r.height)
        size = (self.views[0].frame.width, self.views[0].frame.height)
        if size[1] > 0 and (getattr(self, '_refit', False) or size != getattr(self, '_view_size', None)):
            self._refit, self._view_size = False, size         # first layout, side-by-side toggle, window resize
            self.set_view(getattr(self, '_view_kind', 'bev'))

    @safe(lambda: gui.Widget.EventCallbackResult.IGNORED)
    def _on_key(self, e):
        if e.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if e.key == gui.KeyName.RIGHT:
            self.goto(self.idx + 1)
        elif e.key == gui.KeyName.LEFT:
            self.goto(self.idx - 1)
        elif e.key == gui.KeyName.SPACE:
            self.toggle_play()
        else:
            return gui.Widget.EventCallbackResult.IGNORED
        return gui.Widget.EventCallbackResult.HANDLED

    def _draw_charts(self):
        if not self._strip_sizes or not (self._speed_dirty or self._frames_dirty):
            return False
        sw_, fw, h = self._strip_sizes
        if self._speed_dirty:
            img = speed_chart(self._chart_rows, self.frames, sw_, h)
            self.speed_img.update_image(o3d.geometry.Image(np.ascontiguousarray(img)))  # pyright: ignore
            self._speed_dirty = False
        if self._frames_dirty:
            if getattr(self, '_frames_chart_size', None) != (fw, h):     # matplotlib only when the size changes
                self._frames_chart = FramesChart(self._chart_rows, self.frames, fw, h)
                self._frames_chart_size = (fw, h)
            img = self._frames_chart.image(self.frames[self.idx])
            self.frames_img.update_image(o3d.geometry.Image(np.ascontiguousarray(img)))  # pyright: ignore
            self._frames_dirty = False
        return True

    @safe(False)
    def _on_tick(self):
        if self._draw_charts():
            self.win.post_redraw()
        synced = self._sync_cameras()
        if not self.playing or time.time() - self._last_tick < 1.0 / self.play_fps:
            return synced
        self._last_tick = time.time()
        self.goto((self.idx + 1) % len(self.frames))
        return True

    @safe(None)
    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.text = 'Pause' if self.playing else 'Play'

    @safe(None)
    def set_view(self, kind):
        self._view_kind = kind
        fr = self.views[0].frame
        aspect = fr.width / fr.height if fr.height > 0 else 1.0
        center, eye, up = bev_camera(self._view_pts, aspect) if kind == 'bev' else persp_camera(self._view_pts)
        for sw in self.views:
            sw.look_at(center, eye, up)
        self._synced_mat = None
        self.win.post_redraw()

    # --- main update
    @safe(None)
    def goto(self, i):
        self.idx = min(max(i, 0), len(self.frames) - 1)
        if int(self.frame_slider.int_value) != self.idx:
            self.frame_slider.int_value = self.idx
        self.refresh(charts=True)

    def _draw(self, sw, data, other, align=None):
        """One run into one scene widget; returns its placed points (None without outputs)."""
        sw.scene.clear_geometry()
        if data is None:
            return None
        placement, self._note = self.placement, None
        if self._comparing():
            data, placement, self._note = comparable(data, other, self.placement)
        geoms, pts = geometries(data, other, self.mode, placement, self.anchor_only, align)
        for name, g, kind in geoms:
            sw.scene.add_geometry(name, g, {'points': self.mat, 'big_points': self.big_mat}.get(kind, self.line_mat))
        return pts

    def _runs(self):
        return view_runs(len(self.outputs), self.run_i, self.other_i, self.side_by_side) if self.outputs else [0]

    def _comparing(self):
        return len(self.outputs) > 1 and (self.side_by_side or self.mode in DIFF_MODES)

    def _comparison_text(self, data, other):
        la, lb = self.outputs[self.run_i].label, self.outputs[self.other_i].label
        if self.run_i == self.other_i:
            return 'pick a different "other run" to compare'
        if data is None or other is None:
            return f'frame missing in {lb if data is not None else la}'
        m = frame_metrics(data, other)
        if not m['input_match']:
            return f'different input points ({m["n_points_a"]:,} vs {m["n_points_b"]:,}): cannot compare'
        out = [f'{la} vs {lb}']
        if 'pose_trans_cm' in m:
            out.append(f'ego pose diff  {m["pose_trans_cm"]:.3f} cm, {m["pose_rot_deg"]:.4f} deg (max over sweeps)')
        if 'mos_agree' in m:
            out.append(f'static/moving agreement {100 * m["mos_agree"]:.3f} %')
            out.append(f'moving {m["moving_a"]:,} / {m["moving_b"]:,}  '
                       f'(only in {la}: {m["only_a"]:,}, only in {lb}: {m["only_b"]:,})')
        if 'inst_ari' in m:
            out.append(f'objects {m["objects_a"]} / {m["objects_b"]}, matched (IoU >= 0.5) {m["matched"]}')
            out.append(f'instance ARI {m["inst_ari"]:.4f}, mean matched-object IoU {m["obj_iou"]:.4f}')
        n_mos = m.get('only_a', 0) + m.get('only_b', 0)
        n_obj = int((~object_agreement(data['inst_label'], other['inst_label'])).sum()) \
            if data['inst_label'] is not None and other['inst_label'] is not None else 0
        out.insert(1, f'>> {int(n_mos):,} points differ in static/moving, {n_obj:,} in object'
                      + ('' if self.mode in DIFF_MODES else '  (pick a "Difference" coloring to see them)'))
        return '\n'.join(out)

    def refresh(self, charts=False):
        frame = self.frames[self.idx]
        info = [f'{frame}   ({self.idx + 1} / {len(self.frames)})']
        data = self.outputs[self.run_i].load(frame) if self.outputs else None
        other = self.outputs[self.other_i].load(frame) if len(self.outputs) > 1 else None
        pts = self._draw(self.views[0], data, other)
        n_pts = None if pts is None else len(pts)
        if pts is not None:
            self._view_pts = pts
        runs = self._runs() if self.outputs else []
        for k, i in enumerate(runs):
            d = data if k == 0 else self.outputs[i].load(frame)
            if k > 0:                      # compared with the left view; object colors follow it
                self._draw(self.views[k], d, data, align=data)
            ref_k = runs[1] if k == 0 and len(runs) > 1 else runs[0]
            ref_d = other if k == 0 else data
            self.headers[k].text = header_text(self.outputs[i].label, d, self.outputs[ref_k].label, ref_d, frame,
                                               self.timing, self.frames)
        if len(self.outputs) > 1:
            self.cmp_info.text = self._comparison_text(data, other)
        if data is not None and n_pts is not None:
            if not self._camera_set:
                bbox = o3d.geometry.AxisAlignedBoundingBox([-36, -36, -3], [36, 36, 6])
                for sw in self.views:
                    sw.setup_camera(60, bbox, bbox.get_center())
                self.set_view('bev')
                self._camera_set = True
            if self._note:
                info.append(f'({self._note})')
            mos, inst = data['mos_label'], data['inst_label']
            info.append(f'run {self.outputs[self.run_i].label}: {n_pts:,} points')
            if mos is not None:
                info.append(f'moving points {int((mos == 1).sum()):,} ({100 * (mos == 1).mean():.1f} %)')
            if inst is not None:
                info.append(f'objects (instances) {int(len(np.unique(inst[inst > 0])))}')
            if data['poses'] is not None:
                d = np.linalg.norm(data['poses'][-1, :3, 3])
                info.append(f'ego displacement anchor -> sweep {len(data["poses"]) - 1}: {d:.2f} m')
            if self.mode in DIFF_MODES and not same_input(data, other):
                info.append('(no other run with the same input points: difference coloring unavailable)')
            if self.placement == 'accumulated' and data['rec_points'] is None and not self._comparing():
                info.append('(no rec_points.bin in this run: ego-only compensation, moving objects smeared)')
            if self.mode == 'sweep' and data['time_indice'] is None:
                info.append('(no time_indice.bin in this run: sweep coloring unavailable)')
        else:
            info.append('no outputs for this frame')
        for r in self.timing:
            if frame in r.sizes:
                n, m, k = r.sizes[frame]
                info.append(f'pipeline sizes: N {n:,}  pillars {m:,}  fg points {k:,}')
                break
        self.info.text = '\n'.join(info)
        la = self.outputs[self.run_i].label if self.outputs else 'this run'
        lb = self.outputs[self.other_i].label if len(self.outputs) > 1 else 'the other run'
        self.legend.text = {
            'segmentation': 'gray = static, white = moving without object, color = object ID\n'
                            'white line = estimated ego trajectory',
            'motion': 'gray = static, orange = moving',
            'sweep': 'light = anchor sweep (t = 0) ... dark = oldest sweep',
            'motion_diff': f'gray = static, colors = objects (same color = same object in every view);\n'
                           f'LARGE RED = moving only in {la}, LARGE BLUE = moving only in the run compared with it\n'
                           f'({lb} for the left view); red boxes = where (none = the runs agree on every point)',
            'object_diff': 'green box = object both runs agree on (after matching);\n'
                           'LARGE RED + red box = points whose object differs (other object or only in one run)',
        }[self.mode]

        if charts:
            self._frames_dirty = True          # redrawn on the next tick, at the strip's pixel size
        self.win.set_needs_layout()
        self.win.post_redraw()



def screenshot(path, outputs, timing, frame_i=0, mode='segmentation', placement='accumulated', side_by_side=False,
               other=1, common=False, point_size=3.0, view_px=(900, 950)):
    """Render one frame without opening a window: the run (and the other run, side by side) with the bird's-eye
    camera, next to the two timing charts. Offscreen, so it also works headless."""
    frames = select_frames(outputs, timing, common)
    if not frames:
        raise SystemExit('no frames to show')
    frame = frames[min(max(frame_i, 0), len(frames) - 1)]
    other = min(max(other, 0), max(len(outputs) - 1, 0))
    runs = view_runs(len(outputs), 0, other, side_by_side)
    data = [outputs[k].load(frame) if outputs else None for k in runs]
    other_data = outputs[other].load(frame) if len(outputs) > 1 else None
    W, H = view_px
    rows = chart_runs(outputs, timing, frames)
    strip = min(max(int(0.36 * H), 260), 560) if rows else 0
    w, h = W // len(runs), H - strip
    shots = []
    fit_pts = None
    r = rendering.OffscreenRenderer(w, h)          # one renderer for every view (Open3D: one engine per process)
    r.scene.set_background([0.07, 0.07, 0.07, 1.0])
    for i, d in enumerate(data):
        r.scene.clear_geometry()
        if d is not None:
            ref = other_data if i == 0 else data[0]        # difference modes: left view vs the other run, rest vs left
            mat, big, lmat = rendering.MaterialRecord(), rendering.MaterialRecord(), rendering.MaterialRecord()
            mat.shader, mat.point_size = 'defaultUnlit', point_size
            big.shader, big.point_size = 'defaultUnlit', 4 * point_size
            lmat.shader, lmat.line_width = 'unlitLine', 2.0
            comparing = len(outputs) > 1 and (len(runs) > 1 or mode in DIFF_MODES)
            pl = placement
            if comparing:
                d, pl, _ = comparable(d, ref, placement)
            geoms, pts = geometries(d, ref, mode, pl, align=data[0] if i > 0 else None)
            for name, g, kind in geoms:
                r.scene.add_geometry(name, g, {'points': mat, 'big_points': big}.get(kind, lmat))
            if i == 0:
                fit_pts = pts
        center, eye, up = bev_camera(fit_pts, w / h)
        r.setup_camera(60.0, center, eye, up)
        r.render_to_image()                            # the first render of a new renderer comes back empty
        img = np.asarray(r.render_to_image())[:, :, :3].copy()
        label = outputs[runs[i]].label if outputs else ''
        ref_i = runs[1] if i == 0 and len(runs) > 1 else runs[0]
        text = header_text(label, d, outputs[ref_i].label, other_data if i == 0 else data[0], frame, timing, frames) \
            if outputs else ''
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        fig.figimage(img)
        fig.text(0.015, 0.985, text, color=INK, va='top', fontsize=10, linespacing=1.5,
                 bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=6))
        shots.append(fig_to_rgb(fig))
    top = np.concatenate(shots, axis=1)
    if strip:
        sw_ = int(top.shape[1] * 0.56)
        bottom = np.concatenate([speed_chart(rows, frames, sw_, strip),
                                 frames_chart(rows, frames, frame, top.shape[1] - sw_, strip)], axis=1)
        wmin = min(top.shape[1], bottom.shape[1])
        top = np.concatenate([top[:, :wmin], bottom[:, :wmin]], axis=0)
    plt.imsave(path, top)
    print(f'saved {path} (frame {frame}, {mode})')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = os.path.join(REPO, 'results')
    ap.add_argument('--outputs', nargs='*', help='outputs dirs (default: results/*_outputs)')
    ap.add_argument('--csv', nargs='*', help='benchmark CSVs (default: results/*.csv)')
    ap.add_argument('--frame', type=int, default=0, help='start at this frame index')
    ap.add_argument('--point-size', type=float, default=3.0)
    ap.add_argument('--color', default='segmentation', choices=[m for _, m in Viewer.MODES])
    ap.add_argument('--placement', default='accumulated', choices=[m for _, m in PLACEMENTS],
                    help='accumulated = ego + object motion undone (default), ego = ego-motion only, raw')
    ap.add_argument('--side-by-side', action='store_true', help='show the first two outputs dirs side by side')
    ap.add_argument('--other', type=int, default=1, help='index of the "other run" in --outputs (default 1)')
    ap.add_argument('--common', action='store_true', help='only frames that every outputs dir has')
    ap.add_argument('--screenshot', help='render the start frame to this PNG (offscreen, no window) and exit')
    args = ap.parse_args(argv)

    out_dirs = args.outputs if args.outputs is not None else sorted(glob.glob(os.path.join(res, '*_outputs')))
    csvs = args.csv if args.csv is not None else sorted(glob.glob(os.path.join(res, '*.csv')))
    csvs = [c for c in csvs if not os.path.basename(c).startswith('benchmark_results')]   # summary table
    outputs = [OutputsRun(d) for d in out_dirs if os.path.isdir(d)]
    timing = load_timing(csvs)
    print(f'outputs: {[o.label for o in outputs]}  timing runs: {[t.label for t in timing]}')

    if not outputs and not timing:
        raise SystemExit('nothing to show: no outputs dirs and no CSVs found')
    if args.screenshot:
        screenshot(args.screenshot, outputs, timing, args.frame, args.color, args.placement, args.side_by_side,
                   args.other, args.common, args.point_size)
        return
    gui.Application.instance.initialize()
    try:
        v = Viewer(outputs, timing, start=args.frame, point_size=args.point_size, side_by_side=args.side_by_side,
                   other=args.other, common=args.common)
        v.mode_box.selected_index = [m for _, m in Viewer.MODES].index(args.color)
        v._set('mode', args.color)
        v.placement_box.selected_index = [m for _, m in PLACEMENTS].index(args.placement)
        v._set('placement', args.placement)
    except Exception:                     # the GUI app would otherwise keep the process alive
        traceback.print_exc()
        os._exit(1)
    gui.Application.instance.run()


if __name__ == '__main__':
    main()
