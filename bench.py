"""Benchmark, compare and view both implementations of MotionNet: Python (original model, V0) and C++ (V1..V5).

Runs the same way on the laptop and on the Jetson. This script itself needs only numpy (open3d for the
viewers): the Python backend runs in a subprocess with an interpreter that has torch (the current one or
venv_pcaccumulation/), the C++ backend is pcacc_cpp/build/pcacc.

  python bench.py run --backend python          original PyTorch model (V0), TF32 convs
  python bench.py run --backend cpp             C++ / TensorRT pipeline (V1, strict fp32)
  python bench.py run --backend both            both on the same frames, outputs saved, then compared
  python bench.py compare A_outputs B_outputs   per-frame difference of two saved runs (+ timing per stage)
  python bench.py view [outputs dirs]           3D viewer: segmentation, difference, side by side, timing
  python bench.py summary [csv ...]             table of every run in results/ (ms per stage, FPS, speedup)
  python bench.py accuracy [outputs dirs]       accuracy vs the dataset's ground truth (moving IoU, ego-motion error)
  python bench.py demo [--frames N]             V0 Python | V1 C++ fp32 | V2 C++ FP16 on the same frames, then the
                                                3-way viewer with speed + agreement per view (results/demo/)
  python bench.py demo --show                   open that viewer again instantly, without re-running (presenting)

Examples:
    python bench.py run --backend cpp --precision fp16 --variant V2 --view
    python bench.py run --backend both --frames 20 --passes 1
    python bench.py run --backend python --deterministic --passes 1 --save-outputs
    python bench.py compare results/V0_outputs results/V1_outputs --per-frame
    python bench.py view results/V0_outputs results/V1_outputs --side-by-side --color motion_diff

Files (all under the repository root):
    data/waymo/            selected .npz frames (Python input)      data/frames/   the same as .bin (C++ input)
    models/                .onnx files + per-machine TensorRT engine cache
    checkpoints/waymo.pth  trained weights (Python backend, ONNX export)
    results/               <variant>_<precision>_<device>.csv (+ _meta.json), <variant>_outputs/<seq>_<frame>/*.bin

`python bench.py run --help` lists the run options. Options it doesn't know are passed to the backend's
program (pcacc_py/bench_v0.py, e.g. --seed, --no-tf32, --config).
"""
import argparse, glob, importlib.util, json, os, platform, re, shutil, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

import numpy as np

from tools.binio import read_bin
from tools.compare import compare_dirs, frames_of, print_report, write_csv

CPP_BINARY = os.path.join(REPO, 'pcacc_cpp', 'build', 'pcacc')
BENCH_V0 = os.path.join(REPO, 'pcacc_py', 'bench_v0.py')
VENV = os.path.join(REPO, 'venv_pcaccumulation')
RESULTS = os.path.join(REPO, 'results')
FRAME_LIST = os.path.join(REPO, 'data', 'waymo', 'selected_frames.txt')
CPP_DATA = os.path.join(REPO, 'data', 'frames')
# crop + ground removal (pcacc_py/configs/waymo/waymo.yaml, pcacc_cpp/include/pcacc/config.hpp): only for the
# "removed points" shading of the live window's input view
CROP_XY, CROP_Z_MIN, CROP_Z_MAX, GROUND = 32.0, -2.0, 6.0, 0.04 + 0.3


def run_cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=REPO).stdout.strip()
    except Exception:
        return ''


def host_info():
    """What only the host knows, added to every _meta.json (laptop: nvidia-smi; Jetson: nvpmodel, model)."""
    model = ''
    try:
        with open('/proc/device-tree/model') as fh:
            model = fh.read().strip('\x00\n ')
    except OSError:
        pass
    return {'git_commit': run_cmd(['git', 'rev-parse', '--short', 'HEAD']),
            'git_dirty': bool(run_cmd(['git', 'status', '--porcelain', '--untracked-files=no'])),
            'host': platform.node(), 'arch': platform.machine(), 'board': model or None,
            'cpu': platform.processor() or platform.machine(),
            'driver': run_cmd(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader']) or None,
            'power_mode': run_cmd(['nvpmodel', '-q']) or None}


def show(p):
    """Path for messages: relative to the current directory when inside it, else absolute."""
    r = os.path.relpath(p)
    return p if r.startswith('..') else r


def fid_to_dir(fid):
    """'000/0005' (CSV) <-> '000_0005' (outputs / data folders)."""
    return fid.replace('/', '_')


def dir_to_fid(name):
    return name.replace('_', '/', 1)


# ----------------------------------------------------------------------------- frames
def python_frames():
    """Selected frames of the Python backend: [(frame_dir_name, path relative to data/)]."""
    if not os.path.isfile(FRAME_LIST):
        return []
    rels = [l.strip() for l in open(FRAME_LIST) if l.strip()]
    return [(f'{r.strip("/").split("/")[-2]}_{os.path.splitext(r.strip("/").split("/")[-1])[0]}', r) for r in rels]


def cpp_frames(data_dir):
    fl = os.path.join(data_dir, 'frames.txt')
    if os.path.isfile(fl):
        return [l.strip() for l in open(fl) if l.strip()]
    if not os.path.isdir(data_dir):
        return []
    return sorted(d for d in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, d, 'raw_points.bin')))


# ----------------------------------------------------------------------------- python backend
def python_interpreter(explicit):
    """An interpreter with torch: --python, the current one, or venv_pcaccumulation (activated, because the
    chamfer_distance extension needs the build variables of its activate script the first time)."""
    if explicit:
        return [explicit]
    if importlib.util.find_spec('torch') is not None:
        return [sys.executable]
    if os.path.isfile(os.path.join(VENV, 'bin', 'python')):
        return ['bash', '-c', f'source "{VENV}/bin/activate" && exec python "$@"', 'python']
    raise SystemExit('--backend python needs torch: activate venv_pcaccumulation (pcacc_py/setup_env.sh) '
                     'or pass --python /path/to/python')


def run_python(args, rest, variant, frame_list=None, outputs=None):
    if args.precision == 'fp16':
        raise SystemExit('--backend python: fp16 is not supported (autocast fails in the original model)')
    argv = ['--variant', variant, '--passes', str(args.passes), '--out-dir', args.out_dir, '--no-summary']
    if args.frames:
        argv += ['--frames', str(args.frames)]
    if args.warmup is not None:
        argv += ['--warmup', str(args.warmup)]
    if args.precision == 'fp32':
        argv.append('--no-tf32')
    if args.deterministic:
        argv.append('--deterministic')
    if frame_list:
        argv += ['--frame-list', frame_list]
    if outputs:
        argv += ['--save-outputs', outputs]
    if args.compare:
        argv += ['--compare', args.compare]
    if args.view:
        argv += ['--view', '--view-pause', str(args.view_pause)]
    cmd = python_interpreter(args.python) + [BENCH_V0] + argv + rest
    print('>>', ' '.join(show(c) if os.path.isabs(c) else c for c in cmd[-len(argv) - len(rest) - 1:]), flush=True)
    csv_path = None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1, cwd=REPO)
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
            m = re.search(r'wrote (\S+\.csv)', line)
            if m:
                csv_path = m.group(1)
    except KeyboardInterrupt:
        proc.terminate()
    if proc.wait() != 0:
        raise SystemExit(f'pcacc_py/bench_v0.py exited with code {proc.returncode}')
    return csv_path


# ----------------------------------------------------------------------------- cpp backend
def cpp_message(kv, stream_dir, data_dir):
    """live_view frame message from one '@frame' line + the files the C++ program just wrote."""
    from tools.live_view import frame_message
    name = fid_to_dir(kv['fid'])
    raw = read_bin(os.path.join(data_dir, name, 'raw_points.bin'))
    raw_time = read_bin(os.path.join(data_dir, name, 'raw_time.bin'))
    keep = ((np.abs(raw[:, 0]) < CROP_XY) & (np.abs(raw[:, 1]) < CROP_XY) & (raw[:, 2] > CROP_Z_MIN) &
            (raw[:, 2] < CROP_Z_MAX) & (raw[:, 2] > GROUND))
    f = lambda n: read_bin(os.path.join(stream_dir, n + '.bin'))
    stages = {k: float(v) for k, v in kv.items()
              if k not in ('fid', 'pass', 'passes', 'i', 'n', 'n_points', 'n_pillars', 'n_fg_points')}
    return frame_message(
        fid=kv['fid'], pass_idx=int(kv['pass']), passes=int(kv['passes']), frame_idx=int(kv['i']),
        n_frames=int(kv['n']), stages=stages,
        sizes=(int(kv['n_points']), int(kv['n_pillars']), int(kv['n_fg_points'])),
        raw_points=raw, raw_time=raw_time, keep=keep, crop=(CROP_XY, CROP_Z_MIN, CROP_Z_MAX),
        points=f('points'), time_indice=f('time_indice'), mos_label=f('mos_label'), inst_label=f('inst_label'),
        poses=f('poses'))   # no rec_points: TubeNet is not ported, the window shows ego-only compensation


def run_cpp(args, rest, variant, frame_list=None, outputs=None):
    if rest:
        raise SystemExit(f'not valid for --backend cpp: {" ".join(rest)}')
    exe = args.binary or CPP_BINARY
    if not os.path.isfile(exe):
        raise SystemExit(f'{exe} not found: build it first:\n  cd pcacc_cpp && cmake --preset laptop && '
                         f'cmake --build --preset laptop      (on the Jetson: --preset jetson)')
    names = [l.strip() for l in open(frame_list)] if frame_list else cpp_frames(args.data)
    if args.frames:
        names = names[:args.frames]
    if not names:
        raise SystemExit(f'no frames in {args.data} (run: bash pcacc_py/dump_reference.sh)')
    precision = args.precision or 'fp32'

    tmp = []
    if args.compare and not outputs:
        outputs = tempfile.mkdtemp(prefix='pcacc_outputs_')
        tmp.append(outputs)
    cmd = [exe, '--data', args.data, '--models', args.models, '--precision', precision, '--passes',
           str(args.passes), '--variant', variant, '--out-dir', args.out_dir]
    if frame_list:
        cmd += ['--frame-list', frame_list]
    if args.frames:
        cmd += ['--frames', str(args.frames)]
    if args.warmup is not None:
        cmd += ['--warmup', str(args.warmup)]
    if outputs:
        cmd += ['--save-outputs', outputs]
    stream_dir = None
    if args.view:
        stream_dir = tempfile.mkdtemp(prefix='pcacc_stream_')
        tmp.append(stream_dir)
        cmd += ['--stream', stream_dir]
    print('>>', ' '.join(show(c) if os.path.isabs(c) else c for c in cmd), flush=True)

    live, csv_path = None, None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE if args.view else subprocess.DEVNULL,
                            text=True, bufsize=1, cwd=REPO)
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if line.startswith('@frame'):
                kv = dict(tok.split('=', 1) for tok in line.split()[1:])
                if live and live.alive:
                    live.send(cpp_message(kv, stream_dir, args.data))   # untimed: the C++ side waits
                    live.wait_if_paused()
                assert proc.stdin is not None
                proc.stdin.write('go\n')
                proc.stdin.flush()
                continue
            if line.startswith('@done'):
                continue
            print(line, end='', flush=True)
            m = re.search(r'GPU (.+)$', line)
            if m and args.view and live is None:          # first line: open the window during warm-up
                from tools.live_view import LiveViewClient
                live = LiveViewClient((variant, precision, m.group(1).strip()),
                                      [dir_to_fid(n) for n in names], args.view_pause)
            m = re.search(r'wrote (\S+\.csv)', line)
            if m:
                csv_path = m.group(1)
    except KeyboardInterrupt:
        proc.terminate()
    rc = proc.wait()
    if rc not in (0, 1):
        raise SystemExit(f'pcacc exited with code {rc}')

    if csv_path:   # add what only the host side knows to the meta file
        meta_path = csv_path[:-4] + '_meta.json'
        meta = json.load(open(meta_path))
        meta.update(host_info())
        meta.update({'live_view': args.view, 'binary': os.path.relpath(exe, REPO)})
        json.dump(meta, open(meta_path, 'w'), indent=2)
    if args.compare and outputs:
        print_report(compare_dirs(outputs, args.compare), variant, label_of(args.compare))
    for d in tmp:
        shutil.rmtree(d, ignore_errors=True)
    if live:
        live.finish(f'{len(names)} frames x {args.passes} passes\nwrote {os.path.basename(csv_path or "")}')
    return csv_path


# ----------------------------------------------------------------------------- run
def label_of(outputs_dir):
    return os.path.basename(outputs_dir.rstrip('/')).removesuffix('_outputs') or outputs_dir


def common_frame_lists(args, tmpdir):
    """Frames both backends have (python order), as a python frame list + a C++ frame list."""
    cpp = set(cpp_frames(args.data))
    both = [(n, rel) for n, rel in python_frames() if n in cpp]
    if args.frames:
        both = both[:args.frames]
    if not both:
        raise SystemExit(f'no frames in common between {FRAME_LIST} and {args.data} '
                         f'(dump them for C++ with: bash pcacc_py/dump_reference.sh)')
    py_list, cpp_list = os.path.join(tmpdir, 'python_frames.txt'), os.path.join(tmpdir, 'cpp_frames.txt')
    with open(py_list, 'w') as fh:
        fh.writelines(rel + '\n' for _, rel in both)
    with open(cpp_list, 'w') as fh:
        fh.writelines(n + '\n' for n, _ in both)
    return py_list, cpp_list, [dir_to_fid(n) for n, _ in both]


def cmd_run(argv, summary=True):
    ap = argparse.ArgumentParser(prog='bench.py run', description='Benchmark one or both implementations.')
    ap.add_argument('--backend', required=True, choices=['python', 'cpp', 'both'])
    ap.add_argument('--precision', choices=['fp32', 'tf32', 'fp16'],
                    help='python: tf32 (default) or fp32; cpp: fp32 (default), tf32 or fp16')
    ap.add_argument('--variant', help='name in the CSV (default: V0 for python, V1 for cpp)')
    ap.add_argument('--frames', type=int, default=0, help='only the first N frames (0 = all)')
    ap.add_argument('--passes', type=int, default=3, help='timed passes over all frames')
    ap.add_argument('--warmup', type=int, help='untimed warm-up frames (default: python 10, cpp 3)')
    ap.add_argument('--save-outputs', nargs='?', const='', metavar='DIR',
                    help='write per-frame outputs (pass 0) for the viewer / compare '
                         '(default dir: results/<variant>_outputs)')
    ap.add_argument('--compare', metavar='DIR', help='compare outputs (pass 0) against a saved outputs folder')
    ap.add_argument('--deterministic', action='store_true',
                    help='python: deterministic cuDNN, no TF32 (use for --save-outputs / --compare). '
                         'Always on for the python half of --backend both. The C++ pipeline is deterministic anyway')
    ap.add_argument('--out-dir', default=RESULTS, help='CSV folder (default results/)')
    ap.add_argument('--view', action='store_true', help='live window (input | segmentation | latency)')
    ap.add_argument('--view-pause', type=float, default=0.0, help='with --view: untimed pause after each frame (s)')
    g = ap.add_argument_group('python backend')
    g.add_argument('--python', help='interpreter with torch (default: current one, else venv_pcaccumulation)')
    g = ap.add_argument_group('cpp backend')
    g.add_argument('--binary', help=f'pcacc executable (default {os.path.relpath(CPP_BINARY, REPO)})')
    g.add_argument('--data', default=CPP_DATA, help='frames from pcacc_py/dump_reference.py (default data/frames)')
    g.add_argument('--models', default=os.path.join(REPO, 'models'), help='.onnx files + engine cache (default models/)')
    args, rest = ap.parse_known_args(argv)
    for opt in ('data', 'models', 'out_dir', 'compare', 'binary', 'save_outputs'):
        if getattr(args, opt):
            setattr(args, opt, os.path.abspath(getattr(args, opt)))
    if args.compare and not os.path.isdir(args.compare):
        ap.error(f'--compare: no outputs folder {args.compare} (make one with --save-outputs)')
    os.makedirs(args.out_dir, exist_ok=True)
    outputs_of = lambda v: (args.save_outputs or os.path.join(args.out_dir, f'{v}_outputs')) \
        if args.save_outputs is not None else None

    if args.backend == 'python':
        variant = args.variant or 'V0'
        csvs = [run_python(args, rest, variant, outputs=outputs_of(variant))]
        frames = None
    elif args.backend == 'cpp':
        variant = args.variant or 'V1'
        csvs = [run_cpp(args, rest, variant, outputs=outputs_of(variant))]
        frames = None
    else:
        if args.save_outputs:
            ap.error('--backend both saves to results/V0_outputs and results/V1_outputs (no DIR)')
        if args.variant or args.precision:
            ap.error('--backend both runs V0 (python, deterministic fp32) and V1 (cpp, fp32): '
                     'run the backends separately for other variants / precisions')
        tmp = tempfile.mkdtemp(prefix='pcacc_frames_')
        try:
            py_list, cpp_list, frames = common_frame_lists(args, tmp)
            print(f'{len(frames)} frames in common: python V0 first, then cpp V1')
            args.frames = 0                         # already applied to the lists
            out_py, out_cpp = os.path.join(args.out_dir, 'V0_outputs'), os.path.join(args.out_dir, 'V1_outputs')
            for d in (out_py, out_cpp):
                shutil.rmtree(d, ignore_errors=True)
            args.deterministic, args.precision = True, None
            csvs = [run_python(args, rest, 'V0', py_list, out_py)]
            csvs.append(run_cpp(args, [], 'V1', cpp_list, out_cpp))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print_report(compare_dirs(out_py, out_cpp), 'V0 (python)', 'V1 (cpp)')
        print(f'\nview the difference:  python bench.py view {show(out_py)} {show(out_cpp)} '
              f'--side-by-side --color motion_diff')

    if not summary:                                 # called from demo: one table at the end instead
        return
    from tools.summarize import summarize
    csvs = [c for c in csvs if c]
    if args.backend == 'both':
        summarize(csvs, only=set(frames) if frames else None)
    else:
        print(f'\nall runs in {show(args.out_dir)}:')
        summarize(result_csvs(args.out_dir))


# ----------------------------------------------------------------------------- compare / view / summary
def result_csvs(d):
    return [c for c in sorted(glob.glob(os.path.join(d, '*.csv')))
            if not os.path.basename(c).startswith(('benchmark_results', 'compare_'))]


def csvs_for(outputs_dir):
    """Timing CSVs of the run that wrote an outputs folder: <parent>/<variant>_*.csv."""
    label = label_of(outputs_dir)
    return [c for c in result_csvs(os.path.dirname(os.path.abspath(outputs_dir).rstrip('/')))
            if os.path.basename(c).startswith(label + '_')]


def cmd_compare(argv):
    ap = argparse.ArgumentParser(prog='bench.py compare', description=(
        'Difference between two saved runs (outputs folders from `run --save-outputs`), on the frames both have: '
        'ego poses, static/moving labels, objects; plus the per-stage timing of both runs on those frames.'))
    ap.add_argument('a', help='outputs folder, e.g. results/V0_outputs')
    ap.add_argument('b', help='outputs folder, e.g. results/V1_outputs')
    ap.add_argument('--per-frame', action='store_true', help='print one line per frame')
    ap.add_argument('--out', help='write the per-frame metrics to this CSV')
    ap.add_argument('--csv', nargs='*', help='timing CSVs (default: <variant>_*.csv next to each outputs folder)')
    args = ap.parse_args(argv)
    for d in (args.a, args.b):
        if not os.path.isdir(d):
            ap.error(f'no outputs folder {d}')
    la, lb = label_of(args.a), label_of(args.b)
    rows = compare_dirs(args.a, args.b)
    if not rows:
        raise SystemExit(f'no frames in common between {args.a} and {args.b}')
    print_report(rows, la, lb, per_frame=args.per_frame)
    if args.out:
        write_csv(rows, args.out)
    csvs = args.csv if args.csv is not None else csvs_for(args.a) + csvs_for(args.b)
    if csvs:
        from tools.summarize import summarize
        print(f'\ntiming on the {len(rows)} common frames:')
        summarize(sorted(set(csvs)), baseline=la, only={dir_to_fid(r['frame']) for r in rows})


def cmd_view(argv):
    ap = argparse.ArgumentParser(prog='bench.py view', description=(
        'Open3D viewer of saved runs. Other options (--color, --side-by-side, --frame, --placement, --screenshot, '
        '--other, --point-size) go to tools/viewer.py.'))
    ap.add_argument('outputs', nargs='*', help='outputs folders (default: every results/*_outputs)')
    ap.add_argument('--csv', nargs='*', help='timing CSVs (default: all in results/, or those of the given runs)')
    ap.add_argument('--all-frames', action='store_true',
                    help='with several outputs folders: also frames that only some of them have')
    args, rest = ap.parse_known_args(argv)
    outputs = args.outputs or sorted(glob.glob(os.path.join(RESULTS, '*_outputs')))
    if args.csv is not None:
        csvs = args.csv
    elif args.outputs:
        csvs = sorted({c for d in outputs for c in csvs_for(d)})
    else:
        csvs = result_csvs(RESULTS)
    vargs = ['--outputs', *outputs, '--csv', *csvs] + rest
    if len(outputs) > 1 and not args.all_frames:
        vargs.append('--common')
    from tools.viewer import main as viewer_main     # open3d only here
    viewer_main(vargs)


def cmd_accuracy(argv):
    ap = argparse.ArgumentParser(prog='bench.py accuracy', description=(
        'Accuracy of saved runs against the ground truth of the .npz frames in data/waymo: static/moving IoU, recall, '
        'precision (over all points of all frames), ego-motion translation / rotation error.'))
    ap.add_argument('outputs', nargs='*', help='outputs folders (default: results/demo/V*_outputs)')
    ap.add_argument('--data-root', default=os.path.join(REPO, 'data'))
    args = ap.parse_args(argv)
    outs = args.outputs or sorted(glob.glob(os.path.join(RESULTS, 'demo', 'V*_outputs')))
    if not outs:
        raise SystemExit('no outputs folders (run  python bench.py demo  first)')
    from tools.accuracy import evaluate, print_table
    common = sorted(set.intersection(*(set(frames_of(o)) for o in outs)))
    print_table([(label_of(o), evaluate(o, args.data_root, common)) for o in outs])


def cmd_summary(argv):
    ap = argparse.ArgumentParser(prog='bench.py summary', description='Median ms per stage, e2e, FPS, speedup.')
    ap.add_argument('csv', nargs='*', help='benchmark CSVs (default: every CSV in results/)')
    ap.add_argument('--baseline', default='V0', help='variant used for the speedup column')
    ap.add_argument('--baseline-device', help='device of the baseline run (default: first match)')
    ap.add_argument('--out', help='write the table to this CSV (e.g. results/benchmark_results.csv)')
    args = ap.parse_args(argv)
    from tools.summarize import summarize
    summarize(args.csv or result_csvs(RESULTS), args.baseline, args.baseline_device, args.out)


def cmd_demo(argv):
    ap = argparse.ArgumentParser(prog='bench.py demo', description=(
        'Everything for a side-by-side demo, on the same frames, in results/demo/: V0 = original Python model '
        '(labels from a deterministic fp32 run, speed from a TF32 run = PyTorch default), V1 = C++ TensorRT fp32 '
        '(no optimization), V2 = C++ TensorRT FP16; then the timing table, the comparison and the viewer with the '
        'three runs side by side.'))
    ap.add_argument('--frames', type=int, default=20, help='first N selected frames (default 20)')
    ap.add_argument('--passes', type=int, default=3, help='timed passes (default 3)')
    ap.add_argument('--out-dir', default=os.path.join(RESULTS, 'demo'))
    ap.add_argument('--no-view', action='store_true', help='do not open the viewer at the end')
    ap.add_argument('--no-python', action='store_true', help='reuse the V0 results already in --out-dir')
    ap.add_argument('--show', action='store_true',
                    help='only open the viewer on the results already in --out-dir (instant; for presenting)')
    args = ap.parse_args(argv)
    out = os.path.abspath(args.out_dir)
    outs = [os.path.join(out, f'{v}_outputs') for v in ('V0', 'V1', 'V2')]
    if args.show:
        missing = [o for o in outs if not os.path.isdir(o)]
        if missing:
            raise SystemExit(f'no demo results in {show(out)} yet: run  python bench.py demo  first')
        cmd_view(outs + ['--side-by-side', '--color', 'motion_diff'])
        return
    py = [n for n, _ in python_frames()][:args.frames]
    cpp = cpp_frames(CPP_DATA)[:args.frames]
    if py != cpp:
        raise SystemExit(f'the first {args.frames} frames differ between {FRAME_LIST} and {CPP_DATA}/frames.txt '
                         f'(re-run: bash pcacc_py/dump_reference.sh --ref)')
    common = ['--frames', str(args.frames), '--out-dir', out]
    steps = [('V0 labels: Python, deterministic fp32 (reference outputs)',
              ['--backend', 'python', '--deterministic', '--passes', '1', '--save-outputs', os.path.join(out, 'V0_outputs')]),
             ('V0 speed: Python, TF32 (PyTorch default)', ['--backend', 'python', '--passes', str(args.passes)]),
             ('V1: C++ TensorRT fp32, no optimization',
              ['--backend', 'cpp', '--passes', str(args.passes), '--save-outputs', os.path.join(out, 'V1_outputs')]),
             ('V2: C++ TensorRT FP16', ['--backend', 'cpp', '--precision', 'fp16', '--variant', 'V2', '--passes',
                                        str(args.passes), '--save-outputs', os.path.join(out, 'V2_outputs')])]
    if args.no_python:
        steps = steps[2:]
    for v in ('V0', 'V1', 'V2'):                    # stale results of the runs about to be redone
        if not (args.no_python and v == 'V0'):
            shutil.rmtree(os.path.join(out, f'{v}_outputs'), ignore_errors=True)
            for f in glob.glob(os.path.join(out, f'{v}_*.csv')) + glob.glob(os.path.join(out, f'{v}_*_meta.json')):
                os.remove(f)
    for k, (title, argv_run) in enumerate(steps):
        print(f'\n=============== step {k + 1}/{len(steps)}: {title}')
        cmd_run(argv_run + common, summary=False)
    print('\n=============== demo summary')
    from tools.summarize import summarize
    summarize(result_csvs(out), only={dir_to_fid(n) for n in py})
    for o in outs[1:]:
        print_report(compare_dirs(outs[0], o), 'V0', label_of(o))
    cmd_accuracy(outs)
    print(f'\nviewer:  python bench.py view {" ".join(show(o) for o in outs)} --side-by-side --color motion_diff')
    if not args.no_view:
        cmd_view(outs + ['--side-by-side', '--color', 'motion_diff'])


COMMANDS = {'run': cmd_run, 'compare': cmd_compare, 'view': cmd_view, 'summary': cmd_summary, 'demo': cmd_demo,
            'accuracy': cmd_accuracy}


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return
    if argv[0].startswith('-'):                 # `bench.py --backend cpp ...` = `bench.py run --backend cpp ...`
        argv = ['run'] + argv
    if argv[0] not in COMMANDS:
        raise SystemExit(f'unknown command {argv[0]!r}: one of {", ".join(COMMANDS)} (python bench.py --help)')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
