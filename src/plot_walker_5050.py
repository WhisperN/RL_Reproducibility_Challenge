
import argparse
import glob
import os
import re
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from tensorboard.compat.proto import event_pb2

TASK, FRAC = 'walker2d-expert-v0', 0.5
ALGOS = {  # key: (label, color)
    'td3_bc': ('TD3+BC (our port)', 'C0'),
    'original_td3bc': ('TD3+BC (original code)', 'C2'),
    'fbrc': ('Fisher-BRC', 'C1'),
}


def read_events(path, tag='evaluation/returns'):
    """{step: value} of a scalar tag, parsed straight from the TFRecord file."""
    curve = {}
    with open(path, 'rb') as f:
        buf = f.read()
    i = 0
    while i < len(buf):
        (n,) = struct.unpack('<Q', buf[i:i + 8])  # length, crc32, payload, crc32
        event = event_pb2.Event.FromString(buf[i + 12:i + 12 + n])
        i += 16 + n
        for v in event.summary.value:
            if v.tag == tag:
                t = v.tensor
                curve[event.step] = t.float_val[0] if t.float_val else float(np.frombuffer(t.tensor_content, '<f4')[0])
    return curve


def load_tb_runs(results_dir, algo, frac=FRAC):
    """{seed: (steps, scores)} for our TD3+BC port or Fisher-BRC."""
    runs = {}
    for run_dir in glob.glob(os.path.join(results_dir, f'{algo}_{TASK}_seed=*_expert_frac={frac}')):
        seed = int(re.search(r'seed=(\d+)', run_dir)[1])
        curve = {}
        for path in sorted(glob.glob(os.path.join(run_dir, 'events.out.tfevents.*'))):
            curve.update(read_events(path))
        steps = np.array(sorted(curve))
        runs[seed] = (steps, np.array([curve[s] for s in steps]))
    return runs


def load_original_runs(original_dir, eval_freq, frac=FRAC):
    """{seed: (steps, scores)} for the original TD3+BC code (.npy of D4RL scores every eval_freq steps)."""
    runs = {}
    for path in glob.glob(os.path.join(original_dir, f'expert_frac={frac}', 'results', f'TD3_BC_{TASK}_*.npy')):
        seed = int(re.search(r'_(\d+)\.npy$', path)[1])
        scores = np.load(path)
        runs[seed] = (eval_freq * np.arange(1, len(scores) + 1), scores)
    return runs


def window_means(steps, scores, window, max_step):
    """Mean score of the evaluations in (k-1)*window < step <= k*window, for k = 1 .. max_step // window."""
    edges = np.arange(window, max_step + 1, window)
    means = [scores[(steps > e - window) & (steps <= e)].mean() for e in edges]
    return edges, np.array(means)


def main():
    parser = argparse.ArgumentParser(description='Plot walker2d 50/50 learning curves, averaged per 50k steps.')
    parser.add_argument('--results_dir', default='results/full/results')
    parser.add_argument('--original_dir', default='results/original_td3bc')
    parser.add_argument('--original_eval_freq', type=int, default=5000)
    parser.add_argument('--window', type=int, default=50_000)
    parser.add_argument('--out', default='results/analysis/walker2d_5050.png')
    args = parser.parse_args()

    all_runs = {
        'td3_bc': load_tb_runs(args.results_dir, 'td3_bc'),
        'original_td3bc': load_original_runs(args.original_dir, args.original_eval_freq),
        'fbrc': load_tb_runs(args.results_dir, 'fbrc'),
    }

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for algo, runs in all_runs.items():
        label, color = ALGOS[algo]
        if not runs:
            print(f'warning: no runs found for {label}')
            continue
        max_step = min(steps[-1] for steps, _ in runs.values())  # cut every seed to the shortest run
        per_seed = np.array([window_means(steps, scores, args.window, max_step)[1] for steps, scores in runs.values()])
        edges = np.arange(args.window, max_step + 1, args.window)
        mean, std = per_seed.mean(0), per_seed.std(0)
        ax.plot(edges, mean, marker='o', markersize=3, color=color, label=f'{label} (n={len(runs)})')
        ax.fill_between(edges, mean - std, mean + std, color=color, alpha=0.2)
        print(f'{label}: seeds {sorted(runs)}, final window {mean[-1]:.1f} ± {std[-1]:.1f}')

    ax.set(title=f'{TASK}, 50/50 random/expert', xlabel='Time steps',
           ylabel=f'Normalized score (mean per {args.window // 1000}k steps)')
    ax.xaxis.set_major_formatter(matplotlib.ticker.EngFormatter())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
