"""Critic Q-values of TD3+BC (our port vs. the original code) on walker2d-expert-v0, to check for critic divergence.

Top: Q1(s, a) on dataset actions, log scale. Thin lines are individual seeds, thick lines the mean over seeds.
    Our port logs training/q1 to TensorBoard, the original code logs q_data to q_log_<env>_<seed>.csv; both are taken
    every 1000 updates on a training batch. Our port's expert-only runs (100% expert) are shown as a reference.
Bottom: normalized evaluation score of the same runs, averaged over 50k-step windows.

Usage (from src/):  python plot_q_values.py --out results/analysis/walker2d_q_values.png
"""
import argparse
import csv
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from plot_walker_5050 import load_original_runs, load_tb_runs, read_events, window_means

TASK = 'walker2d-expert-v0'


def load_port_q(tb_dir, frac):
    """{seed: (steps, q1)} from our port's training events."""
    runs = {}
    for run_dir in glob.glob(os.path.join(tb_dir, f'td3_bc_{TASK}_seed=*_expert_frac={frac}')):
        seed = int(re.search(r'seed=(\d+)', run_dir)[1])
        curve = {}
        for path in sorted(glob.glob(os.path.join(run_dir, 'events.out.tfevents.*'))):
            curve.update(read_events(path, tag='training/q1'))
        steps = np.array(sorted(curve))
        runs[seed] = (steps, np.array([curve[s] for s in steps]))
    return runs


def load_original_q(original_dir, frac):
    """{seed: (steps, q_data)} from the original code's q_log csv files."""
    runs = {}
    for path in glob.glob(os.path.join(original_dir, f'expert_frac={frac}', 'results', f'q_log_{TASK}_*.csv')):
        seed = int(re.search(r'_(\d+)\.csv$', path)[1])
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        runs[seed] = (np.array([int(r['step']) for r in rows]), np.array([float(r['q_data']) for r in rows]))
    return runs


def plot_q(ax, runs, label, color, linestyle='-'):
    n = min(len(q) for _, q in runs.values())
    steps = next(iter(runs.values()))[0][:n]
    for _, q in runs.values():
        ax.plot(steps, q[:n], color=color, linestyle=linestyle, lw=0.6, alpha=0.35)
    ax.plot(steps, np.mean([q[:n] for _, q in runs.values()], axis=0), color=color, linestyle=linestyle, lw=2,
            label=f'{label} (n={len(runs)})')


def plot_score(ax, runs, label, color, window, linestyle='-'):
    max_step = min(steps[-1] for steps, _ in runs.values())
    per_seed = np.array([window_means(s, v, window, max_step)[1] for s, v in runs.values()])
    edges = np.arange(window, max_step + 1, window)
    mean, std = per_seed.mean(0), per_seed.std(0)
    ax.plot(edges, mean, color=color, linestyle=linestyle, marker='o', markersize=3, label=f'{label} (n={len(runs)})')
    ax.fill_between(edges, mean - std, mean + std, color=color, alpha=0.15)


def main():
    parser = argparse.ArgumentParser(description='Plot TD3+BC critic Q-values: our port vs. the original code.')
    parser.add_argument('--tb_dir', default='results/full/tb')
    parser.add_argument('--results_dir', default='results/full/results')
    parser.add_argument('--original_dir', default='results/original_td3bc')
    parser.add_argument('--frac', default='0.5')
    parser.add_argument('--window', type=int, default=50_000)
    parser.add_argument('--out', default='results/analysis/walker2d_q_values.png')
    args = parser.parse_args()
    mix = f'{round((1 - float(args.frac)) * 100)}/{round(float(args.frac) * 100)}'

    series = [  # (label, color, linestyle, q runs, score runs)
        (f'Our port, {mix}', 'C0', '-', load_port_q(args.tb_dir, args.frac),
         load_tb_runs(args.results_dir, 'td3_bc', args.frac)),
        (f'Original code, {mix}', 'C2', '-', load_original_q(args.original_dir, args.frac),
         load_original_runs(args.original_dir, 5000, args.frac)),
        ('Our port, 0/100 (expert only)', 'gray', '--', load_port_q(args.tb_dir, '1.0'),
         load_tb_runs(args.results_dir, 'td3_bc', '1.0')),
    ]

    fig, (ax_q, ax_s) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
    for label, color, ls, q_runs, score_runs in series:
        if not q_runs:
            print(f'warning: no Q-values for {label}')
            continue
        plot_q(ax_q, q_runs, label, color, ls)
        if score_runs:
            plot_score(ax_s, score_runs, label, color, args.window, ls)
        final = [q[-1] for _, q in q_runs.values()]
        print(f'{label}: seeds {sorted(q_runs)}, final Q1 {", ".join(f"{x:.3g}" for x in final)}')

    ax_q.set_yscale('log')
    ax_q.set_ylim(bottom=10)  # Q starts at ~0 before the first updates
    ax_q.set(title=f'TD3+BC critic on {TASK} (random/expert)', ylabel='Q1(s, a) on dataset actions (log)')
    ax_s.set(xlabel='Time steps', ylabel=f'Normalized score\n(mean per {args.window // 1000}k steps)')
    ax_s.xaxis.set_major_formatter(matplotlib.ticker.EngFormatter())
    for ax in (ax_q, ax_s):
        ax.grid(alpha=0.3, which='major')
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
