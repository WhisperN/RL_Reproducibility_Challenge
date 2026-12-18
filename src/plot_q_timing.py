"""When does TD3+BC collapse on walker2d 50/50, and when do its Q-values start to grow? One row per run.

For each run (our runner and the original code, seeds 0-4) the plot marks:
    peak      the highest evaluation return,
    collapse  the first evaluation after the peak from which the mean return over the next 50k updates (10
              evaluations) stays below half of the peak,
    Q > 500   the first logged step (after 20k updates) where Q1(s, a) on dataset actions exceeds 500, above the
              ~350 the expert-only runs settle at.
It also prints these steps per run, with Q at the collapse and the step where Q exceeds 1e4.

Usage (from src/):  python plot_q_timing.py --out results/analysis/walker2d_q_timing.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from plot_q_values import load_original_q, load_port_q
from plot_walker_5050 import load_original_runs, load_tb_runs

Q_THRESHOLD = 500
COLLAPSE_WINDOW = 10  # evaluations, i.e. 50k updates at one evaluation every 5000
BLUE, ORANGE, GRAY, TEXT = '#257de0', '#f47230', '#8c8c8c', '#191919'


def first_q_above(q_steps, q_values, threshold, min_step=20_000):
    idx = np.where((q_steps > min_step) & (q_values > threshold))[0]
    return int(q_steps[idx[0]]) if len(idx) else None


def timing(q_run, score_run):
    q_steps, q_values = map(np.asarray, q_run)
    steps, scores = map(np.asarray, score_run)
    i_peak = int(np.argmax(scores))
    collapse = None
    for i in range(i_peak + 1, len(scores) - COLLAPSE_WINDOW):
        if scores[i:i + COLLAPSE_WINDOW].mean() < 0.5 * scores[i_peak]:
            collapse = int(steps[i])
            break
    q_at_collapse = q_values[min(np.searchsorted(q_steps, collapse), len(q_values) - 1)] if collapse else None
    return dict(peak_step=int(steps[i_peak]), peak=float(scores[i_peak]), collapse=collapse,
                q_at_collapse=q_at_collapse, q_500=first_q_above(q_steps, q_values, Q_THRESHOLD),
                q_1e4=first_q_above(q_steps, q_values, 1e4))


def main():
    parser = argparse.ArgumentParser(description='Plot when TD3+BC collapses vs. when its Q-values grow.')
    parser.add_argument('--tb_dir', default='results/full/tb')
    parser.add_argument('--results_dir', default='results/full/results')
    parser.add_argument('--original_dir', default='results/original_td3bc')
    parser.add_argument('--frac', default='0.5')
    parser.add_argument('--out', default='results/analysis/walker2d_q_timing.png')
    args = parser.parse_args()

    groups = [
        ('Our runner', load_port_q(args.tb_dir, args.frac), load_tb_runs(args.results_dir, 'td3_bc', args.frac)),
        ("Authors' code", load_original_q(args.original_dir, args.frac),
         load_original_runs(args.original_dir, 5000, args.frac)),
    ]
    rows = []  # (label, timing), top to bottom
    for name, q_runs, score_runs in groups:
        for seed in sorted(q_runs):
            t = timing(q_runs[seed], score_runs[seed])
            rows.append((f'{name}, seed {seed}', t))
            print(f"{name:13s} seed {seed}: peak {t['peak']:.1f} @ {t['peak_step']}, collapse @ {t['collapse']} "
                  f"(Q there {t['q_at_collapse']:.0f}), Q > {Q_THRESHOLD} @ {t['q_500']}, Q > 1e4 @ {t['q_1e4']}, "
                  f"lag {t['q_500'] - t['collapse']}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(rows))[::-1]
    for yi, (_, t) in zip(y, rows):
        ax.plot([t['collapse'], t['q_500']], [yi, yi], color=GRAY, lw=2, zorder=1, solid_capstyle='round')
        ax.scatter(t['peak_step'], yi, s=40, facecolors='white', edgecolors=GRAY, linewidths=1.5, zorder=2)
        ax.scatter(t['collapse'], yi, s=60, color=BLUE, edgecolors='white', linewidths=1.5, zorder=3)
        ax.scatter(t['q_500'], yi, s=60, color=ORANGE, marker='D', edgecolors='white', linewidths=1.5, zorder=3)
    n_first = sum(1 for label, _ in rows if label.startswith(groups[0][0]))
    ax.axhline(y[n_first - 1] - 0.5, color=GRAY, lw=0.8, alpha=0.5)

    ax.set_yticks(y, [label for label, _ in rows], fontsize=8, color=TEXT)
    ax.set_xlim(0, 260_000)
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.xaxis.set_major_formatter(matplotlib.ticker.EngFormatter())
    ax.set_xlabel('Updates', color=TEXT)
    ax.set_title('TD3+BC on walker2d 50/50: the return collapses before the Q-values grow', fontsize=10, color=TEXT,
                 pad=24)
    ax.grid(axis='x', alpha=0.3)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)
    handles = [
        plt.Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=GRAY, markersize=7,
                   label='Peak return'),
        plt.Line2D([], [], marker='o', ls='', color=BLUE, markersize=8, label='Return collapses (< 50% of peak)'),
        plt.Line2D([], [], marker='D', ls='', color=ORANGE, markersize=7, label=f'Q(s, a) exceeds {Q_THRESHOLD}'),
    ]
    ax.legend(handles=handles, fontsize=8, loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
