"""Run the authors' original, unmodified TD3+BC code (src/td3_bc_original, sfujim/TD3_BC @ 8791ad7) on a random/expert
mixture, to check whether our port (src/td3) behaves differently.

Usage (from src/, environment active):

        python run_original_td3bc.py --expert_frac 0.5 --save_dir results/original_td3bc --env walker2d-expert-v0 --seed 0

--expert_frac and --save_dir are read here; every other flag goes to the original main.py unchanged.

What this wrapper changes, and nothing else:
    * Data: main.py loads d4rl.qlearning_dataset(env). Here that call returns dataset_split.mix_datasets(expert, random,
        expert_frac, seed=--seed), the identical mixture our port and Fisher-BRC train on for the same seed.
    * Logging: every 1000 updates the critic's Q1(s, a) on dataset actions and Q1(s, pi(s)) are written to q_log.csv.
        The batch comes from a separate numpy Generator and only forward passes are run, so the training's random
        streams (np.random, torch) are untouched.
    * Output location: main.py writes ./results/TD3_BC_<env>_<seed>.npy (D4RL score x 100 every --eval_freq steps); it
        is run inside <save_dir>/expert_frac=<f>/ so runs with different fractions do not overwrite each other.
"""
import argparse
import csv
import os
import runpy
import sys

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(SRC, 'td3_bc_original')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--expert_frac', type=float, required=True)
    parser.add_argument('--save_dir', default='results/original_td3bc')
    parser.add_argument('--env', default='walker2d-expert-v0')
    parser.add_argument('--seed', type=int, default=0)
    args, rest = parser.parse_known_args()
    if '-expert-' not in args.env:
        raise SystemExit(f"--env must be an '-expert-' task, got {args.env!r}")

    sys.path.insert(0, SRC)
    import d4rl  # noqa: F401  (registers the D4RL envs)
    import dataset_split

    dataset = dataset_split.mix_datasets(
            dataset_split.import_dataset(args.env),
            dataset_split.import_dataset(args.env.replace('-expert-', '-random-')),
            expert_frac=args.expert_frac,
            seed=args.seed)
    d4rl.qlearning_dataset = lambda env, *a, **k: dataset  # the only call in main.py

    sys.path.insert(0, ORIGINAL)
    import TD3_BC  # the module main.py imports; patched before main.py runs

    run_dir = os.path.join(os.path.abspath(args.save_dir), f'expert_frac={args.expert_frac}')
    os.makedirs(os.path.join(run_dir, 'results'), exist_ok=True)
    q_path = os.path.join(run_dir, 'results', f'q_log_{args.env}_{args.seed}.csv')
    q_file = open(q_path, 'w', newline='')
    q_writer = csv.writer(q_file)
    q_writer.writerow(['step', 'q_data', 'q_pi'])
    log_rng = np.random.default_rng(12345)
    original_train = TD3_BC.TD3_BC.train

    def train(self, replay_buffer, batch_size=256):
        original_train(self, replay_buffer, batch_size)
        if self.total_it % 1000 == 0:
            ind = log_rng.integers(0, replay_buffer.size, size=batch_size)
            state = torch.FloatTensor(replay_buffer.state[ind]).to(replay_buffer.device)
            action = torch.FloatTensor(replay_buffer.action[ind]).to(replay_buffer.device)
            with torch.no_grad():
                q_data = self.critic.Q1(state, action).mean().item()
                q_pi = self.critic.Q1(state, self.actor(state)).mean().item()
            q_writer.writerow([self.total_it, q_data, q_pi])
            q_file.flush()

    TD3_BC.TD3_BC.train = train

    os.chdir(run_dir)
    sys.argv = ['main.py', '--env', args.env, '--seed', str(args.seed)] + rest
    try:
        runpy.run_path(os.path.join(ORIGINAL, 'main.py'), run_name='__main__')
    finally:
        q_file.close()

    scores = np.load(os.path.join(run_dir, 'results', f'TD3_BC_{args.env}_{args.seed}.npy'))
    q = np.loadtxt(q_path, delimiter=',', skiprows=1, ndmin=2)
    print(f'[original TD3+BC] {args.env} expert_frac={args.expert_frac} seed={args.seed}: '
          f'final-10 score {scores[-10:].mean():.1f}, peak {scores.max():.1f}, '
          f'Q(s,a) at end {q[-1, 1]:.4g}, max {q[:, 1].max():.4g}')


if __name__ == '__main__':
    main()
