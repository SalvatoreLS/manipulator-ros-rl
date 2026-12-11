#!/usr/bin/env python3
"""Plot learning curves and print the results table for the kinematic sweep."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {'sac': 'SAC (this repo)', 'sb3': 'SAC (Stable-Baselines3)'}
COLORS = {'sac': '#2a78d6', 'sb3': '#eb6834'}
FIGURES = [
    ('eval/final_distance_mean', 'Mean final distance (cm)', 'final_distance', 100),
    ('eval/success_0.02m', 'Success within 2 cm (%)', 'success_rate', 100),
]


def load_curves(agent_dir, tag):
    """Return evaluation steps and a ``(seeds, evaluations)`` array for *tag*."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    curves = []
    for seed_dir in sorted(agent_dir.glob('seed*')):
        points = {}
        for event in sorted(seed_dir.rglob('events.out.tfevents.*')):
            acc = EventAccumulator(str(event), size_guidance={'scalars': 0})
            acc.Reload()
            if tag in acc.Tags()['scalars']:
                points.update((e.step, e.value) for e in acc.Scalars(tag))
        if points:
            curves.append(sorted(points.items()))
    length = min((len(c) for c in curves), default=0)
    if length == 0:
        return np.array([]), np.array([])
    return (
        np.array([step for step, _ in curves[0][:length]]),
        np.array([[value for _, value in c[:length]] for c in curves]),
    )


def plot(runs_dir, out_dir, agents):
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, label, name, scale in FIGURES:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for agent in agents:
            steps, values = load_curves(runs_dir / agent, tag)
            if not steps.size:
                continue
            values = values * scale
            mean = values.mean(axis=0)
            ax.plot(steps / 1000, mean, color=COLORS[agent], lw=2,
                    label=f'{LABELS[agent]}, {len(values)} seeds')
            ax.fill_between(steps / 1000, values.min(axis=0), values.max(axis=0),
                            color=COLORS[agent], alpha=0.15, lw=0)
        ax.set(xlabel='Environment steps (thousands)', ylabel=label, ylim=(0, None))
        ax.grid(alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f'{name}.png', dpi=150)
        plt.close(fig)


def print_table(runs_dir, agents):
    print('| Agent | 10 cm | 5 cm | 2 cm | Held 2 cm | Mean distance | Train time |')
    print('|---|---|---|---|---|---|---|')
    for agent in agents:
        paths = sorted((runs_dir / agent).glob('seed*/results.json'))
        rows = [json.loads(p.read_text()) for p in paths]
        if not rows:
            continue

        def cell(key, scale=100, unit='%'):
            v = np.array([r[key] for r in rows]) * scale
            return f'{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}{unit}'

        print(
            f"| {LABELS[agent]} | {cell('success_0.10m')} | {cell('success_0.05m')} "
            f"| {cell('success_0.02m')} | {cell('hold_0.02m')} "
            f"| {cell('final_distance_mean', 100, ' cm')} "
            f"| {cell('train_seconds', 1 / 60, ' min')} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('output/kinematic'))
    parser.add_argument('--out-dir', type=Path, default=Path('docs/figures'))
    args = parser.parse_args()
    agents = [a for a in LABELS if (args.runs_dir / a).is_dir()]
    if not agents:
        raise SystemExit(f'No runs found under {args.runs_dir}. Run scripts/run_kinematic.sh first.')
    plot(args.runs_dir, args.out_dir, agents)
    print_table(args.runs_dir, agents)


if __name__ == '__main__':
    main()
