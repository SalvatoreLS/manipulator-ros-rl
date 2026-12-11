"""Train SAC in the simulator-free kinematic environment."""

import argparse
import json
import os
import time

import numpy as np
import torch

from distance_based_rl.agent.sac_agent import SACAgent
from distance_based_rl.environment.core import NUM_JOINTS, OBS_DIM
from distance_based_rl.environment.env_config import EnvConfig
from distance_based_rl.environment.kinematic_env import evaluate_policy, VecKinematicEnv

VALIDATION_SEED = 10_000
TEST_SEED = 20_000


def train(args):
    """Train one seed and return its held-out results."""
    from torch.utils.tensorboard import SummaryWriter

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    config = EnvConfig(max_episode_steps=args.max_steps)
    config.save(os.path.join(args.output_dir, 'env_config.json'))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    env = VecKinematicEnv(args.num_envs, config, args.seed)
    agent = SACAgent(
        OBS_DIM, NUM_JOINTS, hidden_dim=args.hidden_dim, lr=args.learning_rate,
        gamma=args.gamma, buffer_size=args.buffer_size, device=device,
    )
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    best_path = os.path.join(args.output_dir, 'best_model.pt')
    best_distance = float('inf')
    next_eval = args.eval_every
    no_terminal = np.zeros(args.num_envs, dtype=np.float32)
    metrics = {}

    def policy(obs):
        return agent.select_actions(obs, evaluate=True)

    obs = env.reset()
    start = time.time()
    step = 0
    while step < args.total_steps:
        if step < args.warmup_steps:
            action = env.rng.uniform(-1.0, 1.0, (args.num_envs, NUM_JOINTS)).astype(np.float32)
        else:
            action = agent.select_actions(obs)
        next_obs, reward, truncated, _ = env.step(action)
        agent.replay_buffer.push_batch(obs, action, reward, next_obs, no_terminal)
        obs = env.reset_done(truncated)
        step += args.num_envs

        if step >= args.warmup_steps:
            for _ in range(args.updates_per_iteration):
                metrics = agent.optimize(args.batch_size)

        if step >= next_eval or step >= args.total_steps:
            next_eval += args.eval_every
            result = evaluate_policy(policy, config, seed=VALIDATION_SEED)
            for key, value in {**result, **metrics}.items():
                if value is not None:
                    writer.add_scalar(f'eval/{key}', value, step)
            if result['final_distance_mean'] < best_distance:
                best_distance = result['final_distance_mean']
                agent.save_model(best_path)
            print(
                f"step {step:>8}  dist {result['final_distance_mean']:.4f} m  "
                f"10cm {result['success_0.10m']:.1%}  5cm {result['success_0.05m']:.1%}  "
                f"2cm {result['success_0.02m']:.1%}  alpha {metrics.get('alpha', 0):.4f}  "
                f'{time.time() - start:.0f}s', flush=True,
            )
    train_seconds = time.time() - start

    agent.save_model(os.path.join(args.output_dir, 'final_model.pt'))
    writer.close()
    agent.load_model(best_path)
    result = evaluate_policy(policy, config, episodes=1000, seed=TEST_SEED)
    result.update(seed=args.seed, env_steps=step, train_seconds=train_seconds)
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--total-steps', type=int, default=200_000)
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--updates-per-iteration', type=int, default=32)
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--buffer-size', type=int, default=200_000)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--warmup-steps', type=int, default=5_000)
    parser.add_argument('--eval-every', type=int, default=10_000)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='output/kinematic/sac/seed0')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
