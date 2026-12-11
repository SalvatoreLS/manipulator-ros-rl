#!/usr/bin/env python3
"""Stable-Baselines3 SAC cross-check in the kinematic environment."""

import argparse
import json
import os
import time

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from distance_based_rl.agent.train_kinematic import TEST_SEED, VALIDATION_SEED
from distance_based_rl.environment import EnvConfig, evaluate_policy, KinematicEnv


class EvalCallback(BaseCallback):
    """Evaluate periodically and keep the best model."""

    def __init__(self, config, eval_every, best_path):
        super().__init__()
        self.config = config
        self.eval_every = eval_every
        self.best_path = best_path
        self.next_eval = eval_every
        self.best_distance = float('inf')

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self.evaluate()
        return True

    def _on_training_end(self):
        self.evaluate()

    def evaluate(self):
        result = evaluate_policy(
            lambda obs: self.model.predict(obs, deterministic=True)[0],
            self.config, seed=VALIDATION_SEED,
        )
        for key, value in result.items():
            if value is not None:
                self.logger.record(f'eval/{key}', value)
        self.logger.dump(self.num_timesteps)
        if result['final_distance_mean'] < self.best_distance:
            self.best_distance = result['final_distance_mean']
            self.model.save(self.best_path)
        print(
            f"step {self.num_timesteps:>8}  dist {result['final_distance_mean']:.4f} m  "
            f"2cm {result['success_0.02m']:.1%}", flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--total-steps', type=int, default=200_000)
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--updates-per-iteration', type=int, default=32)
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--eval-every', type=int, default=10_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='output/kinematic/sb3/seed0')
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    config = EnvConfig(max_episode_steps=args.max_steps)
    config.save(os.path.join(args.output_dir, 'env_config.json'))

    env = DummyVecEnv([
        lambda i=i: KinematicEnv(config, seed=1000 * args.seed + i) for i in range(args.num_envs)
    ])
    model = SAC(
        'MlpPolicy', env, learning_rate=3e-4, buffer_size=200_000, batch_size=256,
        gamma=args.gamma, learning_starts=5_000, train_freq=1,
        gradient_steps=args.updates_per_iteration, ent_coef='auto_0.2',
        policy_kwargs={'net_arch': [256, 256]}, seed=args.seed,
        tensorboard_log=os.path.join(args.output_dir, 'logs'),
    )
    best_path = os.path.join(args.output_dir, 'best_model.zip')
    start = time.time()
    model.learn(args.total_steps, callback=EvalCallback(config, args.eval_every, best_path))
    train_seconds = time.time() - start

    best = SAC.load(best_path)
    result = evaluate_policy(
        lambda obs: best.predict(obs, deterministic=True)[0], config, episodes=1000, seed=TEST_SEED
    )
    result.update(seed=args.seed, env_steps=model.num_timesteps, train_seconds=train_seconds)
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
