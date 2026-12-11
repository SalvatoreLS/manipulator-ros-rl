"""Simulator-free reaching environments based on FR3 forward kinematics."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .core import (
    apply_action, build_observation, compute_reward, forward_kinematics, HOME_POSITION,
    JOINT_HIGH, JOINT_LOW, NUM_JOINTS, OBS_DIM, sample_targets,
)
from .env_config import EnvConfig


class VecKinematicEnv:
    """Batch of independent arms that reset themselves at the end of each episode."""

    def __init__(self, num_envs, config=None, seed=None, randomize=True):
        self.num_envs = num_envs
        self.config = config if config is not None else EnvConfig()
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.q = np.tile(HOME_POSITION, (num_envs, 1))
        self.target = np.zeros((num_envs, 3))
        self.gain = np.ones(num_envs)
        self.steps = np.zeros(num_envs, dtype=int)

    def reset(self):
        self._reset_envs(np.ones(self.num_envs, dtype=bool), allow_keep_pose=False)
        if self.randomize and self.num_envs > 1:
            # Staggered episodes keep the replay data varied.
            self.steps = self.rng.integers(0, self.config.max_episode_steps, self.num_envs)
        return self.observe()

    def observe(self):
        return build_observation(self.ee, self.target, self.q)

    def step(self, action):
        """Return next observation, reward, truncation flags and distance before any reset."""
        prev_distance = self.distance
        commanded = apply_action(self.q, action, self.config.max_joint_delta)
        q = self.q + self.gain[:, None] * (commanded - self.q)
        ee, lowest = forward_kinematics(q)
        blocked = lowest < self.config.min_link_height
        self.q = np.where(blocked[:, None], self.q, q)
        self.ee = np.where(blocked[:, None], self.ee, ee)
        self.distance = np.linalg.norm(self.target - self.ee, axis=1)
        self.steps += 1
        reward = compute_reward(prev_distance, self.distance, self.config)
        return self.observe(), reward, self.steps >= self.config.max_episode_steps, self.distance

    def reset_done(self, done):
        """Reset the flagged environments and return the resulting observations."""
        if done.any():
            self._reset_envs(done)
        return self.observe()

    def _reset_envs(self, mask, allow_keep_pose=True):
        n = int(mask.sum())
        q = np.tile(HOME_POSITION, (n, 1))
        gain = np.ones(n)
        if self.randomize:
            noise = self.config.start_noise
            noisy = np.clip(q + self.rng.uniform(-noise, noise, q.shape), JOINT_LOW, JOINT_HIGH)
            safe = forward_kinematics(noisy)[1] >= self.config.min_link_height
            q = np.where(safe[:, None], noisy, q)
            if allow_keep_pose:
                keep = self.rng.random(n) < self.config.keep_pose_probability
                q = np.where(keep[:, None], self.q[mask], q)
            gain = self.rng.uniform(*self.config.tracking_gain, n)
        self.q[mask] = q
        self.gain[mask] = gain
        self.target[mask] = sample_targets(self.rng, n, self.config)
        self.steps[mask] = 0
        self.ee = forward_kinematics(self.q)[0]
        self.distance = np.linalg.norm(self.target - self.ee, axis=1)


class KinematicEnv(gym.Env):
    """Single-arm Gymnasium wrapper around :class:`VecKinematicEnv`."""

    def __init__(self, config=None, seed=None, randomize=True):
        self._vec = VecKinematicEnv(1, config, seed, randomize)
        self._started = False
        self.action_space = spaces.Box(-1.0, 1.0, (NUM_JOINTS,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._vec.rng = np.random.default_rng(seed)
        if self._started and seed is None:
            obs = self._vec.reset_done(np.ones(1, dtype=bool))
        else:
            obs = self._vec.reset()
        self._started = True
        return obs[0], {}

    def step(self, action):
        obs, reward, truncated, distance = self._vec.step(np.asarray(action)[None])
        success = bool(distance[0] < self._vec.config.success_threshold)
        return obs[0], float(reward[0]), False, bool(truncated[0]), {
            'distance': float(distance[0]), 'success': success,
        }


def evaluate_policy(policy, config=None, episodes=500, seed=10_000):
    """Run *policy* deterministically from home and report reach-and-hold accuracy."""
    env = VecKinematicEnv(episodes, config, seed, randomize=False)
    obs = env.reset()
    history = []
    for _ in range(env.config.max_episode_steps):
        obs, _, _, distance = env.step(policy(obs))
        history.append(distance)
    history = np.array(history)
    final, hold = history[-1], history[-10:].max(axis=0)
    result = {
        'final_distance_mean': float(final.mean()),
        'final_distance_median': float(np.median(final)),
    }
    for t in env.config.report_thresholds:
        reached = history < t
        result[f'success_{t:.2f}m'] = float((final < t).mean())
        result[f'hold_{t:.2f}m'] = float((hold < t).mean())
        hit = reached.any(axis=0)
        steps = reached.argmax(axis=0)[hit] + 1
        result[f'median_steps_{t:.2f}m'] = float(np.median(steps)) if hit.any() else None
    return result
