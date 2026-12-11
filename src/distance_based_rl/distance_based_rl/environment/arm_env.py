"""Gymnasium environment driving the arm through ROS 2."""

import threading
import time
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from .core import build_observation, compute_reward, HOME_POSITION, OBS_DIM
from .data_handler import DataHandler
from .env_config import EnvConfig


class State:
    """Arm and target state."""

    def __init__(self, manipulator_position, target_position, joint_positions):
        self.manipulator_position = manipulator_position
        self.target_position = target_position
        self.joint_positions = joint_positions

    @staticmethod
    def _normalize_vector(values, size):
        values = () if values is None else tuple(float(v) for v in values)
        return (values + (0.0,) * size)[:size]

    @classmethod
    def from_sources(cls, manipulator_position=None, target_position=None, joint_positions=None):
        return cls(
            manipulator_position=cls._normalize_vector(manipulator_position, 3),
            target_position=cls._normalize_vector(target_position, 3),
            joint_positions=cls._normalize_vector(joint_positions, 7),
        )

    def as_vector(self) -> np.ndarray:
        return build_observation(
            self.manipulator_position, self.target_position, self.joint_positions
        )

    @staticmethod
    def vector_dim() -> int:
        return OBS_DIM


class StateActionReward:
    """A single transition for the replay buffer."""

    def __init__(self, state: State, action: np.ndarray, reward: float,
                 next_state: State, done: bool):
        self.state = state
        self.action = action
        self.reward = reward
        self.next_state = next_state
        self.done = done

    def as_replay_tuple(self):
        return (
            self.state.as_vector(),
            np.asarray(self.action, dtype=np.float32),
            float(self.reward),
            self.next_state.as_vector(),
            bool(self.done),
        )


class ManipulatorEnv(gym.Env):
    """
    Reaching task over a live ROS 2 control stack.

    Episodes run for a fixed number of steps, so the policy must reach the target and hold.
    """

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        external_target: bool = False,
        home_on_reset: bool = True,
        seed: Optional[int] = None,
    ):
        """
        Connect to ROS 2.

        ``external_target`` waits for a target on /manipulator_target instead of sampling one.
        ``home_on_reset`` sends the arm home before each episode.
        """
        super(ManipulatorEnv, self).__init__()

        self.config = config if config is not None else EnvConfig()
        self._ros_ready = False
        self.executor = None
        self.spin_thread = None
        self.target_position = None
        self._external_target = bool(external_target)
        self._home_on_reset = bool(home_on_reset)

        self._owns_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True

        self.node = DataHandler(config=self.config, seed=seed)

        if rclpy.ok():
            try:
                self.executor = MultiThreadedExecutor()
                self.executor.add_node(self.node)

                self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
                self.spin_thread.start()
                self._ros_ready = True
            except Exception:
                self.executor = None
                self.spin_thread = None

        self._max_episode_steps = self.config.max_episode_steps
        self._step_count = 0
        self._prev_distance = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        if seed is not None:
            self.action_space.seed(seed)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(State.vector_dim(),),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        """
        Start a new episode and return the initial observation.

        Sets a new random target in the ROS2 environment and waits for valid state and
        target data before returning.
        """
        super().reset(seed=seed)

        if seed is not None:
            self.node.seed(seed)
            self.action_space.seed(seed)

        if self._home_on_reset:
            if self.node.go_home():
                self._wait_until_home()
            else:
                self.node.get_logger().warning("Failed to command home pose on reset")

        if self._external_target:
            print("⏳ Waiting for externally published target on /manipulator_target")
        elif not self.node.set_random_target():
            self.node.get_logger().warning('Failed to set a new target; keeping the last one')

        self.target_position = self.node.get_target_position()

        timeout_sec = self.config.state_wait_timeout_sec
        poll_interval_sec = self.config.state_wait_poll_sec
        deadline = time.monotonic() + max(0.0, timeout_sec)
        next_info_log = time.monotonic() + 0.5
        while rclpy.ok() and (self.node.get_manipulator_position() is None or self.node.get_target_position() is None):
            now = time.monotonic()
            if now >= deadline:
                self.node.get_logger().warning('Timeout waiting for robot state or target')
                break
            if now >= next_info_log:
                self.node.get_logger().info('Waiting for robot state and target...')
                next_info_log = now + 0.5
            time.sleep(max(0.0, poll_interval_sec))

        self._step_count = 0
        state = self._build_state()
        self._prev_distance = self._current_distance()
        return state.as_vector(), {"state": state}

    def _current_distance(self):
        """Return the EE-to-target distance, or None when either position is missing."""
        curr_pos = self.node.get_manipulator_position()
        target_pos = self.node.get_target_position()
        if curr_pos is None or target_pos is None:
            return None
        return float(np.linalg.norm(
            np.array(curr_pos, dtype=np.float64) - np.array(target_pos, dtype=np.float64)
        ))

    def step(self, action):
        """Command the arm, wait for it to settle, and score the result."""
        if not self.node.publish_command(action):
            self.node.get_logger().warning('ROS2 not ready, failed to publish action command')
        self._wait_until_settled()

        self._step_count += 1
        truncated = self._step_count >= self._max_episode_steps
        distance = self._current_distance()
        next_state = self._build_state()

        if distance is None:
            self.node.get_logger().warning('Position data unavailable during step')
            self._prev_distance = None
            return next_state.as_vector(), 0.0, False, truncated, {
                'state': next_state, 'success': False,
            }

        prev_distance = distance if self._prev_distance is None else self._prev_distance
        reward = float(compute_reward(prev_distance, distance, self.config))
        self._prev_distance = distance

        return next_state.as_vector(), reward, False, truncated, {
            'state': next_state,
            'success': distance < self.config.success_threshold,
            'distance': distance,
            'progress': prev_distance - distance,
            'success_at': {f'{t:.2f}': distance < t for t in self.config.report_thresholds},
            'steps': self._step_count,
        }

    def _wait_until_home(self) -> None:
        deadline = time.monotonic() + self.config.state_wait_timeout_sec
        while time.monotonic() < deadline:
            q = self.node.get_joint_positions()
            if q is not None and np.max(np.abs(np.array(q) - HOME_POSITION)) < 0.02:
                return
            time.sleep(self.config.state_wait_poll_sec)
        self.node.get_logger().warning('Arm did not reach home before the timeout')

    def _wait_until_settled(self) -> None:
        """Block until the joints stop moving or the settle timeout expires."""
        min_dwell = self.config.settle_min_dwell_sec
        timeout = self.config.settle_timeout_sec
        poll = self.config.settle_poll_sec
        vel_thresh = self.config.settle_vel_thresh

        time.sleep(max(0.0, min_dwell))

        deadline = time.monotonic() + max(0.0, timeout)
        while rclpy.ok() and time.monotonic() < deadline:
            vels = self.node.get_joint_velocities()
            if vels is not None and float(np.max(np.abs(np.asarray(vels, dtype=np.float64)))) < vel_thresh:
                return
            time.sleep(max(0.0, poll))

    def get_state(self) -> State:
        """Return the current environment state as a :class:`State` object."""
        return self._build_state()

    def _build_state(self) -> State:
        return State.from_sources(
            manipulator_position=self.node.get_manipulator_position(),
            target_position=self.node.get_target_position(),
            joint_positions=self.node.get_joint_positions(),
        )

    def close(self):
        """Tear down ROS resources owned by this environment."""
        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None
        if self.spin_thread is not None:
            self.spin_thread.join(timeout=5.0)
            self.spin_thread = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if self._owns_rclpy and rclpy.ok():
            rclpy.shutdown()
            self._owns_rclpy = False
