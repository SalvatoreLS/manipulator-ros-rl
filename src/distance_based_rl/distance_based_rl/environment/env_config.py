"""Environment configuration, overridable through environment variables."""

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Tuple


def _env_float(name: str, default: float) -> float:
    """Read *name* from the environment as a float, falling back to *default*."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    """Read *name* from the environment as an int, falling back to *default*."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class EnvConfig:
    """Tunable parameters shared by the ROS and kinematic environments."""

    max_episode_steps: int = field(default_factory=lambda: _env_int('MAX_STEPS_PER_EPISODE', 100))
    success_threshold: float = field(
        default_factory=lambda: _env_float('FRANKA_SUCCESS_THRESHOLD', 0.02)
    )
    report_thresholds: Tuple[float, ...] = (0.10, 0.05, 0.02)

    progress_weight: float = field(
        default_factory=lambda: _env_float('FRANKA_PROGRESS_WEIGHT', 10.0)
    )
    distance_weight: float = field(
        default_factory=lambda: _env_float('FRANKA_DISTANCE_WEIGHT', 1.0)
    )
    success_bonus: float = field(
        default_factory=lambda: _env_float('FRANKA_SUCCESS_BONUS', 0.5)
    )

    max_joint_delta: float = field(
        default_factory=lambda: _env_float('FRANKA_MAX_JOINT_DELTA', 0.1)
    )  # rad per step

    # Kinematic training only.
    start_noise: float = 0.5  # rad
    keep_pose_probability: float = 0.5
    tracking_gain: Tuple[float, float] = (0.6, 1.0)
    min_link_height: float = 0.05  # m

    # ROS only.
    state_wait_timeout_sec: float = field(
        default_factory=lambda: _env_float('FRANKA_STATE_WAIT_TIMEOUT_SEC', 5.0)
    )
    state_wait_poll_sec: float = field(
        default_factory=lambda: _env_float('FRANKA_STATE_WAIT_POLL_SEC', 0.02)
    )
    settle_min_dwell_sec: float = field(
        default_factory=lambda: _env_float('FRANKA_SETTLE_MIN_DWELL_SEC', 0.02)
    )
    settle_timeout_sec: float = field(
        default_factory=lambda: _env_float('FRANKA_SETTLE_TIMEOUT_SEC', 0.2)
    )
    settle_poll_sec: float = field(
        default_factory=lambda: _env_float('FRANKA_SETTLE_POLL_SEC', 0.01)
    )
    settle_vel_thresh: float = field(
        default_factory=lambda: _env_float('FRANKA_SETTLE_VEL_THRESH', 0.1)
    )  # rad/s

    joint_states_topic: str = field(
        default_factory=lambda: os.getenv('FRANKA_JOINT_STATES_TOPIC', '/joint_states')
    )
    target_topic: str = '/manipulator_target'
    command_topic: str = field(
        default_factory=lambda: os.getenv(
            'FRANKA_COMMAND_TOPIC', '/forward_position_controller/commands'
        )
    )

    # Spherical target volume: radius (m), azimuth (fraction of 2*pi), elevation (of pi/2).
    radius_bounds: Tuple[float, float] = (0.2, 0.75)
    azimuth_bounds: Tuple[float, float] = (-5 / 12, 5 / 12)
    elevation_bounds: Tuple[float, float] = (0.25, 0.78)

    def save(self, path: str) -> None:
        """Write the configuration to *path* as JSON."""
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'EnvConfig':
        """Read a configuration back from the JSON file at *path*."""
        with open(path, 'r') as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        tuple_fields = {
            'report_thresholds', 'tracking_gain',
            'radius_bounds', 'azimuth_bounds', 'elevation_bounds',
        }
        kwargs = {
            k: (tuple(v) if k in tuple_fields else v)
            for k, v in data.items() if k in known
        }
        return cls(**kwargs)
