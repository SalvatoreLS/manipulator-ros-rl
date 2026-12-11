"""Reaching environments: ``ManipulatorReach-v0`` (ROS 2) and ``KinematicReach-v0``."""

from gymnasium.envs.registration import register, registry

from .env_config import EnvConfig
from .kinematic_env import evaluate_policy, KinematicEnv, VecKinematicEnv

ENV_ID = 'ManipulatorReach-v0'
KINEMATIC_ENV_ID = 'KinematicReach-v0'

_ENTRY_POINTS = {
    ENV_ID: 'distance_based_rl.environment.arm_env:ManipulatorEnv',
    KINEMATIC_ENV_ID: 'distance_based_rl.environment.kinematic_env:KinematicEnv',
}

for _id, _entry_point in _ENTRY_POINTS.items():
    if _id not in registry:
        register(id=_id, entry_point=_entry_point, order_enforce=False)

__all__ = [
    'ENV_ID',
    'EnvConfig',
    'evaluate_policy',
    'KINEMATIC_ENV_ID',
    'KinematicEnv',
    'VecKinematicEnv',
]
