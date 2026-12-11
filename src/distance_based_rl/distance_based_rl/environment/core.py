"""Robot model, observation and reward shared by the ROS and kinematic environments."""

import numpy as np

NUM_JOINTS = 7
EE_SCALE = 0.75
OBS_DIM = 3 + 3 + 3 + NUM_JOINTS + 1

# FR3 limits and link frames, from franka_description/robots/fr3.
JOINT_LOW = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
JOINT_HIGH = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])
HOME_POSITION = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

_HALF_PI = np.pi / 2
_JOINT_FRAMES = (
    ((0.0, 0.0, 0.333), 0.0),
    ((0.0, 0.0, 0.0), -_HALF_PI),
    ((0.0, -0.316, 0.0), _HALF_PI),
    ((0.0825, 0.0, 0.0), _HALF_PI),
    ((-0.0825, 0.384, 0.0), -_HALF_PI),
    ((0.0, 0.0, 0.0), _HALF_PI),
    ((0.088, 0.0, 0.0), _HALF_PI),
)
_FLANGE_OFFSET = np.array([0.0, 0.0, 0.107])


def _joint_transforms():
    for xyz, roll in _JOINT_FRAMES:
        c, s = np.cos(roll), np.sin(roll)
        yield np.array(xyz), np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


_JOINT_TRANSFORMS = tuple(_joint_transforms())


def forward_kinematics(q):
    """Return flange positions ``(n, 3)`` and the lowest elbow-to-flange height ``(n,)``."""
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    n = len(q)
    rot = np.tile(np.eye(3), (n, 1, 1))
    pos = np.zeros((n, 3))
    lowest = np.full(n, np.inf)
    for i, (xyz, roll) in enumerate(_JOINT_TRANSFORMS):
        pos = pos + rot @ xyz
        if i >= 3:
            lowest = np.minimum(lowest, pos[:, 2])
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        rot = rot @ roll
        x, y = rot[:, :, 0], rot[:, :, 1]
        rot = np.stack(
            [x * c[:, None] + y * s[:, None], y * c[:, None] - x * s[:, None], rot[:, :, 2]],
            axis=2,
        )
    ee = pos + rot @ _FLANGE_OFFSET
    return ee, np.minimum(lowest, ee[:, 2])


def sample_targets(rng, n, config):
    """Draw *n* targets uniformly by volume within the configured spherical bounds."""
    r_lo, r_hi = config.radius_bounds
    r = rng.uniform(r_lo ** 3, r_hi ** 3, n) ** (1.0 / 3.0)
    phi = rng.uniform(*config.azimuth_bounds, n) * 2.0 * np.pi
    sin_lo, sin_hi = np.sin(np.asarray(config.elevation_bounds) * _HALF_PI)
    theta = np.arcsin(rng.uniform(sin_lo, sin_hi, n))
    return np.stack(
        [r * np.cos(phi) * np.cos(theta), r * np.sin(phi) * np.cos(theta), r * np.sin(theta)],
        axis=1,
    )


def build_observation(ee, target, q):
    """Assemble normalised observations; accepts single states or batches."""
    ee, target, q = (np.asarray(v, dtype=np.float64) for v in (ee, target, q))
    delta = target - ee
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    return np.concatenate(
        [ee / EE_SCALE, target / EE_SCALE, delta / EE_SCALE, q / np.pi, distance / EE_SCALE],
        axis=-1,
    ).astype(np.float32)


def apply_action(q, action, max_delta):
    """Return the joint target for an incremental action, clipped to the FR3 limits."""
    return np.clip(q + np.clip(action, -1.0, 1.0) * max_delta, JOINT_LOW, JOINT_HIGH)


def compute_reward(prev_distance, distance, config):
    """Reward progress, penalise remaining distance, pay a bonus for staying on target."""
    return (
        config.progress_weight * (prev_distance - distance)
        - config.distance_weight * distance
        + config.success_bonus * (distance < config.success_threshold)
    )
