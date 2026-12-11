"""ROS 2 node that reads arm state and publishes joint commands and targets."""

import threading
from typing import Optional, Tuple

from geometry_msgs.msg import Point
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .core import apply_action, forward_kinematics, HOME_POSITION, sample_targets
from .env_config import EnvConfig

JOINT_NAMES = tuple(f'fr3_joint{i}' for i in range(1, 8))


class DataHandler(Node):
    """Thread-safe bridge between the environment and the ROS 2 graph."""

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None):
        """Create subscriptions and publishers; ``seed`` drives target sampling."""
        self._init_state(config, seed)
        super().__init__('data_monitor')
        self.create_subscription(
            JointState, self.config.joint_states_topic, self._joint_state_callback, 10
        )
        self.create_subscription(Point, self.config.target_topic, self.target_callback, 10)
        self.target_publisher_ = self.create_publisher(Point, self.config.target_topic, 10)
        self.commands_publisher_ = self.create_publisher(
            Float64MultiArray, self.config.command_topic, 10
        )
        self._ros_ready = True

    def _init_state(self, config, seed):
        self.config = config if config is not None else EnvConfig()
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._target = None
        self._joint_positions = None
        self._joint_velocities = None
        self._manipulator_position = None
        self._ros_ready = False

    def _joint_state_callback(self, msg):
        """Update joint state and derive the flange position from it."""
        index = {name: i for i, name in enumerate(msg.name)}
        if not msg.position or not all(name in index for name in JOINT_NAMES):
            return
        order = [index[name] for name in JOINT_NAMES]
        positions = tuple(float(msg.position[i]) for i in order)
        velocities = None
        if len(msg.velocity) > max(order):
            velocities = tuple(float(msg.velocity[i]) for i in order)
        ee = tuple(float(v) for v in forward_kinematics(positions)[0][0])
        with self._lock:
            self._joint_positions = positions
            self._manipulator_position = ee
            if velocities is not None:
                self._joint_velocities = velocities

    def target_callback(self, msg):
        with self._lock:
            self._target = (msg.x, msg.y, msg.z)

    def seed(self, seed: Optional[int]) -> None:
        """Reseed target sampling."""
        self._rng = np.random.default_rng(seed)

    def set_random_target(self) -> bool:
        """Sample and publish a new target; return False when ROS is not ready."""
        if not self._ros_ready:
            return False
        x, y, z = (float(v) for v in sample_targets(self._rng, 1, self.config)[0])
        self.target_publisher_.publish(Point(x=x, y=y, z=z))
        with self._lock:
            self._target = (x, y, z)
        return True

    def get_target_position(self) -> Optional[Tuple[float, ...]]:
        with self._lock:
            return self._target

    def get_manipulator_position(self) -> Optional[Tuple[float, ...]]:
        with self._lock:
            return self._manipulator_position

    def get_joint_positions(self) -> Optional[Tuple[float, ...]]:
        with self._lock:
            return self._joint_positions

    def get_joint_velocities(self) -> Optional[Tuple[float, ...]]:
        with self._lock:
            return self._joint_velocities

    def publish_command(self, action: np.ndarray) -> bool:
        """Command an incremental joint move; return False when ROS or joint state is missing."""
        current = self.get_joint_positions()
        if not self._ros_ready or current is None:
            return False
        target = apply_action(np.array(current), action, self.config.max_joint_delta)
        self.commands_publisher_.publish(Float64MultiArray(data=target.tolist()))
        return True

    def go_home(self) -> bool:
        """Send the arm to its home configuration."""
        if not self._ros_ready:
            return False
        self.commands_publisher_.publish(Float64MultiArray(data=HOME_POSITION.tolist()))
        return True
