"""Offline tests for the ROS and kinematic environments; no simulator required."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from geometry_msgs.msg import Point
import numpy as np
import pytest

from distance_based_rl.environment.arm_env import (
    ManipulatorEnv,
    State,
    StateActionReward,
)
from distance_based_rl.environment import core
from distance_based_rl.environment.data_handler import DataHandler
from distance_based_rl.environment.env_config import EnvConfig
from distance_based_rl.environment.kinematic_env import (
    evaluate_policy,
    KinematicEnv,
    VecKinematicEnv,
)


def make_handler(config=None, seed=None):
    """Build a DataHandler without touching ROS 2."""
    with patch.object(DataHandler, '__init__', lambda self: None):
        handler = DataHandler()
    handler._init_state(config, seed)
    handler._ros_ready = True
    handler.target_publisher_ = MagicMock()
    handler.commands_publisher_ = MagicMock()
    return handler


def joint_message(positions, names=None, velocities=()):
    msg = MagicMock()
    msg.name = names or [f'fr3_joint{i}' for i in range(1, 8)]
    msg.position = list(positions)
    msg.velocity = list(velocities)
    return msg


def make_env(config=None):
    """Build a ManipulatorEnv with ROS2 fully patched out and a mock node attached."""
    with patch('distance_based_rl.environment.arm_env.rclpy') as mock_rclpy, \
         patch('distance_based_rl.environment.arm_env.MultiThreadedExecutor'), \
         patch('distance_based_rl.environment.arm_env.DataHandler'):
        mock_rclpy.ok.return_value = False
        env = ManipulatorEnv(config=config)
    env.node = MagicMock()
    return env


class TestState:
    """The observation vector built from raw ROS2 data."""

    def test_normalize_vector_pads_and_truncates(self):
        assert State._normalize_vector(None, 3) == (0.0, 0.0, 0.0)
        assert State._normalize_vector((1.0,), 3) == (1.0, 0.0, 0.0)
        assert State._normalize_vector(tuple(range(10)), 7) == tuple(float(i) for i in range(7))
        assert State._normalize_vector(np.array([1.0, 2.0]), 2) == (1.0, 2.0)

    def test_observation_layout(self):
        state = State.from_sources((0.75, 0.0, 0.0), (0.0, 0.75, 0.0), [np.pi] * 7)
        vec = state.as_vector()

        assert vec.shape == (State.vector_dim(),)
        assert vec.dtype == np.float32
        np.testing.assert_allclose(vec[0:3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(vec[3:6], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(vec[6:9], [-1.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(vec[9:16], [1.0] * 7, atol=1e-6)
        np.testing.assert_allclose(vec[16], np.sqrt(2.0), rtol=1e-6)

    def test_replay_tuple_round_trip(self):
        s = State.from_sources(manipulator_position=(0.1, 0.2, 0.3))
        ns = State.from_sources(manipulator_position=(0.2, 0.2, 0.3))
        transition = StateActionReward(s, np.ones(7), 1.5, ns, True)

        state_v, action_v, reward, next_v, done = transition.as_replay_tuple()

        assert state_v.shape == (State.vector_dim(),)
        assert next_v.shape == (State.vector_dim(),)
        assert action_v.shape == (7,)
        assert reward == 1.5
        assert done is True


class TestDataHandlerCallbacks:
    """State ingestion from ROS 2."""

    def test_no_state_before_first_message(self):
        handler = make_handler()
        assert handler.get_manipulator_position() is None
        assert handler.get_joint_positions() is None

    def test_target_callback_updates_target(self):
        handler = make_handler()
        handler.target_callback(Point(x=0.5, y=0.6, z=0.7))
        assert handler.get_target_position() == (0.5, 0.6, 0.7)

    def test_joint_state_is_reordered_by_name(self):
        handler = make_handler()
        names = [f'fr3_joint{i}' for i in range(7, 0, -1)]
        values = [0.1 * i for i in range(7, 0, -1)]

        handler._joint_state_callback(joint_message(values, names, values))

        expected = [0.1 * i for i in range(1, 8)]
        np.testing.assert_allclose(handler.get_joint_positions(), expected)
        np.testing.assert_allclose(handler.get_joint_velocities(), expected)

    def test_joint_state_sets_flange_position(self):
        handler = make_handler()
        handler._joint_state_callback(joint_message(core.HOME_POSITION))
        np.testing.assert_allclose(
            handler.get_manipulator_position(),
            core.forward_kinematics(core.HOME_POSITION)[0][0],
        )

    def test_gripper_message_is_ignored(self):
        handler = make_handler()
        handler._joint_state_callback(joint_message([0.01], ['fr3_finger_joint1']))
        assert handler.get_joint_positions() is None


class TestDataHandlerCommands:
    """The action interface: incremental joint deltas, clipped to hardware limits."""

    def test_publish_command_is_incremental(self):
        handler = make_handler()
        handler._joint_positions = tuple(core.HOME_POSITION)

        handler.publish_command(np.array([1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0]))

        sent = np.asarray(handler.commands_publisher_.publish.call_args[0][0].data)
        delta = handler.config.max_joint_delta
        np.testing.assert_allclose(
            sent[:3] - core.HOME_POSITION[:3], [delta, -delta, 0.5 * delta], atol=1e-9
        )

    def test_publish_command_clips_action_before_scaling(self):
        """An out-of-range action must saturate at one delta, not scale past it."""
        handler = make_handler()
        home = core.HOME_POSITION
        handler._joint_positions = tuple(home.tolist())

        handler.publish_command(np.array([5.0] * 7))

        sent = np.asarray(handler.commands_publisher_.publish.call_args[0][0].data)
        expected = np.clip(
            home + handler.config.max_joint_delta,
            core.JOINT_LOW,
            core.JOINT_HIGH,
        )
        np.testing.assert_allclose(sent, expected, atol=1e-9)

    def test_publish_command_respects_joint_limits(self):
        handler = make_handler()
        handler._joint_positions = tuple(core.JOINT_HIGH.tolist())

        handler.publish_command(np.ones(7))

        sent = np.asarray(handler.commands_publisher_.publish.call_args[0][0].data)
        assert np.all(sent <= core.JOINT_HIGH + 1e-9)
        assert np.all(sent >= core.JOINT_LOW - 1e-9)

    def test_publish_command_without_joint_feedback_fails(self):
        """Incremental control is impossible without knowing the current pose."""
        handler = make_handler()
        handler._joint_positions = None

        assert handler.publish_command(np.zeros(7)) is False
        handler.commands_publisher_.publish.assert_not_called()

    def test_publish_command_when_ros_not_ready(self):
        handler = make_handler()
        handler._ros_ready = False
        assert handler.publish_command(np.zeros(7)) is False

    def test_go_home_publishes_home_configuration(self):
        handler = make_handler()
        assert handler.go_home() is True
        sent = handler.commands_publisher_.publish.call_args[0][0].data
        np.testing.assert_allclose(sent, core.HOME_POSITION, atol=1e-9)


class TestTargetSampling:
    """Targets must land inside the reachable, singularity-free workspace."""

    @staticmethod
    def _spherical(target):
        x, y, z = target
        r = float(np.linalg.norm([x, y, z]))
        elevation = float(np.arcsin(z / r))
        azimuth = float(np.arctan2(y, x))
        return r, azimuth, elevation

    def test_samples_stay_inside_configured_volume(self):
        handler = make_handler(seed=0)
        cfg = handler.config
        r_lo, r_hi = cfg.radius_bounds
        az_lo, az_hi = (b * 2.0 * np.pi for b in cfg.azimuth_bounds)
        el_lo, el_hi = (b * np.pi / 2.0 for b in cfg.elevation_bounds)

        for _ in range(200):
            assert handler.set_random_target() is True
            r, azimuth, elevation = self._spherical(handler.get_target_position())

            assert r_lo - 1e-9 <= r <= r_hi + 1e-9
            assert az_lo - 1e-9 <= azimuth <= az_hi + 1e-9
            assert el_lo - 1e-9 <= elevation <= el_hi + 1e-9

    def test_samples_are_above_the_floor(self):
        handler = make_handler(seed=1)
        cfg = handler.config
        floor = cfg.radius_bounds[0] * np.sin(cfg.elevation_bounds[0] * np.pi / 2.0)

        for _ in range(200):
            handler.set_random_target()
            assert handler.get_target_position()[2] >= floor - 1e-9

    def test_seeded_sampling_is_reproducible(self):
        a = make_handler(seed=42)
        b = make_handler(seed=42)
        c = make_handler(seed=43)

        a.set_random_target()
        b.set_random_target()
        c.set_random_target()

        assert a.get_target_position() == b.get_target_position()
        assert a.get_target_position() != c.get_target_position()

    def test_reseeding_replays_the_same_sequence(self):
        handler = make_handler(seed=7)
        first = [(handler.set_random_target(), handler.get_target_position())[1] for _ in range(3)]

        handler.seed(7)
        again = [(handler.set_random_target(), handler.get_target_position())[1] for _ in range(3)]

        assert first == again

    def test_does_not_touch_global_numpy_state(self):
        """Sampling must not perturb the global RNG other components rely on."""
        handler = make_handler(seed=3)
        np.random.seed(123)
        before = np.random.rand()

        np.random.seed(123)
        handler.set_random_target()
        after = np.random.rand()

        assert before == after

    def test_target_is_published_and_cached(self):
        handler = make_handler(seed=0)
        handler.set_random_target()

        handler.target_publisher_.publish.assert_called_once()
        published = handler.target_publisher_.publish.call_args[0][0]
        assert handler.get_target_position() == (published.x, published.y, published.z)

    def test_returns_false_when_ros_not_ready(self):
        handler = make_handler()
        handler._ros_ready = False
        assert handler.set_random_target() is False


class TestManipulatorEnvSpaces:
    """Gymnasium API surface."""

    def test_observation_space_matches_state_layout(self):
        env = make_env()
        assert env.observation_space.shape == (State.vector_dim(),)
        assert env.observation_space.dtype == np.float32

    def test_action_space_is_seven_normalised_joints(self):
        env = make_env()
        assert env.action_space.shape == (7,)
        assert env.action_space.low[0] == -1.0
        assert env.action_space.high[0] == 1.0


class TestManipulatorEnvStep:
    """Reward, episode end and the guard against missing ROS 2 data."""

    @staticmethod
    def _env_with_positions(ee, target, config=None):
        env = make_env(config=config)
        env.node.get_manipulator_position.return_value = ee
        env.node.get_target_position.return_value = target
        env.node.get_joint_positions.return_value = tuple([0.0] * 7)
        env.node.publish_command.return_value = True
        env._wait_until_settled = lambda: None
        return env

    def test_first_step_has_no_progress_term(self):
        env = self._env_with_positions((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        _, reward, terminated, truncated, info = env.step(np.zeros(7))
        assert reward == pytest.approx(-env.config.distance_weight)
        assert info['progress'] == pytest.approx(0.0)
        assert info['distance'] == pytest.approx(1.0)
        assert not terminated and not truncated

    @pytest.mark.parametrize('x', [0.4, -0.2])
    def test_progress_term(self, x):
        env = self._env_with_positions((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        env.step(np.zeros(7))
        env.node.get_manipulator_position.return_value = (x, 0.0, 0.0)

        _, reward, _, _, info = env.step(np.zeros(7))

        assert info['progress'] == pytest.approx(x)
        assert reward == pytest.approx(
            env.config.progress_weight * x - env.config.distance_weight * (1.0 - x)
        )

    def test_reaching_target_pays_bonus_and_continues(self):
        env = self._env_with_positions((0.0, 0.0, 0.0), (0.01, 0.0, 0.0))
        _, reward, terminated, truncated, info = env.step(np.zeros(7))
        assert info['success'] is True
        assert not terminated and not truncated
        assert reward == pytest.approx(
            env.config.success_bonus - env.config.distance_weight * 0.01
        )

    def test_success_reported_at_every_threshold(self):
        env = self._env_with_positions((0.0, 0.0, 0.0), (0.07, 0.0, 0.0))
        info = env.step(np.zeros(7))[-1]
        assert info['success_at'] == {'0.10': True, '0.05': False, '0.02': False}

    def test_truncates_at_step_budget(self):
        env = self._env_with_positions(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), config=EnvConfig(max_episode_steps=3)
        )
        assert [env.step(np.zeros(7))[3] for _ in range(3)] == [False, False, True]

    def test_missing_position_does_not_fake_success(self):
        env = self._env_with_positions(None, (1.0, 0.0, 0.0))

        _, reward, terminated, _, info = env.step(np.zeros(7))

        assert terminated is False
        assert reward == 0.0
        assert info['success'] is False

    def test_step_publishes_the_action(self):
        env = self._env_with_positions((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        action = np.full(7, 0.25)

        env.step(action)

        np.testing.assert_array_equal(env.node.publish_command.call_args[0][0], action)


class TestManipulatorEnvLifecycle:
    """Resource handling around rclpy."""

    def test_close_does_not_shutdown_rclpy_it_does_not_own(self):
        env = make_env()
        env._owns_rclpy = False
        env.executor = MagicMock()
        env.spin_thread = None

        with patch('distance_based_rl.environment.arm_env.rclpy') as mock_rclpy:
            mock_rclpy.ok.return_value = True
            env.close()
            mock_rclpy.shutdown.assert_not_called()

    def test_close_shuts_down_rclpy_it_owns(self):
        env = make_env()
        env._owns_rclpy = True
        env.executor = MagicMock()
        env.spin_thread = None

        with patch('distance_based_rl.environment.arm_env.rclpy') as mock_rclpy:
            mock_rclpy.ok.return_value = True
            env.close()
            mock_rclpy.shutdown.assert_called_once()


class TestEnvConfig:
    """Configuration is the serialisable description of a run."""

    def test_environment_variables_are_honoured(self, monkeypatch):
        monkeypatch.setenv('FRANKA_MAX_JOINT_DELTA', '0.25')
        monkeypatch.setenv('MAX_STEPS_PER_EPISODE', '123')
        config = EnvConfig()
        assert config.max_joint_delta == 0.25
        assert config.max_episode_steps == 123

    def test_malformed_environment_variable_falls_back(self, monkeypatch):
        monkeypatch.setenv('FRANKA_MAX_JOINT_DELTA', 'not-a-number')
        assert EnvConfig().max_joint_delta == 0.1

    def test_explicit_arguments_win_over_environment(self, monkeypatch):
        monkeypatch.setenv('MAX_STEPS_PER_EPISODE', '123')
        assert EnvConfig(max_episode_steps=7).max_episode_steps == 7

    def test_save_load_round_trip(self, tmp_path):
        config = EnvConfig(max_episode_steps=42, success_threshold=0.03)
        path = str(tmp_path / 'env_config.json')

        config.save(path)
        loaded = EnvConfig.load(path)

        assert loaded.max_episode_steps == 42
        assert loaded.success_threshold == 0.03
        assert loaded.report_thresholds == config.report_thresholds


class TestKinematics:
    """The forward kinematics must agree with the FR3 URDF parameters."""

    def test_matches_franka_description(self):
        yaml = pytest.importorskip('yaml')
        path = (Path(__file__).resolve().parents[2]
                / 'franka_description/robots/fr3/kinematics.yaml')
        if not path.exists():
            pytest.skip('franka_description not fetched')
        frames = yaml.safe_load(path.read_text())
        rng = np.random.default_rng(0)
        for q in rng.uniform(core.JOINT_LOW, core.JOINT_HIGH, (20, 7)):
            transform = np.eye(4)
            for i in range(1, 9):
                k = frames[f'joint{i}']['kinematic']
                assert k['pitch'] == 0 and k['yaw'] == 0
                c, s = np.cos(k['roll']), np.sin(k['roll'])
                transform = transform @ np.array([
                    [1, 0, 0, k['x']], [0, c, -s, k['y']], [0, s, c, k['z']], [0, 0, 0, 1],
                ])
                if i < 8:
                    c, s = np.cos(q[i - 1]), np.sin(q[i - 1])
                    transform = transform @ np.array([
                        [c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                    ])
            np.testing.assert_allclose(
                core.forward_kinematics(q)[0][0], transform[:3, 3], atol=1e-9
            )

    def test_home_is_within_limits(self):
        assert np.all(core.HOME_POSITION > core.JOINT_LOW)
        assert np.all(core.HOME_POSITION < core.JOINT_HIGH)


class TestKinematicEnv:
    """The simulator-free environment."""

    def test_gymnasium_api(self):
        from gymnasium.utils.env_checker import check_env
        check_env(KinematicEnv(seed=0), skip_render_check=True)

    def test_observation_matches_ros_environment(self):
        env = VecKinematicEnv(1, seed=0)
        obs = env.reset()
        state = State.from_sources(env.ee[0], env.target[0], env.q[0])
        np.testing.assert_allclose(obs[0], state.as_vector(), atol=1e-6)

    def test_seeded_rollouts_match(self):
        a, b = VecKinematicEnv(4, seed=3), VecKinematicEnv(4, seed=3)
        np.testing.assert_array_equal(a.reset(), b.reset())

    def test_joint_limits_and_floor_hold(self):
        env = VecKinematicEnv(16, seed=0)
        env.reset()
        rng = np.random.default_rng(0)
        for _ in range(200):
            env.step(np.sign(rng.uniform(-1, 1, (16, 7))))
            assert np.all(env.q >= core.JOINT_LOW) and np.all(env.q <= core.JOINT_HIGH)
            assert np.all(
                core.forward_kinematics(env.q)[1] >= env.config.min_link_height - 1e-9
            )

    def test_reset_only_touches_finished_envs(self):
        env = VecKinematicEnv(3, seed=0)
        env.reset()
        target = env.target.copy()
        env.reset_done(np.array([False, True, False]))
        np.testing.assert_array_equal(env.target[[0, 2]], target[[0, 2]])
        assert not np.array_equal(env.target[1], target[1])

    def test_idle_policy_fails_evaluation(self):
        result = evaluate_policy(lambda obs: np.zeros((len(obs), 7)), episodes=50)
        assert result['success_0.02m'] < 0.1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
