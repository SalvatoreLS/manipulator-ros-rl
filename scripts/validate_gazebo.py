#!/usr/bin/env python3
"""
Evaluate a trained policy through ``ManipulatorEnv`` in Gazebo.

By default connects to a running stack. ``--launch-sim`` starts a headless Gazebo Fortress
with velocity-tracking joint controllers instead, which needs ROS 2 Humble and ros_gz but
neither Docker nor ros2_control.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOINTS = [f'fr3_joint{i}' for i in range(1, 8)]
MAX_JOINT_SPEED = 2.0


def build_world(workdir):
    """Write an SDF world holding the FR3 and return its path and resource directory."""
    prefix = workdir / 'prefix'
    index = prefix / 'share/ament_index/resource_index/packages'
    index.mkdir(parents=True)
    (index / 'franka_description').touch()
    description = ROOT / 'src/franka_description'
    (prefix / 'share/franka_description').symlink_to(description)
    env = dict(os.environ)
    env['AMENT_PREFIX_PATH'] = f"{prefix}:{env['AMENT_PREFIX_PATH']}"

    xacro = description / 'robots/fr3/fr3.urdf.xacro'
    urdf = subprocess.check_output(['xacro', str(xacro), 'hand:=false'], env=env, text=True)
    robot = ET.fromstring(urdf)
    children = {j.find('child').get('link') for j in robot.findall('joint')}
    roots = [link.get('name') for link in robot.findall('link') if link.get('name') not in children]
    if roots != ['world']:
        ET.SubElement(robot, 'link', name='world')
        fixed = ET.SubElement(robot, 'joint', name='world_joint', type='fixed')
        ET.SubElement(fixed, 'parent', link='world')
        ET.SubElement(fixed, 'child', link=roots[0])
    for link in robot.findall('link'):
        for visual in link.findall('visual'):
            link.remove(visual)
    urdf_path = workdir / 'fr3.urdf'
    ET.ElementTree(robot).write(urdf_path)

    sdf = ET.fromstring(subprocess.check_output(['ign', 'sdf', '-p', str(urdf_path)], text=True))
    model = sdf.find('model')
    ET.SubElement(
        model, 'plugin', filename='ignition-gazebo-joint-state-publisher-system',
        name='ignition::gazebo::systems::JointStatePublisher',
    )
    for joint in JOINTS:
        plugin = ET.SubElement(
            model, 'plugin', filename='ignition-gazebo-joint-position-controller-system',
            name='ignition::gazebo::systems::JointPositionController',
        )
        for key, value in (
            ('joint_name', joint), ('topic', f'/cmd/{joint}'),
            ('use_velocity_commands', 'true'), ('cmd_max', str(MAX_JOINT_SPEED)),
        ):
            ET.SubElement(plugin, key).text = value

    world = ET.parse(ROOT / 'config/worlds/rl_empty.sdf')
    world.getroot().find('world').append(model)
    path = workdir / 'world.sdf'
    world.write(path)
    return path, prefix / 'share'


class Simulator:
    """Headless Gazebo plus the ROS bridge, in private discovery domains."""

    def __init__(self, domain):
        os.environ['ROS_DOMAIN_ID'] = str(domain)
        os.environ['IGN_PARTITION'] = os.environ['GZ_PARTITION'] = f'validate{domain}'
        self._tmp = tempfile.TemporaryDirectory()
        workdir = Path(self._tmp.name)
        world, resources = build_world(workdir)
        bridge = [{
            'ros_topic_name': '/joint_states',
            'gz_topic_name': '/world/empty/model/fr3/joint_state',
            'ros_type_name': 'sensor_msgs/msg/JointState',
            'gz_type_name': 'gz.msgs.Model', 'direction': 'GZ_TO_ROS',
        }] + [{
            'ros_topic_name': f'/cmd/{joint}', 'gz_topic_name': f'/cmd/{joint}',
            'ros_type_name': 'std_msgs/msg/Float64',
            'gz_type_name': 'gz.msgs.Double', 'direction': 'ROS_TO_GZ',
        } for joint in JOINTS]
        bridge_path = workdir / 'bridge.yaml'
        bridge_path.write_text(json.dumps(bridge))
        env = dict(os.environ, IGN_GAZEBO_RESOURCE_PATH=str(resources))
        self._log = open(workdir / 'sim.log', 'w+')
        self._procs = [
            subprocess.Popen(
                command, env=env, stdout=self._log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            for command in (
                ['ign', 'gazebo', '-s', '-r', str(world)],
                ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                 '--ros-args', '-p', f'config_file:={bridge_path}'],
            )
        ]

    def log(self):
        self._log.seek(0)
        return self._log.read()

    def close(self):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for proc in self._procs:
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
            time.sleep(2)
        self._tmp.cleanup()


def split_commands(node, topic):
    """Forward the 7-joint command message to the per-joint Gazebo controllers."""
    from std_msgs.msg import Float64, Float64MultiArray

    publishers = [node.create_publisher(Float64, f'/cmd/{joint}', 10) for joint in JOINTS]

    def forward(msg):
        for publisher, value in zip(publishers, msg.data):
            publisher.publish(Float64(data=float(value)))

    node.create_subscription(Float64MultiArray, topic, forward, 10)


def evaluate(args):
    from distance_based_rl.agent.sac_agent import SACAgent
    from distance_based_rl.environment.arm_env import ManipulatorEnv
    from distance_based_rl.environment.env_config import EnvConfig

    config = EnvConfig(max_episode_steps=args.max_steps)
    env = ManipulatorEnv(config=config, seed=args.seed)
    try:
        if args.launch_sim:
            split_commands(env.node, config.command_topic)
        deadline = time.monotonic() + 60
        while env.node.get_joint_positions() is None:
            if time.monotonic() > deadline:
                raise RuntimeError('no /joint_states received')
            time.sleep(0.2)

        agent = SACAgent(env.observation_space.shape[0], 7, device='cpu')
        agent.load_model(args.load_model)
        curves, steps, start = [], 0, time.time()
        for episode in range(args.episodes):
            obs, _ = env.reset()
            curve, done = [], False
            while not done:
                action = np.zeros(7) if args.zero else agent.select_action(obs, evaluate=True)
                obs, _, _, done, info = env.step(action)
                curve.append(info.get('distance', np.nan))
                steps += 1
            curves.append(curve)
            print(f'ep {episode + 1:>3}  final {curve[-1]:.4f} m', flush=True)
    finally:
        env.close()
    curves = np.array(curves)
    final, hold = curves[:, -1], curves[:, -10:].max(axis=1)
    result = {
        'episodes': len(curves),
        'final_distance_mean': float(final.mean()),
        'final_distance_median': float(np.median(final)),
        'final_distance_max': float(final.max()),
        'steps_per_second': steps / (time.time() - start),
    }
    for t in config.report_thresholds:
        result[f'success_{t:.2f}m'] = float((final < t).mean())
        result[f'hold_{t:.2f}m'] = float((hold < t).mean())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-model', required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20_000)
    parser.add_argument('--domain-id', type=int, default=77)
    parser.add_argument('--launch-sim', action='store_true')
    parser.add_argument('--zero', action='store_true', help='Send zero actions as a control')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    simulator = Simulator(args.domain_id) if args.launch_sim else None
    try:
        result = evaluate(args)
    except Exception:
        if simulator is not None:
            print(simulator.log())
        raise
    finally:
        if simulator is not None:
            simulator.close()
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
