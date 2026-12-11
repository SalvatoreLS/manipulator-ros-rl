# Distance-based RL for a Franka FR3 in ROS 2 + Gazebo

A reinforcement-learning reaching task for a 7-DOF Franka FR3, built as a **Gymnasium
environment over a live ROS 2 control stack** and trained with a **Soft Actor-Critic agent
written from scratch in PyTorch**.

The agent observes the arm's joint positions, its end-effector and a random target, and
commands incremental joint moves through `ros2_control`. It is trained on the arm's
kinematics in about 14 minutes, then runs unchanged through ROS 2.

The interesting part is not the algorithm — SAC is standard — but the interface: making a
message-passing, asynchronous, real-time robot stack behave like a synchronous
`env.step()` without lying to the learner about what happened. Those decisions are written
up in **[docs/DESIGN.md](docs/DESIGN.md)**.

![Success rate](docs/figures/success_rate.png)

---

## Status

Three seeds reach **99.8%** of unseen targets within 2 cm in the training environment, and
**148 of 150** in Gazebo with `ros2_control`. Stable-Baselines3 SAC gives matching results.

Nothing has been run on real hardware. See
[docs/RESULTS.md](docs/RESULTS.md) for the full results and limitations.

---

## What is in this repository

| Path | Contents |
|---|---|
| `src/distance_based_rl/` | **The contribution**: the Gymnasium environment, the ROS 2 interface node, the SAC agent, training and deployment entry points, and the test suite. |
| `src/keyboard_movement/` | Small teleoperation node used to sanity-check the control stack by hand. |
| `scripts/` | Training sweeps, Stable-Baselines3 baseline, Gazebo validation, figures. |
| `docs/` | Design notes and results. |
| `config/` | ROS-GZ bridge config, and `worlds/rl_empty.sdf` — the stock empty world with the real-time factor unlocked, used for training. |
| `src/deps.repos` | Third-party ROS 2 packages (`franka_ros2`, `libfranka`, `franka_description`, `olvx_descriptions_module`). Fetched with `vcs`, **not** written here. |

### Stack

| Component | Version |
|---|---|
| OS | Ubuntu 22.04 (Jammy) |
| ROS 2 | Humble Hawksbill |
| Simulator | Gazebo (Ignition Fortress) via `ros_gz` |
| Control | `ros2_control`, `forward_position_controller` |
| RL | PyTorch — SAC implemented from scratch; Stable-Baselines3 used only as a baseline |
| Interface | Gymnasium |

---

## Quickstart

### Train without Docker

Needs PyTorch, Gymnasium, Stable-Baselines3, TensorBoard and Matplotlib.

```bash
scripts/run_kinematic.sh
python3 scripts/plot_results.py
```

Models are written to `output/kinematic/<agent>/seed<N>/best_model.pt`.

### Check in Gazebo without Docker

Needs ROS 2 Humble, `ros_gz` and the sources in `src/deps.repos`.

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/src/distance_based_rl:$PYTHONPATH"
python3 scripts/validate_gazebo.py --launch-sim \
    --load-model output/kinematic/sac/seed0/best_model.pt
```

### Full stack

This runs inside the container. The image is about 4.4 GB and includes CPU-only PyTorch;
RViz is left out. GPU training is faster outside Docker.

```bash
# 1. Fetch the third-party ROS 2 sources
vcs import src < src/deps.repos
git -C src/libfranka submodule update --init --recursive

# 2. Build and enter the container
xhost +local:docker
docker compose build
docker compose up -d
docker exec -it franka_ros2_rl bash

# 3. Build the workspace (inside the container)
colcon build
source install/setup.bash

# 4. Train — starts the bridge, Gazebo and the training run
./execute_training_docker.sh --num-episodes 150 --max-steps 100 --seed 0

# 5. Watch it learn
tensorboard --logdir output/logs
```

### Deploying a trained policy

```bash
ros2 run distance_based_rl eval_agent --load-model output/kinematic/sac/seed0/best_model.pt
# in another shell, publish a target the arm should reach and hold:
ros2 topic pub --once /manipulator_target geometry_msgs/msg/Point "{x: 0.4, y: 0.0, z: 0.5}"
```

The deployment path does not home the arm and does not randomise the target: it moves from
wherever the arm currently is toward the published target, then holds, and tracks a new
target whenever one is published.

---

## Architecture

```
                    ┌──────────────────────────────────────┐
                    │  train.py — SAC training loop        │
                    │  gradient updates on a worker thread,│
                    │  overlapping env.step()'s settle wait│
                    └───────────────┬──────────────────────┘
                                    │ Gymnasium API
                    ┌───────────────▼──────────────────────┐
                    │  ManipulatorEnv (arm_env.py)         │
                    │  reset / step / reward / termination │
                    └───────────────┬──────────────────────┘
                                    │
                    ┌───────────────▼──────────────────────┐
                    │  DataHandler (data_handler.py)       │
                    │  rclpy Node, MultiThreadedExecutor   │
                    └───┬───────────────────────────┬──────┘
                        │ subscribes                │ publishes
   /joint_states                                    /forward_position_controller/commands
   /manipulator_target                              /manipulator_target
                        │                           │
                    ┌───▼───────────────────────────▼──────┐
                    │  ros2_control  ·  Gazebo  /  FR3     │
                    └──────────────────────────────────────┘
```

**Observation** (17-D): EE position (3) · target position (3) · target − EE (3) · joint
positions (7) · EE–target distance (1).

**Action** (7-D, `[-1, 1]`): incremental joint targets, `q + a · 0.1 rad`, clipped to the
FR3 joint limits.

**Reward**: `10·(d_prev - d) - 1.0·d + 0.5·[d < 2 cm]`, over a fixed 100 steps so the policy
learns to reach the target and hold.

---

## Documentation

- **[docs/DESIGN.md](docs/DESIGN.md)** — why the environment is built the way it is
- **[docs/RESULTS.md](docs/RESULTS.md)** — learning curves, SB3 cross-check, limitations
- **[src/distance_based_rl/README.md](src/distance_based_rl/README.md)** — package reference and CLI
- **[TOPICS.md](TOPICS.md)** — ROS 2 topics, services and actions in the workspace

## Tests

```bash
colcon test --packages-select distance_based_rl && colcon test-result --verbose
# or directly:
pytest src/distance_based_rl/test -v
```

The suite runs without a simulator.

## License

MIT — see [LICENSE](LICENSE). Third-party packages listed in `src/deps.repos` carry their
own licenses.
