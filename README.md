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

Train a model, then watch it move the arm in Gazebo.

### 1. Train a model

Trained models are not included in this repository. Training runs outside Docker, needs no
simulator, and takes about 14 minutes on the GPU listed in
[docs/RESULTS.md](docs/RESULTS.md).

```bash
pip install torch gymnasium tensorboard
export PYTHONPATH="$PWD/src/distance_based_rl:$PYTHONPATH"
python3 -m distance_based_rl.agent.train_kinematic --seed 1 --output-dir output/kinematic/sac/seed1
```

The model is saved to `output/kinematic/sac/seed1/best_model.pt`.

### 2. Build the Docker image

Needs Docker and about 5 GB of disk space. The patch adds the controller this project uses
to Franka's simulation files. Run this once:

```bash
pip install vcstool
vcs import src < src/deps.repos
git -C src/franka_ros2 apply ../../config/franka_ros2.patch
docker compose build
```

### 3. Watch it in Gazebo

Use three terminals. Start Terminal 1 in the repository folder.

**Terminal 1: start Gazebo**

```bash
xhost +local:docker
docker compose up -d
docker exec -it franka_ros2_rl bash
```

Then, inside the container:

```bash
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
ros2 launch franka_gazebo_bringup gazebo_franka_arm_example_controller.launch.py \
    controller:=forward_position_controller rviz:=false gz_args:="-r empty.sdf"
```

Wait about 30 seconds for the arm to appear. Keep this terminal open.

**Terminal 2: start the model**

```bash
docker exec -it franka_ros2_rl bash -c "source install/setup.bash && \
    ros2 run distance_based_rl eval_agent \
    --load-model output/kinematic/sac/seed1/best_model.pt --target-wait 600"
```

Wait until it prints `waiting for target on /manipulator_target`, about 15 seconds. The arm
does not move until you send a target, and a target sent before this message is lost.

**Terminal 3: send a target**

```bash
docker exec -it franka_ros2_rl bash -c "source install/setup.bash && \
    ros2 topic pub --once /manipulator_target geometry_msgs/msg/Point '{x: 0.4, y: 0.0, z: 0.5}'"
```

The arm moves to the target and holds. Terminal 2 prints `reached=True` once it is within
2 cm. Send another target at any time, for example `{x: 0.2, y: 0.4, z: 0.4}`.

Targets are in metres from the robot's base: `x` is forward, `y` is left and `z` is up. The
model was trained on targets that are:

- 0.2–0.75 m from the base
- 22–70° above the floor
- not directly behind the robot

Targets are not drawn in Gazebo.

**To stop:** press Ctrl+C in Terminals 2 and 1, then run `docker compose down` outside the
container.

### Troubleshooting

| Problem | What to do |
|---|---|
| `Package 'distance_based_rl' not found` | The command is running outside the container, or the workspace is not built. Finish Terminal 1 first, then use the full `docker exec` command. |
| `colcon build` fails | Old build files may conflict. In the container, run `rm -rf build install log` and build again. |
| `No target published to /manipulator_target` | Restart Terminal 2 and send a target within 10 minutes. |
| `Model checkpoint not found` | Train a model first (step 1). |
| Gazebo is slow | Expected: the container renders without a GPU. |

---

## Other ways to run it

**Full experiment:** three seeds of this agent and of Stable-Baselines3, then the figures.

```bash
pip install stable-baselines3 matplotlib
scripts/run_kinematic.sh
python3 scripts/plot_results.py
```

**Measure accuracy in Gazebo without Docker:** needs ROS 2 Humble, `ros_gz` and the sources
from step 2.

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/src/distance_based_rl:$PYTHONPATH"
python3 scripts/validate_gazebo.py --launch-sim \
    --load-model output/kinematic/sac/seed1/best_model.pt
```

**Train in Gazebo:** much slower. Run inside the container, after `colcon build`.

```bash
./execute_training_docker.sh --num-episodes 150 --max-steps 100 --seed 0
```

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

Inside the container, after `colcon build`:

```bash
colcon test --packages-select distance_based_rl && colcon test-result --verbose
```

The suite runs without a simulator.

## License

MIT — see [LICENSE](LICENSE). Third-party packages listed in `src/deps.repos` carry their
own licenses.
