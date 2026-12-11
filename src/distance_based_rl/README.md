# `distance_based_rl`

ROS 2 package holding the Gymnasium environment, the from-scratch SAC agent, and the
training / deployment entry points for the distance-based reaching task.

Design rationale lives in [`docs/DESIGN.md`](../../docs/DESIGN.md); results and limitations
in [`docs/RESULTS.md`](../../docs/RESULTS.md).

---

## Layout

```
distance_based_rl/
├── distance_based_rl/
│   ├── agent/
│   │   ├── sac_agent.py        SAC and replay buffer
│   │   ├── train_kinematic.py  Fast training, no simulator
│   │   ├── train.py            Training through ROS 2 and Gazebo
│   │   ├── eval.py             Deployment: track a published target and hold
│   │   └── config.py           TrainingConfig
│   └── environment/
│       ├── core.py             Kinematics, observation, action and reward
│       ├── kinematic_env.py    VecKinematicEnv, KinematicEnv, evaluate_policy
│       ├── arm_env.py          ManipulatorEnv (ROS 2)
│       ├── data_handler.py     ROS 2 node
│       └── env_config.py       EnvConfig
├── test/                      offline test suite (no simulator required)
├── package.xml
└── setup.py                   entry points: train_kinematic, train_agent, eval_agent
```

## Interfaces

**Subscribes**

| Topic | Type | Role |
|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | joint state; EE position through forward kinematics |
| `/manipulator_target` | `geometry_msgs/Point` | current goal |

**Publishes**

| Topic | Type | Role |
|---|---|---|
| `/forward_position_controller/commands` | `std_msgs/Float64MultiArray` | joint position targets |
| `/manipulator_target` | `geometry_msgs/Point` | new random goal on reset (training only) |

## MDP

**Observation** — 17-D `float32`:

| Block | Dim | Scale |
|---|---|---|
| EE position | 3 | 0.75 m |
| Target position | 3 | 0.75 m |
| Target − EE | 3 | 0.75 m |
| Joint positions | 7 | π rad |
| EE–target distance | 1 | 0.75 m |

**Action** — 7-D in `[-1, 1]`, an incremental joint move `q + a · 0.1 rad`, clipped to the
FR3 joint limits.

**Reward** — `10·(d_prev - d) - 1.0·d + 0.5·[d < 2 cm]`. Episodes last a fixed 100 steps.
Success is reported at 10, 5 and 2 cm.

---|---|---|
| EE position | 3 | 0.75 m |
| Target position | 3 | 0.75 m |
| Joint positions | 7 | π rad |
| Joint velocities | 7 | 2.5 rad/s |
| Joint efforts | 7 | 87 N·m |
| EE–target distance | 1 | 0.75 m |

**Action** — 7-D in `[-1, 1]`, an incremental joint move `q + a · 0.1 rad`, clipped to the
FR3 joint limits.

**Reward** — potential-based: `10·(d_prev - d) - 0.1·d - 0.01`, plus `+5` on reaching the
target. The dominant term is the distance *closed* over the step, not the absolute
distance. Episode terminates below 10 cm and truncates at the step budget; success is also
reported at 5 cm and 2 cm in `info["success_at"]`. Weights are overridable through
`FRANKA_PROGRESS_WEIGHT`, `FRANKA_DISTANCE_WEIGHT`, `FRANKA_STEP_COST` and
`FRANKA_SUCCESS_BONUS`.

---

## Usage

```bash
colcon build --packages-select distance_based_rl
source install/setup.bash
```

### Train without a simulator

```bash
python3 -m distance_based_rl.agent.train_kinematic --seed 0 --output-dir output/kinematic/sac/seed0
```

Needs only PyTorch, Gymnasium and TensorBoard. From the repository root,
`scripts/run_kinematic.sh` runs the full sweep.

### Train in Gazebo

```bash
ros2 run distance_based_rl train_agent \
  --num-episodes 150 --max-steps 100 --seed 0 --output-dir output/runs/sac/seed0
```

Or let `execute_training_docker.sh` bring up the bridge, Gazebo and the training run
together:

```bash
./execute_training_docker.sh --num-episodes 150 --max-steps 100 --seed 0
```

### Deploy

```bash
ros2 run distance_based_rl eval_agent --load-model output/kinematic/sac/seed0/best_model.pt
ros2 topic pub --once /manipulator_target geometry_msgs/msg/Point "{x: 0.4, y: 0.0, z: 0.5}"
```

### Resume / reuse a configuration

```bash
# every run writes config.json and env_config.json next to its checkpoints
ros2 run distance_based_rl train_agent --config output/runs/sac/seed0/config.json
ros2 run distance_based_rl train_agent --load-model output/checkpoint_episode_50.pt
```

---

## CLI reference — `train_agent`

| Flag | Default | Description |
|---|---|---|
| `--num-episodes` | 1000 | Training episodes |
| `--max-steps` | 100 | Max steps per episode |
| `--batch-size` | 256 | Optimisation batch size |
| `--learning-rate` | 3e-4 | Adam learning rate |
| `--buffer-size` | 50000 | Replay buffer capacity |
| `--hidden-dim` | 256 | Hidden width of policy and critics |
| `--gradient-steps` | 1 | Gradient updates per environment step |
| `--warmup-steps` | 1000 | Random-action steps before the policy takes over |
| `--seed` | none | Seeds torch, numpy, the action space and target sampling |
| `--output-dir` | `output/` | Where checkpoints, configs and logs go |
| `--checkpoint-interval` | 50 | Checkpoint every N episodes |
| `--no-tensorboard` | off | Disable TensorBoard logging |
| `--load-model` | none | Resume from a checkpoint |
| `--config` | none | Load a saved `config.json` |

## Environment variables

`EnvConfig` reads these, so the shell scripts can tune the environment without code
changes: `MAX_STEPS_PER_EPISODE`, `FRANKA_SUCCESS_THRESHOLD`, `FRANKA_PROGRESS_WEIGHT`,
`FRANKA_DISTANCE_WEIGHT`, `FRANKA_SUCCESS_BONUS`, `FRANKA_MAX_JOINT_DELTA`,
`FRANKA_STATE_WAIT_TIMEOUT_SEC`, `FRANKA_STATE_WAIT_POLL_SEC`, `FRANKA_SETTLE_MIN_DWELL_SEC`,
`FRANKA_SETTLE_TIMEOUT_SEC`, `FRANKA_SETTLE_POLL_SEC`, `FRANKA_SETTLE_VEL_THRESH`,
`FRANKA_JOINT_STATES_TOPIC`, `FRANKA_COMMAND_TOPIC`.

Explicit constructor arguments always win over the environment.

---

## Tests

```bash
colcon test --packages-select distance_based_rl && colcon test-result --verbose
# or
pytest test -v
```

No simulator is needed. If an installed ROS pytest plugin conflicts with a newer pytest, set
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## Known limitations

See [`docs/RESULTS.md`](../../docs/RESULTS.md).
