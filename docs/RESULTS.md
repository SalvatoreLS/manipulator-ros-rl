# Results

The policy is trained on FR3 kinematics without a simulator, then run unchanged through the
ROS 2 environment in Gazebo. All figures are from 2026-12-11.

## Training environment

1,000 unseen targets per seed, starting from home, 100 steps. Mean ± standard deviation over
seeds 0–2.

| Agent | 10 cm | 5 cm | 2 cm | Held 2 cm | Mean distance | Train time |
|---|---|---|---|---|---|---|
| SAC (this repo) | 100.0 ± 0.1% | 100.0 ± 0.1% | 99.8 ± 0.2% | 99.8 ± 0.2% | 0.5 cm | 14.3 min |
| SAC (Stable-Baselines3) | 100.0 ± 0.0% | 99.8 ± 0.2% | 99.4 ± 0.7% | 99.4 ± 0.7% | 0.5 cm | 16.1 min |

Success is measured at the last step; "held" requires all of the last 10 steps to be within
2 cm. Train time is per seed with three seeds running at once.

![Success rate](figures/success_rate.png)
![Final distance](figures/final_distance.png)

The two implementations agree, which is the purpose of the Stable-Baselines3 run.

## Gazebo

50 random targets per seed through `ManipulatorEnv`, with Gazebo physics.

| SAC seed | 10 cm | 5 cm | 2 cm | Held 2 cm | Mean distance | Worst |
|---|---|---|---|---|---|---|
| 0 | 100% | 98% | 96% | 96% | 0.60 cm | 6.4 cm |
| 1 | 100% | 100% | 100% | 100% | 0.51 cm | 1.6 cm |
| 2 | 100% | 100% | 98% | 92% | 0.60 cm | 4.4 cm |

Overall 147 of 150 targets were reached within 2 cm. Sending zero actions reached 0 of 10
within 10 cm. The computed flange position matched Gazebo's link pose in 8 random
configurations.

## Throughput

| | Environment steps/s |
|---|---|
| Training through Gazebo (measured 2026-08-25) | 9.8 |
| Kinematic training, including SAC updates | 233 |

The kinematic figure is per seed with three running at once, at one update per two
environment steps; the Gazebo figure used one update per step.

## Setup

64 parallel arms, 200,000 environment steps, 2×256 networks, learning rate 3e-4, batch 256,
γ = 0.9, target entropy −7. γ was chosen from {0.9, 0.95, 0.99} on seed 0 using validation
targets. The best checkpoint is selected on validation targets and reported on separate test
targets. Hardware: 12 CPU threads, NVIDIA Quadro T2000.

```bash
scripts/run_kinematic.sh
python3 scripts/plot_results.py
python3 scripts/validate_gazebo.py --launch-sim \
    --load-model output/kinematic/sac/seed0/best_model.pt --output gazebo.json
```

## Limitations

- **Gazebo check does not use `ros2_control`.** `validate_gazebo.py --launch-sim` drives the
  joints with Gazebo's velocity-tracking position controller. The full Docker stack with
  `forward_position_controller` has not been re-run since these changes.
- **No dynamics in training.** The model is geometric; randomised tracking is the only
  allowance for real arm behaviour.
- **No self-collision.** Neither environment checks it. Only floor clearance is enforced, and
  only in training.
- **Position only.** Orientation is free, there are no obstacles and nothing is grasped.
- **No hardware.** Nothing has been run on a physical arm.

## Earlier Gazebo runs

Runs from 2026-08-25 used a different reward, observation and stopping rule, so they are not
comparable. The Stable-Baselines3 runs in that batch diverged; their logs show they shared
ROS domains with Gazebo processes leaked by the previous runs, and the problem did not recur
here.
