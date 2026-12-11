# Design notes

## 1. Train on kinematics, validate in Gazebo

Every Gazebo step waits about 100 ms for the arm to settle, which capped training at ~9.8
environment steps/s. Reaching involves no contact, so the outcome of a small joint move is
almost entirely determined by the arm's geometry. `VecKinematicEnv` therefore replaces the
simulator with batched FR3 forward kinematics.

Both environments share `environment/core.py`: the same joint limits, action mapping,
target sampling, observation and reward. A policy trained on one runs on the other.

The kinematic model has no dynamics, so training randomises what it cannot represent: the
starting pose, whether the arm keeps its pose between targets, and the fraction of each
commanded move the arm completes (60–100%). Moves that would bring the elbow, wrist or
flange below 5 cm are blocked.

The end-effector position always comes from forward kinematics on `/joint_states`, so it
means the same thing in training, in Gazebo and on hardware.

*Files:* `environment/core.py`, `environment/kinematic_env.py`.

---

## 2. Incremental joint deltas, not absolute positions

The action is a 7-vector in `[-1, 1]`. The obvious mapping is affine onto the full joint
range — action `-1` means "joint at its lower limit". That mapping breaks the MDP:

- A single action can command a motion of several radians. The controller cannot execute
  it within one environment step, so the state measured after the step does not reflect
  the action that was taken. The transition stored in the replay buffer is a lie.
- The dynamics stop being smooth: neighbouring actions produce wildly different outcomes.

Instead the action is a *delta*: `q_target = q_current + a · max_joint_delta`, with
`max_joint_delta = 0.1 rad`, then clipped to the FR3 joint limits. Every commanded move is
small enough to complete inside the settle window, so the reward genuinely measures the
consequence of the action, and the policy sees locally smooth dynamics. Clipping to the
real limits (rather than letting the controller saturate silently) keeps the commanded
target and the achievable target identical.

The cost is a horizon: reaching across the workspace now takes tens of steps rather than
one. That is the right trade — it is what makes the credit assignment learnable.

*Files:* `environment/core.py` — `apply_action`.

---

## 3. Settle detection instead of a fixed sleep

After publishing a command the environment must wait before measuring. A fixed
`time.sleep(dt)` forces a choice between two bad options: too short, and the state is a
mid-motion transient; too long, and every step wastes wall-clock time that dominates
training duration.

`_wait_until_settled()` instead polls the measured joint velocities and returns as soon as
`max |dq| < 0.1 rad/s`, after a short mandatory dwell that gives the controller time to
start moving at all. A timeout bounds the worst case so a stuck joint cannot hang the run.

This makes the step duration adaptive: small moves return quickly, large ones take as long
as they need.

*Files:* `environment/arm_env.py` — `_wait_until_settled`.

---

## 4. Target sampling that is uniform in the *workspace*, not in the parameters

Targets are drawn in spherical coordinates and converted to Cartesian. Sampling `r`, `φ`
and `θ` uniformly would concentrate targets near the base and near the poles — the policy
would then be evaluated mostly on the easy region.

Two transforms fix the density:

- **Radius**: the volume element grows as `r²`, so uniform-in-volume requires sampling
  `r³` uniformly and taking the cube root.
- **Elevation**: the solid-angle element carries a `cos θ`, so uniform-in-solid-angle
  requires sampling `sin θ` uniformly and taking the arcsine.

The bounds themselves encode the robot, not the maths:

| Bound | Value | Why |
|---|---|---|
| radius | 0.2 – 0.75 m | inside the ~0.855 m FR3 reach, outside the near-base singularity |
| azimuth | ±150° | joint 1 is limited to ±166°; the rear 60° wedge is excluded |
| elevation | 22.5° – 70° | above the table (min z ≈ 0.08 m), below the overhead singularity |

Sampling draws from a private `np.random.Generator`, so a run is reproducible from its seed.

*Files:* `environment/core.py` — `sample_targets`.

---

## Reward

```
r = 10·(d_prev - d)  -  1.0·d  +  0.5·[d < 2 cm]
```

The first term rewards closing the distance, the second keeps a pull toward the target when
progress stalls, and the third pays for every step spent on target. Weights are `FRANKA_*`
overrides in `environment/env_config.py`.

Episodes run for a fixed 100 steps and never terminate early. Ending the episode at 10 cm,
as an earlier version did, made the 5 cm and 2 cm success rates meaningless and never taught
the policy to hold. Deployment requires it to reach the target and stay there.

The observation is 17-D: end-effector position, target position, the vector between them,
joint positions and distance. Velocities and efforts are excluded because the kinematic
model cannot produce them.

There is no orientation, collision or effort term.

---

## Concurrency

ROS 2 callbacks and the RL loop run in different threads:

- The node is spun by a `MultiThreadedExecutor` on a daemon thread, so subscriptions keep
  receiving while the main thread blocks in `step()`.
- Every read and write of the shared state goes through a single `threading.Lock`.
- In ROS training, gradient updates run on a worker thread while `step()` waits on the
  controller, and finish before the next `select_action`. One update per step is the
  default: more of them hold the GIL long enough to starve the ROS executor (6 updates
  measured 5x slower end to end).

*Files:* `environment/arm_env.py` — `__init__`; `agent/train.py` — `_run_gradient_updates`
and the rollout loop.
