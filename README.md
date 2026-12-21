# Robot arm

A simulated 4-joint arm with a gripper. You write `controller.py`; the simulator does the rest.

## Setup

    ./setup.sh

Re-run it if you ever delete `.venv` (it includes a fix that `mjpython` needs with uv).

## Running

    uv run mjpython run.py --sliders              # move the arm by hand
    uv run mjpython run.py --scenario pose        # run your controller
    uv run mjpython run.py --scenario pose --seed 3     # random layout
    uv run python run.py --scenario pose --headless     # no window, fast

## Stages

| # | Command | Write | Passes when |
|---|---|---|---|
| 1 | `--scenario pose` | `step` | joints within 2° of `obs.goal` (4 angles) for 1 s |
| 2 | `--scenario fk` | `forward_kinematics` | within 1 mm of the simulator on 202 poses |
| 3 | `--scenario reach` | inverse kinematics | gripper within 1 cm of `obs.goal` (xyz) for 1 s |
| 4 | `--scenario smooth` | trajectories | like reach, under 2 rad/s and 10 rad/s², no overshoot |
| 5 | `--scenario pickup` | grasp sequence | apple held 20 cm up for 2 s (`obs.goal` is None) |

`fk` opens no window and works with either `python` or `mjpython`.

## Geometry

Metres and radians. x is forward, y is left, z is up; the origin is on the floor under the base.

    floor to shoulder  0.20  BASE_HEIGHT
    shoulder to elbow  0.30  UPPER_ARM
    elbow to wrist     0.25  FOREARM
    wrist to grasp     0.15  GRIPPER   (midway between the fingers, the cyan dot)

- All joints at 0: the arm points straight out along +x.
- Base: positive turns counter-clockwise seen from above.
- Shoulder, elbow, wrist: positive pitches up. Each angle is relative to the previous link.
- The apple is 8 cm wide; the gripper opens to 10 cm. Command a gap below 8 cm to squeeze.

## Simplifications

- Gravity on the arm itself is cancelled out (`gravcomp` in `arm.xml`), so it doesn't sag.
  The apple still has weight. The raw-torque stage will turn this off.
- The arm collides with the floor and the apple, but not with itself.

## Tests

    uv run pytest

These check the simulator, not your controller. `tests/reference_solution.py` contains a working
pickup: **spoilers**.
