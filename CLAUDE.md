# Robot arm

A learning project: a MuJoCo simulation of a 4-joint arm with a gripper, and five staged
exercises that the user solves by writing `controller.py`. README.md has the stages, geometry and
angle conventions.

## Don't spoil the exercises

- `controller.py` is the user's to write. Don't fill in or fix it unless asked; when asked for
  help, prefer hints, explanations and debugging over a full solution.
- `tests/reference_solution.py` is a spoiler. Don't quote it or describe its approach unasked.
- An unfinished controller is expected: a failing scenario isn't a bug in the repo.

## Commands

    ./setup.sh                                          # create .venv; use instead of bare `uv sync`
    uv run pytest                                       # tests the simulator, not controller.py
    uv run pytest -k "solvable and pickup"              # a subset
    uv run python run.py --scenario pose --headless     # check the controller; exits 0 on PASS
    uv run mjpython run.py --scenario pose              # with a window

- Use `--headless` when running scenarios yourself. The viewer needs `mjpython` on macOS and stays
  open until someone closes the window.
- Without `--seed` the layout is fixed; also try several seeds (`--seed 3`) before calling a
  controller working.

## How it fits together

`run.py` (CLI, viewer) → `scenarios/__init__.py` (setup, pass/fail, the `simulate` loop) →
`arm/sim.py` (`Sim`, `Observation`, `Command`) → `arm/arm.xml` (the MuJoCo model).

- Controllers see only `Observation` and return only `Command`. True gripper position
  (`Sim.grasp_position`, `Sim.true_position_of`) is for scoring; don't expose it to controllers.
- `Command.joints` are target angles for the position motors in `arm.xml`, not torques. `Sim.apply`
  clamps them to the limits and raises on a wrong shape or NaN.
- Control runs at 100 Hz (`CONTROL_DT`), physics at 500 Hz (`timestep` in `arm.xml`).
- `fk` isn't in `SCENARIOS`: it runs through `check_fk`, without simulating.

## When changing the simulator

- Link lengths and joint limits live in both `arm/sim.py` and `arm/arm.xml`; change them together.
  In the XML, limits appear on both the joint and its actuator.
- `Command.gripper` and `gripper_opening` are the full gap between the fingers; the XML joint and
  actuator use half of it, per finger.
- A new scenario needs `time_limit`, `setup`, `check` and `progress`, an entry in `SCENARIOS`, and
  its name in the `--scenario` choices in `run.py`. The tests then require that
  `ReferenceController` solves it on every seed and that holding still fails it.
- Keep the README's stage table and geometry section in step with the code.
