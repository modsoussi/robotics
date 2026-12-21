"""Scenarios: where things start, and what counts as success.

Each has setup(sim, rng) and check(sim, obs). check runs after every control step
and returns None while undecided, or a Result. rng is None for the standard layout,
or a random generator when a seed is given.
"""

from dataclasses import dataclass

import numpy as np

from arm import CONTROL_DT, JOINT_LIMITS, HOME


@dataclass(frozen=True)
class Result:
    success: bool
    message: str


class Hold:
    """Tracks how long a condition has been continuously true."""

    def __init__(self, seconds):
        self.needed = round(seconds / CONTROL_DT)
        self.count = 0

    def update(self, condition) -> bool:
        self.count = self.count + 1 if condition else 0
        return self.count >= self.needed


def on_circle(radius, angle):
    return np.array([radius * np.cos(angle), radius * np.sin(angle)])


class Pose:
    """Stage 1. obs.goal is 4 joint angles: hold them within 2 degrees for 1 s."""

    time_limit = 10

    def setup(self, sim, rng):
        goal = np.radians([45, 60, -45, -30])
        if rng:
            goal = np.array([rng.uniform(-2.5, 2.5), rng.uniform(0.8, 2.0), rng.uniform(-1.2, 0.5), rng.uniform(-1, 1)])
        sim.reset(goal=goal, goal_marker=sim.true_position_of(goal))
        self.hold = Hold(1)

    def check(self, sim, obs):
        self.error = np.degrees(np.abs(obs.joint_positions - obs.goal).max())
        if self.hold.update(self.error < 2):
            return Result(True, f"held the pose, worst joint {self.error:.2f} degrees off")

    def progress(self):
        return f"worst joint is {self.error:.1f} degrees off"


class Reach:
    """Stage 3. obs.goal is an xyz point: hold the gripper within 1 cm for 1 s."""

    time_limit = 10

    def setup(self, sim, rng):
        goal = np.array([0.25, 0.25, 0.25])
        if rng:
            goal = np.array([*on_circle(rng.uniform(0.28, 0.45), rng.uniform(-2, 2)), rng.uniform(0.08, 0.30)])
        # Keep the apple out of the way, behind the arm.
        sim.reset(apple_xy=(-0.5, 0.0), goal=goal, goal_marker=goal)
        self.hold = Hold(1)

    def check(self, sim, obs):
        self.error = np.linalg.norm(sim.grasp_position - obs.goal)
        if self.hold.update(self.error < 0.01):
            return Result(True, f"held the target, {self.error * 1000:.1f} mm off")

    def progress(self):
        return f"gripper is {self.error * 100:.1f} cm from the target"


class Smooth(Reach):
    """Stage 4. Like reach, but gently: limited speed and acceleration, no overshoot."""

    max_speed = 2.0  # rad/s, any joint
    max_acceleration = 10.0  # rad/s^2, any joint

    def setup(self, sim, rng):
        super().setup(sim, rng)
        self.last_velocity = np.zeros(4)
        self.arrived = False
        self.peak_speed = self.peak_acceleration = 0.0

    def check(self, sim, obs):
        acceleration = np.abs(obs.joint_velocities - self.last_velocity).max() / CONTROL_DT
        self.last_velocity = obs.joint_velocities
        self.peak_speed = max(self.peak_speed, np.abs(obs.joint_velocities).max())
        self.peak_acceleration = max(self.peak_acceleration, acceleration)
        if self.peak_speed > self.max_speed:
            return Result(False, f"too fast: a joint passed {self.max_speed} rad/s")
        if self.peak_acceleration > self.max_acceleration:
            return Result(False, f"too jerky: a joint hit {acceleration:.0f} rad/s^2 (limit {self.max_acceleration:.0f})")
        result = super().check(sim, obs)
        if self.arrived and self.error > 0.01:
            return Result(False, "overshot: reached the target, then left it")
        self.arrived = self.arrived or self.error < 0.01
        if result:
            stats = f"peak {self.peak_speed:.2f} rad/s, {self.peak_acceleration:.1f} rad/s^2"
            return Result(True, f"{result.message}; {stats}")


class Pickup:
    """Stage 5. Hold the apple 20 cm off the floor for 2 s."""

    time_limit = 20
    lift = 0.20

    def setup(self, sim, rng):
        apple = (0.40, 0.0)
        if rng:
            apple = on_circle(rng.uniform(0.28, 0.45), rng.uniform(-2, 2))
        sim.reset(apple_xy=apple)
        self.start_height = sim.observe().apple_position[2]
        self.hold = Hold(2)

    def check(self, sim, obs):
        self.height = obs.apple_position[2] - self.start_height
        if self.hold.update(self.height >= self.lift):
            return Result(True, f"held the apple {self.height * 100:.0f} cm up")

    def progress(self):
        return f"apple is {self.height * 100:.1f} cm up"


SCENARIOS = {"pose": Pose, "reach": Reach, "smooth": Smooth, "pickup": Pickup}


def simulate(sim, controller, scenario, seed=None, on_step=None):
    """Run until the scenario is decided. on_step may return False to stop early."""
    scenario.setup(sim, None if seed is None else np.random.default_rng(seed))
    obs = sim.observe()
    controller.reset(obs)
    while obs.time < scenario.time_limit:
        sim.apply(controller.step(obs))
        sim.advance()
        obs = sim.observe()
        result = scenario.check(sim, obs)
        if result:
            return result
        if on_step and on_step() is False:
            return None
    return Result(False, f"out of time after {scenario.time_limit} s: {scenario.progress()}")


def check_fk(sim, controller, samples=200) -> Result:
    """Stage 2. Compare controller.forward_kinematics with the simulator."""
    rng = np.random.default_rng(0)
    # Simple poses first, so a wrong answer is easy to reason about.
    poses = [np.zeros(4), HOME, *rng.uniform(*JOINT_LIMITS.T, size=(samples, 4))]
    for q in poses:
        yours = np.asarray(controller.forward_kinematics(q), dtype=float)
        if yours.shape != (3,):
            return Result(False, f"forward_kinematics must return xyz, got shape {yours.shape}")
        truth = sim.true_position_of(q)
        if not np.linalg.norm(yours - truth) < 0.001:
            return Result(
                False,
                f"at joints {np.degrees(q).round(1)} degrees\n"
                f"  yours:     {yours.round(4)}\n  simulator: {truth.round(4)}",
            )
    return Result(True, f"matched the simulator on {len(poses)} poses")
