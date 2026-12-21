"""The physics simulation, and the interface controllers use to talk to it.

Units are metres, seconds and radians. Joint order is always
base, shoulder, elbow, wrist.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

JOINTS = ("base", "shoulder", "elbow", "wrist")

# Arm dimensions (tests check that these match arm.xml).
BASE_HEIGHT = 0.20  # floor to shoulder joint
UPPER_ARM = 0.30  # shoulder to elbow
FOREARM = 0.25  # elbow to wrist
GRIPPER = 0.15  # wrist to grasp point (midway between the fingers)

GRIPPER_MAX = 0.10  # widest gap between the fingers
JOINT_LIMITS = np.array([[-2.97, 2.97], [-0.35, 2.8], [-2.7, 2.7], [-2.3, 2.3]])

# Starting pose: upper arm vertical, forearm level, gripper pointing down.
HOME = np.array([0.0, np.pi / 2, -np.pi / 2, -np.pi / 2])

CONTROL_DT = 0.01  # Controller.step is called 100 times per simulated second

APPLE_RADIUS = 0.04


@dataclass(frozen=True)
class Observation:
    """What the controller can sense."""

    time: float
    joint_positions: np.ndarray  # 4 angles
    joint_velocities: np.ndarray  # 4 angular velocities
    gripper_opening: float  # gap between the fingers
    apple_position: np.ndarray  # xyz of the apple's centre
    goal: np.ndarray | None  # depends on the scenario: 4 angles, an xyz, or None


@dataclass(frozen=True)
class Command:
    """What the controller asks the motors to do."""

    joints: np.ndarray  # 4 target angles
    gripper: float = GRIPPER_MAX  # target gap; below the object's width = squeeze


class Sim:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("arm.xml")))
        self.data = mujoco.MjData(self.model)
        self._qpos = [self.model.joint(j).qposadr[0] for j in JOINTS]
        self._qvel = [self.model.joint(j).dofadr[0] for j in JOINTS]
        self._fingers = [self.model.joint(f"finger_{s}").qposadr[0] for s in ("left", "right")]
        self._apple = self.model.joint("apple").qposadr[0]
        self._substeps = round(CONTROL_DT / self.model.opt.timestep)
        self.goal = None
        self.reset()

    def reset(self, apple_xy=(0.40, 0.0), goal=None, goal_marker=None):
        mujoco.mj_resetData(self.model, self.data)
        self.goal = None if goal is None else np.array(goal, dtype=float)
        self.data.qpos[self._qpos] = HOME
        self.data.qpos[self._fingers] = GRIPPER_MAX / 2
        self.data.qpos[self._apple : self._apple + 3] = [*apple_xy, APPLE_RADIUS]
        self.data.ctrl[:4] = HOME
        self.data.ctrl[4] = GRIPPER_MAX / 2
        self.data.mocap_pos[0] = [0, 0, -1] if goal_marker is None else goal_marker
        mujoco.mj_forward(self.model, self.data)

    def observe(self) -> Observation:
        return Observation(
            time=self.data.time,
            joint_positions=self.data.qpos[self._qpos].copy(),
            joint_velocities=self.data.qvel[self._qvel].copy(),
            gripper_opening=float(self.data.qpos[self._fingers].sum()),
            apple_position=self.data.body("apple").xpos.copy(),
            goal=None if self.goal is None else self.goal.copy(),
        )

    def apply(self, command: Command):
        """Set motor targets. Targets outside the limits are clamped."""
        joints = np.asarray(command.joints, dtype=float)
        if joints.shape != (4,):
            raise ValueError(f"Command.joints must be 4 angles, got shape {joints.shape}")
        if not (np.isfinite(joints).all() and np.isfinite(command.gripper)):
            raise ValueError(f"Command contains NaN or infinity: {command}")
        self.data.ctrl[:4] = np.clip(joints, *JOINT_LIMITS.T)
        self.data.ctrl[4] = np.clip(command.gripper, 0, GRIPPER_MAX) / 2

    def advance(self):
        """Run the physics for one control step."""
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)

    @property
    def grasp_position(self) -> np.ndarray:
        """True gripper position. Used for scoring; controllers don't get this."""
        return self.data.site("grasp").xpos.copy()

    def true_position_of(self, joints) -> np.ndarray:
        """Where the gripper would be at these angles, without moving the arm."""
        scratch = mujoco.MjData(self.model)
        scratch.qpos[self._qpos] = joints
        mujoco.mj_kinematics(self.model, scratch)
        return scratch.site("grasp").xpos.copy()
