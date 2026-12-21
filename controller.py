"""Your code goes here.

Handy constants from `arm`: BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER, GRIPPER_MAX,
HOME, JOINT_LIMITS, CONTROL_DT. See README.md for the angle conventions.
"""

import numpy as np

from arm import GRIPPER_MAX, Command, Observation


class Controller:
    def reset(self, obs: Observation):
        """Called once at the start of a scenario."""
        self.start = obs.joint_positions

    def step(self, obs: Observation) -> Command:
        """Called 100 times per simulated second."""
        return Command(joints=self.start, gripper=GRIPPER_MAX)

    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """Stage 2: 4 joint angles in, xyz of the grasp point out."""
        raise NotImplementedError
