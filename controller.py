"""Your code goes here.

Handy constants from `arm`: BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER, GRIPPER_MAX,
HOME, JOINT_LIMITS, CONTROL_DT. See README.md for the angle conventions.
"""

import numpy as np

from arm import GRIPPER_MAX, Command, Observation
from arm.sim import BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER

import math


class Controller:
    def reset(self, obs: Observation):
        """Called once at the start of a scenario."""
        self.start = obs.joint_positions

    def step(self, obs: Observation) -> Command:
        """Called 100 times per simulated second."""
        return Command(joints=self.start, gripper=GRIPPER_MAX)

    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """Stage 2: 4 joint angles in, xyz of the grasp point out."""

        delta, alpha, beta, gamma = joints[0], joints[1], joints[2], joints[3]

        r = UPPER_ARM*math.cos(alpha) + FOREARM*math.cos(alpha+beta) + GRIPPER*math.cos(alpha+beta+gamma)
        h = BASE_HEIGHT + UPPER_ARM*math.sin(alpha) + FOREARM*math.sin(alpha+beta) + GRIPPER*math.sin(alpha+beta+gamma)

        x = r*math.cos(delta)
        y = r*math.sin(delta)

        return np.array([x,y,h])
