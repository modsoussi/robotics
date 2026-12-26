"""Your code goes here.

Handy constants from `arm`: BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER, GRIPPER_MAX,
HOME, JOINT_LIMITS, CONTROL_DT. See README.md for the angle conventions.
"""

import numpy as np

from arm import GRIPPER_MAX, Command, Observation
from arm.sim import BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER

import math


def joints_from_coord(coords: np.ndarray):
    x,y,z = coords[0], coords[1], coords[2]
    delta = np.arctan2(y,x)
    r = math.hypot(x, y)

    z_wrist = z - BASE_HEIGHT + GRIPPER
    r_wrist = r

    beta = -1 * math.acos((z_wrist**2+r_wrist**2-UPPER_ARM**2-FOREARM**2)/(2*UPPER_ARM*FOREARM))

    A = UPPER_ARM + FOREARM*math.cos(beta)
    B = FOREARM * math.sin(beta)

    alpha = np.arctan2(A*z_wrist - B*r_wrist, A*r_wrist + B*z_wrist)

    gamma = -math.pi/2 - alpha - beta

    return np.array([delta, alpha, beta, gamma])

class Controller:
    def reset(self, obs: Observation):
        """Called once at the start of a scenario."""
        self.start = obs.joint_positions

        self.joints = None
        if obs.goal is not None and obs.goal.shape == (3,):
            self.joints = joints_from_coord(obs.goal)

    def step(self, obs: Observation) -> Command:
        """Called 100 times per simulated second."""
        if self.joints is not None:
            return Command(joints=self.joints, gripper=GRIPPER_MAX)

        return Command(joints=self.start, gripper=GRIPPER_MAX)

    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """Stage 2: 4 joint angles in, xyz of the grasp point out."""

        delta, alpha, beta, gamma = joints[0], joints[1], joints[2], joints[3]

        r = UPPER_ARM*math.cos(alpha) + FOREARM*math.cos(alpha+beta) + GRIPPER*math.cos(alpha+beta+gamma)
        h = BASE_HEIGHT + UPPER_ARM*math.sin(alpha) + FOREARM*math.sin(alpha+beta) + GRIPPER*math.sin(alpha+beta+gamma)

        x = r*math.cos(delta)
        y = r*math.sin(delta)

        return np.array([x,y,h])
