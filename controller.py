"""Your code goes here.

Handy constants from `arm`: BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER, GRIPPER_MAX,
HOME, JOINT_LIMITS, CONTROL_DT. See README.md for the angle conventions.
"""

import numpy as np

from arm import GRIPPER_MAX, Command, Observation
from arm.sim import BASE_HEIGHT, UPPER_ARM, FOREARM, GRIPPER

from dataclasses import dataclass

import math
import sys

MAX_SPEED = 2.0 # rad/s
MAX_ACCELERATION = 10.0 # rad/s^2

APPLE_DIAMETER = 0.08 # in meters, so 8cm
APPLE_GRIP = APPLE_DIAMETER - 2e-2 # 6cm

ANGLE_DIFF_THRESHOLD = 87E-04 # in rad, 0.5 degrees
VELOCITY_THRESHOLD = 5E-02 # rad/s


@dataclass()
class Phase:
    """Describes one phase of motion"""

    start_joints: np.ndarray
    end_joints: np.ndarray
    gripper_gap: float
    start_time: float
    min_duration: float

class Controller:
    def reset(self, obs: Observation):
        """Called once at the start of a scenario."""
        self.start = obs.joint_positions

        self.motion = []
        self.current_phase = None

        if obs.goal is not None:
            if obs.goal.shape == (3,):
                self.motion = [
                    Phase(
                        start_joints=obs.joint_positions,
                        end_joints=self.joints_from_coord(obs.goal),
                        gripper_gap=GRIPPER_MAX,
                        start_time=obs.time,
                        min_duration=0.0
                    )
                ]
                
            if obs.goal.shape == (4,):
                self.motion = [
                    Phase(
                        start_joints=obs.joint_positions,
                        end_joints=obs.goal,
                        gripper_gap=GRIPPER_MAX,
                        start_time=obs.time,
                        min_duration=0.0
                    )
                ]

        elif obs.apple_position is not None:
            self.pickup = True
            self.motion = [
                Phase(
                    start_joints=obs.joint_positions,
                    end_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2] + APPLE_DIAMETER])
                    ),
                    gripper_gap=GRIPPER_MAX,
                    start_time=obs.time,
                    min_duration=0.0
                ),
                Phase(
                    start_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2] + APPLE_DIAMETER])
                    ),
                    end_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2]]),
                    ),
                    gripper_gap=GRIPPER_MAX,
                    start_time=0.0,
                    min_duration=0.0,
                ),
                Phase(
                    start_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2]])
                    ),
                    end_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2]]),
                    ),
                    gripper_gap=APPLE_GRIP,
                    start_time=0.0,
                    min_duration=0.0,
                ),
                Phase(
                    start_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2]])
                    ),
                    end_joints=self.joints_from_coord(
                        np.array([obs.apple_position[0], obs.apple_position[1], obs.apple_position[2]+0.2]),
                    ),
                    gripper_gap=APPLE_GRIP,
                    start_time=0.0,
                    min_duration=0.0,
                )
            ]

        if len(self.motion) > 0:
            self.start_motion_phase(0, obs)

    def start_motion_phase(self, phase_idx: int, obs: Observation):
        phase = self.motion[phase_idx]
        self.deltas = phase.end_joints - phase.start_joints
                                
        phase.start_time = obs.time
        phase.min_duration = np.max(
            np.concat((
                np.array([1.5*abs(d)/MAX_SPEED for d in self.deltas]),
                np.array([math.sqrt(6*abs(d)/MAX_ACCELERATION) for d in self.deltas]),
            ))
        )

        if phase.min_duration == 0:
            phase.min_duration = 0.5

        self.current_phase = phase
        self.current_phase_idx = phase_idx

    def step(self, obs: Observation) -> Command:
        """Called 100 times per simulated second."""
        if self.current_phase is not None:
            diff = self.adiff(obs.joint_positions, self.current_phase.end_joints)
            elapsed = obs.time - self.current_phase.start_time
            velocity =np.linalg.norm(obs.joint_velocities)

            if elapsed >= self.current_phase.min_duration and diff < ANGLE_DIFF_THRESHOLD and velocity < VELOCITY_THRESHOLD:
                if self.current_phase_idx == len(self.motion) - 1:
                    return Command(joints=self.current_phase.end_joints, gripper=self.current_phase.gripper_gap)

                
                self.start_motion_phase(self.current_phase_idx+1, obs)
                elapsed = 0

            tau = min(1.0, elapsed / self.current_phase.min_duration)
            next_joint_angles = self.deltas * (-2*tau**3+3*tau**2) + self.current_phase.start_joints

            return Command(joints=next_joint_angles, gripper=self.current_phase.gripper_gap)

        return Command(joints=self.start, gripper=GRIPPER_MAX)

    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """Stage 2: 4 joint angles in, xyz of the grasp point out."""

        delta, alpha, beta, gamma = joints[0], joints[1], joints[2], joints[3]

        r = UPPER_ARM*math.cos(alpha) + FOREARM*math.cos(alpha+beta) + GRIPPER*math.cos(alpha+beta+gamma)
        h = BASE_HEIGHT + UPPER_ARM*math.sin(alpha) + FOREARM*math.sin(alpha+beta) + GRIPPER*math.sin(alpha+beta+gamma)

        x = r*math.cos(delta)
        y = r*math.sin(delta)

        return np.array([x,y,h])

    def joints_from_coord(self, coords: np.ndarray) -> np.ndarray:
        x,y,z = coords[0], coords[1], coords[2]
        delta = np.arctan2(y,x)
        r = math.hypot(x, y)

        z_wrist = z - BASE_HEIGHT + GRIPPER
        r_wrist = r

        beta = 0.0
        try:
            beta = -1 * math.acos((z_wrist**2+r_wrist**2-UPPER_ARM**2-FOREARM**2)/(2*UPPER_ARM*FOREARM))
        except ValueError as e:
            print(f"acos error: {e}")
            sys.exit(1)

        A = UPPER_ARM + FOREARM*math.cos(beta)
        B = FOREARM * math.sin(beta)

        alpha = np.arctan2(A*z_wrist - B*r_wrist, A*r_wrist + B*z_wrist)

        gamma = -math.pi/2 - alpha - beta

        return np.array([delta, alpha, beta, gamma])

    def adiff(self, afrom: np.ndarray, ato: np.ndarray) -> float:
        return np.linalg.norm(ato - afrom)
