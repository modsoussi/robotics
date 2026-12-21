"""SPOILERS: a working pickup, used to prove the scenarios are solvable.

The inverse kinematics here is numerical and leans on simulator internals, so it
won't give away the trigonometry. The motion and grasp sequence are spoilers though.
"""

import mujoco
import numpy as np

from arm import GRIPPER_MAX, JOINT_LIMITS, Command, Sim


class ReferenceController:
    def __init__(self):
        self.sim = Sim()  # private copy, used only for kinematics

    def ik(self, xyz, seed):
        """Joint angles that put the grasp point at xyz with the gripper pointing down."""
        model, data = self.sim.model, self.sim.data
        q = np.array(seed)
        q[0] = np.arctan2(xyz[1], xyz[0])
        jacobian = np.zeros((3, model.nv))
        for _ in range(300):
            data.qpos[self.sim._qpos] = q
            mujoco.mj_forward(model, data)
            error = np.append(xyz - self.sim.grasp_position, -np.pi / 2 - q[1:].sum())
            if np.abs(error).max() < 1e-5:
                return q
            mujoco.mj_jacSite(model, data, jacobian, None, model.site("grasp").id)
            J = np.vstack([jacobian[:, self.sim._qvel], [0, 1, 1, 1]])
            step = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(4), error)
            q = np.clip(q + np.clip(step, -0.2, 0.2), *JOINT_LIMITS.T)
        raise ValueError(f"cannot reach {xyz}")

    def reset(self, obs):
        q = obs.joint_positions
        if obs.goal is not None:
            target = obs.goal if len(obs.goal) == 4 else self.ik(obs.goal, q)
            self.plan = [(3.0, target, GRIPPER_MAX)]
        else:
            apple = obs.apple_position
            above = self.ik(apple + [0, 0, 0.12], q)
            at = self.ik(apple, above)
            lifted = self.ik(apple + [0, 0, 0.23], above)
            self.plan = [(3, above, GRIPPER_MAX), (1.5, at, GRIPPER_MAX), (0.7, at, 0), (2.5, lifted, 0)]
        self.start = q

    def step(self, obs):
        t, previous = obs.time, self.start
        for duration, target, gripper in self.plan:
            if t < duration:
                s = t / duration
                s = s**3 * (10 - 15 * s + 6 * s**2)
                return Command(previous + s * (target - previous), gripper)
            t, previous = t - duration, target
        return Command(target, gripper)
