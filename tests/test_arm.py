import numpy as np
import pytest

from arm import BASE_HEIGHT, FOREARM, GRIPPER, GRIPPER_MAX, HOME, JOINT_LIMITS, JOINTS, UPPER_ARM, Command, Sim
from scenarios import SCENARIOS, simulate
from tests.reference_solution import ReferenceController


class HoldStill:
    def reset(self, obs):
        pass

    def step(self, obs):
        return Command(HOME)


class JumpToGoal(ReferenceController):
    """Goes straight to the final target, with no smoothing."""

    def step(self, obs):
        return Command(self.plan[-1][1])


@pytest.fixture(scope="module")
def sim():
    return Sim()


def test_constants_match_model(sim):
    reach = UPPER_ARM + FOREARM + GRIPPER
    np.testing.assert_allclose(sim.true_position_of(np.zeros(4)), [reach, 0, BASE_HEIGHT], atol=1e-9)
    # Positive shoulder is up; positive base is counter-clockwise from above.
    np.testing.assert_allclose(sim.true_position_of([0, np.pi / 2, 0, 0]), [0, 0, BASE_HEIGHT + reach], atol=1e-9)
    np.testing.assert_allclose(sim.true_position_of([np.pi / 2, 0, 0, 0]), [0, reach, BASE_HEIGHT], atol=1e-9)
    np.testing.assert_allclose(
        sim.true_position_of(HOME), [FOREARM, 0, BASE_HEIGHT + UPPER_ARM - GRIPPER], atol=1e-9
    )
    for i, name in enumerate(JOINTS):
        np.testing.assert_allclose(sim.model.joint(name).range, JOINT_LIMITS[i])
        np.testing.assert_allclose(sim.model.actuator(name).ctrlrange, JOINT_LIMITS[i])


def test_everything_stays_put_when_idle(sim):
    sim.reset()
    before = sim.observe()
    for _ in range(500):
        sim.apply(Command(HOME))
        sim.advance()
    after = sim.observe()
    np.testing.assert_allclose(after.joint_positions, HOME, atol=1e-3)
    np.testing.assert_allclose(after.apple_position, before.apple_position, atol=1e-3)
    assert after.gripper_opening == pytest.approx(GRIPPER_MAX, abs=1e-3)


def test_bad_commands_are_rejected(sim):
    with pytest.raises(ValueError):
        sim.apply(Command([0, 0, 0]))
    with pytest.raises(ValueError):
        sim.apply(Command([0, 0, 0, np.nan]))


@pytest.mark.parametrize("seed", [None, *range(15)])
@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_is_solvable(sim, name, seed):
    result = simulate(sim, ReferenceController(), SCENARIOS[name](), seed)
    assert result.success, result.message


@pytest.mark.parametrize("name", SCENARIOS)
def test_holding_still_fails(sim, name):
    assert not simulate(sim, HoldStill(), SCENARIOS[name]()).success


def test_smooth_rejects_a_sudden_jump(sim):
    assert simulate(sim, JumpToGoal(), SCENARIOS["reach"]()).success
    assert not simulate(sim, JumpToGoal(), SCENARIOS["smooth"]()).success
