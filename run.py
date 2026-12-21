"""Run your controller in a scenario. See README.md."""

import argparse
import sys
import time

from arm import CONTROL_DT, Sim
from scenarios import SCENARIOS, check_fk, simulate


def open_viewer(sim):
    import mujoco.viewer

    try:
        return mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False)
    except RuntimeError as error:
        if "mjpython" in str(error):
            sys.exit("The viewer needs mjpython on macOS: uv run mjpython run.py ...\n(or add --headless)")
        raise


class Pacer:
    """Keeps the viewer updated and the simulation at real-time speed."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.next = time.perf_counter()

    def __call__(self):
        self.viewer.sync()
        self.next = max(self.next + CONTROL_DT, time.perf_counter() - 0.1)
        time.sleep(max(0, self.next - time.perf_counter()))
        return self.viewer.is_running()


def sliders(sim):
    sim.reset()
    with open_viewer(sim) as viewer:
        print("Drag the sliders under 'Control' in the right-hand panel. Close the window to quit.", flush=True)
        pace = Pacer(viewer)
        while pace():
            sim.advance()


def report(result):
    print(("PASS: " if result.success else "FAIL: ") + result.message, flush=True)
    return 0 if result.success else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scenario", choices=["pose", "fk", "reach", "smooth", "pickup"])
    mode.add_argument("--sliders", action="store_true", help="move the arm by hand")
    parser.add_argument("--seed", type=int, help="randomise the layout")
    parser.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    args = parser.parse_args()

    sim = Sim()
    if args.sliders:
        sliders(sim)
        return 0

    from controller import Controller

    controller = Controller()
    if args.scenario == "fk":
        try:
            return report(check_fk(sim, controller))
        except NotImplementedError:
            sys.exit("Controller.forward_kinematics isn't written yet.")

    scenario = SCENARIOS[args.scenario]()
    if args.headless:
        return report(simulate(sim, controller, scenario, args.seed))

    with open_viewer(sim) as viewer:
        pace = Pacer(viewer)
        result = simulate(sim, controller, scenario, args.seed, on_step=pace)
        if result is None:
            print("Window closed before the scenario finished.")
            return 1
        code = report(result)
        print("Close the window to quit.", flush=True)
        while pace():  # keep going so you can look around
            sim.apply(controller.step(sim.observe()))
            sim.advance()
        return code


if __name__ == "__main__":
    sys.exit(main())
