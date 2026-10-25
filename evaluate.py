import os
from datetime import datetime

from sb3_contrib import MaskablePPO

from env.jssp_env import JSSPEnv
from util.gantt_plot import GanttPlotter
from util.run_manager import get_latest_run


def evaluate(run_path: str):
    model_path = os.path.join(run_path, "model", "agent")

    model = MaskablePPO.load(model_path)

    env = JSSPEnv()
    obs, _ = env.reset()

    done = False

    while not done:
        action_masks = env.action_masks()
        action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)

        obs, reward, done, truncated, info = env.step(int(action))

    print(env.sim.schedule_log)
    print(f"Makespan: {env.sim.makespan()}s  Infeasible ops: {env.sim.infeasible_ops}")
    fig = GanttPlotter.plot(env.sim.schedule_log, env.sim.equipment_lookup)

    if fig:
        # timestamped file
        plot_name = datetime.now().strftime("gantt_%H-%M-%S.html")
        fig.write_html(os.path.join(run_path, "plots", plot_name))


if __name__ == "__main__":
    evaluate(get_latest_run())
