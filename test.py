import os
from sb3_contrib import MaskablePPO
from env.jssp_env import JSSPEnv
from util.gantt_plot import GanttPlotter
from datetime import datetime
from util.run_manager import get_latest_run


def test(run_path: str):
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
    fig = GanttPlotter.plot(env.sim.schedule_log)

    if fig:
        # timestamped file
        plot_name = datetime.now().strftime("gantt_%H-%M-%S.html")
        fig.write_html(os.path.join(run_path, "plots", plot_name))




run_path = get_latest_run()
test(run_path)