import os
from datetime import datetime
from sb3_contrib import MaskablePPO
from env.jssp_env import JSSPEnv


def create_run_dir():
    now = datetime.now()

    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S")

    base_path = os.path.join("runs", date_str, time_str)

    os.makedirs(os.path.join(base_path, "model"), exist_ok=True)
    os.makedirs(os.path.join(base_path, "logs"), exist_ok=True)
    os.makedirs(os.path.join(base_path, "plots"), exist_ok=True)

    return base_path


def train(timesteps=500_000):
    run_path = create_run_dir()
    env      = JSSPEnv()
    n_orders = len(env.sim.orders)

    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        n_steps=n_orders * 20,   # 20 full episodes per rollout
        batch_size=n_orders * 4, # divides n_steps
        n_epochs=10,
        gamma=1.0,
        learning_rate=3e-3,
        ent_coef=0.05,
        clip_range=0.2,
        tensorboard_log=os.path.join(run_path, "logs"),
    )

    model.learn(total_timesteps=timesteps)
    model.save(os.path.join(run_path, "model", "agent"))


if __name__ == "__main__":
    train(timesteps=10_000)