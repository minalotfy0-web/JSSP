import os
from datetime import datetime
from sb3_contrib import MaskablePPO
from env.jssp_env import JSSPEnv
from config import (TOTAL_TIMESTEPS, N_EPOCHS, GAMMA, LEARNING_RATE, ENT_COEF, CLIP_RANGE, N_STEPS_MULTIPLIER, BATCH_SIZE_MULTIPLIER)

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
        n_steps=n_orders * N_STEPS_MULTIPLIER,   # 20 full episodes per rollout
        batch_size=n_orders * BATCH_SIZE_MULTIPLIER, # divides n_steps
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        learning_rate=LEARNING_RATE,
        ent_coef=ENT_COEF,
        clip_range=CLIP_RANGE,
        tensorboard_log=os.path.join(run_path, "logs"),
    )

    model.learn(total_timesteps=timesteps)
    model.save(os.path.join(run_path, "model", "agent"))


if __name__ == "__main__":


    train(timesteps=TOTAL_TIMESTEPS)
