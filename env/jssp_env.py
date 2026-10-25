import numpy as np
import gymnasium as gym
from env.simulator import Simulator
from util.observation import ObservationBuilder
from util.reward import RewardBuilder


class JSSPEnv(gym.Env):
    """
    Gymnasium environment for the Job Shop Scheduling Problem.
    Wraps Simulator, ObservationBuilder, and RewardBuilder.
    One step = one operation selected by the agent → simulator runs scheduling + clock advance internally.
    The environment is deterministic, so `seed` only seeds Gymnasium's RNG.
    """

    def __init__(self, input_dir: str | None = None):
        self.sim         = Simulator(input_dir)
        self.obs_builder = ObservationBuilder(self.sim)
        self.rew_builder = RewardBuilder(self.sim)

        self.action_space      = self.sim.action_space
        self.observation_space = self.obs_builder.observation_space

    def reset(self, seed=None, options=None):
        """Reset all modules in-place. No object reconstruction."""

        super().reset(seed=seed)
        self.sim.reset()
        self.obs_builder.reset()
        self.rew_builder.reset()
        return self.obs_builder.build(), {}

    def step(self, action: int):
        """
        Execute one agent action.
        Delegates scheduling and clock advance to sim.interact().
        Always returns a 5-tuple.
        """

        self.sim.interact(int(action))  # schedules + advances internal clock
        obs        = self.obs_builder.build()
        reward     = self.rew_builder.compute()
        terminated = self.sim.is_done()
        info       = {"makespan": self.sim.makespan(), "infeasible_ops": self.sim.infeasible_ops}
        return obs, reward, terminated, False, info

    def action_masks(self) -> np.ndarray:
        """
        Returns current valid action mask.
        Has at least one True entry until the episode is done: sim.interact()
        advances the clock, and abandons unschedulable ops, before returning.
        """
        return self.sim.get_valid_action_mask()


if __name__ == "__main__":
    env = JSSPEnv()

    for ep in range(3):
        obs, _ = env.reset()
        done = False
        step = 0
        print(f"\n=== Episode {ep} ===")
        while not done:
            mask = env.action_masks()
            valid_count = np.sum(mask)
            action = int(np.random.choice(np.where(mask)[0]))
            obs, reward, done, _, _ = env.step(action)
            print(f"  step={step} valid_actions={valid_count} action={action} reward={reward:.4f}")
            step += 1
        print(f"  total steps={step}")
