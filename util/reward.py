from config import MAKESPAN_SCALE, INFEASIBLE_PENALTY


class RewardBuilder:
    """
    Stateful reward builder — one instance per environment lifetime.

    Per step : -(growth of the makespan caused by this step) * MAKESPAN_SCALE.
               These increments telescope, so the episode return is exactly
               -makespan * MAKESPAN_SCALE while still giving dense feedback
               on which choices stretch the schedule.
    Infeasible: INFEASIBLE_PENALTY for each op that became infeasible during
               this step (charged once, not on every later step).
    """

    def __init__(self, simulator):
        self.sim = simulator
        self.reset()

    def reset(self) -> None:
        """Clear the baselines compared against on the next compute()."""

        self._prev_makespan = 0
        self._prev_infeasible = 0

    def compute(self) -> float:
        """Reward for the step that just finished."""

        makespan = self.sim.makespan()
        infeasible = self.sim.infeasible_ops

        reward = -(makespan - self._prev_makespan) * MAKESPAN_SCALE
        reward += (infeasible - self._prev_infeasible) * INFEASIBLE_PENALTY

        self._prev_makespan = makespan
        self._prev_infeasible = infeasible
        return float(reward)
