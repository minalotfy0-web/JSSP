from config import MAKESPAN_SCALE, STEP_SCALE, INFEASIBLE_PENALTY

class RewardBuilder:
    """
   Stateful reward builder — one instance per environment lifetime.

   Per-step : small negative reward proportional to the duration of the
              just-scheduled operation. Penalizes long idle gaps.
   Terminal : negative reward proportional to the makespan.
              Drives the agent to minimize total completion time.
   Infeasible: flat penalty per operation that could not be scheduled
              due to oven contention consuming all available windows.
   """

    def __init__(self, simulator):
        self.sim = simulator

    def reset(self) -> None:
        """No-op. No internal state to clear between episodes."""
        pass

    def compute(self) -> float:
        """
       Compute reward for the current step.
       Returns terminal reward if episode is done, per-step reward otherwise.
       """

        if not self.sim.schedule_log:
            return 0.0

        # Per-step: small negative for each second of processing time added
        # Normalised by a rough upper bound so values stay in [-1, 0]
        last = self.sim.schedule_log[-1]
        step_cost = -(last.end_offset_secs - last.start_offset_secs) / 1000.0

        infeasible_penalty = -1.0 * self.sim.infeasible_ops

        if self.sim.is_done():
            makespan = max(e.end_offset_secs for e in self.sim.schedule_log)
            # Normalise makespan to roughly [-1, 0] range
            makespan_penalty = -(makespan / 1000.0)
            return makespan_penalty + infeasible_penalty

        return step_cost + infeasible_penalty
