import numpy as np
from gymnasium.spaces import Dict, Box
from config import TIME_SCALE

class ObservationBuilder:
    """
   Builds normalized observations from simulator state for MaskablePPO.
   All values clipped to [0, 1] using TIME_SCALE as the normalization ceiling.
   Shares the same Simulator reference across episodes — reset() is a no-op.
   """


    TIME_SCALE = TIME_SCALE  # tune to your max window end_second

    def __init__(self, simulator):
        self.sim           = simulator
        self.n_orders      = len(simulator.orders)
        self.n_equipment   = len(simulator.equipment_lookup)
        self.order_ids     = [o.id for o in simulator.orders]
        self.equipment_ids = list(simulator.equipment_lookup.keys())
        self.max_ops       = max(simulator.order_op_count.values())

        self.observation_space = Dict({
            # fraction of ops completed per order
            "order_progress": Box(0.0, 1.0, (self.n_orders,), dtype=np.float32),
            # normalized-earliest start time per order
            "order_ready_times": Box(0.0, 1.0, (self.n_orders,), dtype=np.float32),
            # fraction of ops remaining per order
            "remaining_ops": Box(0.0, 1.0, (self.n_orders,), dtype=np.float32),
            # normalized time until each oven is free (0 for ext coop)
            "equipment_busy": Box(0.0, 1.0, (self.n_equipment,), dtype=np.float32),
            # normalized process time of each order's next op (0 if done)
            "next_op_duration": Box(0.0, 1.0, (self.n_orders,), dtype=np.float32),
            # is the next op going to an oven (1) or ext coop (0)
            "next_op_is_oven": Box(0.0, 1.0, (self.n_orders,), dtype=np.float32),
        })

    def reset(self) -> None:
        """No-op. Simulator reference stays valid across resets."""
        pass

    def build(self) -> dict:
        """
        Construct observation dict from current simulator state.
        Keys: order_progress, order_ready_times, remaining_ops,
              equipment_busy, next_op_duration, next_op_is_oven.
        """

        sim = self.sim

        order_progress   = np.zeros(self.n_orders,    dtype=np.float32)
        order_ready      = np.zeros(self.n_orders,    dtype=np.float32)
        remaining_ops    = np.zeros(self.n_orders,    dtype=np.float32)
        next_op_duration = np.zeros(self.n_orders,    dtype=np.float32)
        next_op_is_oven  = np.zeros(self.n_orders,    dtype=np.float32)
        equipment_busy   = np.zeros(self.n_equipment, dtype=np.float32)

        for i, order_id in enumerate(self.order_ids):
            order     = sim.order_lookup[order_id]
            routing   = sim.routing_lookup[order.routing_id]
            completed = sim.order_progress[order_id]
            total     = sim.order_op_count[order_id]
            remaining = total - completed

            order_progress[i] = completed / self.max_ops
            order_ready[i]    = min(sim.order_ready_time[order_id] / self.TIME_SCALE, 1.0)
            remaining_ops[i]  = remaining / self.max_ops

            if remaining > 0:
                next_op = routing.operations[completed]
                eq      = sim.equipment_lookup[next_op.equipment_id]
                next_op_duration[i] = min(next_op.process_time / self.TIME_SCALE, 1.0)
                next_op_is_oven[i]  = 1.0 if eq.oven else 0.0

        for j, eq_id in enumerate(self.equipment_ids):
            if sim.equipment_lookup[eq_id].oven:
                equipment_busy[j] = min(
                    sim.equipment_busy_until.get(eq_id, 0) / self.TIME_SCALE, 1.0
                )

        return {
            "order_progress":   order_progress,
            "order_ready_times": order_ready,
            "remaining_ops":    remaining_ops,
            "equipment_busy":   equipment_busy,
            "next_op_duration": next_op_duration,
            "next_op_is_oven":  next_op_is_oven,
        }
