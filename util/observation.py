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
        self.max_priority  = max(max(o.priority for o in simulator.orders), 1)

        def box(n):
            return Box(0.0, 1.0, (n,), dtype=np.float32)

        self.observation_space = Dict({
            # fraction of ops completed per order
            "order_progress": box(self.n_orders),
            # normalized earliest start time per order (precedence)
            "order_ready_times": box(self.n_orders),
            # normalized time until each oven is free from the current clock (0 for ext coop)
            "equipment_busy": box(self.n_equipment),
            # normalized process time of each order's next op (0 if done)
            "next_op_duration": box(self.n_orders),
            # is the next op going to an oven (1) or ext coop (0)
            "next_op_is_oven": box(self.n_orders),
            # normalized start of the next op's feasible slot, so the agent sees the
            # availability windows indirectly (1.0 if none / order done)
            "next_slot_start": box(self.n_orders),
            # order priority / max priority
            "order_priority": box(self.n_orders),
            # current simulator clock
            "current_time": box(1),
        })

    def reset(self) -> None:
        """No-op. Simulator reference stays valid across resets."""
        pass

    def _norm(self, value: float) -> float:
        return float(min(max(value / self.TIME_SCALE, 0.0), 1.0))

    def build(self) -> dict:
        """Construct observation dict from current simulator state."""

        sim = self.sim

        order_progress   = np.zeros(self.n_orders,    dtype=np.float32)
        order_ready      = np.zeros(self.n_orders,    dtype=np.float32)
        next_op_duration = np.zeros(self.n_orders,    dtype=np.float32)
        next_op_is_oven  = np.zeros(self.n_orders,    dtype=np.float32)
        next_slot_start  = np.ones(self.n_orders,     dtype=np.float32)
        order_priority   = np.zeros(self.n_orders,    dtype=np.float32)
        equipment_busy   = np.zeros(self.n_equipment, dtype=np.float32)

        for i, order_id in enumerate(self.order_ids):
            order     = sim.order_lookup[order_id]
            routing   = sim.routing_lookup[order.routing_id]
            completed = sim.order_progress[order_id]
            total     = sim.order_op_count[order_id]

            order_progress[i] = completed / self.max_ops
            order_ready[i]    = self._norm(sim.order_ready_time[order_id])
            order_priority[i] = order.priority / self.max_priority

            if completed < total:
                next_op = routing.operations[completed]
                eq      = sim.equipment_lookup[next_op.equipment_id]
                next_op_duration[i] = self._norm(next_op.process_time)
                next_op_is_oven[i]  = 1.0 if eq.oven else 0.0
                slot = sim.next_slot(order_id)
                if slot is not None:
                    next_slot_start[i] = self._norm(slot[0])

        for j, eq_id in enumerate(self.equipment_ids):
            if sim.equipment_lookup[eq_id].oven:
                remaining = sim.equipment_busy_until.get(eq_id, 0) - sim.current_time
                equipment_busy[j] = self._norm(remaining)

        return {
            "order_progress":    order_progress,
            "order_ready_times": order_ready,
            "equipment_busy":    equipment_busy,
            "next_op_duration":  next_op_duration,
            "next_op_is_oven":   next_op_is_oven,
            "next_slot_start":   next_slot_start,
            "order_priority":    order_priority,
            "current_time":      np.array([self._norm(sim.current_time)], dtype=np.float32),
        }
