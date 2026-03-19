import time
from config import  OrderId, ActionId, TimeSeconds
from gymnasium.spaces import Discrete
from util.dataclass_definition import OperationEntry
from common.input import read_data
import numpy as np


OrderId = OrderId
ActionId = ActionId
TimeSeconds = TimeSeconds


class Simulator:
    """
        Core scheduling engine for the Job Shop Scheduling Problem.
        Maintains episode state and enforces all constraints:
          - Precedence: operations within a routing run in sequence
          - Oven capacity: single job at a time, must fit within one availability window
          - External Cooperation: unlimited parallel jobs, no window constraint
    """

    def __init__(self):
        self.initial_state    = read_data()
        self.orders           = self.initial_state.orders
        self.order_lookup     = {o.id: o for o in self.orders}
        self.routing_lookup   = {r.id: r for r in self.initial_state.routing.values()}
        self.equipment_lookup = {eq.id: eq for eq in self.initial_state.equipment.values()}
        self.avail_lookup     = self.initial_state.equipment_availability


        self.action_map: dict[ActionId, OrderId]   = self._build_action_map()
        self.n_actions    = len(self.action_map)
        self.action_space = Discrete(self.n_actions)

        self.order_op_count = {
            o.id: len(self.routing_lookup[o.routing_id].operations)
            for o in self.orders
        }

        self.order_progress:       dict[int, int] = {}
        self.order_ready_time:     dict[int, int] = {}
        self.equipment_busy_until: dict[int, int] = {}
        self.current_time:         int = 0
        self.schedule_log:         list[OperationEntry] = []
        self.infeasible_ops = 0
        self.reset()


    def reset(self) -> None:
        """Reset all episode state. Called at the start of each episode."""

        self.order_progress       = {o.id: 0 for o in self.orders}
        self.order_ready_time     = {o.id: 0 for o in self.orders}
        self.equipment_busy_until = {eq_id: 0 for eq_id in self.equipment_lookup}
        self.current_time         = 0
        self.schedule_log         = []
        self.infeasible_ops = 0

    def interact(self, action_id: ActionId) -> None:

        """
        Main entry point for the env. Schedules the chosen action then
        advances the internal clock until valid actions exist or episode is done.
        """

        self.schedule(action_id)
        while not self.is_done():
            mask = self.get_valid_action_mask()
            # self.debug(mask, action_id)
            if np.any(mask):
                break

            advanced = self.advance_clock()
            if not advanced:
                break  # deadlock

    def schedule(self, action_id: ActionId) -> None:
        """
        Commit one operation to the schedule and update all state:
          - equipment_busy_until for ovens
          - order_ready_time to enforce precedence for the next op
          - order_progress to advance the order's routing pointer
          - schedule_log to record the entry
        """

        order_id: OrderId = self.action_map[action_id]
        op_index: int = self.order_progress[order_id]
        # self.debug(self.get_valid_action_mask(), order_id)
        # Guard: order already complete — should have been masked out
        if op_index >= self.order_op_count[order_id]:
            return

        slot = self._compute_slot(order_id, op_index)
        if slot is None:
            self.order_progress[order_id] += 1
            self.infeasible_ops += 1
            return

        order = self.order_lookup[order_id]
        routing = self.routing_lookup[order.routing_id]
        operation = routing.operations[op_index]
        equipment = self.equipment_lookup[operation.equipment_id]
        start, end = slot

        if equipment.oven:
            self.equipment_busy_until[equipment.id] = end

        self.order_ready_time[order_id] = end
        self.order_progress[order_id] += 1

        self.schedule_log.append(OperationEntry(
            equipment_id=str(equipment.id),
            order_id=str(order_id),
            operation_id=str(operation.id),
            start_offset_secs=start,
            end_offset_secs=end,
        ))

    def get_valid_action_mask(self) -> np.ndarray:
        """
        Return a boolean array of shape (n_actions,).
        True  = this order's next op can be scheduled right now.
        False = order complete, or no valid slot exists.
        Called by both the environment (MaskablePPO) and interact() internally.
        """

        mask = np.zeros(self.n_actions, dtype=bool)
        for action_id, order_id in self.action_map.items():
            op_index = self.order_progress[order_id]
            if op_index >= self.order_op_count[order_id]:
                continue
            if self._compute_slot(order_id, op_index) is not None:
                mask[action_id] = True
        return mask

    def advance_clock(self) -> bool:
        """
        Jump current_time to the earliest moment something unblocks:
          - an oven finishing
          - an order's preceding op finishing
          - an availability window opening
        Returns False if no future events exist (deadlock in data).
        """
        candidates = []

        # Order preceding-op finishing unblocks next op
        for o in self.orders:
            if self.order_progress[o.id] < self.order_op_count[o.id]:
                t = self.order_ready_time[o.id]
                if t > self.current_time:
                    candidates.append(t)

        # Oven freeing up unblocks oven capacity
        for eq_id, busy_until in self.equipment_busy_until.items():
            eq = self.equipment_lookup[eq_id]
            if eq.oven and busy_until > self.current_time:
                candidates.append(busy_until)

        # Availability window opening may unblock a slot
        for eq_id, eq in self.equipment_lookup.items():
            if eq.oven:
                for win_start, _ in self._get_available_windows(eq_id):
                    if win_start > self.current_time:
                        candidates.append(win_start)

        if not candidates:
            return False

        self.current_time = min(candidates)
        return True

    def is_done(self) -> bool:
        """Return True when all operations across all orders are finished."""

        return all(
            self.order_progress[o.id] == self.order_op_count[o.id]
            for o in self.orders
        )


    def _compute_slot(self, order_id: int, op_index: int) -> tuple[int, int] | None:
        """
        Derive (start, end) for this operation given current state.
        Single source of truth used by both get_valid_action_mask() and schedule()
        so they can never disagree about what is valid.
        Returns None if no valid slot exists.
        """

        # Guard: op_index out of range means order is complete
        if op_index >= self.order_op_count[order_id]:
            return None

        order = self.order_lookup[order_id]
        routing = self.routing_lookup[order.routing_id]
        operation = routing.operations[op_index]
        equipment = self.equipment_lookup[operation.equipment_id]
        earliest = self._earliest_start(order_id, equipment.id)

        if equipment.oven:
            return self._find_oven_slot(equipment.id, earliest, operation.process_time)
        else:
            return earliest, earliest + operation.process_time

    def _earliest_start(self, order_id: int, equipment_id: int) -> int:
        """
       Earliest time this order can start on this equipment.
       Takes the max of order_ready_time (precedence) and equipment_busy_until (capacity).
       """

        return max(
            self.current_time,
            self.order_ready_time[order_id],
            self.equipment_busy_until.get(equipment_id, 0),
        )

    # ------------------------------------------------------------------ #
    # Internal methods                                                     #
    # ------------------------------------------------------------------ #

    def _build_action_map(self) -> dict[ActionId, OrderId]:
        """
        Action i = 'schedule the next pending op of order i'.
        op_index is derived from order_progress — not chosen by the agent.
        """
        return {i: order.id for i, order in enumerate(self.orders)}

    def _get_available_windows(self, equipment_id: int) -> list[tuple[int, int]]:
        """Return sorted list of (start, end) for all AVAILABLE windows on this equipment."""

        return sorted(
            (w.start_second, w.end_second)
            for w in self.avail_lookup.get(str(equipment_id), [])
            if w.status == "AVAILABLE"
        )

    def _find_oven_slot(
            self, equipment_id: int, earliest_start: int, process_time: int
    ) -> tuple[int, int] | None:
        """
        Find the earliest (start, end) that fits entirely within one AVAILABLE window.
        An operation cannot bridge two windows across an unavailability gap.
        Returns None if no window can accommodate the operation.
        """

        windows = self._get_available_windows(equipment_id)

        for win_start, win_end in windows:
            if win_end - win_start < process_time:
                continue  # physically too short regardless of when we arrive
            if win_end <= earliest_start:
                continue  # window already passed
            candidate_start = max(earliest_start, win_start)
            if candidate_start + process_time <= win_end:
                return candidate_start, candidate_start + process_time

        return None  # no valid window — will be caught by mask or raise

    def _raise_no_slot(self, order_id: int, op_index: int) -> None:
        order     = self.order_lookup[order_id]
        routing   = self.routing_lookup[order.routing_id]
        operation = routing.operations[op_index]
        equipment = self.equipment_lookup[operation.equipment_id]
        earliest  = self._earliest_start(order_id, equipment.id)
        raise RuntimeError(
            f"No valid slot for order={order_id} op={op_index}\n"
            f"  equipment      : {equipment.id} (oven={equipment.oven})\n"
            f"  process_time   : {operation.process_time}\n"
            f"  earliest_start : {earliest}\n"
            f"  current_time   : {self.current_time}\n"
            f"  order_ready    : {self.order_ready_time[order_id]}\n"
            f"  equipment_busy : {self.equipment_busy_until.get(equipment.id, 0)}\n"
            f"  windows        : {self._get_available_windows(equipment.id)}"
        )

    def debug(self, mask, action):
        """
        It prints clock, action, valid mask
        Only used for debugging purposes
        Called in interact
        """

        time.sleep(1)
        print("clock:", self.current_time)
        print("action:", action)
        print("mask:", mask)


