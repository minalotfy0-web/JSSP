import numpy as np
from gymnasium.spaces import Discrete

from config import ActionId, MAX_CLOCK_ADVANCES, OrderId
from util.dataclass_definition import OperationEntry
from common.input import read_data


class Simulator:
    """
    Core scheduling engine for the Job Shop Scheduling Problem.
    Maintains episode state and enforces all constraints:
      - Precedence: operations within a routing run in sequence
      - Oven capacity: single job at a time, must fit within one availability
        window. Free gaps between earlier bookings can be reused.
      - External Cooperation: unlimited parallel jobs, no window constraint
    """

    def __init__(self, input_dir: str | None = None):
        self.initial_state    = read_data(input_dir) if input_dir else read_data()
        self.orders           = self.initial_state.orders
        self.order_lookup     = {o.id: o for o in self.orders}
        self.routing_lookup   = {r.id: r for r in self.initial_state.routing.values()}
        self.equipment_lookup = {eq.id: eq for eq in self.initial_state.equipment.values()}
        self.avail_lookup     = self.initial_state.equipment_availability

        self.action_map: dict[ActionId, OrderId] = self._build_action_map()
        self.n_actions    = len(self.action_map)
        self.action_space = Discrete(self.n_actions)

        self.order_op_count = {
            o.id: len(self.routing_lookup[o.routing_id].operations)
            for o in self.orders
        }

        self.order_progress:       dict[int, int] = {}
        self.order_ready_time:     dict[int, int] = {}
        self.equipment_busy_until: dict[int, int] = {}
        self.equipment_bookings:   dict[int, list[tuple[int, int]]] = {}
        self.current_time:         int = 0
        self.schedule_log:         list[OperationEntry] = []
        self.infeasible_ops        = 0
        self.reset()

    def reset(self) -> None:
        """Reset all episode state. Called at the start of each episode."""

        self.order_progress       = {o.id: 0 for o in self.orders}
        self.order_ready_time     = {o.id: 0 for o in self.orders}
        self.equipment_busy_until = {eq_id: 0 for eq_id in self.equipment_lookup}
        self.equipment_bookings   = {eq_id: [] for eq_id in self.equipment_lookup}
        self.current_time         = 0
        self.schedule_log         = []
        self.infeasible_ops       = 0

    def interact(self, action_id: ActionId) -> None:
        """
        Main entry point for the env. Schedules the chosen action then
        advances the internal clock until valid actions exist or episode is done.
        If the clock cannot advance and nothing is schedulable (deadlock in the
        data, e.g. an op fits no remaining window), every remaining op is marked
        infeasible so the episode always ends in either a non-empty mask or done.
        """

        self.schedule(action_id)
        advances = 0
        while not self.is_done():
            if np.any(self.get_valid_action_mask()):
                break
            if advances >= MAX_CLOCK_ADVANCES or not self.advance_clock():
                self._abandon_remaining()
                break
            advances += 1

    def schedule(self, action_id: ActionId) -> None:
        """
        Commit one operation to the schedule and update all state:
          - equipment_busy_until / equipment_bookings for ovens
          - order_ready_time to enforce precedence for the next op
          - order_progress to advance the order's routing pointer
          - schedule_log to record the entry
        An action with no valid slot (should be masked out) abandons the rest
        of that order: skipping just one op would break precedence.
        """

        order_id: OrderId = self.action_map[action_id]
        op_index: int = self.order_progress[order_id]
        if op_index >= self.order_op_count[order_id]:
            return

        slot = self._compute_slot(order_id, op_index)
        if slot is None:
            self._abandon_order(order_id)
            return

        order = self.order_lookup[order_id]
        routing = self.routing_lookup[order.routing_id]
        operation = routing.operations[op_index]
        equipment = self.equipment_lookup[operation.equipment_id]
        start, end = slot

        if equipment.oven:
            self.equipment_bookings[equipment.id].append((start, end))
            self.equipment_busy_until[equipment.id] = max(
                self.equipment_busy_until[equipment.id], end
            )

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
            if self.next_slot(order_id) is not None:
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

    def makespan(self) -> int:
        """Latest end time in the schedule so far (0 if nothing is scheduled)."""

        return max((e.end_offset_secs for e in self.schedule_log), default=0)

    def next_slot(self, order_id: int) -> tuple[int, int] | None:
        """Slot for the order's next op, or None if the order is complete / infeasible."""

        return self._compute_slot(order_id, self.order_progress[order_id])

    # ------------------------------------------------------------------ #
    # Internal methods                                                     #
    # ------------------------------------------------------------------ #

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
        earliest = self._earliest_start(order_id)

        if equipment.oven:
            return self._find_oven_slot(equipment.id, earliest, operation.process_time)
        return earliest, earliest + operation.process_time

    def _earliest_start(self, order_id: int) -> int:
        """
        Earliest time this order can start: the later of the clock and the
        order's precedence (ready) time. Oven capacity is handled by the
        booking check in _find_oven_slot, which lets later ops use earlier gaps.
        """

        return max(self.current_time, self.order_ready_time[order_id])

    def _build_action_map(self) -> dict[ActionId, OrderId]:
        """
        Action i = 'schedule the next pending op of order i'.
        op_index is derived from order_progress — not chosen by the agent.
        """
        return {i: order.id for i, order in enumerate(self.orders)}

    def _abandon_order(self, order_id: int) -> None:
        """Mark all remaining ops of an order infeasible (later ops depend on earlier)."""

        remaining = self.order_op_count[order_id] - self.order_progress[order_id]
        self.infeasible_ops += remaining
        self.order_progress[order_id] = self.order_op_count[order_id]

    def _abandon_remaining(self) -> None:
        for o in self.orders:
            self._abandon_order(o.id)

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
        Find the earliest (start, end) that fits entirely within one AVAILABLE
        window and does not overlap any existing booking on this oven.
        An operation cannot bridge two windows across an unavailability gap.
        Returns None if no window can accommodate the operation.
        """

        bookings = sorted(self.equipment_bookings.get(equipment_id, []))

        for win_start, win_end in self._get_available_windows(equipment_id):
            if win_end - win_start < process_time:
                continue  # physically too short regardless of when we arrive
            start = max(earliest_start, win_start)
            # push past any booking that overlaps [start, start + process_time)
            for b_start, b_end in bookings:
                if b_end <= start:
                    continue
                if b_start >= start + process_time:
                    break
                start = b_end
            if start + process_time <= win_end:
                return start, start + process_time

        return None
