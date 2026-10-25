import plotly.graph_objects as go
from collections import defaultdict
from util.dataclass_definition import OperationEntry


class GanttPlotter:
    """
    Generates a Plotly Gantt chart from a completed schedule_log.

    Y-axis layout:
      Ovens         → one shared row per equipment (single-capacity, no overlap)
      External Coop → one sub-row per order (parallel jobs)

    Equipment type comes from the optional equipment_lookup; without it, it is inferred from overlapping jobs.
    """

    _COLORS = [
        "#4C9BE8", "#E8834C", "#4CE8A0", "#E84C6B",
        "#A04CE8", "#E8D44C", "#4CE8D4", "#E84CA0",
    ]

    @staticmethod
    def plot(schedule_log: list[OperationEntry], equipment_lookup: dict | None = None):
        """
        Build and return a Plotly Figure from the schedule log.
        Returns None if schedule_log is empty.
        """

        if not schedule_log:
            print("GanttPlotter: schedule_log is empty.")
            return None

        order_ids  = sorted(set(e.order_id for e in schedule_log))
        color_map  = {
            oid: GanttPlotter._COLORS[i % len(GanttPlotter._COLORS)]
            for i, oid in enumerate(order_ids)
        }

        # y-axis labels
        # Ovens: one shared row per equipment (single-capacity, no overlap)
        # Ext coop: one sub-row per order running on that equipment

        by_equipment: dict[str, list[OperationEntry]] = defaultdict(list)
        for entry in schedule_log:
            by_equipment[entry.equipment_id].append(entry)

        def has_parallel(entries: list[OperationEntry]) -> bool:
            """True if any two entries on this equipment overlap in time."""
            sorted_entries = sorted(entries, key=lambda e: e.start_offset_secs)
            for i in range(len(sorted_entries) - 1):
                if sorted_entries[i].end_offset_secs > sorted_entries[i + 1].start_offset_secs:
                    return True
            return False

        def is_external(eq_id: str, entries: list[OperationEntry]) -> bool:
            """Use equipment metadata when given, else infer from overlapping jobs."""
            if equipment_lookup is not None and int(eq_id) in equipment_lookup:
                return not equipment_lookup[int(eq_id)].oven
            return has_parallel(entries)

        # Build ordered y-axis rows
        # Ovens → single row
        # Ext coop → one row per order
        y_rows: list[str] = []
        entry_y: dict[tuple[str, str], str] = {}  # (eq_id, order_id) -> y label

        for eq_id in sorted(by_equipment.keys()):
            entries = by_equipment[eq_id]
            if is_external(eq_id, entries):
                # External cooperation — sub-row per order
                eq_orders = sorted(set(e.order_id for e in entries))
                for order_id in eq_orders:
                    label = f"Ext {eq_id} · Order {order_id}"
                    y_rows.append(label)
                    entry_y[(eq_id, order_id)] = label
            else:
                # Oven — single shared row
                label = f"Oven {eq_id}"
                y_rows.append(label)
                for e in entries:
                    entry_y[(eq_id, e.order_id)] = label

        # Build traces
        fig        = go.Figure()
        seen_orders: set[str] = set()

        for entry in schedule_log:
            y_label  = entry_y[(entry.equipment_id, entry.order_id)]
            color    = color_map[entry.order_id]
            duration = entry.end_offset_secs - entry.start_offset_secs
            show_leg = entry.order_id not in seen_orders
            seen_orders.add(entry.order_id)

            fig.add_trace(go.Bar(
                name=f"Order {entry.order_id}",
                x=[duration],
                y=[y_label],
                base=[entry.start_offset_secs],
                orientation="h",
                marker=dict(
                    color=color,
                    line=dict(color="white", width=1),
                ),
                text=f"O{entry.order_id} op{entry.operation_id}",
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=(
                    f"<b>Order {entry.order_id}</b><br>"
                    f"Operation : {entry.operation_id}<br>"
                    f"Equipment : {entry.equipment_id}<br>"
                    f"Start     : {entry.start_offset_secs}s<br>"
                    f"End       : {entry.end_offset_secs}s<br>"
                    f"Duration  : {duration}s"
                    "<extra></extra>"
                ),
                showlegend=show_leg,
            ))

        makespan = max(e.end_offset_secs for e in schedule_log)

        fig.update_layout(
            title = dict(
                text = f"Schedule Gantt Chart — Makespan: {makespan}s",
                font = dict(size=18),
                x    = 0.5,
            ),
            xaxis = dict(
                title     = "Time (seconds)",
                range     = [0, makespan * 1.05],
                showgrid  = True,
                gridcolor = "rgba(200,200,200,0.4)",
                zeroline  = True,
                dtick     = 10,
            ),
            yaxis = dict(
                title         = "Equipment",
                categoryorder = "array",
                categoryarray = y_rows[::-1],  # top-to-bottom order
                showgrid      = True,
                gridcolor     = "rgba(200,200,200,0.4)",
            ),
            barmode       = "overlay",
            bargap        = 0.15,
            bargroupgap   = 0.0,
            legend        = dict(
                title       = "Orders",
                bgcolor     = "rgba(255,255,255,0.9)",
                bordercolor = "rgba(0,0,0,0.15)",
                borderwidth = 1,
            ),
            plot_bgcolor  = "white",
            paper_bgcolor = "white",
            height        = max(300, len(y_rows) * 60 + 120),
            margin        = dict(l=160, r=40, t=70, b=60),
        )

        return fig
