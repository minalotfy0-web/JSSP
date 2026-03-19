# Job Shop Scheduling Problem — RL Environment

A Gymnasium-compatible reinforcement learning environment for the 
Job Shop Scheduling Problem (JSSP), built for Phantasma Labs interview task.

> **Note on AI usage:** Claude (Anthropic) was used as a coding assistant 
> throughout this project. All architectural decisions, bug diagnosis, and 
> problem understanding were developed collaboratively. I can speak to every 
> line of code and the reasoning behind it.

---

## Problem

A factory has two types of equipment — **Ovens** and **External Cooperation** 
(3rd party vendors). A set of orders must be scheduled through this equipment 
according to their routing (sequence of operations).

### Constraints enforced

| Constraint | Description |
|---|---|
| Precedence | Operations within a routing must run in sequence |
| Oven capacity | Single job at a time |
| Oven time-block | Operation must fit entirely within one availability window — cannot bridge across an unavailability gap |
| External Cooperation | Unlimited parallel jobs, no window constraint |
| No-wait | Once started, an operation runs to completion |

---

## Architecture
```
env/
  jssp_env.py       ← Gymnasium wrapper (reset, step, action_masks)
  simulator.py      ← Core scheduling engine

util/
  observation.py    ← Builds normalised observation dict for PPO
  reward.py         ← Per-step and terminal reward computation
  dataclass_definition.py
  gantt_plot.py       ← Plotly Gantt chart generation

common/
  input.py          ← Reads JSON input data into dataclasses


train.py            ← MaskablePPO training loop
test.py             ← Load model, run episode, plot Gantt chart
config.py           ← All hyperparameters and constants in one place
```

---

## Key Design Decisions

**Action space = orders, not (order, op_index) pairs**  
The op index is always determined by `order_progress` — giving the agent 
a choice over it just creates dead actions that get masked immediately. 
Collapsing to N actions (one per order) keeps the space small and every 
action meaningful, which was critical for learning.

**`_compute_slot()` as single source of truth**  
Both the action mask and the scheduler derive slot times from the same 
method. An early bug had them computing `earliest_start` independently — 
the mask approved actions that the scheduler then couldn't fulfil. 
Centralising this made correctness guaranteed by construction.

**Event-driven clock advance**  
When no valid actions exist the clock jumps to the minimum of three 
candidate event types: order ready times, oven free times, and 
availability window openings. The third type was a non-obvious addition — 
without it the clock could deadlock even when a new window was about to open.

**Parallel scheduling on External Cooperation**  
External Cooperation equipment never updates `equipment_busy_until` — 
multiple orders can run simultaneously. The Gantt chart detects parallelism 
from the schedule log itself (overlapping time ranges on the same equipment) 
and renders sub-rows accordingly.

---

## Bugs Solved

| # | Bug | Impact |
|---|---|---|
| 1 | Oven time-block constraint not enforced | Wrong schedule |
| 2 | order_ready_time never updated after scheduling | Precedence violated |
| 3 | equipment_busy_until and eq.next_available_time disconnected | Silent wrong state |
| 4 | Mask and schedule() computed earliest_start differently | RuntimeError mid-training |
| 5 | return block inside if-block — step() returned None | TypeError on unpack |
| 6 | advance_clock() missing window openings as candidates | Deadlock |
| 7 | Action space had (order, op_index) pairs — dead actions | entropy=0, no learning |
| 8 | model.predict() returns np.ndarray — not hashable | TypeError on dict lookup |

---

## Setup
```bash
pip install -r requirements.txt
```
```bash
# train
python train.py

# test latest run + generate Gantt chart
python test.py
```

---

## Output

Training logs written to `runs/<date>/<time>/logs/` — view with TensorBoard:
```bash
tensorboard --logdir runs/
```

Gantt chart saved to `runs/<date>/<time>/plots/` as an interactive HTML file.

---

## Stack

- Python 3.11
- Gymnasium
- sb3-contrib (MaskablePPO)
- Plotly
