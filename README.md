# Job Shop Scheduling Problem — RL Environment

A Gymnasium-compatible reinforcement learning environment for the 
Job Shop Scheduling Problem (JSSP), built for Phantasma Labs.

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
| Oven capacity | Single job at a time; free gaps between earlier bookings can be reused |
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
  observation.py    ← Builds normalised observation dict for PPO (incl. next-slot start, clock, priority)
  reward.py         ← Dense reward: -makespan growth per step, one-off infeasible penalty
  dataclass_definition.py
  gantt_plot.py       ← Plotly Gantt chart generation

common/
  input.py          ← Reads JSON input data into dataclasses


train.py            ← MaskablePPO training loop
evaluate.py         ← Load model, run episode, plot Gantt chart
tests/              ← pytest suite (constraints, rewards, observations)
config.py           ← All hyperparameters and constants in one place
```

---

## Code Walkthrough Diagrams

### System overview
How the training and evaluation scripts, the MaskablePPO agent, the Gymnasium environment and the simulator fit together.

![JSSP code overview](docs/diagrams/overview.svg)

### One agent step
What happens in a single `action_masks()` + `env.step(action)` call: mask, schedule and advance the clock, observe, reward, return.

![One env.step() call](docs/diagrams/step.svg)

### Scheduling logic in `Simulator.interact()`
Earliest start, the oven vs. external-cooperation split, the oven window and gap search, and how the clock loop guarantees every episode ends.

![Simulator.interact() scheduling logic](docs/diagrams/scheduling.svg)

### Train → evaluate pipeline
From `create_run_dir()` through PPO rollouts and updates to the saved model, the deterministic evaluation and the Gantt chart.

![Train to evaluate pipeline](docs/diagrams/pipeline.svg)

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
python evaluate.py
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

- Python 3.10+ (CI runs 3.10, 3.11, 3.12)
- Gymnasium
- sb3-contrib (MaskablePPO)
- Plotly

---

## Tests

```bash
pip install -r requirements.txt
pytest
```

Covers precedence, oven capacity, oven time-blocks, reward bookkeeping, observation
shape, and episode termination when an operation can never fit.

## Behaviour notes

- **Reward:** each step returns `-(makespan growth) / TIME_SCALE`, so the episode return
  is exactly `-makespan / TIME_SCALE`. Each op that becomes infeasible costs
  `INFEASIBLE_PENALTY` once.
- **Deadlocks:** if nothing is schedulable and the clock cannot advance, the remaining
  ops are marked infeasible and the episode ends, so the action mask is never all-False
  mid-episode.
- **External Cooperation** ignores its availability windows by design (see the
  constraint table); only ovens are window-constrained.
- **Input location:** `read_data()` resolves `input_json_files/` relative to the repo,
  so scripts work from any working directory.
