# ── Type aliases ───────────────────────────────────────────────────────────────
OrderId      = int
EquipmentId  = int
ActionId     = int
TimeSeconds  = int

# ── Observation ────────────────────────────────────────────────────────────────
# Set to the largest end_second across all availability windows in your input data
TIME_SCALE: float = 500.0

# ── Reward ─────────────────────────────────────────────────────────────────────
MAKESPAN_SCALE:     float = 1.0 / TIME_SCALE   # reward per second of makespan growth
INFEASIBLE_PENALTY: float = -1.0               # one-off penalty per op that becomes infeasible

# ── Simulator ──────────────────────────────────────────────────────────────────
MAX_CLOCK_ADVANCES: int = 10_000               # safety cap on clock-advance loop per step

# ── Training ───────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS: int   = 500_000
N_EPOCHS:        int   = 10
GAMMA:           float = 1.0          # no discounting — makespan is terminal reward
LEARNING_RATE:   float = 3e-4
ENT_COEF:        float = 0.05         # entropy bonus — keeps policy exploring
CLIP_RANGE:      float = 0.2

# n_steps and batch_size are set dynamically in train.py based on episode length:
#   n_steps    = n_orders * N_STEPS_MULTIPLIER
#   batch_size = n_orders * BATCH_SIZE_MULTIPLIER
N_STEPS_MULTIPLIER:     int = 20
BATCH_SIZE_MULTIPLIER:  int = 4
