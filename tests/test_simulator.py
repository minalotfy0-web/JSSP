import json

import numpy as np
import pytest

from env.jssp_env import JSSPEnv
from env.simulator import Simulator


def random_episode(env, rng):
    env.reset()
    done, steps = False, 0
    while not done:
        mask = env.action_masks()
        assert mask.any(), "mask must have a valid action until the episode is done"
        _, _, done, truncated, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        assert not truncated
        steps += 1
        assert steps < 1000, "episode did not terminate"
    return env.sim


def windows(sim, eq_id):
    return sim._get_available_windows(int(eq_id))


@pytest.mark.parametrize("seed", range(20))
def test_random_schedules_respect_all_constraints(seed):
    sim = random_episode(JSSPEnv(), np.random.default_rng(seed))
    assert sim.infeasible_ops == 0
    assert len(sim.schedule_log) == sum(sim.order_op_count.values())

    # precedence: ops of one order run in routing order without overlap
    by_order = {}
    for e in sim.schedule_log:
        by_order.setdefault(e.order_id, []).append(e)
    for entries in by_order.values():
        for prev, nxt in zip(entries, entries[1:]):
            assert nxt.start_offset_secs >= prev.end_offset_secs

    for eq_id, eq in ((str(k), v) for k, v in sim.equipment_lookup.items()):
        entries = sorted(
            (e for e in sim.schedule_log if e.equipment_id == eq_id),
            key=lambda e: e.start_offset_secs,
        )
        if not eq.oven:
            continue
        # oven capacity: no overlaps
        for a, b in zip(entries, entries[1:]):
            assert a.end_offset_secs <= b.start_offset_secs
        # oven time-block: each op sits entirely inside one AVAILABLE window
        for e in entries:
            assert any(
                ws <= e.start_offset_secs and e.end_offset_secs <= we
                for ws, we in windows(sim, eq_id)
            )


def test_reward_sums_to_negative_scaled_makespan():
    from config import MAKESPAN_SCALE

    env = JSSPEnv()
    rng = np.random.default_rng(0)
    env.reset()
    total, done = 0.0, False
    while not done:
        mask = env.action_masks()
        _, r, done, _, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        total += r
    assert total == pytest.approx(-env.sim.makespan() * MAKESPAN_SCALE)


def test_observation_matches_space():
    env = JSSPEnv()
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    mask = env.action_masks()
    obs, *_ = env.step(int(np.flatnonzero(mask)[0]))
    assert env.observation_space.contains(obs)


def test_mask_and_schedule_agree():
    sim = Simulator()
    for action_id in range(sim.n_actions):
        slot = sim.next_slot(sim.action_map[action_id])
        assert (slot is not None) == bool(sim.get_valid_action_mask()[action_id])


def _write_input(tmp_path, windows_101, process_time):
    (tmp_path / "orders.json").write_text(json.dumps(
        [{"id": 1, "routing_id": 1, "priority": 5}]))
    (tmp_path / "routing.json").write_text(json.dumps(
        {"1": {"id": 1, "operations": [{"id": 1, "equipment_id": 101, "process_time": process_time}]}}))
    (tmp_path / "equipment.json").write_text(json.dumps(
        {"101": {"id": 101, "external": False, "oven": True}}))
    (tmp_path / "equipment_availability.json").write_text(json.dumps({"101": windows_101}))
    return str(tmp_path)


def test_infeasible_op_terminates_episode_with_penalty(tmp_path):
    # the op (60s) is longer than any window, so it can never be scheduled
    path = _write_input(
        tmp_path,
        [{"id": 101, "start_second": 0, "end_second": 50, "status": "AVAILABLE"}],
        process_time=60,
    )
    env = JSSPEnv(path)
    env.reset()
    _, reward, done, _, info = env.step(0)
    assert done
    assert info["infeasible_ops"] == 1
    assert reward == pytest.approx(-1.0)


def test_oven_reuses_earlier_gap(tmp_path):
    path = _write_input(
        tmp_path,
        [{"id": 101, "start_second": 0, "end_second": 100, "status": "AVAILABLE"}],
        process_time=30,
    )
    sim = Simulator(path)
    sim.equipment_bookings[101].append((40, 70))
    assert sim._find_oven_slot(101, 0, 30) == (0, 30)
    assert sim._find_oven_slot(101, 20, 30) == (70, 100)
    assert sim._find_oven_slot(101, 20, 31) is None
