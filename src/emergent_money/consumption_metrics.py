"""Completed private consumption rounds, distinct from prospective purchasing power."""
import numpy as np


def actual_basket(state, backend, config):
    """The actual target in the completed Rust round and what was recorded as fulfilled."""
    if not (config.experimental_personal_prices and config.basic_round_elastic
            and not config.legacy_extra_demand_round):
        raise ValueError("Requires the single-round private basket path")
    base = np.asarray(backend.to_numpy(state.base_need), dtype=np.float32)
    weights = np.asarray(backend.to_numpy(state.market.previous_elastic_need), dtype=np.float32)
    level = np.asarray(backend.to_numpy(state.needs_level), dtype=np.float32)
    target = base + np.maximum(level[:, None] - np.float32(1), np.float32(0)) * weights
    low = level < np.float32(config.small_needs_increase)
    target[low] = base[low]
    unmet = backend.to_numpy(state.need)
    achieved = np.maximum(0., target.astype(np.float64) - unmet)
    return target, achieved


def dashboard_outcomes(engine):
    """Keep these extra observations out of the archived metrics journal and the agent's inputs."""
    c = engine.config
    if not (engine.cycle and c.experimental_personal_prices and c.basic_round_elastic
            and not c.legacy_extra_demand_round):
        return {}
    target, achieved = actual_basket(engine.state, engine.backend, c)
    planned = target.sum(axis=1, dtype=np.float64)
    base = engine.backend.to_numpy(engine.state.base_need)
    if np.any(planned <= 0.) or np.any(base <= 0.):
        return {}
    gap = 1. - achieved.sum(axis=1) / planned
    missed = gap > .01
    floor = np.min(achieved / base, axis=1)
    return {
        "outcome_cycle": int(engine.cycle),
        "missed_target_share": float(missed.mean()),
        "missed_target_depth": float(gap[missed].mean()) if missed.any() else None,
        "missed_basic_share": float((floor < .99).mean()),
        "retained_sub_lots": c.experimental_consumption_rule != "proportional",
    }
