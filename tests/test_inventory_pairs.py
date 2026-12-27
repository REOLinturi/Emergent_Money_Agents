from dataclasses import asdict
import json

import pytest

from scripts.analyze_inventory_pairs import DATES, LEVELS, SHARES, effects, validate_manifest
from scripts.analyze_trade_memory import summarize_arm
from scripts.run_inventory_pairs import (
    CHUNK, SEEDS, TARGET, paired_configs, research_config, standardization_configs,
)


def test_standardization_pairs_change_only_reputation_weight():
    arms = standardization_configs()
    assert len(arms) == 4 and TARGET == 500
    for seed in (2063, 2081):
        baseline = arms[f"{seed}_control"]
        assert baseline == research_config(seed)
        assert baseline.experimental_endogenous_standardization_strength == .50
        assert asdict(arms[f"{seed}_strength"]) == dict(
            asdict(baseline), experimental_endogenous_standardization_strength=.75)


def test_paired_design_changes_only_the_policy_and_seed():
    arms = paired_configs()
    assert len(set(SEEDS)) == 2 and 2009 not in SEEDS
    expected = arms[f"{SEEDS[0]}_v2"]
    assert expected.experimental_no_roundtrip and not expected.experimental_inventory_bid_limit
    assert not expected.experimental_trade_memory
    assert expected.experimental_stock_f64 and expected.tce_f64
    assert expected.population == 3000
    assert expected.active_acquaintances == expected.acquaintances == 100
    assert expected.supply_candidates == expected.demand_candidates == expected.goods == 30
    for seed in SEEDS:
        assert research_config(seed) == arms[f"{seed}_inventory_bid"]
        assert asdict(arms[f"{seed}_v2"]) == dict(asdict(expected), seed=seed)
        assert asdict(arms[f"{seed}_inventory_bid"]) == dict(
            asdict(expected), seed=seed, experimental_inventory_bid_limit=True,
            experimental_no_roundtrip=False)


def test_reject_cross_seed_or_incompatible_reference():
    configs = {k: asdict(c) for k, c in paired_configs().items()}
    manifest = dict(configs=configs, seeds=list(SEEDS), target=TARGET, chunk=CHUNK)
    bid = configs[f"{SEEDS[0]}_inventory_bid"]
    previous = dict(product_cycles=DATES, inventory_bid=dict(config=dict(bid, seed=2009)))
    validate_manifest(manifest, previous)
    with pytest.raises(ValueError, match="exploratory"):
        validate_manifest(manifest, dict(previous, product_cycles=DATES[1:]))
    bid["seed"] = SEEDS[1]
    with pytest.raises(ValueError, match="policies"):
        validate_manifest(manifest, previous)


def test_missing_or_duplicate_metrics_do_not_count_as_replicates(tmp_path):
    bad = [*range(1, 500), 499]
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(dict(cycle=i)) for i in bad))
    with pytest.raises(ValueError, match="Incomplete series"):
        summarize_arm(tmp_path, {}, DATES)


def test_paired_changes_use_relative_levels_but_percentage_point_shares():
    def arm(level, share):
        means = {k: level for k in LEVELS} | {k: share for k in SHARES}
        return dict(means={key: means for key in ("1-500", "41-60", "101-500", "401-500")},
                    worst_drawdown=dict(fall=share), later_drawdown=dict(fall=share),
                    late_products=dict(mean_merchants=[3, level]))
    result = effects(arm(10, .25), arm(12, .20))
    assert result["1-500"]["living_standard_mean_pct"] == pytest.approx(20)
    assert result["401-500"]["aspiration_shortfall_share_pp"] == pytest.approx(-5)
    assert result["worst_drawdown_pp"] == pytest.approx(-5)
    assert result["late_merchant_roles"] == 2
