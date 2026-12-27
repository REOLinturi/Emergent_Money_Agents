from emergent_money.agent_wave_report import drawdown_diagnostic, summarize_benchmark


def test_growth_alone_is_not_a_drawdown_or_recovery():
    result = drawdown_diagnostic([{'x': value} for value in range(1, 101)], 'x', skip=0)
    assert result == {'max_drawdown': 0.0, 'recoveries_20_percent': 0}


def test_drawdown_diagnostic_detects_sustained_drop_and_recovery():
    values = [100] * 20 + [50] * 20 + [90] * 20
    result = drawdown_diagnostic([{'x': value} for value in values], 'x', skip=0)
    assert result['max_drawdown'] == 0.5
    assert result['recoveries_20_percent'] == 1


def test_short_probe_does_not_claim_business_cycle_evidence():
    assert drawdown_diagnostic([{'x': 1}], 'x')['max_drawdown'] is None


def test_benchmark_missing_counter_check_is_not_reported_as_exact():
    data = dict(args={'repeats': 3}, start_cycle=50, population=12, goods=6, acquaintances=4,
        native_sha256='test', warmup='excluded', trials=[dict(mode='ordered-scores',
            comparison_oracle='sequential', stats={'cycle_seconds': 1}, accepted_trades=4,
            state_comparison={'mismatches': []}, health=dict(nonfinite_fields=[], minimum_stock=0,
                minimum_need=0, retailer_negative_margin_count=0))])
    record = summarize_benchmark(data, 'test.json', 'test')['modes'][0]
    assert record['arrays_exact'] and record['counters_exact'] is None
    assert record['completed_repetitions'] == 1 and record['expected_repetitions'] == 3
    data['trials'][0]['counter_mismatches'] = ['_cycle_need_total']
    assert not summarize_benchmark(data, 'test.json', 'test')['modes'][0]['counters_exact']


def test_score_repair_statistics_are_archived_only_when_recorded():
    data = dict(args={'repeats': 1}, start_cycle=50, population=12, goods=6, acquaintances=4,
        native_sha256='test', warmup='excluded', rayon_threads='8', trials=[dict(mode='ordered-scores',
            comparison_oracle='sequential', stats={'cycle_seconds': 1, 'score_plans_repaired': 3,
                'score_friend_tiles_repaired': 4, 'target_cache_hits': 12,
                'target_cache_misses': 2, 'search_options': {'target_cache': True}},
            accepted_trades=4,
            state_comparison={'mismatches': []}, counter_mismatches=[],
            health=dict(nonfinite_fields=[], minimum_stock=0, minimum_need=0,
                retailer_negative_margin_count=0))])
    result = summarize_benchmark(data, 'test.json', 'test')
    assert result['rayon_threads'] == '8'
    assert result['modes'][0]['score_plans_repaired_median'] == 3
    assert result['modes'][0]['score_friend_tiles_repaired_median'] == 4
    assert result['modes'][0]['target_cache_hits_median'] == 12
    assert result['modes'][0]['target_cache_misses_median'] == 2
    assert result['modes'][0]['search_options'] == {'target_cache': True}
    assert 'score_cache_peak_agents_median' not in result['modes'][0]
