import pytest

from emergent_money.basket_acceleration_report import compare_metric_traces


def trace(value=1, cycle=1, config=None):
    return dict(config=config or {'seed': 2009}, metrics=[dict(cycle=cycle, welfare=value)])


def test_metric_trace_parity_is_separate_from_agent_state_parity():
    result = compare_metric_traces(trace(), trace())
    assert result['common_metrics_exact']
    assert result['common_metric_fields'] == 2
    assert 'full per-agent-array' in result['caveat']


def test_trace_reports_amplified_path_changes_without_calling_them_errors():
    result = compare_metric_traces(trace(), trace(3))
    assert not result['common_metrics_exact']
    assert result['differences']['welfare']['max_absolute_difference'] == 2


@pytest.mark.parametrize('candidate', [trace(cycle=2), trace(config={'seed': 2011})])
def test_unmatched_traces_are_not_compared(candidate):
    with pytest.raises(ValueError, match='different|unmatched'):
        compare_metric_traces(trace(), candidate)


def test_empty_trace_does_not_claim_parity():
    with pytest.raises(ValueError, match='empty'):
        compare_metric_traces(dict(config={}, metrics=[]), dict(config={}, metrics=[]))
