from collections import Counter

import numpy as np
import pytest

from scripts import audit_basket_realism as audit
from scripts.audit_basket_roundtrip import tail_length


def test_roundtrip_requires_same_peer_and_accepted_reverse():
    a = [1, 0, 3, 0]
    b = [3, 0, 1, 0]
    assert tail_length([]) == 0
    assert tail_length([a, b, a, b]) == 4
    assert tail_length([a, [3, 1, 1, 0], a]) == 1
    assert tail_length([a, [3, 0, 1, 5]]) == 0


def test_read_sharing_is_safe_but_dependence_has_direction():
    turns = [({0, 3}, {0}), ({1, 3}, {1}), ({2, 3}, {2, 3}), ({3, 4}, {4})]
    stats = audit.schedule(turns, 4)
    assert stats['no_earlier_write_to_read'] == 3
    assert stats['independent_of_every_predecessor'] == 2
    assert stats['ordered_layers'] == 3
    assert audit.schedule(turns, 2)['ordered_layers'] == 3
    assert audit.disjoint_batches(turns)['groups'] == 4
    assert audit.disjoint_batches([({0}, {0}), ({1}, {1}), ({0}, {0})])['groups'] == 2


def test_quote_signature_excludes_stock_and_includes_both_transparencies():
    engine = audit.small_engine()
    s = engine.state
    s.friend_id[0, 0] = 1
    snap = lambda: audit.quote_inputs(s, engine.config, 0)
    initial = snap()
    s.stock[1, 0] += 1
    s.friend_id[1, 1] = 0
    s.transparency[1, 1] = engine.config.initial_transparency
    unchanged = Counter()
    audit.compare_quotes(initial, snap(), unchanged)
    assert unchanged['actors_unchanged'] == 1
    s.transparency[1, 1, 0] = .8
    changed = Counter()
    audit.compare_quotes(initial, snap(), changed)
    assert changed['changed_slots'] == changed['union_live_slots'] == 1
    s.transparency[1, 1] = engine.config.initial_transparency
    s.transparency[0, 0, 0] = .9
    audit.compare_quotes(initial, snap(), changed)
    assert changed['changed_slots'] == 2


def test_cap_counterfactual_compared_with_native_phase_zero():
    native = audit._load_native_search_module()
    if not hasattr(native, 'run_basket_agent_events'):
        pytest.skip('Native basket events unavailable')
    levels = []
    for sold in (0, 10):
        engine = audit.small_engine()
        s = engine.state
        audit.LegacyCycleRunner(engine)._reset_cycle_state()
        s.needs_level[0] = 2
        s.stock[0] = [6, 12]
        s.efficiency[0] = s.sales_price[0] = 1
        s.sold_last_period[0, 0] = 12
        s.recent_sales[0, 0] = 10
        s.sold_this_period[0, 0] = sold
        counts = Counter()
        predicted = audit.audit_cap(s, engine.config, 0, np.array([10, 0], np.float32), counts)
        audit.native_events(engine, [(0, 0)])
        assert predicted == s.needs_level[0]
        levels.append(predicted)
        if not sold:
            baseline = counts
    assert levels[0] < 2 < levels[1]
    assert baseline['nonnegative_reverses_cut_to_rise'] == 1
    assert baseline['plus_late_sales_raises_level'] == 1


def test_trade_example_separates_net_and_gross():
    native = audit._load_native_search_module()
    if not hasattr(native, 'run_phenomenon_session_stage'):
        pytest.skip('Native basket trace unavailable')
    event = audit.trade_example(False)
    q, ratio, incoming, outgoing = event['trace'][0][6:]
    assert q > 0
    assert event['stock_debits'][2][0] == pytest.approx(q/incoming)
    assert event['stock_debits'][0][1] == pytest.approx(q*ratio/outgoing)
    np.testing.assert_allclose(event['tce'], [q/incoming-q, q*ratio/outgoing-q*ratio], rtol=1e-6)
