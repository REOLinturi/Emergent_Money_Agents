"""Independent checks for the fixed, two-trader diagnostic design."""

import numpy as np
import pytest

from scripts.gpu_dyad_probe import (
    CASES, G, LIMITS, WALLETS, X, Y, Z, compare, packet, summarize, verify_peers,
)


def score(info, x, y, slot=0):
    own = info[:9*G].reshape(9, G).astype(float)
    peer = info[9*G:].reshape(G, 1+8*G)[slot, 1:].reshape(8, G).astype(float)
    margin = peer[1, y] * peer[5, x] / peer[2, x] - own[2, y] / (own[1, x] * peer[6, y])
    return margin * own[3, y] * peer[3, x]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("wallet", WALLETS)
def test_capacity_is_the_only_treatment_in_each_series(case, wallet):
    a, bank = packet(case, LIMITS[0], wallet)
    assert a.dtype == np.float32 and bank.dtype == np.float64
    for limit in LIMITS[1:]:
        b, opening = packet(case, limit, wallet)
        np.testing.assert_array_equal(bank, opening)
        assert np.flatnonzero(a != b).tolist() == [9*G + 1 + 4*G + Y]
    assert np.all(a[:9*G].reshape(9, G)[1] <= a[:9*G].reshape(9, G)[2])
    if case == "rank":
        assert score(a, Y, Z) > score(a, X, Y) > score(a, X, Z) > 0
    else:
        assert score(a, Y, Z) > score(a, X, Z) > score(a, X, Y) > 0


def test_a_single_unit_opens_an_offer_that_cannot_settle():
    a, full = packet("full", 100, "stocked")
    b, thin = packet("thin", 100, "stocked")
    np.testing.assert_array_equal(a, b)
    assert np.argwhere(full != thin).tolist() == [[2, Z]]
    assert score(a, X, Z, 1) > score(a, Y, Z)
    assert full[2, Z] == thin[2, Z] + 1 == 11
    peer = a[9*G:].reshape(G, 1+8*G)[1, 1:].reshape(8, G).astype(float)
    rate = (1/peer[1, Z] + 1/float(a[2*G+Z])) / 2
    assert (peer[4, Z]-thin[2, Z])/rate < .5


def test_replay_checks_both_legs_and_does_not_debit_rejected_offers():
    info, bank = packet("pair", 760, "stocked")
    # Replace the price terms for a simple 2-for-6 case.
    info[G+X] = 4
    info[2*G+Z] = 1
    peer = info[9*G:].reshape(G, 1+8*G)[0, 1:].reshape(8, G)
    peer[2, X] = 2
    peer[1, Z] = peer[5, X] = peer[6, Z] = 1
    trace = np.array([[0, 1, 1, X, 0, Z, code, 1, 2, 2, 3, 1, 1] for code in (3, 0)], float)
    closing = bank.copy()
    closing[0, [X, Z]] += [2, -6]
    closing[1, [X, Z]] += [-2, 6]
    summary = summarize((2, 1, 0), trace, closing, info, bank)
    assert summary["direct_count"] == 1 and summary["direct_x"] == 2
    assert summary["acquired_x"] == 2 and summary["spent_z"] == 6
    closing[1, Z] = np.nextafter(closing[1, Z], 0.)
    with pytest.raises(ValueError, match="Counterparty balance"):
        verify_peers(trace, bank, closing)
    bank[1, X] = 1
    with pytest.raises(ValueError, match="overdrawn"):
        verify_peers(trace, bank, closing)


@pytest.mark.parametrize("field", range(4))
def test_comparison_includes_count_trace_balances_and_evidence(field):
    base = [(4, 3, 0), np.arange(2), np.arange(3), np.arange(4)]
    compare(base, base)
    delta = base.copy()
    delta[field] = (5, 3, 0) if not field else base[field]+1
    with pytest.raises(ValueError, match="disagree"):
        compare(base, delta)


def test_no_arbitrary_inputs_to_calibrated_diagnostic():
    with pytest.raises(ValueError):
        packet("rank", 110, "stocked")
