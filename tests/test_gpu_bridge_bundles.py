"""Receipt-only controls for the same-lot bridge diagnostic."""
import numpy as np
import pytest

from scripts.gpu_bridge_bundles import bundle, chains, inspect, worth
from scripts.gpu_bridge_replay import G, quote


def market():
    # Fixed prices. Three times: buy Y=3 for Z=4.5, buy X=2 for Y=3.
    owner = np.zeros((9, G), np.float32)
    peer = np.zeros((8, G), np.float32)
    for p in (owner, peer):
        p[1:3] = 1
        p[3] = 10
    x, y, z = 1, 2, 3
    owner[1:3, x] = 4
    owner[1:3, y] = 2
    peer[3, [y, z]] = 11
    peer[4, [y, z]] = [20, 100]
    peer[5:7] = 1
    held = np.zeros(G, float)
    held[z] = 50
    bank = np.zeros(G, float)
    bank[[x, y]] = [20, 6]
    rows = np.tile([[12, 1, 28, y, 0, z, 0, 55, 3, 3, 1.5, 1, 1],
                    [12, 1, 28, x, 0, y, 0, 50, 2, 2, 1.5, 1, 1]], (3, 1)).astype(float)
    cfg = np.array([4, 2, 0, 1, 2, .5, 0])
    return rows, owner, peer, held, bank.copy(), bank, cfg


def test_chain_boundaries_are_not_inferred_from_just_the_fills():
    rows = market()[0]
    assert chains(rows) == [(0, 6)]
    assert chains(rows[:-1]) == []
    split = np.insert(rows, 2, rows[1], axis=0)
    split[2, 6] = 7
    assert chains(split) == []
    rows[3, 2] += 1
    assert chains(rows) == []


def test_bundle_uses_first_target_not_sum_of_goals():
    args = market()
    row = bundle(*args)
    assert row['x'] == 6 and row['y_loss'] == 0
    assert row['owner_net'] == 24-13.5 and row['peer_net'] == 13.5-6
    assert row['mid_max_x'] == 2 and not row['mid_fits']
    assert row['mid_delta'] is None and row['trial'] is None


def test_larger_midpoint_offer_is_not_a_gain_for_the_same_volume():
    args = market()
    args[0][1, 8] = 12.
    row = bundle(*args)
    assert row['mid_max_x'] == 12 and row['mid_fits']
    # Direct midpoint is 2.5 Z/X. The indirect terms actually cost 2.25.
    assert row['mid_delta'] == [-1.5, 1.5]
    assert row['trial'] is None  # With no losses or spared net resources.


def test_shared_improvement_requires_redistribution_of_the_avoided_loss():
    rows, own, peer, held, seen, bank, cfg = market()
    rows[1, 8] = 12.
    peer[5, 2] = .8
    rows[::2, 11] = peer[5, 2]
    # Hold the illustrative observed first-leg receipt fixed; this is a
    # valuation unit test, not a replay of the pricing kernel.
    row = bundle(rows, own, peer, held, seen, bank, cfg)
    assert row['y_loss'] == pytest.approx(2.25)
    assert row['owner_net'] == 10.5 and row['peer_net'] == pytest.approx(5.25)
    assert row['mid_delta'] == pytest.approx([-1.5, 3.75])
    assert row['trial']['relative_price'] == pytest.approx(12.375/15.)
    assert row['trial']['delta'] == pytest.approx([1.125, 1.125])


@pytest.mark.parametrize('which', [4, 5])
def test_local_quote_and_locked_balance_both_matter(which):
    args = market()
    args[0][1, 8] = 12.
    args[which][1] = 5.99
    assert not bundle(*args)['mid_fits']


def test_spread_and_float32_rounding_do_not_give_a_free_discount():
    args = market()
    args[0][1, 8] = 12.
    args[0][1, 9] = float(np.nextafter(np.float32(2), np.float32(0)))
    args[1][1, 3] = .5
    assert worth(args[1], 3, 10) == 5 and worth(args[1], 3, -10) == -10
    row = bundle(*args)
    assert row['x'] < 6 and row['rounding_x'] > 0
    assert row['x']+row['rounding_x'] == 6


def trace(interference):
    rows, own, peer, opening, _, bank, cfg = market()
    info = np.zeros(9*G+G*(1+8*G), np.float32)
    info[:9*G] = own.ravel()
    slots = info[9*G:].reshape(G, 1+8*G)
    slots[:, 0] = -1
    slots[0, 0] = 28
    slots[0, 1:] = peer.ravel()
    for r in rows:
        r[7] = quote(own, peer, int(r[3]), int(r[5]))
    image = np.zeros((G+1, G))
    image[0], image[1] = opening, bank
    closing = opening.copy()
    closing[[1, 3]] = [6, 36.5]
    after = image[1:].copy()
    after[0, [1, 3]] = [14, 13.5]
    extra = np.array([[14, 1, 28, 1, 5, 3, 0, 1, 2, 2, 1, 1, 1]], float)
    if interference:
        after[0, [1, 3]] += [-2., 2.]
    return dict(actor=12, stage=1, info=info, rows=rows, status=[6, 6, 0],
                opening=opening, closing=closing, image=image.ravel(), after=after,
                own_order=np.arange(0, 12, 2), cfg=cfg, external=extra[:int(interference)],
                external_order=np.array([5])[:int(interference)])


def test_locked_replay_excludes_third_party_changes_and_checks_closing_wallet():
    assert len(inspect(trace(False))['bundles']) == 1
    disturbed = trace(True)
    assert inspect(disturbed) == dict(interrupted=1, hit_limit=False, bundles=[])
    disturbed['after'][0, 3] += .2
    with pytest.raises(ValueError, match='Incomplete cross-session'):
        inspect(disturbed)
