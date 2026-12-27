"""Synthetic counterparty interleaving, independent of GPU discovery."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu_bridge_replay import G, offer, quote, replay
from scripts.gpu_long_turn import group_receipts


def scenario():
    # A buys Y=3 for Z=4.5, then buys X=2 for Y=3.
    x, y, z = 1, 2, 3
    info = np.zeros(9*G+G*(1+8*G), np.float32)
    own = info[:9*G].reshape(9, G)
    slots = info[9*G:].reshape(G, 1+8*G)
    slots[:, 0] = -1
    slots[0, 0] = 28
    peer = slots[0, 1:].reshape(8, G)
    own[1:3] = 1
    own[3] = 10
    own[1, x] = own[2, x] = 4
    own[1, y] = own[2, y] = 2
    peer[1:3] = peer[5:7] = 1
    peer[3] = 10
    peer[3, [y, z]] = 11
    peer[4, [y, z]] = [10, 100]
    image = np.zeros((G+1, G))
    image[0, z] = 20
    image[1, [x, y]] = [6, 3]
    b = image.copy()
    b[0, [x, z]] = [2, 15.5]
    b[1, [x, z]] = [4, 4.5]
    # Before A's first exchange the peer sells all X to a different
    # owner. X becomes available again before A's second exchange.
    external = np.array([[14, 1, 28, x, 2, 4, 0, 1, 6, 6, 1, 1, 1],
                         [15, 1, 28, 4, 2, x, 0, 1, 6, 6, 1, 1, 1]], float)
    rows = np.array([[12, 1, 28, y, 0, z, 0, 55, 3, 3, 1.5, 1, 1],
                     [12, 1, 28, x, 0, y, 0, 50, 2, 2, 1.5, 1, 1]], float)
    return dict(actor=12, stage=1, info=info, rows=rows, status=[2, 2, 0],
                opening=image[0].copy(), closing=b[0], image=image.ravel(),
                cfg=np.array([4, 2, 0, 1, 2, .5, 0]), after=b[1:],
                own_order=np.array([1, 3]), external_order=np.array([0, 2]), external=external)


def test_same_observations_can_hide_changed_partner_supply():
    d = scenario()
    got = replay(**d)["counts"]
    assert got["bridges"] == 1 and got["before_visible_covers_x"] == 1
    assert got["before_actual"] == got["before_both"] == 0
    assert got["after_both"] == got["after_both_preferred"] == 1
    assert got["after_both_preferred_blocked"] == 0
    d["external_order"][:] = [4, 5]
    d["external"][:, 8:10] = 4
    assert replay(**d)["counts"]["before_both"] == 1


@pytest.mark.parametrize("key, index, value", [
    ("external_order", 0, 1), ("external_order", 1, -3), ("own_order", 0, 9),
    ("external", (0, 6), 7), ("external", (0, 0), 12), ("external", (1, 2), 58),
    ("external", (0, 9), 7), ("after", (0, 4), 1.), ("image", 3, 80),
    ("rows", (0, 7), 51), ("rows", (0, 8), 1.5), ("cfg", 6, .33),
])
def test_bad_context_cannot_masquerade_as_a_settled_receipt(key, index, value):
    d = scenario()
    d[key][index] = value
    with pytest.raises(ValueError):
        replay(**d)


def test_settlement_gate_buffer_size_and_doubled_rank():
    d = scenario()
    own = d["info"][:9*G].reshape(9, G)
    partner = d["info"][9*G+1:9*G+1+8*G].reshape(8, G)
    owner, bank = d["opening"], d["image"][G:2*G]
    assert quote(own, partner, 1, 3) == 75
    own[3, 1] = 12
    assert quote(own, partner, 1, 3) == 37.5
    cfg = d["cfg"]
    assert offer(own, partner, owner, bank, 1, 3, 4, cfg) == (0, 4.)
    cfg[6] = 1/3
    assert offer(own, partner, owner, bank, 1, 3, .71, cfg)[0] == 5
    bank[3] = 99
    assert offer(own, partner, owner, bank, 1, 3, 4, cfg)[0] == 7
    bank[3] = 98.9
    assert offer(own, partner, owner, bank, 1, 3, 4, cfg)[0] == 3
    partner[3, 3] = 10
    partner[0, 3] = 100
    assert offer(own, partner, owner, bank, 1, 3, 4, cfg)[0] == 4


def test_book_receipts_are_in_ticket_order():
    class FakeGPU(np.ndarray):
        def get(self):
            return np.asarray(self)

    tickets = np.array([[90, 92, 0], [91, 0, 0]]).view(FakeGPU)
    book = SimpleNamespace(tickets=tickets, trace=tickets[..., None])
    lengths = np.array([2, 1])
    assert group_receipts(np, book, lengths).ravel().tolist() == [90, 91, 92]
    for wrong in (90, 93):
        tickets[0, 1] = wrong
        with pytest.raises(ValueError, match="ticket"):
            group_receipts(np, book, lengths)
