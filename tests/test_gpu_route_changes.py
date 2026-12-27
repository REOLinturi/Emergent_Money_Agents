import numpy as np
import pytest

from scripts import gpu_route_changes as changes


def test_volume_and_denominator_identity_including_zero():
    a, b, d, e = np.array([[0, 3, 5, 5], [2, 3, 5, 3], [4, 8, 10, 8], [4, 4, 20, 4]], float)
    diff, amount, base = changes.decomposition(a, b, d, e)
    np.testing.assert_allclose(diff, [.5, .375, -.25, .125])
    np.testing.assert_allclose(amount, [.5, 0, 0, -.375])
    np.testing.assert_allclose(base, [0, .375, -.25, .5])
    reverse = changes.decomposition(b, a, e, d)
    np.testing.assert_allclose(np.array(reverse), -np.array([diff, amount, base]))
    with pytest.raises(ValueError):
        changes.decomposition(a, b, d, e*0)


def test_same_product_intervals_and_no_boundary_leakage():
    membership = np.zeros((50, 3), bool)
    membership[14:24, :] = True
    medium = np.ones_like(membership, dtype=float)
    issued = np.full_like(medium, 10.)
    medium[12, 0] = 4
    issued[12, 1] = 5
    issued[12, 2] = 0
    fields = dict(medium=medium, issued=issued, pay_edges=medium.copy())
    got = changes.describe(membership, fields, True)
    assert got['candidates'] == 3 and got['n'] == 2 and got['excluded'] == 1
    assert got['up_with_quantity'] == got['up_without_quantity'] == 1
    assert got['directions']['pay_edges'] == dict(up=1, down=0, flat=1)
    assert got['changes']['delta'] == pytest.approx(.2)
    assert got['matched_goods'] == 2
    for v in fields.values():
        v[13:15] *= 7
    again = changes.describe(membership, fields, True)
    for k in ('n', 'directions', 'up_with_quantity', 'changes'):
        assert again[k] == got[k]


def test_short_lived_transition_and_empty_control():
    mask = np.zeros((30, 2), bool)
    mask[9, 0] = True
    mask[9::2, 1] = True
    data = dict(medium=np.ones(mask.shape), issued=np.full(mask.shape, 2.))
    assert changes.describe(mask, data, True)['n'] == 0
    assert changes.describe(mask, data, False)['n'] == 0
    assert changes.describe(mask, data, True, 1)['n'] > 0
    only = np.zeros((11, 1), bool)
    only[5:] = True
    result = changes.describe(only, dict(medium=only.astype(float), issued=np.ones(only.shape)), True)
    assert result['n'] == 1 and not result['matched_goods'] and result['matched_mean'] is None
