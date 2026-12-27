"""Private resources and observed bilateral trades, measured after settlement."""
import numpy as np


def account(cfg, state, initial, trades, *, reverse=False):
    """Value all changes at one set of prices; never revalue an opening stock as income."""
    if cfg.experimental_consumption_rule != "baseline" or not cfg.basic_round_elastic or cfg.legacy_extra_demand_round:
        raise ValueError("Requires actual, baseline-first consumption")
    stock = state.stock
    if initial.shape != stock.shape or initial.dtype != np.float64 or stock.dtype != np.float64:
        raise ValueError("Expected precise aligned inventories")
    base = state.base_need
    level = state.needs_level
    extra = state.market.previous_elastic_need
    wants = base + (level[:, None] - np.float32(1)).clip(min=0) * extra
    inactive = level < np.float32(cfg.small_needs_increase)
    wants[inactive] = base[inactive]
    consumed = wants.astype(float) - state.need
    produced = state.produced_this_period.astype(float)
    spoilage = state.spoilage.astype(float)
    p = state.market.average_price.astype(float)
    if (p.shape != (stock.shape[1],) or not np.isfinite(p).all() or (p <= 0).any()
            or np.min(consumed - base) < -1e-4 or np.min(stock) < 0):
        raise ValueError("Invalid prices, basic consumption or inventories")
    a, b, x, y = (trades[k].astype(np.int64) for k in ("actor", "peer", "x", "y"))
    n, m = stock.shape
    earlier = a[1:] > a[:-1] if reverse else a[1:] < a[:-1]
    if (np.any(a == b) or np.any(earlier) or np.any(x == y)
            or any(((t < 0) | (t >= limit)).any() for t, limit in ((a,n),(b,n),(x,m),(y,m)))):
        raise ValueError("Invalid serial transaction")
    flow = np.zeros_like(stock)
    for who, good, amount in ((a,x,trades["x_net"]),(a,y,-trades["y_gross"]),
                              (b,y,trades["y_net"]),(b,x,-trades["x_gross"])):
        flow += np.bincount(who*m + good, weights=amount, minlength=n*m).reshape(n,m)
    tce = sum(float((trades[k+"_gross"] - trades[k+"_net"]) @ p[g]) for k,g in (("x",x),("y",y)))
    income = consumed + (stock - initial)
    discrepancy = np.abs(income - (produced + flow - spoilage))
    # Consumption and reporting quantities are f32, including repeated purchases.
    allowance = 1e-5 + 2e-6 * (produced + spoilage) + 3e-6 * wants
    if not np.all(discrepancy <= allowance):
        i,j = np.unravel_index((discrepancy / allowance).argmax(), discrepancy.shape)
        raise ValueError(f"Unbalanced {i}/{j}: {discrepancy[i,j]} vs {allowance[i,j]}")
    if not np.isclose(-flow.sum(axis=0) @ p, tce, atol=1e-6, rtol=2e-10):
        raise ValueError("Exchange costs not matched to bilateral legs")
    base_size = base.sum(axis=1, dtype=float)
    results = dict(living=consumed.sum(axis=1) / base_size,
                   fixed=(consumed / base).min(axis=1),
                   target=wants.sum(axis=1, dtype=float) / base_size,
                   production=produced @ p, output=produced.sum(axis=1),
                   income=income @ p, equal_units=income.sum(axis=1),
                   assets=stock @ p, stock_units=stock.sum(axis=1),
                   spending=consumed @ p, net_transfers=flow @ p,
                   skill=state.efficiency.max(axis=1), retail=(state.role == 11).sum(axis=1),
                   volume=np.bincount(np.concatenate((a,b)), minlength=n))
    if not all(np.isfinite(v).all() for v in results.values()):
        raise ValueError("Nonfinite individual account")
    checks = dict(tce=tce, output=float(results["production"].sum()),
                  spoiled=float(spoilage.sum(axis=0) @ p),
                  income=float(results["income"].sum()), max_error=float(discrepancy.max()),
                  max_error_fraction=float((discrepancy / allowance).max()))
    return results, checks


def symmetric_edges(trades, n):
    """Sparse undirected pairs; one count per accepted barter, irrespective of initiator."""
    a = trades["actor"].astype(np.int64)
    b = trades["peer"].astype(np.int64)
    if (np.any(a == b) or np.any(a < 0) or np.any(b < 0) or np.any(a >= n) or np.any(b >= n)):
        raise ValueError("Invalid trading partner")
    pairs = np.minimum(a, b)*n + np.maximum(a, b)
    return np.unique(pairs, return_counts=True)
