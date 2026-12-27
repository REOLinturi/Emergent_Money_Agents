"""Aggregate-only output for a run with the optional money observer."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_npz
from scripts.acceptance_history import digest
from scripts.parallel_lab import money_flow as flow


def append(path, row):
    line = json.dumps(row, allow_nan=False, separators=(',', ':'))
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(line+'\n')


def window(data):
    """Hold only pre-window membership fixed. No hindsight reclassification."""
    dates = data['cycle']
    if not (1 <= len(dates) <= flow.WINDOW and np.all(np.diff(dates) == 1)):
        raise ValueError('Nonconsecutive money window')
    weights = data['opening_cost']
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError('Invalid opening valuation')
    totals = {k: data[k].sum(0) for k in ('pay', 'direct', 'active', 'change',
              'pay_value', 'prior_value', 'consumed', 'pay_people', 'pay_both', 'pay_distinct_peer',
              'pay_edges', 'direct_edges', 'active_edges', 'change_edges', 'pair_good',
              'same_two', 'other_two', 'same_three', 'other_three', 'same_centres', 'other_centres')}
    totals.update({k: data[k]*weights for k in flow.ROUTE})
    totals.update({k+'_private': data[k+'_private'] for k in ('issued','medium','distribution')})
    flow.check_fields(totals)
    masks = {'rare': flow.LOW}
    if 'lagged_consumption' in data:
        low = flow.smallest(data['lagged_consumption'])
        masks.update(small=low, new=low & ~flow.LOW, retained=low & flow.LOW)
    amounts = {k: float(a.sum()) for k, a in totals.items()}
    groups = {name: {k: flow.ratio(a[mask].sum(), amounts[k]) for k, a in totals.items()}
              for name, mask in masks.items()}
    return dict(start=int(dates[0]), through=int(dates[-1]), totals=amounts,
                groups=groups, coverage=flow.ratio(amounts['medium'], amounts['issued']),
                distribution_coverage=flow.ratio(amounts['distribution'], amounts['issued']),
                leaders={k: flow.leader(values) for k, values in totals.items()},
                low_before=np.flatnonzero(masks['small']).tolist() if 'small' in masks else None,
                products={k: a.tolist() for k,a in totals.items()})


class Journal:
    """A continuation reports only its own days; do not infer missing receipts."""

    def __init__(self, dev, root):
        self.book = flow.MoneyBook(dev)
        self.root = Path(root)
        self.folder = self.root/'money'
        self.folder.mkdir()
        self.daily = self.root/'money.jsonl'
        self.windows = self.root/'money_windows.jsonl'
        self.daily.touch(exist_ok=False)
        self.windows.touch(exist_ok=False)
        self.first = self.through = self.book.next
        self.count = 0
        self.load = 0.

    def record(self, e, record, stat, final):
        row = self.book.end(e, record, stat)
        append(self.daily, row)
        if len(self.book.days) == flow.WINDOW or final:
            panel = self.book.close_window()
            doc = window(panel)
            if doc['start'] != self.through or doc['through'] != e.cycle:
                raise ValueError('Gap in payment history')
            path = self.folder/f"{e.cycle:07d}.npz"
            if path.exists():
                raise FileExistsError(path)
            _atomic_write_npz(path, panel, compressed=False)
            fill = self.book.used/self.book.size
            self.load = max(self.load, fill)
            doc.update(sha256=digest(path), occupancy=fill)
            append(self.windows, doc)
            self.count += 1
            self.through = e.cycle+1
        return dict(cycle=e.cycle, payments=row['payments'], leader=row['pay_leader'],
                    rare=row['rare']['pay'], value_rare=row['rare']['pay_value'],
                    closed_through=self.through-1, peak_occupancy=self.load)

    def packet(self, last):
        if self.through != last+1 or self.book.days or self.book.next != self.through:
            raise ValueError('Incomplete money ledger')
        return dict(schema=flow.VERSION, observer=self.book.sha, start=self.first,
                    through=last, windows=self.count, span=flow.WINDOW, peak_occupancy=self.load,
                    scope='Local new days only. Opening time quotes for routes; payer asks for pay_value.',
                    files={p.name:digest(p) for p in (self.daily, self.windows)})
