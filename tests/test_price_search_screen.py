from statistics import median

import pytest

from scripts.price_search_screen import matched_panel


def panel(ratios):
    series = [dict(first="control" if i%2==0 else "candidate",control=r,candidate=1.,ratio=r)
              for i,r in enumerate(ratios)]
    return dict(cycle=250,state_sha256="check",cold_prices=False,
                equality=dict(equal=True,live=True,control_live=True,arrays=71,fields=78,counters=4),
                trials=series,medians=dict(control=median(ratios),candidate=1.,ratio=median(ratios)),
                wins=sum(r > 1 for r in ratios))


@pytest.mark.parametrize("times,promising,loss", [
    ([1.04,1.05,1.06,1.04],True,False),
    ([1.01]*4,False,False),
    ([1.10,.99,1.10,.99],False,False),
    ([.97,.94,.93,.95],False,True),
    ([1.01,1.02,1.03,1.01],False,False),
])
def test_promising_only_if_reproducible_in_both_orders(times,promising,loss):
    evidence = matched_panel(panel(times),len(times))
    assert (evidence["repeat"],evidence["slower"]) == (promising,loss)


@pytest.mark.parametrize("kind",["orders","parity","wrong","incomplete","median","wins","time"])
def test_invalid_times_or_different_state(kind):
    data = panel([1.06]*4)
    if kind=="orders":
        data["trials"][1]["first"]="control"
    elif kind=="parity":
        data["equality"]["equal"]=False
    elif kind=="wrong":
        data["trials"][0]["ratio"]=.75
    elif kind=="incomplete":
        data["trials"].pop()
    elif kind=="median":
        data["medians"]["ratio"]=1.
    elif kind=="wins":
        data["wins"]=0
    else:
        data["trials"][2]["candidate"]=float("nan")
    with pytest.raises(ValueError):
        matched_panel(data,4)
