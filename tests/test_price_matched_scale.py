from dataclasses import asdict

import pytest

from scripts.price_matched_scale import check_pair, audit_loss
from scripts.run_price_trials import configuration


def test_common_market_requires_the_same_full_network():
    cfg=asdict(configuration(2129,"buffer-hold"))
    small=dict(binary="a",config=cfg)
    big=dict(native="a",start=0,end=500,config=dict(cfg,population=10000))
    check_pair(small,big,2129,"buffer-hold")
    with pytest.raises(ValueError):
        check_pair(small,dict(big,native="other"),2129,"buffer-hold")
    big["config"]["active_acquaintances"]=24
    with pytest.raises(ValueError):
        check_pair(small,big,2129,"buffer-hold")


def test_tiny_negative_slack_is_not_a_bad_midpoint():
    # 2131 stocked-hold, 10 000 agents, event 19 733 in cycle 463.
    row=dict(actor=579,peer=1157, bid_x=1.,ask_y=.7017543911933899,
             bid_y=1.0499999523162842,ask_x=1.0526316165924072,
             tx=.8146882653236389,ty=.8635367155075073,
             x_net=7350.28076171875,y_net=9044.813110797617,rate=1.2305398125612044,
             gain_a=-1.2730371963698417e-05,gain_b=-1.644849544391036e-05,
             score32=5.960464477539063e-08,score64=-2.8149556019485544e-09)
    p=audit_loss(row)
    assert p["sign_change"] and p["lower_y_per_x"]>p["upper_y_per_x"]
    assert p["half_slack_error"]==0 and p["score32"]==p["ulp"]
    with pytest.raises(ValueError,match="midpoint"):
        audit_loss(dict(row,rate=1./row["rate"]))
    with pytest.raises(ValueError,match="surplus"):
        audit_loss(dict(row,gain_b=.1))
