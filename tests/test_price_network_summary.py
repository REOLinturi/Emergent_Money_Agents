import numpy as np
import pytest

from scripts.price_network_stats import factors
from scripts.price_network_summary import across, contrast, reversal, slope


def test_equal_weight_for_seed_pairs_not_reused_people():
    a = across({12: [2.,4.,6.],13: [-2.]})
    assert a == dict(pairs={"12":4.,"13":-2.},mean=1.,low=-2.,high=4.,positive=1)


@pytest.mark.parametrize("bad", [{1:[]}, {1:[None]}, {1:[np.inf]}, {}, {1:[[1.]]}])
def test_unidentified_does_not_become_a_zero_or_drop_a_group(bad):
    with pytest.raises(ValueError):
        across(bad)


def test_same_fixed_id_contrast_in_both_orders():
    assert reversal(9.,-5.) == dict(normal=9.,reverse=-5.,changing=7.,fixed=2.)
    assert reversal(-2.,-2.)["changing"] == 0.


def test_pair_contrasts_across_people_match_the_manipulated_dimension():
    a = np.arange(10,dtype=float)
    first = factors([a,-a,a,-a])
    second = factors([a,a,-a,-a])
    c = contrast({1:first,2:second})
    assert c["contact"]["spearman"]["pairs"] == pytest.approx({"1":-1.,"2":1.})
    assert c["shares"]["interaction"]["mean"] == pytest.approx(0.)
    assert c["contact_minus_talent"]["retained_top"]["pairs"] == {"1":-1.,"2":1.}
    second["shares"]["interaction"] = 1.
    with pytest.raises(ValueError):
        contrast({1:first,2:second})


def test_each_prediction_must_leave_whole_pair_out():
    groups = {1:["a","b"],2:["c"]}
    data = {n:dict(omitted=s,x=4.*s) for s,names in groups.items() for n in names}
    assert slope(groups,data,"x")["mean"] == 6.
    data["b"]["omitted"] = 2
    with pytest.raises(ValueError):
        slope(groups,data,"x")
    del data["b"]
    with pytest.raises(ValueError):
        slope(groups,data,"x")


@pytest.mark.parametrize("mismatch", [False, True])
def test_network_report_matches_reverse_turns_to_first_case(monkeypatch, mismatch):
    from scripts import analyze_price_network as study

    monkeypatch.setattr(study, "PAIRS", ((1, 2),))
    monkeypatch.setattr(study, "POLICIES", ("buffer-hold",))
    monkeypatch.setattr(study, "FUTURES", ())
    mirror_people = []
    individuals = np.arange(10, dtype=float)

    def inputs(case, root, mirror=False):
        assert mirror == (root == "mirrored")
        if mirror:
            mirror_people.append((case.talent, case.early))
        skill = individuals.copy()
        if mismatch and mirror:
            skill[[0, 1]] = skill[[1, 0]]
        values = {t: {k: -individuals if mirror else individuals + case.talent
                      for k in study.FIELDS} for _, t in study.WINDOWS}
        return {}, values, None if mirror else {}, skill

    monkeypatch.setattr(study, "enrich", inputs)
    if mismatch:
        with pytest.raises(AssertionError):
            study.run("normal", "mirrored")
    else:
        report = study.run("normal", "mirrored")
        assert mirror_people == [(1, 1)]
        assert len(report["trials"]) == 4 and len(report["mirror"]) == 1
        trial = next(iter(report["mirror"].values()))
        assert trial["versus_normal"]["500"]["living"]["spearman"] == pytest.approx(-1.)
