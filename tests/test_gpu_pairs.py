"""Descriptive G60 comparisons: same host, same seed, one full run = one observation."""
import pytest

from scripts import gpu_exchange as g, gpu_pairs as p, gpu_money_report as report


def run(host, k, seed, value):
    return dict(machine=host, population=k*1000, seed=seed, native=host,
                stats={'medium': value}, series=f'{host}.{k}.{seed}')


def test_paired_median_is_not_pooled_days_or_difference_of_panel_medians():
    observations = []
    for seed, left, right in [(2161, .9, .8), (2162, .5, .2), (2163, .7, .3)]:
        observations.extend([run('tower', 100, seed, left), run('tower', 20, seed, right)])
    observations.extend([run('laptop', 20, 2164, .11), run('tower', 100, 2164, .15),
                         run('tower', 20, 2165, None), run('tower', 100, 2165, .1)])
    out = p.assemble(observations)
    primary = out['contrasts']['tower100_20']
    assert primary['matched'] == 4 and primary['missing'] == [2164]
    assert primary['summary']['medium'] == pytest.approx(dict(n=3, median=.3,
           minimum=.1, maximum=.4, up=3, down=0))
    assert primary['diff']['2165']['medium'] is None
    assert out['interaction2161'] is None
    assert out['contrasts']['crossover20']['matched'] == 0


def test_crossover_is_difference_of_differences():
    records = [run('tower', 20, 2161, .04), run('laptop', 20, 2161, .05),
               run('tower', 10, 2161, .07), run('laptop', 10, 2161, .04)]
    out = p.assemble(records)
    assert out['interaction2161']['medium'] == pytest.approx(-.04)
    assert out['contrasts']['laptop20_10']['summary']['medium']['median'] == pytest.approx(.01)
    assert out['contrasts']['crossover10']['planned'] == 1
    assert out['contrasts']['tower100_20']['matched'] == 0


def test_duplicate_cell_data_and_changed_binary():
    a, b = run('laptop', 10, 2161, .4), run('laptop', 20, 2161, .3)
    with pytest.raises(ValueError, match='cell'):
        p.assemble([a, dict(a, series='new')])
    with pytest.raises(ValueError, match='data'):
        p.assemble([a, dict(b, series=a['series'])])
    with pytest.raises(ValueError, match='binaries'):
        p.assemble([a, dict(b, native='new')])


def window(start, issued, rare, later):
    fields = {k: [0]*100 for k in g.PRODUCTS}
    fields['issued'][0] = fields['issued'][99] = issued/2
    fields['medium'][0], fields['medium'][99] = rare, later
    return dict(start=start, through=start+9, low=[*range(24), 99], products=fields)


def test_weighted_route_denominators_and_undefined_shares():
    stats = p.money_stats(report.collapse([window(101, 100, 0, 20), window(111, 900, 20, 60)]))
    assert stats['medium'] == pytest.approx(.1)
    assert stats['rare_medium'] == pytest.approx(.2)
    assert stats['new_medium'] == pytest.approx(.8)
    assert stats['new_contribution'] == pytest.approx(.08)
    assert stats['new_coverage'] == pytest.approx(.16)
    empty = p.money_stats(report.collapse([window(101, 100, 0, 0)]))
    assert empty['medium'] == empty['rare_contribution'] == 0
    assert empty['rare_medium'] is empty['turnover'] is None
    missing = p.money_stats(report.collapse([window(101, 0, 0, 0)]))
    assert missing['medium'] is None and missing['new_contribution'] is None


def test_require_known_observer_architecture_and_complete_calendar():
    doc = dict(status='complete', through=3000, target=3000, start=1,
               runtime=p.SOURCE, observer=g.OBSERVER, money=True, sm=89, data={'windows': []})
    for change in (dict(runtime='0'*64), dict(sm=120), dict(start=10), dict(money=False),
                   dict(observer=None), dict(status='paused'), dict()):
        with pytest.raises(ValueError):
            p.describe(dict(doc, **change), 'laptop')


def test_record_status_without_treating_it_as_result(tmp_path):
    key = 'laptop-020k-m2161'
    job = p.laptop_job(key)
    g.publish_local(g.job_path(tmp_path, key), job)
    progress = dict(schema=1, job=key, request=p.relay.digest(job), status='interrupted',
                    population=20000, seed=2161, start=1, through=500, target=3000,
                    money=True, predecessor=None, runtime=p.SOURCE, native='1'*64, sm=89,
                    model=g.MODEL, kernel=g.KERNEL, observer=g.OBSERVER,
                    saved=500, recent=1.2, ls=4., data=None)
    g.publish_local(tmp_path/'responses'/key/g.response_name(progress), progress)
    out = p.read_campaign(tmp_path)
    assert out['finished'] == 0 and out['planned'] == 26
    assert out['jobs'][key]['status'] == 'interrupted'
    assert out['jobs'][key]['through'] == 500
    assert out['contrasts']['laptop20_10']['matched'] == 0


def test_known_jobs_and_missing_results(tmp_path):
    assert len(p.LAPTOP) == 10
    for key in p.LAPTOP:
        job = p.laptop_job(key)
        assert job['machine'] == 'laptop'
        if key != p.CONTROL:
            assert job['target'] == 3000 and job['money'] and job['seed'] in p.SEEDS
    out = p.read_campaign(tmp_path)
    assert out['finished'] == 0
    assert out['contrasts']['crossover10']['missing'] == [2161]
    path = tmp_path / 'report.html'
    p.render(out, path)
    p.render(out, path)
    html = path.read_text(encoding='utf-8')
    assert '/*DATA*/' not in html and 'fetch(' not in html and '<script src' not in html
    with pytest.raises(ValueError):
        p.render(dict(out, other='changed'), path)
