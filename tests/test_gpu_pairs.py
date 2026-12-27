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


def test_repeat_ranges_include_unpaired_runs_but_do_not_create_pairs():
    rows = [run('laptop', 10, 2163, None), run('laptop', 10, 2162, .3),
            run('laptop', 10, 2161, .1), run('tower', 10, 2161, .25),
            run('laptop', 20, 2162, .9)]
    out = p.assemble(rows)
    a = out['repetitions']['laptop_10000']
    assert a['seeds'] == [2161, 2162, 2163]
    assert a['summary']['medium'] == pytest.approx(dict(n=2, minimum=.1, median=.2, maximum=.3))
    assert out['repetitions']['tower_10000']['summary']['medium']['median'] == .25
    pair = out['contrasts']['laptop20_10']['summary']['medium']
    assert pair['n'] == 1 and pair['median'] == pytest.approx(.6)
    rows[0]['native'] = 'another'
    with pytest.raises(ValueError, match='binaries within repeats'):
        p.assemble(rows)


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


def test_exclusion_rates_do_not_mix_routes_daily_payment_value_or_moving_groups():
    a = window(101, 100, 0, 0)
    b = window(111, 100, 0, 0)
    b['low'] = [*range(24), 98]
    for w in (a, b):
        for key in ('issued', 'outside', 'different_goods', 'medium', 'medium_net',
                    'distribution', 'pay_value', 'prior_value'):
            w['products'][key] = [0]*100
    for w, g_id, amounts in (
            (a, 99, [120, 110, 30, 12, 4, 8, 1, 0]),
            (b, 98, [80, 60, 25, 4, 2, 1, 9, 8]),
            (b, 99, [300, 240, 14, 1, 0, 13, 0, 0]),
            (a, 0, [500, 300, 100, 50, 25, 10, 2, 1])):
        for key, amount in zip(('issued', 'outside', 'different_goods', 'medium', 'medium_net',
                                'distribution', 'pay_value', 'prior_value'), amounts, strict=True):
            w['products'][key][g_id] = amount
    x = p.money_stats(report.collapse([a, b]))
    assert x['new_issued'] == .2
    assert x['new_outside_rate'] == .85 and x['new_different_rate'] == .275
    assert x['new_coverage'] == .08 and x['new_distribution_rate'] == .045
    assert x['new_net_rate'] == .03 and x['new_payment_floor'] == .8
    assert x['rest_coverage'] == pytest.approx(1/300)
    assert x['rest_payment_floor'] is None
    assert x['rare_payment_floor'] == x['g0_payment_floor'] == .5
    assert x['g0_coverage'] == x['rare_coverage'] == .1
    assert sum(x[k+'_issued'] for k in ('rare','new','rest')) == pytest.approx(1.)
    a['low'] = None
    known = p.money_stats(report.collapse([a, b]))
    assert known['new_issued'] == pytest.approx(80/380)
    assert known['new_payment_floor'] == pytest.approx(8/9)


def test_require_known_observer_architecture_and_complete_calendar():
    doc = dict(status='complete', through=3000, target=3000, start=1,
               runtime=p.SOURCE, observer=g.OBSERVER, money=True, sm=89, data={'windows': []})
    for change in (dict(runtime='0'*64), dict(sm=120), dict(start=10), dict(money=False),
                   dict(observer=None), dict(status='paused'), dict()):
        with pytest.raises(ValueError):
            p.describe(dict(doc, **change), 'laptop')


def network_sample():
    return dict(population=1000, start=1, through=102, data=dict(
        columns=['accepted_trade_count'], rows=[[0]]*100+[[30], [20]],
        clocks={'choices':[[0]*7]*100+[[10,20,996,4,50,4,9],[2,18,999,1,1,1,1]],
                'unilateral_trades':[0]*100+[10,2]},
        networks=[dict(day=102, population=1000, directed_arcs=100000,
                       one_way=20000, mutual_pairs=40000, top_one_pct_share=.02,
                       contact_hhi=.0012, max_incoming=212, no_incoming=0)]))


def test_directed_contact_stock_is_not_the_share_of_one_way_sales():
    sample = network_sample()
    view = p.network_stats(sample, 101, 102)
    assert view['last_directed'] == .20 and view['one_way'] == 12/50
    assert view['last_hubs'] == .02 and view['last_max_incoming'] == 212
    assert view['last_effective_fraction'] == pytest.approx(1/1.2)
    assert view['from_visitors'] == 5/2000 and view['random_contact'] == 1995/2000
    assert view['visitors'] == 10/2000
    assert view['positive_removed'] == 51/2000
    earlier = p.network_stats(sample, 101, 101)
    assert earlier['one_way'] == 10/30 and earlier['last_directed'] is None


@pytest.mark.parametrize('bad', ['partial', 'contacts', 'direction', 'duplicate', 'missing', 'limit'])
def test_network_warnings_are_not_replaced_with_plausible_values(bad):
    doc = network_sample()
    data = doc['data']
    if bad == 'contacts':
        data['clocks']['choices'][-1][2] = 1000
    if bad == 'direction':
        data['clocks']['unilateral_trades'][-1] += 1
    if bad == 'duplicate':
        data['networks'] *= 2
    if bad == 'missing':
        data['networks'][0]['directed_arcs'] -= 2
    if bad == 'limit':
        data['networks'][0]['max_incoming'] = 1000
    with pytest.raises(ValueError):
        p.network_stats(doc, 100 if bad == 'partial' else 101, 102)


def test_intermediate_shares_deduplicate_by_day():
    v = window(101, 100, 10, 30)
    v['products']['same_three'][:2] = [999, 1]
    v['products']['same_centres'][:2] = [1, 1]
    s = p.money_stats(report.collapse([v]))
    assert s['g0_same_three'] == .999 and s['g0_same_centres'] == .5
    assert s['new_other_centres'] is None
    assert s['g0_same_intensity'] == 999
    assert s['g0_other_intensity'] is None
    assert s['g0_combined_centres'] == .5 and s['g0_combined_three'] == .999


def test_bridge_share_weights_types_by_observed_count_not_mean_of_percentages():
    a = window(101, 100, 10, 30)
    b = window(111, 100, 10, 30)
    a['products']['same_three'][0] = 90
    a['products']['same_centres'][0] = 1
    b['products']['other_three'][99] = 10
    b['products']['other_centres'][99] = 5
    b['products']['pay_edges'][0] = 2
    b['products']['pay_edges'][99] = 6
    s = p.money_stats(report.collapse([a, b]))
    assert s['g0_combined_three'] == .9
    assert s['g0_combined_centres'] == pytest.approx(1/6)
    assert s['g0_pay_edges'] == .25
    assert s['new_other_intensity'] == 2 and s['new_same_intensity'] is None
    assert s['new_combined_three'] == .1 and s['new_combined_centres'] == pytest.approx(5/6)
    assert s['rare_medium'] == .25 and s['medium'] == .4


def test_cycle_check_does_not_infer_payment_from_tower_or_pending_crash():
    rows = [dict(through=t, index=x, gini=.3, fixed=2., median=v, trades=70., friction=.2)
            for t, x, v in [(110, .1, 25), (120, .25, 16), (130, .2, 28), (140, .3, 17)]]
    cycles = dict(events=[dict(peak=110, bottom=120, rebound=130),
                          dict(peak=130, bottom=140, rebound=None)])
    result = p.cycle_check(dict(mature=dict(blocks=rows, cycles=cycles)))
    assert result['confirmed'] == 1 and result['matched'] == 0
    assert result['decline']['index']['median'] == pytest.approx(.15)
    assert result['recovery']['index']['down'] == 1
    assert result['decline']['medium']['median'] is None
    assert result['decline']['pay']['n'] == 0


def test_cycle_check_aligns_dates_not_row_order_and_excludes_ties_and_missing():
    rows = [dict(through=t, index=x, gini=.3, fixed=2., median=25., trades=70., friction=.2)
            for t, x in [(110, .1), (120, .3), (130, .1), (140, .1), (150, .2), (160, .1)]]
    dates = [dict(peak=110, bottom=120, rebound=130), dict(peak=140, bottom=150, rebound=160)]
    mature = dict(blocks=rows, cycles=dict(events=dates))
    def money(event, share):
        return dict(event, pay=share, pay_value=share, pair_good=share,
                    medium=share, new=share, coverage=share)
    a = money(dates[0], [.2, .15, .15])
    b = money(dates[1], [.25, .3, None])
    result = p.cycle_check(dict(mature=mature, events=[b, a]))
    assert result['confirmed'] == result['matched'] == 2
    assert result['decline']['medium']['same'] == 1
    assert result['decline']['medium']['comparable'] == 2
    assert result['recovery']['pay']['median'] == 0
    assert result['recovery']['pay']['n'] == 1
    assert result['recovery']['pay']['comparable'] == 0
    single = p.cycle_check(dict(mature=mature, events=[b]))
    assert single['decline']['medium']['same'] == single['matched'] == 1
    with pytest.raises(ValueError, match='calendar'):
        p.cycle_check(dict(mature=mature, events=[b, b]))
    with pytest.raises(ValueError, match='calendar'):
        p.cycle_check(dict(mature=mature, events=[dict(a, bottom=111)]))


def test_cycle_rate_has_fixed_exposure_distinct_from_share_and_no_forward_fill():
    rows = [dict(through=t, index=.01, gini=.3, fixed=2., median=25., trades=70., friction=.2)
            for t in (110, 120, 130)]
    event = dict(peak=110, bottom=120, rebound=130)
    mature = dict(blocks=rows, cycles=dict(events=[event]))
    share = [.25, .2, .4]
    summary = dict(n=10000, mature=mature, events=[
        dict(event, pay=share, pay_value=share, pair_good=share,
             medium=share, new=share, coverage=share)])
    windows = []
    for start, r, other, edges in [(101, 100, 300, 75), (111, 200, 800, 70), (121, 200, 300, 70)]:
        w = window(start, 100, 10, 10)
        w['products']['pay'][24] = r
        w['products']['pay'][25] = other
        w['products']['pay_edges'][24] = edges
        windows.append(w)
    c = p.cycle_check(summary, windows[::-1])
    assert c['decline']['pay']['down'] == 1
    assert c['decline']['rare_pay']['median'] == 1
    assert c['decline']['rare_pay_edges']['median'] == pytest.approx(-.05)
    assert c['decline']['rest_pay']['median'] == 5
    assert c['recovery']['rare_pay']['median'] == 0
    assert c['recovery']['rare_pay']['comparable'] == 0
    assert p.cycle_check(summary, windows[1:])['decline']['rare_pay']['n'] == 0
    with pytest.raises(ValueError, match='Partial'):
        p.cycle_check(summary, [dict(windows[0], start=102), *windows[1:]])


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
    live = dict(progress, status='running')
    g.publish_local(tmp_path/'responses'/key/g.response_name(live), live)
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
