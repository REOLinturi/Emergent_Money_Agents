"""Descriptive comparison only for the two tower proposal-budget trials.

Reads the local, independently checked exchange checkout; no Git or job actions.
"""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

from scripts import gpu_exchange as g, gpu_money_report as report, gpu_pairs as pairs, gpu_relay as relay


SMALL = 'tower-050k-p2161'
LARGE = 'tower-100k-p2161'
OLD = {SMALL: 'tower-050k-m2161', LARGE: 'tower-100k-m2161'}


def ending_history(replies):
    """Check accumulated counters, not differences between adjacent filenames."""
    history = []
    previous = None
    for doc in sorted(replies, key=lambda x: x['through']):
        e = doc['endings']
        at = doc['through']
        if at == 0:
            g.need(not any(e[k] for k in g.ENDINGS if k != 'proposal_limit'),
                   'Budget activity before day one')
            continue
        if previous is not None:
            past = previous['through']
            g.need(at >= past and all(e[k] >= previous[k] for k in g.ENDINGS),
                   'Regressing budget counts')
            if at == past:
                g.need(all(e[k] == previous[k] for k in g.ENDINGS), 'Conflicting snapshot')
                continue
        else:
            past = 0
        delta = {k: e[k]-(previous[k] if previous else 0)
                 for k in ('capped_inventory', 'capped_consumption', 'natural_at_limit')}
        turns = doc['population']*(at-past)
        g.need(max(delta['capped_inventory'], delta['capped_consumption']) <= turns
               and sum(delta.values()) <= 2*turns, 'Too many endings in interval')
        history.append(dict(start=past+1, through=at, **delta))
        previous = dict(through=at, **e)
    return history


def time_stats(doc):
    clock = doc['data']['clocks']
    seconds = sum(clock['seconds'])
    active = sum(t-s for t, s in zip(clock['seconds'][100:], clock['saved_seconds'][100:], strict=True))
    n = doc['population']
    return dict(seconds=seconds, saved=sum(clock['saved_seconds']), per_day=seconds/3000,
                per_full_day_excluding_saves=active/2900, persons_per_second=n*3000/seconds)


def budget_stats(n, counters):
    # Each buyer can have one consumption and one inventory turn per day.
    # An unvisited stage still contributes a potential turn to this denominator.
    turns = n*3000
    return dict(**counters, opportunities_per_stage=turns,
                consumption_ppm=1e6*counters['capped_consumption']/turns,
                inventory_ppm=1e6*counters['capped_inventory']/turns)


def read_result(doc):
    key = doc['job']
    g.need(key in OLD and doc['status'] == 'complete', 'Not a complete revised trial')
    g.validate_response(g.proposal_job(key), doc)
    data = doc['data']
    # tower.run takes one additional contact census when the address book fills.
    # It is neither a checkpoint nor part of the mature payment interval.
    g.need([net['day'] for net in data['networks']] == [100, *range(500, 3001, 500)],
           'Need day 100 and six checkpoint graphs')
    n = doc['population']
    first = data['networks'][0]
    g.need(first['directed_arcs'] == n*100 and 100 <= first['max_incoming'] < n and
           first['no_incoming'] < n and 1.-1.e-10 <= first['contact_hhi']*n <= n and
           first['top_one_pct_share'] <= 1, 'Invalid day 100 graph')
    col = data['columns'].index('accepted_trade_count')
    g.need(all(row[col] == int(row[col]) for row in data['rows']),
           'Fractional accepted trade count')
    result, windows = report.read_reply(doc)
    mature = result['mature']
    cycles = mature['cycles']
    def stats(item, end):
        start = item['mean']['start']
        g.need(item['money']['start'] == start and item['money']['through'] == end
               and item['money']['windows']*10 == end-start+1, 'Wrong payment interval')
        numbers = {k: item['mean'][k] for k in pairs.MEASURES}
        numbers.update(pairs.money_stats(item['money']))
        numbers.update(pairs.network_stats(doc, start, end))
        return numbers

    periods = {k: stats(half, int(k)) for k, half in result['halves'].items()}
    pooled = stats(dict(mean=mature['mean'], money=result['money']), 3000)
    return dict(job=key, seed=doc['seed'], population=n, source=doc['runtime'],
                native=doc['native'], kernel=doc['kernel'], observer=doc['observer'], sm=doc['sm'],
                series=relay.digest(data), time=time_stats(doc), initial_network=first,
                budget=budget_stats(n, doc['endings']), sales=result['count'],
                stats=pooled, periods=periods, cycles=cycles,
                cycle_check=pairs.cycle_check(result, windows),
                leaders=result['money']['leaders'].get('medium', {}).get('top', []))


def contrast(reports):
    if SMALL not in reports or LARGE not in reports:
        return None
    a, b = reports[SMALL], reports[LARGE]
    g.need(a['job'] == SMALL and b['job'] == LARGE and
           a['population'] == 50000 and b['population'] == 100000 and
           a['series'] != b['series'] and all(a[k] == b[k] for k in
                ('seed', 'source', 'kernel', 'native', 'observer', 'sm')), 'Incomparable trials')
    factor = b['time']['seconds']/a['time']['seconds']
    return dict(seconds_ratio=factor, throughput_ratio=2/factor,
                full_day_ratio=b['time']['per_full_day_excluding_saves'] /
                               a['time']['per_full_day_excluding_saves'],
                differences={k: b['stats'][k]-v if b['stats'][k] is not None and v is not None else None
                             for k, v in a['stats'].items()})


def read_pair(base):
    jobs, reports = {}, {}
    for key, old in OLD.items():
        if not g.job_path(base, key).is_file():
            jobs[key] = dict(state='not-requested')
            continue
        _, previous, prior_reports = relay.thread(base, old)
        g.need(previous and previous[-1]['event'] == 'skipped' and
               previous[-1]['reason'] == 'interrupted' and
               any(item['event'] == 'reserved' for item in previous) and prior_reports and
               relay.latest_observation(prior_reports)['status'] == 'interrupted' and
               not any(item['data'] for item in prior_reports), 'Missing original interruption')
        job, signals, replies = relay.thread(base, key)
        g.need(signals and signals[0]['event'] == 'requested', 'No separate tower request')
        state = signals[-1]['event']
        jobs[key] = entry = dict(state=state, previous=old, reason=signals[-1]['reason'],
                                 interrupted_at=relay.latest_observation(prior_reports)['through'],
                                 intervals=ending_history(replies))
        if replies:
            latest = relay.latest_observation(replies)
            entry['last'] = {k: latest[k] for k in ('through', 'saved', 'status', 'endings')}
        if state not in ('sent', 'received'):
            continue
        g.need(len([r for r in replies if r['data']]) == 1 and
               all(r['status'] in ('running', 'complete') for r in replies) and
               relay.result_digest(replies) == signals[-1]['result'], 'Need one sealed full result')
        doc, = g.chain(replies)
        g.need(doc['job'] == job['id'], 'Wrong trial')
        reports[key] = read_result(doc)
    g.need(LARGE not in reports or SMALL in reports, 'Missing earlier trial')
    return dict(schema=1, cohort='separate-proposal-budget', start=101, through=3000,
                jobs=jobs, reports=reports, comparison=contrast(reports))


def render(result):
    def number(x, places=2):
        return 'ei tietoa' if x is None else f'{x:,.{places}f}'.replace(',', ' ').replace('.', ',')

    def percent(x):
        return 'ei tietoa' if x is None else number(100*x, 4)+' %'

    def field(n):
        return number(n, 0)

    keys = [SMALL, LARGE]
    runs = [result['reports'].get(k) for k in keys]
    out = ['''<!doctype html><html lang="fi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ostovuorot | Tornin erilliskokeet</title>
<style>
:root{color:#182f2c;background:#f5f2e9;font:17px/1.48 "Segoe UI",sans-serif}
body{max-width:60rem;margin:auto;padding:3vw}
h1,h2{font-family:Georgia,serif;line-height:1.15}h1{font-size:clamp(2rem,4vw,3rem)}
h2{margin-top:2rem;color:#134e49}p{max-width:48rem}
div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.51rem;text-align:right;border-bottom:1px solid #ccd4c9}
th:first-child{text-align:left}th[scope=row]{font-weight:500;min-width:9rem}
td{min-width:7rem}thead{background:#154c48;color:white}
tr:nth-child(even){background:#ffffff60}small{color:#7e4215;font-weight:bold}
code{font-size:.85em}strong{color:#103934}
</style><main><small>TORNI / ERILLINEN KOEPARI / SIEMEN 2161</small>
<h1>Kuinka pitkälle ostovuoro riittää?</h1>
<p>100 tuotetta, 100 suunnattua tuttavapaikkaa, enintään 512 aloittajaa ryhmässä.
Vuoro saa tehdä 10 000 varsinaista ehdotusta vaihetta kohti.
Vanhentuneen tiedon tarkistus lasketaan erikseen.
Aiemmat keskeytykset on jätetty näkyviin. Niitä ei jatkettu osana näitä mittauksia.</p>''']
    jobs = [result['jobs'][k] for k in keys]
    states = {'not-requested': 'ei vielä tilattu', 'requested': 'tilattu',
              'seen': 'tilaus huomattu', 'reserved': 'varattu', 'sent': 'toimitettu',
              'received': 'vastaanotettu', 'skipped': 'ei valmis'}
    for key, entry in zip(keys, jobs, strict=True):
        last = entry.get('last', {})
        info = last.get('through')
        state = escape(states.get(entry['state'], entry['state']))
        out.append(f'<p><code>{escape(key)}</code> · {state} · tarkistettu päivä {field(info)} / 3 000'
                   f' · aiemman katkoksen viimeinen valmis päivä {field(entry.get("interrupted_at"))}</p>')
        if not entry.get('intervals'):
            continue
        out.append('<details><summary>Rajalle yltäneet vuorot tilanneviestien välillä</summary>'
                   '<div><table><thead><tr><th>Päivät</th><th>Kulutusraja</th>'
                   '<th>Varastoraja</th><th>Luonnollinen loppu rajalla</th></tr></thead><tbody>')
        for item in entry['intervals']:
            out.append(f'<tr><th scope="row">{field(item["start"])}–{field(item["through"])}</th>'
                       f'<td>{field(item["capped_consumption"])}</td>'
                       f'<td>{field(item["capped_inventory"])}</td>'
                       f'<td>{field(item["natural_at_limit"])}</td></tr>')
        out.append('</tbody></table></div><p>Välin sisäistä päivää ei tunneta. '
                   'Viimeinen tallennettu päivä: '+field(last.get('saved'))+'.</p></details>')

    def table(title, rows):
        out.append(f'<h2>{escape(title)}</h2><div><table><thead><tr><th>Mittari</th>'
                   '<th>50 000</th><th>100 000</th></tr></thead><tbody>')
        for label, fn, fmt in rows:
            values = [fmt(fn(r)) if r else 'ei vielä tulosta' for r in runs]
            out.append('<tr><th scope="row">'+escape(label)+'</th>'+
                       ''.join('<td>'+escape(x)+'</td>' for x in values)+'</tr>')
        out.append('</tbody></table></div>')

    table('Aika ja yritysraja, päivät 1–3 000', [
        ('Kirjattu tuntimäärä tallennuksineen', lambda r: r['time']['seconds']/3600, number),
        ('Sekuntia / päivä', lambda r: r['time']['per_day'], number),
        ('Sekuntia / päivä 101–3 000, ilman tallennusta',
         lambda r: r['time']['per_full_day_excluding_saves'], number),
        ('Toteutuneet vaihtokaupat', lambda r: r['sales'], field),
        ('Eniten tarkistuksia yhdellä vuorolla', lambda r: r['budget']['peak_checks'], field),
        ('Eniten varsinaisia ehdotuksia', lambda r: r['budget']['peak_proposals'], field),
        ('Raja lopetti kulutusvaiheen', lambda r: r['budget']['capped_consumption'], field),
        ('Raja lopetti varastovaiheen', lambda r: r['budget']['capped_inventory'], field),
        ('Varastorajoja / miljoona henkilöpäivää', lambda r: r['budget']['inventory_ppm'], number),
        ('Ehdokkaat loppuivat rajalla itsestään', lambda r: r['budget']['natural_at_limit'], field)])
    out.append('<p>Rajan hetkellä jäljellä oleva ehdokas ei välttämättä olisi johtanut kauppaan. '
               'Tarkistusten ja ehdotusten enimmäismäärät voivat olla eri vuoroilta.</p>')
    comparison = result['comparison']
    if comparison:
        out.append('<p><strong>Kaksinkertainen väestö:</strong> kirjattu aika '
                   +number(comparison['seconds_ratio'], 3)+'-kertainen, henkilöitä sekunnissa '
                   +number(comparison['throughput_ratio'], 3)+'-kertaisesti. '
                   'Yksi siemen, ei toistoerojen arviota.</p>')
    table('Talous, päivät 101–3 000', [
        ('Elintason keskiarvo', lambda r: r['stats'][report.MEAN], number),
        ('Elintason mediaani', lambda r: r['stats'][report.MED], number),
        ('Kiinteän korin mediaani', lambda r: r['stats'][report.FIXED], number),
        ('Elintason Gini', lambda r: r['stats'][report.GINI], lambda x: number(x, 4)),
        ('Varastojen arvon Gini', lambda r: r['stats']['stock_value_gini'], lambda x: number(x, 4)),
        ('Alle tavoitetason', lambda r: r['stats']['aspiration_shortfall_share'], percent),
        ('Oman päätuotteen osuus tuotantomäärästä', lambda r: r['stats']['top_specialty'], percent),
        ('Suurimman valmistajan osuus tuotetta kohti', lambda r: r['stats']['mean_leader_share'], percent),
        ('Aikakitka / tuotannon aika-arvo', lambda r: r['stats']['tce'], percent),
        ('Pilaantuminen / tuotannon aika-arvo', lambda r: r['stats']['spoil'], percent),
        ('Kauppoja henkilöä ja päivää kohden', lambda r: r['stats']['per_capita_trades'], number),
        ('Kaupoista yksisuuntaisen suhteen kautta', lambda r: r['stats']['one_way'], percent),
        ('Yksisuuntaisia tuttavuuksia päivänä 3 000', lambda r: r['stats']['last_directed'], percent),
        ('Lasku ja palautuminen', lambda r: r['cycles']['confirmed'], field),
        ('Pudotuksen mediaani', lambda r: r['cycles']['median_fall'], percent)])
    out.append('<p>Suhdannekriteeri on kymmenen päivän mediaanielintason keskiarvon '
               'vähintään 20 % lasku huipusta ja vähintään 25 % palautuminen pohjasta. '
               'Tämä ei osoita jaksollisuutta. Ginit eivät mittaa rahatuloa.</p>')
    table('Maksureitit, päivät 101–3 000', [
        ('Tunnistettu alaraja / kaikki luovutukset', lambda r: r['stats']['medium'], percent),
        ('Nettoreitit / kaikki luovutukset', lambda r: r['stats']['net'], percent),
        ('Jakelu / kaikki luovutukset', lambda r: r['stats']['distribution'], percent),
        ('g0–24 / välittömien ostojen maksukerrat', lambda r: r['stats']['rare_pay'], percent),
        ('g0–24 / maksujen yksityinen arvo', lambda r: r['stats']['rare_pay_value'], percent),
        ('g0–24 / tunnistetut reitit', lambda r: r['stats']['rare_medium'], percent),
        ('g0–24:n reitit / kaikki luovutukset', lambda r: r['stats']['rare_contribution'], percent),
        ('Muut nyt vähän kulutetut / tunnistetut reitit', lambda r: r['stats']['new_medium'], percent),
        ('Suurin reittiosuus aika-arvona', lambda r: r['leaders'],
         lambda values: 'g'+str(values[0][0])+' · '+percent(values[0][1]) if values else 'ei tietoa')])
    out.append('<p>Maksukerta tarkoittaa välittömän kulutusoston vastiketta. '
               'Sen yksityinen arvo perustuu maksajan omaan myyntirajaan päivän alussa. '
               'Reitissä välittäjä on saanut tuotteen toisen aloitteesta ja antanut sitä '
               'eteenpäin omalla vuorollaan eri kumppanille ja eri vastiketta vastaan. '
               'Reitit ovat alarajoja, eivät osoitus aikomuksesta. Niiden arvo painotetaan '
               'kymmenen päivän jakson alun yhteisellä aikahinnalla. Muut nyt vähän kulutetut '
               'ovat jaksoa edeltävän päivän kulutuksen alimmassa neljänneksessä olevat '
               'tuotteet ryhmän g0–24 ulkopuolelta.</p>')
    def endpoints(key, fmt):
        return lambda r: ' → '.join(fmt(r['periods'][p][key]) for p in ('500', '3000'))

    table('Kehitys, päivät 101–500 → 2 501–3 000', [
        (title, endpoints(key, fmt), str) for title, key, fmt in (
            ('Elintason mediaani', report.MED, number),
            ('Elintason Gini', report.GINI, lambda x: number(x, 4)),
            ('Oman päätuotteen osuus', 'top_specialty', percent),
            ('Reitit / kaikki luovutukset', 'medium', percent),
            ('g0–24 / maksukerrat', 'rare_pay', percent),
            ('g0–24 / tunnistetut reitit', 'rare_medium', percent),
            ('g0–24:n reitit / kaikki luovutukset', 'rare_contribution', percent))])
    out.append('<p>Elintasoa, Giniä ja erikoistumista verrataan päivälukujen keskiarvoina. '
               'Osuudet maksuista ja reiteistä lasketaan jakson summista. '
               'Ensimmäiset sata päivää jätetään talousvertailusta pois tuttavaverkon täyttyessä.</p>')
    out.append('<p>Erillinen aineisto. Vain valmiit tarkistetut tulokset mukana. '
               'Tilanne on tiedoston luontihetkeltä, ei suora näkymä.</p></main></html>')
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--html', type=Path)
    args = parser.parse_args()
    base = args.box.resolve(strict=True)
    g.need(not any(p.resolve().is_relative_to(base) or p.exists()
                   for p in (args.out, args.html) if p is not None), 'Use unused paths outside mailbox')
    g.need(args.html is None or args.html.resolve() != args.out.resolve(), 'Need two paths')
    data = read_pair(base)
    g.publish_local(args.out, data)
    if args.html:
        args.html.parent.mkdir(exist_ok=True, parents=True)
        with args.html.open('x', encoding='utf-8', newline='\n') as f:
            f.write(render(data))
    print(json.dumps({key: [job['state'], job.get('last', {}).get('through')]
                      for key, job in data['jobs'].items()}))


if __name__ == '__main__':
    main()
