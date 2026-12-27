"""Generate standalone comparison charts without a dashboard server."""
from pathlib import Path
import argparse

import numpy as np

from scripts.analyze_standardization import ARMS, STANDARDIZATION_SEEDS, analyze


def fi(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def plot(series, seed, key, title, low, high, step, digits, multiplier):
    def x(i):
        return 54 + (i-1)*494/499
    def y(v):
        return 181 - (v-low)*166/(high-low)
    lines = [f'<svg viewBox="0 0 568 218" role="img"><title>{title}, siemen {seed}</title>']
    for tick in np.arange(low, high+step/2, step):
        lines.append(f'<path class="grid" d="M54 {y(tick)}h494"/>'
                     f'<text x="46" y="{y(tick)+4}" text-anchor="end">{fi(tick,digits)}</text>')
    for cycle in (10, 100, 200, 300, 400, 500):
        lines.append(f'<text x="{x(cycle)}" y="204" text-anchor="middle">{cycle}</text>')
    for arm in ARMS:
        values = series[f"{seed}_{arm}"][key]*multiplier
        mean = np.convolve(values, np.ones(10)/10, "valid")
        if mean.min() < low or mean.max() > high:
            raise ValueError(f"Outside plot: {key}")
        points = " ".join(f"{x(i):.1f},{y(v):.2f}" for i,v in enumerate(mean, 10))
        lines.append(f'<polyline class="{arm}" points="{points}"/>')
    return "".join(lines) + "</svg>"


def payments_table(report):
    rows = []
    for period, p in report["payments"].items():
        cells = [f"<th>{period}</th>"]
        for k in ("n", "unique", "recent_unique", "work"):
            for arm in ARMS:
                v = p[arm]["rare"]["shares"][k]
                cells.append(f'<td class="{arm}">{fi(100*v)} %</td>')
        rows.append("<tr>"+"".join(cells)+"</tr>")
    return "".join(rows)


def render(report, series):
    sections = []
    for key, title, lo, hi, step, digits, factor, caption in (
        ("living_standard_mean", "Elintaso", 0, 24, 6, 0, 1, "Toteutunut joustavan korin kerroin"),
        ("living_standard_gini", "Elintason Gini", 0, .5, .1, 1, 1, "Suurempi arvo merkitsee suurempia eroja"),
        ("tce_share_of_output_value", "Vaihdannan kitka", 0, 36, 9, 0, 100, "TCE suhteessa tuotannon arvoon, %"),
        ("spoilage_share_of_output_value", "Varastojen pilaantuminen", 0, 5, 1, 0, 100, "Osuus tuotannon arvosta, %"),
        ("rare_goods_exchange_media_share", "Harvinaiset vaihtovälinepisteissä", 0, 40, 10, 0, 100,
         "g0–g7 osuus dashboardin exchange-media-pisteistä, % · Hävikki vaikuttaa pisteisiin"),
        ("value_weighted_rare_goods_monetary_share", "Harvinaiset välittäjien rahamittarissa", 0, 16, 4, 0, 100,
         "g0–g7 osuus arvopainotetuista välityspisteistä, % · Ei maksujen arvo-osuus"),
    ):
        panels = "".join(f"<div><b>Siemen {s}</b>{plot(series,s,key,title,lo,hi,step,digits,factor)}</div>"
                         for s in STANDARDIZATION_SEEDS)
        sections.append(f'<section><h2>{title}</h2><p>{caption}</p><div class="panels">{panels}</div></section>')
    labels = '<th class="control">0,50</th><th class="strength">0,75</th>'*4
    return """<!doctype html><html lang="fi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Standardointi vaihtotaloudessa | Emergent Money</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1220px;color:#162f32;
background:linear-gradient(140deg,#e1efeb,#faf5e8 40%,#ebefed);font:17px/1.5 'Segoe UI',sans-serif}
h1,h2{font-family:Georgia,serif;line-height:1.13;margin:0 0 8px}h1{font-size:clamp(34px,5vw,62px)}
p{margin:6px 0 12px;color:#425657}header{padding:32px 0 10px}small,b{letter-spacing:.05em}
section{background:#fffefa;padding:23px;margin-bottom:16px;border:1px solid #d5dad4;border-radius:14px;break-inside:avoid}
nav{display:flex;flex-wrap:wrap;gap:8px 26px;background:#fffefa;position:sticky;top:0;padding:12px 20px;
border-bottom:2px solid #c9d6d1;margin-bottom:18px;font-weight:650}
.control{color:#8f421a}.strength{color:#006e64}.panels{display:grid;grid-template-columns:1fr 1fr;gap:24px}
svg{width:100%;display:block}.grid{stroke:#dbe1de}text{font:13px 'Segoe UI',sans-serif;fill:#3e5354}
polyline{stroke:currentColor;fill:none;stroke-width:2.5;stroke-linejoin:round}polyline.control{stroke-dasharray:6 3}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:6px;border-bottom:1px solid #e0e6df;text-align:right;font-variant-numeric:tabular-nums}
td{font-weight:600}th[colspan]{text-align:center}.scroll{overflow:auto}
@media(max-width:720px){body{padding:10px;font-size:15px}.panels{grid-template-columns:1fr;gap:6px}section{padding:12px}}
@media print{body{padding:0;font-size:13px}nav{position:static}section{padding:10px}}
</style>
<header><small>EMERGENT MONEY · 3 000 AGENTTIA / 30 TUOTETTA / 100 TUTTAVAA</small>
<h1>Standardointi vaihtotaloudessa</h1>
<p>Neljä 500 kierroksen ajoa. Vain mainekertoimen arvo vaihtuu saman siemenen parissa.
Käyrä näyttää kymmenen viime kierroksen keskiarvon. Vaaka-akselilla on jakson viimeinen kierros.</p></header>
<nav><span class="control">– – 0,50 · vertailu</span><span class="strength">━━ 0,75 · vahvempi standardointi</span></nav>
""" + "".join(sections) + """
<section><h2>Harvinaisten tuotteiden osuus maksuista</h2>
<p>Neljä viiden kierroksen otosta. Siementen tapahtumat yhdistetty, ei jatkuvaa aikasarjaa.
Maksuksi luetaan kulutukseen ostavan aloitteentekijän luovutus.</p>
<div class="scroll"><table><thead><tr><th></th><th colspan="2">Kaikki maksut</th>
<th colspan="2">Ainoa tuote</th><th colspan="2">Ratkaiseva lisävarasto</th>
<th colspan="2">Työaika</th></tr><tr><th>Kierrokset</th>""" + labels + "</tr></thead><tbody>" + payments_table(report) + """
</tbody></table></div>
<p>Jokaisessa sarakkeessa osoittaja on g0–g7, nimittäjä kaikki tuotteet samassa ryhmässä.
Ainoa tuote: ilman tätä maksutuotetta ei saisi edes vähimmäiserää.
Ratkaiseva lisävarasto: jo tuotteen viiden edeltävän kierroksen vielä poistettavissa olevan
ylimääräisen varastohankinnan vähentäminen estäisi oston.
Työaika: hankitun tavaran oman valmistuksen laskennallinen aika, ei nettosäästö.</p>
<p>Koe ei osoita, miksi agentti alun perin hankki tuotteen. Kaksi siementä ei riitä yleispätevään päätelmään.</p>
</section></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("payments", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(render(*analyze(args.root, args.payments)), encoding="utf-8")
