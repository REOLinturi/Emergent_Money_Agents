# Varastosaldot, saman kaupan purkaminen ja raha

## Koe ja rajaus

Kolme alusta alkanutta 500 kierroksen ajoa, 3 000 agenttia, 30 tuotetta,
100 aktiivista kaveripaikkaa, siemen 2009, sama optimoitu Rust-kori,
uudelleensuunnittelu jokaisen kaupan jälkeen. TCE kirjataan kaikissa f64:llä.
Kontrollissa varastot ovat f32; wide käyttää f64-varastoja ja tarkistaa
ennen hyväksyntää, että siirto voidaan kirjata. Both lisää tähän
vastakauppasuojan v2. Kaikissa sama viimeaikaisiin tapahtumamääriin
perustuva oppiminen. [Asetukset ja ajuri](scripts/run_stock_comparison.py).

[Vertailussa](experiment_results/stock_tce_3000_30_100_comparison.json)
tarkistettiin asetukset ja 500 peräkkäistä mittaririviä jokaisesta ajosta.
Kolme eri kehityspolkua, ei 500 riippumatonta havaintoa per käsittely.
Pitkässä kokeessa ei ole neljättä pelkän eston haaraa. Siksi yhtä
vaihtoehtoa ei valita suuremman loppuarvon tai tavoitellun rahatulkinnan
perusteella. Alla on lisäksi saman alkutilan yhden kierroksen vastakokeita.

## Talous

| Mittari | Kontrolli | Wide | Both |
|---|---:|---:|---:|
| Elintaso 1–500 | 11,05 | 11,18 | 11,09 |
| Tuotanto 1–500, milj. yks./kierros | 406,6 | 411,6 | 407,6 |
| Hyväksyttyjä kauppoja 1–500/kierros | 81 918 | 81 660 | 78 194 |
| Elintaso 401–500 | 14,64 | 15,34 | 15,37 |
| Elintason mediaani 401–500 | 11,35 | 11,66 | 11,89 |
| Elintason 10. prosenttipiste 401–500 | 3,67 | 3,52 | 3,74 |
| Elintason Gini 401–500 | 0,411 | 0,426 | 0,413 |
| Kiinteä kori 401–500 | 1,61 | 1,51 | 1,64 |
| Tuotanto 401–500, milj. yks./kierros | 531,6 | 558,0 | 556,8 |
| TCE/tuotannon arvo 401–500 | 29,85 % | 30,43 % | 29,61 % |
| Pilaantuminen/tuotannon arvo 401–500 | 2,48 % | 2,44 % | 2,44 % |
| Elintaso yksin kierroksella 500 | 15,36 | 15,54 | 15,07 |

Jaksojen luvut ovat kierroskeskiarvoja; TCE ja pilaantuminen ovat
jakson aika-arvojen summia suhteessa yhteenlaskettuun tuotannon aika-arvoon.
Elintaso on toteutuneen määrän suhde lähtökorin määrään. Kiinteä mittari
käyttää joka agentin suhteellisesti niukinta tuotetta. Kierroksilla 81–100
kiinteän korin tasot olivat 3,17 / 3,02 / 2,92. Myöhempi määräkasvu ei
tarkoita koko alkuperäisen korin monistumista samassa suhteessa.

Kymmenen kierroksen liukuvan elintason ensimmäinen suuri lasku oli
33,6 % / 31,1 % / 27,4 %. Huippuikkunat päättyivät kierroksilla 99 / 101 /
102, pohjat 122 / 134 / 122. Huippu saavutettiin uudelleen kierroksilla
198 / 183 / 166. Both aloitti pudotuksen matalammalta (10,26 vs. 11,09
widessa). Se myös heilahti lopussa voimakkaimmin: 471–480 ja 491–500
välillä elintaso 17,71 -> 15,32, 10. prosenttipiste 4,15 -> 2,68 ja
Gini 0,432 -> 0,448. Ei näyttöä, että esto vakauttaisi suhdanteita.

## Mitä rahaistui?

Harvinaiset ovat alhaisimman lähtökysynnän neljännes pyöristettynä ylöspäin,
g0–g7. Alla on keskimääräinen osuus kunkin [mittarin](src/emergent_money/analytics.py)
tuotepisteiden summasta, ei osuus kaikista kaupoista. Kauppiasmittarit
painottavat varastoon hyväksymistä, levinneisyyttä, vaihdon laajuutta ja
ostojen ja myyntien tasapainoa. Kiertomittari huomioi myös suhteellisen
TCE-hävikin, varastot ja liikkeen suhteessa kulutustarpeeseen. Se ei
tunnista maksuvälinettä jokaisesta vaihdosta eikä sulje pois jakeluketjua.

| Harvinaisten osuus | Kontrolli | Wide | Both |
|---|---:|---:|---:|
| Kiertomittari 41–60 | 65,26 % | 65,38 % | 56,33 % |
| Arvopainotettu kauppiasmittari 41–60 | 12,45 % | 11,58 % | 9,79 % |
| Kiertomittari 401–500 | 10,57 % | 9,81 % | 9,87 % |
| Määräpainotettu kauppiasmittari 401–500 | 14,45 % | 15,13 % | 13,93 % |
| Arvopainotettu kauppiasmittari 401–500 | 8,97 % | 9,02 % | 8,59 % |

[Tuotekohtainen aineisto](experiment_results/stock_tce_3000_30_100_goods.json)
kerättiin ajon aikana, kaikille yhteisiä näytteitä 140, 150, ..., 500
(37/haara). Yksikään g0–g7 ei johtanut kierto- tai arvomittaria näissä
näytteissä. Tämä ei kerro näytteiden väliin jäävistä tai niitä edeltävistä
kierroksista. Viimeisessä kymmenessä näytteessä 410–500 kiertopisteiden
keskimääräinen kärki oli g23 (9,0 %), g22 (12,5 %) ja g21 (16,8 %).
Both-ajossa g21 johti viidessä peräkkäisessä näytteessä 440–480,
mutta ei enää kahdessa viimeisessä. Sen osuus oli hetkellisesti 27,8 %.
Sillä oli keskimäärin 1 238 kauppiasta, g0:lla 250. G0–g2:n yhteinen
osuus arvopisteistä jäi kaikilla 0,33–0,51 prosenttiin. Erillinen
kauppiasroolissa olevien agenttien viimeaikaisen varastoonvirran
arvo-osuus g0–g2:lle oli vain 0,56–0,70 %. Rooli on näytteenottohetkeltä.
Käytössä oli joukko välitystuotteita, ei vahvistettua yleisrahaa.

## Vastakoe ja yksilön peruste

Kysymys ennen tulosten katsomista: jos samanlaatuista tavaraa on juuri
vaihdettu, ei ole uutta tarvetta, uutta tietoa tai muuta käyttökohdetta
ja tavaran varastointi on mahdollista, miksi vaihtaja ostaisi maksunsa
heti takaisin samalta henkilöltä selvästi kalliimmalla? Jo toteutuneen
kaupan ja uuden tarjouksen omat nettomäärät riittävät vertailuun.

Olkoon ensimmäinen kauppa +x X ja −y Y ja toisen tarjous +v Y ja −u X,
kaikki kyseisen toimijan varastossa kitkan jälkeen. Takaisin saatu
määrä suhteessa maksettuun, samalle X-määrälle skaalattuna, on
**R = (v/u) / (y/x)**. Tämä on yksikköhinnan tarkistus, ei väite, että
koko toisen kaupan koko olisi vapaasti valittavissa. Todellinen
nettovaikutus on erikseen (x−u, v−y). Jos molemmat ovat enintään nolla
ja toinen negatiivinen, molempien kauppojen väliin jättäminen olisi
säilyttänyt enemmän tavaraa, muiden edellytysten ollessa samat. Kaupan
jälkeen ensimmäinen maksu on kuitenkin jo tehty; tämä perustelee
ennakoivan säännön eikä todista, että jälkikäteen jokainen takaisinosto
olisi huono. Vastapuolen R lasketaan tämän omista määristä. Kahden
palautussuhteen tulo on neljän läpinäkyvyyskertoimen tulo; tavaran
hävitessä molemmat eivät voi saada yksikköä kohden täyttä maksua takaisin.

[Rustin v2](native/legacy_search/src/lib.rs#L6378) ei laske R:ää.
Se käyttää yksinkertaisempaa muistia: ei samaa paria päinvastoin saman
kumppanin kanssa samassa varastoistunnossa ennen kuin X tai Y on vaihdettu
kolmanteen tuotteeseen. Uusi istunto nollaa muistin. Samansuuntaiset
lisäkaupat ja välitys toiselle säilyvät. Pelkkä kumppanin vaihto saman
tuoteparin sisällä ei nollaa ensimmäisen kumppanin suuntaa.
Kyse on paikallisesta nyrkkisäännöstä, ei luonnonlaista. Esimerkiksi
toisen kumppanin kanssa vaihtunut saldo voi luoda perustellun tarpeen
ostaa takaisin ilman kolmatta tuotetta. Kolmen tuotteen kautta kulkevia
silmukoita sääntö ei estä. Sääntöä ei valittu suuremman elintason vuoksi.

[Uusinnat](scripts/audit_stock_reversals.py) lähtivät kukin samasta wide-tilasta
kahteen suuntaan vain yhdeksi kierrokseksi. Ilman estoa kaikki tallennetut
mittarit täsmäsivät. Molemmissa haaroissa kauppajäljen loppuvaraston
tarkistussumma täsmäsi tavalliseen Rust-kierrokseen. Ero voi edetä
myöhempien agenttien päätöksiin jo saman kierroksen aikana.

| Kierros | Suunnanvaihdot / varastokaupat ilman estoa | Aloittajia | R:n mediaani ensimmäisellä paluulla | Kaikki kaupat ilman estoa / estolla | Harvinaisten kierto ilman estoa / estolla |
|---|---:|---:|---:|---:|---:|
| [40](experiment_results/stock_tce_3000_30_100_replay_40.json) | 91 643 / 204 620 | 1 372 | 40,2 % | 210 452 / 141 821 | 61,77 % / 59,93 % |
| [151](experiment_results/stock_tce_3000_30_100_replay_151.json) | 1 442 / 75 356 | 32 | 48,4 % | 83 013 / 81 711 | 20,05 % / 19,49 % |
| [301](experiment_results/stock_tce_3000_30_100_replay_301.json) | 1 411 / 67 500 | 37 | 44,0 % | 72 244 / 71 069 | 12,65 % / 12,72 % |

Suunnanvaihdot lasketaan per kumppani ennen kolmatta käyttöä.
Saman sarjan vaihdot ovat päällekkäisiä, eivät erillisiä meno-paluupareja.
Eston kanssa näitä suunnanvaihtoja ei havaittu. Ensimmäisellä paluulla
kaikissa 1 441 aloittajaistunnossa R oli alle yhden ja vastapuolen R yli
yhden. 1 319 tapauksessa paluu seurasi välittömästi edellistä toteutunutta
kauppaa; niistä 891:ssä aloittaja menetti tavaraa saamatta nettolisäystä
kumpaankaan tuotteeseen. Muissa eräkoot ja käyttötarve on arvioitava
erikseen. Ensimmäisellä paluulla vähintään yhden osapuolen ostoraja
ylitti saman tuotteen myyntirajan kaikissa 1 441 tapauksessa; 1 437:ssä
tällainen raja oli tuottajaroolissa ja nollassa kauppiasroolissa.
Tämä ei osoita, että tuottajan rajat tulisi pakottaa samoiksi kaikissa
tilanteissa: oma kulutus ja myytävä ylijäämä voivat olla eriarvoisia.

Esimerkki kierrokselta 40: agentti 2 maksoi 111,01 g2 ja sai 76,98 g20
kumppanilta 1657. Seuraavaksi hän antoi 81,50 g20 ja sai 55,42 g2.
Hän menetti 4,52 g20 ja 55,59 g2. Hänen g20-ostorajansa oli 0,9025,
myyntiraja 0,2827. Kumpikin suunta sai erikseen positiiviset pisteet.
Kaupat kirjautuvat kokemukseksi, joten ne voivat myös vääristää
läpinäkyvyyttä ja välitysmittareita. Vaikutusketjua ei ole tässä eristetty.
Kierroksella 40 esto vähensi kaikkia kauppoja 32,6 %, mutta kiertomittarin
harvinaisten osuutta vain 1,85 prosenttiyksikköä. TCE:n osuus laski
18,10 %:sta 16,59 %:iin. Kierroksen 151 vaikutus TCE:hen oli lievästi
päinvastainen. Silmukat eivät yksin selitä alkuvaiheen rahasignaalia.

## Tarkkuus erikseen

[Neljä yhden kierroksen haaraa](experiment_results/stock_tce_3000_30_100_from500.json)
samasta kontrollin 500 lopputilasta, ei jatkoa varsinaisiin aikasarjoihin:

| 501 | Kontrolli | Wide | Pelkkä esto | Both |
|---|---:|---:|---:|---:|
| Varastosiirtojen kirjausero, itseisarvosumma | 1 062,25 | 0,00000192 | 1 066,12 | 0,00000192 |
| Välitön paluu, peräkkäiset yritykset | 435 | 417 | 0 | 0 |
| Elintaso | 15,549 | 15,539 | 15,523 | 15,516 |

Virhe on omistaja- ja tuotekohtaisten varastoistuntojen jäännösten
itseisarvojen summa, ei rahallinen menetys. Yksikään istunto ei osunut
yritysrajaan. Ei havaittu siirtoa, jossa aloittajan molemmat saldot
olisivat jääneet ennalleen. Tarkat varastot ovat kirjanpidon perusteella
suositeltavia; v2 on erillinen käyttäytymishypoteesi.

Seuraava testi: sama lähtötila, v2 vastaan toimijan oman maksun
takaisinostoraja muuttumattomalle varastoerälle. Erota muuttunut tarve,
aidosti uusi tarjous ja eri eräkoot. Mittaa ensimmäisen poikkeaman syy,
tappiolliset purut ja aidon välityksen säilyminen ennen usean siemenen
makrovertailua. Älä anna toimijoille markkinan kattavia havaintoja.

## Toisto

Käytä [alkuperäistä koontia ja ympäristöä](PROJECT_ASSESSMENT_AND_ROADMAP.md#L1106).
Tuotehistoria on erillinen otos: käynnistä havainnoija ajon aikana ennen
kierrosta 140. Pelkkä viimeinen tallenne ei sisällä aiempia tuotetaulukoita.
Tallennettu otos riittää alla olevaan analyysiin. Uusinnat voi toistaa
alusta tai nopeammin kierroksilta 150 ja 300 otetuista wide-kopioista
valitsimella `--checkpoint`. Uusinnat eivät kirjoita ajohakemistoon.

```powershell
$root='runs/stock_tce_3000_30_100_seed2009_20261219_0958'
& $py scripts/analyze_stock_comparison.py $root experiment_results/stock_tce_3000_30_100_goods.json tmp/comparison.json
& $py scripts/audit_stock_reversals.py $root tmp/reversals.json 40 151 301
& $py scripts/audit_basket_stock.py --checkpoint "$root/control" --output tmp/from500.json --cycles 1
& $py -m pytest -q -o 'pythonpath=tmp/tce_native src' tests/test_stock_reversals.py
```
