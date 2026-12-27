# Varasto-oston hintaraja: 500 kierroksen vertailu

## Mitä muutettiin

Vuorossa oleva toimija ei tarjoa täydennyserästä enempää kuin millä
on itse samassa tilanteessa valmis luopumaan vastaavasta vapaasta erästä.
Kaikissa rooleissa **varasto-oston raja = min(oma ostoraja, oma myyntiraja)**.
Kyse on nyt tehtävästä tarjouksesta, ei aiemmin opitun hinnan muuttamisesta.
Oman kulutuksen täyttäminen voi perustellusti olla arvokkaampaa.

[Rust-toteutus](native/legacy_search/src/lib.rs#L9823) käyttää erillistä
hintataulukkoa. Vain vuorossa olevan ostorivi muuttuu varastovaiheessa;
kumppanien rajat eivät muutu. Sama rajaus koskee ehdokkaiden pisteytystä,
uudelleenhakua, vaihtosuhdetta ja kaupan arvokirjauksia. Kulutusvaiheen
ennakkolaskenta kelpaa vain, jos hintatiedot edelleen täsmäävät. Vuoron
päättyessä myös seuraavan toimijan näkemät kumppanihinnat päivitetään.
Neuvotteluvaran puolitus, kulutussäännöt, oppimissääntö, toimijoiden
järjestys ja vaihtoehtojen määrä ovat ennallaan. Uudessa haarassa ei ole
v2-estoa eikä kauppamuistia. Muutos on valinnainen, ei tuotannon oletus.

## Ennakkoperuste ja tarkistus

A saa q yksikköä X:ää ja luovuttaa kitka mukaan lukien p yksikköä
Y:tä. b on rajattu ostohinta ja s myyntiraja. Jos kauppa tuottaa
positiivisen lisäarvon, niin

    q s(X) - p s(Y) >= q b(X) - p s(Y) > 0.

Vasemman puolen hinnoittelu on sama molempiin suuntiin. Koska A:n
myyntirajat eivät vaihdu tämän varastovuoron sisällä, epäyhtälö voidaan
summata myös pitkin ketjua. Silloin toimija ei voi päätyä tilanteeseen,
jossa jokaista tavaraa on enintään lähtömäärä ja jotakin vähemmän.
Etuna on, ettei toimijan tarvitse tunnistaa silmukkaa tai tietää mitään
markkinoista oman kokemuksensa ulkopuolelta. Päätelmä koskee aloittajan
varastokauppoja kiinteillä rajoilla. Se ei takaa kulutushyötyä, tulevaa
jälleenmyyntiä eikä voittoa eri vuorojen yli tai passiivisena osapuolena.

[Vanhoista estottomista tiloista](experiment_results/inventory_bid_verification.json)
uusittiin kierrokset 40, 151 ja 301. Jokaisen koko kierroksen varastot
ja varastokauppojen määrä täsmäsivät [aiempaan käsin rajattuun kokeeseen](experiment_results/producer_bid_checks.json).
[Uuden pitkän ajon](experiment_results/inventory_bid_replay.json) kierrokset
41, 151, 301 ja 491 uusittiin sen omista tallennuksista. Mittarit vastasivat
tallennettuja ja tavallisen optimoidun kierroksen varastot täsmäsivät
vaiheittaiseen kaupankäyntiin.

| Tarkistus | Vanhat lähtötilat | Uuden ajon lähtötilat |
|---|---:|---:|
| Kulutuskauppoja | 17 404 | 30 601 |
| Varastokauppoja | 233 124 | 301 553 |
| Toteutuneita varasto-ostoja alennetulla rajalla | 3 684 | 7 990 |
| Kauppaa tehneitä varastovuoroja | 8 975 | 11 939 |
| Kolmen tavaran kiertoikkunoita | 145 | 333 |
| Tappiollisia kiertoikkunoita | 0 | 0 |
| Välittömiä paluita samalle kumppanille | 0 | 0 |
| Yritysrajaan osuneita istuntoja | 0 | 0 |

Kaikkien 582 682 tarkistetun kaupan vaihtosuhde oli neuvotteluvaran
keskipiste ja molempien lisäarvo omilla päätösrajoilla kitkan jälkeen
positiivinen. Kaikissa 20 914 kaupallisessa varastovuorossa myös suoraan
alku- ja loppuvarastoista laskettu arvo kasvoi aloittajan myyntirajoilla.
Tarkistuksessa käytettiin [erillistä laskentaa](scripts/audit_private_gains.py).
Kolmikot ovat peräkkäisten toteutuneiden kauppojen mahdollisesti
päällekkäisiä ikkunoita, eivät itsenäisiä havaintoja. Koko 500 kierroksen
38 333 984 kaupasta ei kerätty yksittäisiä kauppatietoja.

## Talous

[Neljän haaran analyysi](experiment_results/inventory_bid_comparison.json)
sekä [aiempi koe](TRADE_MEMORY_COMPARISON.md). Sama siemen 2009, 3 000
agenttia, 30 tuotetta, 100 aktiivista tuttavaa, tarkat varastot ja TCE.
Kaikki alusta, 500 kierrosta. Kolmen aiemman haaran koosteet täsmäsivät
edelliseen raporttiin. Ei eri siementen toisintoja.

| Mittari | Ei estoa | v2 | Muisti | Hintaraja |
|---|---:|---:|---:|---:|
| Elintaso 1–500 | 11,18 | 11,09 | 10,98 | 12,33 |
| Suurin elintason pudotus, 10 kierroksen liukuva keskiarvo | 31,1 % | 27,4 % | 19,3 % | 10,8 % |
| Elintaso 401–500 | 15,34 | 15,37 | 14,52 | 15,99 |
| Mediaani 401–500 | 11,66 | 11,89 | 11,50 | 12,09 |
| P10 401–500 | 3,52 | 3,74 | 3,96 | 3,94 |
| Gini 401–500 | 0,426 | 0,413 | 0,396 | 0,421 |
| Kiinteä kori 401–500 | 1,51 | 1,64 | 1,50 | 1,54 |
| Odotusvajeessa 401–500 | 7,89 % | 7,74 % | 6,69 % | 8,30 % |
| Tuotanto, milj. yks./kierros 401–500 | 558,0 | 556,8 | 524,0 | 574,0 |
| Kauppoja/kierros 401–500 | 71 879 | 71 578 | 71 933 | 71 573 |
| TCE/tuotannon arvo 401–500 | 30,43 % | 29,61 % | 29,85 % | 30,06 % |
| Pilaantuminen/tuotannon arvo 401–500 | 2,44 % | 2,44 % | 2,60 % | 2,69 % |
| Harvinaisten kierto-osuus 41–60 | 65,38 % | 56,33 % | 58,94 % | 32,77 % |
| Harvinaisten kierto-osuus 401–500 | 9,81 % | 9,87 % | 10,34 % | 8,93 % |
| Harvinaisten arvopainotettu kauppiasosuus 401–500 | 9,02 % | 8,59 % | 8,39 % | 8,18 % |

Uuden haaran elintaso oli sadan kierroksen jaksoilla 5,33; 11,53;
13,82; 14,97; 15,99. Suurin liukuvan keskiarvon pudotus oli kierrokselta
368 (16,07) kierrokselle 416 (14,33), ja aiempi huippu saavutettiin
uudelleen kierroksella 452. Pudotus ja toipuminen säilyivät, mutta
voimakkuus oli selvästi pienempi. Yksi polku ei osoita säännöllisiä
suhdanteita eikä sitä, että aiempi syvyys olisi johtunut vain silmukoista.

V2:een verrattuna elintaso nousi koko jaksolla 11,2 %, viimeisellä
sadalla 4,0 % ja viimeisen sadan mediaani 1,6 %. Kiinteän korin
mittari jäi samalla 6,1 % alemmas. [Elintasomittari](src/emergent_money/analytics.py#L1125)
seuraa saavutettua kokonaismäärää suhteessa perustarpeeseen, kiinteä
kori heikoimmin täyttynyttä tuotesuhdetta. Nousu ei siis osoita
tasaisempaa kulutusta tai pienempää kitkaa. Myös odotusvaje ja Gini
olivat lopussa v2:ta suurempia.

Välitys ei kadonnut: kymmenessä viimeisessä tuoteotoksessa kauppiasrooleja
oli keskimäärin 18 947 agentti-tuoteparilla (v2: 19 319). Kiertomittarin
kärki oli g24, g26, g25, g29 ja g27. G0–g2:n yhteenlaskettu osuus
näissä otoksissa oli 3,16 %. Harvinaisten g0–g7 alkuvaiheen vahva
kiertosignaali heikkeni, mikä sopii osittain näennäisen kierron
poistumiseen. Myös kauppojen valinta ja kehityspolku muuttuivat, joten
erotus ei ole suora arvio virheellisten kauppojen osuudesta.

## Toisto

Uusi Rust-kirjasto erilliseen hakemistoon, ei asennusta. Tuotantokirjastoa
ei vaihdettu. Ajuri käyttää kahdeksaa Rayon-työntekijää, Idle-prioriteettia
ja rajattua AwakeGuardia. [166 kohdennettua testiä](experiment_results/inventory_bid_tests.xml).
Kymmenen kierroksen jakson mediaani oli 33,18 s. Lohko 400–410 vei
15 822,97 s seinäkelloaikaa syystä, jota ajoloki ei kerro; muissa 49
lohkossa keskimäärin 3,26 s/kierros. Tämä ei ole nopeusvertailu. Kaikki
500 mittaririviä ja 50 tuoteotosta olivat mukana oikeassa järjestyksessä.

Käytä [aiempaa ympäristöä](TRADE_MEMORY_COMPARISON.md#toisto) ja
alkuperäisiä vertailuhakemistoja. Alla `$py` on projektin .venv-Python.
Yleinen CLI-valinta on `--experimental-inventory-bid-limit`; se edellyttää
natiivia koripolkua, jossa vaihtoehdot arvioidaan uudelleen jokaisen
kaupan jälkeen. Valinta kytkee käyttöön 64-bittiset varastot.
Kokeen ajuri asettaa myös TCE:n 64-bittiseksi.

```powershell
$root='runs/stock_tce_3000_30_100_seed2009_20261219_0958'
$memory='runs/memory_3000_30_100_seed2009_20261219'
$dest='runs/inventory_bid_repeat'
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/inventory_bid_wheel -i $py
& $py -m zipfile -e tmp/inventory_bid_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/inventory_bid_native
$env:PYTHONPATH='tmp/inventory_bid_native;src'
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/inventory_bid_native src' tests/test_stock_reversals.py tests/test_basket_stock.py tests/test_basket_production.py tests/test_basket_realism_audit.py tests/test_legacy_cycle_native.py tests/test_long_run.py tests/test_analytics.py tests/test_basket_acceleration.py
& $py scripts/verify_inventory_bids.py tmp/inventory_bid_verification.json
& $py scripts/run_trade_memory.py $root $dest --inventory-bid-limit --target 500
& $py scripts/analyze_trade_memory.py $root $memory experiment_results/stock_tce_3000_30_100_goods.json tmp/comparison.json --inventory-bid $dest
& $py scripts/verify_inventory_bids.py tmp/inventory_bid_replay.json --run $dest
```

Edellisen kokeen välitilat 39, 150 ja 300 tarvitaan ainoastaan ensimmäiseen
tarkistukseen. Ne voi tuottaa komennolla `scripts/audit_trade_memory.py`
aiemman toisto-ohjeen mukaan. Tämän kokeen oma hakemisto oli
`runs/inventory_bid_3000_30_100_seed2009_20261219`.
