# Kauppamuisti ja yksityiset osto- ja myyntirajat

## Johtopäätös

Neuvotteluvaran puolitus toimii. Ongelma on siinä, että sama toimija voi
arvostaa tavaran varastoon tullessa moninkertaisesti korkeammalle kuin
sen sieltä lähtiessä, vaikka käyttötarkoitus, ajankohta ja laatu eivät
muutu. Oman kaupan muistaminen estää välittömän perumisen saman henkilön
kanssa, mutta ei ratkaise tätä hinnoitteluongelmaa. Ei vaihdeta v2:ta
muistiin tuotantoreferenssissä. Pidetään tarkat varastot.

## Yksittäinen kauppa

A saa q yksikköä X:ää. B saa qr yksikköä Y:tä. Kitkan vuoksi A luovuttaa
qr/tY ja B luovuttaa q/tX. Kirjoitetaan kummankin omat ostorajat b ja
myyntirajat s. [Vaihtosuhde](native/legacy_search/src/lib.rs#L5032) ja
osapuolten lisäarvot juuri kyseisen kaupan rajoilla:

    L = sB(X) / (bB(Y) tX)
    H = bA(X) tY / sA(Y)
    r = (L+H)/2
    GA = q bA(X) - qr sA(Y)/tY = q(H-r) sA(Y)/tY
    GB = qr bB(Y) - q sB(X)/tX = q(r-L) bB(Y)

Kun q > 0 ja H > L, kumpikin saa positiivista lisäarvoa. Yksiköissä Y
neuvotteluvara jakautuu tasan. Aikayksiköissä GA ja GB eivät välttämättä
ole samat, eikä tarvitsekaan. Roolipainot muuttavat vaihtoehtojen
järjestystä, eivät normaalien positiivisten hintojen kelpoisuusehdon merkkiä.

[Tarkistus](scripts/audit_private_gains.py) käytti toteutushetken
läpinäkyvyyksiä ja määriä sekä kummankin omia hintoja. Ne eivät muutu
yhden kaupankäyntivaiheen sisällä. [Tulokset](experiment_results/private_gains.json):
kolme samaa lähtötilaa (ennen kierroksia 40, 151 ja 301), neljä vaihtoehtoa
(ei estoa, v2, muisti, kaikkien roolien varastoraja ilman estoa).
71 323 kulutuskauppaa ja 1 145 452 varastokauppaa. Kaikissa 1 216 775
kaupassa molempien GA ja GB olivat positiivisia ja r täsmäsi keskipisteeseen.
Nämä ovat haarojen havaintoja, eivät yhtä monta riippumatonta koetta.
Vertailu koskee päätösrajoja, ei myöhempää kirjanpitoarvoa tai toteutunutta
kulutushyötyä. Kaikkien haarojen varastot täsmäsivät erilliseen uusintaan.

### Agentti 2 ja kumppani 1657, kierros 40 ilman estoa

| A:n näkökulma | L | H | r | A:n hyöty | B:n hyöty |
|---|---:|---:|---:|---:|---:|
| Saa 76,98 g20, antaa 111,01 g2 | 1,0735 | 1,5446 | 1,3091 | 10,60 | 18,14 |
| Saa 55,42 g2, antaa 81,50 g20 | 1,1161 | 1,7170 | 1,4166 | 4,89 | 16,65 |

Vaihtosuhteen yksikkö vaihtuu rivien välillä. A:n varastosta katosi
nettona 4,52 g20 ja 55,59 g2. Mikä tahansa kummallekin tuotteelle samaa
positiivista yksikköarvoa molempiin suuntiin käyttävä laskenta antaa
tälle sarjalle tappion. A:n g20-ostoraja oli 0,9025, myyntiraja 0,2827,
oma tuotantokustannus 0,1295. G2:n vastaavat rajat olivat 0,5039 ja 0,5304.
Kahden hyödyn summa ei siis ole muutos saman varaston johdonmukaisessa
arvossa. Tämä ei ole näyttö tietoisesta tappiollisen tarjouksen hyväksymisestä.

Todellinen uuden asiakkaan tilaus, tavaran vahingoittuminen, uusi tieto
tai muuttunut tarjous voisi tehdä takaisinostosta järkevän. Tässä esimerkissä
kauppojen välissä ei ole muuta kauppaa eikä kulutusta. A:lla oli jo ennen
myyntiä 1 699 g2 ja oman tarpeen mitta 9. Paikallisen hyväksyttävyyden
kasvattama varastotilaus oli jo auki (vaje 22 323). Myynnin jälkeen sitä
oli yhä 1 588 ja tilausvaje 22 798. Kyse ei ollut puutteesta peruskulutuksessa.

## Miksi suunnanvaihto syntyy?

1. [Varastotavoite](native/legacy_search/src/lib.rs#L4547) voi ylittää oman
   tarpeen moninkertaisesti. Maksuksi kelpaavaa ylijäämää ja avoin
   täydennystilaus voivat olla yhtä aikaa. Edellinen kauppa muuttaa saldoja
   ja kokemuskertymiä. Uudelleenhaku nostaa seuraavan toteutettavan
   tarjouksen kärkeen. Se ei tarkoita, että tarve syntyi juuri silloin.
2. Tuottajaksi luokitellaan, kun viimeaikainen tuotanto ylittää hankinnat
   ja myynti ylittää puolet niiden summasta. [Hinnan päivityksessä](native/legacy_search/src/lib.rs#L3180)
   rajat periytyvät myös roolinvaihdoksissa. Oppiminen muuttaa kustannusta
   (1/tehokkuus), ei automaattisesti ostorajaa. Tuottajan ostoraja pysyy
   normaalivarastossa ennallaan, elleivät jakson ostot ylitä tuotantoa,
   jolloin sitä lasketaan 5 %. Ylivarastossa laskuun riittää osto.
   Niukkuudessa se jää ennalleen. Käyttöarvolattia voi nostaa rajoja.
3. Normaalivarastossa heikko myynti palauttaa myyntirajan kustannukseen.
   Ylivarastossa heikko myynti voi laskea sitä 5 % tai palauttaa sen
   kustannukseen. Niukkuudessa kustannuksen alittava myyntiraja nostetaan
   1,05-kertaiseen kustannukseen. Kauppiaalla on lisäksi rajojen
   järjestystarkistus, tuottajalla ja kuluttajalla ei. Esimerkin g20:
   kierroksella 10 kuluttajana osto/myynti 1/0,5331, kierroksella 11
   tuottajana edelleen 1/0,5331, kierroksella 23 jo 0,95/0,2827 ja
   kierroksella 39 vielä 0,9025/0,2827. Hintaero ei syntynyt hetkessä.
4. Vastasuunta on mahdollinen, koska samat yksiköt tulevat kalliina sisään
   ja lähtevät halvalla ulos. Jos jokaisella tuotteella molemmilla
   osapuolilla b <= s, molemmat suunnat eivät voi olla yhtä aikaa
   kannattavia samoilla hinnoilla: kertomalla ehtojen H > L puolet
   vastakkain pitäisi neljän b/s-suhteen ja neljän enintään ykkösen
   läpinäkyvyyden tulon ylittää yksi. Uusi ostotarve yksin ei riitä.

[Samojen lähtötilojen uusinta](experiment_results/trade_memory_audit.json),
ilman estoa. Ensimmäinen suunnanvaihto aloittajaa kohden v2:n määritelmällä:

| Kierros | Aloittajia | Aloittajan tuottajaraja ristissä | Heti peräkkäin | Ostotilaus auki jo aiemmin | Avautui saldon laskusta |
|---|---:|---:|---:|---:|---:|
| 40 | 1 372 | 1 369 | 1 256 | 1 031 | 225 |
| 151 | 32 | 32 | 29 | 27 | 2 |
| 301 | 37 | 36 | 34 | 28 | 6 |

Kaksi viimeistä saraketta koskevat vain välittömiä paluita. Näistä
yhdessäkään ensimmäinen myynti ei vienyt alle oman tarpeen. Ostovaje
laskettiin uudelleen ennen myyntiä, pelkällä muuttuneella saldolla ja
päivitetyillä kokemuksilla. Viimeinen täsmäsi toteutuneen tilauksen kanssa.
Vastapuoli oli kaikissa taulukon tapauksissa kummankin tuotteen kauppias.
Vuorossa oleva tuottaja saa ostaa varastoon; passiivisen vastapuolen
vastaanotto yli oman tarpeen edellyttää kauppiasroolia.

Heti oman vuoron hintapäivityksen jälkeen tuottaja-tuotepareista oli
ristissä 5 184/5 954, 1 467/3 841 ja 1 415/3 651. Valtaosa oli vanhoja
ristiriitoja. Kaikissa 23 + 71 + 51 uudessa ristiriidassa myyntiraja
laski, ostoraja ei noussut. Näistä 115 osui normaalivaraston heikkoon
myyntiin, 30 ylivarastoon. Luvut ovat päivityksiä, eivät eri henkilöitä.

## Kauppamuisti verrattuna v2:een

[Uusi kokeellinen sääntö](native/legacy_search/src/lib.rs#L6378):
samassa varastokauppavuorossa kumpikin muistaa viimeisestä myynnistään
samalle kumppanille samalla tavaraparilla omat nettomääränsä ja oman
saldonsa heti myynnin jälkeen. Jos tavara on nyt yksikköä kohti halvempi,
toimijalla ei ole muistista johtuvaa lisärajoitusta. Muuten hän hyväksyy
enintään myynnin jälkeisen nettovähenemän verran. Molempien pitää
suostua. Pelkkä edellinen myynti ei oikeuta ostamaan takaisin. Hylkäys
koskee vain kyseistä tarjousta. Muut kumppanit, tuotteet ja myöhemmät
vuorot säilyvät käytettävissä. Ei markkinatietoa eikä erityisiä rahatuotteita.

Vanha v2 kieltää suunnanvaihdon kunnes toista tavaraa käytetään kolmannen
kanssa. Uusi sääntö voi tällöinkin torjua paluun, jos uutta käyttöä ei
ollut, mutta sallia esimerkiksi toisaalle luovutetun tavaran täydennyksen.
Vähenemä ei silti todista uutta loppukysyntää: se voi olla toinen huono kauppa.

| Kierros | Välittömät paluut ilman / v2 / muisti | Kaikki takaisinostot v2 / muisti | Muistirajan ylitykset v2 / muisti | Tappiolliset kolmikot v2 / muisti |
|---|---:|---:|---:|---:|
| 40 | 91 207 / 0 / 0 | 23 835 / 15 788 | 18 315 / 0 | 3 641 / 9 516 |
| 151 | 1 432 / 0 / 0 | 149 / 75 | 119 / 0 | 16 / 11 |
| 301 | 1 407 / 0 / 0 | 200 / 147 | 144 / 0 | 0 / 3 |

Takaisinosto tarkoittaa tässä vastakkaista täyttöä saman kumppanin kanssa
samalla tuoteparilla, vaikka välissä oli kolmas tuote. Ylitys tarkoittaa
ristiriitaa kokeellisen muistiehdon kanssa, ei väitettä v2:n ohjelmavirheestä.
Tappiollinen kolmikko on kolmen peräkkäisen toteutuneen varastokaupan
X -> Y -> Z -> X -ikkuna, jossa aloittajalle ei jää lisää mitään näistä
tuotteista ja ainakin yhtä jää vähemmän (toleranssi 1e-8). Ikkunat voivat
limittyä. Laskenta ei tuomitse reitin muotoa tai tavaran välitystä sinänsä.

Kierroksella 40 muisti osui 3 000 yrityksen kattoon neljällä toimijalla,
v2 ei yhdelläkään. Toimijan 1202 viimeiset kuusi kauppaa olivat kahdesti
g29 -> g23 -> g2 -> g29 saman kumppanin kanssa; yhteensä hän menetti
76,36 g29, 5,42 g23 ja 4,30 g2. Sen sijaan toimijan 140 pieniä eriä
toistava ketju vaihtoi g29:ää g27:n kautta g6:een, eli pelkkä yrityskatto
ei osoita tappiota. [Tapahtumat](experiment_results/producer_bid_checks.json)
ovat kohdassa cycles.40.memory_at_cap.

## Vastakoe ilman estoa

[Koe](scripts/probe_producer_bids.py) rajoitti ainoastaan vuorossa olevan
toimijan ostorajaa tämän varastokauppavaiheen ajaksi:
**varasto-oston enimmäisarvo = min(oma ostoraja, oma myyntiraja)**.
Arvot palautettiin heti vaiheen jälkeen. Toteutuneet määrät ja kokemukset
saivat normaalisti vaikuttaa loppukierrokseen. Ei muutettu kaverien omia
rajoja, kulutuskauppoja koskevaa sääntöä tai puolitusta. Jokainen haara
aloitettiin samasta estottomasta, tarkasta tallennuksesta.

| Kierros | Välittömät paluut ilman rajausta / tuottajalla / kaikilla | Kaikki varastokaupat vastaavasti | Tappiolliset kolmikot vastaavasti |
|---|---:|---:|---:|
| 40 | 91 207 / 216 / 0 | 204 620 / 93 499 / 93 241 | 1 089 / 0 / 0 |
| 151 | 1 432 / 0 / 0 | 75 356 / 74 369 / 74 432 | 0 / 0 / 0 |
| 301 | 1 407 / 50 / 0 | 67 500 / 65 578 / 65 451 | 3 / 0 / 0 |

Kaikissa tuottajarajauksen jälkeen jääneissä 266 välittömässä paluussa
aloittajan kuluttajaroolin ostoraja ylitti myyntirajan. Kaikkien roolien
rajauksessa oli silti 83, 29 ja 33 kolmen tavaran kiertoikkunaa.
Yhteenkään ei liittynyt edellä määriteltyä yksiselitteistä menetystä.
Muutoksia ei voi tulkita pelkäksi virheellisten kauppojen poistoksi:
myös ensimmäiset tarjoukset, määrät ja myöhempi vaihtoehtojoukko muuttuvat.

## 500 kierrosta

[Aikasarjavertailu](experiment_results/trade_memory_comparison.json):
3 000 agenttia, 30 tuotetta, 100 aktiivista tuttavaa, siemen 2009,
tarkat varastot ja TCE kaikissa kolmessa. Aiemmat wide ja both (= v2)
ovat [alkuperäisestä kokeesta](STOCK_TCE_COMPARISON.md). Muisti ajettiin
alusta, **ilman** yllä olevaa vastakokeen hintarajausta.

| Mittari | Ei estoa | v2 | Muisti |
|---|---:|---:|---:|
| Elintason keskiarvo 1–500 | 11,18 | 11,09 | 10,98 |
| Suurin elintason lasku, 10 kierroksen liukuva keskiarvo | 31,1 % | 27,4 % | 19,3 % |
| Elintason keskiarvo 401–500 | 15,34 | 15,37 | 14,52 |
| Mediaani 401–500 | 11,66 | 11,89 | 11,50 |
| P10 401–500 | 3,52 | 3,74 | 3,96 |
| Gini 401–500 | 0,426 | 0,413 | 0,396 |
| Tuotanto 401–500, milj. yksikköä/kierros | 558,0 | 556,8 | 524,0 |
| TCE/tuotannon arvo 401–500 | 30,43 % | 29,61 % | 29,85 % |
| Harvinaisten kierto-osuus 41–60 | 65,38 % | 56,33 % | 58,94 % |
| Harvinaisten kierto-osuus 401–500 | 9,81 % | 9,87 % | 10,34 % |
| Harvinaisten arvopainotettu kauppiasosuus 401–500 | 9,02 % | 8,59 % | 8,39 % |

Muistin elintaso jäi koko jaksolla 0,96 % v2:sta, viimeisellä sadalla
5,57 %. Jaksoilla 101–200 ja 201–300 se oli v2:ta korkeampi. Muistilla
ensimmäinen suuri lasku osui myöhemmäksi (huippu 127, pohja 154,
palautuminen 176). Viimeisellä sadalla P10 nousi suhteessa v2:een
5,72 %, vaikka keskiarvo oli alempi. Yhden siemenen polku ei osoita
pysyvää vaikutusta hyvinvointiin tai suhdanteisiin. Harvinaisten g0–g7
alkuvaiheen rahasignaali jäi ohimeneväksi. Muistin viimeisten kymmenen
tuoteotoksen kärki keskimääräisen kierto-osuuden mukaan: g28, g22, g27,
g24, g29. Kierto ei yksin tunnista maksuvälinettä.

**Seuraava koe:** testaa ensisijaisesti kaikkien roolien varastoraja
ilman erillistä estoa samassa 500 kierroksen asetelmassa ja usealla
siemenellä. Peruste ennen tuloksia: muuttumattomassa tilanteessa samasta
vapaasta varastoerästä ei kannata tarjota enemmän kuin millä itse on
samalla hetkellä valmis siitä luopumaan. Tämä ei pakota tuottajaa aina
ostamaan alle valmistuskustannuksen, eikä koske kiireellistä kulutusta.
Seuraa myös aidon välityksen, varastojen, suhdanteiden ja hyvinvoinnin
säilymistä sekä yrityskattoja. Älä päättele pitkää dynamiikkaa kolmesta
yhden kierroksen kokeesta.

## Toisto

Käytettiin erillistä Rust-koontia, ei asennusta. Tuotantokirjastoa ei
vaihdettu. Käytä uutta tuloshakemistoa; aikaisemmat tallenteet ovat
vain lukua varten. Jos välikopioita ei ole, auditointi rakentaa ne.
Tarkistuksessa verrataan aiempiin replay_40, replay_151 ja replay_301
JSON-tiedostoihin ja alkuperäisiin mittareihin.

```powershell
$root='runs/stock_tce_3000_30_100_seed2009_20261219_0958'
$dest='runs/memory_repeat'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON=$py
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/memory_wheel -i $py
& $py -m zipfile -e tmp/memory_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/memory_native
$env:PYTHONPATH='tmp/memory_native;src'
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/memory_native src' tests/test_stock_reversals.py tests/test_basket_stock.py tests/test_basket_production.py tests/test_basket_realism_audit.py tests/test_legacy_cycle_native.py tests/test_long_run.py tests/test_analytics.py tests/test_basket_acceleration.py
& $py scripts/run_trade_memory.py $root $dest
& $py scripts/analyze_trade_memory.py $root $dest experiment_results/stock_tce_3000_30_100_goods.json tmp/comparison.json
& $py scripts/audit_trade_memory.py $root tmp/receipts.json
& $py scripts/probe_producer_bids.py tmp/receipts.json tmp/producer.json
& $py scripts/audit_private_gains.py tmp/receipts.json tmp/producer.json tmp/gains.json
```
