# Läpinäkyvyys: myyjän maine vai vastaanottajan oma tuotetuntemus?

[Samanarvoisten hankintojen tutkimuksen](EQUAL_COST_LIQUIDITY.md) jatko.
Tässä päätökset, hylkäykset, hinnat, sopimuskumppanit ja oppiminen saavat
muuttua. Kyseessä ei ole vanhan kauppalokin uudelleenhinnoittelu.

**Johtopäätös:** suurempi mainekerroin on lupaava hyvinvoinnin kannalta.
Vastaanottajan kokemus avaa uusia reittejä, mutta ei näissä kokeissa nosta
elintasoa johdonmukaisesti. Kumpikaan ei ole näyttö harvinaisen rahan
synnystä. Ei muutosta oletusarvoihin, varastointiin eikä tuotantokirjastoon.

## Koeasetelma

3000 agenttia, 30 tuotetta, 100 tuttavapaikkaa, kaikki 100 aktiivisia.
Sama sarjallinen Rust-korihaku ja uudelleenhaku kaupan jälkeen, tarkat
varastot ja varastohankinnan hintaraja. Kullekin siemenelle kolme erillistä
haaraa samasta tilasta. Kypsä talous: 2039 ja 2053, tallennus 410, kierrokset
411–435, havaintohistoria 406–410. Uusi talous: 2063 ja 2081, kierrokset
1–25, aluksi tyhjä historia. Kummassakin kaksi siementä, ei 50 riippumatonta
toistoa. Eri siemenet ja lähtötilat eivät eristä iän kausaalivaikutusta.

- **Vertailu:** nykyinen paikallinen mainekerroin 0,50.
- **Maine:** vain `experimental_endogenous_standardization_strength`
  0,50 → 0,75. Aiemman säännön signaali S perustuu suoran kumppanin
  tuotekokemukseen, myyntiaktiivisuuteen ja ostajajoukon laajuuteen.
  Tämä vaihe poistaa jäljellä olevasta hävikistä osuuden kerroin × S,
  ei kiinteää määrää prosenttiyksiköitä. Se vaikuttaa läpinäkyvyyden
  päivityksestä alkaen, ei takautuvasti tallennettuihin lukuihin.
  Jos vastavuoroista yhteyttä ei ole, lähtöläpinäkyvyys on 0,70.
- **Oma tuntemus:** maine 0,50. Jos pari ei ole vaihtanut mitään viidellä
  edeltävällä kierroksella, kummankin vastaanottajan oman kokemuksen
  perusteella voi poistua enintään puolet hänen vastaanottamansa tuotteen
  jäljellä olevasta kitkasta. Viiden kierroksen aikana d = pienempi luvuista
  eri toimittajien määrä ja eri vastaanottajien määrä samalle tuotteelle.
  Sama kumppani voi esiintyä molemmissa. Kun d < 2, alennus on nolla,
  muuten 0,5 × d/(d+4). Esimerkiksi d = 4 muuttaa 30 %:n hävikin
  22,5 %:iin. Kyse on kokeellisesta oletuksesta, että tavaran arviointi
  helpottuu mutta kaikkea vastapuoleen liittyvää epävarmuutta ei poisteta.
  Ei markkinaosuutta, kaupan kokoa, tuotetunnusta tai muiden historiaa.
  Sääntö vaikuttaa etsintään, hyväksyttävyyteen ja toteutukseen, eikä
  alennusta siirretä pysyvästi opittuun läpinäkyvyyteen.

Kaikissa haaroissa alkuperäisen maineen tarve-eksponentti on 0,50:
vähäinen perustarve voi jo vahvistaa signaalia. Vain uusi alennus on tästä
riippumaton. Kokemus on jäädytetty kierroksen alussa, joten uuden parin
kaikki saman kierroksen vaihdot voivat saada edun. Myös tauolta palaavat
parit lasketaan uusiksi. Tämä ei takaa, ettei vanhempaa kokemusta vielä
näy vaimenevassa perusläpinäkyvyydessä. Mallissa ei ole mitattua jakoa
laaduntarkastuksen ja vastapuoliriskin kesken.

## Kypsä talous

Kierroskeskiarvot yli molempien siementen, maksujen osuudet ja hävikit
yhdistetyistä tapahtumista. Tuotannon TCE on ajan arvo suhteessa
tuotannon arvoon, pilaantuminen on eri erä. Maksun hävikki taas on
yksittäisten maksutuotteiden keskimääräinen 1 − netto/brutto.

| Kierrokset 411–435 | Vertailu | Maine 0,75 | Oma tuntemus |
|---|---:|---:|---:|
| Elintaso, keskiarvo | 15,349 | 15,857 | 15,339 |
| Mediaani / alin kymmenysraja | 11,69 / 3,51 | 12,06 / 3,62 | 11,69 / 3,46 |
| Elintason Gini | 0,425 | 0,425 | 0,427 |
| Kiinteä kori | 1,490 | 1,514 | 1,484 |
| Odotuksista jäävät | 8,60 % | 7,70 % | 8,31 % |
| Tuotanto, milj. yksikköä | 540,11 | 543,22 | 541,30 |
| TCE / tuotannon arvo | 30,40 % | 23,01 % | 29,56 % |
| Pilaantuminen / tuotannon arvo | 2,70 % | 2,84 % | 2,69 % |
| Toteutuneet vaihdot / kierros | 69 459 | 71 753 | 69 764 |
| Ehdotetut mutta toteutumattomat / kierros | 13 098 | 12 601 | 13 256 |
| Uudet toteutuneet parit, kaikki vaihdot / kierros | 5 649 | 5 716 | 6 055 |
| Maksut kulutushankinnoissa / kierros | 4 834 | 4 903 | 4 804 |
| Uuden parin avaus kulutushankintana / kierros | 508 | 499 | 532 |
| Maksutuotteen hävikki, kaikki | 13,63 % | 10,25 % | 13,26 % |
| Sama, uuden parin avaus | 21,02 % | 17,64 % | 17,41 % |
| Sama, tuttu pari | 12,54 % | 9,22 % | 12,57 % |
| Uusi, tuote vastaanottajalle tuttu (d ≥ 2) | 21,22 % | 18,86 % | 14,43 % |
| Edellinen, käänteinen yhteys puuttuu | 30,00 % | 30,00 % | 20,00 % |
| Uusi, molemmat käyttäneet tuotetta laajasti | 20,60 % | 18,30 % | 13,31 % |

Uudelta parilta lasketaan vain ensimmäinen toteutunut vaihto kumpaan
tahansa suuntaan. Kulutushankinnassa maksuksi kutsutaan aloitteentekijän
antamaa tuotetta, ei kaikkia varastohankintoja. Tämä on analyysirajaus,
ei vaihtokaupan raha- ja tavarapuolen varma tunnistus. Ehdotetut ovat
toteutussuunnitteluun edenneitä yrityksiä, eivät kaikki hylätyt yhdistelmät.
`work` mittaa vastaanotetun kulutushankinnan määrää ostajan omaksi
valmistusajaksi muutettuna lähtötehokkuudella, ei nettosäästöä.

Maine nosti elintasoa siemenittäin 15,607 → 16,169 ja 15,092 → 15,545.
Omalla tuntemuksella luvut olivat 15,519 ja 15,159. Viimeisen kymmenen
kierroksen yhteiset keskiarvot olivat 15,23 / 16,28 / 15,24. Omalla
tuntemuksella uusia pareja syntyi 7,2 % enemmän, mutta kulutushankintojen
määrä yhteensä jopa hieman laski. Osa lisäyksestä voi siis olla kumppanien
vaihtumista. Tämä ei osoita, että uutena havaittu pari olisi ollut toisessa
haarassa mahdoton.

## Maksuväline vai yleinen kitkan lasku?

Laaja käyttö on vain jälkikäteen käytetty luokitus: maksaja on luovuttanut
tuotetta kaikkina viitenä edellisenä kierroksena, vähintään kymmenen
kertaa yhteensä, vähintään kahdelle kumppanille ja vähintään kuutta eri
tuotetta vastaan. Ei edellytä hankkimista varastoon eikä osoita motiivia.

| Kypsä talous | Vertailu | Maine 0,75 | Oma tuntemus |
|---|---:|---:|---:|
| Laajan käytön osuus maksuista | 65,65 % | 65,03 % | 65,43 % |
| Hävikki laaja / muu | 12,25 / 16,26 % | 8,68 / 13,18 % | 11,97 / 15,69 % |
| Kaksi laajaa siirtoa, laskuesimerkki | 23,00 % | 16,60 % | 22,50 % |
| Laajan siirron tasaraja | 8,49 % | 6,82 % | 8,18 % |
| g0–g7 osuus maksuista | 25,03 % | 24,04 % | 24,76 % |
| g0–g7 osuus laajan käytön maksuista | 21,95 % | 20,47 % | 22,09 % |
| g0–g7 osuus uusien parien avausmaksuista | 23,66 % | 21,50 % | 21,85 % |
| g0–g7 osuus hankintojen omavalmistusajasta | 19,10 % | 18,82 % | 18,77 % |
| Dashboardin exchange-media rare | 9,13 % | 7,30 % | 9,24 % |

Jos yksi tavallinen siirto hukkaa osuuden b ja kaksi peräkkäistä
laajan käytön siirtoa kumpikin osuuden m, tasaraja on
m = 1 − sqrt(1 − b). Raja lasketaan **uudelleen kussakin haarassa**.
Maine kavensi eroa, mutta ei poistanut sitä. Tämä on yhden tuotteen
siirtohävikkiä koskeva ajatuskoe, ei toteutuneiden kahden kaupan seuranta
tai välityksen kannattavuusehto. Välitys voi avata kaupan, jolle ei ole
suoraa vastinetta. Dashboardin pisteytyksessä itse transaktiohävikki
vaikuttaa pisteisiin, joten sen aleneminen ei yksin osoita rahan vähenemistä.

Miksi oma kokemus ei erityisesti auta harvinaisia? Verrataan **samoilla
toteutuneilla** uusien parien avausmaksuilla hävikkiä ennen välitöntä
alennusta ja sen jälkeen. Mukana ovat myös nolla-alennukset. Harvinaisten
(5 811 tapausta) hyöty oli 1,14 prosenttiyksikköä ja muiden (20 781)
4,31. Siemenittäin 1,02 vs. 4,30 ja 1,23 vs. 4,31. Hävikkijärjestys
kääntyi: 19,65 → 18,51 % ja 21,41 → 17,10 %. Kokemusehto voi suosia
tavallista vilkasta jakelua. Erot voivat johtua kelpoisuudesta, kokemuksen
syvyydestä tai jäljellä olevasta kitkasta. Pelkkä tämä mittaus ei erota
niitä. Se ei myöskään kerro, mitkä näistä kaupoista olisivat syntyneet
ilman alennusta.

## Uudet alkutilat ja jatko

| Kierrokset 1–25 | Vertailu | Maine 0,75 | Oma tuntemus |
|---|---:|---:|---:|
| Elintaso keskimäärin | 1,523 | 1,545 | 1,523 |
| Elintaso kierroksilla 16–25 | 1,867 | 1,905 | 1,867 |
| TCE / tuotannon arvo | 7,46 % | 5,80 % | 7,44 % |
| Uuden parin avausmaksun hävikki | 28,07 % | 27,30 % | 26,20 % |
| Uudet parit / kierros | 2 094 | 2 107 | 2 130 |
| g0–g7 osuus maksuista | 8,94 % | 8,79 % | 9,14 % |

Omasta tuntemuksesta välittömästi saatu etu oli g0–g7:lle 1,52 ja muille
1,70 prosenttiyksikköä. Etu koski vain 29 %:a uuden parin avausmaksuista
(kypsässä 52 %). Koko talouden vaikutus jäi aluksi vähäiseksi: vain
noin 2,6 % vertailun kulutushankinnoista oli tällaisia avauksia.

**Seuraava askel:** pidempi parikoe vahvemmalla maineella vertailua
vastaan usealla samalla siemenellä alusta alkaen. Tarkista erityisesti
säilyvätkö elintasoetu, eriarvoisuus- ja kriisidynamiikka ja miten paljon
lisähyödystä menetetään varastojen pilaantumiseen. Mittaa lisäksi
tuotetuntemuksen kelpoisuus, syvyys ja ketjun monipuolisuus
tuoteryhmittäin. Erota jo toimineen kumppanin korvaaminen oikeasti uudesta
maksumahdollisuudesta. Ei vielä yhdistelmää, harvinaisuusbonusta eikä
varastointisäännön muutosta.

## 500 kierroksen parivertailu

[Tulokset ja maksutuotteiden poistokokeet](STANDARDIZATION_COMPARISON.md):
elintaso nousi molemmilla siemenillä, mutta pudotukset syvenivät.
Harvinaisten lisävarastojen merkitys kasvoi molemmilla kertoimilla.

Jatkokoe käynnistettiin alusta lyhyen kokeen siemenillä 2063 ja 2081,
kummassakin `control` 0,50 ja `strength` 0,75. Ei tuotetuntemusalennusta
eikä muutosta varastointiin. Sama erillinen kirjasto ja samat neljä
asetusta kuin lyhyessä alkutilakokeessa. Nämä eivät ole siitä riippumattomia
uusia toistoja. Yksi taustaprosessi vuorottelee haaroja 10 kierroksen
lohkoissa. Mittarit kirjataan joka kierros, jatkopiste viiden ja
tuotekohtainen näyte kymmenen kierroksen välein.

Hakemisto `runs/standardization_3000_30_100_500_2063_2081`:
`experiment.json` sisältää asetukset ja kirjaston tiivisteen, `runner.log`
valmiit lohkot UTC-aikoineen. Jatkaminen vain pysähtyneelle ajolle
alla olevilla ympäristöasetuksilla ja alkuperäisellä tutkimuskirjastolla
(ei uutta käännöstä). Uusi koe käynnistetään tyhjään, vielä luomattomaan
hakemistoon ilman `--resume`-valitsinta.

```powershell
& $py -u -m scripts.run_inventory_pairs runs/standardization_3000_30_100_500_2063_2081 --standardization --resume
```

## Varmennus ja toisto

Yhteensä 300 simuloitua kierrosta 12 lyhyessä haarassa, ei 300 kierroksen
yhtenäistä aikasarjaa. [Kypsä](experiment_results/transparency_mature_410.json)
10 548 834 ja [alkuvaihe](experiment_results/transparency_fresh_2063_2081.json)
12 926 367 kauppaa. Jokaisen molempien suuntien netto/brutto tarkistettiin
läpinäkyvyyttä vasten. Varastot ja hinnat olivat kierrosten lopussa
äärellisiä ja ei-negatiivisia. Kypsä vertailu nolla-alennuksella toisti
50 kierroksen alkuperäiset kaupparivit, mittarit, varastot ja tuotekohtaisen
TCE:n täsmälleen. Tyhjästä historiasta oma tuntemus ja vertailu tuottivat
saman ensimmäisen kierroksen kauppalokin. [73 Python-testiä](experiment_results/transparency_trial_tests.xml)
ja 4 Rust-testiä läpäisty. Rustissa tarkistettiin mm. puuttuvan yhteyden
tarjouksen avautuminen sekä suoralla että pakatulla haulla. Mittauskirjaston
tunniste on JSON:n `build`-kentässä. Tuotantokirjastoa ei asenneta.

Käytä tyhjiä kohdehakemistoja. Kypsä koe edellyttää paikallisia
[aiempia tallennuksia ja lokeja](EQUAL_COST_LIQUIDITY.md). Uudet alkutilat
voi ajaa ilman niitä. Ajojen kierrosrivit ja kauppalokien tiivisteet jäävät
`runs`-hakemistoihin, yhteenvedoissa on myös lähdetiedostojen SHA256.
`pooled` yhdistää siemenet; `seeds` säilyttää erilliset tulokset. Ikkunat
`first5`, `after5`, `last10` ja `full` menevät osin päällekkäin.

```powershell
$ErrorActionPreference='Stop'
$env:PYTHONPATH="$PWD\tmp\transparency_native;$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON=$py
$env:CARGO_BUILD_JOBS='4'
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/transparency_wheel -i $py
& $py -m zipfile -e tmp/transparency_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/transparency_native
& $py -m scripts.transparency_trial runs/transparency_mature_410 --cycles 25
& $py -u -m scripts.transparency_trial runs/transparency_fresh_2063_2081 --fresh --cycles 25 --seeds 2063 2081
& $py -m scripts.transparency_results runs/transparency_mature_410 experiment_results/transparency_mature_410.json
& $py -m scripts.transparency_results runs/transparency_fresh_2063_2081 experiment_results/transparency_fresh_2063_2081.json --fresh
cargo test --offline --manifest-path native/legacy_search/Cargo.toml --lib
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/transparency_native src' tests/test_transparency_trial.py tests/test_equal_cost.py tests/test_acceptance_joint.py tests/test_payment_positions.py tests/test_mature_payments.py tests/test_payment_access.py tests/test_inventory_circulation.py tests/test_inventory_choices.py tests/test_inventory_diversity.py tests/test_inventory_pairs.py --junitxml=experiment_results/transparency_trial_tests.xml
```
