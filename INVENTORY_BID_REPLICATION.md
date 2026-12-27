# Varasto-oston hintaraja: kaksi uutta siemenparia

**Suositus:** käytä omaan myyntirajaan sidottua varasto-oston rajaa
seuraavien tutkimusajojen vertailukohtana. Säilytä v2 kontrollina.
Peruste on toimijan omien arvostusten johdonmukaisuus, ei korkea
elintaso tai ennalta haluttu raha. Tuotannon oletuksia ei muutettu.

## Koe

Ennen ajoa valittiin siemenet 2039 ja 2053. Kummallakin kaksi ajoa
alusta, 3 000 agenttia, 30 tuotetta, 100 tuttavapaikkaa, kaikki
aktiivisia, 500 kierrosta. Molemmissa tarkat varastot ja TCE (f64),
optimoitu Rust-kori ja uudelleenhaku jokaisen kaupan jälkeen. Ei
kauppamuistia. Sama kirjasto, agenttijärjestys ja muut asetukset.

* **v2:** edestakaisen vaihdon esto, ei varasto-oston hintarajaa.
* **Raja:** ei erillistä estoa. Vuorossa olevan agentin varasto-oston
  enimmäishinta on pienempi hänen omasta osto- ja myyntirajastaan.
  Välitön kulutus ja neuvotteluvaran puolitus eivät muutu.

[Siemen 2009](INVENTORY_BID_COMPARISON.md) on alkuperäinen havainto, ei
kolmas uusi testi. Sen kolmen ensimmäisen kierroksen 78 mittarikenttää
täsmäsivät kummassakin haarassa uudella koonnilla. Koko alkuperäinen
analyysi toistui tallenteista muuttumattomana. Uusissa ajoissa saatiin
kaikki 2 000 mittaririviä ja 200 tuoteotosta. [Asetukset, tiivisteet,
aikajaksot ja parierot](experiment_results/inventory_bid_pairs.json).
Kierrokset eivät ole toisistaan riippumattomia havaintoja.

## Elintaso

Ero on suhteessa saman siemenen v2:een. Elintaso kuvaa saavutettua
kulutusmäärää suhteessa perustarpeeseen. Kiinteä kori kuvaa heikoimmin
täyttyvää tuotekohtaista suhdetta. Nämä eivät mittaa samaa asiaa.

| Siemen | Elintaso 1–500: v2 / raja | Ero | Elintaso 401–500: v2 / raja | Ero | Kiinteän korin ero 401–500 |
|---|---:|---:|---:|---:|---:|
| 2009, alkuperäinen | 11,09 / 12,33 | +11,2 % | 15,37 / 15,99 | +4,0 % | −6,1 % |
| 2039 | 10,96 / 11,55 | +5,4 % | 14,45 / 16,01 | +10,8 % | +8,1 % |
| 2053 | 11,35 / 12,32 | +8,6 % | 15,66 / 16,18 | +3,3 % | +7,7 % |

Kahden uuden parin suhteellisten erojen painottamaton keskiarvo oli
+7,0 % koko ajolta. Kummassakin myös kunkin sadan kierroksen keskiarvo
oli suurempi rajalla. Alkuperäisen havainnon kiinteän korin heikkeneminen
ei toistunut. Näin pienestä toistomäärästä ei voi päätellä yleistä
vaikutuskokoa.

| Kierrokset 401–500 | 2039 v2 | 2039 raja | 2053 v2 | 2053 raja |
|---|---:|---:|---:|---:|
| Mediaani | 11,35 | 12,13 | 11,80 | 12,15 |
| P10 | 3,87 | 3,98 | 3,85 | 3,85 |
| P90 | 27,69 | 31,11 | 30,60 | 32,07 |
| Elintason Gini | 0,402 | 0,420 | 0,423 | 0,426 |
| Odotuksista jääneitä | 7,04 % | 8,21 % | 7,49 % | 8,18 % |
| Kiinteä kori | 1,535 | 1,660 | 1,531 | 1,648 |
| Tuotanto, milj. yks./kierros | 521,5 | 572,8 | 566,9 | 581,0 |
| Kauppoja/kierros | 71 583 | 71 513 | 71 828 | 71 073 |
| TCE/tuotannon arvo | 29,88 % | 30,02 % | 30,64 % | 29,93 % |
| Pilaantuminen/tuotannon arvo | 2,62 % | 2,61 % | 2,25 % | 2,95 % |

TCE ja pilaantuminen ovat ajanjakson summien suhteita. Muut luvut ovat
kierrosmittarien keskiarvoja. Mediaani nousi, mutta P10 muuttui vain
+2,9 % ja −0,14 %. Yläpäähän syntyi suurempi etu. Gini ja odotusvaje
kasvoivat lopussa kaikissa kolmessa parissa. Kyse ei ole kaikkien
tasaisesta vaurastumisesta eikä pysyvästi pienemmästä kitkasta.

## Lasku ja toipuminen

Syvin lasku tähänastisesta huipusta, 10 kierroksen taaksepäin katsova
elintason keskiarvo. Luvut ovat ikkunoiden viimeisiä kierroksia.
Palautuminen tarkoittaa ensimmäistä paluuta vähintään huipputasolle.
Viimeinen sarake etsii huipun ja pohjan vain kierroksilta 201–500.

| Siemen ja sääntö | Huippu | Pohja | Lasku | Palautui | Lasku 201–500 |
|---|---:|---:|---:|---:|---:|
| 2009 v2 | 102 | 122 | 27,4 % | 166 | 13,5 % |
| 2009 raja | 368 | 416 | 10,8 % | 452 | 10,8 % |
| 2039 v2 | 117 | 147 | 28,1 % | 210 | 9,4 % |
| 2039 raja | 125 | 150 | 22,3 % | 187 | 13,6 % |
| 2053 v2 | 96 | 115 | 39,5 % | 193 | 13,6 % |
| 2053 raja | 401 | 430 | 16,0 % | ei vielä | 16,0 % |

V2:n pahin pudotus osui aina varhaiseen kasvuun. Rajalla koko ajon
suurin lasku pieneni, mutta kummassakin uudessa parissa **myöhäisempi**
lasku oli syvempi. Siemenellä 2053 raja palautui pohjan 14,70 jälkeen
tasolle 17,20, alle huipun 17,49. V2:n myöhempi pohja osui samassa
parissa viimeiselle kierrokselle. Tämä ei osoita pysyvää taantumaa,
säännöllistä jaksollisuutta eikä sitä, että raja yleisesti vakauttaisi
taloutta.

## Välitys ja raha

| Mittari | 2039 v2 | 2039 raja | 2053 v2 | 2053 raja |
|---|---:|---:|---:|---:|
| G0–g7 kierto-osuus 41–60 | 56,44 % | 35,19 % | 57,03 % | 33,58 % |
| G0–g7 kierto-osuus 401–500 | 10,00 % | 9,42 % | 9,71 % | 8,68 % |
| G0–g7 arvopainotettu kauppiasosuus 401–500 | 9,29 % | 8,48 % | 8,78 % | 8,21 % |
| Kauppiasrooleja, 10 loppuotosta | 19 669 | 18 918 | 19 799 | 19 325 |
| G0–g2 kierto-osuus, 10 loppuotosta | 3,57 % | 3,56 % | 3,75 % | 3,21 % |

Kauppiasroolit ovat agentti-tuotepareja, eivät eri henkilöitä. Otokset
ovat kierroksilta 410, 420, ..., 500. Harvinainen tuote ei johtanut
yhdessäkään näistä 40 otoksesta. Hintarajalla kärjessä oli keskimäärin
g23 ja g25. Välitys jatkui, vaikka kauppiasrooleja oli hieman vähemmän.

Kierroksilla 41–60 rajalla varastovaihdon volyymi pieneni 32,0 ja
31,4 %, TCE:n osuus tuotannon arvosta laski 4,33 ja 3,99 prosenttiyksikköä
ja elintaso nousi 39,6 ja 41,5 % v2:een nähden. Alkuvaiheen vahva
kiertosignaali ei siis yksin kerro toimivasta rahasta. [Kiertomittari](src/emergent_money/analytics.py#L242)
yhdistää muun muassa kitkaa, vaihtovirtoja, varastoja ja verkoston
laajuutta. Se ei ole osuus kaikesta vaihdannasta eikä tunnista motiivia.

## Koettu hyöty

[Kauppatarkistus](experiment_results/inventory_bid_pairs_replay.json)
uusittiin kummallakin siemenellä ja säännöllä kierroksille 41, 151,
301 ja 491. Kaikkien 16 uusinnan mittarit vastasivat tallennettuja.
Vaiheittaisen toiston loppuvarastot vastasivat optimoidun kierroksen
varastoja ja molempien kauppasuuntien kitka täsmäsi tuotekohtaiseen
kirjanpitoon. Tarkastettiin 1 377 688 kauppaa neljän ajon 155 120 263
kaupasta. Tarkistuskierroksia ei arvottu: varhainen poikkeusvaihe on
vahvasti edustettuna. Lukuja ei pidä yleistää koko ajon osuuksiksi.

| Tarkistus, molemmat uudet siemenet yhteensä | v2 | Raja |
|---|---:|---:|
| Kaikki tarkistetut kaupat | 723 449 | 654 239 |
| Ei-positiivinen hyöty jommallekummalle päätösrajoilla kitkan jälkeen | 0 | 0 |
| Poikkeama neuvotteluvaran puolivälistä | 0 | 0 |
| Varastokauppoja | 677 102 | 591 470 |
| Aloittajan myyntirajoilla negatiivisia varastokauppoja | 61 327 | 0 |
| Kauppaa tehneitä varastovuoroja | 23 885 | 23 875 |
| Koko varastovuoron arvonmuutos negatiivinen aloittajan myyntirajoilla | 2 332 | 0 |
| Koko varastovuoro: ei mitään lisää ja jotakin vähemmän | 0 | 0 |
| Kolmen kaupan kiertoikkunoita | 14 970 | 578 |
| Näistä ei mitään lisää ja jotakin vähemmän | 10 159 | 0 |
| Yritysrajaan osuneita varastovuoroja | 1 | 0 |

Yksittäisen kaupan kannattavuus ja koko vuoron kannattavuus ovat eri
testejä. V2:ssa voi olla järkevää ostaa omalla ostorajalla mutta
myydä sama tavara hetkeä myöhemmin tätä halvemmalla. Myyntirajoilla
arvotettu pudotus ei yksin ole fyysinen tappio. Vahvempi näyttö on
kolmen peräkkäisen toteutuneen kaupan jakso, jossa yhdestäkään
tuotteesta ei jää lisää ja ainakin yhtä on vähemmän (toleranssi
10⁻⁸ yksikköä). Tällaisia jaksoja löytyi v2:sta, vaikka koko vuoroon
sisältyi myös muita hyödyllisiä vaihtoja. Raja ei kiellä kolmiokauppaa.
Se sitoo vapaan lisäerän tarjouksen hintaan, jonka toimija itse juuri
nyt hyväksyisi myydessään sitä. Tämä ei takaa tulevaa jälleenmyyntituloa.

V2:n 2 332:sta myyntirajoilla tappiollisesta vuorosta 2 152 osui
kierrokselle 41 (36,0 % sen kaupallisista varastovuoroista). Kolmella
myöhemmällä tarkistuskierroksella osuus oli yhteensä 1,0 %. Myös
yritysraja osui kerran juuri kierrokselle 41, siemenellä 2053.

### Selittääkö kitka kiertosignaalin?

Kierroksella 41 v2:n tappiollisista kolmioikkunoista vähintään yksi
harvinainen tuote oli mukana 1 982:ssa 3 856:sta (2039) ja 4 840:ssä
6 239:stä (2053). Ikkunat voivat olla päällekkäisiä. Näihin tappiollisiin
ikkunoihin kuului 5 546 ja 7 708 eri kauppaa. Niiden kitka vähennettiin
tuotteittain vain kerran kauppaa kohden ja kiertomittari laskettiin
uudelleen kaikkien muiden tietojen pysyessä muuttumattomina.

| Kierros 41 | v2 | v2 ilman näiden kauppojen kitkaa mittarissa | Raja |
|---|---:|---:|---:|
| 2039 | 57,31 % | 57,03 % | 33,00 % |
| 2053 | 57,93 % | 57,74 % | 33,44 % |

Suora mittarivaikutus oli vain −0,27 ja −0,19 prosenttiyksikköä noin
24 prosenttiyksikön erosta. Laskelma ei poista kauppoja historiasta,
niiden vaikutusta varastoihin tai oppimiseen eikä muita mahdollisia
silmukoita. Eroa ei voi selittää pelkästään tunnistettujen kolmioiden
kitkan suoralla painolla.

### Sama lähtötila, eri sääntö

[Täydentävä vastakoe](experiment_results/inventory_bid_pairs_cross.json):
jokaisesta neljästä kierroksen 40 tallennuksesta laskettiin kierros 41
molemmilla säännöillä. Oman säännön toisto vastasi aina tallennettuja
mittareita. Sarakkeet näyttävät harvinaisten kierto-osuuden.

| Siemen | Kierrokset 1–40 | Kierros 41 v2 | Kierros 41 raja | Ero, prosenttiyksikköä |
|---|---|---:|---:|---:|
| 2039 | v2 | 57,31 % | 58,22 % | +0,92 |
| 2053 | v2 | 57,93 % | 58,94 % | +1,01 |
| 2039 | raja | 45,23 % | 33,00 % | −12,23 |
| 2053 | raja | 45,75 % | 33,44 % | −12,31 |

Säännön välitön vaikutus vaihtoi merkkiä lähtötilan mukaan. Raja ei
siis yksinään välittömästi syrjäytä harvinaisia tuotteita. Kierroksella
41 v2-historian jälkeen harvinaisten keskimääräinen varasto vastasi
noin 39–41-kertaista kulutustarvetta, rajahistorian jälkeen noin
9–11-kertaista. Viimeaikainen vaihtovirta suhteessa tarpeeseen oli
vastaavasti noin 93–108 ja 12–20. Verkoston kattavuus oli kummassakin
käytännössä 100 %. Pelkkä tieto jonkin tuotteen käytöstä ei erota näitä
tiloja. Luvut ovat tuotekohtaisten suhteiden keskiarvoja, eivät päiviä.

Kierto-osuus riippuu myös muista tuotteista. Esimerkiksi siemenellä
2039 jatkuvan rajan kierroksella 41 harvinaisten keskimääräinen
kiertopiste oli 0,733 ja muiden 0,541. Jatkuvalla v2:lla vastaavat
luvut olivat 0,603 ja 0,163. Harvinaisten suhteellinen etumatka
pieneni ennen kaikkea muiden pisteiden nousun takia. Pisteet skaalataan
kunkin kierroksen sisällä: näistä ei voi päätellä absoluuttisen
maksuvälinekäytön kasvua. Arvopainotettu kauppiasmittari ja suhteelliset
vaihtovirrat on luettava rinnalla.

### Milloin ero syntyy?

Tuoteotoksista (JSON: `product_path`) nähdään, että ero on suuri jo
ennen kierroksen 41 tarkistusta. Alla kahden uuden siemenen vaihteluvälit
harvinaisille tuotteille. Virta ja varasto ovat tuotekohtaisten
tarpeeseen suhteutettujen lukujen keskiarvoja. Nimittäjä muuttuu
elintason ja kulutuskorin mukana, joten nämä eivät ole fyysisiä määriä.

| Kierros | Virta v2 | Virta raja | Varasto v2 | Varasto raja | Kierto-osuus v2 / raja |
|---|---:|---:|---:|---:|---:|
| 20 | 6,09–6,10 | 5,29–5,35 | 3,99–4,08 | 3,72 | 32,7 % / 31,8–32,1 % |
| 30 | 18,33–18,82 | 7,84–7,94 | 8,06–8,24 | 6,17–6,18 | 45,6–46,7 % / 33,0–33,1 % |
| 40 | 94,52–94,91 | 12,01 | 34,92–35,00 | 9,89–10,24 | 56,8–57,6 % / 32,9–33,6 % |
| 50 | 131,40–146,19 | 14,99–16,11 | 82,92–88,93 | 12,85–12,95 | 60,3–61,4 % / 34,6–36,8 % |
| 150 | 8,84–8,91 | 8,06–8,59 | 10,81–12,29 | 10,53–11,07 | 19,2–20,7 % / 17,7–18,8 % |

Ensimmäinen suuri ero näkyy otoksissa 20 ja 30 välissä. V2:n piikki
purkautuu, eikä myöhemmillä kierroksilla kumpikaan sääntö tuota pysyvää
harvinaisen rahan ylivaltaa. Seuraava mekanismikoe kannattaa rajata
kierroksiin 20–50 ja erottaa toistuvat kierrot saman toimijan sisällä
eri toimijoille jatkuvasta välityksestä. Erota myös määrä ja muuttuva
kulutustarve toisistaan. Pelkkä kierto-osuus ei ratkaise kysymystä.

## Toisto

Käytä [alkuperäisen kokeen erillistä Rust-koontia ja ympäristöä](INVENTORY_BID_COMPARISON.md#toisto).
Kokeessa käytettiin hakemistoa `runs/inventory_pairs_3000_30_100_2039_2053`.
Alla on eri nimi toistoa varten. Yksi Idle-prosessi, kahdeksan
Rayon-työntekijää, rajattu AwakeGuard. Vuorottelu 10 kierroksen välein,
tarkistustallennus 5 kierroksen välein. Tiedosto `pause` juurihakemistossa
keskeyttää jakson jälkeen. Kun prosessi on päättynyt, poista merkki ja
anna samalle ajurille `--resume` samalla hakemistolla ja koonnilla.

```powershell
$pairs = 'runs/inventory_pairs_repeat'
$env:PYTHONPATH='tmp/inventory_bid_native;src'
$env:OPENBLAS_NUM_THREADS='1'
& $py -u scripts/run_inventory_pairs.py $pairs
& $py scripts/analyze_inventory_pairs.py $pairs tmp/pairs.json
& $py scripts/verify_inventory_bids.py tmp/pairs_replay.json --pairs $pairs
& $py scripts/cross_inventory_pairs.py $pairs tmp/pairs_cross.json
& $py -m pytest -q -o 'pythonpath=tmp/inventory_bid_native src' tests/test_inventory_pairs.py tests/test_stock_reversals.py
```

[171 kohdennettua testiä](experiment_results/inventory_bid_pairs_tests.xml):
alkuperäisen kokeen testijoukko sekä `tests/test_inventory_pairs.py`.

Neljä ajoa yhteensä noin 1 h 41 min. Kymmenen kierroksen lohkojen
raportoitu aika jaettuna kierroksilla oli v2:lla 2,62 s ja rajalla
3,24 s (+24 %). Mittaus sisältää mittarit ja tarkistustallennukset,
ei lohkojen välistä latausta eikä erillisiä tuoteotoksia. Säännöt
synnyttävät eri työmäärän; tämä ei ole vakioidun tilan nopeusvertailu.
