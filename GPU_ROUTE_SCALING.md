# Rinnakkaisuus ja maksujen kirjanpito | 28.12.2026

[Verkon vaikutus](GPU_GROUP_HEADROOM.md) |
[Kalenteri ja tarjoukset](GPU_CALENDAR_AND_QUOTES.md) |
[Tiivis muisti ja isommat lohkot](GPU_HISTORY_SCALING.md) |
[Rahan määritelmä](GPU_MONEY.md) |
[Vuodenvaihteen ohjelma](GPU_YEAR_END.md)

**Väkiluvun lisääminen ei yksin nopeuta laskentaa henkilöä kohden.**
Kun aktiivisia tuttavia on 100, leveämpi ryhmä voi käyttää hyväksi
sitä, että ostajat hakeutuvat harvemmin samojen vastapuolten luo.
Samalla GPU tarvitsee tilaa useamman ostajan tarjouksille. Kokeissa
ratkaistiin yksi muistipullonkaula säilyttäen täysi rahakirjanpito.
Miljoonan henkilön taloutta ei ajettu.

## Sama työ vai eri työ?

Kaikki ajat tässä dokumentissa: RTX 4090 Laptop, Idle, G60 Both,
siemen 2161, 100 tuotetta, 100 aktiivista suunnattua tuttavapaikkaa,
8 sivua, täydet osto- ja varastovaiheet, kymmenen peräkkäistä päivää.
Mukana markkinapäätös, tavanomainen päivittäinen tilan vienti, päivittäiset
rahamittarit ja reittikirjan sulkeminen kymmenennen päivän lopussa.
Ei palautusta, muistivarausten rakentamista, levytallennusta,
dashboardia eikä 500 päivän välein laskettavaa verkkoanalyysia.
Aika on koko jakso jaettuna kymmenellä. Älä vertaa suoraan torniin.

- 10 000 ja 20 000 ovat erikseen kehittyneitä paikallisia talouksia.
  Vertailut lähtevät kierroksen 3 000 **lopusta**.
- 40 000 ja 100 000 ovat [kuormitusverkkoja](scripts/gpu_lift_fixture.py):
  2 ja 5 kopiota 20 000:n tilasta. Osoitteita siirretään kopioiden
  välillä säilyttäen valintojen määrät; tuttavuus ei muutu pakollisesti
  vastavuoroiseksi. Ei uusia itsenäisiä taloushistoriallisia havaintoja.
- Saman leveyden vertailuissa aloituskalenteri tarkistetaan, jos tilaa
  käsitellään kahdella tavalla. Samasta tilasta uudelleen aloitettaessa
  samalle kauppiaalle saapuvat ostajat voivat päästä palveltaviksi eri
  järjestyksessä. Siksi pelkkä kahden erillisen ajon tulosten läheisyys
  ei kelpaa kirjanpidon tarkistukseksi.
- Kaikissa vertailuissa molemmat osapuolet ovat mukana, myös kun vain
  toinen on valinnut tuttavuuden. Alkuperäisen lukituksen jälkeen
  kerätyt mittarit eivät ohjaa valintoja.

## Mitä suurempi ryhmä säästi?

| Koe | Raja | Ryhmiä / päivä | Vanhentuneita / 100 kauppaa | Kauppoja / päivä | s / päivä |
|---|---:|---:|---:|---:|---:|
| [40k, pitkä tallenne](experiment_results/gpu_route_load_40a.json) | 512 | 97,25 | 3,97 | 3 276 391 | 2,364 |
| Sama | 2 048 | 33,75 | 12,69 | 3 280 429 | 1,762 |
| [100k, tiivis tallenne](experiment_results/gpu_route_load_ticket100.json) | 512 | 213,25 | 1,60 | 8 193 751 | 5,707 |
| Sama | 2 048 | 65,65 | 6,46 | 8 203 853 | 4,163 |

Kummassakin neljä jaksoa (512, 2 048, 2 048, 512), kaksi eri asetusparia
eri ajoittamisjärjestyksessä, **ei** neljää siementä. Säästö 25,5 % ja
27,1 %. 100 000:lla jälkimmäinen tarkoittaa 1,37-kertaista läpimenoa. Samaan aikaan kauppojen
määrä muuttui noin +0,12 %. Vanhentunut tarjous tarkistetaan ja tarvittaessa
haku tehdään uudelleen, sitä ei toteuteta väärään hintaan.

Kun sekä 40k että [100k](experiment_results/gpu_route_load_100a.json)
käyttivät **pitkää** välitallennetta ja samaa rajaa 512, aika nousi
2,364 → 5,806 sekuntiin (2,46-kertaiseksi, väkiluku 2,50-kertaiseksi).
100k:n pitkästä tallenteesta vain yksi jakso. Lyhyt ja pitkä tallenne
eivät tarkoita eri pituista talousjaksoa vaan tapahtumarivin formaattia.
Ei johdeta miljoonan ennustetta tällä yhdellä kertoimella.

## Paljonko jäi hyötyä leventämisen jälkeen?

[Toinen 100k:n koe](experiment_results/gpu_route_load_joint100.json),
sama 2 048:n raja ja tiivis kirjanpito molemmissa. Neljä jaksoa:
vertailu 41,77 s, yhdistelmä 37,32 s, yhdistelmä 37,34 s, vertailu 41,23 s.
**4,150 → 3,733 s/kierros (−10,1 %)**. Kauppamäärän ero +0,06 %.
Verrattuna edellisen erillisen testin 512:n tulokseen 5,707 s/kierros
ero oli −34,6 % eli noin 1,53-kertainen läpimeno. Tämä ei ole tornin
aika-arvio eikä vertailu vanhaan C-, Rust- tai Python-toteutukseen.
Vain yhden kopioidun lähtötilan kymmenen päivän toistot, ei yleinen
luottamusväli eikä todistus muuttumattomista suhdanteista.

Yhdistelmä laskee käyntiryhmät GPU:lla ja käyttää muuttumattomat
vastapuolitiedot uudelleen toisen kauppavaiheen alussa. Muuttuvat
varastot ja myyntimäärät luetaan uudelleen. [Tarkistus](scripts/gpu_route_load.py)
ennen ajanottoa: 20 000, 1 536, kymmenen oikeaa jatkopäivää, molempien
vaiheiden jokainen 91 100 kentän tarjouskokonaisuus verrattu alkuperäiseen
samalla tilalla (200 000 + 200 000), lisäksi kalenterit, ryhmät ja
saapuvat valinnat sekä 16 439 475 toteutunutta kauppaa. Jos tarkistus
epäonnistuu, ei ajeta suurta koetta. Varsinaisen kellotuksen aikana ei
lasketa rinnalla toista kalenteria tai toista tarjouslaskentaa.

Molemmilla haaroilla viimeisen kaupan ja päiväluennan **jälkeen** vapaa
tarjoustyötila palvelee yhden tuhannen henkilön palautuskirjaa.
409 053 184 tavua jää varaamatta, oma lisävaraus havainnoijalle
0,915 GB, kalenterille 0,084 GB. Ei päällekkäisiä kirjoittajia.
Aiempi yritys pysähtyi ennakkotarkistukseen: tarkistimen kaksi
tarjoustaulukkoa jäivät eloon. Olion vapauttaminen palautti noin
667 MB vapaata GPU-muistia. Sama ennakkotarkistus hyväksyi nyt työn.
Kalenterin omia apumuuttujia ei jaeta. Yhdistelmän kymmenen päivän
jaksosta noin 3,4 s menee reittikirjan sulkemiseen. Kalenterin
ja määrättyjen tarjoustietojen yhteiskäyttö ei poista tätä kustannusta.

## Sama kauppa, kaksi kirjanpitoa

[Alkuperäinen](scripts/parallel_lab/money_flow.py) pitää GPU:lla kymmenen
päivän kertymät henkilöittäin, tuotteittain ja erikseen kumppaneittain
sekä vastikkeittain. Oikea hyvitys palautuksesta on kunkin avaimen koko
jakson pienempi kertymä: min(Σ luovutettu, Σ saatu). Päiväkohtaisten
minimien summa voi olla nolla, vaikka tavara palaisi myöhemmin.
Reittimittari on yhä konservatiivinen alaraja; erien todellista
alkuperää tai toimijan aikomusta ei väitetä tunnetuksi.

1. [Tallennus](scripts/gpu_route_tiles.cu) säilyttää kutakin kauppaa
   kohden 32 tavua: 64 bittiä osapuolille (20+20), tuotteille (7+7)
   ja vaiheelle (1), kaksi toteutunutta nettomäärää double-muodossa,
   kaksi jo alkujaan float32-läpinäkyvyyttä. Bruttovähennykset sekä
   kitka lasketaan kuten alkuperäisessä mittarissa. Henkilötunniste
   131 072 ei enää merkitse tuotetta. Väärä tai liian suuri tunniste,
   puskurin ylivuoto ja hajautustaulukon täyttyminen ovat hylkäyksiä.
2. [Ositus](scripts/gpu_route_tiles.py): tapahtuma kirjoitetaan yhden
   kerran keskusmuistiin osapuolten lohkoparin mukaan. Kumpikin osapuoli
   saa omat kirjauksensa. Saman lohkon sisäiseen kauppaan tarvitaan yksi
   luku, lohkojen väliseen kaksi. Kunkin lohkon kirjanpito yhdistää
   saman henkilön koko historian ennen palautuksia. Kulutukseen ostettua
   tuotetta ei hyvitetä ostajan varastoon.
3. [Pitkä välitallenne](scripts/gpu_route_live.py) lukee alkuperäisen
   kauppakoneen työtaulukon, 13 double-kenttää ja yksi lippunumero
   per mahdollinen yritys. [Tiivis muoto](scripts/gpu_cash_tickets.py)
   kirjaa yrityslistaan vain hyväksytyn kaupan osoitteen ja tuttavapaikan
   yhteensä neljällä tavulla. Kirjoitus tapahtuu onnistuneen vaihdon jälkeen
   ilman vastapuolen lukkoa, ei osana pisteytystä. Molemmissa säilytetään
   10 000 yrityksen virheraja, myös pitkillä vuoroilla. Tiivis muoto muuttaa
   mittausta varten käännettyä CUDA-ydintä, ei suojattua ajuria.
4. [Kaksoiskirjaus](experiment_results/gpu_route_tiles_stream20_3000.json)
   20k: 16 425 445 kauppaa, 36 057 895 erillistä avainta, kaikki
   16 000 000 positiokenttää verrattu. [Tiivis 10k](experiment_results/gpu_route_live_ticket10.json)
   ja [tiivis 20k](experiment_results/gpu_route_live_ticket20.json):
   8 238 507 ja 16 404 092 kauppaa. Jokainen alkuperäisen tallenteen
   hyväksytty kauppa tarkistettiin **saman ajon** tiivistä versiota vasten
   myös järjestykseltään, tunnisteiltaan, nettomääriltään ja kitkakertoimiltaan.
   Kummankin osapuolen kirjausten määrä sekä käytettyjen avainten määrä
   täsmäsivät. Vertailu kattaa kahdeksan kenttää henkilö–tuote-paria kohden,
   48 päiväsarjaa ja 14 reittisuuretta jokaiselta tuotteelta. Atomisten
   liukulukusummien järjestys vaihtelee: kriteeri
   |ero| ≤ 2×10⁻⁶ + 3×10⁻¹⁰ × |vertailuarvo|. Tarkistuksen aikaa ja
   muistia ei raportoida nopeusmittauksena.

| Täysi rahamittari | GPU-muisti, GB | Aika s / päivä |
|---|---:|---:|
| [10k alkuperäinen → ositus 2 000](experiment_results/gpu_route_live_10a.json) | 3,92 → 1,49 | 0,689 → 0,702 |
| [20k alkuperäinen → ositus 2 000](experiment_results/gpu_route_live_20a.json) | 7,28 → 1,56 | 1,237 → 1,265 |
| [20k alkuperäinen → tiivis 1 000](experiment_results/gpu_route_live_ticket20.json) | 7,28 → 0,65 | 1,238 → 1,286 |

Varaus on CuPyn varauspoolin käytössä olevien tavujen lisäys havaitsijan
alustuksessa, ei koko päivän huippu, ajurin konteksti tai työmuisti.
Aikojen keskiarvot kahdesta kymmenen päivän toistosta kumpaankin suuntaan.
2 000:n ja 1 000:n kokeissa sekä lohkokoko että siirtopuskurin koko ja
tallennusmuoto muuttuivat; niistä ei voi erottaa yhden muutoksen vaikutusta.
**Pienellä väestöllä alkuperäinen säilyy ensisijaisena.** Tiivistämisen
tarkoitus on mahdollistaa suurempi väkiluku ja ryhmä, ei nopeuttaa yksinään.

## Mitä yksi miljoona edellyttäisi?

[Kuuden pitkän ajon muistitarkistus](GPU_CALENDAR_AND_QUOTES.md) pysyy
voimassa. Nykyisen päivän tilan varaus kahdeksalla sivulla ja ryhmärajalla
2 048 vaatisi turvarajalla jo 118,16 GB vapaata GPU-muistia. Miljoonan
ajanvaraus on skenaario, **ei käynnistyskelpoinen työ**. Tämä testi ei
muuta väestö-, varaustila-, levy- tai muistirajoja.

Tiivis muoto poistaa tarpeen varata koko historian hajautustaulukko
GPU:lta kymmenen päivän ajaksi. Se ei poista rahamittarin päiväkohtaisia
taulukoita eikä historian kokoa muualla. Esimerkiksi 82 kauppaa / henkilö /
päivä × 10 päivää × miljoona × 32 tavua = **26,24 GB** toteutuneita
tietueita. Kokeen varovaisempi 1 600 tapahtuman varaus vaatisi 51,2 GB
plus hakemistot ja puskurit **keskusmuistista**. Nykyisen 50,5 GB:n
isäntäkoneen turvarajan lisäksi kumpikaan määrä ei mahdu 64 GB:n
RAM-muistiin tämän ennakkosäännön mukaan. Teoreettinen toteutunut ja
varattu tila ovat eri asioita. Kahden eri osan välisessä kaupassa
kokonaissiirtoja on kolme (yksi ulos, kaksi takaisin), ei kolme
säilytettävää kopiota. 82 kaupalla siirtoja olisi enintään noin 78,7 GB
kymmeneltä päivältä pelkkiin tapahtumatietueisiin. Vältä levylle
kirjoittamista ennen vuorokausikohtaisten määrien, kirjoituskestävyyden
ja tarvittavan vapaan tilan tarkistusta.

## Toistaminen

Vain [eristetystä ympäristöstä](GPU_GROUP_HEADROOM.md#toistaminen)
yksi kerrallaan. Anna uudet tulosnimet. Tulos sisältää ajonaikaisen
koodin tarkisteet; vertailulähteet ja mittausajurit kehittyivät
vaiheittain. Windowsin tekstitiedoston laskettu raakatarkiste on
rivinvaihtoriippuvainen. Yksityisiä tiloja ja henkilöhistoriaa ei viedä
GitHubiin. Tulokset tarkistetaan [testeillä](tests/test_gpu_route_tiles.py).

~~~powershell
$a = 'runs/gpu10_money_routes_2161/gpu_0003000'
$b = 'runs/gpu20_money_routes_2161/gpu_0003000'
python -m scripts.gpu_route_tiles $b --tiles 2048 --stream --out tmp/r0.json
python -m scripts.gpu_route_live $a --tile 2000 --pairs 2 --out tmp/r1.json
python -m scripts.gpu_route_live $b --tile 2000 --pairs 2 --out tmp/r2.json
python -m scripts.gpu_route_live $a --tile 1000 --tickets --out tmp/r3.json
python -m scripts.gpu_route_live $b --tile 1000 --tickets --chunk 1048576 --pairs 2 --out tmp/r4.json
python -m scripts.gpu_route_load $b tmp/r2.json --copies 2 --widths 512 2048 2048 512 --out tmp/r5.json
python -m scripts.gpu_route_load $b tmp/r2.json --copies 5 --widths 512 --out tmp/r6.json
python -m scripts.gpu_route_load $b tmp/r4.json --copies 5 --widths 512 2048 2048 512 --tickets --chunk 1048576 --out tmp/r7.json
python -m scripts.gpu_route_load $b tmp/r4.json --copies 5 --widths 2048 2048 --tickets --chunk 1048576 --joint --out tmp/r8.json
~~~
