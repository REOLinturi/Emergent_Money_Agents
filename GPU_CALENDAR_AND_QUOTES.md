# Samat kalenterit ja tarjouskentät vähemmällä työllä | 28.12.2026

Täydennys [ryhmäleveyden mittauksiin](GPU_GROUP_HEADROOM.md).
Kaikki alla olevat ajat: RTX 4090 Laptop, yksi ajo kerrallaan, Idle,
8 Rayon-työntekijää. Laboratoriokoodia. Ei muutoksia 512:n
[vuodenvaihteen kampanjaan](GPU_YEAR_END.md), sen tarkisteisiin, hyväksyntään
tai tuotannon Rust-polkuun. Nämä eivät ole tornin nopeuksia eivätkä uusia
pitkiä talousajoja. Ryhmän leveys ja samojen kenttien nopeampi laskenta
ovat eri muutoksia: vain ensimmäinen muuttaa ryhmittelysääntöä.

## Kalenteri

Rust käy päivän permutaation läpi järjestyksessä. Jos kumpi tahansa tuntee
toisen, myöhempi ei voi saada aiemman ryhmää. Se ottaa pienimmän vapaan
ryhmänumeron. Ryhmänumero ei vielä määrää palvelujärjestystä: sama
satunnaisgeneraattori arpoo lopuksi ryhmien järjestyksen, ja leveysraja
pilkkoo ryhmät kuten ennenkin. Saapuvat yhteydet eivät muuta tuttavapiiriä.

[GPU-kokeessa](scripts/gpu_calendar_dag.cu) tuttavuus määrää riippuvuuden
arvonnassa aiemmasta myöhempään, joten syklejä ei voi syntyä.
Kaksisuuntaisen suhteen molemmat kaaret säilytetään: niiden edeltäjälaskuri
laskee kahdesti, sama ryhmänumerobitti asetetaan kahdesti. Laskentakerrokseen
pääsee vain kun kaikki aiemmat naapurit on käsitelty. GPU-kutsujen välinen
järjestys varmistaa, että kaikki edellisen kerroksen päivitykset näkyvät.
Siksi aiempien naapurien ryhmänumeroiden joukko ja pienin vapaa numero ovat
samat kuin sarjallisessa laskennassa. Kerros ei ole kaupankäyntiryhmä.
Ryhmärajoite ei luo vastavuoroisuutta, yhteistä perustarvevaihetta tai
agentin tietoon tulevia ulkopuolisia havaintoja.

[Ylärajakokeet](experiment_results/gpu_dag_changing.json): puuttuvat osoitteet,
599 ihmistä valitsee yhden, ketju 600, 127 tai 141 ryhmää vaativa turnaus
sekä kuusi virheellistä syötettä. Jos 64 ryhmänumeroa tai 512 riippuvuustasoa
ei riitä, kalenteri palautuu **kokonaisuudessaan** Rustille. Ei lyhennetä
osoitekirjoja. Virheelliset syötteet hylätään. Myös samalla GPU-taulukolla
113 kertaa muuttuva verkko (509 henkilöä, 0–100 osoitetta, lopuksi 6 108 vaihtoa)
vastasi Rustia joka kerta.

[Perustaso](experiment_results/gpu_calendar_scale.json) ja
[paritettu vertailu](experiment_results/gpu_dag_scale.json):
20 000 / 2161 / 3 000, tästä verkosta 5 ja 50 kytkettyä kopiota isompiin
kuormiin. 4 päiväarvontaa × 2 ryhmärajaa (512 ja 4 096); samat osoitteet,
ei verkon oppimista. Alla paritetun vertailun mediaanit. Mukana arvonta,
suunnattujen listojen tarkistus ja siirto GPU:lle, ryhmien muodostus,
tulosten luku CPU:lle sekä järjestäminen. Ei koeverkon rakentamista,
ensikäännöstä, erillisiä oikeellisuustarkistuksia tai yhtään talouspäätöstä.
CPU- ja GPU-järjestys vaihdettiin vuoropäivin. Jokaisen päivän ryhmänumerot,
saapuvien määrät, ryhmäkohtaiset koot ja järjestys tarkistettu. Erillisen
CPU-kokeen tiivisteet täsmäävät myös kaikissa 24 kalenterissa. Ei palautuksia.

| Väkiluku | Rust + ryhmittely | GPU + ryhmittely | Nopeussuhde | Yksittäiset parit |
|---:|---:|---:|---:|---:|
| 20 000 | 0,0160 s | 0,0072 s | 2,21× | 1,93–2,88× |
| 100 000 | 0,1111 s | 0,0200 s | 5,57× | 3,80–6,10× |
| 1 000 000 | 2,2267 s | 0,3989 s | 5,58× | 4,16–8,04× |

Miljoonan verkolla oli 285–291 riippuvuuskerrosta. Ryhmiä oli 512:n rajalla
1 970–1 971 ja 4 096:n rajalla 260–262. GPU-kalenterin nimellinen lisäbudjetti
on ([8 K + 64] N + 256 000 000) tavua eli 1,12 GB miljoonalle (K=100).
Tämä sisältää erillisen osoitetaulukon myös valmiin laitetaulukon tapauksessa.
Päivän sisällä [kytkentä](scripts/gpu_calendar_dag.py) lukee jo laitteella olevan
kirjan. Arvio 1,52 tunnin säästöstä 3 000 päivän aikana perustuu **vain**
näiden kahden mediaanin erotukseen, ei koko väestön kustannusennusteeseen.

## Tarjoustietojen kokoaminen

Yhden ryhmän sisällä omistajan tarvekauppojen ja varastokauppojen välissä
voi tapahtua tuotantoa, suorituksia ja kirjauksia. Kauppakumppani ei voi
olla saman ryhmän aloittaja. Hinnat, roolit, tarpeet, rajat ja edellisen
sulun läpinäkyvyystiedot ovat samoja: ryhmä suljetaan vasta jälkimmäisen
kauppavaiheen jälkeen. **Kaikki omistajan kentät, vastapuolen saldo ja
myyntikerrat kootaan uudelleen.** Muut kumppanikentät voidaan pitää tämän
yhden ryhmän ajan. Ei säilytystä seuraavaan ryhmään tai päivään. Jokainen
vaihtoehto on yhä mukana, sitovat kaupat ja tilanteen tarkistus samat.

[Koekytkentä](scripts/gpu_packet_probe.py) muuttaa vain paikallista käännettävää
lähdekopiota. Ennen ajoitusta alkuperäinen kernel laski samoista tiloista
saman vuoron tarjouskentät erillisiin puskureihin. Kummassakin vaiheessa
81 000 float32- ja 10 100 float64-kenttää jokaista aloittajaa kohden, myös
merkkibitit mukana. Kaikki täsmäsivät erillisillä tarkistuspäivillä.
Ryhmityskokeissa tarkistettiin myös sama päivän arvonta ja järjestys ennen
kauppoja. Ei kahden eri rinnakkaisajon bitintarkkuusväitettä: samalle
osapuolelle saapuvat kaupat voivat toteutua eri järjestyksessä.

**Rajaukset.** Erillinen yhden aloittajan testi 128/100/100, 105 päivää
siemenellä 2161: [alkukokeen](experiment_results/gpu_packet_first.json)
ja [pelkkien tarjousten](experiment_results/gpu_packet_serial20.json)
kaikissa versioissa 1 408 991 toteutunutta vaihtoa, joista 59 216
yksisuuntaisissa suhteissa. Alkuperäisen **GPU-päivän** kanssa samat
71 tilataulukkoa, historiat ja tarkistetut johdannaistiedot. Ei vertailu
sarjallisen Rust-talouden ja G60:n välillä. Leveydellä yksi ei käytetä
ryhmitystä.

Kokeiltu myös oman jaetun työkuvan käyttöä kaksoiskopion sijaan (inplace).
Se vapauttaa toisen 80 800 tavun taulukon per aloittajapaikka kokeen
ajaksi. Molemmat oli varattu ennen kokeen kytkemistä, joten ei väitettä
käynnistyksen huippumuistista. [20k/512 ristikokeessa](experiment_results/gpu_packet_cross20.json)
500/1 500/3 000 kukin 4×3 päivää, mittari ja vaiheajastus mukana:
1,354 s alkuperäinen, 1,338 pelkkä kopion poisto (ei johdonmukainen),
1,278 pelkkä vakioiden säilytys (3,4–8,4 % säästö kaikissa 12 parissa),
1,281 molemmat. Pelkkä vakioiden säilytys lyhensi varastopaketin
78,6 → 8,8 ms:iin. Laskurin siirto suoraan työtaulukosta (counts) antoi
[ensikokeessa](experiment_results/gpu_packet_first.json) 1,314 s vastaan
1,307 s yhdistetyllä menetelmällä (refresh), kaksi yhden päivän toistoa.
Ei perustetta lisämonimutkaisuudelle. Jatkoon vain vakioiden säilytys
(quotes) ja siitä erillinen kalenteri.

Erillinen [100k/2 048 vaiheajastus](experiment_results/gpu_packet_focus100.json):
3,677 → 3,380 s, varastokaupan valmistelu 389 → 50 ms, itse sen haku
2,066 → 2,082 s. 4 paria × 3 päivää, ei rahahavainnoijaa.
[20k/1 024, mittari mukana](experiment_results/gpu_packet_serial20.json)
ilman tapahtumakelloa 1,052 → 0,974 s, neljä paria × 5 päivää.

## Yhdistettynä koko päivään

Ei ylimääräisiä tapahtumakelloja. Sama avaus 20 000 / 2161 / 3 000, isommalla
kytketty viisinkertainen työkuorma kuten [leveysvertailussa](GPU_GROUP_HEADROOM.md).
Leveys pysyy neljän vaihtoehdon välillä samana kunkin kuorman sisällä.
Uusi tilan palautus ennen jokaista toistoa, neljä lohkoa vuorottelevassa
järjestyksessä. Seuraavien oikeiden päivien tila saa kehittyä; vain ensimmäisen
päivän aikataulu on lukittu haarojen välillä. Ei tekijäkoetta eri talouksilla,
vaan ajoituksen toistoja. Ei tulossarjojen riippumattomuusoletusta.
Päivä sisältää alustuksen, molemmat kauppavaiheet, tuotannon, oppimisen,
suhdevalinnat, markkinan sulun, raporttikentät ja synkronoinnin.
Ei palautusta, verkon kopiointia koekäyttöön, levytallennusta tai erillisiä
eheystarkistuksia. Mittari mukana käyttäen viiden päivän jaksoa vain 20k:ssa.

| Kuorma | Alkuperäinen | Pelkkä kalenteri | Pelkät tarjoukset | Molemmat | Säästö pareittain, molemmat |
|---|---:|---:|---:|---:|---:|
| [20k, 1 024, 4×5](experiment_results/gpu_packet_joint20.json) | 1,057 s | 1,047 s | 0,988 s | 0,977 s | 7,0–8,4 % |
| [100k, 2 048, 4×3](experiment_results/gpu_packet_joint100.json) | 3,690 s | 3,596 s | 3,365 s | 3,240 s | 11,2–12,9 % |

100k:n yhdistelmässä hyväksyttiin 8 241 186 kauppaa päivää kohden,
alkuperäisessä 8 237 585 (+0,044 %). Vanhentuneita tarjouksia 535 967
vs. 533 542. 20k:n kalenterin oma noin prosentin hyöty jäi vaihtelun sisään.
100k:n pelkkä kalenteri säästi joka parissa (1,7–3,1 %). Kokonaissäästön
**ei** oleteta kertautuvan suoraan miljoonan laskentaan, eikä tätä pidä
kertoa suoraan aiemmilla nopeutuskertoimilla. Samoista syistä ei luvata
pitkän aikavälin ilmiövastaavuutta. Nykyinen 10 000 yrityksen raja ja
[keskeytysriski](GPU_SETTLEMENT_DIAGNOSIS.md) ovat ennallaan.

## Mitä miljoona tarvitsee?

[Kuusi valmistunutta paikallista sarjaa](experiment_results/gpu_memory_verified.json):
10k/2161–2165 sekä 20k/2161, kaikki 18 000 päivää ja 36 tallenteen
sivulaskurien tarkistus. Yksi osoite tarvitsee enintään 2 × 100 laskuria,
16 laskuria/sivu. Varataan yhteinen sivuvaranto, ei kiinteää määrää
henkilöä tai hänen tuttavaansa kohden. Päivän sisällä sivuja vain lisätään.
Päivän sulkiessa jokainen voi vapauttaa enintään yhden osoitteen eli
13 sivua. Siksi ennen vapautuksia sivuja on enintään päivän loppuluku
+ 13 × väkiluku. Viimeiset tarkistusluvut eivät yksinään riittäisi.

Suurin päivän lopussa mitattu käyttö oli 4,824115 sivua listapaikkaa
kohden (10k/2165 päivä 513), päivänsisäisen huipun yläraja 4,954115.
Kuusi sivua keskimäärin olisi riittänyt **näiden havaittujen polkujen**
kaikkien osoitteiden käsittelyyn. Se ei ole todistus miljoonan väestöstä.
[Budjettitarkistus](scripts/gpu_memory_envelope.py), 1 M ja leveys 2 048:
8 sivua vaatii nykyisellä turvarajalla 118,16 GB vapaata GPU-muistia.
6 sivuakin vaatii 99,68 GB, uuden kalenterin laskennallinen lisäbudjetti
1,12 GB. Työmuistin ennakkovaatimus erikseen 50,5 GB. Levyn nykyinen
turvaraja 6 sivulla ja 500 välein olisi noin 758 GB ennen rahamittaria.
Kaikki GB ovat desimaalilukuja. Ei muutoksia sivumäärään tai tarkistuksiin.
Nykyinen ohjelma rajoittaa väestön 100 000:een.

Tarkka 10 päivän rahareittikirjanpito ei mahdu edelliseen arvioon.
Varauskaava 2^34 paikkaa × 24 tavua + muut taulukot olisi 433 GB
**lisää** 1 M / 2 048:lla. Lisäksi nykyinen kumppanikoodaus käyttää
17 bittiä ja paikkojen lukumäärä välitetään yhtenä int32-lukuna.
Nyt mitattujen 4 397–4 414 käytetyn avaimen per henkilö perusteella
miljoonalla jo itse täytetyt tietueet olisivat vastaavilla osuuksilla
noin 106 GB ilman väljyyttä. Pelkkä kapasiteetin uudelleenmitoitus ei riitä.
Seuranta on passiivinen: tietueet voidaan periaatteessa käsitellä
ulkopuolisina osina, mutta saman kymmenen päivän **kaikkien** tapahtumien
saman avaimen lähetys- ja vastaanottokertymät on yhdistettävä ennen
minimiä. Päiväkohtaisia minimejä ei saa summata. Resurssien ylittyessä
mittaus hylätään, ei tiputeta harvinaisia osoitteita hiljaisesti.

## Toistaminen

Käytä [laboratorion ympäristöä](GPU_GROUP_HEADROOM.md#toistaminen)
ja vapaan levyn tarkistusta. Ei kilpailevia ajoja. Anna uusi tulosnimi.
Täysimittaiset lähtötilat ja henkilöiden yksityinen data eivät ole Gitissä.
Ajurista lisättiin ensin quotes ja sitten kalenterituki; tiedostotiivisteet
eroavat vaiheittain. Jokainen raportin CUDA-ydin on rakennettavissa samalla
lähdetiivisteellä. [Testit](tests/test_gpu_packet_probe.py) tarkistavat
kuormituskokeiden ytimet, kauppamäärät ja aloituskalenterit ilman GPU:ta.

~~~powershell
$r = 'runs/gpu20_money_routes_2161'
$end = "$r/gpu_0003000"
python -m scripts.gpu_calendar_timing $end --out tmp/gpu_calendar_scale.json
python -m scripts.gpu_calendar_dag $end --out tmp/gpu_dag_scale.json
python -m scripts.gpu_calendar_dag $end --copies 1 --repeats 1 --widths 1024 --out tmp/gpu_dag_changing.json
python -m scripts.gpu_packet_probe $end --serial --profile --money --days 1 --repeats 2 --out tmp/gpu_packet_first.json
python -m scripts.gpu_packet_probe "$r/gpu_0000500" "$r/gpu_0001500" $end --profile --money --arms original quotes inplace refresh --days 3 --repeats 4 --out tmp/gpu_packet_cross20.json
python -m scripts.gpu_packet_probe $end --serial --money --width 1024 --arms original quotes --days 5 --repeats 4 --out tmp/gpu_packet_serial20.json
python -m scripts.gpu_packet_probe $end --width 2048 --copies 5 --arms original quotes --days 3 --repeats 4 --profile --out tmp/gpu_packet_focus100.json
python -m scripts.gpu_packet_probe $end --money --width 1024 --arms original quotes calendar joint --days 5 --repeats 4 --out tmp/gpu_packet_joint20.json
python -m scripts.gpu_packet_probe $end --width 2048 --copies 5 --arms original quotes calendar joint --days 3 --repeats 4 --out tmp/gpu_packet_joint100.json
python -m scripts.gpu_memory_envelope runs/gpu10_money_routes_2161 runs/gpu10_money_routes_2162 runs/gpu10_money_routes_2163 runs/gpu10_money_routes_2164 runs/gpu10_money_routes_2165 runs/gpu20_money_routes_2161 --out tmp/gpu_memory_verified.json
~~~

Käytännön seuraava vertailu erikseen sovitulla koereitillä olisi tornin
aidon 100k-talouden 512- ja 2 048-leveydet sekä kummankin alkuperäinen
ja nopeutettu ajuri. Pidä ensin mittarit samoina kummallakin puolella;
tutki uusi mittausmuoto erikseen. Ei tarvetta muuttaa tilattuja vertailuja.
