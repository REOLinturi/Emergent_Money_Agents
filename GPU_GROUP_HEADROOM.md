# Voiko väkiluvun kasvu nopeuttaa yhtä agenttia? | 28.12.2026

**Voi, jos ajo osaa käyttää lisää rinnakkaisuutta.** Samalla ryhmärajalla
laskenta-aika kasvoi jo lähes väkiluvun suhteessa. Kun väljempää verkkoa
käytettiin ryhmän leventämiseen, samalla GPU:lla saatiin lisähyötyä.
Tämä ei ole lupaus miljoonan hengen tuotantoajosta eikä peruste vaihtaa
[vuodenvaihteen vertailun](GPU_YEAR_END.md) asetuksia.

[Jatkokokeet: saman järjestyksen GPU-kalenteri ja yhtäpitävät tarjouskentät](GPU_CALENDAR_AND_QUOTES.md)
sekä kuuden toteutuneen ajon päivänsisäisten sivumäärien ylärajat.
[Lisävertailu: täysi rahareittikirjanpito, 40k ja 100k](GPU_ROUTE_SCALING.md)
sisältää myös kymmenen päivän palautusten käsittelyn ja tarkistukset.

## Kolme eri kysymystä

1. **Voiko useampi aloittaa yhtä aikaa?** Aloittajat jaetaan siten, ettei
   ryhmän sisällä ole suoraa tuttavuutta kumpaankaan suuntaan. A:n osoitekirjan
   merkintä B:stä riittää erottamaan A:n ja B:n kalenterissa. Se ei lisää
   A:ta B:n kirjaan. Molemmat saavat tuntea C:n. Ostajan oman haun aikana
   vastapuolen tilanne tarkistetaan kaupan hetkellä. Muuttunut tilanne voi
   vaatia uuden haun. Ryhmän leveys tarkoittaa ylärajaa, ei sitä että GPU
   ajaisi kaikki nämä lohkot fyysisesti yhtä aikaa.
2. **Voiko laite laskea nämä tehtävät nopeammin?** Aloittajan molemmat
   kauppavaiheet käyttävät kukin 128 säikeen lohkoa. Pieni ryhmä voi jättää
   laskentayksiköitä tyhjäksi lopussa, kun viimeiset pitkät ostoslistat
   ratkaistaan. Leveämpi ryhmä tarjoaa lisää työtä ja vähentää vaiheiden
   välisiä odotuksia, mutta kokonaismäärä ei katoa. Erityisesti vääräksi
   osoittautuneen tarjouksen uusintahaku vie aikaa.
3. **Vastaako tulos taloudellisesti referenssiä?** Isompi ryhmä muuttaa
   rinnakkaisten asiakkaiden palvelujärjestystä. Säilytettiin omat 100
   aktiivista osoitetta, 100 tuotetta, molemmat kauppavaiheet, oikeasti
   sitovat kahdenväliset vaihdot ja kaikki turvarajat. Ei lisätty yleistä
   tarvebarrieria. Kokeet eivät korvaa 3 000 kierroksen monisiemenistä
   rahavirta-, suhdanne-, hyvinvointi- ja jakaumatarkistusta.

## Verkon sallima leveys

[Oikeat osoitteet](experiment_results/gpu_group_headroom_real.json):
10 000 ja 20 000, siemen 2161, päivien 500, 1 500 ja 3 000 loput sekä
10 000:n neljän muun siemenen loput. Kalenteri on aina **seuraavan**
päivän kalenteri. 10 000:lla havaittiin 33–34 ryhmää kaikilla rajoilla
512–2 048. 20 000:lla raja 512 antoi 56–58 ryhmää, raja 1 024 antoi
33–34. Verkko, ei pelkkä laiteraja, määrää mahdolliset samanaikaiset
aloittajat. Luvut koskevat nykyistä ahnetta ryhmäjakoa, eivät sen
teoreettista optimia.

[Kuormitusverkot](experiment_results/gpu_group_headroom_lift20.json):
20 000 / 2161 / 3 000, jokaisesta henkilöstä yhtä monta kopiota.
Saman kaaren kopiot ohjataan eri vastapuolikopioihin vakiosiirrolla,
vastavuoroinen kaari saa käänteisen siirron. Siten kunkin henkilön sisään
tulevien kontaktien määrä säilyy, vaikka kaikki tutut eivät tunne takaisin.
Solmukohdat eivät voi kasvaa alkuperäistä suuremmiksi. Tämä on nimenomainen
rajoitus, ei havainto kasvavan väestön omasta verkonmuodostuksesta.

| Väestö | Ryhmäraja | Ryhmiä | Toteutuva keskileveys | Yhteiseen osoitteeseen viittaavat listapaikat |
|---:|---:|---:|---:|---:|
| 100 000 | 512 | 212 | 472 | 40,34 % |
| 200 000 | 512 | 407 | 491 | 23,24 % |
| 500 000 | 512 | 993 | 504 | 10,17 % |
| 1 000 000 | 512 | 1 970 | 508 | 5,24 % |
| 1 000 000 | 2 048 | 507 | 1 972 | 19,17 % |
| 1 000 000 | 4 096 | 262 | 3 817 | 34,16 % |

Viimeinen sarake laskee niiden listapaikkojen osuuden, joiden osoitetta
myös joku toinen saman ryhmän aloittaja käyttää listallaan. Se ei ole
toteutuneiden lukitusten tai vanhentuneiden tarjousten määrä.
Yhden ryhmän d samaan osoitteeseen osoittavaa paikkaa tuottavat d(d−1)/2
yhteistä osoiteparia, mutta vain yhden eri osoitteen. Koko verkossa
kahden eri satunnaisen henkilön yhteisten osoitteiden keskiarvo on
Σ dᵢ(dᵢ−1) / [N(N−1)], missä dᵢ on henkilön i saama valintamäärä.
Noin vakiona pysyvällä dᵢ:n jakaumalla yhden aloittajan päällekkäisyydet
ovat likimain verrannollisia ryhmäleveyden ja väestön suhteeseen.
Jos pieni joukko saa yhä suuremman osan kaikista kontakteista tai kaupoista,
tämä ei päde. Suunnattu verkko ei takaa riippumattomuutta.
Tämän taulukon yli 4 096:n jatkokokeet olivat ensin vain kalentereita.
[Erillinen yhden päivän kuormituskoe](GPU_HISTORY_SCALING.md#missä-leventäminen-lakkaa-kannattamasta)
kattaa nyt 8 192 aloittajaa. Se ei ole koko G60:n monipäiväinen laskenta.

### Oikeat verkot: pysyykö keskittyminen kurissa?

Täysien ajojen [koontitiedoissa](experiment_results/gpu_overlap_verified.json)
on HHI = Σ dᵢ² / (100 N)². Kun kullakin on 100 eri osoitetta, kahden
eri henkilön keskimääräinen yhteisten osoitteiden määrä on täsmälleen
[(100 N)² HHI − 100 N] / [N(N−1)]. Tämä ei edellytä riippumattomuutta
eikä vastavuoroisuutta. [Laskenta](scripts/gpu_overlap_projection.py)
palauttaa kokonaislukumomentin; [testi](tests/test_gpu_packet_probe.py)
vertaa tulosta suoraan kymmenen oikean osoiteverkon laskentaan.

| Ajo | Aineisto | Yhteisiä osoitteita / pari, vaihteluväli | Lopussa | Suosituin 1 % lopussa |
|---|---:|---:|---:|---:|
| Kannettava 10 000 | 5 × 6 | 1,014–1,046 | 1,020–1,038 | 1,94–2,11 % |
| Kannettava 20 000 | 1 × 6 | 0,507–0,516 | 0,516 | 1,97 % |
| Torni 20 000 | 1 × 6 | 0,509–0,514 | 0,514 | 2,01 % |
| Torni 100 000 | 1 × 6 | 0,102–0,104 | 0,104 | 2,02 % |

Ajot ovat aidosti kasvaneita verkkoja, kuusi näytettä/ajo 500 kierroksen
välein. Siemen 2161, ensimmäisellä rivillä myös 2162–2165. Tornin vanha
100 000:n ajo on ilman uutta rahahavainnoijaa, ei yhtäläisin ehdoin
tehty suorituskykyvertailu. Siinä yksittäisen henkilön enimmäissuosio
kasvoi 224:stä 372:een, mutta päällekkäisyys kasvoi vain 2 %.
Lopussa 9,41 % kirjan merkinnöistä oli yksisuuntaisia. Vastaava
osuus toteutuneista kaupoista oli 7,56 % viimeisten 500 päivän aikana.
Kahden satunnaisen henkilön 0,104 on **odotettu lukumäärä**, ei todennäköisyys.

Jos saatujen valintojen keskiarvo ja hajonta pysyvät samoina kuin
100 000:n lopussa, miljoonalla saataisiin 0,01036 yhteistä osoitetta
henkilöparia kohti. Satunnaisessa W:n ryhmässä yhtä listapaikkaa kohden
olisi keskimäärin (W−1) × 0,01036 / 100 muuta viittausta samaan osoitteeseen.
1 M / 4 096 antaisi 0,424, vähemmän kuin 100k / 512:n 0,529.
Tämä ei ole osuus eikä lupaus todellisesta konfliktimäärästä: ryhmäjako
ei ole satunnainen, ja kaupat voivat keskittyä osoitteita enemmän.
Myös pisimmän yksittäisen korin valmistumista voi joutua odottamaan.

## Kokonaiset kierrokset: kannettavan RTX 4090, G60 Both

[20k, rahamittari mukana](experiment_results/gpu_width_money20.json):
kolme tallennetta, kussakin 4 paria ja 5 samaa seuraavaa päivää/haara.
Järjestys 512/1 024, 1 024/512, 1 024/512, 512/1 024. 120 laskettua
päivää, mutta vain 15 erillistä kalenteripäivää, ei 120 riippumatonta
havaintoa. Kaikissa 12 parissa leveämpi ryhmä oli nopeampi (1,18–1,30×).

| Avaus | 512 s/krs | 1 024 s/krs | Säästö |
|---|---:|---:|---:|
| Päivän 500 lopusta | 1,421 | 1,160 | 18,4 % |
| Päivän 1 500 lopusta | 1,340 | 1,116 | 16,7 % |
| Päivän 3 000 lopusta | 1,269 | 1,061 | 16,4 % |
| Yhteensä | 1,343 | 1,112 | 17,2 % |

Keskimäärin 1 669 780 vastaan 1 669 454 kauppaa päivässä. Elintaso
37,374 vastaan 37,415 ja elintason Gini 0,31835 vastaan 0,31843.
Vanhentuneita tarjouksia sataa toteutunutta kauppaa kohti 9,23 vastaan
14,64. Nämä ovat uuden tilanteen tarkistuksia, eivät lukon epäonnistumisia,
torjuttuja kauppoja tai menetettyjä tavaroita. Vanhentuneisuuden kustannus
sisältyy aikaan. Etu ei tarkoita, että nämä järjestykset olisivat samat.
Rahamittarin ikkuna suljettiin viidennen päivän kohdalla molemmissa
haaroissa (ei normaali 10 päivän rahavertailu).

### Sama kuorma ja mittaus ilman lisättyä rahakirjanpitoa

Avaus 20 000 / 2161 / 3 000. Kaksi toistoa per leveys, ensin kasvava
ja sitten laskeva järjestys, 3 täyttä päivää/toisto. GPU-ryhmitys
lasketaan alkuperäisellä menetelmällä koko verkolle joka päivä.
[20k](experiment_results/gpu_width_plain20.json) on alkuperäinen tila,
[40k](experiment_results/gpu_width_lift40.json) ja
[100k](experiment_results/gpu_width_lift100.json) työkuormakopioita.
Kopioissa myös henkilön oma tila ja kauppakirjan bitit, päivämäärät ja
keskeneräiset lisäykset tarkistettiin lähtötilaa vasten ennen ajoitusta.
100 000:lla 665 313 250 aktiivista historiakenttää; valmiiksi syntyneen
talouden kuorma, ei viiden itsenäisen siemenen talous.

| Väestö | Leveysraja | s/kierros | Kauppoja / henkilö | Vanhentuneita / 100 kauppaa |
|---:|---:|---:|---:|---:|
| 20 000 | 512 | 1,185 | 82,23 | 7,87 |
| 20 000 | 1 024 | 0,973 | 82,14 | 12,90 |
| 40 000 | 512 | 2,213 | 82,09 | 4,02 |
| 40 000 | 1 024 | 1,805 | 82,24 | 7,68 |
| 40 000 | 2 048 | 1,599 | 82,13 | 12,69 |
| 100 000 | 512 | 5,256 | 82,35 | 1,60 |
| 100 000 | 1 024 | 4,258 | 82,36 | 3,22 |
| 100 000 | 2 048 | 3,726 | 82,36 | 6,50 |
| 100 000 | 4 096 | 3,512 | 82,30 | 12,87 |

20k → 100k: sama raja 512 antoi 4,44-kertaisen ajan. Kun rajaa nostettiin
512 → 2 048, aika kasvoi 3,14-kertaiseksi, vaikka vanhentumisia tuli yhä
vähemmän kauppaa kohti. Parhaat **kokeillut** ajat 0,973 ja 3,512 s:
3,61-kertainen aika. Vain ryhmäkoon suurentamisen kannalta:
100k:ssa 2 048 säästi 29,1 % ja 4 096 säästi 33,2 %. Viimeinen tuplaus
siis säästi enää 5,8 % 2 048:n ajasta mutta lähes kaksinkertaisti
vanhentuneisuuden. Elintaso oli tässä 45,46–45,49 ja Gini 0,3365–0,3369.

Koko kierroksen mittauksissa kellossa ovat ryhmäjako, molemmat korit,
tuotanto, oppiminen, verkon päivitys, markkinan sulku, raportin kenttien
muodostus ja laitteen synkronointi, rahakokeessa myös lisähavainnoijan
laskenta. Ei ensimmäistä lämmityspäivää, palautusta, kopiointikokeen
rakentamista, levytallennuksia eikä erillisiä jälkitarkistuksia. Kaikki
kokeet yksi kerrallaan, Idle, 8 Rayon-työntekijää. Kuormaa tai lämpötilaa
ei vakioitu. 20k:n mittaroidun sarjan jälkeen lisättiin ajuriin kopiotuki
(eri script-tiiviste); sama G60-ydin kaikissa.

### GPU:n vaiheajat

Eri ajoituskoe samasta lähtötilasta. CUDA-tapahtumat samassa virrassa
ennen vastapuolitietojen kokoamista, sen jälkeen ja haun jälkeen,
ei uutta synkronointia kaupankäynnin sisälle. Mittausväline itse voi
vaikuttaa ajoitukseen. Näitä kellotuksia ei yhdistetä edellisiin aikoihin.
Ajat sekunteina, molemmat pakettiajat sisältävät kaikkien tuttujen ja
tuotteiden tiedot. Varasto-osuus = (varastopaketti + sen haku) / kierros.

| N | Leveys | Tarvepaketti | Tarvehaku | Varastopaketti | Varastohaku | Kierros | Varasto-osuus |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [20k](experiment_results/gpu_width_events20.json) | 512 | 0,078 | 0,124 | 0,078 | 0,789 | 1,202 | 72,2 % |
| 20k | 1 024 | 0,078 | 0,091 | 0,078 | 0,601 | 0,974 | 69,7 % |
| [100k](experiment_results/gpu_width_events100.json) | 512 | 0,391 | 0,495 | 0,391 | 3,315 | 5,287 | 70,1 % |
| 100k | 2 048 | 0,389 | 0,259 | 0,389 | 2,064 | 3,703 | 66,2 % |
| 100k | 4 096 | 0,389 | 0,220 | 0,389 | 1,907 | 3,465 | 66,3 % |

100k:n varastokauppoja oli 96,3–96,6 % kappaleista, ei ajasta.
Vastapuolitietojen kokoaminen kulutti leveimmällä 0,778 s eli jo
22,5 % kierroksesta. Seuraava tutkimuskysymys on, voiko niiden lukua
tehostaa varmistamalla tuoreuden **kunkin** vaiheen alussa.
Ensimmäisen vaiheen saldot eivät välttämättä enää pidä paikkaansa
toisessa. Nopeuttamista ei pidä tehdä käyttämällä vanhoja tietoja.

## Vain varastohaku: 100 000 vastaan miljoona

Sama fyysinen RTX 4090 Laptop, kolme lämmitettyä toistoa/koko/leveys,
mediaanit. Kummassakin lähtötilassa 10 000 henkilön kytketty laajennus
10- ja 100-kertaiseksi, kumpikin samasta lähteestä. G42 käyttää
perusverkon kelvollista ryhmäjakoa (ei G60:n koko verkon uudelleenväritystä).
Kummassakin koossa kaikille omat muuttuvat saldot, omat toteutuneet kaupat,
historiapäivitykset ja lukitukset. Alun muuttumattomissa hinnoissa ja
kirjoissa hyödynnetään toistoa, mikä keventää muistikuormaa. Ensimmäinen
lähde ajettiin ensin kapealla, toinen ensin leveällä. Kummankin sisällä
väestöjen järjestys käännettiin leveyden vaihtuessa. Käytettiin samaa
nykyistä varastoydintä kaikissa neljässä ajossa, ei verrattu vanhan ja
uuden binäärin aikoja toisiinsa.

| Lähtötila | Leveysraja | 100 000 s | Miljoona s | Aikasuhde | Vanhentuneita / 100 kauppaa, 100k → 1M |
|---|---:|---:|---:|---:|---:|
| [R250](experiment_results/gpu_g42_summary_512a.json) | 512 | 1,066 | 10,319 | 9,68 | 2,19 → 0,22 |
| [R250](experiment_results/gpu_g42_summary_4096b.json) | 4 096 | 0,654 | 5,911 | 9,03 | 15,39 → 1,76 |
| [A450](experiment_results/gpu_g42_summary_512d.json) | 512 | 1,136 | 10,963 | 9,65 | 3,24 → 0,32 |
| [A450](experiment_results/gpu_g42_summary_4096c.json) | 4 096 | 0,717 | 6,220 | 8,67 | 22,70 → 2,57 |

Kun vertailukohta on **100k/512** ja kohde **1M/4 096**, aikaa meni
5,55- ja 5,48-kertaisesti. Tätä ei pidä tulkita väestön vaikutukseksi
yksin. Jos 100k olisi jo valmiiksi optimoitu 4 096:een, suhde olisi
9,03 tai 8,67. Leveässä miljoonassa hyväksyttiin keskimäärin 16,36 ja
24,93 miljoonaa kauppaa, enintään 0,04 % vähemmän kuin samalla väestöllä
kapeassa ryhmässä. Kaikki ajoitetut läpäisivät tapahtumakirjan kokorajan,
lukitus- ja tuotekohtaisen materiaalitaseen tarkistukset. Lisäksi erillinen
tarkistuskierros tarkasti otosryhmien kaupat ja historiamerkinnät.

Kello mittasi valmistelupakettien luonnin ja jälkimmäisen korivaiheen
sitovat kaupat. Ei ryhmäjakoa, verkon muodostamista, aloitustilan palautusta,
kulutusostoksia, valmistamista, oppimista, markkinan sulkemista, uutta
osoitevalintaa, mittareita, tilan vientiä eikä tallentamista.
Erityisesti 5,91 s ei ole miljoonan talouskierroksen kesto.

## Mitä tornista voi sanoa?

Vertailukelpoinen arvio vaatii saman laitteen, mittarin ja kaksi väkilukua.
Alkuperäinen 100 000:n 3 000 kierroksen ajo **ilman** uutta rahakirjanpitoa
vei 5,482 s/kierros tallennuksineen. Uusi 20 000:n ajo **mittarin kanssa**
vei 1,360 s. Näiden osamäärä ei kelpaa väestön vaikutukseksi. Samalla
siemenellä 2161 ja 20 000:lla kannettavan vastaava aika oli 1,221 s.
Tulosten lähde: [tarkistetut kuitit](https://github.com/REOLinturi/Emergent_Money_Agents/tree/ae0105d/responses)
ja [vertailuohje](GPU_YEAR_END.md).

Jos muu työ pysyisi henkilöä kohden vakiona ja G42:n varastovaiheen
aikasuhde olisi 5,5, 100 000:n ajan T ja vaiheen osan f avulla voisi
haarukoida T × [10 × (1−f) + 5,5 × f]. Esimerkit f = 0, 0,5 ja 0,8
antaisivat noin 45,7 h, 35,4 h ja 29,2 h / 3 000. Ne eivät ole mitattuja
ennusteita tai ala- ja ylärajoja. Kauppojen lukumäärästä ei saa f:ää;
eri vaiheet maksavat eri verran. Esimerkiksi kannettavan 100k:n mitatulla
osuudella 70,1 % ja aikasuhteilla 5,48–5,55 tulisi noin 31 h. Tämä
on optimointitavoite, ei tornimittaus. G42 poikkeaa G60:stä mm. historiassa
ja ryhmittelyssä, joten viimeisistä desimaaleista ei päätellä mitään. Tilan siirrot, ruuhkautuvat vastapuolet,
pitkät korit, uudet mittarit ja palautuspisteet voivat myös hidastaa.

[Muistibudjetin](scripts/parallel_lab/budget.py) 8 sivua ja 512 → 4 096
muuttaisi miljoonalla varsinaisen tilan 105,23 → 107,11 GB:uun ja
turvarajallisen ennakkotarkistuksen 117,28 → 119,35 GB:uun (desimaali-GB).
6 sivulla ja 4 096:lla jälkimmäinen olisi yhä 100,87 GB eli 93,94 GiB
vapaata. Päivän lopun käytön keskiarvo tai suurin päiväkohtainen lopputila
ei kerro päivän sisäistä käyttöhuippua. Lisäksi tarkan reittihavainnoijan
nykyisen reseptin teoreettinen tilantarve olisi erikseen noin 431 GB
rajalla 512. Käytössä oleva 100 000:n turvaraja ja osoite-esitys estävät
suoran ajon. Kortin nimellistä kapasiteettia ei pidä sekoittaa vapaaseen
muistiin. Ei rajojen ohitusta, sivujen karsimista tai kirjanpidon
harventamista tuloksen saamiseksi.

**Jatkotoimi:** säilytä tilatut 512:n vertailut. Niiden ulkopuolella
tornilla kannattaa ensin vertailla leveyksiä 512/1 024/2 048/4 096 samasta
100k-tallenteesta. Valitse aluksi haastajaksi 2 048, jos säästö ja
vanhentumiset toistuvat molemmissa järjestyksissä. Ennen pysyvää vaihtoa
tutki myös häntäriski (yritysraja), useat siemenet ja ilmiöt.
Erota muistiuudistus omaksi hankkeekseen. Ei uutta tilausta eikä muutosta
[koneiden sopimukseen](GPU_RELAY.md) näissä mittauksissa.

## Toistaminen

Tarvitaan [tarkistettu paikallinen ympäristö](GPU_TOWER_START.md),
erillinen laboratorion Rust-laajennus, PYTHONPATH ja CUDA_PATH kuten
kokeissa. Käytä vapaata GPU:ta, yhtä mittausta kerrallaan, kahdeksaa
Rayon-työntekijää, yhtä BLAS-säiettä ja Idle-prioriteettia.
Ohjelmat eivät käynnistä mitään toisella koneella. G60-ajuri käyttää
konekohtaista koelukkoa sekä rajattua AwakeGuardia, G42:lle ota sama
lukko kutsujassa. Polut alkuperäisiin talletuksiin ovat paikallisia,
eivät GitHubissa; varmista tarkisteet vastaavista koontitiedostoista.
Anna tulokselle aina uusi nimi.

~~~powershell
$r = 'runs/gpu20_money_routes_2161'
$end = "$r/gpu_0003000"
python -m scripts.gpu_overlap_projection --box tmp/gpu_exchange_box --out tmp/overlap.json laptop-10k-01 laptop-010k-m2162 laptop-010k-m2163 laptop-010k-m2164 laptop-010k-m2165 laptop-020k-m2161 tower-020k-m2161 tower-100k-01
python -m scripts.gpu_group_headroom $end --copies 5 10 25 50 --widths 512 1024 2048 4096 5120 8192 --out tmp/lift20.json
python -m scripts.gpu_width_probe "$r/gpu_0000500" "$r/gpu_0001500" $end --money --widths 512 1024 --days 5 --repeats 4 --out tmp/w20.json
python -m scripts.gpu_width_probe $end --widths 512 1024 --days 3 --repeats 2 --out tmp/base20.json
python -m scripts.gpu_width_probe $end --widths 512 1024 2048 --days 3 --repeats 2 --copies 2 --out tmp/lift40.json
python -m scripts.gpu_width_probe $end --widths 512 1024 2048 4096 --days 3 --repeats 2 --copies 5 --out tmp/lift100.json
~~~

Tapahtumakello: lisää viimeisiin 20k- ja 100k-komentoihin --profile
ja vaihda tulosnimi, 100k:lla jätä 1 024 pois. Älä käytä nimellistä
miljoonan verkkoajoa todellisen GPU-päivän lähteenä.

G42: samassa ympäristössä käynnistä Idle-prosessina, ei tuotantoajoa
tai toista koetta rinnalle. Esimerkin lisäksi R250 leveys 4 096 ja
kopiojärjestys 100 10. A450: lähde runs/price_assortment/2129_buffer-hold/state_450,
ensin leveys 4 096 ja järjestys 10 100, sitten 512 ja 100 10.

~~~python
import sys
from scripts.parallel_lab import tower, population_gpu
sys.argv = ['population_gpu', '--checkpoints', 'runs/price_target_fast/state_250',
            '--copies', '10', '100', '--policies', 'colour', '--journal', '128',
            '--width', '512', '--seed', '2281', '--repeats', '3', '--exhaustive', '1',
            '--capacity', '3072', '--variant', 'delta', '--out', 'tmp/g42_repeat.json']
with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'):
    population_gpu.main()
~~~

Julkaisuun vain vaiheajat ja tarkistusluvut. [Koostin](scripts/gpu_inventory_summary.py)
poistaa otosagenttien tietueet:

~~~powershell
python -m scripts.gpu_inventory_summary tmp/g42_repeat.json --out tmp/g42_public.json
~~~

[Kalenterikoe](scripts/gpu_group_headroom.py) lukee vain osoitteet,
[leveyskoe](scripts/gpu_width_probe.py) palauttaa ja tarkistaa koko
tilan, [kopiointi](scripts/gpu_lift_fixture.py) säilyttää paikalliset
tiedot. [Testit](tests/test_gpu_group_headroom.py) eivät vaadi pitkää ajoa.
