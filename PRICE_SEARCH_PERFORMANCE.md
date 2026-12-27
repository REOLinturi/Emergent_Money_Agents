# Korihaku, henkilökohtaiset hinnat ja kierrosaika

[Hintasäännöt ja valintakriteerit](PERSONAL_PRICE_TRIALS.md) |
[Ajot ja keskeytys](PRICE_TRIAL_HANDOFF.md) |
[Aiemmat nopeuskokeet](BASKET_ACCELERATION_EXPERIMENTS.md).

Tavoite on 10 sekuntia **koko** kierrokseen 10 000 agentilla, 100
tuotteella ja 100 aktiivisella kaveripaikalla. Käytössä ovat kaikki
paikat; kaverit löytyvät ajan mittaan. Nopeustestin kohde on sarjallinen
per-agentti-kori, ei kaikkien yhteinen selvitys, vanha Python-exact
eikä GPU-ajo. Aikaisempia CUDA-lukuja eri talouspolitiikalla ei käytetä
nopeuskertoimen jakajana.

## Mitä voi jättää laskematta

Agentti tekee sitovan vaihdon heti. Seuraava tarjous voi koskea juuri
saatua tuotetta. Hinnan perusteella huonompi tarjous voi muuttua
parhaaksi, kun jonkin osapuolen varasto ehtyy. Erillistä kaveri- tai
tuoteotantaa, satunnaista karsintaa tai staattista lyhyttä listaa ei ole.

1. Vanhan järjestetyn haun ohitusmuisti
   [basket_gates.rs](native/legacy_search/src/basket_gates.rs) sitoo
   hetkellisesti kelpaamattoman vaihtoehdon yhteen toteutumattomaan
   ehtoon. Kun este poistuu, vaihtoehto on taas mukana. Toteutuakseen
   sen on läpäistävä kaikki ehdot. Aiemman loppuneen maksutavaran
   pysyvän eston virhettä ei saa toistaa.
2. Vaihtoehtoinen rinnakkainen valmistelu käyttää kopioita seuraavan
   toimijan hintatiedoista. Se ei päätä vuoron ulkopuolella, vuoda
   tietoa toisen agentin käyttöön eikä kirjoita taloustilaan. Jos
   yksikin syöte muuttui, valmistelu hylätään. Toteutunut vertailu:
   357 hylkäystä 3 000/30/100 ja 222 hylkäystä 3 000/100/100.
3. [Toteutuskelpoinen haku](native/legacy_search/src/live_basket.rs)
   yhdistää omat maksuvarat, kumppanin tarjonnan ja hyväksynnän
   enintään 128 tuotteen ja 128 kaveripaikan bittijoukkoina. Pisteet
   lasketaan vasta kun yhdistelmä on mahdollinen. Uusi tarjonta,
   hyväksyntä tai maksutavara tuo vaihtoehdot takaisin. Positiiviset
   pisteet ja vanha tasajärjestys (tarve, kaveripaikka, maksutuote)
   säilyvät. Vanhentunut ehdokas tarkistetaan ennen käyttöä. Tämä
   korvaa kohdat 1–2 soveltuvissa istunnoissa, ei summaa niiden hyötyjä.
4. Sama agentti voi käyttää kulutusjakson lopun kaveritietoja uudelleen
   varastovaihdon alussa vain samoilla linkeillä. Oma tarjonta ja
   varastohankintojen hintarajat päivitetään, hintajonot rakennetaan
   uudestaan. Voittajien käänteisindeksin avulla maksutavaran kuluminen
   vaatii uudelleenarvion niillä tarveriveillä, joilla sillä aiottiin
   maksaa. Avautuvat vaihtoehdot tarkistetaan tästä riippumatta.

Taloustilaa ei jäädytetä päätösten yli. Yksi henkilökohtainen hintajakso
ei ole kaikille yhteinen kierroksen alku. Tulokset mitataan samalla
hintasäännöllä kummassakin haarassa. Erillinen ehtojen kattavuustesti
ja [yritystason tarkistus](scripts/audit_price_search.py) vertaavat
myös hylätyt yritykset, eivät pelkkää lopputulosta.

## Eristetyt vertailut

[Parimittaus](scripts/benchmark_price_search.py): Idle, kahdeksan
Rayon-työntekijää ellei toisin mainita. Sama lähtötila, lämmityspari
pois, suoritusjärjestys vuorottelee. **engine.step** sisältää tavallisen
tilannekuvan, ei erillistä eriarvoisuus- ja kapasiteettiraporttia,
tallennusta, kopiointia tai vertailua. Taulukossa erilliset mediaanit,
voitetut parit / mitatut. Jokaisessa parissa tarkistetaan myös laskurit,
tila ja täydet raporttiluvut. Binaarien ja lähtötilan tunnisteet,
asetukset ja toistot ovat linkitetyissä JSON-tiedostoissa.

- A = 3 000/30/100, kierroksen 490 jälkeen, siemen 2039, window
  (rivikorjaus ja ohitusmuisti) tai ledger (muut).
- B = 3 000/100/100, aiemman ajon kierros 500.
- C = 10 000/100/100, aiemman ajon kierros 13.
- B ja C ovat ainoastaan kuormitusnäytteitä: muunnos leveään
  varastoon ja tyhjään henkilökohtaiseen hintamuistiin. Ne eivät ole
  näiden mallien dynamiikkakokeita. [Tarjontatiheys](experiment_results/price_audit_pipe_density_large.json)
  osoittaa, miksi C ei ole kypsä testi: istunnon alussa fyysisesti
  mahdollisia tuotepareja oli noin 0,10 % ja 0,16 % täydestä avaruudesta,
  B:ssä noin 4,1–4,3 %.

| Muutos | A, s | B, s | C, s |
|---|---:|---:|---:|
| Vain vaihtuneiden hintarivien korjaus | [2,957 → 5,135 (0/4)](experiment_results/price_bench_row.json) | [18,359 → 14,953 (3/3)](experiment_results/price_bench_row_large.json) | [96,347 → 90,531 (3/3)](experiment_results/price_bench_row_target.json) |
| Palautuva ohitusmuisti ja isoissa myös rivikorjaus vs alkuperäinen koebinaari | [2,935 → 2,598 (3/3)](experiment_results/price_bench_gates.json) | [18,588 → 9,986 (3/3)](experiment_results/price_bench_gates_large.json) | [98,607 → 35,044 (3/3)](experiment_results/price_bench_ledger_target.json) |
| Rinnakkainen valmistelu vs ohitusmuisti | [2,647 → 2,234 (5/5)](experiment_results/price_bench_pipe_small.json) | [9,874 → 6,631 (3/3)](experiment_results/price_bench_pipe_large.json) | ei mitattu |
| Toteutuskelpoinen haku vs ohitusmuisti | [2,735 → 1,578 (4/4)](experiment_results/price_bench_continuous_live_small.json) | [9,913 → 3,699 (3/3)](experiment_results/price_bench_live_large.json) | [44,152 → 9,343 (3/3)](experiment_results/price_bench_live_large.json) |
| Paikallisen kokemuksen yhdistetty laskenta | [1,526 → 1,458 (3/5)](experiment_results/price_bench_liq_small.json) | [3,680 → 3,615 (3/5)](experiment_results/price_bench_liq_large.json) | [9,294 → 8,941 (4/5)](experiment_results/price_bench_liq_large.json) |
| Tietojen käyttö oman vuoron sisällä | [1,463 → 1,308 (5/5)](experiment_results/price_bench_reuse_small.json) | [3,499 → 2,976 (5/5)](experiment_results/price_bench_reuse_large.json) | [9,011 → 8,228 (5/5)](experiment_results/price_bench_reuse_large.json) |
| Voittajien käänteisindeksi | [1,277 → 1,297 (3/5)](experiment_results/price_bench_dirty_small.json) | [2,936 → 2,956 (4/5)](experiment_results/price_bench_dirty_large.json) | [8,372 → 7,599 (5/5)](experiment_results/price_bench_dirty_large.json) |

A:n rivikorjaus ei kelpaa kahdeksalla työntekijällä
[myöskään vaihdetussa latausjärjestyksessä](experiment_results/price_bench_reverse_row.json).
[Yhdellä työntekijällä](experiment_results/price_bench_row_1.json) se auttoi,
[neljällä](experiment_results/price_bench_row_4.json) suunta ei ollut vakaa.
Rajattu vähintään 64 tuotteeseen. Myös [eräkoot](experiment_results/price_sweep_batch.json)
hylättiin. Kahdesta viimeisestä hakumuutoksesta tietojen uudelleenkäyttö
on selvä kaikissa kolmessa näytteessä; voittajaindeksi hyödytti vain C:tä.
Pieni ero ei ole näyttö nopeutumisesta. Myös samojen vertailubinaarien
nopeus vaihtelee eri mittauskerroilla. Muutoskertoimia ei pidä kertoa
keskenään.

Viimeisen rivin [kolmesta kokoluokasta pienin](experiment_results/price_audit_dirty_maturity.json)
sekä [B ja C](experiment_results/price_audit_dirty_large.json) tarkistettiin
erikseen vasten täyden haun päätöksiä. B: 181 181 yritystä ja 149 658
kauppaa. C: 1 693 949 yritystä ja 1 677 552 kauppaa. Ei poikkeamia.

## Alusta käynnistetty 10 000/100/100

[50 kierrosta](experiment_results/price_target_retail.json),
siemen 2039, retail, ei vanhaa lähtötilaa.
[Mittaus](scripts/measure_price_cycles.py) sisältää normaalin askeleen,
kaikki 78 mittaria, kummankin vaiheen yhteenlasketun ajan, raporttirivin
kirjoituksen ja synkronisen pakkaamattoman tarkistuspisteen joka viides
kierros. Tarkistuksen lisälataus, erilliset arkistokopiot ja niiden
tunnisteet, alustus sekä testin omat lokit eivät sisälly. Jokaisen
tarkistuspisteen uudelleenlatauksessa verrattiin kaikkia 71 tilataulukkoa,
asetuksia ja historiaa. Kyse ei ole pelkästä tarvehakuvaiheesta.

| Kierrokset | Tuttavia keskimäärin | Askel s | Raportti s | Tallennus s/kierros | Yhteensä s/kierros |
|---|---:|---:|---:|---:|---:|
| 1–50 | 42,86 | 8,424 | 2,232 | 0,327 | 10,983 |
| 16–50 | 55,13 | 9,978 | 1,975 | 0,324 | 12,276 |
| 41–50 | 74,55 | 11,563 | 1,697 | 0,327 | 13,587 |

Mittaus ennen seuraavaa raporttimuutosta. [Päätösten vertailu](experiment_results/price_audit_report_hot.json):
kierroksella 16 kaikki 1 713 268 yritystä ja kierroksella 51 kaikki
1 689 208 yritystä täsmäsivät. Jälkimmäisistä 463 246 oli hylkäyksiä.
Kierros 51 tehtiin kopiosta, ei sisälly taulukkoon.
[Profilointi](experiment_results/price_profile_report_hot.json) osoitti,
että vaikka kauppamäärä laski, hakutilan valmisteluun kului jälkimmäisessä
2,19 eikä 0,86 s, valintaan 3,89 eikä 2,98 s. Profiilissa on mittauskuluja.

## Rinnakkainen kapasiteettiraportti

[Koemittaus](experiment_results/price_bench_report.json),
[koodi](native/legacy_search/src/planner.rs) ja
[toisto](scripts/benchmark_price_report.py). Kiinteän ja joustavan korin
laskennallisten tuotantorajojen kummankin neljä allokaatiojärjestystä
voidaan tutkia rinnakkain. Kunkin kokeen sisällä resurssien jako ja
puolitushaku pysyvät sarjallisina. Samat NumPyn vakaat järjestykset
ja optimistiset ylärajat; nopeutus ei oleta, että ahne jako olisi optimi.
Ainoastaan raportti. Ei muuta agenttien tietoja tai todellista tuotantoa.

Viisi paria, erillisten raporttien mediaanit. 3 000/30/100, 490:
0,285 → 0,029 s. 10 000/100/100, 15: 2,512 → 0,263 s, 50: 1,604 → 0,279 s.
Tarkalleen samat 78 lukua, ei kierroksen ajan mittaus. Pienillä matriiseilla
ja vanhalla kirjastolla käytetään aiempaa Python-laskentaa.

## Läpinäkyvyyden ominaistekijät

[10 000 ja 100 tuotetta](experiment_results/price_bench_scale_hot.json),
[3 000 ja 30 tuotetta](experiment_results/price_bench_scale_small.json),
[vaiheaika](experiment_results/price_profile_scale_hot.json).
Agentin oma, hänen perustarpeestaan riippuva asteikko lasketaan kerran
tuotetta kohti, tuttavuuden yleinen osa kertaalleen tuttavaa kohti.
Ei yhteistä uutta tietoa eikä seuraavan vuoron käyttöä ennakolta.
Kierroksen aloitustilojen parivertailu report → scales. Jälkimmäisessä
on myös valinnainen myöhempi arvostuskoe (pois), uusia profilointikelloja
(pois) ja hakutavan kirjaus. 8 työntekijää. Molemmissa sama nopea haku.
Kaikki taulukot ja laskurit sekä mittarit samoja jokaisessa toistossa.

| Koko, mitattu kierros | Askel ennen → jälkeen, mediaani | Nopeampi |
|---|---:|---:|
| 10 000/100/100, 16 | 7,626 → 7,178 s | 4/4 |
| 10 000/100/100, 51 | 12,366 → 10,344 s | 4/4 |
| 3 000/30/100, 491 | 1,344 → 1,051 s | 5/5 |

Eri lähtötiloista tehtyjä kokonaisia askelia, ei sama asia kuin ajon
läpäisyaika. Kierroksella 51 eroteltu profiloitu kulutusvaihto 2,65 s,
varastovaihto 5,21 s, agenttien päätöspäivitykset 1,92 s. Vaihtojen
sisällä haun valmistelu 2,08 s (pakkaus 0,87, indeksi 0,52), valinta
3,78 s (tästä istuntojen ensimmäinen valinta 1,75). Mittauskulu mukana.
Aliajat ovat osittain sisäkkäisiä, niitä ei saa laskea yhteen.

Nopea haku valitaan uudessa kehitysbinaarissa henkilökohtaisen
hinnoittelun normaalikierroksella, jos täydennys-, tarkkuus-, koko-
ja uudelleenhakuehdot täyttyvät. Tallennettu native_basket_execution.live
kertoo valinnan. EM_PRICE_LIVE=0 pakottaa aiemman haun, arvo 1 pyytää
uutta myös kelvolliselle vertailuhaaralle. Referenssi, ulkoinen pisteytys,
vaihetutkimukset ja kapasiteetin ylitys eivät käytä nopeaa hakua.

## Tuotetuntemus ja saatavuus

Sarjallinen vuorojärjestys säilyy. Kahdeksan Rayon-työntekijää, samat
kolme vertailutilaa kuin edellä, sama live-haku molemmin puolin. Taulukossa
on erillisten kokonaisten askelten mediaanit ilman raporttia. Kussakin
parissa täsmäsivät kaikki 71 tilataulukkoa, 9 laskuria ja 78 mittaria.

| Muutos | 10 000/100/100, 16 | 10 000/100/100, 51 | 3 000/30/100, 491 |
|---|---:|---:|---:|
| Tuotetuntemus | 7,242 → 7,094 s (4/4) | 10,305 → 9,728 s (4/4) | 1,068 → 1,072 s (1/5) |
| Saatavuus | 7,449 → 7,066 s (4/4) | 9,754 → 8,641 s (4/4) | 0,992 → 0,941 s (5/5) |

[Tuotetuntemus](native/legacy_search/src/signals.rs):
[suuri](experiment_results/price_bench_signal_hot.json),
[pieni](experiment_results/price_bench_signal_small.json).
Vain yhdenmukaisilla tarpeilla ja mallista syntyvällä standardoitumisella.
Kierroksen alussa lasketaan jo tiedossa olevasta paikallisesta kokemuksesta
samat kertoimet riveittäin rinnakkain. Agentin päätöspäivityksessä hänen
rivinsä lasketaan heti uudelleen. Tuttava käyttää samaa tietoa kuin ennen,
ei koko populaation tietoa. Kokeessa oli mukana myös uusia, pois kytkettyjä
kulutussääntöjä. Alle 64 tuotteella tätä välimuistia ei jatkossa käytetä.

[Saatavuus](native/legacy_search/src/availability.rs):
[suuri](experiment_results/price_bench_status_hot.json),
[pieni](experiment_results/price_bench_status_small.json).
Kaupan osapuolen tarjoamat ja vastaanottamat tuotelajit on esitetty
kahtena joukko-operaatioihin sopivana bittikenttänä. Alkutilan valmistelu
on riippumaton riveittäin. Vastapuolen kummankin tuotteen tiedot päivitetään
jokaisen toteutuneen kaupan yhteydessä. Oman vuoron sisällä kummankin
hakuvaiheen lähtötilanne ja vuoron lopullinen tila tarkistetaan erikseen.
Myöhempi täydennys palauttaa mahdollisuuden uuteen kauppaan. Pienen
mallin toisessa parissa muuttuu myös yllä kuvattu 64 tuotteen rajaus,
joten hyötyä ei ole kokonaan kohdistettu saatavuudelle.

## Kohtaamisen ja jakson työmäärä

Jokainen rivi on uusi vuorotteleva vertailu edelliseen toteutukseen.
Kontrollin ajat vaihtelevat mittausten välillä, joten sarakkeiden
suhteita ei pidä kertoa keskenään. Suluissa nopeammat parit. Tila,
laskurit ja raportti täsmäsivät jokaisessa 39 vertailuparissa.

| Muutos | 10 000/100/100, 16 | 10 000/100/100, 51 | 3 000/30/100, 491 |
|---|---:|---:|---:|
| pack | 6,704 → 6,768 s (2/4) | 8,727 → 8,312 s (4/4) | 0,968 → 0,903 s (5/5) |
| lazy | 6,729 → 6,645 s (3/4) | 8,598 → 8,221 s (4/4) | 0,967 → 0,942 s (4/5) |
| counts | 6,868 → 5,887 s (4/4) | 8,179 → 7,322 s (4/4) | 0,918 → 0,888 s (3/5) |

- **pack** [suuri](experiment_results/price_bench_pack_hot.json),
  [pieni](experiment_results/price_bench_pack_small.json).
  Kun kummankin kontaktin paikka on jo tiedossa, samaa vastalinkkiä
  ei etsitä toistamiseen. Pohjaläpinäkyvyyttä voidaan lukea suoraan
  vain, jos erillinen tuttuus- ja ulkopuolinen standardilisä puuttuvat.
  [Profiili](experiment_results/price_profile_pack_hot.json): kierroksen
  51 pakkaus 0,89 → 0,55 s. Lyhyillä kontakteilla ei selvää yleishyötyä.
- **lazy** [suuri](experiment_results/price_bench_lazy_hot.json),
  [pieni](experiment_results/price_bench_lazy_small.json).
  Sama joukko kelvollisia pareja, pistemäärä ja tasatuloksen purku.
  [Tuoterivi](native/legacy_search/src/live_basket.rs) tarvitsee
  aluksi vain voittajan ja muiden avaimet. Jos voittajan kelpoisuus
  lakkaa, muodostetaan prioriteettijono kaikista näistä, myös välissä
  uusista. Aiemman maksuvälineen uusi saatavuus avaa sen yhä uudelleen.
  [Profiili](experiment_results/price_profile_lazy_hot.json): kierroksen
  51 aloitusvalinnat 1,77 → 1,64 s. Alussa kokonaishyöty jäi epäselväksi.
- **counts** [suuri](experiment_results/price_bench_counts_hot.json),
  [pieni](experiment_results/price_bench_counts_small.json).
  [Tuotetuntemuksen](native/legacy_search/src/signals.rs) välimuistin
  ehtoihin lisätään tuoreiden kauppakertojen malli ja yhtenäiset taulukot.
  Ensin kunkin tuttavan aikaisempien tietojen läpinäkyvyys, sitten
  ostojen ja myyntien vanhennus, samassa yhteydessä seuraavaa
  julkaisua varten summat samassa tuttavajärjestyksessä. Ei tyhjien
  paikkojen vaikutusta maineeseen. Julkaisu vasta oman vuoron päättyessä.
  [Profiili](experiment_results/price_profile_counts_hot.json):
  vuorojen päätösosa 1,53 → 0,69 s kierroksella 51.
  Pienen mallin tulos on vaihtelevuusvertailu; 30 tuotteella uusi
  laskentatapa ei ole käytössä.

[Uudelleenkäynnistys](PRICE_TRIAL_HANDOFF.md). Yllä on mitattu
simulaatioaskelta, ei pitkää ajoa tai aineiston kirjoittamista.
Tarvitaan vielä kasvaneen verkoston läpäisykokeet ja erillinen
reitti- ja päätösvertailu sarjalliseen täydelliseen hakuun.

## Täyden koon läpäisykoe 24.12.2026

Ennalta määrätty siltatesti vanhaan 50 kierroksen mittaukseen:
**retail**, 2039, 10 000/100/100, 8 Rayon-työntekijää, Idle. Sama
päätössääntö ja syöte vertailun alusta asti. Ei sekoiteta näitä
aikoja A- ja V-puskureiden hyvinvointiin tai verrata suoraan
30 tuotteen kokeisiin. Kaikki 100 paikkaa käytettävissä; erikseen
kuinka monta on täynnä. Ensimmäinen portti 250, seuraavat 500 ja
1 000 vain jos eheys ja ajoitukset perustelevat jatkon. Ei oletusta
että alku on hitainta tai nopeinta. Mittaa keskiarvon lisäksi viimeinen
sata, 10 s ylitykset ja vaihtelu sekä tallennuspäivinä että niiden
välissä. Nimellinen 10 s tarkoittaa 2 000 kierrokselle jo 5 h 33 min,
3 000:lle 8 h 20 min. Kolmen tunnin ajo vaatisi vastaavasti
5,4 tai 3,6 s/kierros.

1. Mukana tavallinen simulaatioaskel, raportti, lokin kirjoittaminen
   ja tyhjennys sekä pakkaamaton tallennus viiden kierroksen välein.
   Erilliset aika- ja koetiedostot, käynnistys, lisäkopiot sekä
   tallenteiden avaaminen ja vertailu eivät kuulu läpäisyaikaan.
   Myös nämä vievät todellista odotusaikaa kokeen aikana.
2. Tarkista jokainen yhteinen raportti ja vertailukelpoinen tilatallenne
   aiempaan ajoon. Lisäksi vertaa päätösyritykset, hylkäykset, kaupat ja
   lopputila täydelliseen sarjahakuun valituissa lähtötiloissa. Valittujen
   pisteiden vastaavuus ei todista koko tulevaa polkua.
3. Erottele työmäärä ja aika. [Hakulaskurit](scripts/price_basket_work.patch)
   tuottavat erillisessä mittauskirjastossa tietoja rivien laskemisesta
   uudelleen, ehdokkaista, osittaisista maksuista ja uusista tarjouksista.
   Ei ajallista johtopäätöstä mittauskirjaston nopeudesta.
4. Testaa toisistaan erillään oman korin riippumattomien tuoterivien
   rinnakkaisvalmistelua, turhia uudelleenarviointeja, lyhytikäisiä
   varauksia ja kaverihistorian läpikäyntiä, jos profiili tukee.
   Samalla koneella vuorotteleva lämmitysparin jälkeinen vertailu
   samasta tilanteesta, tarkista myös pienempi malli. Yksittäistä
   nopeaa paria ei hyväksytä, eikä tehdä päätelmää työmäärästä
   vain tarjontatiheyden perusteella. Epäselvä vaikutus mitataan
   lisää tai jätetään pois. Ei muutoksia talouden käyttäytymiseen.

### Ensimmäinen portti: kaikki 250 kierrosta alle 10 sekunnin

[Alkuperäinen mittaus](experiment_results/price_target_fast_250.json) |
[Yhteinen alku ja jaksot](experiment_results/price_target_fast_250_panel.json) |
[Tapahtumavertailu](experiment_results/price_audit_fast_hot.json) |
[Työmäärä](experiment_results/price_profile_diag_hot.json).
Jatkossa tallennuspiste ja lokit pitenevät; yllä olevat 250-otteet
ovat julkaisuhetken mittausartefakteja, eivät jatkosta irrotettuja
uusia ajoja. Kokonaisen ajon työaika ilman erillistä todentamista:

| Kierrokset | Käytössä tuttavia keskimäärin | s/kierros | p90 | Hitain |
|---|---:|---:|---:|---:|
| 1–50, aiempi | 42,85 | 10,983 | 13,694 | 15,578 |
| 1–50, nyt | 42,85 | 3,770 | 4,958 | 5,655 |
| 41–50, nyt | 74,55 | 4,634 | 5,231 | 5,655 |
| 51–100 | 96,46 | 5,117 | 6,028 | 6,506 |
| 101–150 | 100 | 5,581 | 6,435 | 7,048 |
| 151–250 | 100 | 5,564 | 6,379 | 7,002 |
| 1–250 | 87,86 | 5,119 | 6,213 | 7,048 |

Verkosto täyttyi kokonaan kierroksella 101. Kierroksilla 151–250
askel 5,173 s, raportti 0,169 s ja tallennus keskimäärin 0,222 s.
Tallennuskierrokset 6,356 s ja muut 5,365 s. Tässä 250 kierroksen
aineistossa 287 627 287 ehdotusta ja 238 489 260 toteutunutta kauppaa.
Viimeisen sadan vauhdilla 2 000 kierrosta veisi noin 3 h 05 min
ja 3 000 noin 4 h 38 min. Ei vielä mittausta tuhansista kierroksista.

Yhteisessä alussa 50 × 78 raporttilukua sekä jokaisessa 6 tallenteessa
(10, 15, 20, 30, 40, 50) 71 tilataulukkoa, laskurit, historia ja
asetukset täsmäsivät. Askel 8,424 → 3,372 s (2,50-kertainen),
raportti 2,232 → 0,174 s ja kirjoitus 0,327 → 0,224 s. Yhteensä
2,91-kertainen kahden eriaikaisen ajon vertailussa, **ei** yhden
optimoinnin eikä rinnakkaisuuden vaikutusarvio. Lisäksi täysi haku ja
käytössä oleva optimoitu haku tekivät identtisessä järjestyksessä
kierroksilla 101 ja 201 yhteensä 1 913 641 yritystä, joista 1 670 431
kauppaa ja 243 210 hylkäystä; tila, laskurit ja raportti täsmäsivät.
Ei havaintoja kirjauskelvottomista ehdokkaista noissa kahdessa
kierroksessa. Niiden uudelleentarjoilua ei siksi optimoida nyt.

Kierroksella 251 pelkässä varastovaihdossa laskettiin 242,51 miljoonaa
tuoteparin pistettä, joista 24,92 miljoonaa positiivisia. Saman
agentin myöhemmin avautuvien mahdollisuuksien osuus 79,07 miljoonaa
pisteytystä. Valintojen aika mittalaskureilla 2,48 s, tästä ensimmäiset
valinnat 1,55 s. Varastovaiheessa 7 298 toimijalla oli vähintään
32 aktiivista tarveriviä ja 48 kontaktia; kulutuksessa vain 81:llä.
Tarkista myös ylimääräiset mitätöinnit: noin 32,09 miljoonaa
uudelleentarkistettavaa varastoriviä, mutta vain 0,99 miljoonaa
valintakertaa. Yksittäistä maksuvälinettä ei saa poistaa muilta
riveiltä, jos se on osasuorituksen jälkeen edelleen käytettävissä.

### Kierrosolion elinkaari (24.12.2026)

[Ennen](experiment_results/price_trace_memory.json) |
[Jälkeen](experiment_results/price_trace_memory_post.json) |
[Toisto](scripts/price_trace_memory.py)

10 000/30/100, A, 2129, kierrokset 301–308 samasta tallenteesta,
sama Rust-kirjasto. Jokainen simulaatioaskel loi Pythonissa
10 000 hakemistoa, vaikka koko kaupankäynti suoritettiin Rustissa
eikä Python käyttänyt niitä. Kierrosolio omisti sovittimen, joka
puolestaan piti kierrosolion hengissä. Kyseessä oli vapautumisen
viive, ei näyttö pysyvästi hukatusta muistista.

- Pythonin hakemisto rakennetaan ensimmäisessä haussa. Aiemmat
  muutokset ovat silloin suoraan sen lähdetaulukossa. Jo rakennettu
  hakemisto päivitetään yhä kuten ennenkin. Omistajan asentama
  sovitin viittaa kierrosolioon heikolla viittauksella.
- Ilman ylimääräistä roskankeruuta ennen loppua prosessin yksityisen
  muistin suurin askelten välissä havaittu arvo laski 1 285,05 → 647,75
  MiB. Ensimmäisen kahdeksan askeleen jälkeen prosessin työjoukon
  käynnistyksestä laskettu huippu oli 1 429,55 → 801,88 MiB.
  Pakotettaessa keruu joka toisella askeleella yksityinen muisti oli
  enintään 815,66 → 655,01 MiB. Ei ajastettua keruuta varsinaiseen ajoon.
- Molemmissa toistoissa ennen ja jälkeen samat 2 098 236 kauppaa
  ja samat päätöstarkisteet joka askeleella. Toistot eivät ole uusia siemeniä.
  Ei ajoaikaväitettä näiden lyhyiden muistimittausten perusteella.

Rust-korin lisätestissä verrataan täydelliseen järjestykseen
sekä jokaista aktiivista tarveriviä että niiden yhteistä voittajaa
5 × 1 000 tapahtumassa. Mukana tasatilanteet, hylkäykset, sulkemiset ja
uudelleen avautuvat mahdollisuudet. Kun ostaja hankkii X:n maksamalla
Y:llä, hänen X-varastonsa ei voi saman vaihdon vuoksi pienentyä.
Testigeneraattorin versio, joka satunnaisesti pienensi sitä, ei
kuvannut tämän vaiheen tilasiirtymää. Väärä vastatapaus poistui
korjaamalla testin tapahtumasuunta, ei vaihtojärjestystä.

### Ensimmäiset tarjoukset ja uudelleenvalinta, 24.12.

[Koesarja](experiment_results/price_search_screen.json) |
[Valintakriteerit](scripts/price_search_screen.py) |
[Kääntäminen](scripts/build_price_variant.ps1) |
[Yhdistelmän mittaus](experiment_results/price_bench_combo_hot.json)

Yksi ja sama vertailukirjasto `buffer`. Molemmissa aina optimoitu
sarjallinen per-agentti-kori. Aikapari koostuu kopiosta samasta
lähtötilasta kummallakin versiolla. Ensimmäistä paria ei lasketa,
suoritusjärjestys vuorottelee. **Luku on parikohtaisten
nopeuskertoimien mediaani**, yli 1 nopeuttaa. Kierrokset 16, 51, 251:
10 000/100/100, 2039, retail, neljä paria, yhdistelmässä kahdeksan.
Kierros 491: 3 000/30/100, 2129, V, kuusi paria. Mukana vain
`engine.step` (ei erillistä raporttia, tiedostoa tai vertailua).

| Muutos mittauskopiossa | 16 | 51 | 251 | 491, pienempi |
|---|---:|---:|---:|---:|
| [Pisteytys kaveri kerrallaan](scripts/price_search_variants/bycontact.patch) | 0,993 | 1,036 | 1,028 | 0,888 |
| [Voittaja ja hyväksyntähistoria yhdessä](scripts/price_search_variants/combo.patch) | 1,104 | 1,147 | 1,087 | 1,064 |
| [Osamaksun jälkeinen mitätöinti vasta sulkeutuessa](scripts/price_search_variants/gating.patch) | 0,972 | 0,936 | 1,034 | 1,022 |
| [Vastalinkin hakuvihje](scripts/price_search_variants/hint2.patch) | 1,003 | 1,022 | 1,039 | 1,021 |
| [Oma hyväksyntähistoria kaverijärjestyksessä](scripts/price_search_variants/obs.patch) | 1,056 | 1,137 | 1,107 | 1,043 |
| [Ensimmäiset hinnat kahdeksalle säikeelle](scripts/price_search_variants/par.patch) | 1,040 | 0,783 | 0,856 | 1,022 |
| [Tarjousmuistin uudelleenkäyttö](scripts/price_search_variants/scratch24.patch) | 1,038 | 1,014 | 1,056 | 1,064 |
| [Yksi ehdokas ilman erillistä vektoria](scripts/price_search_variants/solo.patch) | 0,957 | 1,018 | 1,036 | 1,017 |
| [Uudesta tarjouksesta vain parempi päivittää voittajaa](scripts/price_search_variants/winner.patch) | 1,024 | 1,039 | 1,146 | 1,014 |

Seulassa vähintään 3/4 pareista nopeampia, myös kummankin
suoritusjärjestyksen mediaani parempi ja parien mediaanin lisäys yli
2 % sekä yli mediaanipoikkeaman. Edellytys sekä 51:llä että 251:llä.
Tämä on jatkomittauksen peruste, ei tilastollinen merkitsevyysraja.
Seulan läpäisivät `obs`, `winner` ja `combo`. Rivien nimet on yhdistetty
koetunnuksilla, ei JSON-avainten ja selitteiden järjestyksellä.
Pienemmän mallin tuloksia ei yhdistetä isoihin.

**Johtopäätös:** yhden toimijan korin ensimmäisten hintarivien
jakaminen suoraan Rayon-tehtäviksi hidasti. Hylätään myös muut
yksittäiset muutokset, jotka eivät ylittäneet seulaa. `hint2`
on ensimmäinen ajokelpoinen hakuvihjeversio: kolme diagnostista
kutsua tarvitsee alkuperäisen haun ilman vihjettä. `scratch24`
on oma koenimi, ei aikaisempi `reuse`-kirjasto.

Yhdistelmässä huonompi ehdokas ei ole tarpeeton: se tallennetaan
aina varalle ja nostetaan esiin aiemman parhaan sulkeuduttua.
Vain aidosti paremman ehdokkaan lisääminen vaatii uuden voittajan
julkaisun. Oman hintahistorian yhteenlasku tehdään kaveri kerrallaan
samassa järjestyksessä kullekin tavaralle. Toteutunut maksu
vanhentaa kyseisen tavaran tiedon välittömästi. Ei toisten havaintoja,
tulevia hintoja tai kulttuurikorin muutosta. Yhdistelmä voitti
22/24 suurta aikaparia. Ei näyttöä että yhteishyöty olisi erillisten
hyötyjen tulo tai että molemmat ovat tarpeen.

Lisäksi [pieni ja keskikokoinen](experiment_results/price_audit_combo_small.json)
sekä [suuri](experiment_results/price_audit_combo_hot.json)
tapahtumatarkistus: täydellinen sarjahaku vs yhdistelmä. Yhdeksän
askelta kolmesta pienemmästä lähtötilasta ja kolme erillistä kokonaista
askelta suuresta: kaikki 4 874 968 yritystä samassa järjestyksessä ja
13 sarakkeen bittitasolla, 4 192 668 kauppaa ja 682 300 hylkäystä,
71 tilataulukkoa, 78 mittaria ja 9 laskuria samat.
Ei uuden talouspolitiikan valinta eikä väite pitkästä ajoajasta.

### Pitkän nopeusvertailun tarkistukset ennen jatkoa

Alkuperäinen 250 kierroksen mittaus on tarkistettu. Älä käynnistä
sitä toista kertaa. Seuraavaksi 500 ja 1 000, mikäli molemmissa
eheys, jälki ja nopeus riittävät. Kahdessa erillisessä mittaussarjassa
tutkitaan lisäksi hakumuutoksia; **älä vaihda** tämän pitkän sarjan
binääriä tai aloitusasetuksia niiden perusteella. Tutkitaan, kestääkö
sama vauhti tuhansia kierroksia. Jos täysikokoisen verkon viimeinen
sata kierrosta pysyy alle 10 sekunnin keskimäärin, tekninen tarkistus
pysyy puhtaana ja tilaa sekä aikaa on, jatkoehdokkaat ovat 2 000
ja 3 000. Lopetusta ei valita havaitun elintason tai kriisin
perusteella. Ei eri mallien aikojen tai hyvinvointilukujen yhdistelyä.
Tarkista myös ääriajat ja tulokset jaksoittain, mahdolliset sääntöjen
rikkomiset, kiinteä kori ja elintason eri kohdat. Tilalokeista ei voi
päätellä yksilöiden yli ajan tapahtuvia tulosiirtymiä.

[Erillinen ajanotto](scripts/price_timed_resume.py) toimii 250:n
jälkeen vain samassa kokeessa: raportointi ja viiden välein tehtävä
normaali tallennus mukana kuten ennen. Erota uusien kierrosten
summasta koko jatkokomennon sisäinen odotusaika sisältäen tilan
lataamisen, tulosten uudelleen lukemisen, tiivisteet ja ylimääräiset
kopiot. Jälkimmäinen **ei** sisällä Pythonin käynnistymistä,
erillisiä ennen ja jälkeen tehtyjä lähdeaineistojen tarkistuksia,
muita erillisiä kokeita eikä ajojen välisiä taukoja. Ensimmäisistä
250 kierroksesta ei ole vastaavaa erillistä odotusajan mittausta.
Aiemman ajan mukaan laskettua odotusaikaa ei merkitä mitatuksi.

Joka välietapissa tarkista alkuperäisiin 50 kierrokseen nähden
jokainen 78 luvun raportti ja kuusi tallennetta kokonaan. Vertaa
valituilla kypsillä kierroksilla myös hylätyt yritykset täydelliseen
hakuun. Yksittäistä lisäoptimointia arvioidaan samasta tilanteesta
vuorotellen, ei vertaamalla kahta eri ajankohtaa tai taloutta.
Tarkistukset eivät vahvista rahakäyttäytymistä tai muuta talousmallin
laatua.

### Lisätarkistus ennen pitkiä toistoja: mitä 10 000 hengen ajossa on mitattu?

Nopeusvertailun `retail` käyttää aiempaa suhteellista kulutussääntöä,
ei perustarpeet turvaavaa uutta sääntöä. Jo aiemmin tunnistettu
raporttiero näkyy koepisteessä 250: vanhan lukutavan kiinteän korin
mediaani 2,689, juuri käytetyillä painoilla siitä kirjattu 2,722.
Jälkimmäisessä 12/10 000 jäisi ainakin yhdessä tavarassa alle
99 % sen alkuperäisestä perustarpeesta. Tämä ei vielä anna aineellista
toteumaa: vanha sääntö saattoi kirjata pienen jäännöksen ostetuksi.

Verrataan valikoiduilla kierroksilla 101, 201, 250, 501, 1 001,
2 001 ja mahdollisesti 3 001 (viimeinen yksi erillinen askel) täyden
ja nopean haun tarjouksia samoista tallenteista silloin, kun
lähtötila on tallessa. Kierroksen 250 alku ei ole tallessa, joten
sitä ei saa esittää tavarataseella tarkistettuna. Käytetään sen
sijaan 251:tä. Kullekin valitulle askeleelle:

1. Vaadi samat yritykset, tilat, laskurit ja raportit, myös
   aikaisempien lokien suhteen silloin kun lokihavainto on olemassa.
2. Tee tavaratase henkilön ja tuotteen tasolla erillisellä
   jäljityksellä. Laske toteutuneet peruspuutteet ja pyöristykseltä
   piiloon jääneet. Vertaa omalla ajalla hoidettavissa olleisiin.
3. Erottele julkaistu kiinteä kori, saman päivän kirjattu kori ja
   fyysinen toteuma. Erottele myös tavoitealitus kulutusmäärässä ja
   tulevaan ostovoimaan perustuva odotusvaje. Älä korjaa julkaistuja
   lokeja jälkikäteen. Ei uusia ajonopeuksia jäljityksestä.

### Neljä hakua kuudessa lähtötilassa 26.12.2026

[Ensimmäinen mittaus](experiment_results/price_search_factorial.json) |
[toinen](experiment_results/price_search_factorial_b.json) |
[koonti ja päätösvertailu](experiment_results/price_search_checks.json) |
[laskenta](scripts/price_search_checks.py)

Kaikki 10 000/100/100, 8 säiettä, Idle. Sama `buffer`-niminen
vertailukirjasto eri taloussäännöillä. A = aikapuskuri, V =
varastopuskuri, kumpikin perustarve ensin. R = `retail`, vanhempi
suhteellinen kulutussääntö ja eri tavoitepäätös. Ei uusia
taloussääntöjä. Samasta lähtötilasta neljä versiota, yksi
lämmittelynelikko pois ja kahdeksan nelikkoa ajoitettuna.
Joka versio jokaisessa sijassa kahdesti ja kaikki 12 mahdollista
suunnattua vierekkäisparia kahdesti nelikkojen sisällä.
Yksi versio / prosessorimittaus kerralla, ei samanaikaisia ajoja.
Kloonaus, vertailut, erillinen lisäraportti ja levy pois,
**vain engine.step**. Aiemman seulan raja samalla tavalla:
vähintään 6/8 voittoa, myös kummassakin ajojärjestyksessä mediaani
yli yhden, ja mediaanihyöty sekä yli 2 % että yli mediaanipoikkeaman.

| Tila, siemen ja kierros | Vertailu s | Yhdistelmä s | Oma havaintohistoria | Voittaja | Yhdistelmä | Voittajan lisä historiaan |
|---|---:|---:|---:|---:|---:|---:|
| R 2039, 251 | 5,151 | 4,543 | 1,066 | 1,000 | 1,107 | 1,020 |
| R 2039, 501 | 4,562 | 4,309 | 1,068 | 1,072 | 1,096 | 1,036 |
| A 2129, 451 | 4,497 | 3,824 | 1,146 | 1,062 | 1,167 | 1,008 |
| A 2131, 451 | 4,702 | 4,099 | 1,113 | 1,049 | 1,161 | 1,045 |
| V 2129, 451 | 6,273 | 5,930 | 1,047 | 1,036 | 1,045 | 1,035 |
| V 2131, 451 | 6,611 | 6,044 | 1,059 | 1,014 | 1,097 | 1,048 |

Kaksi ensimmäistä lukua ovat aikojen mediaanit. Neljä seuraavaa
ovat **saman nelikon aikojen suhteen mediaaneja**, eivät mediaanien
osamääriä. Yli 1 on nopeampi. Yhdistelmä voitti 47/48 paria, kuusi
kuudesta eri lähtötilasta täytti ehdon. Tilakohtaisten nopeuskertoimien
mediaani 1,102, vaihteluväli 1,045–1,167. Havaintojen uudelleenjärjestely
yksin 43/48 ja 4/6, voittajien päivitys yksin 36/48 ja 3/6. Lisättäessä
voittajamuutos jo käytössä olevaan historiatietoon 36/48 ja vain
2/6, molemmat V-tiloja. Toisin päin 43/48 ja 5/6. Lähellä rajaa
olevien kertoimien valinnassa käytetään pyöristämättömiä lukuja.

Kaikkien 216 askeleen (myös lämmittelyt) tilataulukoiden sisältö,
muoto ja tietotyypit täsmäsivät kunkin lähtötilan sisällä, samoin
raportit ja laskurit. **Erillisissä** täydellisen haun ja yhdistelmän
tapahtumatarkistuksissa samoista kuudesta lähtötilasta 6 363 085
yritystä: 5 083 041 kauppaa ja 1 280 044 hylkäystä, samat 13 kenttää
samassa järjestyksessä, 71 tilataulukkoa, 78 mittaria ja 9 laskuria.
R 251 kuuluu myös edelliseen kokeeseen eikä ole uusi riippumaton
havainto. R-ajoista tarkistettiin tässä myös vertailukirjaston
erillinen tavarataseajo ja yritysten tunnisteet. Koontitestin
ensiversiossa oli väärän pituinen asetusten vertailuarvo; korjattu
vastaamaan tarkistettavaa kolmikkoa (Idle=64, 8 säiettä, 8 toistoa).
Ajoaineistoa ei muutettu. [Tapahtumat R](experiment_results/price_audit_combo_hot.json),
[A ja V 2129](experiment_results/price_audit_combo_100_2129.json),
[A, V 2131 ja R 501](experiment_results/price_audit_combo_100_2131.json).

**Päätös:** yhdistelmä on jatkotestin arvoinen tasaisen kokonaisedun
vuoksi. Yksinään kumpaakaan ei voi pitää yleispätevänä. Älä kerro
nopeutuskertoimia keskenään äläkä vaihda pitkässä mittauksessa jo
käytössä olevaa kirjastoa. Seuraava hyväksyntä edellyttää pidempää
vertailua, jossa myös tilan jatkuvuus ja tallennuksesta käynnistys
tarkistetaan. Ei näyttöä koko simulaation 10 %:n nopeutumisesta.

### Ennen jatkotestiä: pysyykö yhdistelmä täsmälleen samalla uralla?

Kolme erillistä 50 kierroksen uusintaa 451–500, koko 10 000/100/100:
R 2039 (sisältää tunnetun voimakkaan laskuvaiheen), A 2129 ja V 2131.
Valinta on ehdollinen jo tunnetuille kuormille. Ei kolmea uutta
riippumatonta taloutta. Näin saadaan sekä vertailu pitkään sarjaan
että kahden erilaisen päivittäisen budjettipäätöksen lähtötiloihin.
A ja V kummastakin toisen siemenen yhden kierroksen päätökset on
jo tarkistettu erikseen. Erillinen `combo`-kirjasto ja muuttamaton
`buffer`-kontrolli, molemmat toteutuskelpoisten yhdistelmien haulla.
Tälle kokeelle vertailuversio on siis pitkässä kokeessa käytetty
nopeutettu haku, ei joka askeleella hidas täydellinen uudelleenlasku.

- Vain sama aloitustila, **ei** kontrollin seuraavan tilan
  syöttämistä ehdokkaalle. Täydellinen järjestetty päätösten vertailu
  13 kentällä joka askeleella. Tarkista lisäksi kaikki tilataulukot
  tavuina, laskurit, 78 tulosta ja aiempi historia, A/V:llä myös
  hyväksyntöjen ja julkaistujen hintojen aiemmat tunnisteet.
- Kierroksella 475 lataa ehdokas uudelleen sen omasta tavallisesta
  tilatiedostosta. Kontrolli jatkuu muistissa. Lopputilaa verrataan
  alkuperäiseen tallenteeseen. Ei jälkikäteen korjattuja arvoja.
- Tee erillinen ajanotto ilman lisälokitusta vasta läpäisyn
  jälkeen. Sama laskenta, normaali raportti sekä tilan kirjoitus
  viiden kierroksen välein (ei pakkausta). Lämmitä kumpikin,
  vuorottele suoritusjärjestystä jokaisella kierroksella. Ilmoita
  parikohtaiset suhteet sekä koko jakson ajansäästö. Järjestys-
  ja tallennusherkkyys erikseen. Ei uutta oletuskirjastoa.

## Pitkä 10 000/100/100-koe 26.12.2026

[Aikajana ja tarkistukset](experiment_results/price_timeline_3000.html)
| [kierrosrivit](experiment_results/price_timeline_3000.csv)
| [aikajanan tarkisteet](experiment_results/price_timeline_3000.json)
| [yhdistämisen tarkistus](experiment_results/price_verified_3000.json)
| [sama työtila](PRICE_TRIAL_HANDOFF.md)

**3 000 kierrosta, 5,158 s/kierros, 4 h 17 min 55 s yhteensä**
varsinaista laskentaa, raporttia, tuloslokin tyhjennystä ja 600
pakkaamatonta tilatallennusta. Ensimmäiset 2 000 vastaavasti
2 h 52 min 36 s. Yksi talous, siemen 2039, tutkimusversio R
(`retail`, oma havaintojakso, neljän jakson hintamuisti,
suhteellinen puutteiden jako ja vanha ylijäämäsääntö).
Yksi CPU-kone, Idle, kahdeksan Rayon-työntekijää, sama erillinen
`buffer_native`-kirjasto alusta loppuun. Ei vaihdettu myöhempään
`combo`-kokeeseen kesken mittauksen. Kirjaston nimi ei tarkoita
tässä aikapuskuria. Kaikki 100 tuotetta ja 100 paikkaa käytössä.
Sitoumukset välittömiä, oman korin uusinta jokaisen kaupan jälkeen.

| Kierrokset | s/kierros | p90 | Hitain | Jatkoprosessi s/kierros |
|---|---:|---:|---:|---:|
| 1–100 | 4,443 | 5,744 | 6,506 | ei mitattu |
| 101–250 | 5,569 | 6,414 | 7,048 | ei mitattu |
| 251–500 | 5,189 | 6,056 | 7,207 | 5,692 |
| 501–1 000 | 5,201 | 6,121 | 7,143 | 5,722 |
| 1 001–2 000 | 5,178 | 6,217 | 10,676 | 5,639 |
| 2 001–3 000 | 5,119 | 6,194 | 7,691 | 5,599 |
| 101–3 000, täydet tuttavapiirit | 5,183 | 6,195 | 10,676 | ei koko väliltä |
| 1–3 000 | 5,158 | 6,184 | 10,676 | ei koko väliltä |

- Koko ajossa laskentaa keskimäärin 4,742 s, raporttia ja lokia
  0,163 s sekä tallennusta 0,254 s. Koko kierroksen mediaani
  4,971 s. Viimeiset sata 4,993 s. 2 999/3 000 enintään 10 s.
  Kierros 1 755: laskenta 8,840, raportointi 0,221 ja tilan kirjoitus
  1,615 s. Syy ei ole yksin tallennus, mutta ulkoista syytä ei tunneta.
  Keskimääräinen välitavoite saavutettiin, ei tiukkaa kierroskohtaista
  takuuta eikä vielä kolmea tuntia 3 000 kierrokselle (3,6 s/kierros).
- Oikeanpuoleinen sarake sisältää myös normaalin ajastuksen ulkopuoliset
  tarkistukset, historian käsittelyn ja erilliset tilakopiot
  **jatkoprosessien aikana**. Kierroksilla 251–3 000 niihin meni
  lisäksi 1 326,8 s. Yhteensä 15 521,9 s / 2 750 = 5,644 s/kierros.
  Jatkoprosessien välisiä taukoja, erillisiä koesarjoja ja tutkimusanalyysejä
  ei lasketa mukaan. Koko 3 000:n seinäkelloaikaa ei mitattu samoin.
  Jatkojen lokit: [500](experiment_results/price_wait_250_500.json),
  [1 000](experiment_results/price_wait_500_1000.json),
  [2 000](experiment_results/price_wait_1000_2000.json),
  [3 000](experiment_results/price_wait_2000_3000.json).
- 2 922 259 512 kirjattua vaihtoyritystä, 2 439 564 848 sitovaa
  kauppaa. Tämä ei ole haussa tutkittujen yhdistelmien lukumäärä.
  Sata tunnettua tuttavaa koko väestöllä kierroksesta 101 alkaen.
  Ei pelkkä aloitusnopeus eikä vertailu vanhaan C-ajoon.

### Täysi haku ja tavaratase

Täydellinen sarjahaku samoista tallenteista kierroksille
[101, 201 ja 251](experiment_results/price_target_material_250.json),
[501](experiment_results/price_target_material_500.json),
[1 001](experiment_results/price_target_material_1000.json) ja
[2 001](experiment_results/price_target_material_2000.json).
Kaikki 6 030 684 yritystä ja 4 963 860 hyväksyntää täsmäsivät,
samoin hylkäykset, järjestys, 71 tilataulukkoa, 78 tulosta ja
yhdeksän laskuria. Historialoki verrattiin uudelleen myös silloin,
kun alkuperäinen testi tehtiin ennen seuraavan jakson jatkoa.
[3 001](experiment_results/price_target_material_3000.json) on
lisäksi erillinen askel päätepisteestä: 955 440 / 816 852,
sama tulos. Kaikkiaan 6 986 124 yritystä, 5 780 712 hyväksyntää.
**Ei** koko 3 000 kierroksen uusintaa täydellisellä haulla.
R:n lähimpänä olevan talouspolitiikan tulokset eivät automaattisesti
periydy toiselle kulutussäännölle eivätkä todista vastaavuutta
alkuperäisen C-toteutuksen kanssa.

| Tarkistus | Kiinteä kori julkaistu | Käytetty kori, kiinteä mediaani | Alle 99 % perustarpeesta kirjattu / fyysinen | Pieniä poistettuja loppuja |
|---|---:|---:|---:|---:|
| 101 | 3,801 | 3,852 | 0 / 0 | 28 449 |
| 201 | 3,549 | 3,593 | 1 / 1 | 28 395 |
| 251 | 2,670 | 2,702 | 13 / 13 | 19 842 |
| 501 | 2,117 | 2,137 | 10 / 10 | 17 940 |
| 1 001 | 2,688 | 2,724 | 8 / 8 | 19 952 |
| 2 001 | 3,345 | 3,395 | 5 / 5 | 17 252 |
| 3 001 | 4,013 | 3,977 | 6 / 9 | 15 607 |

Jokaisella rivillä 10 000 henkilöä. Käytettyjen painojen mukainen
kirjattu ja fyysinen kiinteän korin mediaani samat taulukon
tarkkuudella. Julkaistu vanha indeksi ehti vaihtaa painoja ja voi
siis liikkua kumpaankin suuntaan suhteessa toteutuneeseen koriin.
Elintason määrämediaani ei vaadi korin jokaista tuotetta. Vaje
tarkoittaa tässä yksittäisen tuotteen alkuperäistä perustarvetta,
ei korotettua tavoitetta eikä tulevan kauden odotusta.
Taulukon viimeinen sarake on tuote–henkilösoluja, ei henkilöitä.
Tarkastelun kohteena on myös yksittäinen havainto, joka mahtuu
yhteismäärien pyöristystarkkuuteen.

### Peruskori: mikä aiheutti kolmen henkilön eron?

[Henkilötason tarkistus](experiment_results/price_household_accounts.json):
seitsemän erillistä yhden kierroksen uusintaa yllä olevista tiloista,
10 000 henkilöä kussakin. Viimeinen on kontrolli tilan 3 000 jälkeen,
**ei** pitkän ajon toteutunut kierros. Raja on vähintään yksi tuote
alle 99 % alkuperäisestä perustarpeesta.

- Vanhalla suhteellisella ajan jaolla 43 kirjattua ja 46 fyysistä
  alitusta 70 000 henkilökierroksella. Pelkkä yhteismäärä voi peittää
  yksittäisen tuotteen puutteen. Vajeita oli yhteensä 611 tuotesolussa.
- Kaikki kolme kirjaamatta jäänyttä henkilöä (1130, 4046, 5384)
  löytyivät tarkistuksesta 3 001, yhteensä viidestä solusta.
  Toimija 1130 sai g0:aa 0,6667, g1:tä 3,6667 ja g3:a 15,6667.
  Kirjanpitoon tuli 1, 4 ja 16. Kaupan 0,5:n vähimmäiserä ei ole
  peruste lukea jäljelle jäänyttä kolmannesta syödyksi. Pelkkä pienten
  jäännösten valmistus poisti nämä kolme mutta jätti 43 muuta.
- Jokaisella 46:lla oma aika olisi riittänyt puuttuviin
  perustarpeisiin: enimmäisvaatimus 318 629 / 338 350. Suhteellinen
  aikaleikkaus koski myös peruskoria, koska korkeampaa tavoitetta
  käsiteltiin samanaikaisesti. Kun peruspuutteet valmistettiin ensin,
  fyysisiä alituksia ei jäänyt. Tulos oli sama, kun pidettiin ensin
  kaikki kaupat samoina ja kun tehtiin kustakin alkutilasta erillinen
  askel kullakin kolmella säännöllä.

Nopeusvertailun R-historia säilyy entisellään. Uudempien kokeiden
`baseline` pitää nämä asiat erillään. Yhden askeleen koe ei todista
uuden säännön pitkän ajan vaikutusta. Hankintojen tai talouskasvun
muutosta ei päätellä kolmesta kirjauserosta.

### Jatkotestin tulos 26.12.: sama ura, todellinen lisänopeutus

[Päätöstarkistus](experiment_results/price_search_continuity_trace.json) |
[Ajastus](experiment_results/price_search_continuity_timed.json) |
[Työkalu](scripts/price_search_continuity.py) |
[Toistaminen](PRICE_TRIAL_HANDOFF.md)

Kummassakin sarjassa 451–500 kolmesta jo tunnetusta taloudesta,
10 000/100/100. Molemmat käyttävät toteutuskelpoisten yhdistelmien
hakua. R on 3 000 kierroksen mittauksen talous, A ja V eri sääntöjä
ja eri siemeniä. **Vain saman rivin sarakkeet ovat nopeuspareja.**
Ei kolmen taloussäännön arvojärjestys. `combo` käyttää samaa
vaihtojärjestystä, jättää tarpeettomia voittajan päivityksiä pois
ja käyttää omia hinta- ja havaintorivejä uudelleen. Myös vielä
huonompi vaihtoehto säilytetään myöhempää tarvetta varten.

| Aineisto | Yrityksiä | Kauppoja | Kontrolli s/krs | Yhdistelmä s/krs | Aikaa säästyi | Nopeampi | Pari: mediaani / MAD |
|---|---:|---:|---:|---:|---:|---:|---:|
| R 2039 | 45 187 220 | 37 896 775 | 5,193 | 4,745 | 8,63 % | 45/50 | 1,106 / 0,040 |
| A 2129 | 56 170 863 | 43 941 238 | 5,260 | 4,709 | 10,48 % | 45/50 | 1,120 / 0,051 |
| V 2131 | 50 765 557 | 40 109 617 | 7,441 | 7,043 | 5,36 % | 42/50 | 1,053 / 0,033 |
| Yhteensä | 152 123 640 | 121 947 630 | 5,965 | 5,499 | 7,81 % | 132/150 | ei yhdistetty |

Kaikki 13 päätöskenttää samassa järjestyksessä, myös 30 176 010
hylättyä yritystä. Samat mittarit ja päivittäiset tilat, uusinta
kierroksen 475 oman tallenteen kautta, 500:n tila verrattu
alkuperäiseen. Normaalissa erillisessä ajanotossa muuttumattomat
tunnusluvut ja laskurit, tilannekuvat ja 71 taulukkoa tarkistettu
myös tallennuksista. Yksi lämmittelypari kullekin pois. Raportti,
lokin tyhjennys ja joka viides tallennus mukana. Tarkistuslukeminen,
käynnistys, kirjastojen valinta ja lisädiagnostiikka eivät ole
normaalin kierroksen kustannuksia.

- 894,72 → 824,82 s (1,085×). Säästö 69,90 s; pelkän askeleen
  säästö 69,68 s. Raportoinnin ja levytoimintojen erot selittävät
  hyvin vähän. Tallentavilla kierroksilla voittoja 29/30 ja ajansäästö
  8,69 %, muilla 103/120 ja 7,54 %.
- Molemmissa suoritusjärjestyksissä parien mediaani oli aina yli yhden.
  Kaikki yhdeksän osatestiä ylittivät ennalta asetetun rajan
  (kaikki, tallentavat, muut × kolme aineistoa). Nämä ryhmät eivät
  ole riippumattomia. Hyväksytään erilliseksi tutkimuskoosteeksi
  seuraaviin vertailuihin. Oletusasennusta ei vaihdettu.
- 4,745 s koskee R:n tätä 50 kierroksen jaksoa. Mitattu pitkä
  keskiarvo on yhä **5,158 s**. Ei uuden version 3 000 kierroksen
  mittausta eikä näyttöä, että nopeuskerroin olisi sama vanhaan
  C-koodiin, CUDA:an tai alkuperäiseen Pythoniin verrattuna.

### Lisäkysymys ennen mittausta: ytimet vai laskennan vähennys?

Kokeessa Rustin sama koritoteutus kahdella kirjastolla ja kahdella
Rayon-työntekijämäärällä: `buffer` ja `combo`, 1 ja 8. Yksi mittaus
kerrallaan. R:n aiemmat kuusi täyden haun tarkistuskierrosta saman
pitkän ajon sisältä (101, 201, 251, 501, 1 001, 2 001) sekä A 2129
ja V 2131 kierros 451. Aina sama aidosti saavutettu lähtötila
kaikille neljälle vaihtoehdolle. Samat 100 tuotetta ja 100 paikkaa.
Tarkista myös hylätyt päätökset ennen ajanottoja.

- Kummallekin säiemäärälle erillinen prosessi, molemmille Idle.
  Kierrokset eivät mene päällekkäin. Kummallekin kirjastolle
  lämmittely ennen ajanottoa. Kaksi tasapainotettua neljän toiston
  sarjaa jokaisessa lähdössä (8 mittausta / vaihtoehto / tila).
- Rajaus: normaali `engine.step()` tilannekuvineen, erikseen
  prosessin CPU-sekunnit suhteessa kuluneeseen aikaan. Ei
  tilan kloonausta, lisädiagnostiikkaa, aineiston tarkistusta,
  Pythonin erillistä raporttia, levyä, käynnistystä tai viestitystä.
  Yksi Rayon-työntekijä ei ole koneen sitominen yhteen ytimeen.
- Vertaa 1 → 8 kummassakin kirjastossa ja kirjastojen eroa
  kummallakin säiemäärällä. Samanlainen hyväksyntäraja kuin
  edellä: vähintään 6/8 voittoa, mediaanietu yli 2 % ja yli
  suhdelukujen mediaanipoikkeaman, mediaanietu molemmissa
  suoritusjärjestyksissä. Pienestä erosta ei päätellä syytä.
  Tätä ei verrata GPU-tulokseen eikä väitetä pitkän simulaation
  seinäkelloajaksi.

### Työntekijämäärä koko kierroksessa: rajaus ennen mittausta

Erillisessä askeleen mittauksessa ei ole kapasiteettiraporttia,
joka käyttää Rayon-säikeitä itsenäisiin tehtäviin. Siksi toinen koe
R:n siemenellä 2039, kierrokset 451–500, samoilla neljällä
kirjasto- ja työntekijäyhdistelmällä. Myös laskuvaihe sisältyy.
Se ei ole koko pitkän ajon uusi mittaus. Kukin yhdistelmä etenee
omasta tilastaan. Lämmittelyt, alku- ja lopputilan lataus,
prosessien välinen viestintä ja vertailut pois, tilatallennus
viiden kierroksen välein ja raporttien kirjoitus mukana. Ei muuta
kuormitustestiä samanaikaisesti.

Vaihda mittausjärjestystä joka kierroksella. Tasapainota kaikkien
neljän vaihtoehdon keskinäinen järjestys myös kymmenellä tallentavalla
ja 40 muulla kierroksella erikseen. Sama osumatarkkuusraja kuin
edellä. Vertaa kokoajan lisäksi raportin ja simulaatioaskeleen
osuuksia. Tarkista kunkin nelikon kaikkien 71 taulukon sisältö,
laskurit sekä samat 78 mittaria kuin alkuperäisessä aineistossa.
Tässä ajanotossa ei tallenneta yritysjälkeä. Edellisten testien
tapahtumatarkistuksia ei lasketa toistamiseen.

## Mistä nopeus tuli? Yksi vai kahdeksan CPU-työntekijää

[Askelkoe](experiment_results/price_search_workers.json) |
[Toistot lähtötiloittain](experiment_results/price_search_workers/) |
[Työkalu](scripts/price_search_workers.py) |
[Ajo-ohje](PRICE_TRIAL_HANDOFF.md)

**Ei CUDAa eikä hajautusta monelle koneelle.** Kaikki kokeet yhdellä
CPU-koneella. Ei myöskään kahdeksan samanaikaisen talouden läpäisykoe.
Agenttien [vuorot](native/legacy_search/src/lib.rs#L11802) ovat
sarjallisia. Nykyinen toteutuskelpoisuushaku ei käytä edes vaihtoehtoista
seuraavan toimijan tarjousten ennakkolaskentaa. Valmiiden rivien
[tuotetuntemusta](native/legacy_search/src/signals.rs#L40) ja
[saatavuutta](native/legacy_search/src/availability.rs#L43) voi alustaa
rinnakkain. Muuttuneet tiedot korjataan kaupankäynnin kuluessa. Raportin
[kapasiteettirajat](native/legacy_search/src/planner.rs#L69) ovat
erillinen, hyvin rinnakkaistuva laskenta, joka ei ohjaa kauppoja.

**Kahdeksan alkutilaa × kahdeksan mittausnelikkoa.** 10 000/100/100.
Kierroksen laskenta tilannekuvineen, ei erillistä raporttia, levyä
tai tarkistuksia. Kaikki 256 ajoitettua askelta, 32 lämmittelyä
ja 32 päätösjäljen tarkistusta. Jokaisessa lähtötilassa neljän
yhdistelmän virheetön vastaavuus aiempiin tapahtumatarkisteisiin:
8 170 139 vaihtoyritystä, 6 672 296 kauppaa ja 1 497 843 hylkäystä,
laskettu kerran alkutilaa kohti. Lisäksi samat tilataulukot, laskurit
ja 78 lukua. Ei 320 uuden talouden otos.

| Sama työ | 1 työntekijä, s | 8 työntekijää, s | Ajansäästö 1 → 8 | Nopeampi 8:lla | Raja ylittyi |
|---|---:|---:|---:|---:|---:|
| Pitkän ajon haku (buffer) | 4,974 | 4,927 | 0,94 % | 38/64 | 0/8 tilaa |
| Uusin yhdistelmä (combo) | 4,447 | 4,458 | −0,26 % | 34/64 | 0/8 tilaa |

- **Haun muutos** säästi aikaa 10,61 % yhdellä ja 9,52 % kahdeksalla
  työntekijällä (63/64 ja 61/64 nopeampia; molemmilla läpäisy 8/8
  lähtötilassa). Ajansäästö lasketaan aikojen summista. Rivien ajat
  ovat aritmeettiset keskiarvot. Nykyisen haun vertailu ei eristä
  kaikkia aikaisempia parannuksia eikä ole 2,91-kertaisen
  alkuvaiheen nopeutuksen syyjaottelu.
- Prosessissa kului neljällä eri yhdistelmällä 0,983–0,986 CPU-sekuntia
  kulunutta sekuntia kohti. Keskimäärin noin yhden loogisen
  suorittimen työ, ei mittaus siitä, montako ydintä lyhyt alustus
  käytti. Yksi Rayon-työntekijä ei rajoita koko prosessia yhdelle
  ytimelle. Pelkkä työjonon koon kasvatus ei ratkaise hakua.
- Aiemmassa [CUDA-kokeessa](BASKET_ACCELERATION_EXPERIMENTS.md#inclusive-three-period-gate)
  oli eri taloussäännöt, 10 000/100/100 vain kierrokset 14–16 ja
  keskiarvo 30,478 s. Sitä **ei** jaeta tämän kokeen ajoilla.
  GPU:n nopeuskerroin nykyisillä säännöillä ei ole tiedossa.

### Raportti ja levy mukaan: 50 peräkkäistä kierrosta

[Kaikki ajat ja tunnisteet](experiment_results/price_worker_cycles.json) |
[Toisto](scripts/price_worker_cycles.py)

R, 2039, 451–500, 10 000/100/100. Sekuntia kierrosta kohti, 50
kierroksen aritmeettiset keskiarvot. Viimeistä edellinen sarake
jakaa kymmenen pakkaamattoman tallennuksen ajan kaikille kierroksille.
Rivien pienet pyöristyserot eivät muuta laskentaa.

| Rust-haku | Rayon | Simulaatioaskel | Raportti ja loki | Tallennus | Yhteensä |
|---|---:|---:|---:|---:|---:|
| Pitkän ajon haku | 1 | 4,627 | 0,173 | 0,236 | 5,036 |
| Pitkän ajon haku | 8 | 4,518 | 0,166 | 0,220 | 4,904 |
| Yhdistelmä | 1 | 4,110 | 0,169 | 0,221 | 4,499 |
| Yhdistelmä | 8 | 4,173 | 0,160 | 0,225 | 4,558 |

- **Työntekijöitä 1 → 8:** raportti ja loki nopeutuivat kummassakin
  (38/50 ja 41/50; noin 7 ja 9 ms). Koko kierros ei läpäissyt
  vertailurajaa kummassakaan (32/50 ja 20/50; ajan muutos −2,61 %
  ja +1,30 %). Ei näyttöä, että yksi tai kahdeksan olisi yleisesti
  parempi tässä kuormassa. Ei peruste pakottaa asetusta yhteen.
- **Haku ennen → jälkeen:** kokonaisajasta säästyi 10,65 % yhdellä ja
  7,06 % kahdeksalla (49/50 ja 46/50, kummankin ajojärjestyksen
  mediaanit edullisia). Raja ylittyi myös tallentavilla ja muilla
  kerroilla erikseen kummallakin työntekijämäärällä.
- Kaikissa neljässä jatkossa samat 45 187 220 yritystä ja 37 896 775
  toteutunutta kauppaa laskureista. Sama tila kaikissa neljässä
  **joka kierroksella**, kaikki 78 mittaria kuten alkuperäisessä
  aineistossa. 40 tarkistuspistettä luettu takaisin ja varmistettu.
  Myös historian, asetusten ja kaikkien taulukoiden vastaavuus
  alkuperäiseen lopussa. Aiemmassa saman jakson kahdeksan työntekijän
  kaksinmittauksessa 5,193 → 4,745 s ja tässä 4,904 → 4,558 s.
  Parien sisäinen muutos on olennaisempi kuin eri ajohetkien ero.
- Simulaatioaskel vei 91–92 % kokonaisajasta. Yhdistelmän kahdeksan
  työntekijän sarjassa täydellinenkin raportin ja tallennuksen
  poisto jättäisi 4,173 s, enemmän kuin 3 h / 3 000 kierrosta
  vaatii (3,6 s). Tätä jaksoa ei ekstrapoloida uudeksi pitkäksi
  tulokseksi. Seuraava yhden ajon nopeustesti kannattaa kohdistaa
  varsinaiseen korihakuun. Eri siementen ajo eri ytimillä on eri
  tavoite: enemmän havaintoja tunnissa, ei nopeampi yksittäinen kierros.

### Tarkistukset 26.12.2026

Sama CPU-testisarja erikseen kummallakin tutkimuskirjastolla,
1 353/1 353 kummallakin. Ei kahden riippumattoman testisarjan summa.
[Buffer](experiment_results/price_final_cpu_tests.xml) |
[Combo](experiment_results/price_final_combo_tests.xml).
Kummassakin kirjaston oma hakemisto ennen src-hakemistoa, kahdeksan
Rayon-työntekijää, yksi OpenBLAS-säie, EM_PRICE_LIVE=1 ja
EM_NATIVE_BASKET_SEARCH=auto. Rajaus pytestille:
`tests --ignore-glob='*gpu*' --ignore-glob='*cuda*'`.
Aiemman [yksittäisen virheen](experiment_results/price_full_tests.xml)
selitys ja muutos vain vanhan koepolun testiin:
[arvio](PROJECT_ASSESSMENT_AND_ROADMAP.md#code-and-tests).
Kummassakaan mittauksessa ei asennettu tutkimuskirjastoa.
Alkuperäinen asennettu SHA256
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`
säilyi.
