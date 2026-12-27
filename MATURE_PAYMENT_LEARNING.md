# Oppivatko agentit ennakoimaan maksuvalmiuden hyötyä?

**Kierrokset 380–450, 3000/30/100, siemenet 2039 ja 2053.** Aikaisempi oma
maksukäyttö ennustaa tulevaa maksukäyttöä. Se vaikuttaa myös joidenkin
varastohankintojen määrään. Näyttö ei kuitenkaan riitä siihen, että agentit
oppisivat erityisesti tunnistamaan ne harvinaiset tuotteet, joista on myöhemmin
ratkaisevaa hyötyä silloin, kun muut maksutavat eivät käy.

## Kolme eri kysymystä

1. **Onko omassa historiassa ennustetta?** Kyllä. Samankaltaisista
   harvinaisten tuotteiden hankinnoista 25,74 %:a seurasi maksu samalla
   tuotteella, jos agentti oli käyttänyt sitä maksuna edeltävinä viitenä
   kierroksena. Ilman aiempaa maksua osuus oli 16,00 %. Ero toistui
   molemmissa ajoissa. Samasta tuotteesta voi kuitenkin olla jo varastoa.
2. **Vaikuttaako kokemus ostoon?** Kyllä, yhteisen menekkimuistin kautta.
   Ilman omien kulutusmaksujen lukumäärää 5,81 % harvinaisten ja 3,48 %
   muiden tuotteiden valituista eristä olisi pienentynyt tai jäänyt pois.
   Aiemman maksun *korvaamattomuudesta* ei jää erillistä muistijälkeä.
3. **Ratkaisiko juuri kokemuksen takia hankittu erä myöhemmän maksun?**
   Tiukassa 669 hankinnan vertailussa kahdesti, molemmat harvinaisia.
   Molemmissa tapauksissa samat osapuolet olivat jo vaihtaneet täsmälleen
   samoja tuotteita samaan suuntaan. Kummassakin myös tavallisen
   jälleenmyynnin arvioitu kate oli positiivinen.

Kyse on mallin sisäisestä havaintotutkimuksesta ja yhden muistikanavan
paikallisesta herkkyyskokeesta, ei tietoisen motiivin havaitsemisesta.
Heuristiikka, tietoraja, kauppojen järjestys ja käytettävissä olevat tuotteet
ja kumppanit eivät muuttuneet.

## Aineisto ja rajaus

Toistettiin [päätösten vertailu](INVENTORY_PAYMENT_CHOICES.md) ja
[maksuvalmiuden erätesti](PAYMENT_ACCESS.md) samojen kahden ajon myöhemmissä
vaiheissa. Alkuperäinen neliöllinen perustarve; g0–g7 on tarvemäärältään
alin neljännes pyöristettynä ylöspäin, g8–g29 muut. Ei erityistä
säilyvyysetua eikä agenttiin lisättyä harvinaisuusluokkaa. Käytössä ovat
varasto-oston hintaraja, tarkat varastot ja TCE, kaikki 100 tuttavapaikkaa,
sarjallinen Rust-kori ja uudelleensuunnittelu jokaisen kaupan jälkeen.

- Kierroksilla 380–450 tehtiin yhteensä 10 138 195 kauppaa. Jokaisella
  kierroksella poimittiin samoin kuin aiemmin 300 agenttia siementä kohti:
  agentin numero modulo 10 = (kierros − 1) modulo 10. Näiltä saatiin
  947 853 valittua varasto-ostoa. 9 592 367 tuote-ehdokkaasta 8 813 211
  läpäisi toteutustarkistuksen, myös jokainen valittu. Ehdokkaat ovat
  tuotehaun senhetkisiä finalisteja, eivät kaikki kumppani–vastikeparit.
- Jokaisen päätöksen edellä käytetään viittä kokonaista aiempaa kierrosta,
  myöhemmin kolmea seuraavaa. Kierrokset 375–379 ja 451–453 poistavat
  reunojen katkaisun. Seuranta koskee 530 528 erää, joilla oma yhden korin
  tarve oli jo katettu. Varastoon otettua tuotetta pitää myöhemmin käyttää
  omasta aloitteesta eri kumppanille eri tuotteen kulutusostoon. Ei
  alkuperäiselle myyjälle palautusta, saman vastikkeen takaisinostoa,
  varastovaihtoa eikä saman päivän käyttöä tuloksena.
- Yksi ääni hankintaa kohden: vähintään yksi kriteerin täyttävä myöhempi
  maksu. Sama maksu voi liittyä useaan erään. Riippumattomia talouksia
  on vain kaksi. Määre "uusi vastaanottaja" tarkoittaa, ettei tuote ollut
  kulkenut agentilta tälle kumppanille viiden edeltävän kierroksen aikana
  kummankaan aloitteesta. "Uusi reitti" sallii saman vastaanottajan,
  jos tuotepari tässä suunnassa on uusi. Ei tarkoita koko historian
  ensimmäistä kohtaamista.

## Mitä kokemuksesta välittyy päätökseen?

[Mallin paikallinen menekkilaskenta](native/legacy_search/src/lib.rs)
käyttää tunnettuja vastaanottajia, aiempien luovutusten lukumäärää,
läpinäkyvyyttä sekä omaa menekkiä ja hankintavirtaa. Ostajan oma maksu
ja tavallinen myynti samalle osapuolelle kasvattavat samaa friend_sold-
laskuria. Hyväksyjien lukumäärässä jo positiivinen arvo riittää. Paino
vanhenee kertoimella 0,8, mutta positiivisuuden vaikutus voi säilyä
pitkään. Erillisen maksureservin paino on tässä asetuksessa nolla.
Malli ei kirjaa havaintoa "tämä maksu oli ainoa mahdollinen", eikä
tutkijan vaihtoehtohakua anneta agentille.

Varjolaskurista jätettiin pois aloitteentekijän kulutusostojen yhteydessä
tekemät maksut kierroksesta 375 alkaen. Tätä vanhempi muisti säilyy.
Varjolaskuri alenee ja nollautuu samoissa tuttavapaikoissa kuin elävä.
Hintoja, läpinäkyvyyttä, muita myyntejä, määrähistoriaa, kumppaneita tai
aiempia toteutumia ei lasketa uusiksi. Vertailu eristää tämän laskurin
suoran vaikutuksen **samaan ehdotukseen**, ei koko uuden ostoslistan
toteumaa. Vaikutus voi tulla myös saman vuoron aiemmasta kulutusmaksusta;
tiukassa testissä tällaiset saman tuotteen maksut suljetaan pois.

| Osuus kaikista kyseisen ryhmän varastovalinnoista | Harvinaiset | Muut | g0 yksin |
|---|---:|---:|---:|
| Hankintoja | 304 404 | 643 449 | 28 767 |
| Pienenee tai poistuu ilman maksumerkintöjä | 5,81 % | 3,48 % | 9,34 % |
| Pienenee vähintään 10 % | 0,47 % | 0,16 % | 1,22 % |
| Menettää kelpoisuuden | 0,19 % | 0,09 % | 0,27 % |
| Määrän suhteellinen muutos keskimäärin, nollat mukana | 0,32 % | 0,14 % | 0,62 % |

**Vertailu alkutalouteen.** Muistista poistettavan historian pituus
kasvaa kokeen aikana. Siksi 71 kierroksen sisäistä kasvua ei voi sellaisenaan
tulkita oppimiseksi. Samanpituisissa 20 kierroksen otoksissa, viiden
kierroksen aloitushistorialla, saatiin:

| Mittari | 25–44 | 380–399 |
|---|---:|---:|
| Kaikki hankintapäätökset | 395 658 | 273 311 |
| Harvinaisten osuus päätöksistä | 18,1 % | 31,7 % |
| Pienenee tai poistuu, harvinaiset | 9,27 % | 4,26 % |
| Pienenee tai poistuu, muut | 2,69 % | 2,29 % |
| Tiukka rajaus, harvinaiset | 96 | 66 |
| Tiukoista harvinaisista maksu myöhemmin | 29 / 96 | 24 / 66 |
| Tiukoista harvinaisista ilman yhtään maksuvaihtoehtoa | 0 | 0 |

Tuotteen yleisempi valinta ei tarkoita maksukokemuksesta aiempaa
riippuvaisempaa valintaa. Alkutilat ja pitkäaikaiset muistot eroavat.

## Ennuste ja verrokit

Oma tarve katettu ja samana päivänä ei jo maksettu tällä tuotteella.
Alla osuus hankinnoista, joiden jälkeen tuotetta käytettiin maksuun,
sekä osuus, joille **ostetun erän** poistaminen esti myöhemmän maksun
kokonaan. Ensimmäinen luku ilman aiempaa omaa maksua, toinen kun sellainen
oli edeltävien viiden kierroksen aikana.

| Vertailu, harvinaiset | Paino per ryhmä | Maksu myöhemmin | Uusi vastaanottaja | Ei vaihtoehtoa ilman erää |
|---|---:|---:|---:|---:|
| Vakioimaton | 116 497 / 25 770 | 7,56 → 37,94 % | 5,70 → 23,38 % | 0,42 → 0,59 % |
| Vertailukelpoiset hankinnat | 6 516 | 16,00 → 25,74 % | 11,20 → 14,35 % | 0,58 → 0,95 % |
| Sama agentti ja tuote eri ajankohtina | 12 314 | 19,28 → 28,65 % | 14,68 → 16,78 % | 0,78 → 0,69 % |

Vertailukelpoisten erien maksukäytön ero oli siemenittäin 15,53 → 25,49 %
ja 16,42 → 25,95 %. Ilman erää estyneiden maksujen osuus nousi kummassakin
vertailukelpoisten erien kokeessa, mutta saman henkilön vertailussa
siemenet antoivat eri suunnan. Muiden tuotteiden vastaavien hankintojen
maksukäyttö nousi 17,68 → 24,98 % ja uuden vastaanottajan käyttö
11,17 → 14,20 %. Kokemus ennustaa siis myös muun tavaran käyttöä.
**Korvaamaton maksu uudelle vastaanottajalle** oli harvinaisilla vain
0,38 → 0,43 % vertailukelpoisista eristä; saman agentin vertailussa
0,58 → 0,36 %. Vahvin ennuste koskee toistuvaa käyttöä, ei uutta,
vaikeasti korvattavaa käyttöä.

Vakiointi erikseen siemenittäin: sama tuote, rooli, 20 kierroksen jakso,
osto- ja myyntirajojen yhtäsuuruus, kaksinkertaistuvat varastokatteen,
luovutuskertojen (1 + kerrat) sekä erän hankinta-arvon luokat.
Katearvion luokat ovat 10 prosenttiyksikköä, ääripäät yhdistetty.
Arvio = oma myyntiraja kertaa aiempi nettona läpi päässyt osuus jaettuna
omalla kitkallisella hankintakustannuksella, miinus yksi. Se ei ole
toteutunut voitto. Kummankin ryhmän paino solussa on pienempi solun
havaintomääristä, joten vailla vastinetta olevat solut jäävät pois.
Kun eräarvon ja katteen vakiointi jätettiin pois, maksukäyttö oli
18,46 → 30,74 %. Saman agentin vertailu on erillinen herkkyystarkistus,
ei samanaikainen kaikkien tekijöiden vakiointi.

**Valinta kilpailijaan nähden.** Saman agentin saman päätöksen
harvinaisissa vaihtoehdoissa (molemmilla oma tarve täynnä, sama rooli,
varastokateluokka, rajojen yhtäsuuruus ja enintään viiden prosenttiyksikön
ero katearviossa) oli 5 771 vertailukelpoista päätöstä. Valitulla oli
enemmän aiempia maksuja 14,08 %:ssa ja vähemmän 16,97 %:ssa; muut tasan.
Kun lisäksi rajattiin edeltävä menekki samaan kaksinkertaistuvaan
luovutuskertaluokkaan ja poistettiin saman päivän maksut, 2 145 päätöksessä
luvut olivat 7,04 % ja 9,44 %. Ero oli samansuuntainen molemmilla
siemenillä. Yksi päätös saa yhden painon, jonka sen verrokit jakavat.
Ei näyttöä siitä, että maksukokemus voittaisi muut valintaperusteet.

## Mitä tapahtui, kun muuta maksutapaa ei ollut?

Erillinen [tapahtumavertailu](experiment_results/mature_events.json)
kattaa kaikki agentit, myös ne, jotka eivät tämän jälkeen ostaneet
tuotetta varastoon. Kokemukseksi kelpuutettiin yksi oma kulutusmaksu
kyseisellä tuotteella kierroksessa. Vertailtiin saman agentin saman
tuotteen maksukertoja: olisiko jokin muu maksutuote kelvannut edes
vähimmäiserään samalla hetkellä? Kyseessä on tutkijan mittari,
ei oletus siitä, että agentti havaitsi kaikki puuttuvat vaihtoehdot.

Harvinaisilla 67 968 tällaista maksukertaa. Kun lähtövaraston ja
bruttomaksun suuruusluokat sekä viimeisten viiden kierroksen maksukertojen
luokka pidettiin samoina (paino 1 585 kummassakin ryhmässä):

| Osti tuotetta varastoon | Muu maksutapa mahdollinen | Vain tämä tuote kelpasi |
|---|---:|---:|
| Ennen, kolmen kierroksen päivittäinen osuus | 52,90 % | 54,41 % |
| Samalla vuorolla maksun jälkeen | 55,79 % | 54,66 % |
| Jälkeen, kolmen kierroksen päivittäinen osuus | 52,70 % | 52,73 % |

Tulos ei osoita erityistä varaston täydentämistä korvaamattoman maksun
jälkeen. Kun vakioitiin vain agentti ja tuote, luvut olivat samalla
vuorolla 57,17 vs. 57,40 % ja jälkijaksolla 53,81 vs. 54,21 %.
Vaihtoehtoinen testi, jossa juuri aiempi lisävarasto oli ratkaiseva,
näytti suurempaa hankintataajuutta jo **ennen** tilannetta
(65,53 vs. 77,01 %), ei uutta nousua sen jälkeen (65,11 vs. 68,97 %).
Maksujen toistuminen ja jo olemassa olevat varastokäytännöt ovat
valikoivia. Tässä mitataan ostamista, ei kaikkia toteutumattomia toiveita.

## Erien todellinen hyöty

Poistettiin maksuhetkellä joko yksittäinen hankinta tai vain se määrä,
jonka kyseinen maksukokemuksen kanava lisäsi verrattuna saman kaupan
varjolaskelmaan. Kaikki käytettävissä olevat kumppanit ja maksutuotteet
tarkistettiin uudestaan. Aiemmat fyysiset veloitukset ja varastorajat
rajoittavat poistettavaa määrää kuten [edellisessä testissä](PAYMENT_ACCESS.md).
Koko erä ja osuus ovat rinnakkaisia vertailuja, eivät yhteenlaskettavia.
Alkuperäisen oston vastiketta ei hyvitetä. Muita valintoja ei optimoida
uudestaan. Tämä ei ole toteutunut hyvinvointitappio.

| Rajaus, harvinaisilla / muilla | Hankintoja | Sama tuote maksuksi | Alkuperäinen maksu pienenee | Ei täyttä kertakorvaajaa | Ei mitään maksutapaa |
|---|---:|---:|---:|---:|---:|
| Oma tarve katettu, koko erä | 156 245 / 374 283 | 25 899 / 64 452 | 2 327 / 2 905 | 1 258 / 1 229 | 802 / 805 |
| Tiukka rajaus, koko erä | 337 / 332 | 120 / 69 | 4 / 0 | 2 / 0 | 2 / 0 |

**Tiukka rajaus** vastaa aiempaa 314 tapauksen tutkimusta. Oma tarve
katettu, kyseinen kauppa menettäisi kelpoisuutensa ilman omia
maksumerkintöjä, jokin muu tuote säilyisi ehdokkaana eikä samalla
tuotteella ollut maksettu samana päivänä. Tämä ei väitä, ettei samaa
tuotetta voisi ostaa myöhemmin tai muualta. Harvinaisista 337:stä
303:ssa arvioitu jälleenmyyntikate oli positiivinen, 29:ssä ei ja
viidessä ei ollut riittävää havaintoa katteesta. G0:lla 43 tapausta,
16 myöhempää maksua, yksi alkuperäisen maksun määrään vaikuttava erä,
ei yhtään ilman täyttä vaihtoehtoa.

**Vain lisämäärä.** Omaan tarpeeseen nähden katetuista 530 528 ostosta
36 462:ssa maksuhistoria kasvatti määrää tai mahdollisti oston.
Vain lisämäärän poistaminen pienensi myöhempää maksua 148:n kohdalla,
62:ssa ei ollut täyttä kertakorvaajaa ja kahdeksassa ei osittaistakaan
(6 harvinaista, 2 muuta). Kun saman päivän täydennys suljetaan pois,
30 024 vastaavasta ostosta jää 86 / 34 / 4. Kaikki neljä ovat harvinaisia
siemenellä 2053. Kahdessa oli uusi vastaanottaja, mutta maksukokemuksen
vaikutus oli määrässä eikä koko oston kelpoisuudessa. Kolmen kierroksen
tarkastelu ei mittaa pidemmän varautumisen hyötyä. Aiemman viiden kierroksen
maksu ja kierroksesta 375 vanheneva yhteinen muisti ovat eri mittareita.

**Kaksi tiukan rajauksen tapausta, molemmat siemenellä 2053:**

- Agentti 1463 hankki kierroksella 414 g3:a g17:llä kumppanilta 351.
  Kierroksella 417 g3 oli ainoa maksutapa 232,07 g28:n hankinnassa
  kumppanilta 1434. Sama g3/g28-vaihto oli tehty jo kierroksella 411
  varastoon. Vertailussa poistettavissa oli 2 941,50 alkuperäisestä
  4 651,62 yksiköstä. Oma tuotantoaika olisi riittänyt.
- Agentti 1196 oli maksanut g1:llä viidesti, neljästi ilman muuta
  maksutuotetta. Kierroksella 437 hän osti 1 781,34 g1:tä g14:llä
  kumppanilta 2630. Seuraavalla kierroksella hän maksoi g1:llä
  558,34 g8:sta kumppanille 1188. Ilman erää ei jäänyt maksua.
  Tuotantoaika oli jo valmiiksi riittämätön. Samalla kumppanilla oli
  kuitenkin ollut sama g1/g8-vaihto kierroksella 432 varastoon.

Kumpikin ostaja oli kyseisen tuotteen kauppias ja arvioitu kate oli
positiivinen. Vaihtoketjut ovat yhteensopivia ennakoinnin kanssa,
mutta ne eivät erottele avoimeen käyttöön pidettävää rahaa ennakoidusta
tutun kauppasuhteen tarpeesta. Yleisemmin 802:sta koko harvinaisen erän
varassa olleesta hankinnasta 727 liittyi uuteen reittiin ja 588 uuteen
vastaanottajaan. **Maksuhyötyä on myös tuttujen reittien ulkopuolella;
heikko näyttö koskee nimenomaan tämän hyödyn ennakoimista.**

## Tarkistukset ja toisto

[Valinnat ja eräseuranta](experiment_results/mature_payments.json),
[tapahtumavertailu](experiment_results/mature_events.json),
[212 testiä](experiment_results/payment_mature_tests.xml).
Kummassakin toistossa jokaisen kierroksen mittarit täsmäsivät
alkuperäisiin lokeihin. Ensimmäisessä tarkistettiin kaikki tilataulukot
myös tallenteissa 385 ja 410, toisessa molempien havaintoversioiden
11 284 523 kaupan osapuolet, järjestys, vaihe, määrät, loppuvarastot ja TCE
375–453. Tarvittiin enimmillään 159 rinnakkaista erävertailupaikkaa.
Aiempi kuuden paikan raja poistettiin vain tutkimuskirjanpidosta,
ei simulaatiosta. Asennettua kirjastoa ei vaihdettu.

Alkuperäiset aineistot ja koontiympäristö kuten [maksuvalmiustestissä](PAYMENT_ACCESS.md).
Aiempi eristetty kirjasto riittää kahteen ensimmäiseen vaiheeseen.
Uusi eristetty koonti toimii kaikissa vaiheissa. Tallenna uusinta uuteen
työhakemistoon. Analyysisarjat käyttävät Idle-prioriteettia ja AwakeGuardia.

```powershell
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON=$py
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
$pairs='runs/inventory_pairs_3000_30_100_2039_2053'
$states='runs/payment_access_2039_2053'
$out='runs/payment_mature_repeat'
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/mature_repeat_wheel -i $py
& $py -m zipfile -e tmp/mature_repeat_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/mature_repeat_native
$env:PYTHONPATH='tmp/mature_repeat_native;src'
& $py scripts/mature_states.py $pairs $states $out
& $py scripts/mature_capture.py $pairs $states $out
& $py scripts/mature_lots.py $pairs $out
& $py scripts/analyze_mature_payments.py $out tmp/mature_payments.json
& $py scripts/mature_events.py $out tmp/mature_events.json
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/mature_repeat_native src' tests/test_mature_payments.py tests/test_payment_access.py tests/test_inventory_circulation.py tests/test_inventory_choices.py tests/test_inventory_diversity.py tests/test_inventory_pairs.py tests/test_stock_reversals.py tests/test_basket_stock.py tests/test_basket_production.py tests/test_basket_realism_audit.py tests/test_legacy_cycle_native.py tests/test_long_run.py tests/test_analytics.py tests/test_basket_acceleration.py
```

JSON: arms → siemen → groups → rare/common/g0 → strict, covered,
prior (oma tarve täynnä, ei saman päivän maksua), affected (lisäksi
maksumuistin kasvattama määrä), matched (vakiointi). Spend koskee samaa
tuotetta, cut alkuperäisen maksun heikentymistä, no_full yksittäisen
täyden vaihtoehdon puuttumista, none kaikkien maksujen puuttumista.
Etuliite inc_ koskee vain määrän lisäystä, novel_ uutta vastaanottajaa,
route_ uutta reittiä. Erätuloksia tulkitaan vain katetuista ostoista.
Vakioidut with/without ovat painotettuja summia: jaa weight-luvulla.
Siemenet yhdistetään laskemalla ensin summat ja painot yhteen.

**Jatkotutkimus ilman sääntömuutosta:** [koko lähtövaraston analyysi](PAYMENT_POSITIONS.md)
erottaa maksukäytön ja korvaamattomuuden uusilla kumppaneilla. Siinä
tutkittiin hyväksyjien määrää, ei niiden keskinäistä riippumattomuutta.
