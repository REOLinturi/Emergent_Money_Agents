# Ostetaanko tavaraa siksi, että sillä voi maksaa?

**Maksukokemus vaikuttaa hankintoihin, mutta erillinen maksureservin
kysyntä jää osoittamatta.** Aikaisempi oma maksukäyttö ennustaa tulevaa
maksukäyttöä. Lisäksi se vaikuttaa suoraan joihinkin varastohankintoihin
yhteisen menekkimuistin kautta. Samasta havainnosta ei kuitenkaan voi
päätellä, että agentti olisi tavoitellut rahaa eikä kannattavaa välitystä.

## Aineisto ja tarkistus

[Edellisen tutkimuksen](INVENTORY_DIVERSITY.md) hintaraja, tarkat varastot
ja TCE, siemenet 2039 ja 2053, 3000/30/100. Koko kaveripiiri ja kaikki
tuotteet pysyivät käytössä. Jokaisella kierroksella tallennettiin 300
agentin kaikki oman varastovaiheen toteutuneisiin kauppoihin johtaneet
valintahetket. Otos vaihtui säännöllisesti: agentin numeron jakojäännös
kymmenellä vastaa kierrosnumeron miinus yksi jakojäännöstä. Tämä on
tasapainoinen otos, ei riippumaton satunnaisotos. Ei muutoksia päätöksiin.

Kierroksilta 20–50 tarkistettiin 7 237 137 kaupan järjestys, osapuolet,
vaihe, tuotepari ja molemmat brutto- ja nettomäärät aiempaa lokia vasten.
Myös mittarit, kierrosten loppuvarastot ja tuotekohtainen TCE täsmäsivät.
Otos sisälsi 607 405 valintaa ja 8 135 481 tuoteriviä. Niistä 7 448 956
läpäisi toteutustarkistuksen, mukaan lukien valitut. Tämä jätti 6 841 551
valitsematta jäänyttä vaihtoehtoa. [Rust-havainnointi](native/legacy_search/src/lib.rs)
on erikseen kytkettävä. Ei asennusta tuotantokirjaston päälle.

**Vaihtoehto** on senhetkisen uudelleensuunnittelun paras ehdokas kutakin
vastaanotettavaa tuotetta kohti. Määrä, kitka, minimirajat ja tilikirjaus
tarkistettiin uudestaan ennen valitun kaupan toteutusta. Nämä eivät ole
kaikki mahdolliset kumppani- ja tuoteparit, eivätkä ne ole kaikki
vastapuolen hylkäämiä tarjouksia. Jos tuotteen paras ehdokas ei ollut
toteuttamiskelpoinen, sen takaa ei etsitty uusia ehdokkaita tätä testiä
varten. Emme tarkastele kaupattomia vuoroja emmekä vastapuolen itsenäistä
valintaa kuvitteellisesta ostoslistasta. Vastapuolen varastoon tuleva
tavara voi sekin toimia maksuvälineenä.

Varsinainen vertailu kattaa **kierrokset 25–44**, viisi edeltävää
kokonaista kierrosta ja kolme seuraavaa kierrosta. Eräkirjanpidon
viimeinen seurattu luovutuspäivä on 47. Molemmilta siemeniltä yhteensä
395 658 hankintapäätöstä, joista 379 652:ssa oli vähintään toinen
toteutettavissa oleva tuote. 4 558 234 sivuun jääneestä vaihtoehdosta
69,0 %:n tuote ja 45,1 %:n täsmällinen tuote–kumppani–vastikeyhdistelmä
valittiin myöhemmin samalla vuorolla. Määrä saattoi muuttua. Sama
vaihtoehto voi esiintyä useassa päätöksessä. Ei päätelmiä yksittäisen
agentin ostamatta jättämisestä yhden valinnan perusteella.

## Toteutuneet valinnat ja kilpailijat

- Oman senhetkisen yhden kierroksen tarvetta vastaava määrä oli jo
  varastossa ennen 259 903 hankintaa (65,7 %). Se ei todista maksuaikomusta:
  myös tuleva kulutus, erikoistuminen ja jälleenmyynti voivat selittää sen.
- Harvinaiset g0–g7 voittivat 18,1 % valinnoista. Jos kunkin päätöksen
  toteutuskelpoiset tuotteet saisivat keskenään saman painon, vastaava
  osuus olisi 21,3 %. G0:lla 2,05 % vs. 2,77 %. Tämä on tarjontavakioitu
  kuvaus, ei oikea vertailuhinta tai vaihtoehtoinen simulaatio.
- Vertasimme valittua tuotetta samassa päätöksessä hävinneisiin, kun
  molemmilla oli sama rooli, oma tarve katettu, varasto samassa
  kaksinkertaistuvassa tarveluokassa, sama osto- ja myyntirajojen
  yhtäsuuruustila sekä alla kuvattu katearvio enintään viiden
  prosenttiyksikön päässä. Jokainen päätös saa yhden painon ja sen
  kilpailijat jakavat painon tasan. Vertailukelpoisia päätöksiä oli
  39 445. Valitulla oli enemmän aiempia omia kulutusmaksuja 18,1 %:ssa
  ja vähemmän 18,5 %:ssa; lopuissa yhtä monta. Siemenittäin 18,28 vs.
  17,98 % ja 17,99 vs. 19,05 %. Samalla tarjotulla tuotteella
  (12 187 päätöstä) luvut olivat 17,13 vs. 17,60 %. Ei johdonmukaista
  etua. Tarkistus on kuvaileva, ei korjaa kaikkea valikoitumista.

## Mikä osa valinnasta johtuu maksukokemuksesta?

Koodi ei anna omista kulutusmaksuista erillistä pistebonusta. Se kasvattaa
samaa kumppani- ja tuotekohtaista `friend_sold`-laskuria, jonne kirjataan
muutkin luovutukset. Siitä lasketaan mm. hyväksyjien määrä ja paikalliseen
menekkiin perustuva lisävarastotila. Pistejärjestys taas riippuu yksityisistä
hintarajoista, läpinäkyvyydestä ja rooleista. Tässä asetuksessa paikallisen
menekin paino on 1, erillisen maksureservin paino 0 ja tavoitekorin kerroin 2.

Samasta päätöshetkestä laskettiin kaksi **vain luettavaa vertailua**:

1. Ilman koko paikallisen menekin lisävarastotilaa valittu kauppa ei
   olisi toteutunut 68 769 tapauksessa (17,38 %). Näistä 64 304:ssa
   oma tarve oli jo katettu ja jokin muu toteuttamiskelpoinen tuote
   säilyi. Menekki on siis tärkeä, mutta menekki ei yksin ole rahaa.
2. Jätettiin pois vain aloitteentekijän omien välittömien kulutusostojen
   maksut menekkilaskurista kierroksesta 20 alkaen. Sitä aiempi historia
   säilyi. Varjolaskuri vanhenee samalla tavalla kuin elävä laskuri ja
   nollautuu, jos tuttavapaikka vaihtuu. Kaikki muu, myös aiemmat
   varastot, kaupat, määrähistoria, hinnat ja läpinäkyvyys, pidettiin
   toteutuneena. Mitataan siis vain tämän kanavan välitöntä vaikutusta
   saman tarjouksen määrään tai kelpoisuuteen, ei koko maksukokemuksen
   vaikutusta talouteen. Seuraavaa kauppaa ei simuloitu uudelleen.

| Mittari, osuus ryhmän valinnoista | Kaikki | g0–g7 | g8–g29 | g0 |
|---|---:|---:|---:|---:|
| Päätöksiä | 395 658 | 71 710 | 323 948 | 8 113 |
| Hankittu määrä pienenisi | 3,88 % | 9,27 % | 2,69 % | 9,43 % |
| Pienenisi vähintään 1 % | 1,91 % | 5,18 % | 1,19 % | 6,38 % |
| Pienenisi vähintään 10 % | 0,22 % | 0,54 % | 0,15 % | 0,74 % |
| Valittu kauppa ei toteutuisi | 0,13 % | 0,21 % | 0,11 % | 0,22 % |
| Keskimääräinen suhteellinen määrämuutos, mukana myös nollat | 0,20 % | 0,42 % | 0,15 % | 0,51 % |

Harvinaisten vähintään 10 %:n muutokset siemenittäin 0,48 ja 0,61 %,
muilla 0,16 ja 0,14 %. Kun erät lasketaan yhteen kunkin agentin omina
tarveyksikköinä, vertailusta puuttuisi 0,37 % harvinaisten ja 0,17 %
muiden määrästä. Valintojen määrän ja määräpainotetun tuloksen ero on
tärkeä. Jälkimmäinenkään ei ole osuus tuotannosta tai varallisuudesta.

### Tiukempi näyttö ennakoinnista

503 valitun kaupan kelpoisuus katosi. Näistä 478:ssa kilpailija säilyi ja
476:ssa myös oma tarve oli katettu. Jätettiin vielä pois saman kierroksen
kulutusmaksun jälkeen tehty mahdollinen täydennysosto. Jäljelle jäi
**314 tapausta** (165 ja 149; yhteensä 0,079 % valinnoista):

- Varasto kattoi vähintään kaksi tarvetta 293:ssa. 187:ssä kilpaileva
  tuote olisi ollut saatavissa samalla vastiketuotteella, 140:ssä myös
  samalta kumppanilta. Vastikkeen määrä ei välttämättä ollut sama.
- Jäljelle jääneiden ehdokkaiden korkeimman pistemäärän tuotetta
  hankittiin 308:ssa vielä samalla vuorolla ja sama tuote–kumppani–vastike
  toteutui 296:ssa. Tasapisteissä riittää yksi kärkiehdokkaista.
  Harvinaisten 96 tapauksessa vastaavat luvut olivat 96 ja 93.
  Aineistossa ei juuri näy pysyvää syrjäytystä tämän vuoron sisällä.
  Hankintajärjestys ja määrät voivat silti olla merkityksellisiä.
- 82:ssa 314:stä (26,1 %) tuote kelpasi samalla henkilöllä kolmen
  seuraavan kierroksen aikana toisen kulutustavaran hankintaan eri
  kumppanilta. Harvinaisilla 29/96, muilla 53/218. Harvinaisten luvut
  siemenittäin 8/41 ja 21/55; pieni otos ei tue vahvaa ryhmäpäätelmää.
  Kyse on samasta tuotteesta, ei välttämättä juuri siitä erästä.

### Miksi kate on vaikea sulkea pois?

Hankintahetken kate ei ole sama asia kuin toteutunut jälleenmyyntivoitto.
84,15 %:ssa oma rajoitettu ostoraja oli sama kuin myyntiraja, mutta
neuvottelu voi silti antaa edullisen hankinnan. Yhdessäkään valinnassa
ostorajan suhde hankintakustannukseen ei ollut alle 0,999999. Tarkistimme
kahta vaihtoehtoista selitystä 314 tapaukselle:

1. Hankintakustannus = luovutetun tuotteen oma myyntiraja kertaa sen
   varastosta poistunut bruttomäärä jaettuna saadulla nettomäärällä.
   Varovainen seuraavan luovutuksen arvio = saadun tuotteen oma myyntiraja
   kertaa sen aiempien viiden kierroksen netto/brutto-luovutussuhde.
   Tämä on jälkilaskennan herkkyystesti, ei mallin tuotto-odotus. Se
   vähentää kitkan vielä myyntirajasta, vaikka myyjä voisi neuvotella
   siitä korvausta. Ilman aiempia luovutuksia katetta ei luokiteltu.
   17 tapauksessa arvio ei ylittänyt kustannusta.
2. Jos täsmälleen päinvastaisesta tuoteparista oli omia kauppoja
   edeltäviltä viideltä kierrokselta, verrattiin niiden yhteensä
   tuottamaa vastiketta luovutettua bruttoyksikköä kohti nyt maksettuun
   suhteeseen. Mukana ovat molempien aloitteet ja kitka. 113 tapauksessa
   vertailu oli mahdollinen ja vain kolmessa takaisin vaihtaminen ei
   olisi aiemmalla suhteella tuottanut lisää alkuperäistä tavaraa.
   Kumppani ja hinnat voivat muuttua. Muut 201 eivät ole näyttöä
   voitosta eivätkä tappiosta.

Yhdessäkään 314 tapauksesta kumpikin testi ei samanaikaisesti osoittanut
ei-positiivista katetta. Tämä ei ole todiste siitä, että voittoa tehtiin.

## Maksukäytön jatkuvuus ja yksittäinen havainto

Kun oma tarve oli jo katettu, seuraavien kolmen kierroksen aikana
samaa tuotetta käytettiin eri kumppanille eri tuotteen kulutusostoon:

| Edelliset viisi kierrosta | Kaikki | Harvinaiset | Yleiset |
|---|---:|---:|---:|
| Käytetty oman kulutuksen maksuksi | 41,25 % | 36,94 % | 41,95 % |
| Ei tällaista maksua | 15,23 % | 10,94 % | 16,32 % |

Tämä on toistuvuutta, ei välttämättä hankinnan syy. Vilkkaasti käyvät
tuotteet, tuottajat ja saman agentin toistuvat havainnot vaikuttavat
tulokseen. Myös [eräseurannan](INVENTORY_DIVERSITY.md) voi yhdistää
tapahtumatunnisteisiin. Keskimäärin 15,0–18,0 % hankintaerästä
siirtyi vastaanottajan omasta aloitteesta eri vastiketta vastaan
kolmannelle (mukana myös varastovaihto), mutta vain 0,18–0,21 %
välittömään eri tuotteen kulutusostoon. Suodatetaan toistot ja paluut.
Jokainen päätös painaa yhtä paljon, osuudet lasketaan nettomäärinä.
FIFO/LIFO vaikuttaa etenkin saman vuoron tulkintaan. Edellä mainituista
314 tapauksesta vain 0–1:ssä vähintään kymmenesosa juuri hankitusta
erästä voitiin kohdistaa eri tuotteen välittömään kulutusostoon.
Maksu varastoa vastaan voi olla aitoa maksamista. Oman kulutuksen testi
on tarkoituksella kapea, ei kaiken rahakäytön arvio.

**Esimerkki, ei satunnaisotos.** Siemen 2039, kierros 25, agentti 2904.
Hän oli maksanut g0:lla kierroksilla 22 ja 23 kahdelle kumppanille.
Varastossa oli 11,79 g0:aa, oma tarve 2,17. Silti hän hankki 1,90 g0:aa
g11:tä vastaan kumppanilta 2412. Ilman maksumerkintöjä sama ehdotus
ei ollut toteuttamiskelpoinen. Samalta kumppanilta olisi saanut samalla
vastiketuotteella myös g27:ää. G0:n pistemäärä oli 164,59 ja g27:n
80,99. G27-kauppa toteutui heti seuraavaksi hieman pienempänä.
Kierroksella 26 agentti maksoi g0:lla g10:n hankinnan kumppanille 2624.
G0:n oma hankintakustannus oli kuitenkin 0,73 suhteessa myyntirajaan
1,00. Lisäksi vanha varasto olisi riittänyt kyseiseen maksuun.
Havainto sopii ennakoivaan maksukäyttöön, mutta ei yksilöi sitä.

## Jatko ja toisto

Jatkotutkimus: [Maksuvalmiuden hyöty ja 314 hankinnan seuranta](PAYMENT_ACCESS.md).
Siinä tutkittiin **marginaalisen varaston käyttöarvoa**
kypsän talouden ja häiriövaiheen otoksissa. Olisiko jokin myöhempi oman
tarpeen hankinta jäänyt juuri sillä hetkellä tekemättä ilman lisäerää,
kun muu toteutunut historia pidetään vakiona? Olisiko samaan tarpeeseen
ollut toinen kelvollinen maksutapa? Ei muuteta agenttien sääntöjä eikä
anneta agentille tietoa tulevista valinnoista.

[Tulokset ja esimerkit](experiment_results/inventory_payment_choices.json),
[ensimmäinen vertailu ilman eriteltyä maksukanavaa](experiment_results/inventory_choices.json),
[203 testiä](experiment_results/inventory_choices_tests.xml).
Ensimmäisen maksukanavamittauksen tarkistus pysäytti ajon, kun
varjolaskurin arvo ylitti elävän laskurin. Uuden kontaktin nollaus
kohdistettiin oikean osapuolen paikkaan ja mittaus uusittiin kierrosta 20
edeltävästä tilasta. Molempien siementen korjattu seuranta läpäisi tarkistukset
ja ensimmäisen vertailun yhteiset tilastot täsmäsivät. Aiempi kirjasto ja
tuotantoasennus säilyivät. Operatiiviset tiedostot: `runs/inventory_payment_20_50`.
Tulosten `arms` sisältää summat: `chosen` on valintojen määrä,
`no_pay_removed` kelpoisuuden katoaminen, `payment_case` lisäksi vaihtoehto
ja oma varasto, `prior_only` lisäksi ei maksua samana päivänä.
`*_spends` on päätösten lukumäärä, `*_fifo_other` ja `*_lifo_other`
eräosuuksien summia; jaa vastaavalla `*_n`:llä.

Käytä [aiempia tutkimusaineistoja](INVENTORY_DIVERSITY.md#toisto) ja
[koontiympäristöä](TRADE_MEMORY_COMPARISON.md#toisto). Eristetty koonti,
kahdeksan Rayon-työntekijää, yksi Idle-prosessi ja rajattu AwakeGuard.

```powershell
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON=$py
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_NATIVE_BASKET_SEARCH='auto'
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/inventory_payment_wheel -i $py
& $py -m zipfile -e tmp/inventory_payment_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/inventory_payment_native
$env:PYTHONPATH='tmp/inventory_payment_native;src'
$pairs='runs/inventory_pairs_3000_30_100_2039_2053'
$trace='runs/inventory_circulation_20_50_2039_2053'
$out='runs/inventory_payment_repeat'
& $py scripts/trace_inventory_choices.py $pairs $trace $out
& $py scripts/analyze_inventory_choices.py $out $trace runs/diversity_20_50 tmp/choices.json
& $py -m pytest -q -o 'pythonpath=tmp/inventory_payment_native src' tests/test_inventory_choices.py tests/test_inventory_circulation.py tests/test_inventory_diversity.py tests/test_inventory_pairs.py tests/test_stock_reversals.py tests/test_basket_stock.py tests/test_basket_production.py tests/test_basket_realism_audit.py tests/test_legacy_cycle_native.py tests/test_long_run.py tests/test_analytics.py tests/test_basket_acceleration.py
```
