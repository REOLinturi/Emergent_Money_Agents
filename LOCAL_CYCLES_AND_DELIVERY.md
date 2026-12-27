# Suhdanteet, maksut ja välitystoimitukset

[Maksukäyttö kaikissa käänteissä](experiment_results/price_local_view.html) ·
[Aikajana](experiment_results/price_timeline_3000.html) ·
[Alkuperäinen ajo ja tilatarkistukset](PRICE_SEARCH_PERFORMANCE.md) ·
[Käänteet CSV](experiment_results/price_local_cycles.csv) ·
[Rajaukset JSON](experiment_results/price_local_cycles.json) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md)

## Kaksi kysymystä, kaksi tapaa laskea laskut

R (2039), 10 000 toimijaa, 100 tuotetta ja 100 aktiivista tuttavapaikkaa.
Kierrokset 101–3 000. Ensimmäiset sata jätetään pois verkoston muodostumisen
takia. Havainnon arvo on kymmenen peräkkäisen kierroksen henkilömediaanien
keskiarvo. [Elintasokerroin LS](src/emergent_money/analytics.py#L1171)
on henkilölle kulutetuksi kirjattujen määrien summa jaettuna hänen
alkuperäisten perustarpeidensa summalla. Tavoitteessa on mukana
perustarpeen ylittävä [joustava osa](src/emergent_money/consumption_metrics.py#L5).
LS voi siis nousta, vaikka yksittäisestä hyödykkeestä olisi pulaa.
Kiinteän korin kerroin taas on pienin hyödykekohtainen suhde
kulutetun määrän ja vastaavan perustarpeen välillä. Kumpikaan ei ole
tulo eikä koettu hyöty.

- **Kuinka monesti jäätiin jälkeen ennätyksestä?** Vähintään viidenneksen
  pudotus edellisestä ennätyksestä kuusi kertaa. Viidessä päästiin takaisin
  edeltävälle tasolle. Viimeisessä 58,98 (1861–1870) → 21,49 (2071–2080)
  → 44,88 (2991–3000). Pohja oli 63,6 % huipun alapuolella.
  Kiinteän korin mediaani oli näissä ikkunoissa 3,17 → 2,08 → 3,82.
  Korin painojen ja peruskulutuksen kirjaamisen rajoitteet on tarkistettu
  erikseen [henkilötileiltä](PRICE_SEARCH_PERFORMANCE.md).
- **Kuinka monesti suunta muuttui selvästi?** Etsi huippua seuraava
  vähintään 20 % lasku. Päivitä pohjaa, kunnes taso nousee pohjasta
  vähintään 25 %. Aloita seuraavan huipun haku tästä nousun vahvistuksesta.
  Kertoimet 0,8 ja 1,25 ovat toistensa käänteislukuja. Nousun vahvistus
  ei edellytä vanhan huipun saavuttamista. Näin erotetaan 16 laskua ja
  vahvistettua nousua. Vain yhdeksässä vanhalle huipulle ehdittiin
  seuraavaan huippuun mennessä. Vastaavasti elintason keskiarvolla 15,
  tuotannolla 20 käännettä, eivät välttämättä samoja tapahtumia.
- Esimerkiksi 1870–2080 on ennätyksiä seurattaessa yksi lasku. Paikallinen
  menetelmä tunnistaa myös välissä tapahtuvan nousun 25,52:sta
  40,79:ään. Huiput ja pohjat määrittyvät jälkikäteen.
  Niitä ei anneta toimijoiden käyttöön. Jaksot eivät ole riippumattomia
  havaintoja eivätkä osoita säännöllistä taajuutta.

Kaikki kierrosnumerot ovat kymmenen kierroksen lohkon loppuja. Paluu
tarkoittaa edellisen paikallishuipun saavuttamista viimeistään seuraavalla
huipulla tai aineiston loppuun mennessä, ei kaikkien aikojen ennätystä.

| Nro | Huippu | Pohja | Nousu vahvistuu | Paluu | LS huippu | LS pohja | LS nousussa | Lasku % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 140 | 160 | 180 | 220 | 26,51 | 19,74 | 25,01 | 25,6 |
| 2 | 340 | 390 | 420 | 450 | 45,66 | 30,20 | 38,42 | 33,9 |
| 3 | 450 | 480 | 520 | 620 | 46,05 | 27,54 | 36,27 | 40,2 |
| 4 | 630 | 670 | 710 | ei | 50,50 | 23,78 | 31,25 | 52,9 |
| 5 | 750 | 780 | 820 | 820 | 33,64 | 26,47 | 34,67 | 21,3 |
| 6 | 820 | 860 | 880 | 900 | 34,67 | 22,34 | 30,47 | 35,6 |
| 7 | 1000 | 1120 | 1160 | ei | 52,41 | 22,52 | 30,43 | 57,0 |
| 8 | 1280 | 1360 | 1390 | ei | 42,37 | 27,89 | 35,37 | 34,2 |
| 9 | 1400 | 1470 | 1490 | 1550 | 37,17 | 22,00 | 27,87 | 40,8 |
| 10 | 1870 | 1960 | 2000 | ei | 58,98 | 25,52 | 33,10 | 56,7 |
| 11 | 2030 | 2080 | 2100 | ei | 40,79 | 21,49 | 27,65 | 47,3 |
| 12 | 2140 | 2160 | 2200 | 2280 | 38,26 | 24,47 | 33,79 | 36,1 |
| 13 | 2410 | 2460 | 2490 | ei | 54,04 | 23,78 | 33,75 | 56,0 |
| 14 | 2490 | 2510 | 2540 | 2550 | 33,75 | 23,88 | 32,30 | 29,2 |
| 15 | 2660 | 2740 | 2810 | ei | 52,52 | 24,01 | 34,34 | 54,3 |
| 16 | 2810 | 2830 | 2860 | 2880 | 34,34 | 23,86 | 30,53 | 30,5 |

## Mikä toistui?

Huipusta pohjaan, samat 16 paikallista elintason laskua.
Havaintojen mediaani on muutosten mediaani, ei kahden mediaanin erotus.

| Tunnusluku | Suurempi | Pienempi | Muutoksen mediaani |
|---|---:|---:|---:|
| Hyväksyttyjä kauppoja / kierros | 0 | 16 | −122 297 |
| Kauppojen määrä tuotteina (aloittajan saama erä) | 0 | 16 | −72,21 mrd |
| Keskimääräinen tuottavuuskerroin | 1 | 15 | −0,220 |
| Kiinteän korin mediaani | 2 | 14 | −0,909 |
| Pilaantumisen osuus tuotannon aika-arvosta | 15 | 1 | +6,15 %-yks. |
| Kauppakitkan osuus tuotannon aika-arvosta | 5 | 11 | −0,92 %-yks. |
| Elintason Gini | 9 | 7 | +0,012 |
| Varastoarvon Gini | 4 | 12 | −0,011 |
| g0–24:n osuus kiertopisteistä | 13 | 3 | +0,88 %-yks. |
| g0–24:n osuus kauppiaiden määräpisteistä | 13 | 3 | +0,55 %-yks. |
| g0–24:n osuus kauppiaiden arvopisteistä | 14 | 2 | +0,89 %-yks. |

Pilaantumisen ja kitkan osuudet ovat lohkon aika-arvojen summien
suhteita. Ne eivät ole fyysisiä hukkaprosentteja. Varaston arvon
tasaisempi jakautuminen ei ole osoitus elintason tasoittumisesta:
erot voivat kaventua myös menetyksillä. Syyjärjestys vaatisi erillisen
testin, ei pelkkää huipun ja pohjan vertailua.

**Herkkyys.** Kaikki 5, 10 ja 20 kierroksen ikkunat kaikilla
alkusiirroilla (35 jakoa). Viidenneksen laskurajalla löytyi
11–21 paikallista vahvistettua elintason laskua. Ainakin 87,5 %:ssa
laskuista pilaantumisen aikaosuus kasvoi kussakin jaossa. Elintason
Ginin suunta vaihtui: vain 20 jaossa 35:stä nousuja oli laskuja enemmän.
Kaikissa 35 jaossa kunkin kolmen harvinaisuusosuuden nousuja oli
enemmän kuin laskuja. Aineisto sisältää myös 10 % ja 30 % laskurajat
sekä kaikki kolme huipun tunnistamistapaa (315 yhdistelmää). Nämä
ovat saman talouden mittauksia, **eivät 315 toistoa**.

## Maksukäytön tarkistuksen rajaus

Lukitse käännekohdat elintasosta ennen tuotevirtojen yhdistämistä.
Käytä kaikkia 16 laskua, kunkin huippu, pohja ja nousun vahvistus.
Maksut eivät vaikuta tapahtumien valintaan. Osa nousuikkunoista on
myös seuraavia huippuja. Vastatarkistus kaikilla 290 kymmenen
kierroksen lohkolla. Ei jälkikäteen valittua edustavinta kriisiä.

1. Dashboardin kolme osuutta ovat saman päivän tuotepisteiden
   summien suhteita. Säilytä jakajan molemmat ryhmät ja niiden
   päivittäiset summat. Erottele kumman muutos tuotti osuuden
   muutoksen. Pisteet eivät ole vakioarvoisia rahayksiköitä.
2. Ensisijainen käyttömittari on välittömään kulutukseen päätyvän
   hankinnan vastikkeiden lukumäärä (aloittajan antama y).
   Vertaa harvinaisten g0–24 absoluuttista määrää ja osuutta,
   bruttona maksetun määrän antajan omalla myyntirajalla painotettua
   arvoa, maksaja–tuotepareja, ostettujen tuotteiden kirjoa ja kitkaa.
   Vertailussa g25–99. g0–3 ja g0 erillisiä jälkitarkistuksia.
   Sama periaate kuin [30 tuotteen kokeessa](LONG_PRICE_AND_DELIVERY.md).
3. Molemmilla puolilla vaihtoa on fyysinen virta. Lasketaan myös
   aloitteentekijän omat varastohankinnat, näistä erikseen ne, joissa
   hän oli tavaran välittäjä, sekä muina vastikkeina vastaanotetut.
   Nämä eivät suoraan paljasta ostajan aikomusta.
4. Maksun lähteessä erota ennen tätä kierrosta omistettu varasto
   saman kierroksen aiemmilta kumppaneilta saaduista suorituksista.
   Mittaa myös samassa kymmenen kierroksen lohkossa aiemmin itse
   hankitun varaston osuuden ala- ja yläraja. Kunkin lohkon alussa
   aiempien jaksojen hankinnat ovat alkuperältään tuntemattomia.
   Laskenta on jälkikäteinen. Ei palautetta hakuun tai agentin hintoihin.

## Mitä 2 327 195 224 toteutunutta vaihtoa osoittavat?

[Vaihevertailu ja 290 lohkoa](experiment_results/price_local_view.html) |
[Analyysi](experiment_results/price_local_money.json) |
[Käänteet](experiment_results/price_local_money_events.csv) |
[Lohkot](experiment_results/price_local_money_blocks.csv) |
[Tuotteet](experiment_results/price_local_money_goods.csv) |
[Alkuperätarkistus](experiment_results/price_local_receipts/complete.json)

**Harvinaiset tuotteet vaihtoivat roolia.** Niiden maksukertojen osuus
pieneni 15:ssä 16 paikallisesta laskusta. Niiden osuus suoraan kulutukseen
ostetuista eristä kasvoi kaikissa 16:ssa. Ero ei ole pelkkä nimittäjän
liike. 11 huipulla harvinaisilla maksettiin useampia ostoksia kuin niitä
ostettiin suoraan kulutukseen. Pohjista ei yhdelläkään. Nousun
vahvistuessa näin kävi vasta yhdessä tapauksessa. Kaikista 290 lohkosta
näitä oli vain 40. Tässä jälkitarkistuksessa vertaillaan lukumääriä,
ei maksujen arvoja, kulutettuja määriä eikä kauppatasetta.

Alkuperäinen R, siemen 2039, kierrokset 101–3 000. Uusinta 15 jaksona
[samoista tallenteista](scripts/price_local_receipts.py). Kaikki 78
mittaria joka kierroksella, kummankin tuotteen brutto- ja nettomäärät
sekä niiden kitkat tarkistettu. Kaikki 71 taulukkoa tarkistettu kunkin
jakson lopussa. Aiemman täydellisen haun jälki vertailtu erikseen
kuudella kierroksella, **ei** 2 785 320 172 yrityksen jokaisen kentän
kaksoislaskentaa. Uusinta ei sisälly pitkän ajon kierrosaikaan.

**Raha ei tarkoita kaikkea välitystä.** Vaihtokaupassa ei yleisesti ole
maksusuuntaa. Suunta tunnistetaan tässä vain 71 741 809 kaupassa
(3,08 %), joissa aloitteentekijä hankki tuotteen välittömään
kulutukseen. Silloin hänen antamansa vastike luetaan maksuksi.
Siitä ei seuraa, että vastike olisi alun perin hankittu maksuvälineeksi.
Loput ovat aloitteentekijän varastokauppoja, eivät hylkäyksiä eivätkä
todisteita maksukäytön puuttumisesta. Harvinaisuus tarkoittaa pientä
alkuperäistä tarvetta (g0–24), ei pientä tarjontaa.

### Sama lasku, eri mittarit

| g0–24, huipusta pohjaan | Määrä kasvoi | Osuus kasvoi | Osuusmuutoksen mediaani, %-yks. |
|---|---:|---:|---:|
| Kulutusostoksissa annetut maksuerät | 1/16 | 1/16 | −4,76 |
| Maksaja–tuoteparit / kierros | 1/16 | 2/16 | −2,26 |
| Edellisistä monipuolinen käyttö¹ | 1/16 | 2/16 | −2,74 |
| Maksajan välittäjäroolissa antamat erät | 1/16 | 0/16 | −3,42 |
| Maksujen arvo antajan omalla myyntirajalla | 5/16 | 10/16 | +0,35 |
| Kulutusostoksissa saadut erät | 15/16 | 16/16 | +6,10 |
| Omat aloitteet varastoon | 1/16 | 16/16 | +1,87 |
| Niistä välittäjänä hankitut | 6/16 | 15/16 | +3,11 |
| Kiertopisteet² | 9/16 | 13/16 | +0,88 |
| Sama pisteytys ilman kitkapainoa² | 12/16 | 5/16 | −0,50 |

1. Sama maksaja hankkii saman kierroksen aikana samalla vastiketuotteella
   vähintään kahta eri tuotetta vähintään kahdelta eri kumppanilta.
   Lasketaan maksaja–tuotepari kerran, ei joka maksua. Esimerkiksi
   tavanomainen hankintaketju voi silti täyttää ehdon.
2. Määrä tarkoittaa pisteiden summaa eikä vastaavaa määrää kauppoja.
   Pisteosuuksissa keskiarvo päiväosuuksista, virroissa koko ikkunan
   summien suhde. Jälkitarkistuksessa jaetaan nykyinen piste
   kitkatekijällään, suhteessa muihin tuotteisiin skaalatulla
   log(1 + TCE-hävikki suhteessa tarpeeseen) -luvulla. Kaikki tekijät
   olivat positiivisia. Ei muutettu läpinäkyvyyttä, hintoja tai
   kitkaa itse kaupankäynnissä.

Niissä 13 laskussa, joissa kiertopisteosuus nousi, **sekä maksukertojen
määrä että osuus laskivat joka kerta**. Myös maksaja–tuoteparit ja
monipuolinen käyttö vähenivät kaikissa 13:ssa. Varastohankintojen
osuus sitä vastoin kasvoi 15 kertaa molempien ryhmien hankintojen
vähentyessä. Tämä erottaa suhteellisen säilymisen aidosta kasvusta.
Nousun vahvistuessa maksukerrat kasvoivat pohjasta 13 kertaa,
mutta ne eivät vielä palautuneet edelliselle huipulle kertaakaan.

Esimerkki 1861–1870 → 1951–1960 → 1991–2000: harvinaisilla
maksettiin keskimäärin 5 438 → 1 505 → 3 061 kertaa kierroksessa
(17,30 → 6,88 → 12,66 %), mutta niitä hankittiin suoraan kulutukseen
3 346 → 3 518 → 3 342 kertaa. Kiertopisteosuus 6,70 → 10,04 → 9,94 %.
Pohjalla ei siis vain tapahtunut vähemmän kauppoja. Myös harvinaisen
tavaran käyttötapa erosi huippuvaiheesta.

### Miksi arvo ja maksukerrat erosivat?

[Hajotelma](experiment_results/price_payment_factors.csv) |
[Keskiarvot ja suunnat](experiment_results/price_payment_factors.json) |
[Laskenta](scripts/price_payment_factors.py)

Kunkin maksun bruttoerä kerrotaan **maksajan omalla myyntirajalla**.
Ei yleistä hintaa, vakiokoria, toteutunutta tuotantoaikaa eikä
maksajan varastoarvon muutosta. Yhdeksässä laskussa harvinaisten
arvo-osuus kasvoi, vaikka maksukerrat vähenivät. Harvinaisilla
maksetun erän keskimääräinen yksityinen arvo kasvoi 15 laskussa,
muilla se pieneni kaikissa 16:ssa.

Harvinaisten maksuosuuden muutos **arvolla painotettuna**, 16 laskun
keskiarvo, prosenttiyksikköä. Ryhmän tapahtumamäärä kerrottuna
tuoteosuuksien, tuotekohtaisten keskierien ja määrillä painotettujen
myyntirajojen tulojen summalla antaa ryhmän arvon. Harvinaisten ja
muiden tekijät vaihdetaan yksi kerrallaan, keskiarvo kaikista
8! järjestyksestä (256 osajoukon täsmällinen painotus).

| Muuttuva tekijä | g0–24 | g25–99 | Yhteensä |
|---|---:|---:|---:|
| Maksukerrat | −2,478 | −0,124 | −2,602 |
| Tuotteiden osuudet ryhmässä | +0,040 | +0,087 | +0,126 |
| Eräkoko tuotteittain | +0,611 | +0,662 | +1,273 |
| Maksajien arvostukset | +0,522 | +0,575 | +1,097 |
| Yhteensä | −1,305 | +1,200 | −0,106 |

Laskettu pyöristämättä. Maksukertojen vaikutus lähes kumoutui.
Muiden tuotteiden myyntirajojen lasku voi myös nostaa harvinaisten
osuutta. Maksajien joukko vaihtuu. Näin ei voida osoittaa, että sama
ihminen nosti hintaa liikaa, saati että hinnanmuutos aiheutti laman.

### Maksuvalmius vai tavaravarasto?

| Mittari, kierrokset 101–3 000 | g0–24 | g25–99 |
|---|---:|---:|
| Osuus kulutusmaksuista, kerrat | 11,63 % | 88,37 % |
| Osuus kulutusmaksuista, oma arvo | 4,36 % | 95,64 % |
| Monipuolisesti käytettyjä maksaja–tuotepareja ryhmän sisällä | 15,68 % | 29,00 % |
| Maksuja välittäjäroolissa ryhmän sisällä | 48,64 % | 80,58 % |
| Oman varastohankinnan tekijä välittäjäroolissa | 8,10 % | 21,12 % |
| Maksuarvosta vähintään ennen kierrosta hallussa | 86,68 % | 40,87 % |
| Maksuarvosta saman lohkon aiemmista omista varastohankinnoista | 1,93–64,86 % | 0,59–58,77 % |
| Maksuerän fyysinen hävikki, perustarpeella skaalattu | 8,39 % | 8,52 % |

Suuri osa harvinaisten maksuarvosta edellytti vanhaa varastoa,
mutta varastossa voi olla omaa tuotantoa ja aiemmin saatuja vastikkeita.
Aiemman varaston vähimmäiskäyttö on henkilön maksuerät vähennettynä
saman tuotteen ennen vuoroa saaduilla nettomäärillä, vähintään nolla.
Toisessa tarkistuksessa merkitään vain henkilön omalla aloitteella
varastoon hankitut erät samassa kymmenen kierroksen lohkossa. Näitä
ei voi käyttää kulutusmaksuihin ennen seuraavaa kierrosta.
Epäselvissä poistumissa merkitty erä voi kulua ensin tai viimeisenä.
Lohkon alussa alkuperä on tuntematon. Siksi välit ovat väljät rajat,
eivät luottamusvälejä tai arvio tietoisesta maksuvälinekysynnästä.
Taseessa pilaantumisen raportti on float32, itse vähennys float64.
Pyöristysväli (puoli float32-askelta) huomioidaan vain pilaantumisen
ylärajassa, ei maksuerissä.

Summattaessa kunkin tavaran maksut jaettuna sen omalla alkuperäisellä
perustarpeella harvinaisten osuus nousee 67,12 %:iin. Tämä kertoo
määristä suhteessa tarpeeseen. Esimerkiksi g0:n perustarve on 1 ja
g99:n 10 000. g0 yksin oli maksukerroista 0,393 %, tällä asteikolla
4,81 % ja antajan arvoilla vain 0,0024 %. Näitä ei pidä tulkita
saman markkinaosuuden vaihtoehtoisiksi arvioiksi. Taulukon hävikki on
ryhmän vastaavasti skaalattujen maksuhäviöiden suhde bruttoeriin,
ei koko talouden kitka tai todiste itsenäisestä läpinäkyvyysetuudesta.

**Pitkä kehitys:** 101–500 → 2001–3000 harvinaisten maksukertaosuus
10,60 → 12,03 %, mutta taso 2 953 → 2 939 maksua kierroksessa.
Yksityinen arvo-osuus 3,34 → 4,69 %, kiertopisteosuus 12,42 → 9,11 %.
Yleisimpänä maksutuotteena oli ensin g95, viimeisen tuhannen
kierroksen aikana g98, ei harvinainen tuote. Aineisto tukee
suhdanteen mukana muuttuvaa maksukäyttöä, ei vahvaa siirtymää kohti
yhtä harvinaista rahaa.

**Herkkyys:** kun laskuraja on 20 %, lohkon pituus 5, 10 tai 20 ja
aloituskohta mikä tahansa, sekä elintason mediaanista, keskiarvosta
että tuotannosta erotetuissa laskuissa harvinaisten maksukertojen ja
niiden osuuden muutosmediaanit olivat negatiivisia kaikissa 105
jaossa. Suorien kulutusostojen molemmat positiivisia. Tätä ei voi
laskea 105 riippumattomaksi simulaatioksi. Seuraava tärkeä tarkistus
on sama erottelu muilla siemenillä ja budjettisäännöillä, ei
harvinaisuusbonuksen lisääminen tai käyttäytymisen muuttaminen
kiertopisteiden perusteella.
