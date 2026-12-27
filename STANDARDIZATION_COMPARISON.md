# Standardointi, hyvinvointi ja maksuvälineiden synty

[Siemenkohtaiset käyrät ja maksutaulukko](experiment_results/standardization_comparison.html) ·
[Koonti](experiment_results/standardization_comparison.json) ·
[Maksuhavainnot tuotteittain](experiment_results/standardization_payments.json)

**Tulos:** vahvempi standardointi nosti elintasoa, mutta suurimmat laskut
syvenivät. Eriarvoisuuden muutos riippui vaiheesta. Harvinaisille syntyi
talouden kypsyessä erityinen rooli vaikeasti korvattavina varastomaksuina
molemmilla kertoimilla. Lisäys 0,50 → 0,75 ei johdonmukaisesti vahvistanut
tuota roolia eikä nostanut g0:aa johtavaksi maksuvälineeksi.

## Asetelma

[Lyhyen kokeen](TRANSPARENCY_TRIAL.md) jatko samoilla siemenillä 2063 ja 2081
alusta kierrokseen 500. 3 000 agenttia, 30 tuotetta, kaikki 100 tuttavapaikkaa
aktiivisia. Saman siemenen sisällä vain
`experimental_endogenous_standardization_strength` vaihtui. Paikallinen
maine- ja kokemussignaali S leikkaa tämän päivitysvaiheen jäljellä olevasta
hävikistä joko 0,50 × S tai 0,75 × S. Ei kiinteää läpinäkyvyyttä, ei uutta
vastaanottajaetua. Tarve-eksponentti 0,50 molemmissa. Ei muutosta tarkkoihin
varastoihin, ostorajaan, hakuun tai agenttien päätössääntöihin.

Kaikki 2 000 mittaririviä ja 200 tuotekohtaista näytettä tarkistettu.
153 363 233 toteutunutta vaihtoa. Samat kirjasto ja asetukset kuin lyhyessä
kokeessa, kaikkien neljän ensimmäiset 25 kierrosta täsmäsivät siihen.
Vain kaksi riippumatonta siementä; 500 peräkkäistä havaintoa ei ole
500 riippumatonta koetta. Tulos koskee tätä kokoonpanoa.

## Hyvinvointi ja jakauma

Siementen samanpainoiset keskiarvot. Elintaso tarkoittaa toteutunutta
joustavan korin kerrointa. P10 ja P90 ovat kierroskohtaisten jakaumien
kymmenysrajoja, eivät samojen henkilöiden seurantaa. TCE ja pilaantuminen
on jaettu tuotannon arvolla jakson summista erikseen kummallekin siemenelle.

| Mittari | 1–500: 0,50 | 1–500: 0,75 | 401–500: 0,50 | 401–500: 0,75 |
|---|---:|---:|---:|---:|
| Elintaso | 12,09 | 13,13 | 15,73 | 17,16 |
| Mediaani | 9,42 | 10,37 | 11,94 | 13,18 |
| P10 | 3,20 | 3,25 | 3,92 | 4,13 |
| P90 | 23,54 | 25,64 | 31,01 | 33,68 |
| Kiinteä kori | 1,83 | 1,95 | 1,57 | 1,65 |
| Elintason Gini | 0,381 | 0,383 | 0,419 | 0,418 |
| Ylimmän kymmenyksen osuus elintasosta | 28,35 % | 28,10 % | 30,96 % | 30,84 % |
| Varastoarvojen Gini | 0,449 | 0,443 | 0,491 | 0,481 |
| Odotuksista jäävät | 7,24 % | 6,72 % | 7,69 % | 7,33 % |
| TCE | 25,39 % | 19,82 % | 29,91 % | 23,91 % |
| Pilaantuminen | 1,26 % | 1,94 % | 2,59 % | 3,85 % |
| Yhteensä | 26,65 % | 21,76 % | 32,50 % | 27,76 % |

Viimeisellä sadalla kierroksella elintaso nousi siemenittäin 10,58 % ja
7,77 %, mediaani 11,09 % ja 9,81 %. Kiinteän korin parannus oli 1,09 %
ja 9,22 %. Keskimääräinen kysynnän jousto ei siis yksin selitä etua,
vaikka kiinteän korin taso ei seuraa joustavaa koria yksi yhteen.
Fyysinen kokonaistuotanto kasvoi keskimäärin 2,9 %, kauppavolyymi 12,1 %
ja varastoihin suuntautuva volyymi 12,7 %, vaikka kauppojen lukumäärä
laski 2,2 %. Eri tuotteiden yksikkömäärät eivät ole yhteismitallista
hyötyä. Tulos sopii paremmin vaihtojen tehostumiseen kuin pelkkään
tuottavuushyppyyn: keskimääräinen tehokkuus muuttui vain +0,34 %.
Varastot kasvoivat 12,1 % ja runsas viidennes TCE-osuuden laskusta
kumoutui suuremmalla pilaantumisosuudella.

Jakautuminen ei ollut tasaista: kierroksilla 101–200 P10 laski 2,94:stä
2,73:een ja Gini nousi 0,393:sta 0,411:een, vaikka keskimääräinen
elintaso nousi 11,34:stä 12,89:ään. Kierroksilla 401–500 P10 oli jo
kummallakin siemenellä korkeampi. Koko jakson keskimääräinen P10-etu
oli vain 1,5 % verrattuna mediaanin 10,1 %:iin. Varallisuuserot
varastoarvoilla mitattuna pienenivät hieman kummallakin siemenellä.

## Suhdanteet

Huippu ja sitä seuraava pohja antavat suurimman prosentuaalisen pudotuksen
10 kierroksen liukuvasta elintason keskiarvosta. Päiväys on ikkunan loppu.
Paluu tarkoittaa ensimmäistä vähintään vanhan huipun tasoista ikkunaa.
Pudotus voi sisältää tilapäisen elpymisen. Ei oletusta säännöllisestä jaksosta.

| Siemen | Kerroin | Huippu | Pohja | Lasku | Paluu | Tuotanto / kauppavolyymi samoissa ikkunoissa |
|---|---:|---:|---:|---:|---:|---:|
| 2063 | 0,50 | 242: 15,64 | 326: 13,11 | 16,2 % | 461 | −16,6 / −19,6 % |
| 2063 | 0,75 | 204: 16,51 | 303: 12,61 | 23,6 % | 364 | −20,5 / −25,3 % |
| 2081 | 0,50 | 434: 18,08 | 460: 15,06 | 16,7 % | ei vielä | −15,2 / −19,8 % |
| 2081 | 0,75 | 426: 20,28 | 472: 16,18 | 20,2 % | ei vielä | −16,0 / −20,5 % |

Siemenellä 2063 vahvemman standardoinnin pohja oli alempana ja paluu
nopeampi. Siemenellä 2081 myös pohja jäi absoluuttisesti korkeammaksi.
Katkaisun vuoksi jälkimmäisen siemenen toipumisnopeutta ei voi verrata
loppuun asti. Elintason, tuotannon ja kauppavolyymin suurimmat pudotukset
syvenivät molemmilla siemenillä myös 5 ja 20 kierroksen tasoituksilla
kierroksista 101–500. Elintason 10 kierroksen keskiarvon 20 kierroksen
logaritmimuutosten keskihajonta kasvoi 6,62 → 8,03 ja 6,37 → 9,18
(logimuutos × 100). Siis myös tavallinen vaihtelu voimistui. Tämä ei
vielä todista tiettyä kriisimekanismia eikä muuttunutta suhdannejakson pituutta.

## Rahamittarit ja varsinainen käyttö

Harvinaiset ovat g0–g7, kahdeksan tuotetta 30:stä, eivät pelkkä g0.
Dashboardin osuudet ovat suhteellisia pisteitä, eivät prosenttiosuuksia
kaikesta rahankäytöstä, omaisuudesta tai maksujen todellisesta arvosta.

| Harvinaisten osuus | 0,50 | 0,75 |
|---|---:|---:|
| Määräpainotteinen välitysmittari, 401–500 | 14,77 % | 13,02 % |
| Arvopainotteinen välitysmittari, 401–500 | 8,45 % | 7,95 % |
| Exchange-media, 401–500 | 9,52 % | 7,11 % |
| Exchange-media vain 10 näytehetkellä, 410–500 | 9,61 % | 7,07 % |
| Samat näytteet ilman suoraa TCE-painoa | 20,72 % | 20,09 % |

Arvopainotteisen välitysmittarin muutos oli siemenellä 2063 −1,57 ja
siemenellä 2081 +0,56 prosenttiyksikköä. Koko 500 kierroksen yhdistetyt
keskiarvot olivat lähes samat (6,47 % ja 6,46 %). Pisteytyksen
herkkyystarkistuksessa kunkin tuotteen exchange-media-pisteet jaetaan
log(1 + TCE suhteessa kulutustarpeeseen) ja normalisoidaan uudelleen
samalla kierroksella. Alkuperäisen logaritmipainon yhteinen skaala
supistuu pois. Tämä ei simuloi kitkatonta taloutta eikä erota muuttunutta
käyttäytymistä kaikilta osin. Suora TCE-paino suurentaa kuitenkin eroa.

Vahvempi standardointi edisti erityisesti yleisten tuotteiden välitystä.
Loppusadan kymmenen näytteen perusteella tuotetta kohden kauppiaita
oli g0–g7:llä noin 344 → 348 ja muilla 759 → 823. Tavallisimpien
tuotteiden virta suhteessa tarpeeseen kasvoi 15,20 → 16,33, harvinaisten
laski 7,52 → 7,26. Näytteiden keskimääräisen exchange-media-osuuden
johtajat olivat vertailuissa g26 ja g28, vahvemmalla g25 ja g29.
Kierroksella 50 g0 oli kaikissa ykkönen, mutta jo silloin sen osuus
arvopainotteisista välityspisteistä oli vain 0,027–0,040 %.

## Toteutuneet maksut ja maksuvaihtoehdot

Toistettiin kymmenen kierrosta kunkin neljän tallennuksen (40, 150, 300,
490) jälkeen kaikissa neljässä ajossa, yhteensä 13 120 057 kauppaa.
Jokaisen kierroksen mittarit täsmäsivät, kierroksella 500 tarkistettiin
myös tallennettu tila taulukoittain. Kunkin jakson viisi ensimmäistä
kierrosta alustivat paikallisen historian. Viideltä seuraavalta
tutkittiin 576 482 suoraan kulutukseen tähtäävää vaihtoa. Maksutuote
tarkoittaa näissä aloitteentekijän luovuttamaa tavaraa, ei oletusta
vaihtokaupan yleisestä suunnasta tai rahallisesta ostoaikeesta.

[Kaksi poistokoetta](PAYMENT_ACCESS.md) tehtiin toteutuneessa päätöstilassa
juuri ennen kutakin maksua, ei uusia sääntöjä talouteen. Koko maksutuote
oli ratkaiseva, jos millään muulla tuotteella ei saanut yhdeltäkään sen
hetken kumppanilta edes vähimmäiserää samasta tarvittavasta tuotteesta.
Tiukemmassa testissä jo viiden edeltävän kierroksen oma-aloitteisesti
varastoon hankitun, oman korin ylittäneen ja vielä poistettavissa olevan
lisävaraston poisto riitti estämään maksun. Tämä ei palauta aiemmin
maksettua vastiketta, mittaa itse valmistamisen vaihtoehtoa, osoita
ennakointia eikä seuraa yksittäistä erää. Käytetty tuote olisi voinut
päätyä seuraavaksi kulutukseen tai jakeluun.

**Harvinaisten osuus kunkin sarakkeen tapauksista**, yhdistetty lukumääristä
yli siementen, 0,50 / 0,75. Työaika tarkoittaa kaikkien kulutushankintojen
laskennallista omavalmistusaikaa, ei nettohyötyä.

| Kierrokset | Kaikki maksut | Koko tuote ratkaiseva | Lisävarasto ratkaiseva | Työaika |
|---|---:|---:|---:|---:|
| 46–50 | 13,3 / 12,5 % | 13,1 / 12,9 % | 20,5 / 21,5 % | 5,6 / 4,9 % |
| 156–160 | 21,7 / 21,4 % | 27,7 / 28,2 % | 45,7 / 51,9 % | 11,4 / 11,5 % |
| 306–310 | 25,3 / 20,2 % | 31,8 / 27,3 % | 57,2 / 44,6 % | 17,9 / 14,9 % |
| 496–500 | 24,0 / 25,8 % | 30,6 / 33,4 % | 56,9 / 56,6 % | 18,3 / 20,7 % |

Loppuotoksen 56,9 % ja 56,6 % tarkoittavat 1 701 / 2 987 ja 1 509 /
2 668 ratkaisevasta lisävarastomaksusta. **Ne eivät ole osuuksia kaikista
maksuista.** Harvinaisilla maksettiin 12 550 / 52 213 ja 12 169 / 47 101
kertaa. Lisävarasto oli ratkaiseva 13,55 %:ssa ja 12,40 %:ssa harvinaisilla
maksetuista kaupoista, muilla 3,24 %:ssa ja 3,32 %:ssa. Harvinaisten
maksukertojen absoluuttinen määrä laski alkuotoksesta, mutta ratkaisevien
lisävarastomaksujen määrä nousi 528 → 1 701 ja 555 → 1 509.

Kertoimen kasvattaminen ei parantanut loppuotoksen maksukäyttöä
johdonmukaisesti. Siemenellä 2063 harvinaisten osuus maksuista laski
24,42 → 21,22 %, siemenellä 2081 nousi 23,61 → 30,50 %. Myös ratkaisevista
lisävarastomaksuista osuus laski ensimmäisessä (57,49 → 49,78 %) ja nousi
toisessa (56,34 → 61,75 %). Neljä havaintoikkunaa ei ole jatkuva aikasarja.

Loppuotoksen maksutuotteen keskimääräinen hävikki laski harvinaisilla
13,14 → 9,60 % ja muilla 13,64 → 10,42 %. Uusien parien ensimmäisissä
kulutusmaksuissa (ei aiempaa vaihtoa viidellä edeltävällä kierroksella
eikä samalla kierroksella) vastaavasti 19,69 → 15,21 ja 21,53 → 18,46 %.
Etu on todellinen toteutuneissa kaupoissa, mutta tavallinen vaihdantakin
halpeni. Kyseessä eivät ole samat kaupat eri kertoimilla.

g0 yksin: maksukertojen osuus alkuotoksen 1,03 / 0,96 %:sta loppuotoksen
2,67 / 2,52 %:iin. Loppuotoksessa osuus ratkaisevista lisävarastomaksuista
8,97 / 8,58 %, mutta vain 0,43 / 0,32 % maksujen kattamasta
omavalmistusajasta. Vaikka g0 voi olla tärkeä pienen puutteen paikkaaja,
se ei hallitse ostovoimaa. g0–g2 yhdessä kattoivat lopussa 7,56 / 7,89 %
maksukerroista ja 22,10 / 24,81 % ratkaisevista lisävarastomaksuista.

## Johtopäätös ja toisto

[Varautumisen jatkotutkimus](ANTICIPATORY_PAYMENTS.md) erottaa toteutuneen
maksukäytön ostopäätöksestä ja juuri maksuhistorian synnyttämästä lisäerästä.
[Dashboardissa](experiment_results/payment_dashboard.html) voi vaihtaa
ajoa, tuotetta ja tarkasteluikkunaa.

Pidä 0,50 vertailuna ja 0,75 hyvinvointia parantavana ehdokkaana. Tutki
seuraavaksi samojen ajojen pidempiä, suhdannevaiheittain tasapainotettuja
maksuikkunoita. Tarkista erityisesti, auttaako ostettu lisävarasto hankkimaan
sellaista kulutusta, johon oma aika ei riitä, uusilta kumppaneilta ja uusia
vastikkeita vastaan. Tämä erottaa osan hyödyllisestä maksuvalmiudesta
tavallisesta välityksestä. Älä muuta varastointia näiden otosten perusteella.

Uusinta [tutkimuskirjaston ympäristössä](TRANSPARENCY_TRIAL.md)
alkuperäisten paikallisten tallennusten kanssa. [18 testiä](experiment_results/standardization_comparison_tests.xml).

```powershell
& $py -u -m scripts.standardization_payments runs/standardization_3000_30_100_500_2063_2081 experiment_results/standardization_payments.json
& $py -m scripts.analyze_standardization runs/standardization_3000_30_100_500_2063_2081 experiment_results/standardization_comparison.json --payments experiment_results/standardization_payments.json
& $py -m scripts.standardization_charts runs/standardization_3000_30_100_500_2063_2081 experiment_results/standardization_payments.json experiment_results/standardization_comparison.html
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/transparency_native src' tests/test_standardization_analysis.py tests/test_transparency_trial.py tests/test_inventory_pairs.py tests/test_payment_access.py --junitxml=experiment_results/standardization_comparison_tests.xml
```
