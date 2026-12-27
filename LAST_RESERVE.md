# Milloin viimeinen maksuerä kannattaa säästää?

[Korvaamattomuustutkimuksen](PAYMENT_NECESSITY.md) jatko. Agenttien
päätössääntöjä ei muutettu. Kyseessä on toteutuneiden kauppojen rinnalla
laskettu vaihtoehto, ei havaittu parannus elintasossa.

**Tulos:** hyödyllisin ennakkotieto oli toinen, vielä avoin oma tarve,
johon sama tuote oli ainoa mahdollinen maksu. Tulevia kierroksia ennustivat
etenkin oma rooli, varastot ja vaihtosuhteet. Pelkkä muisto aikaisemmasta
korvaamattomuudesta ei oikeuta maksamaan ylimääräistä varmuuden vuoksi.
Harvinaisille tuotteille ei löytynyt erityistä säästämisperustetta.

## Aineisto ja rajaus

Kaksi 3000/30/100-taloutta, siemenet 2039 ja 2053, alkuperäinen
inventory_bid-koe tarkoin varastoin. Päätökset 380–450, historia aina
viisi täyttä edeltävää kierrosta, seuranta viimeistään 453. Ei kyse
2063/2081-standardointikokeesta. Kaikki 100 tuttavapaikkaa käytössä.
g0–g7 on aiempi alhaisimman peruskysynnän ryhmä, ei tavaran fyysisen
niukkuuden eikä agentin havaitseman rahan määritelmä.

Uusinnan jokaisen kierroksen 375–450 mittarit, kaupparivit,
loppuvarastot ja tuotekohtainen TCE tarkistettiin lähtöaineistoa vasten,
380–450 myös maksujen saldot ja jäljelle jääneet tarjoukset. Koko tila
tarkistettiin 385 ja 410. Jokainen viimeisen erän toteutunut kauppa
löytyi myös mittaajan rinnakkaisesta hausta samalla määrällä ja kurssilla.
Seuranta käyttää aiemmin varmennettua [tarjousaineistoa](EQUAL_COST_LIQUIDITY.md).

Maksaja on oman vuoronsa aktiivinen vaihtaja. Tarkastelu ei väitä,
että barter-kaupassa olisi yleisesti tavara- ja rahapuoli. Viimeinen
käyttökelpoinen erä tarkoittaa maksua, jonka jälkeen varasto ei enää
ylitä agentin nykyistä tarverajaa + 1. Ei siis nollavarasto, eikä kaikkia
tapauksia, joissa jäljellä oleva summa ei riittäisi johonkin tiettyyn
isoon maksuun. Kaupan arvo on agentin oma; ostetut määrät nettona,
luovutetut bruttona. TCE:tä ei vähennetä kahdesti.

| Oma ostos | Kauppoja | Viimeinen erä | Muu maksutapa vähintään samaan määrään |
|---|---:|---:|---:|
| Kulutukseen, g0–g7 maksuna | 172 296 | 2 133 | 886 |
| Kulutukseen, muut | 523 259 | 4 467 | 2 821 |
| Varastoon, g0–g7 maksuna | 1 077 013 | 87 740 | 45 368 |
| Varastoon, muut | 8 365 627 | 828 232 | 503 096 |

Mittaus tutki kaikki suorat kumppanit, osapuolten ehdot, käytettävissä
olevat saldot ja haun kiellot juuri ennen kauppaa. Vertailuun valittiin
halvin muu maksutuote agentin omilla myyntirajoilla, ei jälkikäteen
kannattavinta. Joissakin tapauksissa uusi tarjous on alun perinkin
halvempi. Erotetaan erityisesti tilanteet, joissa säästämisestä
jouduttaisiin maksamaan **positiivinen lisähinta**.

**Määrärajoitus:** jos tarjous riittää suurempaan erään, sama ostos
edellyttää sopimista pienemmästä määrästä alkuperäisellä yksikkökurssilla.
Nykyinen koodi valitsee enimmäismäärän. Esimerkiksi varasto-ostojen
548 464 vaihtoehdosta vain 86:ssa löytyi yksikin toinen maksutapa, jonka
enimmäismäärä oli täsmälleen sama. Luku ei tarkoita 548 464:ää nykyisen
algoritmin identtistä vaihtoehtoa. Alla testataan myös kahden maksun
korvaamista yhdellä tarjotulla täydellä erällä.

## Saman ostoskorin ennakointi

Agentti voisi havaita jo omista neuvotteluistaan seuraavan tilanteen:
toisen vielä ostamattoman tuotteen kaikki sillä hetkellä toteutuskelpoiset
avaustarjoukset hyväksyvät vain nyt loppumassa olevan maksuvälineen.
Vähintään yhden muun kumppanin tarjouksen yksityisen ylijäämän on
ylitettävä nykyisen maksutavan vaihdon lisähinta. Päätelmä tehdään
ennen vaihtoa, aiemmin käytetyt toimittajat ja tyydytetyt tarpeet
sivuutetaan. Ei tietoisuutta toisten yksityisistä rajoista, verkoston
kokonaistilasta tai tulevista tapahtumista. Tämä edellyttäisi, että agentti
vertaa saamiaan mahdollisia tarjouksia; nykyinen loki ei osoita, että se
olisi tietoisesti kysynyt jokaisen tai saanut vastaavan hylkäyksen.

**Toteutumisen tarkistus:** kulutusvaiheen päätteeksi ennen omaa
valmistusta tarvitaan yhä toista tuotetta eikä yhtään käytettävissä
olevaa maksutapaa ole. Palautetaan vain säästetty saldo, vähennetään
korvaava maksu. Sallitaan yksi uusi kauppa muun kuin alkuperäisen tai
vaihtoehtoisen toimittajan kanssa; kohde ei saa olla alkuperäinen ostos
tai korvaava maksutuote. Käytetään parasta lisäkauppaa, ei summata
keskenään kilpailevia tarjouksia.

| Kalliimpi maksuvaihtoehto | Päätöksiä | Erillinen kannattava vaihto | Yhdistämällä lisäksi |
|---|---:|---:|---:|
| Vihje ennen maksua | 110 | 17 | 38 |
| Ei vihjettä | 2 789 | 10 | 15 |
| Vihje, harvinainen maksutuote | 13 | 0 | 3 |
| Vihje, muu maksutuote | 97 | 17 | 35 |

Erillisessä vaihtoehdossa suljettiin pois myöhemmät saman vuoron
kulutuskaupat, jotka käyttivät samaa myyjän tarjontaa tai vastaanottokykyä
kuin vaihtoehtoinen kauppa. Ilman tätä tarkistusta näyttäisi siltä, että
102/110 olisi onnistunut. Todellisuudessa 93/110 oli päällekkäisiä.
Sulkeminen on varovainen rajaus, ei todiste siitä, että myyjän saldo
varmasti loppuisi.

Yhdistämisessä seuraava toteutunut kauppa oli heti saman ostoksen jatko
vaihtoehtoisella tuotteella juuri vaihtoehtoiselta myyjältä. Edellytettiin,
että tämän alkuperäinen täysi tarjous kattaa yhteismäärän sekä suhteessa
miljoonasosan että enintään 0,001 yksikön tarkkuudella. Vähennettiin
jälkimmäisen maksun toteutunut kustannus, huomioitiin vähäinen määräero
ja tarkistettiin loput kulutusmaksut. Vihjeen 38 yhdistämisestä yksi
täsmäsi ilman mitään pyöristyseroa. Kyse on jälkikäteisestä tarkistuksesta,
ei ennusteen syötteestä. Ei simuloitu uutta tarjousjärjestystä.

Näillä ehdoilla 55/110 vastaan 25/2 789, erikseen 26/57 ja 29/53
kahdella siemenellä. Kierroksilla 419–450 osuus oli 29/54. Sama
ostoskori ja samat tarjoukset sitovat ennusteen ja tuloksen mekaanisesti
yhteen. Tämä on ensisijaisesti havaittavissa oleva kohdistusongelma,
ei tilastollinen osoitus oppimisesta. Harvinaisten kaikki kolme
onnistumista tulivat jälkimmäisestä taloudesta. Ei vahvaa yleistettävyyttä.

**Esimerkki:** siemen 2053, kierros 421, agentti 916, lokirivit 25287
ja 25288 nollasta lukien. Hän sai g3:a ensin 274,249 yksikköä
kumppanilta 2348 maksaen 174,378 g24:ää ja sitten 1 184,408 yksikköä
kumppanilta 903 maksaen 759,512 g11:tä. Jälkimmäinen tarjosi jo ensin
koko 1 458,657 g3-erää g11:tä vastaan. Lisähinta omilla arvoilla 1,565.
Sekä g18 että g22 olivat alussa vain g24:llä ostettavissa. Säästämällä
g24:n agentti olisi voinut saada 362,881 g22:ta kumppanilta 895,
yksityinen ylijäämä 58,311, netto 56,746. Myös g18:n olisi voinut saada
osittain, mutta samaa saldoa ei käytetä kahdesti.

**Entä alkuperäisestä ostoksesta luopuminen?** Kaikissa 6 600
kulutustapauksessa verrattiin säästetyn maksun käyttöä toiseen tarpeeseen
menetettyyn ensimmäisen kaupan ylijäämään. Yhteensä 38 voittoa, 14
harvinaisilla. Vihje ylitti tämän kustannuksen 20 kertaa (8 ja 12),
kaikissa myös lopussa, harvinaisilla 7/2 133 ja muilla 13/4 467.
Omalla valmistusajalla 19/20 oli myös positiivisia. Ei varmistettu
työajan riittävyyttä: oma valmistus on tässä vaihtoehtoiskustannus,
ei toteutunut korvaava tuotanto. Tilanteet voivat olla samoja kuin yllä.

## Seuraavat vuorot

Varasto-ostojen 548 464 vaihtoehdosta 122 700 ei olisi vaatinut lisähintaa.
Niiden edullisuus ei ole näyttöä maksuvalmiushyödystä. Tutkitaan
loppuja 425 764:ää (mediaanilisähinta 9,82 %). Toteutuneet muut
tapahtumat, tarvetaso, tarjoukset, tuotanto ja oppiminen pidetään ennallaan.
Kuljetetaan omaan saldoon kaksi erotusta: alkuperäinen maksu jää ja
vaihtoehtoinen maksu poistuu. Huomioidaan myöhempien omien ja passiivisten
maksujen saldot, varaston epälineaarinen pilaantuminen ja oma kulutus.
Ei lasketa kulutukseen sitoutuvaa saldoa rahahyödyksi. Keskeytetään, jos
saldoerotus vaihtaa merkkiä tai alkuperäinen kulutus ei säily.
Toisten varastoja ja hintapäivityksiä ei simuloida uudestaan.

Alkuperäisen vuoron päällekkäisyys rajasi pois 254 941 vaihtoehtoa.
Kaikista 425 764:stä jäi 101 974 vertailukelpoista seuraavalla vuorolla.
Pois jääneet ovat epävarmoja, eivät osoitettuja tappioita. Erityisesti
harvinaisista jäi 15,7 % ja muista 24,7 %. Näyte on valikoitunut.

| Maksutuote | Vertailukelpoinen | Uusi ostomahdollisuus | Kattaa lisähinnan | Osuus vertailukelpoisista |
|---|---:|---:|---:|---:|
| g0–g7 | 5 833 | 28 | 3 | 0,051 % |
| Muut | 96 141 | 3 497 | 477 | 0,496 % |
| Yhteensä | 101 974 | 3 525 | 480 | 0,471 % |

Uusi mahdollisuus edellyttää muuten maksamatta jäävää ostosta kuten
edellä. Arvostus jäädytetään alkuperäiseen päätöshetkeen: saatu määrä
kertaa oma ostoraja miinus luovutettu bruttomäärä kertaa oma myyntiraja.
Tämän ylijäämän on ylitettävä sekä alkuperäinen lisähinta että jäljellä
olevien saldoerojen nettokustannus hävikin jälkeen. Vaihtoehtoisella
oman valmistusajan laskennalla positiivisia 469, kummallakin mittarilla
samassa päätöksessä vain 180 (paras lisäkauppa voi vaihtua). Tiukimmassa
otoksessa, jossa näitä saldoja ei muissa kaupoissa liikutettu ennen
arviointia, vain 724 tapausta, joista 17 voittoja, ei yhtään harvinaista.
Vähintään yhdellä kolmesta seuraavasta vuorosta löytyi 582 voittoa,
joista 4 harvinaisia. g0 yksin ei kattanut lisähintaa kertaakaan.
Ei summata samaa saldoa monelta vuorolta eikä lasketa vajaata seurantaa
kolmeksi havainnoksi. Jos alkuperäinen varastohankinta jätetään
kokonaan tekemättä, vähennetään myös saamatta jäävä tavara ja sen
arvona käytetään rajattua ostohintaa. Tällöin 211/481 823 seuraavan
vuoron vertailussa, harvinaisilla 27/52 459, muilla 184/429 364.

**Tuottaja vai välittäjä?** Kalliimman vaihtoehdon 480 voitosta 385
oli maksutuotteen tuottajia (385/8 063), 52 kauppiaita (52/38 027) ja
43 kuluttajia (43/55 884). Harvinaisten tuottajista vertailuun jäi vain
6 ja kauppiaista 282, kuluttajista 5 545 (3 voittoa, muut 40/50 339).
Harvinaisen maksutuotteen varasto täydentyi kaupoista ennen seuraavaa
omaa vuoroa 91,4 %:ssa alkuperäisistä maksullisista vaihtoehdoista,
muiden 72,5 %:ssa. Täydennys ei välttämättä ollut täysimääräinen.
Maksutuotteen tuotanto ja saanti takaisin voivat selittää eroa. Ei
näyttöä harvinaisuuden itsenäisestä kielteisestä vaikutuksesta.

## Ennuste yli siementen

Sovitettiin logistinen malli yhden siemenen kierroksille 380–414 ja
testattiin toisen 419–450; sitten osat vaihdettiin. Tavoite on
**todennettavissa oleva** seuraavan vuoron voitto kaikista maksullisista
varastovaihtoehdoista, ei voitto ehdolla että myöhemmät maksut säilyvät.
Epävarmoista ei kirjata todennettua hyötyä. 192 540 testipäätöstä,
234 todennettua voittoa. Ei tuote- tai agenttitunnusta tai harvinaisuutta.

| Ennakkotieto | Parhaaseen kymmenykseen löytyi 234 voitosta |
|---|---:|
| Vain hinnat ja panos | 66 |
| Vain maksuhistoria | 68 |
| Hinnat, rooli, suhteellinen eräkoko, korvaavan tuotteen kate ja sama kumppani | 185 |
| Edellinen + hyväksyntäkerrat | 187 |
| Lisäksi omat kulutusmaksut | 187 |
| Lisäksi koettu korvaamattomuus | 186 |

Historia koskee kumpaakin tuotetta ja viittä edeltävää kierrosta,
kulutusmaksuissa lisäksi nykyisen vuoron jo tehdyt maksut alkuperäisellä
tuotteella. Korvaamattomuus on aiemman tutkimuksen paikallisten
vaihtoehtojen puuttumisen arvio, ei välttämättä havaittu hylkäys.
Opetusaineiston ylimmän prosentin rajalla täydellinen malli valitsi
2 169 päätöstä, joista 75 voittoja, kaikki tuottajilla. Yksityisten
nettojen summa jäi negatiiviseksi kummallakin testisiemenellä myös
pelkissä tarkistettavissa olevissa tapauksissa. Tämä ei ole yhteinen
rahayksikkö tai hyvinvointimittari. Todennäköisimmän onnistumisen
ennustaminen ei ole odotetun nettotuoton maksimointia.

**Jatko:** [maksujärjestyksen vertailu](BASKET_PAYMENT_ORDER.md) tehtiin
erillisillä kopioilla. Alkuperäinen suunnitelma: kokeile ensin vain mittauksena kahden ostoksen maksujen
kohdistusta, jossa toinen on yhden välineen varassa. Vertaa molempien
kokonaisten ostoskorien tulosta samoista lähtötiloista paikallisesti
uudelleensuunnitellen. Laske myös korvaavan maksuvälineen menetetty
käyttöarvo ja reagointi hinnanmuutokseen. Vasta sitten eri siemenillä
ja toisessa talousvaiheessa. Ei yleistä varastosuojaa tai harvinaisuusbonusta.

## Toisto

Aiemmat paikalliset aineistot: [varastot](PAYMENT_POSITIONS.md) ja
[tarjouslokit](EQUAL_COST_LIQUIDITY.md). Käytä
[eristettyä rakennusta](TRANSPARENCY_TRIAL.md), mutta kohteena
`tmp/reserve_wheel` ja `tmp/reserve_native` myös PYTHONPATH-muuttujassa.
Ei tuotantokirjaston vaihtoa. Tulostaulut luetaan [JSON:sta](experiment_results/last_reserve.json):
summary.paid = maksullinen vaihtoehto varastokaupassa, consume_paid =
kulutusostossa, warned = kulutusostos vihjeellä, forgo = kulutusoston
ja skip = varasto-oston poisjättö. ok, open ja win = vertailukelpoinen,
uusi mahdollisuus ja voitto, loppunumero = viive. combined_win lasketaan
erikseen. now_score koskee vain erillistä vaihtoehtoa. Summat eivät ole
riippumattomia agentteja tai simulaatioita. Tutkimuslokit ja paneelit
jäävät hakemistoon `runs/last_reserve_2039_2053`.

```powershell
& $py -u -m scripts.reserve_capture
& $py -u -m scripts.last_reserve
& $py -u -m scripts.reserve_results
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/reserve_native src' tests/test_last_reserve.py tests/test_necessity_forecast.py tests/test_payment_positions.py tests/test_acceptance_joint.py tests/test_payment_access.py tests/test_equal_cost.py tests/test_mature_payments.py --junitxml=experiment_results/last_reserve_tests.xml
```

[Mittaus](scripts/reserve_capture.py), [saldot](scripts/last_reserve.py),
[ennuste](scripts/reserve_results.py), [testit](experiment_results/last_reserve_tests.xml).
