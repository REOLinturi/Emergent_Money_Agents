# Kauppiaan hinta: kokeet omalla havaintojaksolla

## Missä ollaan 23.12.2026

**Hinnoittelu.** Oma täysi vuoroväli on perusteltu kirjanpidon
perusteella, ei siksi että se nostaa elintasoa. Kuudessa siemenessä
joustavan korin mediaani parani, mutta alkuperäisten kiinteiden
korien mediaani heikkeni ja Gini nousi. Neljän välin keskiarvo
vaimentaa suuria korotuksia, muttei yksiselitteisesti paranna
taloutta. Hankintahinnan perusteella laskettu alempi hintalattia
ei toiminut verrokkia paremmin. Jatketaan käyttöarvolattialla.
Kun välittäjällä on yli oman tarpeen ja hylly kasvaa, ostotarjouksen
pitäminen korkeintaan entisellään on kokeiltu erikseen.
Läpimyyntiä ei pidä samaistaa tulevaan nettovoittoon.

**Ostoskori.** Alaspäin pyöristynyt vajaus ei ole oikeaa kulutusta.
Asetetaan oman vuoron kauppojen jälkeen omassa valmistuksessa
perusosat ensin, eikä tehdä kaikille yhteistä vaihetta.
Rahoitustestissä on arvioitava sitä koria, johon aiotaan siirtyä.
Vanha arvio voi tulkita ylijäämän velaksi. Sitä ei pidä palauttaa
vain korkean elintason tai voimakkaiden suhdanteiden vuoksi.
[Vertailu ihmisistä, varmuusvarasta ja työnjaosta](PRIVATE_BUDGET_CHECKS.md).

**Seuraava päätös.** Tarkista, voiko agentti säilyttää saavutetun
elintason ilman jatkuvaa korotuksen ja leikkauksen vuorottelua,
kun perusosat ovat kunnossa. Arvioi myös, kuinka suuri osa
kasvusta ja huippulaskuista koskee samoja ihmisiä. Tarkista
valinnan toistuvuus uusilla siemenillä ennen mallin vakiinnuttamista.
Maksuvälineiden harvinaisuus ei ole hyväksymisehto.
[Keskeytys ja jatkaminen](PRICE_TRIAL_HANDOFF.md).
[Erilliset hakunopeutta koskevat tulokset](PRICE_SEARCH_PERFORMANCE.md).
Nopeusvertailussa pidetään valittu taloussääntö muuttumattomana.

Jatko [jäädytettyjen hintojen tarkistukselle](PAYMENT_PRICES.md).
Erillinen [haun oikeellisuus ja kierrosaika](PRICE_SEARCH_PERFORMANCE.md).
Tavoite ei ole nostaa harvinaisten osuutta vaan tutkia, pystyykö välittäjä
pitämään kaupan käynnissä hyväksymättä tappiollista tarjousta. Hintakokeet
eivät käytä tuotenumeroa, harvinaisuusluokkaa, ulkopuolista tietoa tai
maailmanmarkkinahintaa.

## Vertailuasetelma

3000 agenttia, 30 tuotetta, 100/100 aktiivista tuttavaa, 500 kierrosta
alusta saakka siemenillä 2039 ja 2053. Tutkimusreferenssin 64-bittinen
varasto ja TCE, varasto-oston rajana enintään oma myyntiraja, kerroin 0,50.
Sarjallinen Rust-kori arvioi tilanteen uudestaan jokaisen sitovan vaihdon
jälkeen. Ei muutoksia rooleihin, neuvotteluvaran jakoon, oppimiseen
tuotannossa, läpinäkyvyyteen, tarpeisiin tai varastotavoitteisiin.
Kokeiluja ei kytketä vanhoihin tallennuksiin.

| Tunnus | Havaintojakso | Korotuksen jaksot | Välittäjän alaraja |
|---|---|---:|---|
| control | Aiempi sekoitus | 1 | oma valmistus |
| personal | Oma vuoroväli | 1 | oma valmistus |
| window | Oma vuoroväli | 4 | oma valmistus |
| floor | Oma vuoroväli | 1 | täydennyskustannus |
| both | Oma vuoroväli | 4 | täydennyskustannus |

Päävertailut: personal vastaan control, window vastaan personal, floor vastaan
personal. Vasta sitten tutkitaan, muuttaako alaraja tasoituksen vaikutusta
(both vastaan floor ja both vastaan window). Yksi siemen on yksi kehityspolku,
ei 500 riippumatonta koehenkilöä. Ensimmäisen personal-ajon alku on nähty
asetelmaa kirjattaessa. Mahdollinen valinta tarkistetaan uusilla siemenillä.
Eri kokeiluversioiden yhteiset politiikat varmistetaan uusinta-ajoin.

## Paikallinen sääntö

1. Määrät hintapäätökseen kirjataan edellisen oman vuoron päättymisestä
   nykyisen päättymiseen. Myös passiiviset kaupat lasketaan kerran. Ensimmäinen
   jakso alkaa tyhjästä historiasta. Kalenterikierroksen raporttimääriä ei
   muuteta. Säilytetään vanha määrien kirjaus: aloitteentekijän myynti on
   perille tullut määrä, toisen osapuolen myynti lähtenyt määrä. Tämä
   epäsymmetria ei ole havaintojaksokokeen kohde.
2. Jos viimeisin jakso oikeuttaisi välittäjän opittuun myyntirajan
   korotukseen, arvioidaan jokainen neljästä jaksosta erikseen.
   Lähtöhinnasta b ja kunkin jakson vanhan säännön myyntiarvoista S ja
   kauppamäärästä n saadaan min(1,30 b, (b + S)/(1 + n)). Lasketaan
   neljän arvion aritmeettinen keskiarvo, vähintään b. Hiljainen tai
   puuttuva jakso antaa b:n. Nykyinen b on sama kaikille jaksoille eikä
   vanhaa tasoitettua hintaa tallenneta myyntihavainnoksi. Ennen korotusta
   edellytetään edelleen vähintään kahta myyntiä nyt, toteutunutta
   läpimyyntiä ja varastoa enintään oman tarpeen verran. Hiljaisten jaksojen
   alennukset säilyvät. Aiemman roolin omat kaupat säilyvät kokemuksena.
3. Erillisessä alarajakokeessa vain välittäjän omaa tarvetta suurempi
   varasto oikeuttaa käyttämään edullisempaa paikallista täydennystä.
   Oma menetetty arvo = maksuksi lähtenyt bruttomäärä kertaa oma
   luovutusraja kaupanteossa. Jaetaan nettomäärällä, joka oikeasti
   tuli varastoon. Näin kitka on mukana ilman kaksinkertaista vähennystä.
   Ei suoraan kulutukseen ostettua määrää eikä vastapuolen arvostusta.
   Kummankin kertymän vanhaa osaa alennetaan normaalilla aktiivisuuskertoimella
   0,80 oman vuoron lopussa. Kyse on omasta arvosta, ei markkinahinnasta.
   Kun V on hankintojen nettomääräkertymä, S viimeaikainen myyntimäärä,
   N oma tarve ja q pienin kauppa, paino on min(1, V / max(S, N, q)).
   Valmistuskustannusta madalletaan tällä painolla kohti toteutunutta
   yksikkökustannusta vain, jos jälkimmäinen oli halvempi. Näin satunnainen
   pieni löytö ei määritä ison virran hintaa. Muut alarajaehdot, ylivaraston
   alennus ja välittäjän osto- ja myyntirajojen järjestys säilyvät.
   Halpa korvaushankinta ei itsessään pakota alennusmyyntiin.

## Tarkistukset

- Ensisijaisesti verrataan kierroksia 101–500 ja erikseen 401–500. Mittarit:
  saavutetun elintason mediaani, keskiarvo ja p10, kiinteä kori, odotuksistaan
  jääneet, Gini, tuotanto, varasto, toteutuneet kaupat sekä työaika-arvolla
  mitatut vaihto- ja pilaantumistappiot erikseen. Suurin liukuvan 10
  kierroksen keskiarvon pudotus edeltävästä huipusta, herkkyys 5 ja 20
  kierrokselle, palautuminen ja vaihtelu. Ei tulkita kasvun hidastumista
  toistuvaksi suhdanteeksi ilman laskua ja palautumista.
- Jokaisen toteutuneen kaupan omat rajat ennen kaupantekoa, molemman
  osapuolen nettosaanti ja bruttoluovutus. Raportoidaan myös pienet
  negatiiviset tapaukset, ei vain 0,01 yksikköä ylittäviä. Tarkistetaan
  hintojen ja varastojen kelvollisuus sekä välittäjän ostoraja alle
  myyntirajan. Hinnan nousu tai kannattava kauppa ei todista tulevaa tuottoa.
- Harvinaiset ovat g0–g7. Verrataan dashboardin mittareita kulutusostojen
  maksuihin sekä kappaleina (kauppakerrat) että aloittajan omassa
  luovutusarvossa. Monikäyttö = agentti maksoi samalla tuotteella vähintään
  kahta eri tuotetta saman kierroksen aikana. Ei näytä yksin, miksi
  tuote hankittiin tai oliko sitä mahdollista korvata.
- Uusitaan 10 kierrosta neljästä tilasta (40, 150, 300, 490). Hintapäätökset
  otetaan jaksoilta +2…+7: yksi aloitusjakso ja kolme tulevaa täyttä
  havaintojaksoa. Opituksi lasketaan oma myyntirajan nousu yli sekä
  alarajan että vanhan hinnan (suhteellinen toleranssi 0,001 %).
  Tarkistetaan seuraavat kolme omaa jaksoa: tuliko myyntiä, hankintaa
  varastoon ja molempia. Verrataan myös samaa niukkuusehtoa täyttäviä,
  ei vain niitä jotka päätyivät korottamaan. Ryhmien koostumus voi muuttua.
- Uusintojen +6…+10: olisiko saman ostoksen maksamiseen kelvannut
  mikään muu tuote, jos maksajan kyseisen tuotteen varastopositio
  poistettaisiin juuri ennen päätöstä? Vastaava tarkistus vain viiden
  edellisen kierroksen varastohankinnoille. Tämä on hetkellinen pääsy
  kauppaan, ei koko ostoskorin vaihtoehtoinen toteutus. Kokeen varastot
  eivät muutu. Tulos ei yksin osoita ennakoivaa rahakysyntää.

## Ensimmäinen sarja: vaikutukset erikseen

[Koko tulostaulukko ja parierot](experiment_results/price_trials.json).
Kummankin siemenen kierrosten 101–500 tunnusluvuista otetaan tasapainoinen
keskiarvo. Mediaani ja p10 lasketaan joka kierroksella yli agenttien, ei
kaikista havainnoista kerralla. Pudotukset ovat siemenittäin erikseen.

| Ajo | Jousto: ka. | Mediaani | p10 | Gini | Alle odotuksen | Kiinteän korin mediaani | Suurin pudotus 2039 / 2053 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 13,60 | 10,57 | 3,50 | 0,404 | 7,12 % | 1,58 | 22,3 / 16,0 % |
| personal | 16,97 | 11,94 | 4,14 | 0,438 | 8,31 % | 1,52 | 12,2 / 10,7 % |
| window | 17,29 | 12,00 | 4,16 | 0,440 | 8,23 % | 1,49 | 5,8 / 13,1 % |
| floor | 12,40 | 11,07 | 4,31 | 0,320 | 8,78 % | 1,79 | 7,2 / 6,5 % |
| both | 12,38 | 11,09 | 4,17 | 0,323 | 8,84 % | 1,82 | 8,2 / 4,4 % |

| Ajo | Tuotanto, milj. yks. | Varasto, milj. yks. | Kauppoja/kierros | TCE/tuotos | Pilaantuminen/tuotos | Tuotanto/työaika 491–500 |
|---|---:|---:|---:|---:|---:|---:|
| control | 489 | 3 968 | 73 104 | 27,61 % | 1,83 % | 21,32 |
| personal | 592 | 4 223 | 71 224 | 28,11 % | 1,08 % | 28,07 |
| window | 602 | 4 255 | 71 535 | 27,93 % | 0,95 % | 27,70 |
| floor | 448 | 3 301 | 67 996 | 30,94 % | 0,34 % | 17,39 |
| both | 448 | 3 322 | 67 939 | 31,10 % | 0,37 % | 17,10 |

Tuotannon ja varaston fyysiset yksiköt eivät ole arvon mittareita. TCE ja
pilaantuminen suhteutetaan kumpikin ajanjakson yhteenlaskettuun tuotannon
aika-arvoon. Viimeisessä sarakkeessa työaika on tuotantomäärä jaettuna
kunkin tekijän tuotekohtaisella tehokkuudella ennen kierroksen oppimista.
Elastinen elintaso kasvoi enemmän kuin mediaani, kun taas kiinteän korin
mediaani jopa pieneni. Parempi mukautuminen halpoihin tuotteisiin ei ole
sama kuin jokaisen alkuperäisen tarpeen moninkertaistuminen.

**Havaintojakso.** [Ensimmäinen ero](experiment_results/price_first_change.json)
syntyi molemmilla siemenillä kierroksella 7 tuottajalla, ei välittäjällä.
Esimerkiksi agentin 91 tuotteen g26 myynti oli 2 728 edellisen oman vuoron
jälkeen ja 804 kalenterikierroksen alusta. Vanha testi näki vain 804, alle
895:n, ja myyntirajaksi tuli 0,5175 eikä 0,5380. Kaupat päätökseen asti
olivat samat. Järjestyksen ensimmäisessä viidenneksessä 2 727/34 883 ja
viimeisessä 1 120/41 195 ylijäämäisen tuottajan hintapäätöksessä hinta
laski, vaikka myynti koko omalla jaksolla ylitti tai saavutti rajan mutta
osajaksolla ei. Korjaus poisti nämä tapaukset; se ei poista paikallisen
vuorojärjestyksen taloudellisia vaikutuksia. Välittäjän 9 927 opitusta
noususta 2 914 ei täyttänyt koko oman jakson läpimyyntiehtoa. Korjatuilla
säännöillä vastaavia tapauksia oli nolla kaikissa neljässä haarassa.
Tämä on syy pitää korjaus riippumatta siitä, paljonko talous kasvoi.

**Hintapäätös.** Otantana neljä uusintaa kummaltakin siemeneltä.
Viimeinen sarake: vähintään yksi myynti ja yksi varastohankinta samalle
agentille ja tuotteelle seuraavien kolmen oman jakson aikana silloin,
kun nykyinen täysi niukkuus- ja myyntiehto täyttyi. Ei vaadita samaa
kumppania eikä todisteta, että myytiin juuri vastikään hankittu erä.

| Ajo | Opitut nousut | Näistä ≥20 % / katolla | ≥20 % g0–g7 | Kaikki ≥20 % vanhasta | Niistä lattia yksin riittäisi | Myynti ja täydennys |
|---|---:|---:|---:|---:|---:|---:|
| control | 9 927 | 4 532 / 2 870 | 426 | 5 686 | 785 | 84,45 % |
| personal | 8 038 | 2 810 / 1 683 | 451 | 3 609 | 366 | 85,95 % |
| window | 7 795 | 1 617 / 214 | 219 | 2 399 | 362 | 87,14 % |
| floor | 8 175 | 2 934 / 1 755 | 551 | 17 887 | 14 304 | 89,52 % |
| both | 7 937 | 1 079 / 127 | 233 | 16 255 | 14 126 | 90,06 % |

Neljän jakson arvio pienensi hyppyjä sekä absoluuttisesti että suhteessa
opittuihin korotuksiin. Se ei estänyt myöhempää täydentämistä tässä
otoksessa. Välittäjien joukko ja niukkuustilanteet kuitenkin muuttuivat.
Molemmilla personal-poluilla näkyi huippu 325/327, pohja 348/349 ja
palautuminen huipun tasolle 377/370. Window-ajoissa vastaavat suurimmat
laskut alkoivat eri aikaan ja olivat erikokoisia. Näin lyhyt jakso ei
osoita toistuvan suhdanteen jaksonpituutta tai ilmiön robustiutta.

**Miksi ei testattua halvempaa lattiaa?** Se paransi kiinteää koria ja
tasasi jakaumaa. Samaan aikaan joustava mediaani, tuotanto ja loppuvaiheen
tuottavuus laskivat, ja suuret hintahypyt yleistyivät. Kun välittäjä pääsee
eroon ylijäämästään, edullisen hankinnan vaikutus voi kadota heti. 4 990
suurta nousua olisi jäänyt pelkän lattian perusteella alle 20 prosentin,
jos edullinen hankintahistoria olisi huomioitu myös niukkuudessa.
Kaikki 14 304 eivät johdu tästä rajasta. Havaittavalla edellisellä jaksolla
13 003/14 939 suurta nousua seurasi hintaa, joka alitti vanhan lattian.
Vastaavuus ei yksin osoita syytä. Neljän jakson tasoitus ei poista tätä,
koska se ei ohita lattiaa. Vanha lattia on verrokki, ei todistettu optimi.

**Maksukäyttö.** Ensimmäiset neljä saraketta koskevat g0–g7:n osuutta
koko ryhmän vastaavasta mittarista. Viimeinen on erillinen hetkellinen
korvaamattomuustesti kulutusostojen otoksessa: maksutuotteen poiston
jälkeen kyseiseen ostokseen ei löytynyt muuta toteutuskelpoista maksua.

| Ajo | Välitysmittari | Arvopainotettu kauppiasmittari | Kulutusmaksuista kpl | Kulutusmaksuista oma arvo | Ei muuta maksua, harvinaiset / muut |
|---|---:|---:|---:|---:|---:|
| control | 12,25 % | 7,69 % | 22,80 % | 16,64 % | 39,29 / 29,56 % |
| personal | 9,03 % | 4,17 % | 24,60 % | 17,03 % | 37,05 / 29,50 % |
| window | 9,19 % | 4,27 % | 24,38 % | 16,64 % | 37,46 / 29,89 % |
| floor | 11,20 % | 3,19 % | 20,53 % | 11,67 % | 34,18 / 28,15 % |
| both | 11,20 % | 3,35 % | 21,09 % | 12,19 % | 33,94 / 27,80 % |

Harvinainen maksu oli toteutuessaan useammin ainoa löydetty keino.
Se ei tarkoita, että nämä tuotteet hallitsisivat kiertoa tai että niitä
ostettaisiin juuri tulevien maksujen vuoksi. Lattian muutos nosti
välitysmittaria mutta laski havaittua maksukäyttöä. Yhden indeksin
maksimointi olisi huono valintaperuste.

**Tarkkuus.** 373 404 661 kauppaa. Yksi [pyöristysraja](experiment_results/price_borders.json)
kierroksella 287 (2039, personal): f32-pisteet juuri positiiviset, f64:llä
juuri negatiiviset, tappio 0,0000153 eli noin 0,000000029 kertaa kyseisen
osapuolen oma vaihtokitka. Ei taloudellisesti merkittäviä alituksia.
Kontrolleissa 78 000 kierrosmittaria vastasi vanhaa aineistoa. 400
uusintakierroksella 31 243 268 kauppaa, sama mittaripolku ja kunkin
490–500-uusinnan lopussa sama tila. [Keskeytyneen jakson tarkistus](experiment_results/price_pause_replay.json)
käsittelee myös viimeisen haaran yökatkon.

## Yksinkertaisempi kilpailija

Alkuperäisten tulosten jälkeen lisätty `step`: kuten personal, mutta
opittu myyntirajan nousu rajataan yhteen tavalliseen hintaportaaseen
(`price_hike`, tässä 1,05) omassa jaksossa. Ei pakollista korotusta eikä
uutta prosenttiparametria. Ei neljän jakson muistia, ei ostohinnan,
alennuksen tai lattian muutosta. Myös tälle säännölle lattian nousu voi
nostaa kokonaishintaa enemmän kuin 5 %. Tämä ei ole osa alkuperäistä
viiden haaran asetelmaa.

Valintakriteerit ennen uusien siementen ajoa: ensisijaista ovat
johdonmukaiset omat päätökset sekä kyky täydentää ja käyttää varastoa.
Samalla tarkistetaan, etteivät suuret opitut hintahypyt vain korvaudu
toistuvalla hinnoittelun edestakaisliikkeellä. Verrataan mediaania,
alapäätä, kiinteää koria, kitkaa, eriarvoisuutta ja käänteitä. Jos
taloudelliset ja yksilötason erot jäävät siementen välisen vaihtelun
sisään, suositaan yksinkertaisempaa sääntöä. Harvinaisuus ei ole ehto.

## Uusinta ja valinta neljällä siemenellä

[Koonti, erikseen ensimmäinen ja toinen pari](experiment_results/price_policy_panel.json).
Uusilla siemenillä 2063 ja 2081 ajettiin personal, window ja step alusta
500:aan. Näiden kahden siemenen vanhat control-tulokset kelpuutettiin
vain makrovertailuun tarkistamalla tallennetut parametrit ja ajopolku.
Niistä puuttuvat uudet kaupantekohetken tarkistukset. Aineistot:
[step](experiment_results/price_step.json),
[uusinta](experiment_results/price_confirmation.json).
Siementen samanpainoiset keskiarvot kierroksilta 101–500:

| Sääntö | Jousto: ka. | Mediaani | p10 | Kiinteän korin mediaani | Gini | Alle odotuksen | TCE/tuotos | Harv. välitysmittari / arvomittari |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 13,70 | 10,62 | 3,49 | 1,56 | 0,406 | 7,21 % | 27,84 % | 11,97 / 7,43 % |
| personal | 16,83 | 11,87 | 4,11 | 1,50 | 0,436 | 8,25 % | 28,16 % | 9,08 / 4,14 % |
| window | 17,32 | 12,00 | 4,13 | 1,50 | 0,443 | 8,34 % | 28,05 % | 9,10 / 4,20 % |
| step | 17,01 | 11,85 | 4,06 | 1,46 | 0,442 | 8,32 % | 28,71 % | 8,96 / 4,15 % |

Oma havaintojakso nosti jokaisella siemenellä sekä joustavan korin
keskiarvoa (+22,9 % koontikeskiarvojen suhteena), mediaania (+11,7 %)
että alinta desiilirajaa (+17,6 %). Samalla joka siemenellä kiinteän
korin mediaani pieneni, Gini kasvoi ja useampi jäi tavoitteestaan.
Kumpikin harvinaisten välitysmittari laski. Kyse ei ole kaikkien
elämäntilanteiden yksiselitteisestä parantumisesta eikä rahapulman
ratkaisusta. Neljän jakson tasoitus lisäsi keskiarvoa 4/4 mutta mediaania
ja alarajaa vain 2/4, Giniä 4/4. Keskimääräisen elintason suurin lasku
window-ajoissa oli siemenittäin 5,8 %, 13,1 %, 11,0 % ja 12,7 %.
Kolmessa neljästä aiempi huippu saavutettiin uudelleen kierrokseen
500 mennessä. Näyttö on käänteistä eikä vakaasta jaksollisuudesta.

### Miksi tasoitus eikä yksi pieni askel?

[Yksilöiden seuranta 2039 ja 2053](experiment_results/price_followthrough.json)
sekä [2063 ja 2081](experiment_results/price_confirm_followthrough.json).
Neljän siemenen otoksista summatut päätökset. Kaksi viimeistä saraketta
ehdollistavat opittuun korotukseen. Peruutus = seuraava hinta palautui
vähintään lähtötasolle alaspäin välittäjäroolin jatkuessa. Eri kumppani
= seuraavan kolmen oman jakson aikana tuli varastoon tavaraa ja tämän
jälkeen samaa tuotetta luovutettiin eri kumppanille. Ei erätunnistusta.

| Sääntö | Opitut nousut | Näistä ≥20 % / katolla 30 % | ≥20 % g0–g7 | Peruutus | Eri kumppani (kaikki / harvinaiset) |
|---|---:|---:|---:|---:|---:|
| personal | 15 690 | 5 607 / 3 400 | 911 | 0,45 % | 85,53 / 85,35 % |
| window | 15 534 | 3 210 / 430 | 439 | 0,28 % | 85,99 / 86,93 % |
| step | 15 650 | 0 / 0 | 0 | 3,70 % | 86,06 / 83,64 % |

Yhden askelen sääntö estää suuret opitut nousut määritelmän mukaan.
Se ei hävinnyt kaikilla mittareilla: välittäjänä pysyttiin useammin ja
seuraavan jakson myynti oli yleisempi. Hintaa myös laskettiin seuraavalla
jaksolla harvemmin, mutta lasku perui useammin koko pienen korotuksen.
Suurta nousua on vaikeampi perua yhdellä alennuksella, joten pelkkä
peruutusosuus ei ratkaise valintaa. Step nosti TCE:n osuutta suhteessa
window-sääntöön kaikilla neljällä siemenellä ja heikensi keskiarvoa,
mediaania sekä p10:tä kolmella. Neljän jakson arvio säilyttää kyvyn
reagoida toistuvaan vahvaan paikalliseen markkinasignaaliin ja hillitsee
yksittäisen jakson vaikutusta ilman uutta hintakattoa. Valitaan se
jatkokokeen lähtötasoksi.

Harvinaisen maksuvälineen koko position poistaminen olisi estänyt
37,83 % sitä käyttäneistä kulutusostoista window-otoksessa, muiden
29,92 %. Personal-vastaavuudet ovat 37,16 % ja 29,60 %. Harvinaisilla
maksettiin window-ajoissa 24,49 % kulutuskaupoista ja 16,92 % niiden
omasta luovutusarvosta. Tämän perusteella nopea hinnannousu ei yksin
selitä harvinaisten vähäistä osuutta välityskierrosta.

### Tekninen rajatapaus

[Siemen 2063, kierros 479](experiment_results/price_spread_boundary.json):
välittäjän laskettu myyntihinta ylitti oston, mutta molemmat näkyivät
32-bittisinä samana lukuna. Ostorajan tarkistus tehdään julkaistavalla
tarkkuudella. Uusinta vastasi kaikkia 478 aiempaa lokiriviä ja
kierrosten 476–479 kaikkia 273 058 kauppaa. Ensimmäinen muuttunut
alkio oli agentin 1146 tuotteen g25 ostoraja. Ei käytetty epäonnistunutta
ajoa makrovertailuun. [Uusintaparin pieni pisteytysraja](experiment_results/price_confirmation_borders.json)
kierroksella 43, siemen 2063, window, koski molempia osapuolia:
suurin tappio 0,000000236 eli alle kaksi kymmenmiljoonasosaa omasta
TCE:stä. Tämä on eri asia kuin välittäjän osto- ja myyntirajan yhtyminen.

## Jatkokokeet: määrät ja kustannustieto

**Myyjän oma varastokirja (ledger).** Päätöstä varten mitataan saatu
nettomäärä ja koko annettu bruttomäärä molemmille osapuolille. Vertailu
on vain window-haaraan, ei uutta alennusta eikä oletusta, että hävikki
olisi itsessään onnistunutta myyntiä. Kysymys on, jäikö tavaraa hyllyyn.
Kaupan lisäarvo arvioidaan yhä erikseen kummankin nettohyödyllä.
Tämä ei muuta kalenteriraportointia, roolinoppimisen historiakirjausta,
varastotavoitteita tai TCE:tä suoraan.

[Samojen päätösten määrävertailu](experiment_results/price_flow_basis.json),
siemenet 2039 ja 2053, jaksot +2…+10 neljästä tilasta. Window-otoksessa
aloitteentekijän täyden poistuman käyttö ei lisännyt yhtään välittäjän
läpimyyntiehdon läpäisyä. Sen sijaan kummankin nettotoimituksen käyttö
olisi sulkenut 2 612/12 501 läpäisyä ja 2 601/11 722 toteutunutta opittua
korotusta. Tuottajilla koko poistuma ylitti myynnin vertailurajan 746
sellaisessa 348 168 ylijäämäpäätöksestä, joissa nettokirjaus alitti sen.
Kyse on ehdosta, ei samasta määrästä hinnanmuutoksia.
[Ensimmäiset hinnanmuutokset](experiment_results/price_first_ledger.json)
syntyivät tuottajilla. Siemenellä 2039 kierroksella 6 tuotetta g4 lähti
30,00 ja perille tuli 26,74 vertailurajan ollessa 28,86. Toisella
siemenellä ensimmäinen ero tuli kierroksella 8. Tehdään tämän vuoksi
myös kokonaisia ajoja: sama neljän jakson sääntö, kuin window, vain
virran kirjaustapa vaihtuu.

**Kustannusmuistin jatkuvuus (continuous).** Testi erikseen samalla
määräperusteella kuin both, ei ledger-kirjausta. Hinta-arviota laskettaessa
välittäjä muistaa omat toteutuneet hankintakustannuksensa myös viimeisen
erän loputtua. Paino pienenee normaalisti, jos muistissa olevan
hankintamäärän suhde menekkiin tai tarpeeseen laskee. Sama määrä-, rooli-,
käyttöarvo- ja hintavälirajoitus kuin both-haarassa; ainoastaan varaston
ja nykyisen oman tarpeen vertailu poistuu täydennyskustannuksen ehdosta.
Vertaa ensin both-haaraan ja sitten window-haaraan. Kaksi alkuperäistä
siementä, ei valikoida suotuisaa kehityspolkua. Mitataan suuret pakotetut
hinnannousut, myöhempi kauppa, varastojen täydentyminen, käyttö eri
kumppanin kanssa, maksuvalmius, jakauma, tuottavuus ja häiriöt.
Tasaisempi hinta tai suurempi rahamittari yksin eivät riitä.

### Koko varastopoistuma myyntinä

[Ensimmäinen pari](experiment_results/price_ledger.json) ja
[toinen pari](experiment_results/price_confirm_ledger.json), 150 316 783
kauppaa ledger-ajoissa. Ei havaittuja negatiivisia kauppakohtaisia
yksityisiä ylijäämiä näissä neljässä ajossa. Sama 101–500-rajaus.
[Seuranta 2039 ja 2053](experiment_results/price_ledger_followthrough.json)
sekä [2063 ja 2081](experiment_results/price_confirm_ledger_followthrough.json).

| Ajo | Jousto: ka. | Mediaani | p10 | Kiinteä mediaani | Gini | Alle odotuksen | TCE/tuotos | Pilaantuminen/tuotos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| window | 17,32 | 12,00 | 4,13 | 1,50 | 0,443 | 8,34 % | 28,05 % | 1,01 % |
| ledger | 16,52 | 11,73 | 4,09 | 1,51 | 0,434 | 8,15 % | 27,99 % | 1,25 % |

Ledger alensi Giniä ja kasvatti pilaantumisen osuutta 4/4. Keskiarvo,
mediaani ja p10 laskivat 3/4. Tuotannon 10 kierroksen keskiarvon
suurimmat pudotukset 21,8 / 15,9 / 14,8 / 20,8 % olivat joka siemenellä
window-ajoja suurempia. Elintason keskiarvon vastaavat laskut 14,9 /
13,4 / 15,5 / 20,9 %. Myöhempi siirto toiselle kumppanille opitun
korotuksen jälkeen 86,47 %, harvinaisilla 85,67 %. Harvinaisen maksun
korvaamattomuus 37,18 %, muilla 29,59 %. Muutokselle ei löytynyt
yksiselitteistä syytä valita sitä pelkän hyvinvoinnin tai maksukäytön
takia. Koko poistuma on silti hyllytilanteen kannalta oikea, kun taas
tuottaja voi perustellusti arvioida kysyntää perille menneestä määrästä.

### Kaksi toisistaan erillistä kysymystä

- **delivery vs ledger:** vain tuottaja käyttää molemmin puolin perille
  saatua määrää hintapäätöksessään. Välittäjä näkee koko hyllypoistuman.
  Esimerkiksi 30 yksikön poistuma, josta asiakas sai 27, on 30 yksikköä
  poissa varastosta mutta vain 27 yksikköä kysyntään toimitettua tavaraa.
  Rooli määräytyy vasta vuoron päättyessä. Kumpikin tieto kirjataan omista
  kaupoista. Ei muuteta sitä, miten rooli tai menekkioppi muodostuu.
- **single vs window:** varastoon tullut erä on jo mukana kaikissa
  hankinnoissa. [Alkuperäinen suunnitelma](LIQUIDITY_RESERVE_PLAN.md)
  painottaa sitä lisää. Kun jälleenmyyjä ostaa varastoon 50 ja myy 50,
  kahdesti huomioitu erä tekee kierron tasapainoluvuksi 50/100 eikä
  50/50. Toisaalta suurempi lähdevirta voi nostaa puskurin mittakaavaa,
  joten muutos ei ole yksisuuntainen. Kokeessa vain paikallista
  maksuvalmiuspuskuria laskettaessa käytetään kaikkia hankintoja kerran.
  Ei poisteta historiatietoja, ei oteta erillistä reserviä käyttöön.

[Jäädytetyt varastotavoitteet](experiment_results/price_liquidity_basis.json).
Neljä siementä, tilat 40, 150, 300, 490 ja 500. Kaikkiaan 1,8 miljoonaa
agentti-tuotehavaintoa per sääntö. Window-tilojen 269 943 välittäjä-
havainnosta puskurin kertakirjaus nostaisi tavoitetta yli 10 % 117 423
kertaa ja laskisi yli 10 % 4 890 kertaa. Alkujaan 159 445 avointa
varastohankintatarvetta, uusia 23 005, sulkeutuvia 1 063. Harvinaisilla
18 470 avointa, 6 137 uutta ja 352 sulkeutuvaa (42 075 havaintoa).
Ledger-tilojen harvinaisilla 18 634 avointa, 6 243 uutta ja 363
sulkeutuvaa. Tämä on valmius *harkita* ostamista päätöstilassa ilman
ehtoa kumppanista, hinnasta tai toteutuskelpoisuudesta. Ei ole havaittu
kauppa eikä arvio rahaksi muuttuvan tavaran osuudesta.

### Poistuuko hinnan pompahdus, jos viimeinen erä loppuu mutta muisti säilyy?

[Ensimmäinen ero](experiment_results/price_first_continuous.json) näkyi
kummallakin siemenellä kierroksella 9. Esimerkki siemeneltä 2053:
33 195 samaa kauppaa, välittäjä 1563, g7, varasto 45 ja tarve 77.
Aiempi alaraja antoi myyntirajaksi 1,056 ja ostorajaksi 1,00;
kustannusmuistin säilyttäminen 1,030 ja 0,95. Alaraja voi siis vaikuttaa
myös ostohalukkuuteen, vaikka ostorajan sääntöä ei muuteta.

[Kaksi siementä](experiment_results/price_continuous.json),
[omien jaksojen seuranta](experiment_results/price_continuous_followthrough.json).
Sama neljän jakson tasoitus kaikissa kolmessa. 80 418 041 kauppaa
continuous-haarassa ilman havaittua välitöntä yksityistä tappiota.

| Ajo | Mediaani 101–500 | p10 | Kiinteä mediaani | Gini | Alle odotuksen | Mediaani 401–500 | TCE/tuotos 401–500 | Tuotanto/työaika 491–500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| window | 12,00 | 4,16 | 1,49 | 0,440 | 8,23 % | 13,90 | 29,84 % | 27,70 |
| both | 11,09 | 4,17 | 1,82 | 0,323 | 8,84 % | 11,98 | 32,20 % | 17,10 |
| continuous | 12,52 | 6,10 | 2,11 | 0,288 | 5,65 % | 12,68 | 34,38 % | 18,26 |

Uusintaotoksissa vähintään 20 prosentin nousuja oli 16 255 (both)
ja 11 856 (continuous). Niistä pelkästään alaraja olisi riittänyt
14 126 ja 10 020 kertaa. Näistä niukkuuden aikana 5 247 ja 167.
Continuous-haaran 9 930 suuresta noususta, joiden edellinen oma
havainto oli otoksessa, 9 544 seurasi hintaa, joka alitti tavanomaisen
valmistusperusteisen alarajan. Portaan poistaminen auttaa, mutta
täydennyskustannus ja sen paino voivat yhä muuttua nopeasti.
Vastaava kokonaismäärä window-otoksessa: 2 399 suurta nousua, joista
362:een alaraja yksin olisi riittänyt. Nämä ovat polkukohtaisia määriä,
eivät samoille välittäjille laskettuja vaihtoehtoisia hintoja.

Jatkuva muisti on kiinnostava jakauman kannalta, mutta sitä ei valita
perussäännöksi. Opitun korotuksen jälkeen täydennys ja sitä seuraava
siirto eri kumppanille toteutuivat 84,38 %:ssa (both: 88,96 %).
Keskimääräisen joustavan elintason huipuista 208 ja 181 pudottiin
11,2 % ja 15,5 % pohjiin 374 ja 413 eikä kummastakaan palauduttu
huippuun 500:een mennessä. Viimeisellä sadalla kierroksella keskiarvo
oli 13,81 (window 22,00). Harvinaisten osuus kulutusmaksujen omasta
luovutusarvosta kierroksilla 101–500 jäi 10,78 %:iin (window 16,64 %).
Jakaumahyöty ei todista hinnanmuodostusta realistisemmaksi, eikä
kahden polun vaimeampi loppuvaihe todista pysyvää taantumista.

### Toimitukset ja kertakirjaus neljällä siemenellä

[Ensimmäinen pari](experiment_results/price_alternatives.json),
[toinen pari](experiment_results/price_confirm_alternatives.json),
[yksilöseuranta](experiment_results/price_alternatives_followthrough.json)
ja [uusinta](experiment_results/price_confirm_alternatives_followthrough.json).
Aloitettu kummassakin tapauksessa tyhjästä samoin asetuksin kuin
window ja ledger. Neljän siemenen keskiarvot, kierrokset 101–500.
Ensimmäisten kahden rivin luvut toistetaan vertailua varten.

| Ajo | Jousto: ka. | Mediaani | p10 | Kiinteä mediaani | Gini | Alle odotuksen | TCE/tuotos | Pilaantuminen/tuotos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| window | 17,32 | 12,00 | 4,13 | 1,50 | 0,443 | 8,34 % | 28,05 % | 1,01 % |
| ledger | 16,52 | 11,73 | 4,09 | 1,51 | 0,434 | 8,15 % | 27,99 % | 1,25 % |
| delivery | 16,65 | 11,75 | 4,13 | 1,43 | 0,434 | 8,12 % | 28,37 % | 0,93 % |
| single | 16,98 | 11,94 | 3,97 | 1,47 | 0,441 | 8,34 % | 28,86 % | 1,12 % |

**Tuottajan päätös (delivery vs ledger).** [Ensimmäinen ero](experiment_results/price_first_delivery.json)
osui kummassakin ajossa samaan tuottajaan ja kohtaan kuin kirjauksen
ensimmäisessä kokeessa. Korjaus palautti näissä kohdissa oman toimituksen
mukaisen ratkaisun. Kumpikin taho voi erottaa mitä itse luovutti ja
mitä perille tuli. Ei tarvitse tietää ostajan muuta menekkiä.
Joustavan korin keskiarvo, mediaani ja p10 nousivat kahdella ja laskivat
kahdella siemenellä. Kaikilla neljällä kiinteä mediaani ja pilaantuminen
pienenivät, TCE:n osuus kasvoi. Elintason keskiarvon pudotukset olivat
15,7 / 18,4 / 11,0 / 7,8 %, kaksi palautumista. Tuotanto / työaika
lopussa oli 25,68 (ledger 25,53; window 27,20). Välitystä toiselle
kumppanille opitun nousun jälkeen 86,62 %, harvinaisilla 85,65 %.
Ei negatiivisia toteutushetken yksityisiä hyötyjä 150 263 676 kaupassa.

**Varastotavoite (single vs window).** [Ensimmäinen ero](experiment_results/price_first_single.json)
oli molemmissa varastotavoitteessa kierroksella 2. Siemenellä 2039
enimmäismäärä pieneni 913,29:stä 912,87:ään ja toisella 636,05:stä
615,79:ään. Ehdokas ja pistemäärä olivat samat. Ensimmäiset kauppaerot
tulivat kierroksella 3. Talouden keskiarvo ja p10 laskivat, kitkan osuus
kasvoi ja tuotannon putoaminen syveni 4/4. Tuotannon 10 kierroksen
keskiarvo ei palannut suurinta laskua edeltäneeseen huippuun 500:aan
mennessä yhdelläkään siemenellä. Loppuvaiheen tuottavuus 24,61.
Välitystä toiselle kumppanille 86,29 %, harvinaisilla 86,09 %.
Ei negatiivisia toteutushetken yksityisiä hyötyjä 149 497 227 kaupassa.

| Ajo | Harv. arvopisteet | Harv. kiertopisteet | Harv. maksukerrat | Harv. oma maksuarvo | Ei muuta maksutuotetta (harv. / muut) |
|---|---:|---:|---:|---:|---:|
| window | 4,20 % | 9,10 % | 24,49 % | 16,92 % | 37,83 / 29,92 % |
| ledger | 4,33 % | 9,19 % | 24,41 % | 17,08 % | 37,18 / 29,59 % |
| delivery | 4,14 % | 9,23 % | 24,40 % | 16,92 % | 38,07 / 30,09 % |
| single | 5,03 % | 9,02 % | 23,49 % | 16,41 % | 37,22 / 30,48 % |

Kertakirjauksessa g0–g7:n välittäjärooleja oli keskimäärin 103 enemmän
kierroksella. Niiden määrä ja arvopainotettu **pisteosuus** kasvoivat
jokaisella siemenellä, mutta sekä kulutushankintojen maksukertojen että
oman maksuarvon osuus laski kaikilla. Välitysmittarin osoittaja sisältää
varastoon hankitun osuuden, hankkijoiden yleisyyden, kaupan merkittävyyden
ja ostojen ja myyntien tasapainon. Se ei ole arvon summa. Viimeinen
sarake perustuu vain aiemmin määriteltyihin maksukoejaksoihin.
Useampi kauppias ei vielä tarkoita yleisempää maksuvälinettä.

**Raportointivirhe.** Paikallisen maksuvalmiuden tuotetaulukko käytti
toisen, pois päältä olleen reservin kynnystä 0,01 paikallisen 2:n
asemesta, eikä huomioinut erillisen kertakirjauksen asetusta. Nyt
lasketaan sama lähdevirta ja hyväksyntäraja kuin agentilla, sekä
tavoitteen lisäys sen varsinaisella painolla. Tämä on lopputilan
diagnostiikkaa, ei uusi päätös. Dashboardin kolme rahapisteytystä ja
aikasarjat eivät käyttäneet tätä paikallista lisätaulukkoa.

### Hinta kaupanteon hetkellä

[Havaintojen rekonstruktio](scripts/price_observation_audit.py),
[ensimmäiset kaksi siementä](experiment_results/price_observations.json),
[toiset kaksi](experiment_results/price_confirm_observations.json).
Samat neljä kymmenen kierroksen uusintaa kuin edellä, kaikki neljä siementä.
49 961 281 kauppaa. Henkilökohtaisen myyntiarvon summat ja kauppamäärät
sekä niiden siirtyminen muistissa täsmäsivät toteutuneisiin kauppoihin.
Varastoon saatu arvo täsmäsi myös alennettuun kirjanpitoon tuotteittain ja
agenteittain. Kyse on vanhan säännön toistumisesta, ei sen virheettömyydestä.

Alla vasemmalla harvinaisten osuus varastoon tulleesta arvosta. Lasketaan
molempien puolten nettosaanti kertaa oma kauppahetken yksikköarvo
(oma ostoraja jaettuna koetun hyötykertoimen neliöjuurella). Pois jätetään
aloittajan välitön kulutus. Ei kerätä aiempia virtoja eikä painoteta
pisteillä. Välittäjä on vastaanottajan **rooli juuri tässä tuotteessa**
joko kauppahetkellä tai saman kalenterikierroksen lopussa. Kaikki arvot
ovat osapuolten omia, ei yhteiseen rahaan tai työaikaan muunnettuja.

| Ajo | Kaikki varastot | Välittäjänä saadut | Lopussa välittäjä | Harvinaiset maksut, joilta hintaväli sulkeutuisi | Muut maksut |
|---|---:|---:|---:|---:|---:|
| window | 21,67 % | 5,91 % | 6,12 % | 28 / 197 711 | 178 / 826 839 |
| ledger | 21,11 % | 5,90 % | 6,09 % | 28 / 197 388 | 203 / 810 899 |
| delivery | 21,25 % | 5,28 % | 5,46 % | 33 / 196 603 | 166 / 829 405 |
| single | 21,34 % | 6,56 % | 6,68 % | 38 / 187 463 | 177 / 843 061 |

Kertakirjauksessa (single vs window) välittäjänä vastaanotetun arvon
harvinainen osuus nousi kolmella neljästä siemenestä. Se ei ollut sama
asia kuin yleisempi käyttö maksuvälineenä. Harvinainen tuote voi myös olla
helposti käytettävä vastike **ilman** vastaanottajan välittäjäroolia.

Oikealla on rajattu testi maksuista kulutushankintoihin. Vaihdettiin vain
aloittajan edellisen vuoron lopussa päivitetty opittu myyntiraja siihen,
mikä se olisi ollut yhden oman jakson säännöllä samoilla tiedoilla.
Käytettiin kyseisen kaupan vastatarjousta ja kitkoja. Uusintojen jaksot
+2…+10, ei ensimmäistä, koska edellistä ratkaisua ei rakennettu sille.
Window-ajoissa 447 harvinaista maksua olisi kohdannut korkeamman ja 156
matalamman luovutusrajan. Hintaero yksin sulkisi 28 eli 0,014 % kaikista
toteutuneista harvinaisista maksuista (0,050 % niiden omasta arvosta).
Ei lasketa uutta määrää, valintajärjestystä, peruutuksia tai avautuvia
vaihtoehtoja. Tämä testi ei voi nähdä toteutumatta jäänyttä kauppaa, eikä
kattaa kaikkia hinnan pitkän aikavälin vaikutuksia.

### Yhdistelmäkokeen valintaperuste

Simple yhdistää delivery- ja single-muutokset samoihin neljän jakson
havaintoihin. Vertailut simple vs delivery (varastokirjauksen vaikutus),
simple vs single (toimitusmäärän vaikutus) ja niiden erotus suhteessa
window-vertailuun tehdään siemenittäin. Yksinkertaisuus on etu, ei
riittävä peruste. Vaaditaan paikallisesti selitettävä hinnanmuutos,
säilyvä kyky täyttää ostoskori ja palautua laskuista. Tarkastellaan myös
kiinteää koria, p10:tä, jakautumista, kitkaa ja tuottavuutta. Ei valita
polkua sen perusteella, mikä tuottaa suurimman rahapisteosuuden.

### Yhdistelmäkoe ja valinta

[Kaksi ensimmäistä siementä](experiment_results/price_simple.json),
[kaksi seuraavaa](experiment_results/price_confirm_simple.json) ja
[neljän kulman vertailut](experiment_results/price_policy_panel.json).
Kierrokset 101–500. Elintaso keskimäärin 16,87, mediaani 11,91,
p10 3,96, kiinteä mediaani 1,46, Gini 0,440, odotustaan alempana
8,14 %. TCE/tuotos 28,88 %, pilaantuminen/tuotos 1,18 %.
Tuotanto/työaika 491–500 oli 26,04. Tarkistetuissa 149 252 101
kaupassa ei negatiivista toteutushetken yksityistä hyötyä.
Opituista korotuksista (15 264) 3 050 oli vähintään 20 % ja 360
ylärajalla. Täydennys ja sitä seuraava siirto toiselle kumppanille
kolmen jakson aikana 86,11 %, harvinaisilla 85,83 %.

Elintason 10 kierroksen keskiarvon pudotukset 8,3 / 14,1 / 6,4 / 11,2 %,
kaikista palauduttiin. Myös mediaani palautui jokaisessa, tuotanto 3/4.
Pelkässä single-kokeessa tuotanto ei palautunut yhdelläkään. Toimitus-
ja kirjaussäännön vaikutuksia ei siis voi päätellä pelkästään erillisistä
ajoista. Yhteisvaikutus mediaaniin (simple − delivery) − (single − window)
oli +0,21, positiivinen 3/4. Vastaava p10-vaikutus −0,009, suunta 2/4.
P10 oli jokaisella siemenellä alempi kuin delivery- ja window-ajoissa,
pilaantumisen osuus suurempi kuin kummassakaan. Window-vertailussa
harvinaisten välittäjärooleja oli 131 enemmän kierroksella, arvopisteet
5,15 %, mutta kulutushankintojen maksukertaosuus 23,20 % (laski 4/4)
ja oma maksuarvo 16,06 % (laski 3/4). Kiertopisteet 8,97 %.

**Kehitysvalinta ennen lisävarmennusta:** delivery. Oma valmistus jää
alarajan perustaksi myös välittäjällä. Opittu myyntirajan nosto rajataan
neljän oman jakson yhtä painotetuilla arvioilla. Hyllystä hävinnyt ja
vastapuolen saama tavara ovat eri suureita. Välittäjä tarvitsee edellisen
täydentämiseen ja tuottaja jälkimmäisen arvioidessaan kysyntää. Kumpikaan
ei riipu siitä, kuka aloitti kaupan. Tämä on valinnan käyttäytymisperuste,
ei väite parhaiten suoriutuvasta taloudesta. Window antaa paremmat
keskiarvot ja mediaanit, mutta säilyttää aloitteentekijästä riippuvan
kirjaustavan. Alkuperäinen paikallinen varastotavoite säilyy
vertailukelpoisuuden vuoksi. Sen lisäpaino varastovirralla on oletus,
ei toinen fyysinen hankinta. Kertakirjauskaan ei poista rahakysymystä.
P10:n heikentyminen ja suurempi hävikki puhuvat sitä vastaan.

Valinta ei muuta vanhojen ajojen asetuksia. Ennen nopeuskokeen perusteella
tehtäviä johtopäätöksiä tarkistetaan vielä hintasummasta pois jääneiden
rajatapausten korjaus ja säilyykö tulkinta uusilla siemenillä.

### Hintamuistin tekninen kirjaus

[Viisi sääntöä yhteensä](experiment_results/price_observation_panel.json),
[uusinta rajatapauksista](experiment_results/price_credit_boundary.json).
Yhdistelmän 12 369 154 kauppaa sisältävässä lisäotoksessa ei ollut
kirjauspuutteita. Välittäjänä saadun arvon harvinainen osuus oli 5,85 %.
Kaikista viidestä säännöstä löytyi yhteensä 5/62 330 435 tapausta:
myynti ja osto laskettiin havaintojen lukumäärään, mutta hinta jätettiin
summasta pois, jos kummankaan tai toisen hyöty ei pyöristyksen jälkeen
ylittänyt ykköstä. Tämä vastaa nollahintaisen kaupan kirjaamista.
Neljässä molempien todellinen laskettu kerroin oli 1,00000002–1,00000005.
Yhdessä se oli 0,999999993. Kaupan hyväksyntään ei koskettu.
Uusittaessa näitä jaksoja täydellä kirjauksella (todellinen oma arvio
myös tällaisesta kaupasta) hintasummat ja muisti muuttuivat, mutta ei
yksikään osto- tai myyntiraja eikä toteutunut kauppa. Lopussa jokainen
tilataulukko oli sama. Tämä ei takaa samaa kaikkialla.

**Varmennus ennen tuloksia:** 2111 ja 2113, alusta 500 kierrosta
3000/30/100, viisi sääntöä control, personal, window, delivery ja retail.
Retail on delivery täydellisellä hintakirjauksella. Muita asetuksia ei
muuteta. Arviointijaksot 101–500 ja 401–500. Havaintojaksosta odotetaan
joustavan mediaanin paranemista ja tasoituksesta suurten hinnankorotusten
vähenemistä. Toimitusmääriä käytetään yksilöperusteen vuoksi, ellei
ilmene selkeää ongelmaa kummankin siemenen elintasossa tai dynamiikassa.
Yksittäisen siemenen menestystä ei tulkita yleiseksi tulokseksi.

### Riippumattomat tarkistukset

[Viisi hintasääntöä koskeva yritysvertailu](scripts/compare_price_decisions.py)
erottelee hintojen julkistamisen, valinnat ja toteumat. Käytössä ovat vain
kierroksittaiset tiivisteet. Ne eivät yksin kerro, kumpi muutos ehti ensin
saman kierroksen sisällä. Varastoarvio ja toisen osapuolen viime kauppojen
tulos eivät ole yhteistä julkista tietoa.

[Hyllyvertailu](scripts/price_shelf_audit.py) käsittelee havainnot
samoin kaikille säännöille. Varastoon ostoa verrataan todelliseen poistoon
omien vuorojen välillä, 0,5 yksikön vähimmäiserän tarkkuudella. Kuten
agenttien korotuspäätöksessä, myös hankinta suoraan omaan kulutukseen
lasketaan ostoksi; vastaavasti maksut ovat myyntejä. Kyse ei ole
tuloslaskelmasta. Varastotilanne arvioidaan päätöshetkellä, ei vasta
myöhempien vaihtojen ja pilaantumisen jälkeen. Erota nosto yli edellisen
hinnan ja alarajan (0,001 % toleranssi) pelkästä alarajasta ja
roolinvaihdoksista. Vertaile myös asiakkaalle toimitettuun nettomäärään.
Jaksot +2…+10, ei vain seuraavana jaksona aktivoituneita tuotteita.

[Varaston arvostus ja elintaso](scripts/price_welfare_audit.py) on
eri kysymys kuin välittäjän tarjoushinnan alaraja. Toistetaan
[aiemman tarkastuksen](PROJECT_ASSESSMENT_AND_ROADMAP.md) avoin kysymys
koko väestölle neljässä ikävaiheessa, kymmenellä kierroksella kussakin.
Rekonstruoi ennen agentin omaa vuoroa tapahtuneet suorat vastapuolikaupat
samassa järjestyksessä. Vaadi alkuperäisen tavoitteen yksilökohtainen
täsmäys ennen vastakokeita. Muuta vain yhdessä laskennassa:

- Ylijäämän arvostuskatto vähintään nolla. Tarvevajeet saavat edelleen
  negatiivisen arvon.
- Myyntiin mukaan oman vuoron jälkeinen osuus; edellisen myynnin
  vähennys säilyy. Ei täydellinen omien vuorovälien vertailu.
- Edelliset yhdessä.
- Vertailun vuoksi aiemmin itse arvioitu varastoraja enimmäismääränä.

Kaikki ovat **yhden päätöksen** laskelmia. Muutos kulutustavoitteessa
ei ole muutos toteutuneessa elintasossa. Tarkista erikseen, paljonko
kiinteän korin ja kokonaismäärän luvut muuttuvat, kun käytetään juuri
päätetyn kierroksen kysyntäpainoja ja toteutunutta lisäkysynnän
aktivointikynnystä. Tarpeeksi jääneiden määrien aiempi pyöristys säilyy.

Vajeeksi lasketaan lisäksi yli prosentin poikkeama omasta juuri valitusta
kokonaismäärästä ja erikseen pienimmän tuotekohtaisen perustarvesuhteen
jääminen alle 0,99:n. Ensimmäinen ei ole sama kuin dashboardin laskennallinen
aspiration balance, joka arvioi seuraavan tavoitteen rahoitusvaraa.
Jaksopituudet lasketaan vain yhtenäisissä havaintoikkunoissa.
Kummankin reunan katkaisukerrat ilmoitetaan. Ei ekstrapoloida kestosta
ikkunan ulkopuolelle. Katso [seurantakoodi](scripts/price_households.py).

## Erillinen varallisuuden arviointi: koeasetelma

Jos hyllyvertailu vahvistaa merkittävän arvostusongelman myös uusilla
hinnoilla, tee seuraava erillinen tutkimus ennen taloussäännön lukitusta.
Vain ylijäämän arvo kulutustavoitteen asettamisessa saa muuttua.
Hintarajaa, saldotietoja, tavoitevarastoja, alijäämän arvostusta, rooleja,
oppimista tai kulutustasojen korotuskertoimia ei muuteta.

- **retail:** edellä valittu hinnoittelu, entinen varallisuusarvio.
- **clamp:** vain ei-negatiivisen ylijäämän arvostuskatto vähintään nolla.
- **passive:** arvioi kysynnän muutosta *kahden yhtä pitkän, kokonaisen
  vuorovälin* perusteella. Vertaa ennen oman vuoron kauppoja edellisen oman
  vuoron lopusta kirjattua vastapuolena luovutettua määrää samaan edelliseen
  havaintoon (alussa nolla). Muut voivat käydä kauppaa agentin kanssa
  tämän välin aikana. Ei oma-aloitteista maksamista. Negatiivinen katto
  edelleen mahdollinen, joten vain diagnoosi. Ei identtinen C-arvion kanssa.
- **bounded:** edelliset kaksi muutosta yhdessä.
- **uses:** ei kahden kauden myyntiennustetta. Arvosta enintään se osa
  erästä, jonka voisi käyttää itse seuraavaan korotettuun koriin
  (enintään oma osto- tai valmistushinta, näistä pienempi) **tai** luovuttaa
  tavanomaisen jakson aikana (oma myyntiraja). Käytä vaihtoehtojen suurempaa
  kokonaisarvoa, älä summaa. Menekkiarvio on olemassa oleva oma diskontattu
  myyntihistoria kertaa (1 − aktiivisuusdiskontto). Tämä on varovainen
  menekkimittakaava, ei varma kauppa eikä täsmällinen kalenterikeskiarvo.
  Vastapuolen ja oman aloitteen määrien aiempi ero säilyy tässä historiassa.
  Arvo ei voi pienentyä erän kasvaessa, kun kokemukset ja hinnat ovat samat.
  Ankkuri: raportin §3.4, ei väite C-koodin toisintamisesta.

Ensimmäinen pari 2111 ja 2113, 3000/30/100, 500 kierrosta. Sama retail
tarkistetaan toistolla ja päätöstiivisteillä. Vertaa ensisijaisesti
101–500 sekä lopun 401–500. Henkilökohtaiset vajeet, peruspuutteet,
tinkiminen ja vuorojonon asema sekä mediaani, p10, eriarvoisuus,
vaihdot, tuotanto, kitka ja palautuminen laskuista. Älä pidä suurempaa
tavoitetta tai harvinaisten suurempaa osuutta itsessään onnistumisena.
Varmista valinta toisilla siemenillä, jos koe on mielekäs. Kaksi
kehityskulkua ei riitä vahvistamaan suhdannetta tai kausaalista rahateoriaa.

## Riippumaton hintavarmennus

[2111 ja 2113](experiment_results/price_holdout.json),
[kaikki kuusi paria](experiment_results/price_six_seeds.json),
[todelliset luovutukset](experiment_results/price_holdout_followthrough.json),
[hintamuistin uusinta](experiment_results/price_holdout_observations.json),
[rajatapaukset](experiment_results/price_holdout_borders.json) ja
[päätösten vertailu](experiment_results/price_holdout_decisions.json).
Nämä ajot ovat **ennen** varallisuusarvion muutoksia. Kymmenen
alusta ajettua 500 kierroksen jaksoa, 377 199 562 hyväksyttyä kauppaa.
Ei negatiivista toteutushetken nettoarvoa kummallekaan edes ennen
pienten lukujen toleranssia. Ei takaa tulevaa jälleenmyyntikatetta.
Kauppojen tarkistus molemmin puolin, täyden tilan uusinnat
41–50, 151–160, 301–310 ja 491–500, lopputilan taulukot ja 78 mittaria.

| Jakso 101–500 | Volyymi ka. | Mediaani | p10 | Kiinteä med. | Gini | Arvioitu alitus | TCE | Pilaantuminen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control, 6 | 13,81 | 10,70 | 3,51 | 1,550 | 0,407 | 7,28 % | 27,95 % | 1,73 % |
| personal, 6 | 16,82 | 11,87 | 4,11 | 1,484 | 0,436 | 8,30 % | 28,32 % | 1,01 % |
| window, 6 | 17,21 | 11,93 | 4,11 | 1,483 | 0,442 | 8,31 % | 28,28 % | 0,96 % |
| delivery, 6 | 16,84 | 11,79 | 4,12 | 1,440 | 0,437 | 8,20 % | 28,37 % | 0,88 % |
| control, 2 uutta | 14,03 | 10,84 | 3,55 | 1,536 | 0,409 | 7,42 % | 28,18 % | 1,77 % |
| personal, 2 uutta | 16,82 | 11,89 | 4,10 | 1,460 | 0,435 | 8,39 % | 28,62 % | 1,01 % |
| window, 2 uutta | 16,99 | 11,78 | 4,09 | 1,441 | 0,442 | 8,24 % | 28,74 % | 0,84 % |
| delivery, 2 uutta | 17,21 | 11,88 | 4,10 | 1,453 | 0,442 | 8,37 % | 28,38 % | 0,79 % |
| retail, 2 uutta | 17,23 | 11,87 | 4,09 | 1,457 | 0,443 | 8,37 % | 28,35 % | 0,78 % |

Samat raportointimääritelmät kuin ensimmäisessä kokeessa. Kiinteä
mediaani on vanha arvio jälkikäteen päivitetyillä painoilla, alitus on
arvioitu rahoitusasema, ei toteutunut kulutusvaje. Yhden kehityskulun
paino on yksi; kahden uuden rivit sisältyvät myös vastaaviin kuuden
riveihin. Retailia ei lasketa mukaan deliveryyn eikä päinvastoin.

- **Oma havaintoväli** nosti keskiarvoa, mediaania ja p10:tä, mutta
  nosti myös Giniä ja arvioitujen alitusten osuutta sekä alensi
  kiinteän korin mediaania jokaisella kuudella siemenellä. Vanhasta
  hintasäännöstä tarkistettavissa neljä tapahtumahistoriaa: 5 930 /
  19 866 opittua korotusta ei täyttänyt oman kokonaisen vuorovälin
  menekkiehtoa. Personal-, window- ja delivery-kokeissa ei yhtään.
- **Tasoitus** vähensi vähintään 20 %:n opitut nostot 8 294 / 23 282
  (35,6 %) → 4 732 / 23 342 (20,3 %), ylärajalla 5 012 → 611.
  Harvinaisilla 1 334 / 3 267 → 636 / 3 281. Keskiarvo nousi 5/6,
  mediaani 3/6, p10 vain 2/6; Gini nousi 6/6. Tasaisemmat tarjoukset
  eivät itsessään tuota tasaisempaa tulonjakoa. Elintason keskiarvon
  suurin lasku 10 kierroksen ikkunoissa oli window-ajoissa 5,8–13,1 %,
  palautuminen 5/6. Ei näyttöä säännöllisestä jaksosta.
- **Luovutus- ja toimitusmäärän erottaminen** ei johdonmukaisesti
  nosta tai laske kolmea volyymimittaria (kukin 3/6). Kiinteä
  mediaani alempi 5/6. Yksilöperuste säilyy, suuremmat makroluvut eivät
  perustele aloittajasta riippuvaa kirjausta. Molemmilla uusilla
  siemenillä retail saavutti korkeammat joustavan korin mediaanit
  kuin control. Pudotukset 8,0 ja 14,1 %, jälkimmäinen ei kokonaan
  palautunut 500:een mennessä. Tuotanto palautui kummallakin.
- **Raha:** kuudella delivery-siemenellä harvinaisten osuus
  kiertopisteistä 9,18 % (control 11,88 %), arvopisteistä 4,09 %
  (7,49 %). Todellisissa kulutushankinnoissa 24,29 % maksukerroista,
  16,86 % ostajan omasta maksuarvosta. Tapahtumaotoksessa koko kyseisen
  maksutuotteen poistaminen sulkisi saman ostoksen 37,8 %:ssa
  harvinaisilla ja 30,0 %:ssa muilla. Harvinainen voi auttaa
  tietyssä vaihdossa ilman pysyvää hallitsevaa raharoolia.
- **Valinta seuraavan kokeen vertailuksi: retail.** Ensimmäinen
  hintaero kontrolliin tuli omaa väliä käytettäessä molemmilla
  kierroksella 7. Tasoituksen ensimmäinen ero kierroksilla 9 ja 10.
  Kirjaus täysimääräiseksi ei muuttanut 2111:n yhtään julkaistua
  rajaa, tarjousyritystä, toteumaa eikä 78 raporttilukua 500 kierroksessa,
  vaikka yksittäisessä tilakuvassa oli muistiero. Siemenellä 2113
  ensimmäinen julkaistu ero tuli 377, toteuma 378 ja elintaso 379.
  Jaksolla 401–500 elintason mediaani 13,30 → 13,26. Suurin
  keskiarvopudotus siirtyi ja kasvoi 9,8 → 14,1 %. Samanlainen
  keskimääräinen taso ei siis takaa samaa kriisiajankohtaa.

### Hylly ja kulutustavoite uuden hinnoittelun jälkeen

[Uusinnat](experiment_results/price_holdout_shelves.json) ja
[yhteenveto](experiment_results/price_holdout_shelf_summary.json).
Jokainen valmistelussa päätetty tavoite täsmäsi yksilöittäin: viidessä
säännössä yhteensä 1 200 000 henkilöjaksoa. Verrattiin todellisia
hyllypoistoja molemmilla puolilla vaihtoa, ei aikaisempaa aloittajan
nettokirjausta. Hintaehdot +2…+10, siis 36 kierrosta/siemen.
Hankintojen enemmyyteen lasketaan myös omaan kulutukseen saatu määrä,
joten se ei aina tarkoita kirjanpidollisen loppuvaraston kasvua.

- Control: korotuksia yli sekä vanhan hinnan että uuden alarajan,
  vaikka hankittiin enemmän kuin luovutettiin: ostossa 4 700 / 17 560,
  myynnissä 4 622 / 14 983. Omalla vuorovälillä nolla kaikissa
  neljässä haarassa. Retail: 11 609 osto- ja 11 435 myyntikorotusta
  yli alarajan. Ei ostorajan nostoa ilman myyntiä tai samaan aikaan
  myyntirajan laskun kanssa. Tyhjällä hyllyllä (enintään 0,5) ja
  riittävällä menekillä ostorajaa nostettiin harkiten 4 773 / 7 119.
- Retail: 417 901 / 937 388 välittäjätapauksessa hankittiin enemmän kuin
  luovutettiin. Näistä 65 476 ostorajan ja 76 162 myyntirajan nostoa,
  joissa pakollinen alaraja jo yksin riitti nousuun. Hinnan
  alaraja ja opitun hinnan nosto eivät ole sama päätös. Hyllyn
  läpimenosta huolimatta vastaanottaja saa kitkan takia vähemmän:
  ostorajan harkituista korotuksista 2 932 ja myyntirajan 2 358 eivät
  olisi täyttäneet nettotoimitukseen pohjautuvaa menekkiehtoa.
- Retail, erillinen varallisuusarvio kaikilla 40 havaintokierroksella:
  197 190 / 240 000 henkilöjaksoa sisälsi vähintään yhden negatiivisesti
  arvostetun positiivisen ylijäämän. Sen suuruus ylitti kokonaisen jakson
  aikabudjetin 153 562 kertaa. Nollalattia olisi nostanut tavoitetta
  123 342 kertaa (51,4 %), joista 82 654 käänsi laskun nousuksi.
  Myöhäisen myynnin lisääminen yksin nosti tavoitetta ensimmäisellä
  viidenneksellä 15 785 / 48 000, viimeisellä 6 567 / 48 000.
  Pelkän nollarajauksen jälkeen yhden 0,5 lisäerän antaminen olisi
  pienentänyt arviota 190 / 4 875 161 ylijäämätapauksessa, kun koko
  erä vaihtaa arvostusperustetta. Todellinen epäjatkuvuus, mutta tällä
  lisäyksellä harvinainen. Tavoite ei ole toteuma.
- Toteumassa 3,72 % jäi yli 1 % päätetystä kokonaiskorista, vaje näillä
  keskimäärin 11,1 %. Seuraavalle havaittavalle kierrokselle vaje
  jatkui 33,0 %. Ainakin yksi tuote jäi alle 99 % perustarpeesta
  1,37 %:ssa. Kaikissa näissä 3 295 tapauksessa tuotemäärien summa
  ylsi silti koko peruskorin määrään. Jälkikäteisten painojen
  vaihtaminen käytettyihin ja aktivointikynnyksen huomiointi muutti
  volyymimediaania alle 0,000004 joka kierroksella; kiinteää mediaania
  keskimäärin 1,598 → 1,607. Vajeet eivät ole pelkkä mittausvirhe.

### Ensimmäinen näkyvä kirjausero

[2113, uusinta 301–378](experiment_results/price_holdout_credit.json),
[toisto](scripts/price_credit_trace.py). Molempien haarojen kaikki
päätöstiivisteet ja mittarit täsmäsivät omiin alkuperäisiin lokeihinsa.
Ensimmäiset 5 441 833 toteutunutta kauppaa keskenään samoja. Agentti
2946 maksoi tuotteella g4 hankkiessaan g25:tä kulutukseen kierroksella
375. Molempien koettu hyötykerroin noin 1,000000063. Toisen kerroin
pyöristyi tasan yhteen. Aiempi ehto jätti *molempien* hintatulon pois,
mutta lukumäärän mukaan. G4:n kahden myynnin havaintosumma oli siksi
0,933278 eikä 1,599944. Vain muisti poikkesi 375–376. Kierroksella
377 agentti asetti välittäjänä yhden eri myyntirajan 0,701754 →
0,736465. Seuraavan kierroksen 66 059. yritys: agentti 2357 osti samalta
2946:lta samaa g4:ää g14:llä varastoon, mutta sai 3 203,82 sijaan
3 159,31 yksikköä. Vaikutus voi siten alkaa määristä eikä kumppanin tai
tuotteen vaihtumisesta. Ei ole perustetta pitää puuttuvaa havaintoa
oikeana siksi, että vertailuajo palautui laskusta nopeammin.

## Kulutuksen rahoitus: jatkokokeen rajaus

Ensimmäisellä kehityssiemenellä 2111 pelkkä nollalattia heikensi
toteumaa. Siksi seuraavat vertailut ovat **etsintää** eikä niiden
paremmuus samalla aineistolla todista syytä yksinään. Ratkaisu on
tarkistettava uusilla siemenillä. Perustelut ennen jatkoajojen tuloksia:

1. Kaupan pieni jäännös ei ole toimitus. Vanha koodi asettaa alle
   pienimmän kaupan jäävän tarpeen nollaan. Säilytä positiivinen
   jäännös valmistukseen. Älä tee uutta alle vähimmäiskoon kauppaa.
2. Vain kun oma työaika ei riitä, käytä siitä ensin puuttuvien
   perustarpeiden valmistuksen vaatima osa ja jaa loppu lisätarpeisiin.
   Laske vain tämän agentin vielä puuttuvat määrät *kauppojen jälkeen*.
   Sama aika, ei yhteistä peruskierrosta eikä lisää velkaa. Jos
   perusosakaan ei mahdu budjettiin, raportoi siitä puute. Raportin
   §3.1 ja §3.3 perustelevat ensisijaisuuden. Tarkista erikseen
   ettei kirjanpidon jäännöksiä tulkita hyvinvoinniksi.
3. Arvioi kuinka paljon seuraavan kulutustason rahoitus voi todella
   nojata omaan varastoon. Yksi vertailu: tämänhetkinen tavara
   kattaa omat vastaavat tarpeet, ei tuloja myymättä jäävistä eristä.
   Toinen: varaa tästä tavarasta ensin yhden tavanomaisen jakson
   luovutuksia vastaava osa kaupankäyntiin. Tämä on varovaisuutta
   tavoitetta asetettaessa, ei tavaran piilottamista tai uusien
   tarjousten rajaamista. Älä veloita kuvitteellista hävittämismaksua.
   Vaihtoehtoisesti vertaa pientä korotusta suureen 50 %:n hyppyyn
   täsmälleen samoilla rahoitusehdoilla. Erota muutokset toisistaan.
4. Tarkista tavaramääräinen alitus ja sen pysyvyys, seuraava
   tavoiteleikkaus erityisesti korotusten jälkeen, alimpien
   elintaso, toimeentulon vakaus sekä työnjako, tuotanto, kauppa,
   rahankäyttö, kitka ja hävikki. Pakollinen peruskorin täyttö ei
   yksin ole osoitus toimivasta taloudesta. Älä valitse sääntöä
   siksi, että se tuottaa halutun rahahyödykkeen tai suuren keskiarvon.

### Varallisuusarvion tulokset

[Henkilöpaneelit ja vertailut](experiment_results/price_surplus_panel.json),
[uusinnat ja erikoistuminen](experiment_results/price_surplus.json),
[hyllyt](experiment_results/price_surplus_shelves.json) ja
[neuvottelurajat](experiment_results/price_surplus_borders.json). 2111 ja
2113, 500 kierrosta kummallakin, viisi sääntöä. Samoista siemenistä
retail toisti kummankin edellisen lokin 500/500 kierrosta samoilla
tarjous-, päätös-, julkaistujen hintojen ja mittaritiedoilla; lisäksi
tilat 40, 150, 300, 490 ja 500 tarkistettu. Kussakin haarassa tehtiin
neljä kymmenen kierroksen uusintaa siementä kohti. Yhteensä 310 426 304
kauppaa, ei yhtään negatiivista osapuolen laskettua hyötyä.

Kierrokset 101–500; luvut ovat kahden siemenkohtaisen tuloksen keskiarvoja.
Vaje = yli 1 % omaan määrätavoitteeseen. Peruspuute = jokin tuote alle
99 % sen omasta perustarpeesta. Käytössä toteutuneen ajan koripainot;
ei vielä oikaisua kaupankäynnissä nollattuihin pieniin jäämiin.

| Arvio | Keskiarvo | Mediaani | p10 | Gini | Vaje % | Peruspuute % | Tuotanto milj. | Kitka/tuotos % | Harv. maksukerrat % | Harv. kiertopisteet % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| retail | 17,23 | 11,87 | 4,09 | 0,443 | 4,32 | 1,88 | 598 | 28,35 | 24,26 | 9,09 |
| clamp | 9,50 | 4,46 | 1,25 | 0,563 | 17,61 | 12,74 | 328 | 17,79 | 30,41 | 15,59 |
| passive | 7,32 | 3,78 | 1,05 | 0,549 | 18,84 | 13,78 | 254 | 15,19 | 29,27 | 19,98 |
| bounded | 6,02 | 3,34 | 1,08 | 0,517 | 20,27 | 13,43 | 208 | 12,78 | 30,42 | 21,77 |
| uses | 3,88 | 2,58 | 1,09 | 0,433 | 21,88 | 12,37 | 132 | 8,99 | 32,30 | 30,12 |

Kitka-sarake on vain TCE, ei pilaantumista. Kaikki neljä vertailua
heikkenivät molemmilla siemenillä. Jakson lopun 401–500 p10 oli
vaihtoehdoissa 1,00–1,10 ja vertailussa 4,35. Pieni Gini, pieni kitka
ja suuri harvinaisten osuus voivat näin liittyä *pienempään*
vaihdantaan ja toimeentulon heikkenemiseen. Niitä ei pidä optimoida
irrallaan. Nämä tulokset koskevat kulutustavoitteen asettamista,
eivät aiempaa, hyödyllistä yksityisen hinnoittelun havaintovälin
korjausta. Vanha perusteeton velka jarruttaa tavoitteita; se ei tee
velasta järkevää. Tarvitaan pätevä peruste varovaisuudelle.

**Rajattu ostotarjouksen koe (hold).** Retailin 389 336 havainnossa, joissa
sama välittäjä jatkoi ja hankki enemmän kuin luovutti, alaraja jo yksin
selitti 63 024 ostotarjouksen nousua. Näistä 3 516 ilman myyntiä ja
2 653 ilman myyntiä sekä yli oman tarpeen varastossa. Vain 188 nousuista
oli vähintään 5 %. Kokeile erikseen: jos välittäjä jatkaa samassa roolissa,
hänellä on enemmän kuin oman käytön tarve ja hän sai edellisellä omalla
jaksolla enemmän kuin luovutti (yli vähimmäiserän erotus), älä anna
seuraavan ostotarjouksen nousta. Myyntihinnan käyttöarvo ja marginaali
säilyvät. Pelkkä varasto ei määrää hintaa. Vertailu hold vs. retail
ennen muiden sääntöjen yhdistämistä. Tämä ei ole aiemmin kokeiltu
täydennyskustannuslattia.

## Kulutuksen raja ja tavoitteen rahoitus

Seuraavassa sarjassa 2111 ja 2113 ovat **kehityssiemeniä**. Lähtötilaksi
ei poimita kriisiä eikä huippua. Alusta 500 kierrosta, koko 3000/30/100,
sama satunnaisuus ja samat aiemmin tutkitut hintasäännöt. Seuraavat
erot on määritelty ennen uuden sarjan tulosten tarkastelua:

| Koe | Vertailu | Ainoa ero |
|---|---|---|
| hold | retail | Edellä rajattu välittäjän ostotarjouksen pito |
| residual | retail | Jäljellä oleva kulutustarve ei katoa, vaikka sillä ei voi tehdä enää minimierän kauppaa |
| baseline | residual | Jos aika ei riitä kaikkeen, tuota ensin vain vielä puuttuvat perusosat |
| ready | baseline | Ei oleteta, että toistaiseksi myymätön ylijäämä rahoittaisi seuraavan korotuksen tai muodostaisi velan |
| working | ready | Arvioon varataan ensin yhden tavanomaisen jakson myynti, enintään se mitä hyllyssä on |
| gradual | ready | Suuren korotuksen sijaan tavallinen pieni korotus, sama laskuvaroitus |
| gradual-working | working | Sama pieni korotus, tällä kertaa normaalin myynnin varauksella |

Koe ei pakota toimeentuloa väkisin. Vain vuorossa oleva agentti
käyttää omaa jäljellä olevaa aikaansa. Jos aika ei riitä edes
perusosiin, ne jaetaan samassa suhteessa. Ei siirtoja muilta, uusia
työtunteja eikä koko markkinan pysäytystä. Jäämä muutetaan tuotannoksi
vain, jos siihen on aikaa; muutoin se näkyy tyydyttämättömänä.
Kaupan minimikoko tai tuotteiden tarjonta muille eivät muutu säännön
suorana seurauksena. Tavoitteen varaus on laskennallinen, ei
maksuvälineiden poistamista kaupasta. Muut tavat ajoittaa ja hinnoitella
vajeet ovat tässä ensin ennallaan.

[Materiaalitarkistus](scripts/price_material_audit.py) seuraa jokaisen
agentin ja tuotteen varastoa ennen omaa vuoroa. Suoraan kulutetun ja
tuotetun määrän on täsmättävä alkuvaraston, nettovirtojen, tuotannon,
pilaantumisen ja loppuvaraston kanssa raportoinnin pyöristystarkkuudella.
Lisäerätesti on laskennallinen: voisiko lisäyksikkö (tässä 0,5) lisätä
arvioitua vajekustannusta, jos määrä ylittää ostamisen ja itse tekemisen
rajapinnan? Se ei ole todellinen lahjoitus eikä talousvaikutuksen arvio.

[Liikkuvuus](scripts/price_household_motion.py) vertaa saman kotitalouden
toteutunutta tasoa edeltävien ja seuraavien 3, 10 ja 25 kierroksen
keskiarvona. Ennen-jakso päättyy tavoitemuutosta edeltävään vuoroon,
jälkeen-jakso alkaa muutospäivästä. Jaksojen päällekkäisyys ja valikoituminen
estävät tulkitsemasta ehdollisia osuuksia kausaalisina. Suuri korotus
on yli 30 %, suuri leikkaus yli 20 %. Tavoite ei ole tasoittaa pois
aitoja koko talouden suhdanteita, vaan erottaa ne yhden asukkaan
vuoroittaisesta tason sahaamisesta.

### Mihin tuotteet ja työaika menivät?

Edellisen varallisuuskokeen [materiaalitase](experiment_results/price_surplus_material.json)
ja [henkilökohtaiset aikasarjat](experiment_results/price_surplus_motion.json).
Kaikki kymmenen 500 kierroksen ajoa; materiaalitase on nimenomaan otos
41–50, 151–160, 301–310 ja 491–500 eikä koko aikasarja. Kukin sääntö
240 000 henkilökierrosta. Myös toteutuneet ja hylätyt päätökset sekä
hinnat täsmäsivät tarkistettujen kierrosten alkuperäisiin tunnisteisiin.

| Arvio | Kulutus varastosta | Suoraan kaupoista | Itse tehty nyt | Aika oman vajeen tuotantoon | Aika muuhun tuotantoon | Todelliset peruspuutteet | Niistä peittyi |
|---|---:|---:|---:|---:|---:|---:|---:|
| retail | 97,31 % | 0,57 % | 2,12 % | 18,55 % | 81,39 % | 3 404 | 109 |
| clamp | 89,04 % | 0,73 % | 10,24 % | 66,54 % | 33,46 % | 25 112 | 407 |
| passive | 85,49 % | 1,09 % | 13,43 % | 68,48 % | 31,52 % | 26 953 | 611 |
| bounded | 82,05 % | 1,12 % | 16,83 % | 72,04 % | 27,96 % | 22 811 | 539 |
| uses | 72,34 % | 1,29 % | 26,37 % | 80,51 % | 19,49 % | 21 608 | 554 |

Ensimmäiset kolme luokkaa ovat **määräosuuksia**, kaksi keskimmäistä
työaikaosuuksia koko budjetista. Varasto tarkoittaa ennen oman tavoitteen
toteuttamista käytettävissä ollutta tavaraa: myös aiemmin hankittua,
itse valmistettua ja ennen omaa vuoroa muilta saatua. Taulukosta ei voi
päätellä, että vaihdanta olisi vastannut vain 0,57 prosentista kulutusta.
Tulos on päinvastoin sopusoinnussa sen kanssa, että erikoistunut tuotanto
ja varastokauppa rahoittavat tulevaa kulutusta. Käyttämätöntä aikaa jäi
kaikissa näissä otoksissa alle 0,1 % käytettävissä olleesta ajasta.
Raportin §3.3 mukaista korkean tulon signaalia on siksi nykyisessä
toteutuksessa vaikea päätellä pelkästä **vuoron lopun** vapaasta ajasta.

- 99 888 / 1 200 000 henkilökierroksella ainakin yhdestä tuotteesta
  saatiin alle 99 % alkuperäisestä perustarpeesta. Näistä 97 891:ssä
  tavaroiden kokonaismäärä olisi näyttänyt riittävältä. Kaikissa
  99 888 tapauksessa aika olisi riittänyt puuttuvien perusosien
  tuottamiseen ennen lisäkulutusta. 2 220 jäi näkymättä pienten
  jäännösten vuoksi. Jäännös voi olla suhteellisesti merkittävä
  pienessä hyödykkeessä, vaikka esimerkiksi retailissa yhteisvolyymiä
  yliarvioitiin vain noin 0,00037 %. Ryhmät on tarkoituksella valittu
  erilaisiksi; tämä ei ole arvio puutteiden yleisyydestä yhdessä mallissa.
- Vajeen hinnoittelussa löytyi 172 solua, joissa puolen yksikön lisäys
  nostaisi vajekustannusta. Oletettu hankintatapa vaihtuu kerralla koko
  erälle, vaikka tuottaminen itse on halvempaa. Suurin lisäkustannus
  2 552 aikayksikköä 9 455:n budjetista. Kyse ei ole toteutuneesta
  kaupasta eikä selitys koko makrokehitykselle. Testaa erikseen
  tunnettuun hankintamäärään asti enintään oman työn hinta, loput
  omaan kustannukseen. Tämän on oltava jatkuva ja monotoninen.
- Retailissa 101–500: henkilökohtainen 20 % ylittävä toteutunut
  lasku yhdessä välissä 31,1 %, kahden vierekkäisen 10 kierroksen
  keskiarvojen välillä 15,9 %. Suuria korotuksia 27,4 % rajatuista
  havaintoväleistä (626 663 tapahtumaa); heti seuraavalla vuorolla
  tavoitteen suuri leikkaus 48,0 %. Silti yli 20 %:n kymmenen
  kierroksen toteutunut lasku tällaisen korotuksen kohdalla vain
  6,5 %. Korotettu taso kerrottuna luvuilla 1,5 ja sitten 0,7 on
  1,05-kertainen lähtötasoon nähden. Välitön peruminen ei siis aina
  merkitse alkuperäisen elintason alittamista. Clampissa vastaava
  kymmenen kierroksen lasku yli kaikkien kohtien 27,0 %, muissa
  vaihtoehdoissa 30,5–32,0 %. Vuosia ei ole rinnastettu kierroksiin.

### Kahdeksan kulutus- ja tarjousvaihtoehdon tulokset

[Henkilöpaneelit](experiment_results/price_consumption_panel.json),
[materiaalitase](experiment_results/price_consumption_material.json),
[liikkuvuus](experiment_results/price_consumption_motion.json),
[myynti- ja ostorajat](experiment_results/price_consumption_shelves.json) ja
[tappiorajat](experiment_results/price_consumption_borders.json). 2111 ja 2113,
kummallakin 500 kierrosta jokaisessa haarassa. Retail toisti kummankin
aikaisemman vertailuajon kaikki 500 raporttia, valintatunnisteet ja viisi
tallennettua tilaa. 661 441 811 kauppaa. Yksi pyöristysraja (2111 ready,
206, tapahtuma 29 028 nollasta lukien, 629 ja 543, g2/g11): piste f32
+1,19 × 10⁻⁷, sama vertailu tarkemmin −1,33 × 10⁻⁹. Suurin menetys
6,93 × 10⁻⁹ osapuolen omasta kitkasta alaspäin pyöristämättä.
Ei yhtään muuta havaittua miinusta; laskutasoa ei vaihdettu sen takia.

Kierrokset 101–500. Kahden siemenkohtaisen luvun keskiarvo. Peruspuute:
jokin tuote alle 99 % omasta perustarpeesta. Vaje: yli 1 % omaan
määrätavoitteeseen. Tavoitteesta joustavasti koostettu elintaso ja
alkuperäisten korien määrä eivät ole keskenään sama suure.

| Tunnus | Keskiarvo | Mediaani | p10 | Kiinteä mediaani | Gini | Vaje % | Peruspuute % | Tuotanto milj. | Harv. maksukerrat % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| retail | 17,23 | 11,87 | 4,09 | 1,46 | 0,443 | 4,32 | 1,88 | 598 | 24,26 |
| hold | 16,88 | 11,76 | 4,12 | 1,43 | 0,440 | 4,28 | 1,99 | 585 | 24,35 |
| residual | 16,89 | 11,69 | 4,21 | 1,45 | 0,438 | 4,36 | 1,86 | 589 | 23,89 |
| baseline | 17,21 | 12,00 | 4,09 | 1,43 | 0,442 | 4,46 | 0 | 598 | 24,78 |
| ready | 5,20 | 4,83 | 3,26 | 1,15 | 0,187 | 0 | 0 | 170 | 28,56 |
| working | 4,57 | 4,24 | 2,95 | 1,15 | 0,179 | 0 | 0 | 146 | 23,11 |
| gradual | 5,19 | 4,82 | 3,26 | 1,15 | 0,187 | 0 | 0 | 170 | 27,88 |
| gradual-working | 4,59 | 4,27 | 2,98 | 1,15 | 0,178 | 0 | 0 | 147 | 23,96 |

- **Pito:** 36 kokonaista omaa väliä/siemen otoksessa. Ostoraja nousi
  pidon ehtojen vallitessa 60 421 / 368 868 kertaa retailissa ja
  0 / 365 420 kertaa holdissa. Diagnostiikan raja 0,001 %; holdin
  nousukielto tarkistettiin lisäksi tiukasti. Kun mittausehto on
  väljempi ja sisältää rooliin tulleet ja omiin tarpeisiin tarvittavat
  erät, nousuja edelleen 4 753. Ei yleistetä, ettei tarjous koskaan
  nousisi. Kun tavaraa jäi enintään vähimmäiserä ja luovutuksia oli
  vähintään ostojen verran (vähimmäiserän tarkkuudella ja myyntiä
  oli), ostorajan nousuja alarajan yli 4 382 / 6 844. Tämä on
  läpimenon mittari, ei realisoitunut välityskate. Pito ei muuta
  myyntihinnan vähimmäistä eikä kiellä
  kannattavaa täydennystä. Makrotulos ei yksinään suosi pitoa.
- **Kulutus:** materiaalitarkastuksen 240 000 henkilökierroksella/haara
  retailissa 3 404 todellista peruspuutetta, 109 piilossa. Residualissa
  3 127, ei yhtään piilossa. Baselinessa ei yhtään, vaikka 11 097
  kertaa kaikkien lisätoiveiden valmistamiseen ei ollut aikaa. Koko
  kahden siemenen baseline-paneelin 3 000 000 henkilökierroksesta ei
  löytynyt yhtään vähintään yhden perustarpeen yli prosentin alitusta.
  Vertailussa yli 1 % kokonaisvajeet eivät kadonneet. Kyse ei ole
  puutteen määrittelystä pois, vaan todellisen työn kohdentamisesta.
- **Varovaisuus:** readyssa työtä suoraan oman vajeen valmistamiseen
  kului vain 0,84 %, baselinessa 19,41 %. Toteutuneita kauppoja
  85 995 vs. 70 593/kierros, mutta vaihtovolyymi 118 vs. 527 miljoonaa.
  Siten matala elintaso ei johdu vain harvoista kaupoista tai
  omavaraisuuteen kuluneesta ajasta. Varastomäärä jaettuna tuotannolla
  noin 9,0 vs. 7,1 kierrosta; tämä ei tarkoita jokaisen korin riittävyyttä.
  Harvinaisten osuus arvopainotetuista välityspisteistä 20,3 vs. 3,95 % ja
  kiertopisteosuus 39,3 vs. 8,8 %. Korkeampi osuus ei tarkoita parempaa
  vaihdantaa. Aito maksukäyttö ja arvostus on arvioitava erikseen.
- **Liike:** baseline: yli 20 % henkilökohtainen lasku vierekkäisten
  kymmenen jakson keskiarvoissa 15,9 %, readyssa 0,84 %. Vastaavat
  koko talouden kymmenen jakson keskimääräisen elintason suurimmat
  huippulaskut siemenittäin 16,1 ja 20,5 % vs. 4,5 ja 3,2 %. Tasaisuus
  ostettiin matalammalla tasolla. Ei osoitusta toistuvasta syklistä.
  Pelkällä suuresta korotuksesta luopumisella (ready → gradual)
  oli vähän vaikutusta: rahoitusarvio testasi kummassakin korotuksen
  koosta riippumatta 1,5 × nykyistä koria.

Jatko: [oman työajan ja todellisen seuraavan korin vertailu](PRIVATE_BUDGET_CHECKS.md).
Erota jäljelle jääneen työn tekeminen erikoisalalla varastojen täydentämisestä
perustaidolla. Tarkista erillisen ostotarjouksen pidon ja perusosan
ensisijaisuuden yhteensopivuus, ennen kuin valitaan jatkoreferenssi.
