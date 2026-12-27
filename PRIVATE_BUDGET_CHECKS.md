# Omaan tietoon perustuva ostoskorin rahoitus

[Hintapäätösten ja toteutuneen kulutuksen kokeet](PERSONAL_PRICE_TRIALS.md)
johtivat tähän erilliseen jatkokysymykseen. Tämä ei ole uusi rahan määritelmä
eikä oletus siitä, millä tuotteella pitää maksaa.

## Etukäteen rajattu vertailu

Tämän suunnitelman kirjaushetkellä kahden kehityssiemenen ensimmäinen
kulutussarja on kesken. Lähtökohtana on jo nähty tulos: perusosien
ensisijaisuus ja pienen jäännöksen säilyttäminen korjaavat mitattavan
puutteen. Pelkkä myymättömien ylijäämien jättäminen arvotta näyttää
heikentävän työnjakoa. Aiemman, ajoittain negatiivisen ylijäämäarvon
palauttaminen ei korjaa ongelmaa taloudellisesti mielekkäällä tavalla.

Agentti arvioi seuraavaa tavoitettaan ennen omia kulutuskauppojaan.
Sen käytössä ovat siihen mennessä toteutuneet omat kaupat, varasto,
osaaminen, hinnat ja mallin jo olemassa oleva kulutuskulttuuri.
Muiden tulevia ostoja, hintoja tai toteutuvaa kierrosta ei lueta.
Yhden agentin päätös ei tyhjennä kaikkien varastoja samanaikaisesti.

1. [Saman tilanteen vaihtoehtoiset laskelmat](scripts/price_private_budgets.py):
   oma päätöshetki rekonstruoidaan kierroksen avaustilasta ja ennen omaa
   vuoroa tapahtuneista vaihdoista. Varmistetaan toteutunut tavoite, kaupat,
   hinnat ja raportti ennen vertailua. Laskelmissa ei muuteta kauppoja.
   Eri päätöksen todellisia seurauksia ei saa päätellä näistä osuuksista.
2. Erilliset 500 kierroksen ajot alusta samoilla siemenillä 2111 ja
   2113, 3000/30/100, 100/100 aktiivista, samat varastotarkkuus-,
   osto- ja myyntiraja-, kitka-, läpinäkyvyys- ja hintasäännöt.
   Kaikki alla olevat ehdotukset käyttävät perusosien ensisijaisuutta.
   Yksittäistä eroa tarkastellaan vain suoraan vertailuriviin nähden.
3. Uusilla siemenillä tarkistetaan paras perusteltu ehdotus ja vertailut.
   Siemen on havaintoyksikkö, ei yksittäinen kierros tai henkilö.
   Erilliset käyttäytymis- ja nopeusvertailut. Aina samat ehdot parin
   sisällä eikä muutoksia tuotantokirjastoon.

| Tunnus | Verrattava | Ero |
|---|---|---|
| gradual | ready | Jätä 50 %:n korotukset pois, nosta korkeintaan 5 %. Kustannus lasketaan yhä 1,5 × nykyisestä korista. |
| modest | gradual | Kysy, onko varaa juuri seuraavaan 5 %:n korotukseen, ei 50 %:iin. |
| split | modest | Hinnoittele vain havaittu hankintamäärä enintään oman työn kustannuksella. Yli menevä osa omana työnä. |
| prudent | split | Käytä turvamarginaalin mittana omaa aikabudjettia, ei koko nykyisen korin jälleenhankinta-arvoa. |
| self-funded | prudent | Koko puuttuva osa omana työnä, ei ennakoituja ostoja. |
| steady | prudent | Ennuste yksin riittää vain pieneen laskuun. Suuri leikkaus edelleen, jos edellinen toteuma epäonnistui. |
| turnover | prudent | Luota yhden tavanomaisen jakson omaan myyntiin, mutta vain tästä korista yli jäävän määrän osalta. |

## Mittakaava ja yksiköt

Jos vanha tavoite on L, seuraavaksi ehdotetaan L' = 1,05 L. Tuotteen g
tavoite on perusosa B[g] + (L' − 1) × lisäosan paino E[g]. Tässä oleva
koko perusosa säilyy, vaikka lisäosa olisi halventunut.
Olkoon vaje q = max(0, tavoite − hyllyssä) ja tavanomainen hankinta
u = (1 − d) × oman tuoreen ostomäärän kertymä, d = 0,8. Se ei sisällä
erillistä varastoon kirjautuvaa virtaa toistamiseen. Mukana ovat ennen
omaa vuoroa jo toteutuneet kaupat. Kyseessä on alenevasti painotettu
määräarvio, ei neljän hintajakson liukuva keskiarvo eikä toimittajan lupaus.

Vajeen työaika-arvio ilman myyntituloa on
min(q, u) × min(oma ostoraja, oma työaika/yksikkö)
+ max(0, q − u) × oma työaika/yksikkö. Lisävaraston on oltava
vähintään neutraali. Jos käytetään omaa työtä, ei oleteta toisen
lupaamaa toimitusta. Mahdollinen vaihtoedun oletus koskee vain omalle
agentille aiemmin tutuksi tullutta määrää, ei tiettyä myyjää.

Työaikamittakaavassa korotus edellyttää tavallisesti yli 5 % jäljellä
agentin yhdestä työjaksosta. Suuri ennakoitu puute tarkoittaa yli 30 %
lisätarvetta oman jakson päälle. Muuten käytetään aiempia 5 %:n
pieniä muutoksia, 30 %:n suurta leikkausta ja aikavelan rajoja.
Myyntituloa tutkittaessa kirjataan vain pienempi omasta tavallisesta
myynnistä ja korista yli jäävästä osasta, oman luovutusrajan mukaan.
Tämä on arvio omasta ostovoimasta, ei toteutunut tulo, eikä sitä
lisätä fyysisiin varastoihin tai aikabudjettiin.

## Valintaperuste

- Ei varastoltaan epäjatkuvaa vajehintaa, ei myymättömästä tavarasta
  keksittyä velkaa eikä ilmaista kulutusta. Yksittäisiin kauppoihin ei
  lisätä uusia kannustimia. Perusosan jääminen vajaaksi, vaikka työtä
  riittäisi, on virhe. Alijäämä jo ennen päätöstä voi olla aito.
- Toteutunut mediaani, alin kymmenys, kiinteä kori, yli prosentin
  vajaukset ja niiden kesto, kymmenen jakson elintason suuret muutokset,
  tuotannon jakautuminen omaan ja muuhun työhön. Raportoi myös kauppa,
  erikoistuminen, eriarvoisuus ja suhdanteet. Vähäinen pettymys
  pysyvästi matalalla tavoitetasolla ei ole onnistuminen.
- 101–500 ja 401–500 erikseen. Materiaalitaseen näyte 41–50, 151–160,
  301–310 ja 491–500. Jos kaksi perusteltua vaihtoehtoa ovat lähellä
  toisiaan, suosi yksinkertaisempaa. Ei valintaa rahakäytön perusteella.
  Tasainen tai heilahteleva keskiarvo ei yksin osoita vastaavuutta
  historialliseen raportoituun talouteen.

## Havainto ennen uusien päätössääntöjen ajoa

[Tarkistus](experiment_results/price_private_budgets.json), siemenet
2111 ja 2113, 240 000 henkilökohtaista tilannetta kussakin kolmesta
jo valmistuneesta vertailusta eli 720 000 yhteensä. Kussakin neljä
kymmenen jakson näytettä. Toteutunut valinta, hinta- ja kauppatunnisteet
ja raportti tarkistettiin lähtöajosta. Tämän vaiheen shadow-arviot
pitävät toteutuneet kaupat ja tavoitteeseen liittyvän aseman ennallaan.
Kullakin menetelmällä lasketaan *vain* uusi mahdollinen tavoite.

- **ready:** vanhalla 1,5 × lähtökorilla korotuksia 54,25 %. Vaikka
  rahoitusarvio oli vähintään nolla, tavoitetta leikattaisiin 86 458:ssa
  eli 36,02 %:ssa kaikista päätöksistä. Tämä heijastaa korin käteistä
  suurempaa varmuusvaatimusta. Kun arvioitiin vain toteutettavissa
  olevaa pientä korotusta, yksikään 240 000 esimerkin kori ei ylittänyt
  työbudjettia, ja kaikki olisivat saaneet pienen korotuksen. Tämä ei ole
  ennuste siitä, mitä tapahtuu, kun muutkin kasvattavat kysyntäänsä.
- **baseline:** samaan tilanteeseen sovellettava ready nostaisi 41,94 %,
  seuraavan pienen korin arvio 68,21 %, ostomäärään rajattu arvio
  68,25 % ja turvamarginaalin laskeminen työajasta 90,35 %.
  Viimeisestä tuloksesta ei erota neljän desimaalin tarkkuudella
  oletusta koko vajeen tuottamisesta itse. Suureen koriin sovellettu
  tavallisen myynnin ennakointi nostaisi 90,97 %. Sekä pelkästään
  työaikaa että ennakoitua myyntiä käyttävä arvio voi siksi syödä
  tuotantovaraa liian nopeasti. Aineistossa ei ole seurauksia vielä.
- **gradual:** pieni korotus olisi mennyt läpi 239 998 kertaa
  240 000:sta, jos se myös arvioitaisiin pienenä. Pelkkä toteutuvan
  nousun leikkaaminen ei korjaa testiä, joka tehdään suurelle korille.

### Miksi aiempi varovainen malli jäi matalalle?

[Työajan rekonstruktio](scripts/price_work_allocation.py). Tuotanto
lasketaan *ennen* uuden osaamisen oppimista. Erotetaan suoraan
omaan vajeeseen valmistettu tuotanto, opittavan alan lisätuotanto
ja vasta varastokauppojen jälkeen tehty muu tuotanto (`leisure_production_internal`).
Viimeinen on työtä perustaidolla, ei toimettomuutta. Alkuvarasto on
korjattu aiempien aloittajien kaupoilla, omalla kulutuksella ja omista
kulutuskaupoista maksetulla bruttomäärällä. Lisätuotantoon käytettyä
aikaa ei pidä samaistaa kaikkeen omaan välittömään kulutukseen
käyttämättä jääneeseen aikaan.

| Ajo, kierrokset 491–500 | Vajeeseen | Erikoisalan lisätuotanto | Perustaidon lisätuotanto | Vähintään 90 % ajasta yhden erikoisalan lisätuotantoon | Keskimääräiset yksiköt / koko aikabudjetti |
|---|---:|---:|---:|---:|---:|
| baseline | 23,89 % | 71,16 % | 4,90 % | 22,95 % | 24,51 |
| ready | 0,90 % | 43,29 % | 55,75 % | 0,20 % | 6,00 |
| gradual | 0,85 % | 45,55 % | 53,55 % | 0,23 % | 6,08 |

Kahden siemenkohtaisen tuloksen keskiarvo. Loppuosa on vaihtoihin
tuotannossa ja käyttämättä jäänyttä aikaa. Readyssa noin 91,87 %
perustaidon lisätuotannon **ajasta** liittyi tilanteisiin, joissa
erikoistuttavilla aloilla ei omien täydennysten jälkeen ollut enää
varastotilaa (yli yksikön marginaali). Noin 7,96 %:ssa aikaa tilaa
oli, mutta kannattavuusehto ei täyttynyt ja lopuilla ei ollut tällaista
alaa. Varastotilaa ja kannattavia tarjouksia jäi ennen varastokauppoja
yhtä aikaa jäljelle 0 kertaa, kun olisi tehty yli aikayksikkö
perustaidon lisätuotantoa. Kyseessä on havainto rajoittavasta ehdosta,
ei näyttö, että varastokokojen kasvattaminen olisi oikea ratkaisu.

### Pienen verkoston tarkistus

48 toimijalla, 10 tuotteella ja 18 kaverilla siemenellä 2039
prudent ja self-funded tuottivat ensimmäisen välittäjän vasta
kierroksella 61. Pelkkä 35 kierroksen koe ei silloin testannut
välittäjän hinnoittelua. Siksi uusien sääntöjen
[hintatarkistus](tests/test_personal_prices.py) kattaa kaikki
ensimmäiset 90 vuoroa ja edellyttää edelleen välityshavaintoja.
Samassa lyhyessä kokeilussa 250/30/100 pääsi vastaavaan vaiheeseen
kierroksella 12. Kolme kokoa muuttui yhdessä; tästä ei voi erottaa
väestön tai kaverimäärän omaa vaikutusta.

## Jatkokoe: puskurin mitta ja toteuttamiskelpoinen valinta

Ensimmäiset toteutuneet split- ja prudent-ajot erottuvat selvästi.
Kahdella kehityssiemenellä, kierrokset 101–500: ensin mainitun
mediaani 11,25, p10 4,02, Gini 0,302. Pelkän käytettävissä olevan
työajan mukaan laskettu varmuusvara antoi mediaanin 6,56, p10 1,81,
Ginin 0,591, vaikka keskiarvo nousi 11,78 → 15,22. Muut
aikabudjettihaarat ovat tätä kirjoitettaessa osin kesken.
Tarkistetaan erikseen seuraavat, päätöshetkellä itselle mahdolliset ehdot:

1. **cover suhteessa splitiin:** oma työ kattaa puuttuvan osan. Ei luvata
   uusia ostomahdollisuuksia ennen kuin oma ostovuoro on alkanut.
   Vertailukorin kustannus ja muu luokitus kuten splitissä.
2. **buffer suhteessa coveriin:** suhteuta puskuri nykyisen korin
   mahdolliseen uusimiseen. Käytä oman työn kustannusta, mutta jos
   jotakin ostetaan säännöllisesti edullisemmin, luota edullisempaan
   hintaan vain omalla tavanomaisella määrällä. Ei hypähdystä koko erän
   arvossa, ei perusteetonta tarvetta varata kalliimpaan ostoon kuin itse
   tehden. Tätä hintaa käytetään vain puskurissa, ei tulo-odotuksena.
3. **pause suhteessa bufferiin:** jos seuraavaa korotusta ei pysty
   kattamaan, tarkista voiko nykyistä koria jatkaa. Älä leikkaa vain
   siksi, ettei lisäkulutukseen ole varaa. Aiemman epäonnistumisen ja
   aikavelan suojat pidetään. Korottamatta jääminen ei tarkoita, että
   olisi varaa jatkaa nykyistä, jos nykyinenkin kori ylittää työajan.
4. **staged suhteessa pauseen:** salli aiempi suurin korotus, jos juuri
   sen lisäosan sisältävä kori on katettavissa omasta varastosta ja
   omalla työllä siten, että jäljelle jää myös suuren korotuksen
   edellyttämä puskuri. Ei hyväksyntää pienemmän korin perusteella.

Uutta parametria ei haeta siementen perusteella. Ennakkoehto on, ettei
myyntikelvoton ylijäämä tuota kuvitteellista velkaa tai ostovoimaa, ja
että perusosa turvataan ennen lisäosia käytettävissä olevalla työllä.
Kokeet rajataan ensin kehityssiemeniin. Suosi yksinkertaisuutta ja
henkilön toteutuneita tuloksia, ei suurinta kokonaisvolyymia, Ginin
haluttua arvoa, suhdannelaskujen lukumäärää eikä valitun tuoteryhmän
maksuvälineosuutta. Vertaa pysyvää elintasoa, vaurauden vaihtuvuutta,
kotitalouksien suuria leikkauksia, tuotantoa, erikoistumista ja
heilahtelujen laajuutta. Ryhmien väliset erot eivät yksinään osoita
syy-seuraussuhdetta. Erillinen varmistus uusilla siemenillä ennen
suositusta; mitään kokeista ei kytketä vanhojen ajojen oletukseksi.

### Viides, varastolla katettava turvamarginaali

**stocked suhteessa pauseen:** jos suuri kori maksaa kokonaan
valmistettaessa vähintään kaksikymmentä työjaksoa, 5 % koko korin
hinnasta voi ylittää koko jakson työvoiman. Pelkkä työajan varaaminen
voi näin estää korotuksen täysin riippumatta siitä, paljonko tavaraa
on jo hankittu. Kokeillaan erikseen: onko minulla omat varastoni ja
oma työaikani huomioiden varaa seuraavaan koriin **ja lisäksi**
viiteen prosenttiin nykyisestä korista? Ei erillistä oletettua tuloa.
Varaa ei käytetä toteutuvaan kulutukseen eikä sidota pois kaupoista.
Jos lisävaraan ei ole mahdollisuutta mutta nykyiseen koriin on,
jatka nykyisellään. Ei 50 %:n korotuksia. Mahdollinen liian voimakas
paine kasvaa ja ajautua seuraavan jakson alijäämään on tutkittava.
Tämä vaihtoehto lisättiin ennen tämän koesarjan käynnistystä, kun
prudent- ja self-funded-lokit osoittautuivat samoiksi kummallakin
siemenellä ajoaikaa lukuun ottamatta.

## Kehityskokeiden tulokset: seuraavan korin hinta

[20 ajon paneeli](experiment_results/price_proposal_panel.json),
[parit](experiment_results/price_proposal_pairs.json),
[henkilöiden liikkeet](experiment_results/price_proposal_motion.json),
[laajuus ja tuloryhmät](experiment_results/price_proposal_breadth.json),
[aineellinen kirjanpito](experiment_results/price_proposal_material.json),
[hintapäätökset](experiment_results/price_proposal_shelves.json) ja
[neuvottelurajat](experiment_results/price_proposal_borders.json).
Siemenet 2111 ja 2113, 3000/30/100, 500 kierrosta. 761 209 930
toteutunutta vaihtoa yhteensä, ei negatiivista arvioitua omaa katetta
kummallakaan osapuolella. Luku sisältää toistuvat verrokit eikä ole
riippumattomien havaintojen määrä. 800 kokonaista tarkistuskierrosta per
diagnostiikka. Kaikki raportit ja päätöstunnisteet tarkistettiin niissä.
[Varhaisemman kulutuskokeen samanlainen erittely](experiment_results/price_consumption_breadth.json).

### Vipu on varmuusvarassa

101–500. Henkilön elintaso = toteutunut joustavan korin määrä
jaettuna alkuperäisen peruskorin yhteismäärällä. Ei hyötyfunktio.
Kahden siemenkohtaisen tunnusluvun keskiarvo. Vajaus >1 % omasta
tavoitteesta, syvyys vain silloin kun vajaus ylittää rajan.
Pitkä pudotus = vierekkäisten kymmenen kierroksen henkilökohtaisten
keskiarvojen yli 20 %:n pudotus. Ajankohdat limittyvät.

| Ehto | Keskiarvo | Mediaani | p10 | Gini | Kiinteä mediaani | Vajaus % | Syvyys % | Pitkä pudotus % | Tuotanto milj. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| retail | 17,23 | 11,87 | 4,09 | 0,443 | 1,46 | 4,32 | 10,2 | 15,9 | 598 |
| baseline | 17,21 | 12,00 | 4,09 | 0,442 | 1,43 | 4,46 | 10,5 | 15,9 | 598 |
| baseline-hold | 17,20 | 11,97 | 4,17 | 0,440 | 1,54 | 4,33 | 9,9 | 16,2 | 599 |
| gradual | 5,19 | 4,82 | 3,26 | 0,187 | 1,15 | 0 | – | 0,8 | 170 |
| modest | 11,77 | 11,32 | 3,97 | 0,303 | 1,62 | 1,73 | 28,2 | 12,2 | 411 |
| split | 11,78 | 11,25 | 4,02 | 0,302 | 1,64 | 1,72 | 28,6 | 12,4 | 411 |
| prudent | 15,22 | 6,56 | 1,81 | 0,591 | 1,23 | 4,63 | 21,3 | 23,2 | 523 |
| self-funded | 15,22 | 6,56 | 1,81 | 0,591 | 1,23 | 4,63 | 21,3 | 23,2 | 523 |
| steady | 15,59 | 6,80 | 1,58 | 0,596 | 1,28 | 7,38 | 32,5 | 22,4 | 542 |
| turnover | 14,63 | 6,65 | 1,56 | 0,593 | 1,27 | 9,39 | 27,1 | 23,0 | 517 |

- 5 %:n korotukseen sovellettu 50 %:n testi oli tosiasiallinen jarru.
  Kun testi koskee oikeaa koria (gradual → modest), mediaani
  yli kaksinkertaistuu. Modestin puuttuvan osuuden koko hinta voi
  kuitenkin kasvaa saadusta ilmaisesta pienestä lisäerästä: 1 215
  tapausta 2 762 054 vajekohdasta. Tämä on valuaation vaihdos,
  ei toteutunut lahja eikä toteutunut tappio. Splitissä 0 / 2 779 133.
- Prudent ja self-funded tuottivat samat kaikki kierrosraportit, yritys-,
  kauppa- ja hintatunnisteet sekä henkilökohtaiset tulokset molemmilla
  siemenillä. Ajoajat eivät tietenkään ole samoja. Ennakoitu myyntitulo
  turnoverissa sen sijaan lisäsi vajauksia molemmilla siemenillä.
  Steady siirsi osan leikkauksista vasta toteutuneen ongelman jälkeisiksi.
  Sen keskimääräinen vajausjakso oli 3,54 kierrosta, prudentissa 2,70.
- Baselinessa yli 20 %:n muutosehdon täyttäviä elintason laskuja
  yksittäiseltä kierrokselta seuraavalle 31,11 %, splitissä 1,27 %.
  Splitin suuret tavoiteleikkaukset ovat kuitenkin harvinaisen vakavia:
  64,2 %:ssa tavoite jäi vielä vajaaksi, 98,9 %:ssa vierekkäinen
  10 kierroksen henkilökohtainen keskiarvo laski yli 20 %.
  Lyhyt lasku, vaikea lama ja toteutumaton odotus ovat eri asioita.

### Keskiarvo, pysyvyys ja laskuvaiheet

Kun henkilöt luokitellaan päivittäin uudestaan, ylimmän kymmenyksen
osuus kulutuskertoimien summasta oli baseline-haarassa 33,1 %,
splitissä 18,4 % ja prudentissa 44,6 %. Kun kukin luokitellaan
**koko 400 kierroksen oman keskiarvonsa** perusteella, osuudet ovat
28,1 %, 16,6 % ja 35,7 %. Näiden pitkien henkilökohtaisten
keskiarvojen mediaanit olivat 12,92, 11,35 ja 9,78; p10 7,41, 5,87
ja 4,74. Eriarvoisuus ei siis ole vain liikkuvien asemien näennäinen
seuraus, mutta siitä osa katoaa pidemmässä tarkastelussa. Samana
pysynyt kymmenys kierroksilta 101–200 kierroksiin 401–500 koskee
vastaavasti noin 15 %, 16 % ja 14 % toimijoista. Ei rajasidoksia.
Huomaa, ettei asemaltaan sama kymmenys eri malleissa tarkoita samoja
yksilöitä. Harvinaisten tuotteiden osuus kulutusmaksuista oli 24,78 %,
18,23 % ja 19,43 %; omaan luovutusrajaan arvostettuna 17,40 %,
12,97 % ja 12,97 %. Pienempi osuus ei osoita markkinahäiriötä.

Kymmenen kierroksen erillisissä jaksoissa splitin suurin lasku oli
kummallakin siemenellä noin 11,1 % (121–130 → 141–150). Ensimmäisellä
tuotanto laski 21,8 % ja vaihdon volyymi 21,3 %, toisella 14,6 % ja
15,2 %. Samoista ihmisistä 54,0 % ja 55,2 % menetti vähintään viisi
prosenttia elintasostaan. Pohjalta palattiin edeltäneeseen
keskielintasoon jaksoilla 201–210 ja 161–170. Alimman kymmenyksen
raja jopa *nousi* näissä kahdessa pudotuksessa. Kun vaaditaan vähintään
5 %:n keskimääräinen pudotus, vähintään puolet henkilöistä vähintään
5 %:n laskussa, tuotannon ja kaupan samansuuntainen pudotus sekä
keskielintason palautuminen, havaittiin 2 ja 4 jaksoa. Baselinella 1 ja 0,
baseline-holdilla 0 ja 0, prudentilla 3 ja 2. Keskielintason nousu vanhalle
tasolle ei takaa henkilö- tai tuotantotason palautumista.

Menetelmä ei laske sisäkkäisiä matalasuhdanteita uudestaan.
Viiden, kymmenen ja kahdenkymmenen jakson eri aloituksilla suurimman
pudotuksen haarukka oli splitissä 8,0–14,7 % ja 5,4–12,6 %.
Kokeen arvo on samanaikaisten ilmiöiden todentamisessa, ei luotettavan
periodin tai taloushistorian vastaavuuden todistamisessa.

### Miksi ostohistoria ei tässä muuttanut päätöksiä?

[Työnjako ja budjetit samoista lähtötilanteista](experiment_results/price_proposal_work.json).
Prudentin ja self-funded-säännön 240 000 tilanneparissa oli
87 826 sellaista tuotesijaintia, joissa yksityinen ostoraja alitti
itse tekemisen kustannuksen ja omaa ostohistoriaa oli. Vain 330
osui ehdotetun korin puutteeseen (3 067 110 puuttuvaa tuotesijaintia).
Aikaa säästyi laskennallisesti hieman mutta yksikään
korotuspäätös ei muuttunut. Sama koski muita kuutta tarkistettua
vertailupolkua tässä yhden päätöksen laskelmassa. Vertailu koskee
vajeen arvostusta, ei kaupan hintaa, tosiasiassa ostettavissa
olevaa määrää tai sitä, onko kumppaneista hyötyä.

Käyttöarvolattian osuus on tässä 1,0. Jos tuotetta ei ole liikaa,
oma ostoraja ei normaalisti alita oman tuotannon yksikkökustannusta.
Alihintainen mahdollisuus havaitaan siis lähinnä jo hyvin täytetyllä
hyllyllä. Poikkeuksia on mm. varaston muuttuessa ennen uutta hinnoittelua.
Kun hylly on täynnä, laskennallinen 5 % koko korin uusimiskustannuksesta
voi silti jo yksin estää korotuksen. Splitissä näin olisi käynyt
8 / 240 000 tilanteessa, joissa *kaikki* tavarat olisivat riittäneet
uuteen koriin. Baseline-holdin päätöstiloissa sama varjotesti osui
3 882 / 240 000 tilanteeseen. Tämä ei ole toteutunut leikkaus
eikä sellaisenaan osoita, miksi polkujen erikoistuminen erosi.

Ryhmitelty havainto kierroksilla 491–500, ryhmät jäädytetty
kierroksilta 471–490: baseline-holdin aiemman ylimmän kymmenyksen
elintaso oli keskimäärin 81,34, keskimmäisen 80 prosentin 16,82
ja alimman kymmenyksen 5,15. Splitissä vastaavasti 21,39, 12,99 ja
4,56. Ylin kymmenys käytti kummassakin noin 91–92 % ajastaan
erikoisalojen lisätuotantoon. Sen keskimääräinen paras
tuotantokerroin oli kuitenkin 170,6 vs. 62,5. Keskiarvojen ero ei siis
selity vain sillä, tekevätkö tehokkaimmat töitä erikoisalallaan:
olennaista on myös, miten tehokkaiksi he olivat eri poluilla oppineet.
Prudentissa ylin kymmenys ylsi tasoon 90,16, keskiosa tasoon 13,01 ja
alin tasoon 2,96. Keskiosa käytti 51,2 % työajastaan oman vajeen
paikkaamiseen, splitissä 29,1 %, baseline-holdissa 19,9 %.
Ennakoitaessa myyntituloja turnoverissa ylimmän kymmenyksen
tavoitevajauksia oli 30,4 % henkilöjaksoista. Ryhmien vaihtuessa
ei pidä päätellä, että sama henkilö olisi hyötynyt sääntöjen vaihdosta.

## Puskuri ja ennallaan jatkaminen 23.12.2026

Siemenet 2111 ja 2113, 3 000/30/100, 8 eri sääntöä, 500 kierrosta.
[Kokeiden määritelmät](scripts/run_price_trials.py), [vertailu](experiment_results/price_buffer_pairs.json),
[ryhmittely ja budjetit](experiment_results/price_buffer_work.json),
[jakauma ja laskut](experiment_results/price_buffer_breadth.json),
[vuoropaikka](experiment_results/price_buffer_positions.json).
Ei 16 riippumatonta satunnaisotosta. Alla on siemenkohtaisten
jaksojen 101–500 tulosten keskiarvo. Luvut ovat henkilöiden elintasoa,
eivät yhteisillä hinnoilla mitattuja tuloja.

| Sääntö | Keskiarvo | Mediaani | p10 | Gini | Kiinteä mediaani | Vaje yli 1 % | Kitka / tuotanto |
|---|---:|---:|---:|---:|---:|---:|---:|
| retail | 17,23 | 11,87 | 4,09 | 0,443 | 1,46 | 4,32 % | 28,35 % |
| baseline | 17,21 | 12,00 | 4,09 | 0,442 | 1,43 | 4,46 % | 29,06 % |
| split | 11,78 | 11,25 | 4,02 | 0,302 | 1,64 | 1,72 % | 23,42 % |
| cover | 11,80 | 11,32 | 4,00 | 0,302 | 1,65 | 1,74 % | 23,46 % |
| buffer | 11,85 | 11,48 | 3,92 | 0,305 | 1,60 | 1,79 % | 23,62 % |
| pause | 12,07 | 9,99 | 2,02 | 0,400 | 1,49 | 3,89 % | 24,10 % |
| staged | 10,21 | 8,05 | 1,64 | 0,448 | 1,38 | 3,23 % | 21,20 % |
| stocked | 16,83 | 6,42 | 1,33 | 0,631 | 1,24 | 7,02 % | 28,50 % |

Bufferissa varovaisuus suhteutetaan korin jälleenhankintaan,
pausessa nykyistä rahoitettavissa olevaa tasoa ei tarvitse laskea
ilman epäonnistumista, staged sallii tarkistetun suuremman harppauksen,
stockedissa olemassa oleva tavara voi kattaa myös varmuusmarginaalin.
Vertaa buffer → pause sekä pause → staged tai pause → stocked;
buffer ja stocked eivät eroa vain yhdessä kohdassa. Nämä ovat
tutkimuspolkuja, eivät uusi oletus.

- 573 368 302 kaupasta ei löytynyt jälkilaskennassa kummallekaan
  osapuolelle negatiivista yksityistä ylijäämää. Tämä ei takaa
  odotettua jälleenmyyntiarvoa. Neljässä 10 kierroksen ikkunassa
  (41–50, 151–160, 301–310, 491–500) 640 kierroksen uusinnat
  täsmäsivät. Yksikään perustarpeen suojanneista vaihtoehdoista
  ei näyttänyt vanhaa alle 99 %:n perustarvevajetta.
- Samoissa ikkunoissa kaikki 161 268 / 116 299 / 171 332 bufferin,
  pausen ja stockedin korotusta olivat jo hyllyllä ja omalla työllä
  katettavissa ennen tuon vuoron ostoja. Edellisen vuoron
  epäonnistumista seuranneen **leikkauksen** jälkeenkin tavoitevaje
  ylitti yhden prosentin 57,84 / 54,29 / 62,84 prosentissa
  näistä tapauksista. Yli 20 % vajetta oli 39,73 / 33,60 / 46,53 %.
  Erota hetkellinen rahoitettavuus ja tulevien uusintojen kestävyys.
- Stockedissa yhden kierroksen ylin kymmenesosa sai keskimäärin
  48,2 % kulutuksesta, mutta koko jakson mukaan järjestettynä 35,9 %.
  Bufferissa 18,4 % ja 16,6 %. Kierrosten 101–200 ylimmästä
  kymmenyksestä oli 401–500 edelleen ylhäällä vastaavasti noin
  19 % ja 28 %. Vakaampi järjestys ei siis välttämättä vastaa
  leveämpää jakaumaa. Kierroksilla 491–500 aiemman 20 kierroksen
  ylin kymmenesosa ylsi stockedissa keskimäärin noin 133:een ja
  bufferissa 21,5:een; paras opittu taito keskimäärin 308 vs. 66.
  Molempien ääripäiden mekanismit on selvitettävä.
- Suurin 10 kierroksen ryhmien elintason huippu–pohja-lasku oli
  bufferissa 6,4 % ja 9,8 %, stockedissa 20,1 % ja 20,5 %.
  Ainakin 5 %:n laskuja, joissa vähintään puolet samoista ihmisistä
  menetti vähintään 5 %, sekä tuotanto että vaihdanta laskivat
  ja elintaso palasi lähtöhuippuun, oli bufferissa 1 ja 3,
  stockedissa 1 ja 2. Tämä ei yksin osoita säännöllistä sykliä.
- Vuorojärjestyksen viimeisessä viidenneksessä oli kaikissa näissä
  ajoissa 500. kierroksella noin 4–6 vastavuoroista tuttavuutta
  vähemmän kuin ensimmäisessä. Lahjakkuusvakioitu log-elintasoero
  oli viimeiselle ryhmälle negatiivinen. Tarkista järjestys peilaamalla,
  ennen kuin tulkitset eron verkostoeduksi.

Jatkovarmennus on erotettu kehityksestä: uudet siemenet 2129/2131,
myös muuttumattomalle välittäjälle kasvavan ylijäämävaraston aikana
ostorajan noston kieltävä hold (ei kategorinen nostokielto).
[Verkosto ja jakauma](NETWORK_AND_DISTRIBUTION.md) sekä
[keräily ja jakelu](DISTRIBUTION_CHAINS.md) tutkitaan ilman
sääntöjen viritystä lopputuloksen perusteella.

## Riippumaton varmennus 2129 ja 2131

14 uutta 500 kierroksen ajoa; 515 794 238 hyväksyttyä vaihtoa.
Molempien sisäisillä hinnoilla laskettuna negatiivisia vaihtotuloksia
0. Tuotteiden perustarpeiden suojaus poisti jälleen retailissa
havaitun yksittäisen tuotteen alle 99 %:n kattavuuden (1,88 %
henkilöjaksoista). Tämä ei tarkoita, että jokainen kykenisi jatkamaan
odottamallaan elintasolla. [Päätösten uusinta](experiment_results/price_validation.json),
[parit](experiment_results/price_validation_pairs.json),
[henkilöbudjetit](experiment_results/price_validation_work.json),
[laskut ja palautumiset](experiment_results/price_validation_breadth.json),
[vuoropaikat](experiment_results/price_validation_positions.json).

| Asetus | Keskiarvo | Mediaani | p10 | Gini | Kiinteä mediaani | Vaje yli 1 % | Kitka / tuotanto | g0–7 maksuista |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| retail | 16,72 | 11,83 | 4,16 | 0,435 | 1,47 | 4,46 % | 28,50 % | 24,50 % |
| baseline | 16,93 | 11,86 | 4,12 | 0,438 | 1,46 | 4,31 % | 28,60 % | 24,42 % |
| baseline-hold | 17,40 | 12,12 | 4,18 | 0,440 | 1,45 | 4,40 % | 28,58 % | 25,15 % |
| buffer | 11,83 | 11,33 | 4,02 | 0,303 | 1,64 | 1,76 % | 23,32 % | 18,06 % |
| buffer-hold | 11,78 | 11,35 | 3,89 | 0,307 | 1,58 | 1,76 % | 23,51 % | 18,35 % |
| pause-hold | 12,06 | 9,84 | 1,99 | 0,401 | 1,47 | 3,94 % | 24,20 % | 16,11 % |
| stocked-hold | 16,99 | 6,45 | 1,30 | 0,633 | 1,24 | 7,06 % | 28,36 % | 20,36 % |

Kierrokset 101–500. Viimeinen sarake tarkoittaa niiden suorien
kulutuskauppojen osuutta, joissa vastikkeena oli g0–g7. Ei
prosenttiosuutta kaikesta vaihdosta, varastosta tai rahasta. Vastaava
määrä luovuttajan yksityisellä hinnalla oli baseline-holdissa 17,48 %,
buffer-holdissa 12,88 % ja stocked-holdissa 17,03 %.

Puskuri ei ole automaattisesti realistisempi siksi, että epäonnistumisia
on vähän. 240 000 näytteen neljässä ikkunassa buffer-holdin kaikki
165 139 ja stocked-holdin kaikki 167 011 tavoitekorotusta olivat jo
ennakolta omalla tuotannolla ja varastolla rahoitettavissa. Silti
epäonnistumisen jälkeistä leikkausta seurasi uusi yli 1 % vajaus
54,7 % ja 63,6 % näistä tilanteista. Baseline-holdissa 8,51 %
123 288 korotuksesta tarvitsi muiden apua; 4,04 %:ssa kaikista
korotuksista tavoite jäi vähintään prosentin vajaaksi, mutta yli
20 % vajetta oli vain noin 0,01 %:ssa. Tavoitteen asettaminen
ostojen onnistumisen varaan ei sinänsä ole virhe. Pysyvyys,
toteutuneen hinnan ennustettavuus ja käytettävissä oleva
vaihtokelpoinen puskuri ovat eri asioita.

Suurimmat elintason huippu–pohja-laskut 10 kierroksen jaksoissa
olivat baseline-holdissa 7,0 ja 11,8 %, buffer-holdissa 11,2 ja
10,1 %, stocked-holdissa 18,2 ja 23,7 %. Laajan vähintään 5 %:n
laskun, tuotannon ja kaupan samansuuntaisen laskun ja toipumisen
yhdistelmiä vastaavasti 0+0, 3+2 ja 0+3. Eri siementen tulos ei siis
ole sama pelkästään siksi, että keskimääräinen elintaso on lähellä.
Tarkista useampi sykli. Puskurihaarat ovat tarkoituksellinen
stressivertailu, eivät väite optimaalisesta varastosta tai Gini-luvusta.

## Aikapuskuri ja itsestään syntyvä tavoiteraja

Tutkiva jatkokysymys (ensimmäisen A-ajon 401–500 havainnon jälkeen):
onko poikkeuksellisen pieni tavoitehajonta osa budjettisäännön omaa
mittakaavaa eikä pelkästään vaurauden jakautumista? Kierroksilla
451–500 tarkistetaan molemmilla siemenillä, säännöillä ja valikoimilla
kaikkien henkilöiden oma päätöshetki jo havaittuine kauppoineen.
Verrataan saman henkilön saman päätöksen vaihtoehtoja, **ei** vaihdeta
yhtään toteutunutta päätöstä.

- T on kierroksen aika. R on nykykorin uudelleenhankinnan hinta.
  Ostohinta huomioidaan vain omia havaintoja vastaavassa määrässä
  ja vain, jos halvempi kuin oma valmistus. Uuteen tavoitteeseen
  varastosta puuttuvan osuuden teko maksaa H omaa aikaa. A vaatii
  (R + T − H) / R > 1,05. Kun R ≥ 20T, korotus ei onnistu edes
  H = 0. Tämä **ei** tarkoita suoraa rajaa elintasokertoimessa.
- Mittaa erikseen tapaukset, joissa varasto jo riittäisi koko
  ehdotukseen, raskas leikkaus johtuu edellisen kierroksen vajeesta,
  tai R itsessään estäisi noston. Näytä myös korotusta koskeva ehto
  suhteessa T:hen R:n sijasta. P on A, jossa nykyinen saavutettava
  taso voidaan pitää. V säilyttää saman mahdollisuuden mutta varaa
  puskurin tavaroina. Erottele siis lasku → pito ja pito → nosto.
- Tarkista tunnistettavuus Rustin toteutuneista valinnoista ja
  todellisesta käsittelyjärjestyksestä. Tämä tarkistus koettelee
  yksittäisen toimijan logiikkaa; se ei ennusta eri sääntöisen
  talouden tasapainoa eikä valitse tavoiteltua Giniä.

### Tarkistus: 10 000 henkilöä, 100 tuttavaa, 451–500

Kahdeksassa 50 kierroksen jaksossa oli yhteensä 4 000 000 omaa
päätöstä ja 212 735 672 toteutunutta vaihtoa. Päätöstä edeltävään
varastoon ja ostomuistiin on sisällytetty jo toteutuneet muiden
aloittamat kaupat, ei saman kierroksen myöhempiä kauppoja.
[Rinnakkainen kertalaskelma](scripts/price_assortment_budgets.py)
tuotti toteutuneet tavoitteet täsmälleen. Yhtään korotusta ei
tehty ilman että ehdotus oli sillä hetkellä rahoitettavissa
varastolla ja omalla työllä. Tämä ei takaa toteutusta: päätöksen
jälkeen voi joutua luovuttamaan tavaraa.

Alla samat **toteutuneet A-tilat**; kaksi arvoa ovat 2129 / 2131.
Prosentit henkilövuoroista. Korotuksen kattaminen ei vaadi
yhtään vielä toteutumatonta kauppaa.

| Mittari | 30 lajia | 100 lajia |
|---|---:|---:|
| R/T keskimäärin | 11,25 / 11,35 | 17,65 / 17,91 |
| H/T keskimäärin | 0,43 / 0,42 | 0,14 / 0,13 |
| Kattaisi ehdotuksen pelkästä varastosta | 3,21 / 3,45 % | 9,95 / 9,63 % |
| Kattaisi ehdotuksen varastosta ja valmistamalla | 97,03 / 97,18 % | 99,989 / 99,996 % |
| A nostaa | 56,38 / 55,68 % | 51,78 / 51,66 % |
| R estää noston jopa H = 0, vaikka ehdotus olisi katettavissa eikä aiempaa vajetta tai velkapalautusta ole | 0,33 / 0,36 % | 4,18 / 5,38 % |
| A laskee, P pitäisi tason | 41,64 / 42,39 % | 48,21 / 48,34 % |
| P pitäisi, V nostaisi | 28,15 / 28,98 % | 44,11 / 46,27 % |
| Korotus lisää, jos 5 %:n ajanvaraus olisi T:stä eikä R:stä | 39,78 / 40,63 %-yks. | 48,20 / 48,34 %-yks. |

R:n vaikutus korostuu ylhäällä. Sadalla tuotteella päivän
lähtötavoitteen ylimmälle kymmenykselle 5 %:n korotus oli
katettavissa joka kerta, mutta A nosti vain 17,03 / 15,17 %:ssa.
34,11 / 39,27 %:ssa R yksin riitti estämään korotuksen. Koko
väestössä tämä sitova raja tuli vastaan 4 809 / 5 301 henkilöllä
ainakin kerran, ei kenelläkään puolessa tai useammassa vuorossa.
Sama ilmiö ei siis koskenut pysyvästi aina samoja ihmisiä. Pelkkä
5 %:n porras ei selitä eroa: A mittaa turvamarginaalin koko
nykykorin laskennallisesta hinnasta, vaikka iso osa siitä on jo
maksettu.

**V:n omissa tiloissa** sadalla lajilla ehdotukseen riitti nykyinen
varasto ja oma aika enää 70,78 / 70,69 %:ssa, nykytasoon
90,73 / 90,98 %:ssa. V nosti 48,99 / 49,51 %:ssa. Vastaava
kertaluonteinen A-korotus V:n tiloissa olisi ollut 12,91 / 13,92 %.
V:n tiloissa lähtötavoitteen ylimmän kymmenyksen seuraava porras
oli katettavissa enää 47,32 / 46,81 %:ssa. Erot varastoissa ja
tavoitteissa ovat osa sääntöjen seuraamuksia.

**Tulkinta.** Maksukyky tänään ei ole lupaus tuloista huomenna.
A varoo korvaamasta kallista koria tuntemattomalla tulevalla
kaupalla. V sallii tavaran toimia puskurina, mutta tavaraa voi
kulua loppuun. Ensimmäinen voi mekaanisesti tasata tavoitteita,
jälkimmäinen suurentaa niiden eroja. Tavoitteiden, toteutuneen
kulutuksen ja nettotulon hajontoja ei pidä samastaa. Taulukon
varjovalinnat eivät ole ennuste eri sääntöisen talouden kehityksestä.

### Erotuskoe ennen uuden säännön harkintaa

Ennalta määrätty lisävertailu A- ja V-havaintojen jälkeen: aja
sama nykyinen P (`pause-hold`) alusta siemenillä 2129 ja 2131,
10 000 / 100 / 100, kierrokset 1–500. Vain
`experimental_surplus_rule` saa muuttua. A → P mittaa nykyisen
katettavan tavoitteen pitämisen vaikutusta, P → V mittaa
varmuusvaran luonnetta pitomahdollisuuden vallitessa. Sama hinnan,
ostojen, tuotannon ja kaupanteon toteutus. Tarkista ensin aloitus
ja jatko tallenteesta. Ensisijainen ikkuna 401–500, lisäksi
101–500 ja 201–250; tarkista jokaisen henkilön päätös 451–500.
Raportoi elintaso, kiinteä kori, tavoitevaje ja -muutokset,
jakauma ja sen pysyvyys, harvinaisten osuus kulutusmaksuista sekä
suhdanteet. Tarkista erikseen tuotannon ja toimitusten keskittyminen,
jos makrotulos liikkuu selvästi. Kaksi siementä ovat toistokoe,
eivät riitä käytäntöjen lopulliseen valintaan. Ei viritystä Ginin
tai tietyn hyödykkeen rahallistumisen suuntaan.

### Tavoitetason kasauma: tarkistus ennen toista siementä

P, 10 000 / 100 / 100, siemen 2129: kierroksen 300 tallenteessa
4 182 henkilöä samalla tavoitetasolla 22,704603. Se on tarkalleen
64 peräkkäistä 5 prosentin korotusta ykkösestä mallin f32-laskennalla;
se ei tarkoita 64 peräkkäistä **kierrosta**. Kierroksella 375 samaan
tavoitekorin kokoon osui 3 882 henkilöä. Ei päätelmää ryhmän
jatkuvuudesta näiden kahden luvun perusteella.

Selvitä 451–500:n päätöshetkistä: onko kasauma hetkellinen, ja
onko kyse askelkoosta vai aikapuskurin määritelmästä? Sama
tarkka vanha tavoite, toteutuneet saamiset ja menot ennen omaa
vuoroa, oma hankintakustannus ja tuotantokyky kuin vertailuissa
edellä. Käy läpi kaikki yhdeksän yhdistelmää: ehdotettu korotus
1, 2,5 tai 5 % ja varaus 1, 2,5 tai 5 % nykykorin
uudelleenhankintakustannuksesta. Älä oleta tulevia kauppoja.
Vain vertailu saman hetken P-tyyppisiin päätöksiin. Korotus
ei ole lupaus siitä, että sama varasto riittäisi huomenna.

Kokeen valinta perustuu havaintoon ensimmäisessä siemenessä,
ei tilastolliseen merkitsevyystestiin. Pidä vertailut A ja V,
kaikki henkilöt, taso 64 ja molemmat viereiset tasot, paikoillaan
koko tarkistusajan pysyneet sekä yksittäisen vuoron pito. Tarkasta
jokaisen toteutuneen säännön valinta erikseen ja varmista, että
5/5:n korotuspäätökset toistavat A:n ja P:n samasta tilanteesta.
Tee tämä samassa uusinnassa kuin jakelun todellisten myyntipäivien
jäljitys. V:n kriteeri ei ole yksikään näistä yhdeksästä
yhdistelmästä: se varautuu tavaroilla, ei korin rahallisella
vastineella. Ei muutoksia talouden toimintaan.

### Pito ja varaus erotettuina, 25.12.2026

**Sama elintasotavoite ei osoita samaa tuottavuutta.** Kun nykyisen
katettavan tavoitteen sai pitää (P), kummankin ajon elintason mediaani
asettui täsmälleen tasolle 22,7046. Nykyisen korin laskennallinen
uudelleenhankintakustannus esti lisänoston silloinkin, kun seuraava
taso olisi ollut jo saavutettavissa. Kun myös turvamarginaalin sai
osoittaa tavaroina (V), hyvinvointi eriytyi jyrkästi. Kumpaakaan
jakaumaa ei pidetä oikeana pelkästään muotonsa perusteella.

10 000 henkilöä, 100 lajia, kaikki 100 tuttavapaikkaa käytössä,
kierrokset 1–500. Lukupari = 2129 / 2131. A = aikavaraus ja
pakollinen muutos, P = sama korotusehto mutta lupa pitää saavutettava taso,
V = pito ja tavaravaraus. Sama aloitus kunkin siemenen sisällä.
Ensimmäiset poikkeamat A → P ja P → V yrityksissä, toteutuneissa
kaupoissa, julkaistuissa päätöksissä ja tilastoissa kierroksella 6.
Tämä on kolmen toteutuneen järjestelmän vertailu. Neljäs yhdistelmä
(tavaravaraus ilman pitoa) puuttuu; ei riippumattomien päävaikutusten
tai näiden yhteisvaikutuksen estimaattia.

**Kierrokset 401–500.** Ensin jokaisen kierroksen poikkileikkaus,
sitten kierrosten keskiarvo. Tavoitevaje: osuus henkilövuoroista,
joina toteutunut taso alitti tavoitteen yli 1 % tai yli 20 %.
TCE ja pilaantuminen suhteessa tuotannon aika-arvon summaan,
eivät osina kiinteästä vuorobudjetista.

| Tunnusluku | A | P | V |
|---|---:|---:|---:|
| Elintason keskiarvo | 20,00 / 20,13 | 22,90 / 22,97 | 47,17 / 49,80 |
| Mediaani | 20,14 / 20,24 | 22,70 / 22,70 | 25,18 / 27,41 |
| 10. prosenttipiste | 17,77 / 17,96 | 22,31 / 22,39 | 7,75 / 8,04 |
| Kiinteän korin mediaani | 2,72 / 2,92 | 3,12 / 3,28 | 1,09 / 1,10 |
| Elintason Gini | 0,048 / 0,047 | 0,018 / 0,019 | 0,526 / 0,521 |
| Vaje yli 1 %, % | 0,009 / 0,011 | 0,050 / 0,055 | 3,065 / 3,011 |
| Vaje yli 20 %, % | 0,006 / 0,006 | 0,032 / 0,035 | 1,186 / 1,206 |
| TCE/tuotanto, % | 21,92 / 21,63 | 22,30 / 22,15 | 40,65 / 39,68 |
| Pilaantuminen/tuotanto, % | 5,32 / 6,01 | 5,95 / 5,78 | 1,87 / 1,81 |

**Ajan ja henkilöiden järjestys vaikuttaa tulkintaan.** Jaksolla
101–500 kierrosmediaanien keskiarvo on A:ssa 20,00 / 20,02,
P:ssä 22,45 / 22,46 ja V:ssä 19,84 / 19,24. V:n etumatka
lopussa ei siis kuvaa koko jaksoa. Kun ensin keskiarvoistetaan
kullekin henkilölle ja vasta sitten otetaan mediaani, kehitys on:

| Henkilökohtaisten keskiarvojen mediaani | 201–250, joustava | 401–500, joustava | 201–250, kiinteä | 401–500, kiinteä |
|---|---:|---:|---:|---:|
| A | 20,37 / 20,30 | 20,04 / 20,18 | 4,40 / 4,48 | 2,72 / 2,92 |
| P | 22,70 / 22,70 | 22,70 / 22,70 | 5,36 / 5,63 | 3,12 / 3,28 |
| V | 16,81 / 16,21 | 30,56 / 32,83 | 3,49 / 2,69 | 1,11 / 1,13 |

Kiinteä kori kertoo, kuinka monta täydellistä alkuperäistä koria
kulutus sisältää. Sen heikkeneminen ei tarkoita samansuuruista
kaiken kulutuksen laskua. Myöskään joustavan korin tasanne ei
merkitse, että sen sisältö tai ostettujen tavaroiden määrä pysyisi
samana.

**Samat aloitushenkilöt, keskimääräinen toteuma 401–500.**

- A → P: 99,02 / 98,94 % paransi kumpaakin mittaria; joustava
  mittari nousi yli kymmenyksellä 84,13 / 82,22 %:lla.
- P → V: joustava mittari nousi 61,48 / 65,38 %:lla, mutta
  molemmat nousivat vain 0,00 / 0,01 %:lla. Molemmat heikkenivät
  38,52 / 34,62 %:lla. Kulttuurikorikin eriytyy ajojen välillä,
  joten nämä eivät ole yhteisillä hinnoilla mitattuja hyötyjä.
- Jaksojen 401–450 ja 451–500 välillä ylimmän elintasokymmenyksen
  pysyvyys oli A:ssa 29 / 28 %, P:ssä 60 / 61 % ja V:ssä
  62 / 61 %. Alimmassa kymmenyksessä vastaavasti 23 / 23 %,
  83 / 90 % ja 45 / 46 %. Tasatilanteet jaettu suhteessa.
  P:ssä keskimääräinen itseisarvoinen ero saman henkilön
  puolijaksojen välillä oli vain 0,14 / 0,13 tasoa, V:ssä
  22,37 / 22,34. Pysyvyys ei yksin kerro erojen suuruutta.
- Henkilökohtaisten sadan kierroksen keskiarvojen Ginit:
  elintaso 0,025 / 0,024 (A), 0,018 / 0,018 (P),
  0,454 / 0,448 (V); tuotanto vastaavasti 0,148 / 0,147,
  0,156 / 0,155 ja 0,426 / 0,422. P:ssäkin tuotanto eriytyy.
  Tuloarvion Giniä ei tulkita elintason Giniksi; V:ssä kummallakin
  siemenellä 0,12 %:lla nettosuure oli negatiivinen, eikä
  tavallista ei-negatiivisille tuloille laskettua Giniä raportoida.

**Suhdanne vai tasanne?** Kierroksilla 101–500, peräkkäiset
10 kierroksen lohkot alkaen 101: väestön keskimääräisen elintason
suurin lasku aiemmasta huipusta oli A:ssa 5,50 / 4,97 %, P:ssä
0,08 / 0,05 % ja V:ssä 38,86 / 47,64 %. V:ssä kummassakin
ajossa kolme vähintään 10 %:n laskua, joissa myös vähintään
puolet henkilöistä menetti vähintään 5 %, tuotanto ja vaihdanta
laskivat ja elintaso palasi huipulle. A:ssa ja P:ssä ei yhtään.
Viiden, kymmenen ja kahdenkymmenen kierroksen vaihtoehtoisilla
lohkoilla ja aloitussiirroilla P:n suurinkin lasku jäi alle
0,53 %:n; tarkkoja syklien lukumääriä ei yleistetä.

**Mitä agentti pystyi päättelemään ennen omaa vuoroaan?**
Kierrokset 451–500, kummallakin siemenellä 500 000 päätöstä
per haara, aiempien vuorojen kaupat mukana. Ei tulevia kauppoja.

| Valinta tai ehto | A | P | V |
|---|---:|---:|---:|
| Vanhan tavoitteen uudelleenhankinta R/T, keskimäärin | 17,65 / 17,91 | 20,44 / 20,51 | 44,83 / 45,52 |
| Uusi 5 % korkeampi kori katettavissa, % | 99,99 / 100,00 | 99,90 / 99,88 | 70,78 / 70,69 |
| R/T yksin estäisi A:n korotuksen muuten mahdollisessa tilanteessa, % kaikista | 4,18 / 5,38 | 82,69 / 85,43 | 35,77 / 37,00 |
| Toteutunut korotus, % | 51,78 / 51,66 | 0,49 / 0,51 | 48,99 / 49,51 |
| Toteutunut pito, % | 0,00 / 0,00 | 99,44 / 99,42 | 40,60 / 40,40 |

R/T on nykykorin uudelleenhankinnan suhde yhden kierroksen
tuotantoaikaan. Jos R on vähintään noin 20 T, A:n ja P:n ehto
(R + jäljelle jäävä aika) / R > 1,05 ei täyty edes
silloin, kun jäljelle jää koko T. Todellinen testi tehtiin
alkuperäisellä laskutarkkuudella. Tämä ei ole suoraan tietyn
elintason katto. Se riippuu omista hinnoista ja kyvystä valmistaa.
P:ssä ei näytä olevan kyse niinkään tavaran saatavuudesta kuin
lisänoston turvamarginaalista. P:n tiloissa varauksen määrääminen
suhteessa omaan T:hen R:n sijasta antaisi 99,87 / 99,86 %:lle
vuoroista korotuksen, V:n tavaraperuste 98,12 / 98,33 %:lle.
V:n toteutuneessa historiassa sama tavaraperuste johtaa korotukseen
alle puolessa vuoroista. Samalla hetkellä laskettu varjovalinta
ei siten kuvaa vaihtoehtoisen talouden kehitystä.

**Kulutukseen hankkiminen ja mahdollinen raha.** Maksuksi tulkitaan
aloittajan luovuttama laji, kun vastike hankittiin omaan kulutukseen,
ei varastoon. Arvo = luovutettu bruttomäärä kertaa luovuttajan
kierroksen alun yksityinen myyntiraja. Kyse ei ole rahayksiköstä,
kaikista vaihdoista eikä todisteesta, että tuote oli hankittu
ennakolta juuri maksamista varten.

| Osuus, % | A | P | V |
|---|---:|---:|---:|
| g0–g24 maksukerroista, 401–500 | 8,97 / 9,47 | 19,37 / 20,27 | 18,49 / 18,21 |
| g0–g24 maksujen arvosta, 401–500 | 3,35 / 3,45 | 5,68 / 5,65 | 16,91 / 17,05 |
| g0 maksukerroista, 451–500 | 0,25 / 0,22 | 0,88 / 0,35 | 0,26 / 0,33 |

P nosti maksukertoja molemmilla siemenillä, mutta harvinaisen
maksun tyypillinen eräkoko on eri kysymys kuin sen yleisyys.
P:ssä ryhmän keskimääräisen maksun yksityinen arvo suhteessa
kaikkien maksujen keskiarvoon oli 0,29 / 0,28, V:ssä 0,91 / 0,94.
V:ssä useammasta lajista samalla tuotteella maksavien osuus
harvinaisilla maksaneista henkilö–tuote–kierros-havainnoista oli
41,2 / 41,1 %, P:ssä 16,5 / 17,0 %, A:ssa 20,0 / 19,5 %.
Ryhmä ei käyttäydy yhden hallitsevan yleismaksuvälineen tavoin.
P:ssäkin g0:n suurimman valmistajan ajankäyttö g0:aan oli vain
0,13 / 0,14 % ja osuus g0:n tuotannosta 4,23 / 4,92 %
(451–500, tuotantopäivien keskiarvo).

**Tarkistus.** P:n kaksi kokonaisajoa: 443 861 842 ja
444 017 895 toteutunutta vaihtoa. Jälkimmäisessä löytyi kaksi
negatiivista laskennallista kauppavoittoa (kierrokset 285 ja 457),
ensimmäisessä ei yhtään. Suurin menetys jäi alle
0,000018 %:iin kyseisen vaihdon kitkasta. Ne ovat mukana aineistossa,
eikä tappiollisia kauppoja hyväksyvää sääntöä lisätty.
Kierrosten 451–500 uusinnassa 79 747 361 P-vaihtoa,
tavoitepäätöksistä 1 000 000 / 1 000 000 täsmäsi.
Molemmat A → P -mediaanierot ja P → V -mediaani- sekä
Gini-erot ylittivät [jakelun etukäteisrajan](DISTRIBUTION_CHAINS.md#p-vertailun-jakeluehdot-ennen-kokeen-alkua-2512).
Siksi erien reitit tarkistetaan myös P:stä.
[Aineisto ja tarkistusluvut](experiment_results/price_pause_comparison.json)
sekä [toistaminen](PRICE_TRIAL_HANDOFF.md).
P ei korvaa tuotannon oletuspolkua.

### Pysyykö saavutettu porras? Mittaustapa ennen myyntipäiväuusintaa

Vertaa samoja, tunnisteeltaan pysyviä henkilöitä 451–500:n ajan.
Lue tavoitteen kerroin täsmälleen tilasta, toteutunut kulutus
erikseen. Tarkista uusitut henkilötilit tallennettuja vasten.
Erottele vanhan tavoitteen säilyttäjät, sitä nostaneet ja sitä
laskeneet. Pysyvän tason ryhmä tarkoittaa jokaista 50 valintaa,
ei vain samoja päätepisteitä. Esitä myös kiinteän korin kehitys,
tuotannon arvo, vaihdot ja nettotulovastine. Älä oleta, että kaikki
samalla tavoitetasolla saavat samoja tavaroita tai tuloja.

V:ssä kannattaa tutkia myös aikapuskurin kykyä varoittaa riskeistä.
Rajaa nostot sellaisiin, joiden jälkeen havaitaan neljä täyttä
kierrosta. Kuinka usein saman henkilön kulutus jää yli prosentin
alle **oman senhetkisen** tavoitteen samalla tai seuraavien neljän
kierroksen aikana? Kuinka usein hän kuluttaa vielä neljän kierroksen
kuluttua vähintään 99 % alkuperäisestä korotetusta tavoitteesta?
Kuinka yleensä käy jo ilman myöhempiä korotuksia arvioituna
(esimerkiksi heikoin myöhempi kulutus verrattuna ensimmäiseen
tavoitteeseen)? Pidä uuden korin sisältöä koskeva epävarmuus näkyvissä:
vertailu on kokonaismäärä suhteessa perustarpeeseen, ei sama tavaraerä.
Erota A:n ehdon täyttävät ja muut toteutuneet nostot, jälkimmäisistä
R/T-rajaan osuneet ja muut. Näytä myös jokaisen henkilön ensimmäinen
havaittu nosto, jottei usein korottava saisi kaikkea painoa.
Ei väitettä eri säännön kausaalisesta vaikutuksesta näille henkilöille.
Tämä on aineiston nähtyä suunniteltu lisätarkistus, ei uusi
päätössääntö eikä ennuste kokonaan uudesta taloudesta.

### Erotetaan väestön koko ja valikoima, ennen täydennyskokeita

3 000/30/100-kokeessa saavutettavan tavoitteen säilyttäminen
(A → P) laski elintason mediaania 101–500. Vastaavassa
10 000/100/100-kokeessa A → P nosti sitä. Myös V:n suhde A:han
muuttui. Tuloksiin perustuva jatkokysymys, ei ennalta muotoiltu
tilastollinen hypoteesi: oliko ratkaisevampaa kasvattaa paikallisen
kumppanipiirin ulkopuolista väestöä vai laajentaa valikoimaa ja
tuotantoajan mittakaavaa?

Täydennä kahden siemenen (2129 ja 2131) vertailu. Kaikilla 100
tuttavapaikkaa aktiivisina ja kaikki tuotteet mukana, samat
henkilökohtaiset hinnat, peruskori suojattu, tarkat varastot ja
varastoa kartuttavan välittäjän tarjousraja. Kussakin yhdistelmässä
samat kolme vaihtoehtoa: A, P, V. Kaikki aloittavat tyhjältä
historialta. Rinnakkain ei ajeta kahta mittausta.

| Väestö | Tuotteita | Käytetään aiempaa | Puuttuva täydennys |
|---:|---:|---|---|
| 3 000 | 30 | A, P, V, price_validation | ei |
| 10 000 | 30 | A, V, price_ten | P |
| 3 000 | 100 | ei | A, P, V |
| 10 000 | 100 | A, V, price_assortment; P, price_pause | ei |

Aluksi 50 kierroksen tekninen koe. Sama kirjasto, alkuvektorit
samalla siemenellä saman koon ja tuotevalikoiman sisällä,
tallenteen 40 jälkeinen ensimmäinen päätöskierros erikseen.
Jatka samoista tiedostoista 500:aan vain, jos tarkistukset
täsmäävät ja aikaa on riittävästi myös muiden vertailujen loppuun
saattamiseen. Ei katkaisua tai jatkamista havaitun hyvinvoinnin
perusteella. Tarkista myös 151, 301 ja 451. Mittaa 451–500:n
tavoitepäätöksiä lisäajoissa jokaisena vuorona.
Erota laskenta-aikakoe talousaineiston keräämisestä.

Päätulos on väestön elintason päivittäisten mediaanien keskiarvo
101–500 (aiemman vertailun ikkuna), lisäksi 401–500. Erota A → P
ja P → V. Merkitse jokaisesta solusta molemmat siemenet, ei vain
niiden keskiarvoa. Näytä sekä väestön lisäys kummassakin valikoimassa
että valikoiman lisäys kummassakin väestössä. Laske myös näiden
muutosten erotus. Toinen suunta tai efektin puuttuminen toisella
siemenellä on olennainen tulos, ei peruste hylätä ajoa.
Lisätunnusluvut: p10, kiinteä kori, Gini, tavoitealitus, kitka,
pilaantuminen, harvinaisen neljänneksen osuus suorista kulutusmaksuista,
arvosta ja monikäytöstä sekä vähintään 10 %:n laaja lasku ja palautuminen
10 kierroksen lohkoilla. Pidä ensin henkilön säännön muutos ja
vasta sen jälkeen eri kokojen muutos erillisinä laskuina.

Rajaus: perustuote g:n tarve on (g+1)². T = 9 455 tai 338 350
eli ero noin 35,79-kertainen. Lajimäärän mukana muuttuvat samalla
tarpeiden hajonta, oppimisen mittakaava, kontaktien suhde lajeihin
ja harvinaisen neljänneksen rajaus g0–g7 tai g0–g24. Eri väestöissä
sama siemen ei takaa samoja ihmisiä. Kokeesta ei voi päätellä
yksin puhdasta lajimäärävaikutusta, ammattirakennetta,
väestöoptimia tai tietyn jakauman tavoiteltavuutta.
Kymmenen tapauksen myyntipäivä- ja reittitutkimus pidetään erillisenä;
uusia puuttuvia reittejä ei täydennetä laskennallisesti.

### Aikavara vai korotusaskel? Uusinta 451–500

[Selattava vertailu](experiment_results/price_ladder.html) ·
[Päätökset ja tarkisteet](experiment_results/price_ladder.json) ·
[Taulukko](experiment_results/price_ladder.csv) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md)

Kymmenen taloutta: 10 000 henkilöä, 100 tuttavapaikkaa, 30 tuotetta
(A ja V) tai 100 tuotetta (A, P ja V), siemenet 2129 ja 2131.
Kaikki 5 000 000 päätöstä täsmäsivät. Tarkistettiin myös henkilötilit,
samat vaihdot ja lopputilat. Nämä eivät ole itsenäisiä havaintoja:
päätökset ovat saman henkilön ja saman verkoston peräkkäisiä vuoroja.

**Kasauma on pääosin varauksen seuraus.** Jos uuden korin puuttuvan osan
tuottamiseen kuluu H ja aikaa on T, aikavaran raja m vaatii
(T − H) > mR. Tässä R on nykykorin uudelleenhankinnan kustannus
henkilön omilla arvioilla. H on vähintään nolla. Kun m = 5 % ja R
on vähintään 20T, edes koko vapaa kierros ei riitä varaukseen.
Tarkistus tehtiin mallin varsinaisessa laskujärjestyksessä, myös
liukulukurajoilla. R/T ei ole elintason kerroin. Tämä ei ole
tavaroiden fyysisen saatavuuden tai kansantalouden tuottavuuden katto.

P:n kaikki 500 000 vuoroa kummassakin sadan tuotteen ajossa:
5 %:n korotettu kori olisi ollut saatavissa omasta varastosta vain
0,079 / 0,111 %:lla vuoroista. Kun myös oma valmistus on käytössä ja
aiempi tilanne sallii korotuksen tarkastelun, osuus on 99,892 / 99,877 %.
Kaikista vuoroista 82,686 / 85,429 % oli tällaisia mutta jo R/T esti
korotuksen. Pidettiin havaittu tilanne ennallaan ja vaihdettiin laskennassa
vain seuraava askel ja varaus. Solut: korotukseen oikeuttavat vuorot
kaikista vuoroista, prosentteina, 2129 / 2131.

| Korotus | Varaus 5 % | Varaus 2,5 % | Varaus 1 % |
|---:|---:|---:|---:|
| 5 % | 0,493 / 0,506 | 97,941 / 98,181 | 99,776 / 99,778 |
| 2,5 % | 2,396 / 1,612 | 99,731 / 99,750 | 99,914 / 99,897 |
| 1 % | 9,239 / 7,382 | 99,860 / 99,856 | 99,928 / 99,917 |

Varausta puolitettaessa jo **nykyisellä** askeleella lähes kaikki
läpäisisivät testin. Ei tarkoita, että nämä korotukset toteutuisivat
yhtä aikaa, kestäisivät seuraavan kierroksen tai että puolitus olisi
oikea ratkaisu. Se vain siirtäisi kaavan ehdottoman esteen 40T:hen.
V:llä ei ole samaa rajaa: V varaa tuotteita.

**Ennakoiko aikavara vaikeuksia V:ssä?** Kunkin henkilön ensimmäinen
toteutunut nosto 451–496, ennen jakoa aikapuskurin hyväksymiin ja
hylkäämiin. Yksikään näistä ei alittanut uutta tavoitetta yli prosentilla
nostohetkellä. Alla n, sitten osuus, jolla kulutus oli kaikkina neljänä
seuraavana kierroksena vähintään 99 % ensimmäisestä korotetusta tasosta.
Viimeinen sarake: vähintään kerran yli 1 % alle **silloin oman**
tavoitteen nostopäivänä tai neljänä seuraavana. Tavoite voi välillä
laskea tai nousta, joten sarakkeet eivät ole toistensa vastakohtia.

| Lajeja | A:n arvio V:n tilanteesta | n | Taso säilyi % | Oma tavoite alittui % |
|---:|---|---:|---:|---:|
| 30 | hyväksyy | 5 822 / 5 778 | 96,2 / 96,6 | 2,3 / 2,5 |
| 30 | estää | 4 149 / 4 189 | 81,0 / 83,9 | 8,9 / 7,7 |
| 100 | hyväksyy | 1 760 / 1 660 | 99,0 / 99,1 | 1,4 / 1,0 |
| 100 | estää | 8 123 / 8 171 | 92,7 / 90,8 | 1,6 / 1,8 |

Pelkästään R/T:n takia mahdottomalla alueella saavutettu taso säilyi
30 tuotteella 86,2 / 89,7 %:lla ja sadalla 94,0 / 92,4 %:lla.
Muiden hylkäysten kohdalla osuudet olivat 76,6 / 79,0 ja 91,2 / 88,4 %.
Aikavara tunnistaa siis osan riskistä, mutta torjuisi myös paljon
lyhyellä aikavälillä kestäviä korotuksia. Sadan tuotteen V:ssä yli
20 %:n tavoitevaje oli jopa yleisempi hyväksytyissä (0,625 / 0,723 %)
kuin estetyissä (0,148 / 0,098 %). Pienet lukumäärät ja erittäin eri
lähtötasot (keskimäärin 7,75 / 7,75 vastaan 42,78 / 46,58) estävät
tulkitsemasta tätä puskurin vaikutukseksi. Vertaa jatkossa samalta
tasolta ponnistavia ja seuraa varastojen uusimista. V:n tulosta ei
saa siirtää suoraan P:n korottamatta jättäneille. Ei sääntömuutosta.

### Ennakkorajaus: kannattaako muistaa täydentyikö varasto?

Alkuperäinen V-seuranta 451–500 on jo nähty. Tutkiva,
vain lukevan tarkastelun jatkokysymys ennen uuden tunnusluvun
laskemista: kun tavoitekorin lisäksi pieni varmuuserä näyttää olevan
saatavissa, ennustaako oman varaston viimeaikainen muutos riskiä
paremmin kuin nykykorin korkea hinta? Ei uutta ajosääntöä. V,
10 000 henkilöä, 100 tuttavapaikkaa, 30 ja 100 tuotetta, siemenet
2129 ja 2131. Toista valinnat 451–500 ja tarkista alkuperäinen
päätössarja, henkilötilit, 50 kierroksen päätöstilasto ja lopputila.

- Valitse henkilön ensimmäinen toteutunut korotus 455–496, ennen
  varoitusmerkin laskemista. Silloin on aina neljä omaa vuoroväliä
  historiaa ja neljä täyttä kierrosta jatkoa. Raportoi lisäksi
  kaikki tällaiset nostot (päällekkäisiä, ei uusia otoksia).
- Laske paljonko omalla työllä olisi valmistettava V:n ehdottaman
  korin **ja sen varmuuserän** puuttuvan osan saamiseksi. Vertaa
  nyt ennen kulutusta käytössä olevaa hyllyä saman henkilön neljä
  vuoroa aikaisempaan hyllyyn ennen kulutusta. Huomioi molemmissa
  siihen hetkeen mennessä tehdyt kaupat myös vastapuolena. Pidä
  tavaramäärätavoite, kulutustapa ja tuotantotaito kummassakin
  **nykyisinä**. H on tarvittava työmäärä jaettuna T:llä.
  Tavaran väheneminen yli tarvittavan määrän ei ole huononnus.
  Tämä on muisti oman hyllyn sisällöstä, ei myyntiennuste.
- Varoitus: H on nyt yli 0,05 suurempi kuin vanhalla varastolla.
  Herkkyysrajat 0,01 ja 0,10. Vertaa A:n koko ehtoon ja pelkkään
  R/T-rajaan. Älä oleta, että varoituksen vuoksi väliin jätetty
  nosto olisi korjannut tilanteen. Päämittari: jonain seuraavista
  neljästä kierroksesta toteutunut elintaso alle 99 % alkuperäisestä
  korotetusta tavoitteesta. Rinnalla vaje omaan senhetkiseen
  tavoitteeseen (yli 1 % tai 20 %), jotta tavoitteen oma
  alentaminen ei peittäisi eri ilmiöitä.
- Raportoi havaintomäärät, varoitusten osuus, kuinka moni
  vaikeuksiin joutunut sai varoituksen, kuinka moni varoitettu
  pärjäsi sekä riskiero samanlaisesta asemasta. Ryhmät:
  edellisen kertoimen kaksinkertaistumisvälit [1,2), [2,4), ...
  ja tämän päivän työmäärä H viidenneksen välein. Suora vertailu
  vain ryhmistä, joissa on kumpaakin tilannetta vähintään 10.
  Painota pienemmän ryhmän koolla ja näytä kattavuus.
- Testaa ennustetta toisella siemenellä, vaihda osia. Lähtötason
  vaihtelu pois vertailusta: ryhmän tavallinen toteutunut riski
  ja sen tarkentaminen yhdellä varoituksella kerrallaan tai yhdessä
  A:n kanssa. Käytä edeltävän tason riskiä 20 havainnon painolla
  pienissä ryhmissä, puuttuvassa ryhmässä paluu siihen. Pienempi
  keskimääräinen neliövirhe (Brier) on parempi. Ei tilastollisen
  merkitsevyyden eikä väestöstä opitun säännön tarjoamista agentille.
  Jos lisätieto ei auta kummallakin siemenellä kummassakin
  valikoimassa, sitä ei ehdoteta yleiseksi varovaisuussäännöksi.

## Väestö ja valikoima: tulokset kaikista 24 taloudesta

[Parierot ja tarkistukset](experiment_results/price_grid.json) ·
[Taulukko](experiment_results/price_grid.csv) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md#väestö-ja-valikoima-24-taloutta)

**Päätelmä:** tavoitteen säilyttämisen vaikutus elintason mediaaniin
vaihtoi suuntaa **valikoiman mukana**, ei väestön mukana. Havainto
toistui kummassakin väestössä ja kummallakin siemenellä. Pelkällä
tuttavapiirin osuudella väestöstä ei voi selittää eroa. Vertailu ei
vielä erota toisistaan tuotelukumäärää, harvinaisuuseroja, käytettävän
työajan mittakaavaa tai oppimista. Kaksi siementä ovat kaksi
toistoa, eivät satoja riippumattomia ajankohtia.

**Kierrokset 101–500.** Kunkin kierroksen mediaani ja niiden
keskiarvo. Lukupari on aina 2129 / 2131. Kaikki 100 tuttavapaikkaa
ja kaikki tuotteet aktiivisia. A = aikavara, P = sama ja lupa säilyttää
tavoite, V = pito ja tavaravara. Vertailu tehdään ensin **saman**
lähtötalouden sisällä. Ero on uusi miinus edellinen päätöstapa,
ei prosentuaalinen muutos. Vertailuarvoja ei ole pyöristetty ennen
erotusta.

| Väestö / lajeja | A | P | V | A → P | P → V |
|---|---:|---:|---:|---:|---:|
| 3 000 / 30 | 11,31 / 11,38 | 9,86 / 9,83 | 6,52 / 6,38 | −1,45 / −1,55 | −3,33 / −3,45 |
| 10 000 / 30 | 11,59 / 11,47 | 10,12 / 10,14 | 6,46 / 6,49 | −1,47 / −1,32 | −3,67 / −3,65 |
| 3 000 / 100 | 20,04 / 20,16 | 22,54 / 22,59 | 21,05 / 20,70 | +2,50 / +2,43 | −1,49 / −1,89 |
| 10 000 / 100 | 20,00 / 20,02 | 22,45 / 22,46 | 19,84 / 19,24 | +2,45 / +2,44 | −2,61 / −3,22 |

Miten **säännön vaihdon vaikutus** muuttui? Erotusten erotus
on alla viimeinen rivi miinus sitä edeltävä. Sille saadaan sama
tulos vähentämällä toisesta rivistä ensimmäinen.

| Muutos | A → P | P → V |
|---|---:|---:|
| 3 000 → 10 000, 30 lajia | −0,013 / +0,232 | −0,337 / −0,201 |
| 3 000 → 10 000, 100 lajia | −0,048 / +0,004 | −1,118 / −1,325 |
| 30 → 100, 3 000 ihmistä | +3,953 / +3,986 | +1,839 / +1,562 |
| 30 → 100, 10 000 ihmistä | +3,918 / +3,758 | +1,057 / +0,437 |
| Erotusten erotus | −0,035 / −0,228 | −0,782 / −1,124 |

**Myöhempi kehitys, 401–500.** Sadalla tuotteella P → V
nostikin mediaania 3 000 henkilöllä 4,85 / 2,09 ja 10 000 henkilöllä
2,47 / 4,71. Samalla alin kymmenysraja putosi molemmissa väestöissä
noin 22:sta tasolle 7,12–8,04 ja kiinteän korin mediaani noin 3:sta
tasolle 1,09–1,33. Kyse ei ole kaikkien aseman paranemisesta.
V:n mediaani 10 000 miinus 3 000 ihmistä oli −2,65 / +2,28:
pelkästä loppuikkunasta ei voisi päätellä edes väestöeron suuntaa.
30 tuotteella A → P vaikutus oli 10 000 ihmisellä nyt vain
−0,36 / +0,06 ja 3 000 ihmisellä −1,21 / −1,10. P → V pysyi
selvästi negatiivisena kaikissa neljässä 30 tuotteen vertailussa.

**Sekä tasaantumiselle että eriytymiselle on tutkittava syyt.**
P:ssä sadan tuotteen tasanne näkyi jo pienemmässä väestössä:
2 874 / 2 871 henkilöä 3 000:sta piti saman oman tavoitteen
kierrokset 451–500, isommassa 9 500 / 9 677 henkilöä 10 000:sta.
Se ei tarkoita, että näillä ihmisillä olisi kaikilla sama tavoite.
30 tuotteella 10 000 ihmisestä vastaava määrä oli 3 168 / 3 184.
Edellä havaittu 20T-raja esti jo yksinään muuten katettavissa
olevan nousun 91,1 / 90,2 %:lla pienen väestön sadan lajin vuoroista
ja 82,7 / 85,4 %:lla suuren väestön vastaavista vuoroista, mutta
vain 29,5 / 31,0 %:lla suuren väestön 30 lajin vuoroista.
Siksi P:n hyvin pieni Gini ei vielä osoita mahdollisuuksien
tasaisuutta. V:n hajonta taas ei osoita, että se johtuisi
kyvykkyydestä tai erikoistumisesta. Tämän kokeen Gini kuvaa
toteutunutta kulutustasoa, ei rahatuloja eikä varasto-omaisuutta.

**Laskut ja palautumiset.** 101–500, kymmenen kierroksen peräkkäiset
lohkot alkaen 101:stä. Vasemmalla suurin keskimääräisen elintason
lasku aiemmasta huipusta, prosentteina. Oikealla sellaisten vähintään
10 %:n laskujen määrä, joissa myös vähintään puolet samoista ihmisistä
menetti vähintään 5 %, sekä tuotanto että kaupan määrä supistuivat
ja väestön keskiarvo palasi aiemmalle huipulle. Ei lasketa saman
laskun sisäisiä muutoksia uusiksi. Nolla ei tarkoita häiriötöntä
taloutta. Pituuksien 5, 10 ja 20 sekä puolen jakson siirron
tulokset ovat JSONissa.

| Väestö / lajeja | A, % | P, % | V, % | A, kpl | P, kpl | V, kpl |
|---|---:|---:|---:|---:|---:|---:|
| 3 000 / 30 | 11,2 / 10,1 | 19,0 / 22,9 | 18,2 / 23,7 | 1 / 1 | 1 / 1 | 0 / 2 |
| 10 000 / 30 | 12,3 / 11,3 | 26,7 / 20,2 | 22,8 / 20,9 | 1 / 1 | 3 / 2 | 2 / 1 |
| 3 000 / 100 | 4,4 / 6,2 | 0,22 / 0,10 | 65,3 / 45,2 | 0 / 0 | 0 / 0 | 5 / 6 |
| 10 000 / 100 | 5,5 / 5,0 | 0,08 / 0,05 | 38,9 / 47,6 | 0 / 0 | 0 / 0 | 3 / 3 |

**Tarkistukset.** 16 aiemman ja kahdeksan uuden ajon alkuperä ja
kattavuus täsmäsivät. Uusille ajoille tarkistettiin 50 kierroksen
koe, sama lähtötila saman asetelman sisällä ja uusinnat
41, 151, 301 ja 451. Ensimmäinen yritysten ja toteutuneiden
kauppojen ero samasta lähtötilasta on 30 tuotteella kierros 5,
sadalla 6 tai 7. Julkaistu kooste ei aina havaitse sitä heti.
4 433 626 509 kaupassa havaittiin kymmenen tapausta, joissa vähintään
toisen osapuolen neuvotteluetu muuttui tarkemmin laskettuna hieman
negatiiviseksi. Kaikissa kymmenessä pisteytyksen merkki vaihtui
laskentatarkkuuden mukana; suurin suhteessa kyseiseen kitkaan
alle 0,000018 %. Keskikurssin laskuvirhe korkeintaan 2,23 × 10⁻¹⁶.
Rajahavainnot ovat mukana tuloksissa, ei poistettuja yrityksiä.
Tässä tutkimuksessa ei muutettu päätöksiä eikä oletusasetuksia.

## Oman varaston neljän vuoron muisti

[Selattava raportti](experiment_results/price_grid.html#risk) ·
[Tulokset ja tarkisteet](experiment_results/price_shelf_memory.json) ·
[Tunnusluvut](experiment_results/price_shelf_memory.csv) ·
[Laskenta](scripts/price_shelf_memory.py)

**Varasto antaa jonkin verran tietoa, mutta ei perustetta
automaattiselle korotuskiellolle.** Neljä V-historiaa, 10 000
henkilöä ja sata aktiivista tuttavapaikkaa. Kaikki 125 820 450
vaihtoyritystä, 100 282 710 kauppaa, henkilötilit, aiempi
tavoitepäätösten luokitus ja lopputilat täsmäsivät tarkistuksessa.
Näistä 50 kierroksen uusinnoista ei synny uusia riippumattomia
talouksia.

**Päävertailu.** Kunkin henkilön ensimmäinen korotus 455–496.
Henkilöä ei valittu sen perusteella, oliko hänen varastonsa
heikentynyt tai olisiko aikavara riittänyt. Varoitus syntyy,
kun oman työn tarve saman nykyisen korin ja varmuuserän
täydentämiseen nykytaidolla on kasvanut yli 5 % koko työajasta
neljän vuorovälin aikana. Menetys on se, että minkä tahansa
neljän seuraavan kierroksen kulutus jää alle 99 % **nyt
nostetusta** tavoitteesta. Oma myöhempi tavoite on eri vertailukohta.

| Lajit / siemen | Nostoja | Menetyksiä | Varoituksia | Tunnistettu | Riski varoitetuilla | Riski muilla | Vakioitu ero, %-yks. | Vertailussa mukana |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 / 2129 | 9 966 | 912 | 1 313 | 256 (28,1 %) | 19,5 % | 7,6 % | +4,67 | 8 714 |
| 30 / 2131 | 9 966 | 961 | 1 183 | 212 (22,1 %) | 17,9 % | 8,5 % | +2,28 | 8 591 |
| 100 / 2129 | 9 850 | 487 | 1 266 | 118 (24,2 %) | 9,3 % | 4,3 % | +1,33 | 7 170 |
| 100 / 2131 | 9 794 | 995 | 1 567 | 237 (23,8 %) | 15,1 % | 9,2 % | −0,27 | 7 528 |

Raaka riski kasvoi jokaisessa ajossa, mutta verrattaessa samaa
lähtötasoluokkaa ja nykyistä työmääräluokkaa näin ei enää käynyt.
Varoituksen saaneista 80,5–90,7 % säilytti tason ja ilman varoitusta
jäi 71,9–77,9 % kaikista menetyksistä. A:n koko korotusehto olisi
tunnistanut sadalla lajilla 96,3 / 98,2 % ongelmista, mutta hylännyt
80,7 / 83,8 % kaikista nostoista. Näistä hylätyistä olisi silti
säilynyt V:n toteutuneella polulla 94,1 / 88,1 %. Vertailuryhmiä
löytyi vain 1 715 / 1 449 henkilölle. Siksi pelkkä tunnistusosuus
olisi harhaanjohtava valintaperuste.

**Ennuste toisesta siemenestä.** Taulukossa lähtötasoon ja nykyiseen
työmäärään perustuvan ennusteen neliövirhe ja sen muutos, kun lisäksi
käytetään yhtä varoitusta kerrallaan. Luvut kerrottu 100 000:lla,
pienempi on parempi. Miinus tarkoittaa pienentynyttä virhettä.

| Testi | Lähtövirhe | A hylkäisi | H kasvoi yli 1 % T:stä | Yli 5 % | Yli 10 % |
|---|---:|---:|---:|---:|---:|
| 30 / 2129 | 7 530,84 | +5,53 | −29,82 | −28,15 | −45,98 |
| 30 / 2131 | 7 727,82 | −28,11 | −31,91 | −17,42 | −32,28 |
| 100 / 2129 | 4 835,82 | +6,50 | +1,64 | +7,36 | −2,66 |
| 100 / 2131 | 8 740,65 | −4,21 | −9,99 | −6,44 | −9,22 |

Yli 10 % oli herkkyysraja, ei etukäteen valittu pääehto.
Virhe pieneni kaikissa neljässä mutta suhteellisesti vain
0,055–0,611 %. Tunnistetuiksi tulivat 17,3–22,3 % menetyksistä,
ja 76,7–90,1 % varoituksista ei johtanut menetykseen. Parhaan
rajan poiminta samasta aineistosta voi yliarvioida hyötyä.

**Ajankohtavalinta muuttaa tulkintaa.** Jokaisen ensimmäinen korotus
tuotti 39 576 tapausta. Kaikki 969 657 korotusta mukaan lukien
5 %:n varoitus pienensi neliövirhettä kaikissa neljässä
(1,09–1,31 % suhteessa lähtövirheeseen) ja vakioitu riskiero oli
+4,66…+6,33 prosenttiyksikköä. Usein nostavia painotetaan silloin
enemmän ja ikkunat ovat päällekkäisiä. Edes ensimmäisillä
korotuksilla hyöty ei yleistynyt molemmille valikoimille, kun
mittariksi vaihdettiin yli 1 %:n tai yli 20 %:n alitus kulloiseenkin
omaan tavoitteeseen. Esimerkiksi 5 %:n ehdolla näiden ennuste
parani 30 tuotteella molemmilla siemenillä ja huononi sadalla
molemmilla. Sääntöä ei muuteta. Varoituksen hyödyllisyys ja
korottamatta jättämisen kausaalinen vaikutus ovat eri kysymyksiä.

### Ennusteen tarkistus myöhemmässä ajassa: rajaus ennen laskentaa

Neljän vuoron muistin aikaisemmasta herkkyystestistä nostetaan yksi
ehto jatkotarkistukseen: työn lisäys **yli 10 % koko vuoron ajasta**.
Ei valita uutta kynnystä tällä aineistolla. Mittaamme neliövirheen
muutoksen verrattuna lähtötasoon ja nykyiseen työtarpeeseen. Aiemman
5 %:n ehdon, muut aikaisemmat varoitukset, kaikkien korotusten painotus
ja alitukset suhteessa kulloiseenkin tavoitteeseen näytämme rinnalla.

- Opitaan täsmälleen aiemmat luokkakohtaiset osuudet kierroksilta
  455–496 toisella siemenellä. Todennetaan aiemmin julkaistu tulos
  ennen jälkijakson käyttöä. Pidetään valikoimat erillään.
- Ensisijainen testi: kunkin henkilön ensimmäinen toteutunut korotus
  505–546. Ennusteessa vain ennen korotusta saatavilla oleva oma tila.
  Kuormitusvertailussa molemmille varastoille sama tämänhetkinen
  tavoitekori varmuuserineen ja sama nykyinen tuottavuus. Havainto
  menetetään, jos yksikin seuraavista neljästä kulutuksesta jää alle
  99 % kyseisen korotuksen tavoitetasosta. Eri päivien korotuksia
  ei ketjuteta yhdeksi tapahtumaksi.
- 30 lajin vaihdot ovat jo olleet jakelututkimuksessa. Korotusten
  onnistumista tai varoitusten osuvuutta ei ole siellä valittu eikä
  mitattu. 100 lajilla jatketaan samasta lähtökohdasta 50 kierrosta,
  ja tarkistetaan viimeiset 25 myös tallenteesta. Ei uusia siemeniä.
  Ennalta valitun riskimerkin tulisi parantaa ennustetta kummassakin
  valikoimassa molemmilla siemenillä, jotta siitä voisi perustellusti
  tehdä jatkokokeen. Raportoidaan myös ohi menneet ongelmat ja
  onnistuneet mutta varoituksen saaneet korotukset.
- Tarkistetaan erikseen, muuttuuko johtopäätös käytettäessä saman
  talouden aiempaa jaksoa. Sekään ei käytä henkilöiden tunnuksia
  ennusteessa. Kyse on ennusteen siirrosta, ei kontrolloidusta
  kokeesta korottamatta jättämisen vaikutuksista. Mallin sääntöihin
  ei viedä tutkimusta varten laskettuja väestötietoja.

## Ennuste myöhemmällä jaksolla 505–546

[Ennalta määrätty testi](#ennusteen-tarkistus-myöhemmässä-ajassa-rajaus-ennen-laskentaa)
· [Luvut](experiment_results/price_shelf_future.json)
· [Taulukko](experiment_results/price_shelf_future.csv)
· [Toistaminen](PRICE_TRIAL_HANDOFF.md#ennusteen-siirto-myöhemmälle-jaksolle)

**Yhden henkilön ensimmäisellä korotuksella varastomuisti kertoo
riskistä, muttei paranna ennustetta luotettavasti kaikissa neljässä
tapauksessa.** Ei siirretä varoitusta talouden päätössäännöksi.
Vakioidun riskieron merkki ja ennustevirheen muutoksen merkki
voivat erota. Edellinen lasketaan saman testijakson keskenään
vertailukelpoisista henkilöistä. Jälkimmäisessä pitää osata ennustaa
myös riskin **suuruus**, ennen uuden jakson havaintoja.

Varoitus: varastosta puuttuvan osuuden omavalmistukseen tarvittava
työ kasvoi neljän vuoron takaisesta yli 10 % koko työajasta,
mitattuna tämänhetkisellä korilla ja taidoilla. Menetys on alle
99 % uuden tason kulutuksesta ainakin kerran seuraavien neljän
kierroksen aikana. Ei myöhempää, mahdollisesti jo korkeampaa tavoitetta.
Aineistossa vain **toteutetut** nostot, ei hylättyjä.

| V / testisiemen | Nostoja | Varoituksia | Menetyksistä havaittiin | Riski varoitetuilla | Riski muilla | Vakioitu ero, %-yks. |
|---|---:|---:|---:|---:|---:|---:|
| 30 / 2129 | 9 970 | 804 | 136 / 736 | 16,92 % | 6,55 % | +3,27 |
| 30 / 2131 | 9 967 | 772 | 143 / 762 | 18,52 % | 6,73 % | +5,76 |
| 100 / 2129 | 9 737 | 855 | 91 / 570 | 10,64 % | 5,39 % | +1,77 |
| 100 / 2131 | 9 683 | 1 088 | 151 / 758 | 13,88 % | 7,06 % | +2,95 |

Yhteensä 39 357 ensimmäistä korotusta. Varoitetuista 521 / 3 519
(14,81 %) menetti tavoitetason, muista 2 305 / 35 838 (6,43 %).
Varoitus tunnisti 18,44 % menetyksistä. Se olisi kohdistunut
2 998 onnistuneeseenkin nostoon. Ei tiedetä, olisiko kielto
pelastanut yhtään 521:stä tai mitä muuta tilalle olisi tullut.
Vakioitujen erojen vertailussa oli mukana 6 900–7 405 tilannetta
taloutta kohti, ei koko joukko.

Brierin neliövirhe × 100 000. Opetus aiemmalla 455–496:n jaksolla
toisella satunnaissiemenellä, ellei erikseen mainita. Ensin
lähtötaso ja työn tarve nykyvarastolla. Sen jälkeen muutos, kun
mukaan otetaan yksi varoitus kerrallaan. Miinus on parannus.
Viimeisen sarakkeen lisätiedon hyöty mitataan saman siemenen
omaa vertailuennustetta vasten.

| Testi | Lähtövirhe | A hylkäisi | Hylly 1 % | 5 % | 10 % (pääehto) | 10 %, sama siemen |
|---|---:|---:|---:|---:|---:|---:|
| 30 / 2129 | 6 396,59 | +31,22 | +0,70 | +4,78 | −0,21 | +2,92 |
| 30 / 2131 | 6 639,90 | +11,31 | +20,59 | +2,84 | −16,50 | +3,44 |
| 100 / 2129 | 5 668,23 | +5,99 | +22,08 | +20,10 | +7,43 | −8,64 |
| 100 / 2131 | 6 931,34 | −0,93 | −3,58 | −2,26 | −15,28 | −6,05 |

- Inhimillinen tulkinta: kahden saman verran töitä vaativan
  kauppiaan välillä **hyllyä hiljattain tyhjentänyt** oli useammin
  vaarassa. Silti varastoa on voinut vähentää myös tarkoituksella
  luopumatta saavutetusta elintasosta. Kyseessä on ostotarpeen
  arvio, ei näiden henkilöiden toimialan tunnistus.
- Pääehdolla 100 / 2129:n ennuste heikkeni 0,131 %, muut paranivat
  0,003–0,249 %. Samasta historiasta opittaessa 30 lajilla
  heikkeneminen molemmissa. Ennakkovaatimus ei täyttynyt.
- Kun kaikki 930 801 korotusta painavat yhtä paljon, muutokset
  ovat parempaan suuntaan kaikissa neljässä (1,03–1,41 %).
  Tällöin usein korottaneet painavat enemmän. Myös havaintojaksot
  menevät päällekkäin. 50 507 menetyksestä tunnistettiin 9 468.
  Tämä on eri kysymys kuin yhden ihmisen riski tarkastelun
  ensimmäisellä nousulla. Samoja toimijoita eri päivinä ei
  tulkita riippumattomiksi siemeniksi.

### Fyysinen kulutus ja ennusteen tarkistus

Uusittiin ensin kaikki koulutusjaksojen luvut. 501–550:
119 603 032 yritystä, 94 979 374 toteutunutta vaihtoa. Näistä
74 040 818 vaihtoa aiemmin mittaamattomilta kahdelta 100 tuotteen
jatkolta, 30 tuotteella samat vaihdot kuin jakeluseurannassa.
Varmennukset 525:stä uudelleen eivät ole uusia havaintoja.

Ensimmäinen fyysisten erien tarkistus pysähtyi: aiempi miljoonasosan
absoluuttinen yläraja oli tarkoitettu tarpeesta kirjatulle
kulutukselle. Erikseen laskettujen erien summa ylitti tavoitteen
tätä enemmän 2 136 kertaa 2 miljoonasta henkilöjaksosta. Suurin
absoluuttinen ylitys oli 0,000008953 kerrointa ja suhteellinen
0,00000242 %. Tapahtumakohtaisesta vähennyksestä kertyvä f32-ero
tarkistettiin erikseen (enintään 0,000001 + kolme miljoonasosaa
tavoitteesta); ennusteen luokittelurajoja ei muutettu eikä toteumaa
leikattu. Varsinainen vanha tavarataseen ehto tarkistettiin kaikissa
130 miljoonassa henkilö–tuote–kierroksessa: suurin ero alle 3 %
sallitusta. **Ei yhtään luokan vaihtoa** ensimmäisissä eikä kaikissa
korotuksissa millään kolmesta menetyksen määritelmästä.
