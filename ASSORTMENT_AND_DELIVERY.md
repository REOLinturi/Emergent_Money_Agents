# Tuotevalikoima, elintaso ja jakelu

**Koe 24.12.2026.** [Alkuperäinen kysymys ja rajat](DISTRIBUTION_CHAINS.md#tuotemäärän-koe-ennakkorajaus-24122026)
koskevat sitä, miten tuotevalikoima muuttaa tuotannon ja jakelun
rakennetta. [Mittaukset](experiment_results/price_assortment_summary.json)
erottavat havaintojakson, asetuksen ja siemenen. Tämän sivun prosenttien
vaihteluvälit ovat kahden siemenen tuloksia, eivät luottamusvälejä.

**Vastaus tuotannon osalta:** 30 tuotetta riittää pitkälle menevään
työnjakoon. Suuremmassa valikoimassa yksittäinen valmistaja tuottaa
suuremman osan g0:sta **pienemmällä** osalla työajastaan. g0:n
täysipäiväisen tuotannon puuttuminen ei osoita, ettei sitä osattaisi
valmistaa. Erota tuotannon osuus, siihen käytetty työaika, tavaran
päätyminen oman tuttavapiirin ulkopuolelle sekä käyttö maksuksi.

## Vertailuasetelma

Sama 10 000 henkilöä väestökokona, 100 aktiivista tuttavapaikkaa,
siemenet 2129 ja 2131, 500 kierrosta alusta, 30 tai 100 tuotetta.
Kaikki vaihtoehdot mukana. Tuotteita on aluksi 30 tai 100, ei
pienemmästä suurempaan jatkettua historiaa. Valikoiman vaihto ei
säilytä henkilöiden satunnaisia ominaisuuksia. Myös perustarpeiden
summa ja kunkin henkilön sama laskennallinen työaika muuttuvat
9 455:stä 338 350:een. Viimeisen tuotteen perustarve kasvaa 900:sta
10 000:een, g0 säilyy yhdessä. Tämä ei eristä tuotelukumäärän
vaikutusta vakioidusta ajasta, oppimisesta ja kysyntäjakaumasta.

Molemmilla [puskurisäännöillä](PRIVATE_BUDGET_CHECKS.md) yhteiset
hintarajat, tarkat varastot ja kitka, henkilökohtainen hintahistoria,
neljän jakson hintamuisti ja perustarpeen turvaaminen. Aikapuskuri
(A, `buffer-hold`) vertaa korotuksen jälkeen vapaaksi jäävää aikaa
nykykorin uusimisen hintaan. Varastopuskuri (V, `stocked-hold`)
voi kattaa puskurin jo hankituilla tavaroilla ja jättää saavutettavan
tason ennalleen. Sääntöjen välillä eroaa siis myös se, milloin tasoa
**lasketaan**. Nimien `-hold` koskee välittäjän ostohintaa, ei tätä
kulutuspäätöstä. Kumpikaan ei ole valittu tuotantooletukseksi.

## Elintaso ja sen jakautuminen

Kierrokset 401–500. Henkilöiden poikkileikkauksesta jokaiselta
kierrokselta erikseen ja sitten keskiarvo kierroksista. P10 on
raja, jonka alapuolella on alin kymmenys, ei kymmenyksen keskiarvo.
Kiinteä = kuinka monta alkuperäistä koria voi koota henkilön
toteutuneesta kulutuksesta, rajoittavimman nimikkeen mukaan.

| Puskuri | Siemen | Tuotteita | Keskiarvo | Mediaani | P10 | Gini | Kiinteä mediaani | Vaje >20 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 2129 | 30 | 12,96 | 13,23 | 5,18 | 0,272 | 1,42 | 0,542 % |
| A | 2129 | 100 | 20,00 | 20,14 | 17,77 | 0,048 | 2,72 | 0,006 % |
| A | 2131 | 30 | 12,85 | 12,78 | 5,19 | 0,274 | 1,42 | 0,566 % |
| A | 2131 | 100 | 20,13 | 20,24 | 17,96 | 0,047 | 2,92 | 0,006 % |
| V | 2129 | 30 | 24,17 | 7,11 | 1,34 | 0,704 | 1,09 | 4,289 % |
| V | 2129 | 100 | 47,17 | 25,18 | 7,75 | 0,526 | 1,09 | 1,186 % |
| V | 2131 | 30 | 23,84 | 7,28 | 1,35 | 0,701 | 1,09 | 4,029 % |
| V | 2131 | 100 | 49,80 | 27,41 | 8,05 | 0,521 | 1,10 | 1,206 % |

Vaje koskee henkilö–kierroksia suhteessa henkilön omaan
tavoitteeseen. Sadalla tuotteella ainakin yksi yli viidenneksen
vaje osui A:ssa vain 0,16–0,19 %:lle henkilöistä mutta V:ssä
15,17–15,22 %:lle. Eri asia kuin kulutuksen väheneminen:
tavoitetta voi joutua laskemaan **jo ennen** kaupantekoa.
Henkilöiden koko sadan kierroksen keskiarvojen mediaani
oli A:ssa 20,04–20,18 ja V:ssä 30,56–32,83.

**Ei yhtä paremmuusjärjestystä.** V:ssä keskimmäinen henkilö
saavuttaa korkeamman kokonaiskulutuksen mutta alimman kymmenyksen
raja jää paljon alemmas. A:n poikkeuksellinen tasaisuus vaatii
selitystä siinä missä V:n jyrkät erotkin. Jakaumasta yksin ei
valita sääntöä. [Henkilötilit ja mekanismit](NETWORK_AND_DISTRIBUTION.md).

## Onko kiinteän korin matala taso puutetta?

Kierrokset 401–500. [Aineisto](experiment_results/price_assortment_baskets.json)
ja [tarkistuslaskenta](scripts/price_assortment_baskets.py).
Kullekin henkilölle lasketaan kolme eri asiaa:

1. **Tavoite**: kaikkien haluttujen määrien summa jaettuna alkuperäisten
   perustarpeiden summalla. Henkilön oma tasopäätös määrää lisän koon.
2. **Täyden tavoitteen kiinteä kerroin**: kuinka moninkertaisesti
   jokainen alkuperäinen tarve täyttyisi, jos henkilö saisi täsmälleen
   haluamansa määrät. Ei lisätä yhtään ostosta talouden toteumaan.
3. **Toteutunut kiinteä kerroin**: sama heikoimman suhteen lasku
   todella kulutetuilla määrillä. Vasta kahden jälkimmäisen ero voi
   johtua siitä, ettei tavoitetta saavutettu. Mahdollinen puute muussa
   kuin rajoittavassa tuotteessa ei välttämättä muuta minimiä.

Esimerkki: peruskori on yksi A ja yksi B, tavoite kaksi A ja neljä B.
Kulutuksen määrä suhteessa alkuperäiseen on kolme, kiinteä kerroin
kaksi, vaikka kumpikaan kauppa ei jäänyt syntymättä. Samaa mittaeroa
ei voi selittää tehokkaammalla jakelulla pois. Eri asia on, **miksi**
juuri tämä suhde valittiin.

| Sääntö | Tuotteita | Tavoite | Täyden tavoitteen kiinteä | Toteutunut kiinteä | Kiinteä jäi yli 1 % alle täyden |
|---|---:|---:|---:|---:|---:|
| A | 30 | 13,23 / 12,79 | 1,4176 / 1,4226 | 1,4170 / 1,4221 | 0,99 / 1,01 % |
| A | 100 | 20,14 / 20,24 | 2,7240 / 2,9218 | 2,7240 / 2,9218 | 0,01 / 0,01 % |
| V | 30 | 7,44 / 7,58 | 1,0947 / 1,0958 | 1,0859 / 1,0878 | 6,52 / 6,33 % |
| V | 100 | 25,31 / 27,56 | 1,0959 / 1,1076 | 1,0929 / 1,1044 | 3,34 / 3,14 % |

Siemenet 2129 / 2131. Kertoimet ovat päivittäisten mediaanien
keskiarvoja. Mediaanien erotus ei ole yksilöerojen mediaani.
Viimeinen sarake lasketaan **saman henkilön** luvuista suhteessa hänen
oman täyden tavoitteensa kiinteään kertoimeen, ei tavoitevolyymiin.

Kun g:n osuus lisäkulutuksesta on a(g) ja peruskorista b(g), täyden
tavoitteen kiinteä kerroin on 1 + (tavoite − 1) × min[a(g) / b(g)].
Kaikilla on tässä malliversiossa sama lisäkorin koostumus samalla
kierroksella. Siksi se voidaan päätellä halutuista tuotemääristä,
kun ensin vähennetään koko väestön peruskorit. **Ei ole oletettu**,
että agentit tuntisivat nämä summat. Kolme henkilötason mittaria
täsmäsivät suoraan laskettuihin 32 tallennustilassa (neljä per ajo).
Täyden tavoitteen kiinteän kertoimen suhteellinen ero suoraan
tarkistettuun oli alle 0,00001 % kaikissa näissä 320 000 vertailussa.

Sadalla tuotteella A:ssa g99 oli **joka kierroksella** pienimmän
lisäkertoimen tuote. Sen osuus lisäkulutuksesta suhteessa
peruskoriosuuteen oli keskimäärin 9–10 %. V:ssä pienin suhde
oli noin 0,4 % ja vaihteli tuotteesta toiseen. Osuus ei tarkoita,
että perustarve alitettaisiin. Suuri ero kertoo lisäkulutuksen
suuntautumisesta. Se ei vielä kerro, että yhteinen hintajousto
olisi hyvä kuvaus kulttuurista, saati että katkennut toimitusketju
olisi merkityksetön. Uuden korin omaksumisen nopeus, elintason
tavoite ja kyky rahoittaa ostokset on siksi testattava erikseen.

## Suhdanteet

Tarkastelu 101–500: peräkkäiset kymmenen kierroksen lohkot.
Lähtökohtana keskimääräisen elintason huippu, seuraava pohja ja
ensimmäinen paluu samalle tai korkeammalle tasolle. Kesken
laskun syntyvää alempaa huippua ei lasketa uutena suhdanteena.
Laaja, yhteinen ja palautunut lasku edellyttää lisäksi, että ainakin
puolella **samoista** ihmisistä elintaso laskee vähintään 5 % ja
sekä tuotanto että vaihdon volyymi laskevat samalla välillä.
[Sama laskenta kummassakin koossa](scripts/price_breadth.py).

| Sääntö, tuotteita | Suurin keskiarvolasku 2129 / 2131 | Yhteisiä palautuneita ≥5 % | ≥10 % | ≥20 % |
|---|---:|---:|---:|---:|
| A, 30 | 12,3 / 11,3 % | 2 / 1 | 1 / 1 | 0 / 0 |
| A, 100 | 5,5 / 5,0 % | 0 / 0 | 0 / 0 | 0 / 0 |
| V, 30 | 22,8 / 20,9 % | 2 / 1 | 2 / 1 | 1 / 1 |
| V, 100 | 38,9 / 47,6 % | 3 / 4 | 3 / 3 | 2 / 2 |

Sadalla tuotteella A:ssa **ei yhtään** kriteerin täyttävää
vähintään 5 %:n laskua millään kuudesta ikkunoinnista. V:ssä
kummallakin siemenellä vähintään yksi yli 20 %:n yhteinen lasku
ja palautuminen jokaisella ikkunoinnilla (5, 10 ja 20, lähtöä
myös siirretty puoli ikkunaa). V:n keskiarvo silti nousi
jaksolta 301–400 jaksolle 401–500: 41,31 → 47,17 ja
36,27 → 49,80. Vastaavat A:n muutokset 20,01 → 20,00 ja
20,08 → 20,13. Syklit ja kasvu voivat esiintyä samanaikaisesti.
Näistä ei päätellä säännöllistä jakson pituutta.

Kitka / tuotanto, kierrokset 401–500: A:ssa 26,1 % → 21,6–21,9 %;
V:ssä 35,3–36,2 % → 39,7–40,7 %. Pilaantuminen erikseen
A:ssa 1,4–1,5 % → 5,3–6,0 %, V:ssä 1,5–1,6 % → 1,8–1,9 %.
Nimittäjä on jakson yhteenlaskettu tuotannon aika-arvo.
Näiden erotus sadasta ei ole kulutukseen päätyvä osuus:
myös varastot ja arvostukset muuttuvat.

## Mitä käytettiin maksamiseen?

Kierrokset 401–500. Vain toteutuneet hankinnat omaan välittömään
kulutukseen. Maksu = tällaisen hankinnan tekijän antama vastike.
Molemmat tavaravirrat jäljitetään erikseen jakelussa. Emme oleta,
että kaikella vaihtokaupalla olisi osto- ja myyntisuunta.
Lukumäärä jaetaan kaikkien näiden hankintojen määrällä,
arvo luovuttajan yksityisellä myyntirajalla arvotetulla bruttosummalla.
Ei osuus varastosta tai kaikesta rahasta. Alin neljännes pyöristettynä
ylös: g0–g7 tai g0–g24. Prosentit siemenillä 2129 / 2131.

| Koe | g0 kpl | g0–g7 kpl | Alin neljännes kpl | Alin neljännes arvosta | Jakson yleisin |
|---|---:|---:|---:|---:|---|
| A, 30 | 2,57 / 2,12 | 18,70 / 19,11 | 18,70 / 19,11 | 13,20 / 13,99 | g28 / g24 |
| A, 100 | 0,22 / 0,28 | 2,40 / 2,71 | 8,97 / 9,47 | 3,35 / 3,45 | g98 / g91 |
| V, 30 | 1,29 / 1,27 | 26,70 / 26,64 | 26,70 / 26,64 | 25,83 / 25,68 | g24 / g22 |
| V, 100 | 0,26 / 0,29 | 3,42 / 3,22 | 18,49 / 18,21 | 16,91 / 17,05 | g66 / g65 |

**Muutossuunta ja taso ovat eri asioita.** Sadalla tuotteella V:ssä
alimman neljänneksen osuus nousi ensimmäisen sadan 9,4 %:sta
kierrosten 301–400 noin 15,9 %:iin ja lopulta yli 18 %:iin.
Siitä viimeisessä ikkunassa noin 15 prosenttiyksikköä oli g8–g24:n
ansiota. g0 ei hallinnut: sen osuus **arvosta** oli vain
0,010–0,014 %. A:ssa neljänneksen maksuosuus oli alussa ja lopussa
noin 9 %. Pelkkä kierron ja kitkan mittari voi kertoa muuta:
A:n sadan tuotteen keskimääräinen harvinaisten exchange-media-osuus
oli 16,0 %, V:n vain 3,5–3,6 %. Se ei suoraan mittaa maksamista.

Kun tarkastellaan yhtä maksajaa, maksutuotetta ja kierrosta,
saman tuotteen käyttö vähintään kahteen eri ostolajiin oli
sadalla tuotteella V:n alimmassa neljänneksessä 41,1–41,2 %
ja muissa 38,4–39,1 %. Jos rajataan samoihin kahdeksaan
harvinaisimpaan, V:n osuus on vain 29,9–31,5 %. A:ssa
vastaavasti noin 20 %, 40 % ja 15 %. V:n laaja ryhmä on siis
kiinnostava, mutta **se ei ole näyttö harvinaisimman tuotteen
yleisestä maksuroolista eikä tietoisesta hankintamotiivista**.

A:ssa johtava maksutuote vaihtui 100 tuotteella 14 ja 4 kertaa,
kun V:ssä vaihtoja oli 34 ja 50. Suurimman maksutuotteen osuus
koko jaksosta oli A:ssa 10,0–11,4 %, V:ssä 1,9–2,1 %.
A:ssa maksaminen siis keskittyi enemmän, vaikka tuotemäärä kasvoi.
V:ssä korkeampi kulutus tai harvinaisten yhteisosuus ei itsessään
merkinnyt yhden tuotteen hallitsevaa asemaa.

## Tuotannon keskittyminen ja kapasiteetti

[Tuotannon ensimmäinen rajoite](scripts/price_assortment_focus.py)
arvioitiin omalla valmistusvuorolla varaston, tarjousten, toteutuneiden
ostojen ja muun kulutuksen jälkeen, ei vasta kierroksen lopputilasta.
Alla g0:n **kunkin päivän suurin tuottaja** 451–500, eri henkilöitä
ja yleisimmän johtajan osuus 50 päivästä. Aika on osuus henkilön
koko työbudjetista; osuus on osuus tuotetusta määrästä. Paikkaraja
on osuus päivistä, joina vapaa varastotila rajasi viimeistä erää.
Kaksi eri siementä esitetään rinnakkain 2129 / 2131.

| Puskuri, lajeja | Osuus tuotannosta | Aika | Paikkaraja | Eri johtajia | Useimmin johtanut |
|---|---:|---:|---:|---:|---:|
| A, 30 | 2,74 / 2,43 % | 5,24 / 5,20 % | 100 / 100 % | 21 / 19 | 14 / 12 % |
| A, 100 | 4,04 / 5,37 % | 0,11 / 0,16 % | 100 / 100 % | 22 / 27 | 16 / 18 % |
| V, 30 | 5,07 / 5,50 % | 5,47 / 6,78 % | 96 / 98 % | 20 / 23 | 16 / 16 % |
| V, 100 | 11,08 / 8,55 % | 0,25 / 0,34 % | 100 / 100 % | 18 / 26 | 20 / 10 % |

**Yhden päivän iso osuus ei ole pysyvä monopoli.** Kymmenen
prosentin luokkaa oleva tuotanto voi syntyä murto-osassa päivää.
g99:n suurin valmistaja V:ssä käytti siihen 99,51 / 99,35 %
työajastaan ja tuotti 4,98 / 5,36 % päivän määrästä. A:ssa g99:n
kohdalla myös siemen vaikutti suuresti: osuus 16,17 / 4,96 %,
aika 46,24 / 81,63 %. Yleisin tuote ei aina sido koko aikaa.

**Ajatuskoe, ei toteutunut jakelu.** Kierroksen 500 parhaalla
havaitulla tuotekohtaisella nopeudella, yhdellä tuotteella koko
ajan, neljällä peräkkäisellä 90 % saannilla ja päivän keskimääräisellä
tarpeella, 30 tuotteen g0:n laskennallinen riittävyys oli
5 313–10 228 henkilölle. Sadan tuotteen g0:n riittävyys oli
298 119–550 468 henkilön tarpeen verran. Todella väestössä oli vain
10 000. g29:n luvut olivat 53–63, g99:n 138–765.
[Laskelma](scripts/price_capacity.py) ei edellytä nykyisen varastorajan,
toteutuneiden hintojen, kumppanien tai maksukyvyn riittävyyttä.
g99:n tulos ei kumoa erikoistumistarvetta, vaan osoittaa, ettei
alun peruskorista johdettua 100 henkilön rajaa voi pitää vakiona.

### Ovatko toimittajat tuttuja?

[Tilanne 450](experiment_results/price_assortment_access_states.json),
ennen seuraavan vuoron kauppoja. Valmistajat ja välittäjät tarkoittavat
tuotekohtaisia rooleja, eivät havaittujen reittien alkuperiä.
Tarjottavaksi luetaan sama varastoehto kuin haussa: yli senhetkisen
oman tarpeen ja yhden yksikön. Oma varasto ei ole yksi tuttavista.

| Puskuri, lajeja | Puuttuu valmistajilta, nimikettä/henkilö | Kun myös välittäjiltä | g0-valmistaja tuttavissa | Satunnainen lista |
|---|---:|---:|---:|---:|
| A, 30 | 0,78 / 1,09 | 0 / 0,0001 | 96,2 / 97,7 % | 92,0 / 94,5 % |
| A, 100 | 7,37 / 6,60 | 0 / 0 | 88,8 / 89,1 % | 84,4 / 85,3 % |
| V, 30 | 3,36 / 4,13 | 0,0001 / 0 | 91,1 / 88,7 % | 82,3 / 80,8 % |
| V, 100 | 38,40 / 35,07 | 0,0004 / 0 | 53,0 / 61,5 % | 40,8 / 48,6 % |

V:ssä 100 lajin tapauksessa g0-valmistajia, joilla oli tarjottavaa,
oli 52 / 66. Kontaktien valikoituminen liittyi yhden valmistajan
löytämiseen. Vähintään kolme löytyi kuitenkin vain 1,29 / 3,20 %:lta,
satunnaisvertailussa 1,51 / 2,82 %. g99:lle tarjottavaa oli tässä
tilassa vain 9 / 36 valmistajalla, joista yhdenkin tavoitti vain
6,49 / 25,50 % tutunlistoilla, sattumalta 8,65 / 30,40 %.
Välittäjien kanssa puuttuvia nimikkeitä jäi koko väestöön yhteensä
4 / 0. Tuottajan tuttuus ei ole sama asia kuin keskitetyssä
keräilyssä tarvittava monen valmistajan saavutettavuus. Myös
kuluttajien ylijäämät mukaan lukien puutteita ei jäänyt. **Sama
erä voi näkyä usean tuttavan luettelossa.** Tämä ei ole saatavuus-
eikä hintatakuu, saati näyttö toteutuneesta jakeluketjusta.

### Tuotannon pyöristys

Yhden erän oletus osoittautui vääräksi, kun tuotantosarjan määrä
pyöristettiin f32:een mutta varastot laskettiin f64:llä. Jos
alaspäin pyöristyessä jää yli yhden yksikön tila ja riittävästi aikaa,
Rust voi täyttää saman paikan uudelleen ja veloittaa vielä vaihtoajan.
Esimerkiksi A 2129, kierros 462, henkilö 3154, g46: määrä
36 002 820, tilaa jäljellä 1,24445. Uusi erä maksoi 0,01147
työaikaa ja yhden vaihtoajan. Tämän jälkeen seuraavaa tuotetta g53
tehtiin 25,796875 yksikköä vähemmän kuin ilman toista täyttöä.

[Korjattu tarkistus](scripts/price_assortment_fills.py) toisti ensin
ensimmäisenkin eroavan tuotantomäärän ja sitten kaikki havainnot.
A:ssa sadalla tuotteella kummassakin ajossa yksi vuoro 500 000:sta,
V:ssä 15 715 / 16 332 vuoroa, uusintatäyttöjä 15 845 / 16 440.
Lisäaika vaihtoineen noin 0,0000094 / 0,0000098 % koko
työbudjetista. 30 lajin ajoissa ei yhtään tällaista tapausta ja
kaikki aiemmat luvut täsmäsivät. Lisäveloitus on mahdollinen
numeerinen sivuvaikutus. Suoraa ajankäyttöä ei voi pitää suurten
jakaumaerojen selityksenä; myöhempää polkuriippuvuutta ei ole
suljettu pois. Korjaus tehtiin **jälkilaskentaan**, ei simulaatioon.

## Tarkastusketju

- [30 tuotetta](experiment_results/price_check_assortment_base.json) ja
  [100 tuotetta](experiment_results/price_check_assortment_wide.json):
  neljä lähtötilaa (40, 150, 300, 450) jokaisesta taloudesta.
  Yhteensä 32 askelta, 24 625 865 yritystä ja 21 292 149 toteumaa.
  Päätöstarkisteet, henkilötilien tarkistukset ja mittarit täsmäsivät.
- [Maksut](scripts/run_price_assortment.py) laskettiin myös g32–g99:n
  ostolajeille ilman 32-bittisen maskin rajaa. [Vanhan luokituksen
  tarkistus](experiment_results/price_assortment_payments/verified.json)
  toistaa kaikkien neljän 30 tuotteen historian maksut.
- Uusissa 100 tuotteen 2 000 kierroksessa oli yhteensä
  2 175 818 860 yritystä, 1 815 397 439 sopimusta, viisi
  [yksityisten hintarajojen](scripts/price_matched_scale.py)
  numeerista rajatapausta. Niissä yhden f32-askeleen positiivinen
  neuvotteluvara oli tarkemmin laskien niukasti negatiivinen.
  Suurin tappio alle 0,001 aikayksikköä ja enintään
  2,35 × 10⁻⁸ vastaavasta kitkasta. Ei olennaista tappiota,
  ei väitettä matemaattisesta nollasta.
- Ensimmäinen 30 tuotteen vertailun yhteenveto hylkäsi identtiset
  arvot: suhdanneavaimet 5/10/20 olivat muistissa kokonaislukuja,
  arkistossa merkkijonoja. Varmistettu kaikista neljästä historiasta,
  yhtenäistetty vain avaimet ja testattu, että eri arvo jää erilaiseksi.
  Yhtäkään päätöstä tai aiempaa tulosarvoa ei korjattu.
  [Toisto-ohje](PRICE_TRIAL_HANDOFF.md).
- Talouskokeissa oli raskas tapahtumaseuranta. Käytä ajoajan
  mittaamiseen erillistä [suorituskykyvertailua](PRICE_SEARCH_PERFORMANCE.md).

## Jakelu: harvemmilta valmistajilta kauemmas

25.12.2026. [Avaa paikallinen vertailu](experiment_results/price_assortment.html)
tai [toimitus- ja saatavuustaulukko](experiment_results/price_chronology_delivery.csv).
Valitse siemen, valikoima, ryhmä, painotus ja varaston käyttöjärjestys.
Raportti ei käynnistä uutta simulaatiota.

**Tuotannon keskittyminen voi lisätä jakelun tarvetta ja samalla
vähentää keräilyn tarvetta.** Monen pientilan maito täytyy saada
yhteiseen jakeluun. Jos yksi suuri tila jo täyttää usean jälleenmyyjän
tarpeen, kuluttajiin tarvitaan edelleen yhteys, mutta ei välttämättä
pientiloja yhdistelevää porrasta. Mallissa ei ole ajoneuvoja, etäisyyteen
sidottua rahtia, tuotteen jalostamista eikä määräalennusta. Tulkinta
koskee tavaran ja omistuksen kulkua, ei koko elintarvikeketjun selitystä.

### Nimittäjät ja jäljitys

Toista kierroksesta 300 tallennettu historia samoine päätöksineen.
Seuraa kumpaakin tavaraa jokaisessa vaihdossa **molempiin suuntiin**.
Käytä 301–450 aiemman varaston erottamiseen ja laske 451–500
kulutukseen asti päätyneet määrät. FIFO käyttää vanhimmat erät ensin,
LIFO uusimmat ensin. Kumpikaan ei ole agentille annettu uusi tieto
tai uusi talous. Ne eivät ole kaksi riippumatonta toistoa eivätkä
yleisesti matemaattisia ala- ja ylärajoja.

- Toimituksissa nimittäjä on oman valmistuksen ulkopuolelta kulutettu
  määrä, jonka alkuperä tunnetaan, reitillä ei ole paluuta ja siinä on
  enintään 12 henkilöä. Yksiköt painottavat volyymitavaraa. Rinnalla
  sama paino jokaiselle tuotteelle sekä kierroksen 300 yhteiset
  arvopainot (A:n ja V:n hintojen geometrinen keskiarvo saman siemenen
  ja valikoiman sisällä), joko toteutuneilla määrillä tai peruskorilla.
- Omakäytön, alkuvaraston, paluun, liian pitkien reittien ja pakollisten
  siirtojen nimittäjä on **kaikki** kulutus. Koko valikoiman yksiköistä
  alkuperä tuntematon 0,04–0,20 %, reitti palaa 0,82–0,89 % ja liian
  pitkä 0,18–0,39 % (lukujen vaihteluväli eräkirjausten keskiarvoista).
  Yhdelle tuotteelle rajoitus voi olla olennainen. V:n g99:ssä paluuta
  7,17 / 11,26 % ja liian pitkiä 8,79 / 6,63 %. Tulosta ei pidä yleistää
  kaikkiin g99-eriin.
- Seuraavissa kahden luvun soluissa järjestys 2129 / 2131; yhden
  siemenen arvo on kahden eräkirjauksen prosenttien keskiarvo.
  Vaihteluvälit kattavat erikseen
  siemenet ja kirjaukset, ellei toisin mainita. Ei tilastollisia
  luottamusvälejä.

| Koe | Ainakin yksi välittäjä, yksiköt % | Sama paino per tuote % | Toteuma yhteisin hinnoin % | Peruskori yhteisin hinnoin % | g0 välitetty % |
|---|---:|---:|---:|---:|---:|
| A30 | 33,24 / 33,22 | 39,56 / 39,39 | 43,41 / 43,15 | 57,32 / 57,11 | 22,59 / 20,04 |
| A100 | 35,98 / 37,18 | 35,20 / 36,05 | 39,64 / 42,23 | 45,02 / 47,61 | 35,13 / 38,16 |
| V30 | 32,85 / 33,43 | 53,32 / 53,34 | 46,10 / 47,01 | 65,35 / 66,33 | 28,27 / 32,71 |
| V100 | 37,79 / 39,13 | 57,71 / 57,72 | 44,54 / 45,74 | 76,95 / 78,73 | 52,58 / 48,42 |

Ei siis yhtä yksiköistä riippumatonta väitettä, että koko
talous käyttäisi suhteessa enemmän välikäsiä. g0:n omassa
mittayksikössä välitys lisääntyi molemmilla säännöillä ja siemenillä.

### Montako loppukäyttäjää yksi valmistaja saavutti?

Valmistaja on tässä alkuperä, josta **eniten tavaraa päätyi toisten
kulutukseen**, ei välttämättä tarkastelujakson tuotantojohtaja.
Etäinen tarkoittaa, ettei tuottaja eikä kuluttaja ollut toisen
tuttavaluettelossa yhdessäkään tallennetussa kierrosrajassa 300–500
eikä parilla ollut kauppaa 301–500. Mittari ei väitä, etteivätkö
he voisi tuntea toisiaan muuten. Laskenta käyttää jokaisen
vastaanottajan omaa ulkoa saatua, jäljitettyä g0:aa nimittäjänä.

| Koe | Johtajan osuus g0:n ulkoisista toimituksista % | Tehollisia alkuperiä | Etäiset ≥10 % | Etäiset ≥50 % |
|---|---:|---:|---:|---:|
| A30 | 1,57–2,09 | 152–182 | 92–184 | 0–21 |
| A100 | 1,36–1,78 | 137–144 | 96–301 | 0–66 |
| V30 | 3,00–3,21 | 83–88 | 276–292 | 24–43 |
| V100 | 4,46–4,61 | 44–52 | 709–767 | 121–145 |

Sadan tuttavapaikan raja ei siis ole valmistajan jakelun yläraja.
V100:ssa jopa **puolet** ulkoa saadusta g0:sta tuli samasta lähteestä
yli sadalle etäiselle kuluttajalle. Vastaavasti varovainen
[fyysinen alaraja](scripts/price_chain_bounds.rs) g0:n kaikesta
kulutuksesta, joka vaatii vähintään kaksi tavaran siirtymistä,
nousi V:ssä 9,00 / 11,55 prosentista 41,60 / 37,24 prosenttiin.
A:n vastaava muutos 7,57 / 6,52 → 6,40 / 8,45 % ei ole yhdenmukainen.
Tämä alaraja ei määritä tietyn toimituksen henkilöitä eikä kenenkään
aikomusta maksaa tuotteella.

### Kuka kerää ennen tukkua?

Tarkka [luokittelu](scripts/price_collection.py) käyttää saman
tuotteen määriä ja tehollista lukumäärää 1 / Σ osuus². Tukun oma
keräily vaatii vähintään kolme tehollista valmistajaa ja kahta
seuraavaa välittäjää vastaavan jakelun. Erillinen kerääjä hankkii
vähintään kolmelta teholliselta valmistajalta, ja lähteitä on
vähintään kaksi kertaa niin paljon kuin vastaanottajia. Seuraavalla
tukulla pitää olla vähintään kaksi tehollista lähdettä ja kaksi
tehollista edelleen välittävää vastaanottajaa. Kaikkien tukun
toimittajien ei silloin tarvitse olla kerääjiä. Tiukimmassa versiossa
molempien puolien on toteuduttava nimenomaan kerääjiltä tulleissa
erissä. Nämä ovat jälkikäteen havaittuja **tehtäviä**, eivät
agentin valittavissa olevia uusia ammattinimikkeitä.

| Koe | Tukku kerää itse % | Erillinen kerääjä ennen tukkua % | Jälkimmäinen lievemmällä ehdolla % |
|---|---:|---:|---:|
| A30 | 5,69 / 5,72 | 0,01831 / 0,01577 | 0,08949 / 0,07835 |
| A100 | 2,56 / 2,57 | 0,00676 / 0,00563 | 0,06056 / 0,05325 |
| V30 | 2,93 / 2,87 | 0,01670 / 0,01394 | 0,08482 / 0,08502 |
| V100 | 0,36 / 0,41 | 0,00118 / 0,00079 | 0,01120 / 0,01132 |

Osuudet ulkoa jäljitetyistä yksiköistä. Lievemmän ehdon rajat
3 → 2 lähdettä, suhde 2 → 1,5, tukun kummallakin puolella 2 → 1,5.
Myös tuotteiden tasapainotus, yhteinen hinta ja peruskori kertovat
omasta keräilystä ja erillisestä kerääjästä saman suunnan molemmissa
pareissa. V:n yleisimmän tuotteen g99 ulkoisista toimituksista
76,12 / 82,65 % kulki välikäden kautta, mutta erillisen kerääjän
tiukkaa osuutta ei havaittu. Omakäytön osuus **kaikesta** g99:stä
vaihteli siementen välillä 53,65 / 11,09 %. Tämä on hyvä varoitus
yhden tuotteen ja yhden siemenen yleistämisestä.

Katso [missä vaiheessa yhteinen rakenne jää syntymättä](DISTRIBUTION_CHAINS.md#valikoima-ja-keräilyn-pysyvyys)
ja [kenen kautta tavara kulkee](NETWORK_AND_DISTRIBUTION.md#jakelu-ja-asema-verkostossa).
Välitetty tuote ei tällä perusteella ole rahaa. Myös tavanomaisen
hankintaketjun tavara voi yltää hyvin monelle eri kuluttajalle.

### Kirjaustavan tarkistus 25.12.

Saman erän tunnistaminen on tarkkuuskysymys. Aiemmassa 30 tuotteen
vertailussa valmistus pääteltiin varastosaldojen erotuksesta. Nyt
molemmissa valikoimissa käytetään tapahtumajärjestyksessä laskettuja
eriä. [Tarkistus](experiment_results/price_assortment_recheck.json)
kattaa 30 tuotteen neljässä historiassa 225 615 844 ehdotusta ja
188 352 380 hyväksyntää kierroksilla 301–500. Sama kaupankäynti
myös hylkäyksineen, sama tuotanto ja täsmälleen sama lopputila.
Tämä ei ole uusi vertailu mekanismien vaikutuksesta.

- Tuotteen osuudessa eri reitteihin jakautuneesta määrästä
  suurin ero alle 0,000000001 prosenttiyksikköä. Sen sijaan
  `määrä > 0` voi vaihtaa tulosta jo yhden pienen erän vuoksi.
  Lähdetuottajien määrä muuttui yhdessä tuotteessa jopa 129:llä.
  ”Toimitti vähintään kolmen eri valmistajan tuotetta” muuttui
  tuoteryhmävertailussa enimmillään 3,39 prosenttiyksikköä;
  vähintään kolmen **tehollisen** lähteen tapauksessa enintään 0,01.
- Suurin ero aiemmassa kokemuksessa: g29, A, 2131, FIFO. Niiden
  viimeisten välittäjien kautta kulkeneeksi luokiteltu osuus,
  joilla oli pienikin aiempi määrä samassa tehtävässä, muuttui
  53,88 prosentista 39,32 prosenttiin. Ei muutos kulutuksessa.
- Kahdella eräjärjestyksellä vahvistetut 559 kootun toimituksen
  tehtävähavaintoa olivat edelleen samat; yksittäisen g27-siirron
  aiempien yhteisten siirtojen määrä muuttui seitsemästä kuuteen,
  ei viimeisin aiempi siirto eikä toistuvuuden tulkinta.

[Kronologinen kooste](experiment_results/price_assortment_chronology.json)
ja [uusi näkymä](experiment_results/price_assortment.html) korvaavat
tässä 30 ja 100 tuotteen vertailussa [alkuperäisen näkymän](experiment_results/price_assortment_initial.html).
Kaikki 100 tuotteen näkymän luvut säilyivät. Myös 30 tuotteen
valmistus, maksut, kulutustavoitteet, elintaso, tulovastine,
varallisuus ja jakaumat säilyivät. Aiemmat taulukot ja niiden
tarkisteet ovat tallessa alkuperäistä vertailua varten.

### Pito muuttaa myös toimitusreittejä

25.12.2026. [Päätössääntöjen vertailu](PRIVATE_BUDGET_CHECKS.md#pito-ja-varaus-erotettuina-25122026),
[reittiaineisto](experiment_results/price_pause_routes.json),
[ositus](experiment_results/price_pause_routes.csv) ja
[alkuperäisten vertailujen tarkistus](experiment_results/price_pause_routes_control.json).
10 000 ihmistä, 100 lajia, 100 tuttavapaikkaa. A: aikavaraus,
pakollinen muutos. P: sama korotuskynnys, mutta katettavan tason
saa säilyttää. V: pito ja varaus tavarassa. Kummankin ennalta
määritetyn vertailuparin ehto jatkotutkimukselle täyttyi.

Sama rajaus kuin A/V-vertailussa. Uudet P-uusinnat 301–500
toistivat 397 461 605 yritystä ja 323 748 322 kauppaa kahdella
siemenellä yhteensä. FIFO ja LIFO ovat saman historian eri
kohdistuksia, eivät eri talouksia. Seuraavassa 451–500:n tunnetut,
palaamattomat, enintään 12 henkilön reitit ulkoa saatuun
kulutukseen. Lukupari on kirjausten keskiarvo siemenille 2129 / 2131.
Yhteinen hinta on kullekin tuotteelle saman siemenen A- ja V-hintojen
geometrinen keskiarvo kierroksella 300. P ei muuta vertailuhintaa.

| Ainakin yksi välittäjä (%) | A | P | V |
|---|---:|---:|---:|
| Toteutuneet yksiköt | 35,98 / 37,18 | 29,86 / 27,57 | 37,79 / 39,13 |
| Sama paino per tuote | 35,20 / 36,05 | 30,07 / 28,23 | 57,71 / 57,72 |
| Toteuma yhteisin hinnoin | 39,64 / 42,23 | 34,45 / 31,78 | 44,54 / 45,74 |
| Peruskori yhteisin hinnoin | 45,02 / 47,61 | 44,33 / 41,90 | 76,95 / 78,73 |
| Vain g0 | 35,13 / 38,16 | 33,13 / 33,45 | 52,58 / 48,42 |

**Parempi elintaso ja harvinaisten yleisempi käyttö maksuna eivät
edellyttäneet tässä pidempää jakelua.** A → P harvinaisten osuus
kulutusmaksujen lukumäärästä noin kaksinkertaistui (401–500), mutta
välittäjien osuus ulkoa saaduista määristä pieneni valtaosassa
tuotteita (451–500). Maksuosuus ei mittaa vähittäiskaupan osuutta.
Varastotasojen perusteella ainakin kaksi siirtoa välttämättä vaativa
osuus **kaikesta** kulutuksesta oli A:ssa 6,67–7,21 %, P:ssä 6,20–7,04 %
ja V:ssä 23,23–24,77 %. Tämä on erillinen alaraja eikä sama suure kuin
taulukon ensimmäinen rivi. P:ssä tuntemattomaksi jäi 0–0,36 %,
palaaviksi 0,68–0,80 % ja liian pitkiksi 0,21–0,24 % kaikista
kulutusyksiköistä. Eräkirjauksesta riippumaton alaraja ei osoita,
mikä henkilö toimi välittäjänä.

**Mistä muutos koostui?** Ennakkosuunnitelman mukainen symmetrinen
ositus, vaihteluväli neljästä siemen–kirjaustapaparista. Muutokset
prosenttiyksikköinä, painot kulutukseen asti jäljitetyistä yksiköistä.
Osat summautuvat pareittain, eivät välttämättä ääriarvoillaan.
Alkuperäiset A/V-tulokset toistuivat. Aineistossa on kolmesta
parista yhteensä 5 760 ositusta, ei yhtä montaa itsenäistä koetta.

| Säännön muutos | Yhteensä | Samojen tuotteiden sisällä | Kulutusosuuksien muutos | Tuotteita, joilla osuus kasvoi |
|---|---:|---:|---:|---:|
| A → P | −9,64…−6,10 | −8,58…−4,71 | −1,39…−1,06 | 7–11 / 100 |
| P → V | +7,57…+11,86 | +24,29…+26,92 | −16,72…−15,05 | 94–97 / 100 |
| A → V | +1,48…+2,28 | +18,32…+19,33 | −17,35…−16,59 | 78–80 / 100 |

Pelkkä A:n ja V:n kokonaisosuuksien ero salaakin kaksi vastakkaista
muutosta. Esimerkiksi vähintään **kolmen välittäjän** reitit yleistyivät
P → V 74–79 tuotteessa, mutta yksikköpainotteinen kokonaismuutos
oli −0,87…+0,03 prosenttiyksikköä. Tuotteiden sisäinen muutos
(+11,03…+11,40) ja koostumus (−12,11…−11,19) kumosivat toisensa
lähes täysin. Kyse on kirjanpidollisesta jaosta, ei vaikutuskanavan
kausaalisesta tunnistamisesta.

P:n g0:n suurimman **ulkoiseen kulutukseen toimittaneen alkuperän**
osuus oli 2,45–2,55 %, tehollisia valmistajia 113–116. Sama henkilö
ei välttämättä valmistanut eniten. Suurin lähde toimitti vähintään
10 % tuotteen ulkoisesta jäljitetystä kulutuksesta 254–289 sellaiselle
ihmiselle, joilla ei havaittu suoraa tuttavuutta kumpaankaan suuntaan
tallenteissa 300–500 eikä kauppoja 301–500. Vähintään puolet sai 50–60.
V:ssä vastaavat luvut olivat 709–767 ja 121–145, A:ssa 96–301 ja 0–66.
Näkemättä jäävä lyhyt tuttavuus on mahdollinen. Tavoittavuus ei
tarkoita yhden valmistajan määräävää markkina-asemaa.
[Keräily ja sille asetetut lisäehdot](DISTRIBUTION_CHAINS.md#pito-ja-keräily).

## Maksujen määrä, arvo ja monikäyttö 24 taloudessa

[Väestön ja valikoiman vertailu](PRIVATE_BUDGET_CHECKS.md#väestö-ja-valikoima-tulokset-kaikista-24-taloudesta)
täydentää aiempia 10 000 henkilön tuloksia. Tässä käytetään samoja
kierroksia 401–500 kuin yllä. Myös [pidempi ikkuna 101–500](experiment_results/price_grid.json)
on mitattu. Ei uusia varastopäätöksiä eikä oletusta siitä, minkä
tuotteen tulisi toimia rahana.

**Esimerkki P:stä eli aikavarasta ja tavoitteen pidosta.** Kaikki 100
tuttavapaikkaa käytössä. Luvut ovat osuuksia prosentteina, siemenet
2129 / 2131. Harvinaisia ovat alkuperäisen perustarpeen mukaan
g0–g7 tai g0–g24. Tämä ei edellytä niiden tarjonnan niukkuutta
käytännössä.

| Väestö / lajeja | Harvinaiset maksukerroista | Harvinaiset maksuarvosta | Monikäyttö, harvinaiset | Monikäyttö, muut |
|---|---:|---:|---:|---:|
| 3 000 / 30 | 16,36 / 17,80 | 14,42 / 16,16 | 29,63 / 29,45 | 34,85 / 34,27 |
| 10 000 / 30 | 18,18 / 18,67 | 15,25 / 15,77 | 29,57 / 30,34 | 34,12 / 33,89 |
| 3 000 / 100 | 16,62 / 18,64 | 5,26 / 5,82 | 13,92 / 15,38 | 16,97 / 18,02 |
| 10 000 / 100 | 19,37 / 20,27 | 5,68 / 5,65 | 16,47 / 17,04 | 18,19 / 18,78 |

- Aloittajan suorassa kulutusostossa luovuttama tavara on tässä
  maksuväline käytön, ei aikomuksen perusteella. Nimittäjä on kaikki
  nämä maksut, ei varaston määrä, vain rahaksi tunnistetut tavarat
  tai vaihdannan molemmat haarat. Arvo on luovuttajan kierroksen
  alun oma myyntiraja kertaa luovutettu bruttomäärä, ei toteutunut
  valmistusaika.
- Monikäyttö on ehdollinen osuus. Henkilö, tuote ja kierros, jolla
  sitä käytettiin maksamiseen vähintään kerran, lasketaan kerran.
  Monikäytössä sama henkilö sai sillä ainakin kahta eri vastiketta
  saman kierroksen aikana. Ei vaadita eri vastaanottajia.
- P:ssä maksukertoja oli sadalla tuotteella suuremmassa väestössä
  enemmän suhteessa kaikkiin maksuihin. Sen sijaan arvo-osuus ei
  kasvanut molemmilla siemenillä. 10 000 henkilön sadan lajin P:ssä
  harvinaisen maksun keskimääräinen yksityinen arvo suhteessa
  **kaikkien** maksujen keskiarvoon oli vain 0,29 / 0,28
  (arvo-osuus jaettuna kertaosuudella). V:ssä vastaavat luvut
  olivat 0,91 / 0,94. P:n ja V:n maksukertojen läheisyys ei siis
  merkitse samaa maksettua arvoa. Jokaisessa yllä olevassa P-ajossa
  harvinaisten ehdollinen monikäyttö oli myös pienempi kuin muiden.
- Monikäyttö voi syntyä erikoistuneen tuottajan omilla tuotteilla
  ilman ainoatakaan ennakoivaa maksuvälinehankintaa. Jakelussa sama
  saatu tuote voi lisäksi kulkea usean välittäjän kautta ennen
  kulutusta. Nämä havainnot eivät sellaisinaan osoita rahakysyntää.
  [Erien jäljitys](DISTRIBUTION_CHAINS.md) koskee erikseen
  todennettuja ajoja; kaikkia 24:ää ei väitetä jäljitetyiksi.
