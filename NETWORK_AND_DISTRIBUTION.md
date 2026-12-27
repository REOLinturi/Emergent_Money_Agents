# Lahjakkuus, verkostoasema ja kehityspolku

## Valintaperiaate 23.12.2026

**Jakauman muoto ei ole laatukriteeri.** Epätasaisuus voi syntyä
työnjaosta, osaamisen ja suhdepääoman kasautumisesta, sattumasta tai
keinotekoisesta vuoroedusta. Tasaisuus voi syntyä aidosti laajasta
markkinoille pääsystä ja kilpailusta tai siitä, että tarkasteltava
sääntö estää onnistunutta ihmistä kehittymästä. Tavoitteena ei ole
suurentaa eikä pienentää Giniä. Arvioi molemmissa päissä sama asia:
onko yksittäisen toimijan päätös perusteltavissa hänellä silloin
olleilla tiedoilla, ja seuraako havaittu ero toteutuneista päätöksistä?

[Varhaisempi hypoteesi](RESEARCH_MECHANISM_AND_HYPOTHESES.md)
koskee yhteistyökumppanien menestystä ja Burtin rakenteellisia aukkoja.
Nämä ovat eri kysymyksiä: sijainti voi auttaa omaa menestystä ilman,
että hyödyt siirtyvät toisille. Hyvin menestyvät voivat myös valikoitua
kumppaneiksi. Tätä selvitystä ei käytetä näyttönä todellisesta
yhteiskunnasta tai tulonjaon tavoitearvosta.

### Mitä mitataan

- **Elintaso:** toteutunut kulutus suhteessa omaan peruskoriin,
  kulloisenkin jakson alussa tiedossa olleilla kysyntäpainoilla.
  Aiempi elintason Gini ei ole tulojen eikä varallisuuden Gini.
- **Tuotanto:** fyysiset määrät ja yhteisillä vertailupainoilla
  laskettu bruttoarvo, mukaan luettuna suoraan omaan käyttöön tehty.
  Välitys ei tuota uusia aineellisia yksiköitä.
- **Varallisuus:** käsillä olevan varaston vertailuarvo. Ei lasketa
  mukaan taitoja, verkostosuhteita tai varastoon sisältyvää likviditeettietua.
- **Tulovastine:** kulutuksen arvo + loppuvaraston ja alkuvaraston
  määrien erotuksen arvo samoilla painoilla. Tarkista myös toista
  kautta: tuotanto + saadut nettomäärät − luovutetut bruttomäärät
  − pilaantuminen. Vaihtohävikkiä ei vähennetä uudelleen. Päämitta
  käyttää jakson yhteisiä tuotekohtaisia vertailuhintoja molemmin puolin.
  Tarkista herkkyys kiinteillä painoilla. Käytetty paino ei ole
  toimijan käsitys arvosta eikä markkinoilla saatavissa oleva ostovoima.
  Luku voi olla negatiivinen; älä nollaa, siirrä jakaumaa, laske
  tavallista Giniä negatiivisilla arvoilla tai jätä tappiollisia pois.
  Raportoi mediaani, jakauman päät ja negatiivisten osuus.
- **Ajallinen sijainti:** ryhmät ensimmäisestä viimeiseen viidennekseen.
  Tarkista raakaero sekä vakioi alun tuotekohtaiset lahjakkuudet.
  [Vuoropaikka](scripts/price_turn_position.py). Ei vielä syyvaikutus.

### Ristiinkoe ennen tulosten katsomista

Aiemmista kehityskokeista tiedetään, että puskurin mitta muuttaa
jakaumaa paljon. Siksi tutkimuskohteiksi valitaan kaksi tarkoituksella
erilaista tapausta, ei voittajaa. Samat tarkat varastot ja hintasäännöt.
**buffer-hold:** korotus vaatii nykyisen korin jälleenhankintaan
suhteutetun työaikapuskurin. **stocked-hold:** myös lisävarmuuden saa
kattaa jo hankituilla tavaroilla, ja korottamatta jättäminen voi
tarkoittaa ennallaan jatkamista. Nämä eivät ole yhden ehdon
koepari. Väliehdot erotetaan erillisessä
[puskurivertailussa](PRIVATE_BUDGET_CHECKS.md). Molemmissa välittäjän
ostorajaa ei nosteta, kun ostoja on myyntiä enemmän
ja samaan rooliin jäävällä on ylijäämää.

1. Pidetään henkilöiden järjestys, perustarpeet, ensimmäinen varasto,
   3 000/30/100, kaikki kontaktipaikat, 500 kierrosta. Satunnaisesti
   saatu kyky on erillinen mistä tahansa myöhemmin hankitusta taidosta.
   Arvotaan alun lahjakkuudet ja ensimmäisten 40 kierroksen uusien
   kontaktien ehdotukset toisistaan riippumatta. Kaksi arvontaa
   kumpaankin tekijään ja kaikki neljä yhdistelmää. Kierroksesta 41
   yhteinen satunnaislukujen lähde ryhmän sisällä. Mahdottoman ehdokkaan
   tilalle voi tulla seuraava ehdokas, sillä toteutunut verkosto
   on jo eri. Ei aseteta yhteisiä hintoja tai toteutuneita kontakteja.
2. Ennalta valitut parit 2129/2131, 2141/2143, 2153/2161. Parin
   ensimmäinen siemen määrää myöhemmän yhteisen ehdotusvirran.
   Vertaa pareittain samaa henkilöä, ei eri kokoonpanojen huippuryhmiä
   toisiinsa. Kokonainen simuloitu talous on yksi toisto. Neljän
   yhdistelmän keskiarvoerot eivät määrää yksilöiden voittajia.
3. Tarkista 1–40, 41–100, 101–200, 201–300, 301–400 ja 401–500.
   Laske kuinka paljon saman henkilön tulos, suhteellinen asema ja
   kuuluminen ylimpään tai alimpaan kymmenykseen muuttuvat, kun
   vain yksi arvonta vaihtuu. Raportoi yhteisvaikutus erikseen.
   Lahjakkuusarvonnan muutos muuttaa myös kumppanien taitoja;
   se ei ole oman lahjakkuuden yksilövaikutus. Muuttuneet tulokset
   yksin kertovat polkuherkkyydestä, eivät hyvän sijainnin tuotosta.
4. Erikseen: selittääkö ennakolta tarjoutunut verkosto tai toteutunut
   kauppaverkosto myöhempää menestystä yli oman alkulahjakkuuden
   ja aiemman menestyksen? Erottele kontaktit, kauppakumppanien
   lukumäärä, kaupan määrä, kumppanien monipuolisuus ja paikallinen
   päällekkäisyys. Testaa ennustetta eri talouksissa, ei samalla
   aineistolla, jolla kertoimet arvioidaan. Jäädytä verkosto ja
   luokitus ennen vastetta. Edeltävä verkosto on jo endogeeninen.
   Tunnista myös, jos tasaisempi jakauma katkaisee oppimisen
   tai jos epätasaisempi tuottaa perusteetonta pysyvyyttä.
5. Jos vuoropaikka näyttää olennaiselta, jatkokoe on alkujärjestyksen
   peilaus siten, että henkilön lahjakkuudet ja tuttavuusarvonnan
   henkilötunnisteet säilyvät. Pelkkä rivien uudelleennumerointi
   muuttaisi tässä myös arvontoja. Ei kaikkien yhtäaikaista selvitystä.

### Tuotekohtainen työnjako

Katso [keräilyn, tukun ja loppujakelun erillinen suunnitelma](DISTRIBUTION_CHAINS.md).
Paikallisen verkoston ylittävän työnjaon näyttö vaatii toteutuneita
toimituksia eikä pelkkää laskennallista kapasiteettia. Sama henkilö voi
olla yhden tuotteen kerääjä ja toisen loppukäyttäjä. Tunnista tehtävä
ensin kulutetuista määristä, ei henkilökohtaisesta menestyksestä.

### Ennakkotarkennukset ennen ristiinkokeen tuloksia

Erota satunnaisen **mahdollisuuden suunta** pelkästä polkuherkkyydestä.

- Laske jokaisen aloittajan ensimmäinen arvonta ajalta 1–40 samoilla
  henkilötunnisteilla. Mittaa vastaanottajalle tarjoutuneiden erilaisten
  muiden ihmisten määrää ja heidän erikoistaipumustensa täydentävyyttä.
  Oma osuma ei ole ehdotus. Mahdottoman aiemman kontaktin uusinta ei
  kasvata erilaisten ehdottajien lukua. Toteutuneeseen verkostoon
  perustuvia uusinta-arvontoja ei käytetä lähtömittariin.
- Vertaa samalla henkilöllä kahta ehdotusvirtaa samoilla alkutaidoilla
  ja samalla vuoropaikalla. Paljonko kymmenen erilaista lisäehdottajaa
  vastaa muutoksena toteutuneiden eri kumppanien määrässä (1–40, 41–100)
  ja myöhemmässä elintaso-, tulo- tai kiinteän korin järjestysasemassa?
  Näytä myös aiemman määrän suunta, kun täydentävyys pidetään samana.
  Täydentävyydestä esitetään rinnalla tulos yhden keskihajonnan erolle.
  Käytä samoja kahden maailman erotuksia ja vakiotermiä. Yksilön
  sijoitus annetaan sadalla kerrottuna, sijamuutos prosenttipisteinä.
  Varhaisen aseman ja hakijoiden määrän yhteys ei riitä osoittamaan,
  että yhteys säilyy 401–500. Henkilön oma mahdollisuus ei ole ainoa
  muuttuva asia: muiden kontaktit ja kaupat muuttuvat myös. Tämä ei ole
  suora vaikutus yhden lisäkontaktin hankkimisesta.
- Toinen kysymys koskee toteutuneita kumppaneita. Rajaa henkilöistä
  erikseen pois alkukauden (1–40) oma ylin kymmenesosa. Selittääkö
  hänen myöhempiä sijoituksiaan 41–100 tehtyjen vaihtojen osuus tuon
  alkukauden kärjen kanssa? Ennusteen kohde on 101–200 ja 401–500.
  Oikaise ensin synnynnäiset taidot ja vuoropaikka, sitten aiempi
  oma asema, kauppamäärä ja verkostorakenne. Henkilön oma asema
  41–100 voi jo välittää vaikutusta: viimeinen vakiointi on lisätiedon
  testi, ei kokonaisvaikutus. Käytä erikseen vastaavaa alinta
  kymmenystä. Ei valintaa tulevasta asemasta.
- Saman vuorojärjestyksen ero mitataan viimeisen ja ensimmäisen
  henkilötunnusviidenneksen erotuksena. Puolikas erotuksen muutoksesta
  kahden vastakkaisen järjestyksen välillä mittaa vaihtuvaa osaa,
  niiden keskiarvo paikalleen jäävää osaa. Molemmissa pidetään
  alkuarvonnat, tunnisteet ja kaikki viisi vaihetta. Kontaktin
  saatavuus kesken kierroksen voi riippua vuorosta.
- Ilmoita siemenparien vaihteluväli, ei 3 000 keskenään riippumattoman
  ihmisen p-arvoja. Vahvistava ennuste arvioidaan aina muilla
  siemenpareilla opetetulla mallilla. Tuloilla tarkoitetaan jäljempänä
  nimenomaan laskennallista tulovastinetta, ei rahapalkkaa.

## Ristiinkokeen tulos 24.12.2026

**Aiemmat tuttavuudet muuttavat sitä, kuka pärjää. Runsaampi määrä
satunnaisia mahdollisuuksia ei kuitenkaan tarkoita pysyvää etua.**
Lisäksi jonon alkupään henkilöt pärjäsivät loppuvaiheessa hieman
paremmin. Heidän koko etumatkaansa ei saa kirjata lahjakkuuden,
hyvän kaveripiirin tai kauppiastaidon ansioksi.

[Kooste siemenpareittain](experiment_results/price_network_summary.json),
[ristiinajot ja peilaus](experiment_results/price_network.json),
[suunta ja ennusteet](experiment_results/price_network_direction.json).
Yllä määritelty 3 000/30/100, 24 × 500 kierrosta, 863 964 647 kauppaa.
Järjestyksen tarkistuksessa lisäksi 6 × 500, 215 158 157 kauppaa.
Tavallisten ajojen 1 080 kierrokselle löytyi myös aiempi identtinen
päätöshistoria (2 × 500 ja 2 × 40). Tämä ei tarkoita 1 080 uutta
riippumatonta koetta. Aineistossa tarkistettiin henkilö- ja tuotekohtainen
tavaratase jokaisella kierroksella. Suurin poikkeama alle 11,34 % **sallitusta
liukulukupoikkeamasta**, ei 11,34 % tavarasta. [Henkilötilit](scripts/price_network_accounts.py).
[Peilaustarkistus](experiment_results/price_audit_mirror.json) vertasi
kaikkia yrityksiä ja kauppoja, tilatauluja ja raporttia täydelliseen
hakuun kummankin jonon **sisällä** kahdesta kypsästä tilasta ja pienestä
mallista. [Erilliskirjasto ilman peilausta](experiment_results/price_bench_mirror_off.json)
säilytti tavalliset tulokset. Varsinaisen kokeen jälkeen korjattiin
raportinlukijan palautusarvojen purku, ei jälkiä, koeasetelmaa tai mallia.

### Jakauman leveys ja pysyvyys ovat eri asioita

Kierrokset 401–500. Ensin **kunkin ihmisen keskiarvo** sadalta kierrokselta,
sitten henkilöiden jakauma, sitten talouksien ja siemenparien keskiarvo.
Ei yhden kierroksen mittari eikä keskimääräinen päiväkohtainen Gini.
A = aikapuskuri, V = myös tavaralla katettava puskuri.

| Havainto | A | V |
|---|---:|---:|
| Elintason keskiarvo | 12,94 | 23,43 |
| 10. prosenttipiste / mediaani / 90. prosenttipiste | 5,89 / 12,55 / 20,20 | 3,55 / 10,64 / 53,14 |
| Elintason Gini / ylimmän kymmenyksen osuus | 0,249 / 16,6 % | 0,601 / 48,5 % |
| Kiinteän alkuperäiskorin mediaani / Gini | 1,407 / 0,080 | 1,140 / 0,157 |
| Parhaan oman valmistusnopeuden mediaani / 90. prosenttipiste | 31,97 / 81,08 | 23,96 / 171,66 |
| Varastovarallisuuden Gini | 0,422 | 0,588 |
| Tulovastineen 10. prosenttipiste / mediaani / 90. prosenttipiste | 3 549 / 6 450 / 10 644 | 2 197 / 3 606 / 11 437 |
| Tulovastineen ja elintason järjestyskorrelaatio | 0,979 | 0,900 |
| Elintason järjestyskorrelaatio 101–200 vastaan 401–500 | 0,438 | 0,253 |
| Pysyi omassa ylimmässä / alimmassa elintasokymmenyksessä | 28,1 / 27,7 % | 20,8 / 27,8 % |
| Pysyi tulovastineella ylimmässä / alimmassa kymmenyksessä | 26,4 / 26,8 % | 19,7 / 22,6 % |

Tulovastineessa varaston muutos arvostetaan kullakin kierroksella samoilla
tuotepainoilla kuin kulutus. Hinnat eivät ole rahayksikkö, eikä eri
talouksien keskitasoja voi pitää ostovoimapareina. Varastopuskurilla
0,114 %:lla tulovastine oli sadan kierroksen keskiarvonakin negatiivinen
(parit 0,058–0,175 %); ei tavallista Giniä tähän vertailuun. **V:n 48,5 %
ei ole tulo- eikä tuotanto-osuus.** Pysyvyys ylittää molemmilla
riippumattomien kymmenysten 10 %:n vertailun. V:ssä on suurempi hajonta
mutta pienempi aseman pysyvyys erityisesti kärjessä. A:ssa oppiminen ei
ole pysähtynyt: tyypillinen paras oma valmistusnopeus ylittää V:n, vaikka
erittäin tehokkaiden tulos jää sitä pienemmäksi. Tästä ei voi ratkaista
kumman yksilöllinen päätössääntö on parempi.

### Samat ihmiset, eri alkupolku

Sijoitusasteikko 0–100, kukin talous erikseen. Vaihdettiin vain ensimmäisiä
ehdotusarvontoja tai vain alkukykyjen arvontaa. Vertailuikkuna 401–500.
Suluissa kolmen siemenparin vaihteluväli, ei luottamusväli.

| Elintasosijoitus | A | V |
|---|---:|---:|
| Keskimääräinen itseisarvomuutos, kontaktit | 26,07 (25,89–26,33) | 28,09 (27,85–28,39) |
| Sama, alkutaidot | 33,04 (32,72–33,41) | 32,76 (32,44–33,17) |
| Vähintään 25 pisteen muutos, kontaktit | 43,75 % | 47,79 % |
| Säilyi ylimmässä / alimmassa kymmenyksessä, kontaktit | 32,67 / 29,17 % | 19,39 / 28,94 % |
| Säilyi ylimmässä / alimmassa kymmenyksessä, alkutaidot | 10,67 / 9,56 % | 9,78 / 11,78 % |
| Muuntelun ositus: alkutaidot / kontaktit / yhteisvaikutus | 49,43 / 25,49 / 25,09 % | 44,88 / 28,42 / 26,70 % |

[Nelikentän hajotelma](scripts/price_network_stats.py) osittaa saman
henkilön sijoituksen vaihtelua neljän laskentamaailman välillä. Se
**ei** jaa väestön tuloeroja synnynnäiseen ja hankittuun osuuteen.
Kaikkien muidenkin ihmisten taidot tai kontaktit vaihtuivat samalla.
Eri tilanteissa sama taito ei saa samanlaisia mahdollisuuksia.
Tulovastineen sijoitus muuttui kontaktiarvonnan myötä 26,74/29,26
pistettä, kiinteä kori 26,08/28,11. Päätelmä ei riipu pelkästään
elastisen korin mittaustavasta.

### Määrä, asema ja kumppanit

Kymmenen eri alkuehdottajaa enemmän saman henkilön kahden polun
erotuksessa, ehdottajien osaamisen täydentävyys vakioituna:

| Mitä tuli lisää? | A | V |
|---|---:|---:|
| Todellisia eri kauppakumppaneita 1–40 | 5,36 (5,23–5,47) | 4,52 (4,17–4,91) |
| Todellisia eri kauppakumppaneita 41–100 | 4,08 (4,04–4,16) | 3,82 (2,50–4,88) |
| Elintason sijoituspisteitä 41–100 | 3,95 (3,80–4,09) | 3,26 (2,80–3,86) |
| Sama 101–200 | 1,66 (1,43–1,80) | 1,30 (0,71–2,37) |
| Sama 401–500 | 0,45 (0,06–0,94) | −0,07 (−0,29–0,32) |
| Tulovastineen sijoituspisteitä 401–500 | 0,55 (0,20–1,17) | −0,13 (−0,41–0,28) |

Vastaava muutos täydentävyydessä (yksi erotuksen keskihajonta,
määrä vakiona) liittyi 41–100 sijoitukseen +1,26/+0,81, lopussa
+0,18/−0,43 pistettä. Lyhyen ajan mahdollisuus on eri asia kuin
jälkikäteen havaittu pysyvä menestys. Uusien arvontojen lähde on
kierroksesta 41 sama parin sisällä, jo syntyneet tuttavuudet ja
kaupankäynti eivät ole. Ei eristetty yhden lisäkaverin vaikutus.

**Ennuste erillisissä talouksissa.** Alla sijoituksen selitysaste
prosentteina jätettäessä kokonainen siemenpari kerrallaan pois opetuksesta.
Kunkin sarakkeen tiedot sisältävät edeltävät; lisäys on järjestysriippuvainen.

| Elintaso | Alkutaidot ja vuoroviidennes | + raaka-arvonnat | + oma historia 1–100 | + verkoston koko, kauppamäärä ja toimettomuus | + keskittyminen ja täydentävyys | + sulkeutuneisuus ja epäsuora päällekkäisyys | + aiempi kumppanitaso |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 101–200 | 16,33 | 16,45 | 61,69 | 63,05 | 63,43 | 63,44 | 63,52 |
| V 101–200 | 18,44 | 18,51 | 45,65 | 49,12 | 51,10 | 51,18 | 51,22 |
| A 401–500 | 26,16 | 26,18 | 33,11 | 33,83 | 33,90 | 33,91 | 33,88 |
| V 401–500 | 18,50 | 18,49 | 20,36 | 20,71 | 20,98 | 21,00 | 20,97 |

Burtin rajoittuneisuuden ja myöhemmän elintason raaka yhteys on
vahva (101–200: järjestyskorrelaatio −0,559/−0,604). Suoran
kauppakeskittymän yhteys on lähes sama (−0,560/−0,604).
Epäsuora päällekkäisyys ja tuttavien keskinäiset yhteydet lisäävät
ennustetta enää 0,012/0,081 prosenttiyksikköä ja lopussa 0,004/0,022.
Pääosa signaalista on siis jo suorissa suhteissa, ei näyttöä suuresta
erillisestä rakenteellisten aukkojen edusta tässä testissä.
Paino on vaihtojen lukumäärä, ei arvo. Kyse on koko vaihtoverkosta,
ei pelkästään tietyn tuotteen ammattimaisista välittäjistä.

**Menestyvien naapurit.** Lähes kaikki alun omaan kärkeen kuulumattomat
kauppaa tehneet vaihtavat jonkun alkuvaiheen huippukymmenykseen kuuluneen
kanssa 41–100 (A noin 100 %, V 98,2 %). Siksi vertailtiin osuutta
kaupoista. Kun kärjen kanssa tehty osuus on 10 prosenttiyksikköä
suurempi, erot myöhemmässä omassa elintasosijoituksessa:

| Aiempi kumppaniryhmä ja kohde | Ei oikaisua | Alkuasetelma | + oma tilanne 1–40 | Omat tiedot ja verkosto 1–100 |
|---|---:|---:|---:|---:|
| A, ylin, 101–200 | +0,72 | −0,08 | −0,80 | −0,79 |
| V, ylin, 101–200 | +8,24 | +6,17 | +2,80 | +0,26 |
| A, alin, 101–200 | +14,76 | +11,68 | +8,01 | +1,62 |
| V, alin, 101–200 | −2,05 | −1,79 | +0,34 | +0,72 |
| A, ylin, 401–500 | +0,89 | −0,02 | −0,08 | −0,25 |
| V, ylin, 401–500 | +1,48 | −0,51 | −0,18 | +0,02 |

Ryhmät määrätty aikavälillä 1–40. Kukin rivi rajaa tarkasteltavasta
väestöstä pois vain kyseisen ryhmän omat jäsenet. Ensimmäinen oikaisu
sisältää myös raaka-arvonnat; toinen oman varhaisen verkoston. Viimeinen
kattaa jo mahdollisen hyötyjakson ja voi siksi poistaa todellisen
välillisen vaikutuksen. V:ssä järjestyksellä on väliä: ennen
kumppanijaksoa jää +2,80 (2,59–2,96), jakson jälkeen +0,26
(−0,01–0,40). Lisätieto kärjen osuudesta ei tällöin vähennä
ennustevirhettä luotettavasti muissa talouksissa. A:ssa alkuvaiheen
heikoimpien kanssa käytävän kaupan signaali on päinvastoin vahva.
Mahdollisia syitä ovat ostajien palveleminen, hankinta, valikoituminen
tai painottuminen eri vaiheessa oleviin toimijoihin. Ei tulonsiirron
tai kumpaankaan suuntaan tapahtuvan kausaalisen vaikutuksen osoitus.

### Vuoropaikan vaihtuva osa

Viimeinen miinus ensimmäinen tunnisteviidennes; sama ihmisten ryhmittely
kummassakin järjestyksessä. Alkutaidot oikaistu. Kummallekin säännölle
kolme peilausta, ei 12.

| Sijoituspisteinä 401–500 | Tavallinen | Peilattu | Järjestyksen mukana vaihtuva puoliero |
|---|---:|---:|---:|
| Elintaso A | −5,51 | +3,85 | −4,68 (−6,15…−3,22) |
| Elintaso V | −2,34 | +1,70 | −2,02 (−2,95…−1,35) |
| Tulovastine A | −5,14 | +3,75 | −4,45 (−5,89…−3,12) |
| Tulovastine V | −1,31 | +0,54 | −0,93 (−1,55…+0,23) |
| Määräpainoinen tulovastine A | −5,35 | +3,84 | −4,60 (−6,11…−3,26) |
| Määräpainoinen tulovastine V | −2,29 | +1,50 | −1,90 (−2,80…−1,02) |

Alussa 1–40 merkki on toinen: elintason puoliero +1,42/+1,13.
Tämä ei ole vakiomääräinen vuorobonus vaan järjestyksen, alkuvaiheen
ja syntyvän kaupan yhteistulos. Peilaus vaihtaa myös jokaisen
edeltäjän, seuraajan sekä uusien tuttavuuksien ajoituksen.
Kaikki muistierot eivät ole virheitä. Täydet omien vuorojen väliset
myynnit ja ostot luetaan [henkilökohtaisesta muistista](native/legacy_search/src/personal_prices.rs).
Puskurisäännöt eivät myöskään käytä vanhaa osittaisen kalenterimyynnin
kasvua ylijäämän tulona. Yhteinen kysyntäkori päivittyy silti kaikkien
vuorojen jälkeen. Tämän rajan ajoitus, käynnistys ja aiemman polun
pysyvyys on erotettava toisistaan ennen muutosesitystä.

### Aloituskohdan erottelukoe, 24.12. ennen siirtokokeita

Arvonta tarjoaa toisen henkilön listalle ensin omaa tuttavuutta.
Jonon lopussa voi siksi olla ensimmäisellä kierroksella mahdollisuuksia,
joita alussa ei vielä ollut. Myöhemmin jokaiselle tulee vastapuolten
vaihtoja myös oman edellisen vuoron ja seuraavan vuoron välillä.
Peilaus ei erota, jääkö alun etu elämään, vai onko nykyisellä
vuoropaikalla edelleen väliä.

Pidä sama 3 000/30/100, molemmat säännöt, 2129, 2141 ja 2153 ja 500
kierrosta. Aiemman nelikon ensimmäinen vertailutalous, ei valintaa
tulosten mukaan. Ei jonoa kääntämällä vaan siirtämällä ensimmäiseksi
tunniste 1 500. Järjestys siis 1 500…2 999, 0…1 499, samat viisi
vaihetta, sama seuraaja myös kierroksen vaihtuessa. Sama tunniste,
kaikki kontaktipaikat ja oma arvontavirta. Kukaan ei jää väliin.
Vain tutkimuskirjasto. Tavallisen uusinnan on vastattava alkuperäistä
koko matkan. Tarkista täydellistä hakua vastaan molemmissa asennoissa
myös siirron molemmat reunat, ennen pitkiä ajoja.

| Milloin kierroksen aloituskohta on toinen? | Kysymys |
|---|---|
| Ei koskaan | Vertailu |
| 1–500 | Pysyvän jonopaikan ja koko aiemman polun yhteistulos |
| 1–40 | Jääkö alun sijaintietua, kun nykyinen paikka on sama? |
| 41–500 | Muuttuuko etu, kun alku pidetään täsmälleen samana? |
| 401–500 | Sama kysymys kypsässä taloudessa |
| Vain 401 | Heijastuuko yhden vuoron ajoitusero pitkälle? |

Jokaisella kierroksella on sama henkilökohtainen aikabudjetti.
Siirron kohdalla puolet henkilöistä odottaa 1,5 kierrosta, puolet
0,5 kierrosta. Tämä koskee välissä vuoronsa käyvien muiden ihmisten
määrää, ei mallin työaikaa. Kertasiirrossa takaisin syntyy toinen
siirtymä. Ei kuvata sitä puhtaana yhden kierroksen käsittelynä.
Pysyvästi eri kohdasta aloitettu talous välttää siirtymän.

Mittaa tunnisteiden 0–1499 miinus 1500–2999 keskimääräinen sijoitus
0–100 elintasossa, kiinteässä korissa, tulovastineessa, taidoissa ja
kaupoissa. Etu puoli kierrosta aiemmasta vuorosta on **puolikas
ryhmäeron muutoksesta**. Ensisijainen kohde on 401–500 elintasossa.
Nelikentässä lähtökohta ja myöhempi kohta vaikuttavat kumpikin kahdessa
vertailussa. Ilmoita myös niiden yhteisvaikutus ja vertailu samoihin
henkilöihin, ei pelkkää ryhmäeroa. Polku voi muuttua ilman suunnattua
etua. Tarkista, onko eri aloituksen yhteydessä myös koko talouden
keskiarvo, mediaani tai Gini muuttunut. Erittele ensimmäinen kierros,
kierrokset 2–10 ja 11–40 sekä siirtymät 41 ja 401 vastaavasti.
Verrataan myös oma-aloitteisia ja muiden aloittamia kauppoja,
tavoitetta ja oppimista. Ei valita voittavaa järjestystä.

Siirto ei muuta kulloinkin julkaistavan kulttuurikorin sääntöä,
mutta muuttaa henkilöiden paikkaa suhteessa julkaisuhetkeen,
tavaroiden ikään ja ensimmäisiin tuttavuuksiin. Koe **ei yksinään**
tunnista mahdollista yhteisen kysynnän, tiedon päivittymisen,
kauppojen ajoituksen tai esikuvien vaikutusta. Suunnattu järjestysetu
on syy lisätutkimukseen, ei peruste tasata tuloksia suoraan.

### Aloituskoe: pysyvä järjestysero ja yksilön polku

[Kuusi aikataulua](experiment_results/price_clock.json) ja
[täyden haun tarkistus](experiment_results/price_clock_audit.json).
Kuudessa siemen–sääntöyhdistelmässä yhteensä 12 714 toteutettua
kierrosta ja 927 448 878 vaihtoa. Kunkin yhteinen alku laskettiin
vain kerran. Kaikki kuusi tavallista järjestystä toistivat alkuperäiset
500 kierrosta. **Kolme siementä sääntöä kohti**. Alla vaihteluvälit
ovat pienin ja suurin siemenkohtainen estimaatti, eivät luottamusvälejä.

Tässä merkki toisin päin kuin edellisessä peilaustestissä: positiivinen
= etu aikaisemmasta vuorosta. D on ryhmien (tunnisteet 0–1499 miinus
1500–2999) välinen ero keskimääräisessä henkilösijoituksessa.
Merkitään D:tä tavallisessa C, vain alussa siirretyssä B, vain
myöhemmin siirretyssä L ja koko ajan siirretyssä S. Kierrokset 401–500:

| Elintasosijoitus, pistettä | Aikapuskuri A | Varastopuskuri V |
|---|---:|---:|
| 1–40 aloituskohdan osuus (C+L−B−S)/4 | −0,49 (−1,02…−0,11) | +0,03 (−0,34…+0,52) |
| 41–500 kohdan osuus (C+B−L−S)/4 | +2,71 (2,54…2,93) | +1,30 (1,20…1,38) |
| Yhteisvaikutus (C−B−L+S)/4 | +0,45 | −0,67 |
| Koko ajan eri kohta (C−S)/2 | +2,23 (1,66…2,81) | +1,33 (0,86…1,90) |
| Sama alku 400 asti, sitten toinen paikka M: (C−M)/2 | +1,41 (1,30…1,56) | +0,88 (0,67…1,15) |
| Vain 401 siirretty P: (C−P)/2 | −0,12 (−0,29…0,04) | −0,07 (−0,34…0,17) |
| Sama siirtymä, eri jatko (P−M)/2 | +1,54 (1,50…1,59) | +0,95 (0,70…1,16) |

Pysyvässä vertailussa ero 1–40 oli −0,53 ja −0,77, mutta 51–100
jo +2,75 ja +0,99. 401–500 vastaava ero kiinteän korin
sijoituksessa +2,23/+1,29, tulovastineessa +2,03/+0,62,
tuotannossa +2,84/+0,29, varastoarvossa +3,96/+2,41,
välityksessä +3,24/+2,75 ja taidossa +0,19/−0,28.
Elintasoero tasoyksiköissä +0,41/+0,66. Sijoituspiste
ei ole prosenttimuutos elintasossa.

**Kaupat ennen elintasoa.** Ensimmäisellä siirtymäkierroksella 401
(C−M)/2 oli jo +6,15/+2,64 itse aloitettua kauppaa mutta
−0,35/−0,10 elintason sijoituspistettä. Pysyvän ja hetkellisen
siirron ero (P−M)/2 elintasosijoituksessa oli 402–410 vielä
−0,09/−0,11, 411–450 +0,95/+0,65 ja 451–500
**+2,20 (2,04…2,41) ja +1,25 (0,89…1,44)**. Koko ajan
eri aloituskohdan vertailussa 401–500 itse aloitettujen kauppojen
etu oli +7,12/+3,37 vaihtoa henkilöä ja kierrosta kohti (koko
väestön keskiarvo noin 26,01/21,47), vastapuolena +0,40/+0,79.
Pelkkä saman kalenterikierroksen ennen/jälkeen-jako on altis
mittausrajan siirtymiselle. Itse aloitetut kaupat eivät jakaudu
tällä tavoin kahdelle kierrokselle.

**Kuka menestyy vs. kuinka epätasainen jakauma on?** Kierroksilla
451–500 yhdenkin kierroksen siirron jälkeen henkilöiden keskimääräinen
itseisarvoinen sijoitusero C:hen oli 11,21/18,73 pistettä. Pidemmässä
siirrossa vastaavasti 11,80/18,98. Vain alussa eri järjestys B tuotti
401–500 jopa 26,02/27,83 pisteen henkilökohtaisen eron. Silti kaikkien
kuuden aikataulun siemenkeskiarvojen ääripäät 401–500 ovat:

| Mittari | A | V |
|---|---:|---:|
| Keskimääräinen elintaso | 12,90…13,02 | 22,68…23,55 |
| Mediaanielintaso | 12,58…12,75 | 10,46…10,73 |
| Elintason Gini | 0,247…0,252 | 0,593…0,604 |

Tässä kokeessa jonopaikka muuttaa järjestelmällisesti mahdollisuuksia,
mutta ei selitä sääntöjen suurta jakaumaeroa. Polku vaikuttaa paljon
siihen, **ketkä** päätyvät ylös tai alas. Kumpikaan jakauma ei ole
tällä perusteella tavoite tai virhe. Emme vielä tiedä, onko etu
taloudellista ajoitusta vai kalenterirajalla muuttuvaa tilaa.
Seuraava tekninen tarkistus on selvittää, mitkä päätösten lukemat
tiedot muuttuvat kierroksen vaihtuessa ja mitkä henkilön oman
vuoron jälkeen. Pelkkä henkilötunnisteiden sekoittaminen peittäisi
syyn, joten järjestystä ei muutettu tuotantoon.

### Ennakkorajaus: muuttuuko vuoroetu ilman korin julkaisua?

A/B-testi vain erillisellä tutkimuskirjastolla, ei oletusmalliin.
Samat kuusi henkilö- ja verkostohistoriaa 400 asti. Kummankin
vuorojärjestyksen ensimmäinen kierros 401 on nykyinen. Sen jälkeen
vaihdetaan vain markkinoilta havaittua yhteistä joustavan lisäkorin
vektoria seuraavalle kierrokselle: tavallinen päivitys tai koko
lopun sama 401:lle saatu vektori. Myös vakioidussa vaihtoehdossa
markkinahinnat, roolit, henkilökohtaiset tavoitteet, varastot, taidot
ja kontaktit elävät. Perustarpeita ei vakioida uudelleen, eikä
käytetä tulevia hintoja. Henkilöt lasketaan järjestyksessä kuten aina.
Tätä äärikontrollia ei ehdoteta talouden uudeksi mekanismiksi.

Vertaa samoissa oksissa C (tavallinen), M (puolen kierroksen siirto
401–500), P (siirto vain 401). Toista todellinen alku ja vertaa
tilastoja 401:stä tavallisen kokeen aineistoon. Tarkista muokatun
syötteen ensimmäinen ero täydellisellä haulla. Ensisijainen:
(P−M)/2, henkilöiden elintasojärjestyksen puoliskoero ja itse
aloitettujen kauppojen määrä, 451–500. Myös (C−M)/2 sekä C:n ja
P:n ero, muut jaksot ja muutokset edellisen kokeen vastaaviin
eroihin. Kolme siementä sääntöä kohti. Lisäksi samassa avaustilassa
pelkän päivityksen avaamien ja sulkemien myynti- ja vastaanottorajojen
lukumäärä. Muuttunut kelpoisuusehto ei ole vielä kauppa.
Jos etu katoaa, se on näyttöä päivityksen kokonaisvaikutuksesta tässä
vertailussa, ei todistus siitä, että nimenomaan tiedon julkaisuajankohta
yksin riittää: vakiointi poistaa myös suhteellisten tarpeiden muutoksen.
Jos etu säilyy, etsi muita vaiherajoja tai verkoston polkuriippuvuutta.

### Yhtäaikainen korin muutos ja jonopaikka 24.12.2026

[Kuusi siemen–sääntöyhdistelmää](experiment_results/price_clock_basket.json) |
[Toisto](scripts/price_clock_basket.py). Vertailujaksot 451–500;
netto (P−M)/2, molemmilla sama järjestys ja historia kierrokselle
401 saakka. Suluissa kolmen siemenen pienin ja suurin arvo,
ei luottamusväli. Palaava järjestys P ja pysyvästi siirtynyt M eroavat
vain siinä, missä kohtaa agenttijonoa seuraava kierros alkaa.

| Ensimmäisen puoliskon etu | Tavallinen A | Vakioitu A | Tavallinen V | Vakioitu V |
|---|---:|---:|---:|---:|
| Itse aloitettuja kauppoja / henkilö / kierros | +7,22 | +0,12 | +3,27 | −0,05 |
| Elintason sijoituspisteitä | +2,20 (2,04…2,41) | +0,04 (−0,01…0,08) | +1,25 (0,89…1,44) | −0,003 (−0,28…0,33) |
| Elintason kertoimessa | +0,43 | +0,008 | +0,33 | +0,12 |
| Kiinteän korin sijoituspisteitä | +2,19 | +0,04 | +1,28 | −0,01 |

Vaikutus itse aloitettuihin kauppoihin näkyi heti kierroksella
402: +6,08/+2,98 tavallisesti mutta −0,63/−0,50 vakioituna (A/V).
Elintaso reagoi vasta myöhemmin. Tavallisen ja vakioidun välinen ero
elintasosijoituksessa oli samansuuntainen kaikilla kuudella:
A 2,05…2,37 ja V 1,09…1,50 pistettä jakson lopussa.
V:n elintason **yksikköeron** muutos vaihteli −0,41…+0,77.
Sijamuutos on vankempi havainto kuin keskiarvon ero.

Mikromekanismi, tavallinen C, sama tila kierroksen 401 lopussa:
koko joustavan lisäkorin muutosten itseisarvojen summa suhteessa
entiseen oli vain 0,81 % / 0,99 %. Silti 90 000 henkilö–tuoteparissa
pelkkä korin vaihto avasi keskimäärin 7 746 / 6 248 myyntiehtoa ja
7 804 / 3 563 vastaanottoehtoa. Sulkeutui vastaavasti 179 / 51 ja
107 / 201. Monet varastot ovat aivan oman käyttörajan tuntumassa.
Yhden tavaran lisäys ja toisen vähennys voivat avata molemmille
osapuolille odottamattoman vaihtotilan. Mainitut ehdot eivät ole
kauppoja: tarvitaan vielä vastapuoli, molemmat tavarat ja hinnat.

**Vakiointia ei pidä ottaa tuotantoon.** Se poistaa myös joustavan
korin sopeutumista. C:n henkilötason 50 kierroksen keskiarvojen
elintason Gini 0,252 → 0,248 (A) / 0,650 → 0,608 (V);
keskiarvo 13,20 → 12,84 / 24,71 → 20,43 ja mediaani
13,17 → 13,16 / 9,16 → 8,99. Erot eivät pääosin katoa.
Ero vaihtoehtojen välillä ei ole todiste siitä, mikä eriarvoisuus
olisi oikea. Koe paikallistaa vuoroedun edellytyksen, ei vielä erota
ajoitusta muuttuneista suhteellisista tarpeista. Tarkistuksissa
toistettiin 173 097 908 aiempaa kauppaa ja mitattiin 110 213 856
kauppaa eri jatkoissa (mukaan lukien yhteinen aloituskierros).
Ensimmäinen muokattu kierros 402 tarkistettiin täydellisellä haulla.

### Ajoituksen erottaminen ennen omaan vuoroon sidottua koetta

Pidetään perustarve ja joustavan lisäkorin päivityskaava sekä 100
kaveria. Käytetään samoja kuutta tilaa kierrokselta 400 ja kolmea
aloituskohtakulkua C, P ja M. Kierros 401 kaikissa kuten vertailussa.
Kierroksilla 402–500 aiemmin vuoronsa päättänyt vastapuoli pitää
edellisellä vuorollaan käyttämänsä tarverajan, kunnes hänen seuraava
oma vuoronsa alkaa. Hän ei lupaa eikä pidätä tavaraa vielä
käsittelemättömän muutoksen perusteella. Oma kulutus, hintapäätökset,
tavoite ja seuraava vuoro käyttävät aina viimeisintä julkaistua koria.
Ei muutosta myyntihintaan, luottamukseen, järjestykseen tai varaston
kirjaukseen. Alkuperäisen vuoron ehtojen palautumista ei päätellä
hintojen tai roolien perusteella.

1. Toista kunkin alkuperäisen haaran korisarja. Varmista alkuperäisen
   ajoituksen kaupat, roolit sisältävä lopputila kahden haun välillä
   tarkistuspisteessä ja toista arkistoidut havainnot. Anna samat
   valmiit korit toistamiseen siten, että niitä sovelletaan vasta omalla
   vuorolla. Tässä erillisessä mittauksessa kalenteri on kokeen syöte,
   eikä taloutta pidä tulkita omien hintojensa tasapainottamaksi.
2. Anna myös uusien korien määräytyä nyt todella syntyvistä kaupoista.
   Mittaa samat (P−M)/2-erot, itse aloitetut kaupat ja elintasosijoitus
   451–500. Tarkista heti ensimmäinen ero kumpaankin suuntaan ja
   yhtäpitävyys täydelliseen hakuun. Jos etu poistuu vain vakioinnilla,
   pidä korin koostumusta, ei pelkkää käyttöönottoa, syynä. Jos
   ajoituksen siirto riittää, se on ehdokas jatkotutkimukselle,
   ei peruste automaattiseen oletusmuutokseen.

### Ajoituskokeen täsmennys ennen ajoja

Edellisen kohdan kaksi ajoa (oma alkuperäinen korisarja tai
uudelleen muodostuva kori) eivät lukitse markkinasarjaa P:n ja M:n
välillä. Siksi kolmas vertailu käyttää **täsmälleen samaa C:n
korisarjaa** kummallakin järjestyksellä, kerran yhteisellä päivityksellä
ja kerran henkilökohtaisella käyttöönotolla. C:n laskua ei toisteta
kahtena havaintona. Vanhan ja uuden version on oltava identtiset myös
silloin, kun julkaistu kori ei eroa edellisestä. Käytetään
tavallisen C:n, P:n ja M:n sarjojen todentamiseen myös kunkin
ajanhetken tarjousten ja hylkäysten tiivisteet. Näytetään suoraan,
minkä toimijan ja vastapuolen tarjous muuttui ensin, eikä vain
kierroksen lopputulosta. Vertailujen määrä ei kasvata itsenäisten
alkutilojen määrää.

### Lisäkorin ajoitus, ei jäädytettyä kulutusta: tulos 24.12.2026

[Kuusi koetapausta ja parierot](experiment_results/price_clock_adoption.json) |
[Ohjelma](scripts/price_clock_adoption.py) |
[Erillisen koontiversion muutos](scripts/price_clock_adoption.patch).
Kussakin sama 400 kierroksen alku, ennallaan myös 401. Alkaen 402
uusi lisäkori joko muuttaa heti koko väestön vaihtorajoja tai vasta
yksilön oman vuoron alkaessa hänen omia rajojaan. Jälkimmäisessä
tapauksessa ennen omaa vuoroa saapuvan ehdotuksen vastaanottaja
käyttää vielä omaa viimeksi soveltamaansa koria, ei oletusta muiden
tulevista teoista. Hän voi silti vastaanottaa ja luovuttaa tavaraa
heti. **Kulttuurinen signaali ja hintojen paikallisuus pysyvät**.
Ei kaikille yhteistä kulutusvaihetta, ei arvottua uutta järjestystä.

Kunkin solun ensimmäinen luku on A (aikapuskuri), toinen V
(varastopuskuri). Edellä määritelty (P−M)/2, 451–500, kolmen
siemenen keskiarvo. Kaupat = itse aloitetut / henkilö / kierros.
Sijoitukset henkilökohtaisista jakson keskiarvoista, asteikko 0–100.

| Lisäkorin sisältö | Käyttöönotto | Etu kaupoissa A / V | Etu elintasosijoituksessa A / V |
|---|---|---:|---:|
| Toteutetun markkinan oma sarja | Yhteinen raja | +7,216 / +3,274 | +2,197 / +1,248 |
| Kaikille haaroille täsmälleen C:n sarja | Yhteinen raja | +7,238 / +3,362 | +1,911 / +1,333 |
| Kaikille haaroille täsmälleen C:n sarja | Oma vuoro | +0,022 / +0,014 | +0,050 / +0,043 |
| Kullekin haaralle sen oma alkuperäinen sarja | Oma vuoro | +0,028 / −0,108 | +0,069 / −0,249 |
| Toteutetun markkinan oma sarja | Oma vuoro | −0,028 / −0,010 | +0,479 / −0,101 |

Vertaa erityisesti rivejä 2 ja 3. **Yhteinen sisältö ei tuota samaa
etua, jos käyttöönotto eriytetään.** Pelkkä ajoitus vähensi
kauppaetua A 7,216 (7,088…7,344), V 3,348 (3,155…3,482).
A:ssa tästä varastokauppoja 6,316, kulutuskauppoja 0,900; V:ssä
2,803 ja 0,545. Sijoituseron vähenemä A 1,861 (1,344…2,420),
V 1,290 (0,303…1,880). Ensimmäisen kohdan muutos on havaittavissa
jo 402: C:ssä viisi kuudesta vaihtaa **ensimmäisen** tarjouksen ja
yksi toisen. Esimerkiksi A/2129, toimija 0, vastapuoli 662 → 2006;
molemmat odottivat omaa vuoroa. Tämä on mekanismin kontrolli, ei väite
toisen vaihtoehdon paremmuudesta. Kunkin maksun vaikutus näkyy heti.

Kun markkinan palaute toimii myös muutoksen jälkeen (rivit 1 ja 5),
kauppaetu asettuu A −0,189…+0,076 ja V −0,140…+0,084. Elintason
sijoituseroa jää A:ssa +0,222…+0,702, V:ssä −0,875…+0,376.
Ajankohta ei siis selitä kaikkea, eikä tämä todista, ettei sijainti
verkostossa enää vaikuttaisi. Tulos ei ole käytettävissä olevan
kauppamäärän nettomuutos, vaan muutos aikaisen ja myöhäisen ryhmän erossa.

Tavallinen C-järjestys, keskimäärin kolmesta siemenestä, toteutunut
markkinapalaute, 451–500. Henkilön jakson keskiarvosta laskettu
jakauma, ei sama kuin päivittäisten Gini-lukujen keskiarvo.

| Mittari | A: yhteinen → oma | V: yhteinen → oma |
|---|---:|---:|
| Keskimääräinen elintaso | 13,196 → 13,042 | 24,712 → 24,549 |
| Elintason mediaani | 13,167 → 13,020 | 9,161 → 9,064 |
| Elintason Gini | 0,252 → 0,252 | 0,650 → 0,655 |
| Kiinteän korin mediaani | 1,450 → 1,434 | 1,111 → 1,113 |

A:ssa keskiarvo **laski jokaisella kolmella siemenellä** (0,081–0,229).
V:ssä muutokset −0,364…+0,082. Kumpikaan jakauma ei ole tavoite:
yhteisen rajan sivuvaikutus selittää suuren osan vuoroedusta, ei A:n
ja V:n eroa. Pieni keskiarvotappio ei osoita kummankaan heuristiikan
virhettä. Kokeen varovainen johtopäätös on suosia omalla vuorolla
päivittyvän korin tutkimista, jos kulutustavoite tulkitaan henkilön
omaksi suunnitelmaksi. Jos koko väestö neuvottelee sitovista hinnoista
ja määristä yhteisellä julkistushetkellä, yhtäaikainen muutos voi
itsessään olla tutkittava mekanismi. Tuotantoon ei valittu uutta sääntöä.

Todennus: 78 eri 100 kierroksen haaraa (identtisiä kontrolleja ei
lasketa uudelleen), 620 698 312 yritystä ja 518 855 317 kauppaa.
Täyteen hakuun verrattiin lisäksi 66 kierroksen 4 968 686 yritystä,
kirjanpitoa ja tilaa. Kun aiempi ja julkaistu lisäkori asetettiin
samoiksi, 18 rinnakkaistarkistuksen 1 324 028 yritystä täsmäsivät.
Alkuperäiset haarat tarkistettiin arkistoon. Nämä eivät ole itsenäisiä
toistoja: per sääntö vain kolme eri alkutilaa 3 000/30/100-mallissa.
Vasta koe alusta ja muissa kokoluokissa kertoo uuden käytännön
pitkän aikavälin vaikutuksesta. Sitä ei sekoiteta 30 ja 100 tuotteen
toimitusvertailuun.

## Onko tasainen elintaso seurausta tasaisista tavoitteista?

Tuotevalikoimakokeen 10 000 / 100 / 100 ensimmäisessä haarassa
(aikapuskuri, 2129) näkyi jo kierroksilla 201–250 alhainen saavutetun
elintason Gini. Tämä osuus on tutkiva havainto, ei vahvistus. Tarkistus
päätetty ennen kierrosta 401 ja toisen siemenen alkua:

- Vertaa 30 ja 100 tuotetta, erikseen kummallakin puskurilla ja
  siemenellä. Ensisijainen tarkistus 401–500, lisäksi 201–250 sekä
  koko 101–500. Henkilö kerrallaan lasketut jakson keskiarvot
  erotetaan kierrosten poikkileikkauksista.
- Onko tavoiteltu kulutus jo tasainen, vai liittyykö saavutettu
  tasaisuus korkeampien tavoitteiden voimakkaampaan alitukseen?
  Hajota saavutetun elintason Gini tavoitteen, tavoitejärjestyksessä
  lasketun vajeen ja järjestyksen vaihtumisen osuuksiin.
  Esitä myös kiinteä kori ja yli 1 % sekä yli 20 % alitukset.
- Tarkista yhteydessä tuotoksen, varastojen, taitojen, kulutuksen
  ja tulovastineen jakaumat. Henkilön ensimmäisten 40 kierroksen
  toteutuneiden kauppakumppanien määrä, lähtökyvyt sekä vuoropaikka
  ovat kuvailevia vertailuja, eivät syyksi todettuja tekijöitä.
  Kumpaakaan, tasaisuutta tai epätasaisuutta, ei määritellä
  etukäteen poikkeamaksi. Kokeen tulot eivät ole rahapalkkoja.

### Mitkä henkilöt muodostavat jakelun?

Jatketaan [aiemmin määriteltyä](DISTRIBUTION_CHAINS.md#kenen-kautta-ja-kenen-hyväksi)
kahden jakson vertailua ennen 100 tuotteen reittitulosten tarkastelua.
Aiemmat 30 tuotteen tulokset ovat käytettävissä. Tämä on kuvaileva
tarkennus, ei uusi interventio.

- Muodosta 451–475 henkilökohtaisista keskiarvoista korkein ja alin
  kymmenys erikseen elintasolle, kiinteälle korille, tulovastineelle,
  varastovarallisuudelle, tuotannolle, parhaalle tuottavuudelle ja
  kauppojen määrälle. Vertaa niitä toteutuneiden eri kumppanien
  määrään ja kauppamäärillä painotettuun teholliseen kumppanimäärään
  samalta jaksolta. Tasapisteet kymmenysrajalla ositetaan.
- Seuraa vain 476–500 tuotettua ja jo loppuun kulutettua tavaraa,
  jonka valmistaja tunnetaan. Ulkopuolinen, ei paluuta. Kuka valmistaa,
  on ensimmäisenä välittäjänä, luovuttaa **ensimmäisenä välittäjänä
  toiselle välittäjälle**, jakelee viimeisenä tai kuluttaa? Myös
  välitetyn tavaran loppukäyttäjät erikseen. Edelleenluovutus ei
  yksinään ole näyttö keräilytehtävästä.
- Saman tuotteen, tuoteryhmän, eräjärjestyksen ja myöhemmän tehtävän
  sisältä kymmenysten osuudet **määrästä**, ei tehtävää tehneiden
  lukumäärästä. Rinnalle sama paino jokaiselle tuotteelle, jossa
  tehtävää voidaan havaita. Vertaa tärkeimpänä kaikki, alin
  peruskysyntäneljännes ja samat kahdeksan pienintä tuotetta.
  Ilmoita myös, mikä osuus kulkee samaa tehtävää juuri samalla
  tuotteella jo edellisellä jaksolla tehneiden kautta.
- Roolin haltijoiden osuudet eivät ole sama kuin tehtävän tuotto.
  Tarkista myös toiseen suuntaan, kuinka paljon aiemmin luokitelluilla
  kerääjillä, tukku- ja loppujakelijoilla sijoitus väestössä
  keskimäärin muuttui. Luokat voivat olla päällekkäisiä tai kattaa
  lähes koko väestön. Eri kymmenyksetkin voivat koostua osin samoista
  ihmisistä. Mikään näistä ei sellaisenaan osoita sijainnin, taidon tai
  kauppiaan tehtävän kausaalista vaikutusta.

### Valikoimakoe: tavoite määrää suuren osan elintason hajonnasta

[Koko 10 000 henkilön aineisto](experiment_results/price_assortment_households.json)
ja [vertailuasetelma](ASSORTMENT_AND_DELIVERY.md).
Esimerkkinä 401–500. Henkilötunnisteet yhdistetään **ajan yli
saman talouden sisällä**, ei kahden valikoiman välillä.
A = aikapuskuri, V = varastopuskuri. Sarakkeen kaksi lukua ovat
siemenet 2129 / 2131. Ei yhden tavoiteltavan jakauman valintaa.

| Mittari | A, 30 | A, 100 | V, 30 | V, 100 |
|---|---:|---:|---:|---:|
| Päivittäisten tavoitteiden Gini¹ | 0,271 / 0,273 | 0,048 / 0,047 | 0,697 / 0,695 | 0,524 / 0,519 |
| Toteutunut päivittäin | 0,272 / 0,274 | 0,048 / 0,047 | 0,704 / 0,701 | 0,526 / 0,521 |
| Elintaso keskimäärin henkilöä kohden, Gini | 0,244 / 0,246 | 0,025 / 0,024 | 0,607 / 0,605 | 0,455 / 0,448 |
| Kiinteä kori, Gini | 0,077 / 0,080 | 0,017 / 0,017 | 0,159 / 0,156 | 0,071 / 0,075 |
| Varaston arvon Gini | 0,415 / 0,426 | 0,066 / 0,063 | 0,606 / 0,606 | 0,483 / 0,481 |
| Tuotannon arvon Gini | 0,261 / 0,262 | 0,148 / 0,147 | 0,334 / 0,338 | 0,426 / 0,422 |
| Kulutuksen ylimmän kymmenyksen osuus | 16,4 / 16,5 % | 10,7 / 10,7 % | 48,6 / 48,3 % | 32,0 / 31,3 % |
| Pysyi ylimmässä kymmenyksessä | 55 / 55 % | 29 / 28 % | 52 / 50 % | 62 / 61 % |
| Pysyi alimmassa kymmenyksessä | 62 / 63 % | 23 / 23 % | 36 / 35 % | 45 / 46 % |

¹ Henkilöt tavoittelevat kulutustasoa, eivät Giniä. Kaksi ensimmäistä
riviä ovat keskiarvoja jakson sadasta poikkileikkauksesta. Seuraavat
viisi perustuvat ensin henkilöittäin laskettuihin sadan kierroksen
keskiarvoihin. Kymmenyksessä pysyminen vertaa henkilön asemaa
401–450 ja 451–500; vaihtumattoman järjestyksen arvo olisi 100 %,
toisistaan riippumattomien järjestysten odotusarvo 10 %.

Tavoite P ja toteuma L. Järjestysluvut w ovat välillä −1 ja 1,
kahdella kerrottuja keskisijoja vähennettynä yhdellä.
Gini(L) = [Σ w(P)·P − Σ w(P)·(P−L) + Σ (w(L)−w(P))·L] / ΣL.
Tarkista [laskenta](scripts/price_assortment_households.py).
Esimerkkejä päiväkohtaisten termien keskiarvoista sadalla tuotteella:

- A, 2129: 0,0482685 + 0,0000127 + 0,0000001 = 0,0482813.
  Vastaava vajeen termi siemenellä 2131 on +0,0000129.
  Tasaisuus on jo tavoitteissa. Se ei aiheudu parempiosaisten
  suurista täyttymättä jäävistä ostoskoreista.
- V, 2129: 0,5254724 − 0,0000577 + 0,0004880 = 0,5259027.
  2131: vajeen termi −0,0000274. Myös suuri hajonta näkyy jo
  tavoitteissa. Tämä ei sulje pois vajeen **viivästynyttä**
  vaikutusta seuraavien kierrosten tavoitteisiin.
- A:ssa vähintään 0,1 % korkeampi tavoite kuin edellisellä kierroksella
  toteutuu sadalla tuotteella aiemman tavoitteen alimmalle kymmenykselle
  69 %:ssa ja ylimmälle 15–16 %:ssa siirtymistä. V:ssä vastaavasti
  80–82 % ja 12–13 %. Luokat muodostetaan uudestaan joka kierros;
  palautuminen suuren leikkauksen jälkeen voi näkyä korotuksena.
  Edes nopea nousu pohjalta ei yksin poista pysyviä tasoeroja.

Tulovastineen henkilökohtaisten keskiarvojen Gini on A:ssa
30 tuotteella 0,227 / 0,229 ja sadalla 0,040 / 0,039. V:ssä
mittari jätetään pois: 12–14 henkilöllä keskiarvo on negatiivinen.
Omaisuutta voidaan purkaa kulutukseen. Negatiivista havaintoa ei
muuteta nollaksi.

### Menestys ja verkosto eivät ole sama suure

Elintason henkilökohtaisen keskiarvon järjestyskorrelaatiot, 401–500.
Lähtökohtainen lahjakkuus on alkuperäisten lahjakkuusmerkintöjen
lukumäärä, ei henkilön jo oppima suurin tehokkuus.

| Toinen mittari | A, 30 | A, 100 | V, 30 | V, 100 |
|---|---:|---:|---:|---:|
| Lahjakkuusmerkinnät | 0,084 / 0,098 | 0,360 / 0,391 | 0,130 / 0,141 | 0,079 / 0,052 |
| Opittu huipputuottavuus | 0,754 / 0,749 | 0,057 / 0,064 | 0,707 / 0,702 | 0,796 / 0,796 |
| Tuotannon arvo | 0,517 / 0,523 | −0,221 / −0,245 | 0,209 / 0,217 | 0,331 / 0,327 |
| Tulovastine | 0,976 / 0,980 | 0,710 / 0,694 | 0,879 / 0,888 | 0,949 / 0,950 |
| Eri kumppanit 1–40 | 0,210 / 0,207 | 0,048 / 0,030 | 0,119 / 0,144 | 0,108 / 0,109 |
| Kauppojen määrä 401–500 | 0,548 / 0,531 | 0,069 / 0,073 | 0,875 / 0,877 | 0,880 / 0,866 |

A:n sadan tuotteen tilanne poikkeaa myös **sijoitusten**
osalta. Suuri tuotantoarvo ei ennakoi korkeaa saman jakson
kulutusta. Yhteys on jopa negatiivinen, kun fyysisiin yksiköihin
vastaava yhteys on +0,024 / +0,025. V:n sadan tuotteen ajoissa
tuotantoarvon Gini kasvoi verrattuna 30 tuotteeseen, vaikka
elintason Gini pieneni. Näitä mittareita ei voi korvata toisillaan.
Pieni ero kulutustasoissa voi myös vaihtaa monen ihmisen
sijoituksen. Suuntaa ei voi selittää pelkällä ystävien määrällä:
toteutuneet kaupat ovat jo osa talouden toimintaa.
Tarkista erikseen [oman tavoitteen asettaminen](PRIVATE_BUDGET_CHECKS.md).

## Jakelu ja asema verkostossa

25.12.2026. [Tehtävät ja henkilöt](experiment_results/price_assortment_chronology.json)
ja [taulukko](experiment_results/price_chronology_groups.csv);
[asetelma](ASSORTMENT_AND_DELIVERY.md#vertailuasetelma).
Kymmenykset seurataan kierroksilta 451–475. Luokitellaan jokainen
henkilö erikseen kunkin ominaisuuden mukaan; tasatulos rajalla
jaetaan osiin. Tarkastellaan 476–500 valmistettua ja kulutettua
ulkoa saatua tavaraa, sama paino jokaiselle havaitulle tuotteelle.
Osuudet kertovat, kuinka paljon **määrästä** kulki aiemman
kymmenyksen kautta, eivät sitä kuinka moni ryhmästä osallistui.
Luvut kattavat kaksi siementä ja molemmat kirjaustavat.

**Ensimmäinen välittäjä, joka luovuttaa toiselle välittäjälle**:
tunnista henkilö reitin alkuperäisen valmistajan jälkeen. Tämä
tehtävä voi olla osa keräilyä mutta ei edellytä montaa lähdettä.
Ylin kymmenys kullakin erikseen määritetyllä mittarilla paitsi
ensimmäisessä sarakkeessa. Osuudet prosentteina.

| Koe | Alin elintaso | Ylin elintaso | Tulovastine | Eri kumppanit | Eniten kauppoja | Opittu huipputuottavuus |
|---|---:|---:|---:|---:|---:|---:|
| A30 | 4,8–5,8 | 9,8–11,5 | 9,0–10,9 | 12,5–13,4 | 11,7–13,3 | 9,9–11,0 |
| A100 | 9,5–11,0 | 10,2–11,7 | 6,6–9,0 | 9,9–10,5 | 8,7–11,2 | 9,1–10,2 |
| V30 | 0,9–1,1 | 37,6–39,7 | 39,3–40,8 | 33,6–35,8 | 39,3–40,9 | 31,2–33,3 |
| V100 | 2,3–2,6 | 21,7–23,3 | 20,2–22,3 | 20,7–22,6 | 23,1–24,0 | 20,7–21,6 |

A100:ssa kumpikaan elintason ääripää ei hallitse edelleenjakelua
eikä suuri toteutunut kumppanijoukko ennakoi selvää yliedustusta.
Se ei tarkoita etteikö erikoistumista olisi: opitun huipputuottavuuden
ylin kymmenys tuotti samassa otoksessa 16,0–17,2 % kaikesta
jäljitettävästä ulkopuolisesta määrästä. V100:ssa vastaava osuus
oli 20,0–21,0 %. Sekä tuotannon keskittyminen että verrattain
tasainen jakelu voivat siis vallita samanaikaisesti.

V:ssä ylin elintasokymmenys oli vahvasti edustettuna myös
**kuluttajana**, 42,2–43,6 % (30 tuotetta) ja 28,8–30,4 %
(100 tuotetta). Kun painotetaan fyysisillä yksiköillä, ylimmän
elintasokymmenyksen osuus edelleenluovutuksista on 32,8–35,4 %
ja 15,9–17,5 %. Kymmenystä kohden 10 % on tasaisen jaon
vertailupiste, ei tasaisen lopputuloksen tavoite.

Tuoteryhmäkin vaihtaa päätelmää. V:ssä ylimmän elintasokymmenyksen
osuus alimman kysyntäneljänneksen edelleenluovutuksista pieneni
29,6–31,3 prosentista 12,0–13,6 prosenttiin. Kun molemmissa
kokeissa otetaan täsmälleen g0–g7, sadalla tuotteella osuus
on vain 7,4–8,7 % ja alimman kymmenyksen 5,5–7,7 %. Sama
ryhmä ei siis välttämättä hallitse laajalle leviävän harvinaisen
tavaran ja koko valikoiman jakelua.

### Pysyikö henkilö asemassaan?

- Aikaisemmalla puoliskolla samassa kohdassa samalla tuotteella
  toimineiden kautta kulki A30:ssä 82,4–87,4 %, A100:ssa
  83,1–88,2 %, V30:ssä 85,4–89,0 % ja V100:ssa 80,9–88,3 %
  uudesta edelleen välitetystä määrästä. Aiemman aseman tunnistaa
  **kulutuksen ajankohta**, joten siihen voi sisältyä aiemmin
  hankittuja varastoja. Ei usean lähteen vaatimusta, ei samaa
  seuraavaa henkilöä. [Toistuvan kerääjäparin](DISTRIBUTION_CHAINS.md#valikoima-ja-keräilyn-pysyvyys)
  ajallinen ja rakenteellinen vaatimus on olennaisesti vahvempi.
- Toiseen suuntaan: 451–475 kulutetun tavaran perusteella luokitellun
  henkilön keskimääräinen elintason prosenttisija 476–500 verrattuna
  hänen aiempaan sijaansa. Tiukan kerääjäroolin tehneitä ainakin
  yhdellä tuotteella löytyi V30:ssä 234–281 ja V100:ssa 61–87.
  Sijoituksen muutos −1,32…+0,87 ja −1,73…+1,19 pistettä.
  A30:ssä henkilöitä 342–375 ja A100:ssa 447–501,
  muutokset +0,02…+1,25 ja −3,97…+3,24. Tämä kerääjäluokitus ei
  edellytä seuraavaksi tukkua. Yksikin havaittu tuote riittää.
- Yhdistetyssä tehtävässä yksi välittäjä ostaa suoraan vähintään
  kolmelta teholliselta tuottajalta ja toimittaa vähintään kolmelle
  teholliselle kuluttajalle. V30:ssä näiden henkilöiden elintaso oli
  etukäteen keskimäärin prosenttisijalla 66,5–68,8 ja laski
  4,9–6,4 pistettä, V100:ssa lähtö 58,7–63,2 ja lasku
  2,3–2,7 pistettä. Henkilöt eivät ole satunnaisotos. Palautuminen
  kohti keskitasoa, jo saavutettu elintaso ja varaston purku voivat
  kaikki vaikuttaa. Ei näyttöä, että tehtävä itsessään aiheuttaisi laskun.
- A100:ssa kaikkien 10 000 henkilön tekemisistä löytyi jollakin
  tuotteella laaja sisäisen välittäjän tehtävä. Näin yleinen
  tukkukriteeri ei erottele henkilöitä. Tämä on syy vaatia lisäksi
  toistuvuutta ja toteutuneita eriä, ei syy asettaa ammattia etukäteen.

Välittäjien joukossa näkyvä vauraus ja välittäjäksi ryhtymisen hyöty
ovat eri kysymyksiä. Kauppakumppaneiden määrä kuvaa toteutuneita
suhteita, ei satunnaisesti jaettua verkostoetua. Tuloksia ei tule
lukea vaikutukseksi naapureihin, näytöksi lahjakkuuden merkityksettömyydestä
tai suositukseksi sen enempää tasoittaa kuin kasvattaakaan eroja.

### Pysyvä elintaso ei ole sama asia kuin tasaiset tulot

[Henkilöiden seuranta](experiment_results/price_ladder.html) ·
[Laskenta ja tarkisteet](experiment_results/price_ladder.json) ·
[Päätöksen ehto](PRIVATE_BUDGET_CHECKS.md)

10 000 henkilöä, 100 lajia, 100 tuttavapaikkaa, 2129 / 2131.
P:ssä 9 500 / 9 677 säilytti täsmälleen kierroksen 450 tavoitekertoimen
joka vuorolla 451–500. V:ssä näin teki 64 / 131, A:ssa ei kukaan.
A:n sääntö jo pakottaa useimmiten liikkeen, eikä liike sellaisenaan
ole merkki hyvinvoinnista.

P:n yleisin porras oli joka päivä 22,704603. Siellä oli alussa
3 785 / 3 596 henkilöä, lopussa 3 657 / 3 516. Päätepisteitä
verrattaessa lähti 156 / 93 ja tuli 28 / 13. Koko ajan samalla
portaalla pysyneitä oli 3 629 / 3 503. Kukaan heistä ei jäänyt
yli prosenttia kulloisestakaan tavoitteestaan. Kuitenkin näiden
samojen henkilöiden 50 kierroksen keskiarvojen jakaumat erosivat.
Alla kymmenennen ja yhdeksännenkymmenennen prosenttipisteen väli;
arvosuureet jaettu yhden henkilön aikabudjetilla T = 338 350.

| Suure | 2129 | 2131 |
|---|---:|---:|
| Toteutunut kulutus / perustarve | 22,705–22,705 | 22,705–22,705 |
| Kokonaisia alkuperäiskoreja | 3,101–3,101 | 3,523–3,523 |
| Tuotannon arvo / T | 0,664–1,414 | 0,653–1,426 |
| Nettotulovastine / T | 0,617–0,793 | 0,621–0,787 |
| Varaston arvo / T | 9,181–12,555 | 9,115–12,768 |
| Toteutuneita vaihtoja / kierros | 125,54–191,36 | 126,44–195,66 |

Tässä nettotulovastine on kulutus + varaston muutos arvotettuina
samoilla kierroksen keskihinnoilla. Ei rahapalkka eikä alkuvaraston
arvonnousu. Kauppa kirjautuu kumpaankin henkilötiliin.
Kiinteän korin mediaanimuutos henkilöittäin ensimmäisen ja jälkimmäisen
25 kierroksen välillä oli −0,427 / +0,884 samalla kun määräkerroin
pysyi käytännössä samana. Yhteinen muuttuva kulutustapa muuttaa tavaroita
saman kokonaistavoitteen sisällä. Tämän ryhmän sisältä ei siis löydy
vain elintason perusteella mahdollista vaihtelun lähdettä, esimerkiksi
erilaista verkostoasemaa. Tuotannon ja tulojen vaihtelua on silti
mahdollista tutkia. Tuloksia ei ole valittu Ginin suuruuden tai
pienuuden perusteella.

Koko P-väestöstä 70 henkilöä kummassakin kokeessa jäi vähintään kerran
yli prosentin tavoitteestaan. Kaikki kuuluivat tavoitetta muuttaneisiin.
Ryhmät on muodostettu toteumasta: tavoitteen muuttaminen voi seurata
vajausta, joten suuntaa ei voi päätellä tästä yhteydestä.
