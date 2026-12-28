# Miljoonan agentin muisti ja rinnakkaisuus | 28.12.2026

[Mitattu skaalaus](GPU_GROUP_HEADROOM.md) |
[Yhteiset myyjät, valikoituminen ja lukon odotukset](GPU_BUYER_PRESSURE.md) |
[Ostojärjestys, kulutuserät ja maksun vastaanotto](GPU_BASKET_TIMING.md) |
[Pitkien vuorojen aikakustannus](GPU_SETTLEMENT_DIAGNOSIS.md#kuinka-paljon-pitkät-vuorot-maksavat) |
[Kalenteri ja tarjousten uudelleenkäyttö](GPU_CALENDAR_AND_QUOTES.md) |
[Maksuliikenteen kirjanpito](GPU_ROUTE_SCALING.md) |
[Tutkimusohjelma](GPU_YEAR_END.md)

**Väkiluvun kymmenkertaistaminen ei tuota kymmenkertaisesti lisää
rinnakkaisuutta samalla laitteella.** Sadan tuttavan verkossa paikallisten
aikomusten päällekkäisyys pienenee, mikä antaa tilaa leventää samanaikaisesti
laskevaa ryhmää. Se ei poista työtä, jonka jokainen lisäagentti tekee.
Erota ostajaryhmän leveys ja jo tapahtuneiden kauppojen raportointilohko.
Vain edellinen voi vaikuttaa kaupanteon järjestykseen.

- Torni, RTX PRO 6000, alkuperäinen 100 000 / 100 / 100: 16 447,4 s
  3 000 päivältä eli 5,4825 s/päivä sisältäen 85,9 s kirjattua
  tallennusaikaa. Eri ajokertojen välisiä taukoja ei lasketa mukaan.
  Ei uutta tarkkaa rahankäytön mittausta. Vastaava lineaarinen
  miljoonan arvio on 54,8 s ja 45 h 41 min. Ei miljoonan mittaus.
- Kannettava, RTX 4090 Laptop: tämän sivun GPU-kokeet, aina yksi
  mittaus kerrallaan, Idle, kahdeksan Rayon-työntekijää, G60 Both,
  100 tuotetta ja kaikki 100 aktiivista suunnattua tuttavapaikkaa.
  Laitteen kuormitus, kellotaajuudet ja sähkönsyöttö eivät ole vakioita.
  Sama ajo voi haarautua lukitusjärjestyksen vuoksi. Siksi oikeellisuus
  tarkistetaan kahdella kirjanpidolla **samassa kaupassa**, kellotus
  ilman kaksoiskirjausta. Ei muutoksia varsinaiseen G60:een,
  päätössääntöihin, työjonoon tai tuotanto-DLL:ään.

## Suunnattu yksityinen muisti

Yhteys A:sta B:hen vaatii ostojen ja myyntien tuotekohtaisen historian
A:n näkökulmasta. B:n tuttuus ei ole edellytys eikä korvaa sitä.
Uusi kirja ei koskaan jaa kokemuksia agenttien kesken. Neljän tavun
liukuluku joko korvataan täsmälleen saman bittikuvion kahden tavun
indeksillä tai säilytetään kahtena sanana, erillisellä tunnistebitillä.
Taulukko (47 686 tavallista kuviota) lasketaan etukäteen laskusäännöstä,
ei talouden havaintotiedoista. Myös harvinaiset tai erittäin pienet
arvot säilyvät. Alilukujen automaattinen nollaus tai laskentatarkkuuden
vaihtaminen ei kuulu menetelmään.

- [Arkistomittaus](experiment_results/gpu_history_size_archive36.json):
  viisi 10k-ajoa (2161–2165) ja yksi 20k (2161), kustakin kuusi
  tallennusta. Kaikki 2 834 223 534 läsnä olevaa kenttää palautuivat
  täsmälleen. Näistä 201 979 728 ei enää muuttunut yhdellä 0,8f-kertoimella;
  niitä ei poisteta. Pelkän historian koodattu tiedostosisältö olisi
  12,972 → 9,469 GB (−27,0 %). Tämä ei ole levylle kirjoitetun
  kokonaisen checkpointin koko. Lukija käyttää alkuperäistä muotoa.
- GPU käyttää 100 tuttavakohtaista hakemistoa per omistaja,
  1 024 sanan sivuja ja yhteistä 12 sivun keskimääräistä varausta
  (enintään 40 yhdelle henkilölle). Suurin tallennettu pituus oli
  14 397 sanaa. Sivut ovat yksityisiä käytön aikana. Muuttuvien
  laskurien hajautustaulu on erillinen. Kertymät lisätään alkuperäisessä
  tarkkuudessa yksi kerrallaan, ei kertomalla tai pyöristämällä.
- Pelkkä 1 024-paikkainen taulu **hylättiin**. Päivän 2 500
  jälkeisessä 20k-tarkistuksessa probe-raja ylittyi vaikka koko
  sivuvarasto ei ollut täynnä (virhe 1). 48 tarkistuksen jälkeen
  lainataan nyt yksi 20 000-paikkainen lisätaulu per sitä tarvitseva
  omistaja. Varalla on ceil(N/128) taulua. Täyttymisestä tulee
  edelleen virhe; tietoja ei tiputeta eikä vanhoja lukuja kierrätetä.
  Ei ylivuodosta julkaistua kelvollista nopeustulosta.
- [Kuuden päivän uusinta](experiment_results/gpu_history_short_spill2500.json)
  päivästä 2 500: 9 287 444 hyväksyttyä, viisi lisätaulun varausta.
  [Neljä aloitustilaa](experiment_results/gpu_history_short_guard20.json):
  500, 2 000, 2 500, 3 000; viisi päivää kustakin. 31 901 679
  kauppaa kaksoistarkistuksessa. Samanaikaiset lukuoperaatiot vertaavat
  palautettua arvoa, vaimennusta ja tuoreita käyntejä. Päivittäin
  tarkistetaan kaikki suunnatut kentät, myös puuttuvat, osoitteiden
  vaihtuminen sekä varattujen ja vapaiden sivujen yksikäsitteisyys.
  Lisäksi erillinen 20 000 muutoksen, törmäysten ja ylivuotojen koe.
  Uusinta ja neljän aloitustilan koe sisältävät päällekkäisiä päiviä.
- A-B-B-A erikseen jokaisesta lähtötilasta, W=2 048, ei rahakirjaa:
  alkuperäinen 0,9725 ja tiivis 1,0213 s/päivä (40+40 päivää).
  Lisäkustannus +5,0 %, näkyy kaikissa neljässä parissa.
  Varaukset 3,216 → 2,573 GB vasta palautuksen jälkeen.
  Tiivistys kannattaa tilan vuoksi, ei nopeutena pienillä väestöillä.

## Palautus ilman kahta kopiota

[Suora luku](experiment_results/gpu_history_frame_sample12.json)
siirtää tilan lohkoittain ja purkaa vanhan historian suoraan uuteen muotoon.
Ohjelma rekonstruoi alkuperäisen tavujonon muistista. Koko runko täsmäsi
SHA-256-tarkisteella 12 tallenteessa, yhteensä 10 200 614 316 tavua.
Myös kahden seuraavan päivän jälkeen isäntäkoneen pysyvien simulaatiotaulujen
koko oli 4 058 N + 6 000 tavua; täydessä peilissä 23 258 N + 5 600.
Tämä ei ole prosessin huippumuisti. Lataus on mitattu, kirjoituksen
virheistä toipuminen ja tuotantolukijalla jatkaminen eivät vielä kuulu
tähän kokeeseen.

## Yhteiskoe

Lukitus, maksukuitit, asynkroninen ostajaryhmä, tarjousten uudelleenkäyttö,
suunnattu historia ja markkinapäätös toimivat samassa kokeessa. Käytössä
ovat vain toteutuneiden kauppojen kuitit. Yksi kuitti on 32 tavua.
Laskentapäivän ajanvaraus sisältää tilan viennin, päivittäisen kirjanpidon
ja 10. päivän jälkeen tilien sulkemisen. Ei palautusta, alustusvarauksia,
levykirjoitusta, dashboardia eikä 500 päivän verkkoanalyysia.

- Aidon [10k](experiment_results/gpu_history_joint_j10a.json)- ja
  [20k](experiment_results/gpu_history_joint_j20a.json)-tallenteen
  jatko päivästä 3 000, siemen 2161: varmistusleveydellä 1 536 samat
  8 240 409 ja 16 427 988 kauppaa järjestyksineen, kalenterit ja
  tarjouskentät. Kaikki 48 päivittäistä ja 14 reittimittaria sekä
  henkilökohtaiset saldot tarkistettiin. Summien sallittu ero on
  2e−6 + 3e−10 kertaa vertailun itseisarvo (atomisten summien järjestys).
  Ei väitettä eri GPU-ajojen bittiyhtäläisyydestä.
- [100k kuormitus](experiment_results/gpu_history_joint_load100.json):
  yhdistetty, linkitetty viiden kopion verkko 20k-tilasta. Tarkistettu
  665 313 250 alkuperäistä historiakenttää. Tämä on kuormituskoe,
  **ei** sadantuhannen aineistosta kehittynyt talous. Ensimmäinen
  varmistusikkuna on 20k, ei 100k. Loput neljä 10 päivän jaksoa
  samasta alusta. Nämä eivät ole riippumattomia väestötoistoja.

| Väestö | Leveys | s/päivä | Huomio |
|---|---:|---:|---|
| 10 000 | 2 048 | 0,676 | Yksi jakso |
| 20 000 | 2 048 | 1,046 | Kaksi jaksoa |
| 20 000 | 3 072 | 1,038 | Ero alle 1 %, kalenteri lähes sama |
| 100 000 | 2 048 | 4,180 | 4,073 ja 4,286; noin 65 ryhmää/päivä |
| 100 000 | 4 096 | 3,771 | 3,770 ja 3,771; noin 40 ryhmää/päivä |

Viimeisten rivien noin 9,8 % lyhennys ei ole puhdas laitteistokerroin:
myös kirjanpitolohko kasvoi 1 600 → 3 200. Jälkikäsittely ilman
aikakustannusta ei muuttaisi sitä, että leveämpi ajo on täällä nopeampi.
Vanhentuneita tarjouksia / 100 toteutunutta vaihtoa noin 6,45 → 12,55.
Tämä ei tarkoita 12,55 % menetettyjä kauppoja. Talousvaikutuksen
arviointi tarvitsee samojen siementen pitkän vertailun.

## Säilytä kaikki kuitit, mutta vain kertaalleen

Kymmenen päivän aikana sama tuote voi palata myöhemmin samalle
vastapuolelle. Päivittäinen nollaus hukkaisi tämän. Sen sijaan kukin
toteutunut kauppa säilytetään kerran lohkoparin mukaan ja luetaan
kummankin osapuolen kirjanpitolohkon yhteydessä. Saman lohkon sisäisen
kaupan yksi luku riittää molemmille. Kun lohkoja on K, mahdollisia
pareja on K(K+1)/2. Tämä on potentiaalinen epälineaarinen työmäärä
vaikka kunkin agentin tuttavapiiri pysyisi samana.

[Osatesti](experiment_results/gpu_history_feed_scan.json): miljoona
mahdollista osoitetta, 10 496 000 generoituun kuittiin sidottu yksilöllinen
numero. Tarkistettu molemmat osapuolet, täydellinen kattavuus ja tavujärjestys.
GPU:n sama ositus ja samat siirrot, mutta ei taloutta eikä tilien sulkua.
Kaksi A-B-B-A-sarjaa, sekunteja pelkkään kuittien uudelleenlukuun ja
GPU:lle lähettämiseen. Uusi eräkoko muuttaa myös generoituja kytkentöjä;
vain saman rivin sarakkeilla on täsmälleen sama aineisto.

| Henkilöitä / lohko | Kuittipuskuri | Erät | Suora kopio | NumPy-esivalinta |
|---|---:|---:|---:|---:|
| 3 200 | 2^20 | 32 | 2,570 | 1,141 |
| 3 200 | 2^22 | 8 | 1,027 | 0,749 |
| 12 800 | 2^20 | 32 | 0,581 | 0,685 |
| 12 800 | 2^22 | 8 | 0,484 | 0,783 |

Hylättiin yleinen esivalinta: suurissa lohkoissa yksinkertainen kopiointi
oli nopeampaa. Levennetään mieluummin raportointilohkoa. Sen ei tarvitse
olla ostajaryhmän levyinen. Yhdistetään päivän työtila (5 600 N tavua)
ja tarjouspaketit (324 000 W tavua) yhdeksi varaukseksi. Päivän aikana
alueet eivät ole päällekkäisiä. Viimeisen päiväsumman jälkeen arvot ovat
tarpeettomia ja ennen seuraavaa käyttöä kirjoitetaan kokonaan uudelleen.
Alkuvarastoa, valmistusta ja avaavia myyntihintoja ei lainata.

- [10k](experiment_results/gpu_history_joint_shared10.json) ja
  [20k](experiment_results/gpu_history_joint_shared100.json):
  kaksi peräkkäistä kymmenen päivän tarkistusjaksoa ilman lähtötilan
  uudelleenlatausta. Kummassakin sekä henkilöpositiot että kaikki
  loppusummat verrattiin saman päivän alkuperäiseen kirjaan. Myös
  edeltävän kulutuksen siirto seuraavaan ikkunaan, ajan jatkuvuus ja
  taloustilan koko tallennusrungon SHA-256 ennen ja jälkeen raportin.
  15 522 672 ja 32 344 757 hyväksyntää. Tarkistusaika ei ole nopeustulos.
- Jälkimmäisen tiedoston neljä 100k kuormitusjaksoa (W=4 096, puskuri
  2^22). Vanha 3 200, uusi 6 400 henkilön lohko. Yhteenveto
  3,181 → 2,554 s/10 päivää. Kokonaisaika 4,153 → 4,059 s/päivä
  (−2,3 %). Kokonaisajan ero ei ole luotettava; vaihteluvälit
  leikkaavat. Molemmissa noin 10,215 GB aktiivisia GPU-varauksia.
  Hakemisto 126 960 → 32 880 tavua. Hyöty on ennen kaikkea
  suurempien väestöjen hakemiston kasvuvarassa.

## Ruuhka ei ole tasanne

[Tarkistettu kuormitus](experiment_results/gpu_receipt_envelope_window8.json):
kahdeksan valmistunutta 3 000 päivän ajoa, 45 480 793 529 kauppaa.
Vain toteutuneet kauppamäärät; alkuperäinen tornin 100k ilman uutta
mittaria on eri ohjelmaversio samalla päätösytimellä. Ei lasketa
epäonnistuneita tai kesken olevia sarjoja nolliksi eikä tulkita näitä
kaikkia toisistaan riippumattomiksi siemeniksi.

| Suure / 10 päivää / henkilö | Havaittu vaihteluväli | 32 tavua, 1M | 24 tavua, 1M |
|---|---:|---:|---:|
| Keskimäärin | 797,2–799,6 | 25,51–25,59 GB | 19,13–19,19 GB |
| 99. persentiili | 1 191,9–1 236,5 | 38,14–39,57 GB | 28,61–29,68 GB |
| Vilkkain normaali ikkuna, 11–20 | 1 522,3–1 529,1 | 48,71–48,93 GB | 36,53–36,70 GB |
| Vilkkain liukuva ikkuna, 14–23 | 1 600,5–1 605,3 | 51,22–51,37 GB | 38,41–38,53 GB |

Samat huippupäivät **kaikissa** ajoissa. Normaalisti jaksot alkavat
päivistä 1, 11, 21 jne. Kokeen 1 600 N on yhteinen kuittikatto,
ei henkilökohtainen kaupparaja. 14–23 ylittäisi sen jokaisessa ajossa.
Älä vaihda jakorajoja huomaamatta jatkettaessa. Väkiluvun mukainen
ennuste perustuu havaintoon, että hyväksymismäärä henkilöä kohti ei
juuri muuttunut, ei tulevaisuuden takuuseen.

### Häviötön siirtomuoto

[24 tavun kokeilu](scripts/gpu_history_slip.cu) koskee vain matkalla
keskusmuistiin olevaa kuittia. Uutta muotoa ei kirjoiteta tarkistuspisteisiin.

1. Toinen nettomäärä on kaupanteossa jo float32, positiivinen. Tallennetaan
   kaikki 31 merkitsevää bittiä. Vastikkeen kertolasku säilyy 64-bittisenä.
2. Kaksi tuotetta ja vaihe vievät 15 bittiä. Läpinäkyvyysluvut voidaan
   koodata kumpikin 23 bitillä vähentämällä float32:n bittikuviosta
   0x3f000100, kun arvo on tätä vähimmäistä vastaavan luvun ja yhden välillä.
   Ei asteikon muutosta tai uudelleenlaskua.
3. Olkoot p ja t osapuolten lohkot, W tässä raportointilohkon koko,
   K lohkojen määrä. Tallenna ((p+t) mod K, a mod W, b mod W)
   yhtenä 35-bittisenä lukuna. Lisää bitti (p>t) määrän etumerkin
   paikkaan. Kummankin lohkon näkökulmasta toinen lohko saadaan
   vähentämällä oma tunnus summasta modulo K. Kirjanpitovaiheessa
   säilyy siis myös suunta, vaikka tuttavuus olisi yksipuolinen tai
   sittemmin katkennut. Ei päättelyä nykyisestä kaverilistasta.
4. Tarkista molemmista suunnista **kaikki bitit ennen siirtoa**.
   Kelvollinen mutta koodaamaton arvo palauttaa koko erän 32 tavuun.
   Virheellinen tapahtuma pysäyttää kokeen. Ei hävikkiä, hiljaista
   pyöristystä tai kirjaamatta jätettyä vaihtoa. Kokeessa erilliset
   sekamuotoiset siirrot, paikat 131 071, 131 072 ja 999 999 sekä
   tarkoitukselliset poikkeustapaukset.

[Siirtokoe, A–B–B–A](experiment_results/gpu_history_joint_transit100.json)
samalla 100k kuormalla, W=4 096 ja 2^21 kuittia siirrossa.
Kaikki 164 061 824 tiivistetyn ajoituksen kuittia säilyivät 24 tavussa.
Myös 20k tarkistuksessa molemmat 10 päivän ikkunat (yhteensä
32 315 050 kauppaa) täsmäsivät. Kirjoitus keskusmuistiin 0,571 →
0,439 s, sulkeminen 1,905 → 1,660 s (ajat kymmentä päivää kohti).
Kokonaisaika 3,820 → 3,770 s/päivä. Tämä ero ei riitä nopeusedun
osoittamiseen. Varmistettu hyöty on kuittisisällön neljänneksen säästö
tässä otoksessa. 32 tavun varatila on edelleen tarpeellinen.

## Alkuvaiheen ruuhka, tarkistukset ja poikkeavat ajat

[20k](experiment_results/gpu_history_joint_early20.json) ja
[100k](experiment_results/gpu_history_joint_early100.json) alusta,
siemen 2161. Kummankin sisällä ensin erillinen 10k rinnakkaiskirjaus.
Uuden alkutilan kaikki 12 muuttuvaa kenttää verrattiin kahdella
väestöllä alkuperäiseen alustukseen. Tämäkin koe käyttää 100
tuttavapaikkaa: alussa niistä on käytössä nolla. Päivinä 11–20 niitä
on vasta 10–19. Ei kypsän talouden aika.

- 20k: 8 460 476 ja 30 599 411 kauppaa. 100k:n ensimmäinen yritys
  pysähtyi kuitin välivaraston tarkistukseen 21. Tapahtumia kertyi ennen
  tyhjennystä yli 2^22; 128 kaupan laskennallinen keskiarvo ei riittänyt.
  Tulosta ei käytetty. Kyseessä ei ole rahamittauksen kymmenen päivän
  katto eikä mallin eri vika eli [yhden agentin pitkä vuoro](GPU_SETTLEMENT_DIAGNOSIS.md).
- Korjattu koe varaa ennen koko ryhmän käsittelyä tilan kaikille sen
  mahdollisille kirjauksille: 2^22 + 4 096 × 10 000 = 45 154 304.
  Kerralla siirretään silti enintään 2^22 kuittia. Paikka ja tuttavan
  paikallinen numero tarvitsevat 26 + 7 bittiä, joten väliaikainen
  indeksi on 64-bittinen. Pysyvä kuitti ei kasva. Lisävaraus
  1,475 GB sisältää myös levennetyn indeksin. Tällä ei muuteta yhtään
  kauppapäätöstä, odoteta kesken ryhmän eikä nosteta yritysrajaa.
  Alusta ajettavissa kokeissa käytössä automaattisesti. Vanhan kokeen
  voi edelleen toistaa sen omilla asetuksilla.
- Ensimmäinen korjattu 100k kirjasi 42 104 376 ja 152 703 628 kauppaa.
  Päivän 16 kohdalla aika oli 144,09 s ja työympäristön yhteys katkesi.
  Viimeisen kymmenen päivän 21,00 s/päivä on poikkeava havainto.
  Syytä ei voi osoittaa jälkikäteen. Ei poistettu yksittäisiä hitaita
  kierroksia eikä käytetä jaksoa suorituskyvyn ennusteeseen.
- [Uusinta, myös CUDA-tapahtumilla](experiment_results/gpu_history_joint_timed100.json):
  42 119 981 ja 152 740 579 kauppaa. Päivät 1–10 yhteensä 19,92 s
  ja 11–20 yhteensä 40,16 s (4,02 s/päivä), päivä 16 nyt 3,79 s ilman
  koko ikkunan sulkua. Kaupanteon GPU-kutsut veivät päivinä 11–20
  yhteensä 24,17 s ja kirjanpidon sulkeminen 3,68 s. Suurin
  yhtäaikainen kuittimäärä 4 698 405. Aika on seinäkello; CUDA-väli
  kahden kutsun välillä ei mittaa erikseen GPU:n aktiiviaikaa.
  Prosessiaika ei ole sama kuin aika hyödylliseen CPU-työhön.
  Varaukset 11,79 GB, prosessin suurin fyysinen muisti 4,49 GB
  ja sitoumus 16,72 GB. Prosessihuippu sisältää alkutarkistukset.

## Mahtuuko miljoona?

Desimaaliset GB, W=4 096, lohko 25 600 (40 lohkoa), siirto 2^22.
Arvio perustuu taulukoihin, ei miljoonan talouden toteutuneeseen korkeimpaan
muistinkäyttöön. 100 tuotetta ja 100 suunnattua yhteyttä, ei tiheää
N × N -ystävämatriisia.

- Talouden oma GPU-arvio 66,99 GB. Mittarin, 12 sivun ja täyden
  ryhmävaran kanssa yhteensä 82,18 GB. Varmistusraja sisältäen
  10 % ja 1 GB: 91,40 GB vapaata GPU-muistia. Laitteen nimelliskoko ei
  ole sama kuin ohjelman käynnistyshetkellä saatavilla oleva muisti.
- Käytössä oleva tilapeili 4,06 GB ja normaalien 10 päivän
  havaittu ruuhka-arvio kuiteille 36,70 GB. Noin 41 GB ennen
  käyttöjärjestelmää, puskureita, tallennusta ja muuta käyttöä.
  Enimmillään pelkkä sallittu 32 tavun kuittivarasto voisi tarvita
  51,2 GB. Varautuminen 64 GB:n keskusmuistilla on välttämätöntä.
- [Windowsin sitoumuskoe](experiment_results/gpu_history_commit_laptop.json):
  kannettavan kolmessa lyhyessä 2 GiB:n CUDA-varauksessa laitetavua
  kohti vapaa järjestelmätason sitoumusvara pieneni mediaanilla
  0,908 tavua. Fyysisen RAMin käyttö ei kasvanut vastaavasti.
  Jos tornin ajuri toimisi samoin myös suurilla varauksilla, tarvittaisiin
  vähintään noin 116 GB sitoumusvaraa (82,18 × 0,908 + 41),
  mahdollisesti enemmän. Tämä **ei** tarkoita 116 GB fyysistä
  keskusmuistia, vaatimusta tietylle sivutustiedostolle eikä mittausta
  tornissa. Tarkista siellä vapaa RAM, sitoumusvara ja GPU erikseen
  muuttamatta käyttöjärjestelmän asetuksia.
- Tämä ei anna lähtölupaa miljoonalle. Koekoodi hyväksyy edelleen
  enintään 100 000 henkilöä ja tarkastaa alkuperäisen RAM- ja
  GPU-turvamarginaalin. Vanhassa rahamittarissa on lisäksi lyhyet
  osoitteet. Tarvitaan koko tilan tallennus- ja jatkotesti, koe
  suuremman GPU:n ajurilla sekä ratkaisu pitkäksi venyviin vuoroihin.

## Ryhmän vaikutus vakioidulla muistilla

Uusi vertailu: [20k todellinen tallenne](experiment_results/gpu_history_joint_cross20.json)
ja [100k kuormitus](experiment_results/gpu_history_joint_cross100.json).
Ensimmäisessä 20 000:n oikea tallenne kierrokselta 3 000, toisessa sama tila
viitenä kytkettynä kopiona. Kummassakin kahdeksan uutta kymmenen päivän
jaksoa, järjestys 512, 1 024, 2 048, 4 096 ja sama toisinpäin. Kummankin
sisällä sama muisti, sama raportointilohko (20k: 3 200; 100k: 6 400),
kuitit, ajastimet ja sama päivän 3 000 päättävä tila kaikilla leveyksillä.
Käytössä aina 100 tuotetta ja 100 aktiivista tuttavaa. G60-päivä sisältää
molemmat kysyntävaiheet, kaikki päivän päivitykset sekä yhden osuuden
kymmenen päivän rahakirjanpidon sulkemisesta. Aika ei sisällä levyn,
verkoston erillisraportin, alkuvarauksien eikä tarkistuskierrosten aikaa.
Samanaikaiselle ostajajoukolle annettu yläraja ei ole GPU:n ydinluku.

| Ostajien yläraja | 20k s/pv | 100k s/pv | Aikakerroin | Ryhmiä/pv 20k → 100k | Vanhentuneita / 100 kauppaa 20k → 100k |
|---:|---:|---:|---:|---:|---:|
| 512 | 1,299 | 5,715 | 4,40 | 57,5 → 213,1 | 7,85 → 1,59 |
| 1 024 | 1,109 | 4,757 | 4,29 | 33,7 → 116,0 | 12,93 → 3,21 |
| 2 048 | 1,112 | 4,279 | 3,85 | 33,8 → 65,8 | 12,91 → 6,45 |
| 4 096 | 1,100 | 4,146 | 3,77 | 33,7 → 39,8 | 12,99 → 12,59 |

**Kaksi eri vertailua:** 20k/512 → 100k/2 048 kasvattaa väkiluvun
viisinkertaiseksi, ajan 3,29-kertaiseksi ja kauppamäärän lähes
viisinkertaiseksi. Tarjousten vanheneminen hieman vähenee. Jos molemmat
käyttävät jo 2 048:aa, ajankerroin on 3,85. Hyöty ei siis tule pelkästä
väestön lisäämisestä. Max 4 096 tuo 100k:lle vain 3,1 % lisäsäästön
2 048:aan nähden ja lähes kaksinkertaisen määrän vanhentumisia kauppaa
kohti. 20k:ssa verkon ryhmäjako rajoittaa 1 024:stä ylöspäin eikä
suuremman leveyden asettaminen edes muuta ensimmäisen päivän ryhmäjakoa.
2 048 sopii ensimmäiseksi tutkittavaksi 100k:ssa, ei tuotanto-oletukseksi.

100k 512 → 2 048: kummankin vaiheen inventory-kutsujen CUDA-ajat
yhteensä 3,834 → 2,561 s/päivä eli noin 89 % koko 1,436 s säästöstä.
Pelkkä kirjanpidon sulkeminen 0,234 → 0,226 s/päivä.
Kauppamäärien ero +0,04 %, elintasokeskiarvot 46,14 ja 46,17.
Nämä ovat lyhyen yhteisestä tilasta tehdyn laskennan herkkyystietoja.
Eivät itsenäisiä havaintoja elintason riippuvuudesta väkiluvusta eivätkä
näyttöä pitkien suhdanteiden, rahan tai eriarvoisuuden vastaavuudesta.

## Miljoona samalla suunnatun verkon ryhmittelysäännöllä

[Uusi varastohaun koe](scripts/gpu_scale_pass.py) käyttää [G42:n
varastohakua](scripts/parallel_lab/population_gpu.py) 10k G60-tallenteiden
pohjalta. Nyt koko 100k tai 1M suunnattu verkko ryhmitellään uudelleen
alkuperäisten 10k ryhmien kopioinnin sijasta. Siemen 2161, verkon
laajennus 2281. Osoitteita siirretään säilyttäen samat yksipuoliset
ja molemminpuoliset kontaktit, ei muodosteta puuttuvia vastasuhteita.
Esimerkiksi päivän 3 000 miljoonassa yksipuolisia 7 614 800 sadasta
miljoonasta suunnatusta yhteydestä. Kaikki saldot ja myöhemmät
kirjaukset yksilöllisiä. Alkutietojen toistuminen ja välimuisti voivat
suosia tätä koetta. Ei yhtä miljoonaa riippumatonta hinnoitteluhistoriaa.

Ensin [10k ja 100k varmennus](experiment_results/gpu_scale_pass_smoke3000.json).
Sitten kolme ajastettua toistoa per solu ja erillinen tarkistus.
[1 500](experiment_results/gpu_scale_pass_middle1500.json) aloitettiin
leveästä, [3 000](experiment_results/gpu_scale_pass_final3000.json)
kapeasta, väestöjen järjestys vaihtui leveyksittäin. Varaston, kitkan
ja muuttuvien kirjausten tarkistukset joka toistossa. Useamman ryhmän
tapahtumakohtainen tarkistus ja yksittäisten korien vertailu erikseen.
Kellotuksessa ainoastaan varastopaketti ja -haku. Ei päivän aloitusta,
suoraa kulutusta, verkon rakentamista tai väritystä, hintojen ja
tottumusten oppimista, valmistusta, raportteja tai tallennusta.
Rajattu työkuorma: 3 072 yrityksen testipuskuri; suurin havaittu
1 191. Ylitys hylkää koko kokeen eikä ohita vaihtoehtoja.

| Lähtöpäivä | Leveysraja | 100k s | 1M s | Aikasuhde | Jaettuun osoitteeseen 100k → 1M | Vanhentuneita / 100 kauppaa |
|---:|---:|---:|---:|---:|---:|---:|
| 1 500 | 512 | 1,069 | 10,138 | 9,49 | 40,08 → 5,18 % | 2,26 → 0,24 |
| 1 500 | 2 048 | 0,679 | 6,518 | 9,59 | 83,28 → 19,00 % | 8,89 → 0,97 |
| 1 500 | 4 096 | 0,621 | 5,886 | 9,48 | 94,77 → 33,89 % | 14,04 → 1,96 |
| 3 000 | 512 | 1,047 | 10,104 | 9,65 | 40,09 → 5,17 % | 2,38 → 0,25 |
| 3 000 | 2 048 | 0,708 | 6,567 | 9,28 | 83,34 → 18,96 % | 8,75 → 1,03 |
| 3 000 | 4 096 | 0,684 | 6,009 | 8,78 | 94,77 → 33,81 % | 15,30 → 2,10 |

Jaettu osoite = yhteys vastapuoleen, jonka tuntee samassa ryhmässä
vähintään toinenkin ostaja. Ei tarkoita, että nämä ostajat myös haluavat
saman tuotteen tai että kauppa epäonnistuu. Vanhentumiset on suhteutettu
toteutuneisiin kauppoihin, eivät kaikkiin yrityksiin. Aika on kolmen
toiston mediaani, kauppasuhteet lasketaan toistojen lukumääristä.
Erityisesti joissain 100k:n leveissä mittauksissa ensimmäinen toisto oli
seuraavia hitaampi. Siksi yksittäisten prosenttien eroista ei päätellä
yleistä paremmuutta.

100k/512 → 1M/4 096 kesti **5,51- ja 5,74-kertaisesti**. Miljoonassa
varastokauppoja toteutui lähtötilasta riippuen noin 15,81 tai 17,24
miljoonaa, ei vähemmän vaihtoehtoja henkilöä kohti. CPU:lla ryhmien
erillinen kokoaminen vei tässä kokeessa 5,7–6,2 s miljoonalle,
ei sisälly taulukkoon; [eri kokeessa sama työ GPU:lla](GPU_CALENDAR_AND_QUOTES.md).
Laskenta-aika kasvaa lähes lineaarisesti kiinteällä leveydellä. Jos kaikki
päivät olisivat kuten nämä osakokeet ja varastovaihe veisi 70,1 %
myös tornilla, karkea herkkyyslasku (ei ennusteväli) olisi

    tunnit = (16 447,4 / 3 600) × [0,701 × varastovaiheen aikakerroin + 0,299 × 10].

| 100k vertailu | 1M ryhmä | 3 000 kierroksen laskennallinen tavoite tornissa |
|---|---:|---:|
| 512 | 512 | 44,0–44,6 h |
| 512 | 2 048 | 33,2–33,7 h |
| 512 | 4 096 | 31,3–32,0 h |

**Ei** koko kierroksen miljoonan mittausta eikä nykyisellä ohjelmalla
luvattua ajoaikaa. Osuus 70,1 % mitattiin eri 100k:n G60-kuormassa
kannettavalla eikä RTX PRO 6000:ssa. Varastohaku tässä alkaa päivän
sulkemisen jälkeisestä tilanteesta eikä kanna koko päivän kirjanpitoa.
Myös verkon kasvu, tulonjako ja kriisit voivat
muuttaa kauppojen määrää ja lukituksia. Tarkka uusi rahamittaus,
muistin sovitus, levytallennuksen toteutuva kustannus ja vikaantumiset
voivat muuttaa aikaa. Kahden tai kolmen vuorokauden työvaraus on
varovaisempi kuin laskennallinen tavoite, jos ensin saadaan
riittävä muisti ja luotettava jatko.

## Molemmat kauppavaiheet ja oma tuotanto

[Päiväkoe](scripts/gpu_scale_turn.py) käyttää samoja osoitteita,
käänteisiä yhteyksiä, ryhmiä ja järjestystä kuin yllä oleva varastokoe.
[Testi](tests/test_gpu_scale_turn.py) vertaa näiden tunnisteita.
Nyt mitataan myös henkilökohtaisen historian avaaminen, ennen omaa
vuoroa myytyjen tavaroiden kirjaaminen, valmistautuminen, kulutuskaupat,
oma tuotanto, varastokaupat, loppuvalmistus, pilaantuminen ja viiden
muuttuvan tarjoustiedon päivitys ennen seuraavaa ryhmää. Kukin henkilö
käy koko oman vuoronsa. Ei kaikille yhteistä kulutuskauppojen loppurajaa.

Jokainen myynti muuttaa varastoa heti. Ennen myyjän omaa vuoroa
saapuneet tapahtumat puretaan myyntijärjestyksessä. Sen jälkeenkin
saldot muuttuvat, mutta vasta seuraavana päivänä tarvittavaa historiaa
ei tallenneta. Vain alkuperäiset, muuttumattomat 10k lähtökentät
voidaan lukea samasta osoitteesta. Siksi suurimman kokeen 10,53 GB:n
laitevaraus **ei** ole miljoonan jatkuvan simulaation muistitarve.
Ei mukana: alustus, verkon vaihto, ryhmien kokoaminen, seuraavaa päivää
varten tarvittava tila, kulttuurikorin päivitys, rahavirtojen seuranta,
päiväraportit ja tallennus. Eri osakokeiden aikoja ei saa summata.

### Tarkistukset

Kummastakin lähtötilasta ajettiin ensin kaikki 10 000 henkilöä
kahdella tavalla G60-verrokkia vasten:

1. Toisistaan riippumattomissa ryhmissä ei ollut yhtään yhteistä
   myyjää tai ostajaa. Alkuperäinen G60 haki kaupat itse. Toteutui
   795 813 ja 813 135 kauppaa, ei yhtään vanhentunutta tarjousta.
2. Tavallisissa kilpailevissa ryhmissä [erillinen tarkistin](scripts/gpu_scale_order.cu)
   sovelsi toteutunutta yritysjärjestystä G60-kirjanpitoon.
   Toteutui 788 526 ja 806 124 kauppaa. Myös hylkäykset ja
   vanhentumiset tarkistettiin. Tämä ei ole riippumaton todiste siitä,
   että valittiin paras kaikista vaihtoehdoista.

Jokaisessa tarkistuksessa 1 822 000 000 tarjouskenttää täsmäsi.
Lisäksi verrattiin muun muassa saldoja, valmistusta, paikallista muistia
vuoron vaiheissa, uusia julkisia tarjouksia, kitkaa ja pilaantumista.
Vertailu koskee saman päivän ratkaisuja, ei seuraavan päivän oppimista.
100k ja 1M tarkistettiin ilman rinnakkaista verrokkia: ehjät saldot ja
tarjoukset, laskurit, vapautuneet lukot ja myyntikirja. Yhteinen tila
80 kuitille henkilöä kohti ei rajoita yksittäistä myyjää. Yritysraja
10 000 per henkilö per vaihe, huippu 1 333. Rajan tai kirjaustilan
ylitys hylkää kokeen. Ei vaihtoehtojen karsintaa.

### Aika ja kaupan koostumus

Kolmen toiston mediaanit. [Lähtöpäivä 1 500](experiment_results/gpu_scale_turn_middle1500.json)
leveimmästä ryhmästä alkaen ja [3 000](experiment_results/gpu_scale_turn_final3000.json)
kapeimmasta. Yritysten vanhentumiset per sata toteutunutta kauppaa
molemmista vaiheista yhteensä, laskettu toistojen lukumääristä.

| Päivä | Ryhmäraja | 100k s | 1M s | Aikasuhde | Vanhentumiset 100k → 1M | Kauppoja 1M, milj. |
|---:|---:|---:|---:|---:|---:|---:|
| 1 500 | 512 | 4,097 | 39,953 | 9,75 | 1,76 → 0,18 | 79,06 |
| 1 500 | 2 048 | 2,761 | 25,681 | 9,30 | 7,06 → 0,72 | 79,06 |
| 1 500 | 4 096 | 2,608 | 23,177 | 8,89 | 12,49 → 1,45 | 79,05 |
| 3 000 | 512 | 4,057 | 38,659 | 9,53 | 1,80 → 0,18 | 80,92 |
| 3 000 | 2 048 | 2,776 | 25,300 | 9,11 | 6,81 → 0,73 | 80,91 |
| 3 000 | 4 096 | 2,626 | 23,214 | 8,84 | 12,22 → 1,46 | 80,90 |

Verrattaessa **100k/512 → 1M/4 096** aika kasvoi 5,66- ja
5,72-kertaiseksi, joten laite käsitteli noin 1,75 kertaa enemmän
henkilöitä sekunnissa. Edellistä herkkyyslaskua samalla 70,1 %:n
oletuksella sovellettaessa 31,8–32,0 h verrattuna kiinteän 512:n
44,2–44,9 tuntiin. Tämä on jakautumisoletus laskenta-ajasta, ei
mittaus osuuden suuruudesta. Ei suora miljoonan
kierrosaika tornikoneella.

Saman väkiluvun sisällä 512 → 4 096 muutti kokonaiskauppamäärää
alle 0,2 %. Silti **kulutusvaiheen** kauppoja syntyi 100k:ssa
8,60 ja 10,49 % enemmän, miljoonassa vain 1,12 ja 1,38 % enemmän.
Lukumäärä ei kerro kulutettua tavaramäärää, saavutettua elintasoa
tai välityskaupan määrää. Muutos koskee koko ryhmittelyä, myös
aiempia kauppoja ja hintapäivityksiä, ei vain lukituksia.
Kahdesta toistetusta lähtötilasta ei voi päätellä pitkän aikavälin
dynamiikkaa. Varmista se erikseen ennen leveyden vaihtoa.

### Mikä nopeutuu juuri väestön kasvaessa?

Samaan yllä kuvattuun päiväkokeeseen lisättiin kaksi muuta siementä.
Valinta tehtiin **ennen** niiden nopeusmittauksia. Viidessä 10k-ajossa
2161–2165 tarkasteltiin 500:n välein tallennettuja tiloja, joille on
alkuperäinen seuraava päivä (501, 1 001, 1 501, 2 001 ja 2 501).
Näistä 25 päivästä pienin vanhentumattomien ehdotusten määrä oli
846 786 ja suurin 1 040 741. Samat kaksi päivää olivat ääripäät myös
kauppamäärässä: 689 226 ja 845 527. [Päivälokien tunnisteet](experiment_results/gpu_turn_latency.json).
Tämä ei ole satunnaisotos. Alun ruuhka, vaillinainen tuttavapiiri ja
yksittäisen erittäin pitkän vuoron aiheuttama katkos eivät sisälly.

[Hiljainen](experiment_results/gpu_scale_turn_quiet2164.json): 2164,
päivästä 2 000, ensin 512. [Vilkas](experiment_results/gpu_scale_turn_busy2165.json):
2165, päivästä 500, ensin 4 096. Kummassakin 100k, 1M, 1M, 100k.
Sama laite ja samat päätösytimet kuin yllä. Vain yhden päivän
laajennettu verkko, ei aitoa miljoonan kasvuhistoriaa. Kummassakin
riippumaton ja kilpailun järjestyksen tarkistava 10k-vertailu kuten
yllä. Alkuperäisten päivien täsmällistä toisintoa ei oleteta:
kilpailutarkistuksessa toteutui 689 241 ja 846 452 kauppaa.

| Lähtötila | 100k s (512 / 4 096) | 1M s (512 / 4 096) | 512 → 512 | 4 096 → 4 096 | 512 → 4 096 |
|---|---:|---:|---:|---:|---:|
| 2164 / 2 000 | 3,370 / 2,236 | 32,870 / 20,721 | 9,75× | 9,27× | 6,15× |
| 2161 / 1 500 | 4,097 / 2,608 | 39,953 / 23,177 | 9,75× | 8,89× | 5,66× |
| 2161 / 3 000 | 4,057 / 2,626 | 38,659 / 23,214 | 9,53× | 8,84× | 5,72× |
| 2165 / 500 | 4,290 / 2,803 | 41,179 / 24,787 | 9,60× | 8,84× | 5,78× |

Viimeiset kolme saraketta ovat 1M:n ja 100k:n **ajan suhteita**.
Laskettu pyöristämättömistä kolmen toiston mediaaneista.
Suurin ero 100k:ssa pisimmän ja lyhimmän toiston välillä 3,73 %
lyhimmästä, miljoonalla 0,33 %. Nämä eivät mittaa vaihtelua
laitteiden välillä eivätkä epävarmuutta tulevassa talousajossa.

- Pelkästä kymmenkertaisesta väkiluvusta: henkilöitä sekunnissa
  512:lla 1,025–1,049 ja 4 096:lla 1,079–1,131 kertaa enemmän
  (nopeuskerroin on 10 jaettuna taulukon aikakertoimella).
- Pelkästä 512 → 4 096 muutoksesta: 100k:ssa nopeuskerroin 1,51–1,57
  ja 1M:ssa 1,59–1,72. Leventämisen nopeuskertoimien **suhde**
  samasta lähtötilasta on 1,053–1,097. Suurin osa mahdollisesta
  laitehyödystä on siis käytettävissä jo 100k:ssa. Vertailu aiemmin
  ehdotettuun 100k/2 048 -asetukseen (1M/4 096) antoi kahdesta
  2161:n tilasta ajan suhteeksi 8,36–8,39, ei 5,7.
- Miljoonalla ryhmän leventäminen säästi mitatusta kaupankäyntiajasta
  37–42 %. Kokonaiskauppamäärän muutos alle 0,04 %, mutta suorien
  kulutuskauppojen määrä (ei tavaramäärä) kasvoi
  1,12–2,09 %. Sadallatuhannella vastaava lisäys 8,60–15,98 %.
  Vanhentumisia 1M/4 096:lla 0,98–1,68 sataa kauppaa kohti,
  100k/512:lla 1,20–2,11. Suurempi väestö antaa ennen kaikkea
  **tilaa rinnakkaisuudelle pienemmällä päällekkäisyydellä**.
  Ei päätelmää pitkäaikaisista hyvinvointi- tai rahavaikutuksista.
- Aiemmalla 70,1 %:n herkkyysoletuksella kaikkien neljän lähtötilan
  laskennallinen 3 000 päivän aika tornilla olisi 44,2–44,9 h
  kiinteällä 512:lla ja 31,8–33,4 h siirryttäessä 512:sta 4 096:een.
  Tämä riippuu oletuksesta, että muun työn määrä henkilöä kohden
  ei muutu. Tornin alkuperäiseen 100k-aikaan ei sisältynyt uutta
  maksureittimittaria. Ei ajanvarausta, muistivarmennusta tai
  nykyisen ohjelman hyväksyntää miljoonalle.

## Missä leventäminen lakkaa kannattamasta?

Toistetaan ylempi koe eri ryhmärajoilla. Sama laite, ohjelmaydin, alkuhistoria,
henkilöt ja verkko. [Päivästä 1 500](experiment_results/gpu_scale_turn_wide_middle1500.json)
kasvava ja [päivästä 3 000](experiment_results/gpu_scale_turn_repeat_final3000.json)
laskeva järjestys. Koko [ensimmäinen laskeva sarja](experiment_results/gpu_scale_turn_wide_final3000.json)
säilytettiin mutta jätettiin vertailusta pois: yhden 8 192:n toiston
kello näytti 110,03 s. Windows kirjasi mittausjaksolle valmiustilan.
Kellosta ei vähennetty mitään. Koko sarjan uusinnassa 8 192:n ajat
22,320 / 22,336 / 22,345 s. Ei muutoksia virranhallintaan.

| 1M ryhmäraja | Ryhmiä | Jaetut kontaktit | Vanhentumiset / 100 kauppaa | Aika s, 1 500 / 3 000 | Koetaulukot, GB |
|---:|---:|---:|---:|---:|---:|
| 4 096 | 261 | 33,81–33,89 % | 1,45–1,46 | 23,181 / 23,214 | 10,53 |
| 5 120 | 213–214 | 40,09–40,15 % | 1,81–1,82 | 22,770 / 22,797 | 11,25 |
| 6 144 | 179 | 45,71–45,79 % | 2,16–2,19 | 22,434 / 22,562 | 11,98 |
| 8 192 | 140 | 55,02–55,12 % | 2,91–2,95 | 22,172 / 22,336 | 13,43 |

5 120 on suhteessa miljoonaan sama kuin 512 suhteessa 100 000:een.
Molemmilla noin 40 % osoitteista oli ryhmän sisällä yhteisiä ja
vanhentumisia yhteensä noin 1,8 sataa kauppaa kohti. Tulos **ei**
ole yleinen vakio: suosituimmat myyjät eivät voi tässä kuormitustavassa
keskittyä alkuperäistä suuremmiksi. 4 096 → 8 192 vähensi ryhmien
lukua 46 %, mutta vei ajasta pois vain 3,8–4,4 %, kaksinkertaisti
vanhentumiset ja vaati 2,90 GB lisää laitetyötilaa. Siksi 4 096 on
luonteva seuraava vertailupiste, ei väite optimaalisesta ryhmästä.

8 192 vaatisi täydessä rahaseurannassa myös uuden kuittipuskurin.
Nykyinen tarkistus varaa pahimpaan tilanteeseen 2^22 + leveys ×
10 000 tapahtumaa: 8 192:lla 86 114 304, mikä ylittää 26 bitin
osoiterajan. Tätä tarkistusta ei ole lievennetty. Laajennus koskee
vain miljoonan osoitteen yksittäistä päivää ilman kyseistä havainnoijaa.

## Rahakirjan sulkeminen miljoonalle osoitteelle

**Kymmenkertaisessa väestössä raportointi ei saa samanlaista
rinnakkaisuusetua kuin ostoskorin haku.** Mittaus [kypsästä
taloudesta](experiment_results/gpu_scale_ledger_mature.json) ja
[alkuhuipusta](experiment_results/gpu_scale_ledger_opening.json).
RTX 4090 Laptop, Idle, yksi GPU-työ kerrallaan, kahdeksan Rayon-työntekijää.
Kymmenen päivän **yhden** jakson sulkeminen, kolme toistoa samoista
kuiteista, taulukossa kokonaisaikojen mediaani. Järjestys 100k, 1M
ja toisessa kokeessa 1M, 100k. Ei mitattu tornissa.

| 10k lähde, siemen 2161 | Kauppoja 1M | 100k, s | 1M, s | Aikasuhde | 1M, s/päivä |
|:--|--:|--:|--:|--:|--:|
| 3 001–3 010, jatko alkuperäisestä tallenteesta | 822 009 900 | 1,875 | 19,691 | 10,50 | 1,969 |
| 11–20, ensimmäiset 10 päivää mukana alustuksessa | 1 530 889 800 | 2,733 | 28,885 | 10,57 | 2,889 |

Vain lähdetalouden 10 000 henkilöä tekivät päätöksiä. Sadan tuotteen
ja sadan suunnatun tuttavapaikan laajuus pidettiin. Alkuhuipussa vasta
10–19 täyttä paikkaa. Alkuperäisten 8 220 099 ja 15 308 898 vaihdon
sekä niiden sulkemisen kaksoistarkistus ennen osoitemuutosta.
[Laajennus](scripts/gpu_scale_ledger.cu) siirtää jo toteutuneen
kaupan toisen osapuolen eri kopioon samalla parikohtaisella siirtymällä.
Vastakkaiseen suuntaan siirtymä vaihtaa merkkiä. Tämä pitää myös
myöhempien päivien saman kumppanin palautukset samoina. Se ei
muodosta puuttuvia vastasuhteita tai tee uusia kauppoja.

Lohko 25 600 henkilölle, kuittipuskuri 2^22, viimeinenkin osalohko mukana.
Kellotuksessa ovat CPU-koonti lohkopareista, siirto GPU:lle ja purku,
molemmat kirjaukset, palautusten yhdistys, kaikki tuotekohtaiset
loppusummat ja avainmäärän tarkistus. Kokonaista miljoonan kuittinippua
ei varattu kerralla: jokainen lohko luotiin ja järjestettiin etukäteen,
ja kaikkien lohkojen ajat laskettiin yhteen toistoittain. Ei sisällä
alkuperäistä kirjausta päivän aikana, ulossiirtoa, mittausaineiston
muodostamista, levytallennusta tai riippumatonta tarkistusta. Oikeassa
kokonaisajossa CPU:n lukemat jaksot voivat olla pirstaleisempia ja muisti
kuormitetumpi. Lämpimät toistot eivät kuvaa sivutukseen joutuvaa ajoa.

- Miljoonan tarkistuksessa 8 × 100 × 1 000 000 henkilökohtaista lukua
  jokaisessa toistossa ja 14 × 100 koontiarvoa. Lisäksi kummankin
  osapuolen lukumäärät ja täsmälleen odotettu määrä yksilöllisiä
  (henkilö, tuote, kumppani tai vastike) -avaimia. Suurin poikkeama
  alle 0,0001 kertaa sallittu virheraja, ei bittivertailu.
- Sama kuitti tarvitsee kaksi lukua vain, jos osapuolet ovat eri
  lohkoissa. Keskimäärin 1,75 lukua 100k:lla ja 1,97 miljoonalla.
  Lukumäärä kasvoi noin 11,3-kertaiseksi, aika 10,5–10,6-kertaiseksi.
  Yhtä lukua kohti työ jopa nopeutui. Kasvu ei jatku neliöllisesti:
  lukujen määrä on korkeintaan kahdesti kauppojen määrä.
  Alkuhuipun 3 023 487 905 lukua vaativat yli etumerkillisen 32 bitin
  laskurin. Seuranta käyttää Pythonin kokonaislukua, osapuolilaskurit
  on erotettu ja rajattu lohkoittain.
- Kaikki kuitit säilyivät 24 tavussa. Miljoonan luettavat siirrot
  olivat 38,96 ja 72,56 GB. Yksi henkilölohko vaati tästä enintään
  1,00 tai 1,88 GB kuittitilaa. **Ei ole** koko jakson muistitarve:
  kertaalleen tallennettuna kuitit yksin olisivat 19,73 ja 36,74 GB.
- Jos kaikki 300 jaksoa maksaisivat kypsän ikkunan verran, tämä
  sulkemisvaihe yksin veisi noin **1 h 38 min** tällä kannettavalla.
  Ei koko rahamittauksen hinta eikä tornin lisäaika. Ei lisätä toiseen
  kellotukseen, jossa sulkeminen jo sisältyy päivään. Jatkossa on
  varmistettava erityisesti ajan ja muistin riittävyys samanaikaisesti.


## Katko ja jatko tilikauden rajalla

[Palautuskoe](scripts/gpu_history_restart.py) käyttää vain paikallista
väliaikaistiedostoa eri tunnisteella. Se ei tuota G60-tuotantotallennetta.
Tapahtumajärjestys saa haarautua uudelleen, mutta palautetun tilan on
vastattava **samaa** ennen katkoa tallennettua sisältöä. Ensimmäisen
kymmenpäiväisen kirjan sulkemisen jälkeen kirjoitus, tiedoston pakotettu
tyhjennys levylle, alkuperäisten taulukoiden vapautus ja luku. Tiedoston
tilarunko käyttää alkuperäisen arkiston tavumuotoa, ei GPU:n sisäistä
lyhyttä koodia. Loppuosassa mm. yhteenvetomittareiden historia,
edellinen kulutus, ajotiedot ja tarkistussummat. Ei lueta ulkopuolisia
kokeellisia tiedostoja, ei kirjoiteta alkuperäisiin ajohakemistoihin.

| Alku | Katko | Runko, tavua | Kirjoitus s | Luku ja tarkistus s | Kaupat 10 + 10 päivää |
|---|---:|---:|---:|---:|---:|
| [10k](experiment_results/gpu_history_restart_trial10.json) | 3 010 | 569 134 708 | 1,85 | 3,36 | 8 258 692 + 7 335 421 |
| [20k](experiment_results/gpu_history_restart_pair20.json) | 2 510 | 1 132 649 524 | 3,25 | 5,40 | 15 794 413 + 16 687 178 |
| [20k](experiment_results/gpu_history_restart_pair20.json) | 3 010 | 1 123 111 507 | 3,83 | 5,87 | 16 377 910 + 15 961 042 |

Kaikissa tapauksissa CuPyn käyttämät taulukot kuluttivat välillä nolla
tavua sen omassa muistivarannossa (ei väite vapaasta GPU:sta).
Tilarungon SHA-256, historia, skalaarit, edellisen päivän kulutuksen
bittiesitys ja seuraava ryhmäjako täsmäsivät. Jatketun päivän toteutunut
aloitusjärjestys vastasi ennen katkoa laskettua; 48 päivittäistä ja
14 reittimittaria sekä henkilökohtaiset saldot tarkistettiin kummassakin
ikkunassa rinnakkaiskirjanpidolla. Kaikkiaan 80 414 656 kauppaa.
Ei arvio tuotantoajon nopeudesta. Ei vielä testi prosessin kaatumisesta,
kesken avoimen kirjan tehdystä jatkosta, miljoonan tilasta eikä
kirjoitusnopeudesta toisen koneen levylle. Noin 56–57 GB/tallenne on
karkea lineaarinen levyarvio, jos sisältö henkilöä kohti säilyy.

## Toistaminen

Käytä [GPU-ympäristöä](GPU_TOWER_START.md), alkuperäisiä paikallisia
tallenteita ja [testejä](tests/test_gpu_history_probe.py). Yksi ajo
kerrallaan, ei toisen ajon päälle. Tallenteiden SHA-256-tunnisteet
ovat koosteissa. Alkuperäisiä henkilötietueita ei julkaista.
Alla PowerShell-esimerkkejä: jokainen tulos uuteen tiedostoon, ei osa
GitHubin postiprotokollaa. Aiemman 20k-alkutestin pienempi kirjaustila
on korvattu automaattisella varauksella; sen toisto ei siksi ole sama
muistimittaus. Uusien kokeiden ajastukset ja suojat ovat lisäkustannuksia.

~~~powershell
$a = 'runs/gpu10_money_routes_2161'
$b = 'runs/gpu20_money_routes_2161'
$x = "$a/gpu_0003000"
$y = "$b/gpu_0003000"
$all = @('gpu10_money_routes_2161','gpu10_money_routes_2162','gpu10_money_routes_2163','gpu10_money_routes_2164','gpu10_money_routes_2165','gpu20_money_routes_2161')
$paths = @(foreach ($r in $all) { foreach ($i in 1..6) { 'runs/{0}/gpu_{1:D7}' -f $r,($i*500) } })
$frames = @($paths[0],$paths[5],$paths[11],$paths[17],$paths[23],$paths[29]) + $paths[30..35]
$short = $paths[30,33,34,35]
& $py -m scripts.gpu_history_size @paths --out tmp/archive.json
& $py -m scripts.gpu_history_short @short --width 2048 --days 5 --pairs 1 --out tmp/guard.json
& $py -m scripts.gpu_history_short "$b/gpu_0002500" --width 2048 --days 6 --out tmp/spill.json
& $py -m scripts.gpu_history_frame @frames --width 2048 --days 2 --out tmp/frames.json
& $py -m scripts.gpu_history_feed --size 3200 12800 --chunks 20 22 --repeats 2 --out tmp/feeds.json
& $py -m scripts.gpu_receipt_envelope --box tmp/gpu_exchange_box --jobs laptop-10k-01 laptop-010k-m2162 laptop-010k-m2163 laptop-010k-m2164 laptop-010k-m2165 laptop-020k-m2161 tower-020k-m2161 tower-100k-01 --out tmp/envelope.json
& $py -m scripts.gpu_history_commit --blocks 8 --out tmp/commit.json
& $py -m scripts.gpu_history_joint $x --out tmp/j10.json
& $py -m scripts.gpu_history_joint $y --widths 2048 3072 3072 2048 --out tmp/j20.json
& $py -m scripts.gpu_history_joint $y --copies 5 --widths 2048 4096 4096 2048 --out tmp/j100.json
& $py -m scripts.gpu_history_joint $x --shared --audit-twice --chunk 2097152 --out tmp/shared10.json
& $py -m scripts.gpu_history_joint $y --copies 5 --alternating --audit-twice --chunk 4194304 --widths 4096 4096 4096 4096 --out tmp/shared100.json
& $py -m scripts.gpu_history_joint $y --copies 5 --shared --transit abba --audit-twice --chunk 2097152 --widths 4096 4096 4096 4096 --out tmp/transit.json
& $py -m scripts.gpu_history_joint --cold 100000 --shared --transit on --widths 4096 --chunk 4194304 --out tmp/early100.json
$matched = @('--shared','--transit','on','--guarded','--common-buffer','--chunk','4194304','--widths','512','1024','2048','4096','4096','2048','1024','512')
& $py -m scripts.gpu_history_joint $y @matched --out tmp/cross20.json
& $py -m scripts.gpu_history_joint $y --copies 5 @matched --out tmp/cross100.json
& $py -m scripts.gpu_scale_pass $x --copies 1 10 --widths 512 --repeats 1 --out tmp/pilot.json
& $py -m scripts.gpu_scale_pass $x --copies 10 100 --widths 512 2048 4096 --out tmp/pass3000.json
& $py -m scripts.gpu_scale_pass "$a/gpu_0001500" --copies 100 10 --widths 4096 2048 512 --out tmp/pass1500.json
& $py -m scripts.gpu_scale_turn $x --copies 10 100 --widths 512 2048 4096 --out tmp/turn3000.json
& $py -m scripts.gpu_scale_turn "$a/gpu_0001500" --copies 100 10 --widths 4096 2048 512 --out tmp/turn1500.json
& $py -m scripts.gpu_scale_turn runs/gpu10_money_routes_2164/gpu_0002000 --copies 10 100 --widths 512 4096 --out tmp/quiet2164.json
& $py -m scripts.gpu_scale_turn runs/gpu10_money_routes_2165/gpu_0000500 --copies 10 100 --widths 4096 512 --out tmp/busy2165.json
& $py -m scripts.gpu_scale_turn $x --copies 100 --widths 8192 6144 5120 4096 --out tmp/wide3000.json
& $py -m scripts.gpu_scale_turn "$a/gpu_0001500" --copies 100 --widths 4096 5120 6144 8192 --out tmp/wide1500.json
& $py -m scripts.gpu_history_restart $x --out tmp/res10.json
& $py -m scripts.gpu_history_restart "$b/gpu_0002500" $y --out tmp/res20.json
& $py -m scripts.gpu_scale_ledger --path $x --copies 10 100 --tile 25600 --repeats 3 --out tmp/ledgerm.json
& $py -m scripts.gpu_scale_ledger --cold --copies 100 10 --tile 25600 --repeats 3 --out tmp/ledgero.json
~~~
