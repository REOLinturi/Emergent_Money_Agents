# Väestön koko, suunnatut tuttavuudet ja GPU:n rajat

**Aloita tästä:** [siirto ja tarkistukset RTX PRO -koneella](GPU_TOWER_START.md).
Kokeen tunnus on R / Both, 100 tuotetta ja 100 aktiivista tuttavapaikkaa.
Työn jakaminen GPU:lle ei tarkoita yhtä fyysistä korttia henkilöä kohti.
Yksi kortti palvelee useita samanaikaisia omistajia. Vain henkilökohtaisen
päätöksen sisäinen haku on hänen omansa. Jaetun vastapuolen tilaa ei voi
kopioida lupaukseksi usealle ilman sitovaa tarkistusta. Alla erotetaan
tehdyt kokeet ja tulevien koneiden arviot.

| Henkilöitä | Mitatut kierrokset | s/kierros 101–210 | Oma GPU-varaus, GB | 3 000 kierrosta |
|---:|---:|---:|---:|---|
| 10 000 | [211](experiment_results/parallel_g58mid.json) | 0,622 | 1,19 | arvio 0,52 h |
| 20 000 | [3 000](experiment_results/parallel_g60main.json) | 1,162 | 2,41 | **mitattu 1 h 00 min 42 s** |
| 50 000 | [216](experiment_results/parallel_g59fresh50.json) | 2,665 | 4,72 | arvio 2,22 h |
| 100 000 | [226](experiment_results/parallel_g58fresh100.json) | 4,991 | 9,12 | arvio 4,16 h |
| 1 000 000 | ei koko kierrosta | ei mitattu | laskennallinen 88,43 tai 105,23 | suuruusluokka 42 h, jos mahtuisi |

Lähtökone on yksi RTX 4090 Laptop. Samat täydet listat, eri kokoiset
taloudet. Vertailuikkuna sisältää isäntäkoneen järjestelyt, kaupankäynnin,
markkinan ja mittaririvin, ei käynnistystä, erillistä verkkoanalyysia eikä
tilatiedoston kirjoitusta. [Laskelma](experiment_results/parallel_g61budget.json)
käyttää mitattua alkua, sen jälkeen vakiona päivien 101–210 vauhtia ja
kuutta tallennusta. Vain 20 000:n toteuma sisältää myös alustuksen,
laajan verkkomittauksen ja välipalautuksen. GPU-varaukset ovat
sovelluksen puskureita, eivät koko laitteelta vaadittavaa vapaata
muistia. Muut lyhyet kokeet käyttivät kuuden sivun varausta, pitkä koe
ja tornikoneen oletus kahdeksaa. Mittaukset eivät ole identtisten
kauppojen kellotuksia tai lupaus pitkän ajon muistin riittävyydestä.

20 000:sta 100 000:een väkimäärä kasvoi viisinkertaiseksi mutta
vertailuaika 4,29-kertaiseksi. GPU sai aluksi lisää rinnakkaisia
töitä. Tästä ei voi päätellä, että miljoona käyttäytyisi samoin.
Kohdat G60–G66 lopussa sisältävät pitkän kokeen, kuittitarkistukset,
verkostoaseman, usean laitteen rajat ja menetelmän toiselle koneelle.

## Mitä tarkoittaa sata tuttua?

Kullakin ihmisellä on enintään sata **omaa valintaa**. Jos A valitsee
B:n, B voi vastata A:n käyntiin. B ei siksi joudu ottamaan A:ta omalle
listalleen. Tätä ei pidä myöskään kääntää vastavuoroisuuden kielloksi:
samat kaksi henkilöä voivat itsenäisesti pitää suhdetta arvokkaana.
Tässä vertailussa tuotteita on 100 ja kaikki täytetyt paikat ja kaikki
tuotteet osallistuvat hakuun. Itsenäinen valinta koskee yhteydenottoa,
ei oikeutta käyttää toiselle kuuluvaa tavaraa ilman sopimusta.

Miljoonalla henkilöllä on täysillä listoilla 100 miljoonaa suunnattua
yhteyttä. Jokainen vastaanottaa **keskimäärin** sata valintaa, ei enintään
sataa. Yksi henkilö voi olla 999 999 listalla. Asiakkaan B:lle suuntautuva
yhteys voidaan käsitellä A:n rivillä, eikä B tarvitse miljoonaa omaa
ostopaikkaa. Myyjän varasto, hinnanmuodostus ja hänen kokemansa hyödyt
on silti päivitettävä. Järjestelmän käänteishakemisto ei ole agentin
saatavilla oleva asiakaslista.

Nykyisessä vertailumallissa on tähän nähden merkittävä ero:
[aloitus ja yhteyden lisäys](native/legacy_search/src/lib.rs) voivat
kirjata vastapuolen myös vastaanottajan listalle. Täyden listan
vähiten aktiivinen yhteys korvataan. Tämä ei takaa täysin symmetristä
verkkoa, mutta luo vastavuoroisuutta ohjelmallisesti.
[10 000 hengen toteutuneessa verkossa](experiment_results/parallel_g41memory.json)
kierroksella 2 000 oli 89 376 yksisuuntaista kaarta ja 455 312
molemminpuolista paria. Mediaanihenkilö oli 100 listalla, 99. prosenttipiste
oli 159 ja enimmäismäärä 334.

### Suuri väestö ei itsessään takaa riippumattomuutta

Jos jokainen arpoisi toisista 100 eri henkilöä riippumatta siitä ketkä
hänet tuntevat, vastavuoroisen kaaren odotettu osuus olisi 100/(N-1).
Kahden satunnaisesti valitun eri ihmisen yhteisten tuttujen odotusarvo on
100² (N-2)/(N-1)². Nämä ovat nollamallin lukuja, eivät ennusteita
hyötyperusteiselle verkolle.

| Ihmisiä | Valintoja | Vastavuoroisia, satunnainen | Yhteisiä tuttuja keskimäärin | Aikaa per henkilö, jos 10 s/kierros |
|---:|---:|---:|---:|---:|
| 10 000 | 1 milj. | 1,000 % | 1,00 | 1 000 µs |
| 20 000 | 2 milj. | 0,500 % | 0,50 | 500 µs |
| 50 000 | 5 milj. | 0,200 % | 0,20 | 200 µs |
| 100 000 | 10 milj. | 0,100 % | 0,10 | 100 µs |
| 1 000 000 | 100 milj. | 0,010 % | 0,01 | 10 µs |

Todellisessa verkossa saadaan täsmällinen keskiarvo kaavalla
Σ dᵢ(dᵢ−1) / [N(N−1)], missä dᵢ on henkilön saama valintamäärä.
Kahden korin yhteinen myyjä ei tarkoita, että molemmat haluaisivat
saman tuotteen tai että kummaltakaan evättäisiin kauppa. Erikoistuneen
myyjän ruuhka on mitattava erikseen. Jos esim. miljoonan verkossa
suosituin prosentti kerää puolet valinnoista, jo tämän prosentin
osuus yhteisten tuttujen keskiarvosta on vähintään noin 0,25 (tasajako
ryhmän sisällä), ei 0,01. Tunnettuuden keskittyminen voi olla mallin
tutkimustulos. Sitä ei pidä leikata suorituskykysyistä.

## Muisti

[71 tilataulukkoa](experiment_results/parallel_g41memory.json), 100
tuotetta, 100 paikkaa. Tavumäärä on 143 258 × N + 5 600, kun varastot
ovat f64 ja kontaktihistoriat f32. Luvut ovat desimaaligigatavuja.
Tässä on yhden talouden tallennettava tila, **ei** CUDA-työtilaa,
Python-objekteja, rinnakkaista tarkistuskopiota tai ajopäiväkirjoja.

| Väestö | Osto-, myynti- ja läpinäkyvyystaulukot | Muut taulukot | Yhteensä | 600 raakaa tallennusta, kirjoitettu yhteensä |
|---:|---:|---:|---:|---:|
| 10 000 | 1,20 GB | 0,23 GB | 1,43 GB | 0,86 TB |
| 20 000 | 2,40 GB | 0,47 GB | 2,87 GB | 1,72 TB |
| 50 000 | 6,00 GB | 1,16 GB | 7,16 GB | 4,30 TB |
| 100 000 | 12,00 GB | 2,33 GB | 14,33 GB | 8,60 TB |
| 1 000 000 | 120,00 GB | 23,26 GB | 143,26 GB | 85,95 TB |

Kirjoitusmäärä ei tarkoita vapaana vaadittavaa levytilaa, jos vain uusin
ja edeltävä tarkistuspiste säilytetään. Käytännön jatkossa erillinen
kevyt mittarivirta, tiiviit muutokset ja harvemmat täydet pisteet;
tarkistettava lataamalla, ei poistamalla mittaustyötä vertailusta.
Omien tuttavuuksien hyötypisteet lisäävät 8 × N × 100 tavua, jos jokaisen
paikan muistina on yksi double. Miljoonalla se on 0,8 GB.

Molemmilla käyttäjän koneilla on yksi erillinen laskentaan tarkoitettu
NVIDIA-GPU. [4090 Laptop](https://www.nvidia.com/en-us/geforce/laptops/compare/):
16 GB, 9 728 CUDA-ydintä. Mittauskone ilmoitti 76 SM:ää.
[RTX PRO 6000 Blackwell Max-Q](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-3519233.pdf#page=3):
96 GB, 24 064 CUDA-ydintä. Kortin ydinten suhde 2,47 ei ole
nopeutuskerroin. Yksi CUDA-lohko henkilöä kohti ei tarkoita yhtä
fyysistä GPU:ta eikä kaikkien yhtäaikaista suoritusta. Laitteisto
vuorottelee lohkoja. Tyhjäkäynnin poistuttua lisätyö maksaa.

Sadan paikan ja 100 × 100 tuoteparin säilyttäminen koko väestölle
yhtenä float-taulukkona veisi miljoonalla 4 TB. Sitä ei tehdä.
Työvaiheen vaihtoehdot tutkitaan erissä ja huonoin tai sulkeutunut
tilaisuus voidaan hylätä laskematta sitä uudelleen vain, jos laskentasääntö
takaa ettei sen järjestys muutu. Tilan harventaminen ei ole kauppojen
tai tuttujen harventamista.

## G42: miljoona ostajaa laitteella

[Varastohaku, R251](experiment_results/parallel_g42R.json) ja
[varastohaku, A451](experiment_results/parallel_g42A.json).
Yksi 4090 Laptop, neljän lämmitetyn toiston mediaanit. Tämän vaiheen
työtä ei poistettu henkilömäärän kasvaessa. Jokaisella on oma muuttuva
varasto, lukittu vastapuoli, omat toteutuneet käynnit ja kulut. Aiemman
10 000 hengen lähtötilan muuttumattomat hintatiedot ja historiat
toistuvat. Eri kopiot asioivat keskenään; alkuperäisten vastavuoroisten
suhteiden molemmat suunnat yhdistetään samoihin henkilöihin. Alkuverkkoa
ei kasvatettu miljoonalla alusta lähtien.

| Henkilöitä | R, s | A, s | Mitattu laitevaraus, GB | 3 000 × vaihe, h |
|---:|---:|---:|---:|---:|
| 10 000 | 0,145 | 0,160 | 1,25 | 0,12–0,13 |
| 20 000 | 0,192 | 0,215 | 1,70 | 0,16–0,18 |
| 50 000 | 0,405 | 0,437 | 2,51 | 0,34–0,36 |
| 100 000 | 0,743 | 0,795 | 2,88 | 0,62–0,66 |
| 1 000 000 | 6,970 | 7,355 | 9,58 | 5,81–6,13 |

**Ei koko kierroksen, ei kokonaisen miljoonan talouden ajoaika.**
Koe ei sisällä kulutusostoksia, tuotantoa, roolien ja hintojen päivitystä,
oppimista, verkon uusimista, kulttuurista koria, raportointia eikä
tallennusta. Myös verkon rakennus (5,8–5,9 s miljoonalla) ja ryhmien
muodostus tarkistuksineen (2,6–3,4 s) ovat erillisiä tässä
kertaluonteisessa työkuormassa. Aineiston toistuminen ja jonojen
jakautuminen voivat tehdä kuormasta helpomman kuin aidossa taloudessa.

Miljoonalla tarkistuskierros teki 16 358 475 / 24 939 676 kauppaa.
Auditointi tarkistaa tuotekohtaisen materiaalitaseen ja käsiteltyjen
historiamerkintöjen määrän; erikseen verrattiin pienellä verkolla
[tiheää](experiment_results/parallel_g42dense.json) ja
[tapahtumamuotoista](experiment_results/parallel_g42posts.json)
kirjanpitoa. Yhden ihmisen hyväksytty kauppa ei synnytä toiselle
automaattista osoitetta. Ladatun verkon puuttuva käänteinen linkki
saa alun läpinäkyvyyden. Tästä ei voi päätellä, että pitkän ajan
muisti tai kaikki valinnat olisivat jo vastanneet uutta taloutta.

## G46: jakaminen laitteille

[Osituskoe](experiment_results/parallel_g46links.json), ei fyysinen
usean GPU:n nopeustesti. Neljä 10 000 hengen lähtötilaa, kullekin
kaksi jakoa, jäädytetty ositus ja seuraavien kolmen kierroksen
toteutuneet vaihtotapahtumat. Tasapainoinen satunnaisjako jakoi kahden
laitteen välillä noin puolet kaupoista. Jakamalla tutut mieluummin
samalle laitteelle rajan ylitti R:ssä 35,5–37,3 %, A:ssa 41,0–42,4 %
ja V:ssä 43,5–43,9 %. Neljällä osalla osuus oli 64–68 % ja kahdeksalla
noin 81 %. Lähes jokainen asioi myös toisen osan kanssa.
Verkko ja kaupankäynti saavat kehittyä ja myöhempi jakauma voi muuttua.

Kahden 96 GB kortin raaka kapasiteetti riittäisi yhden tiheän
miljoonatilan jakamiseen, jos toteutus jakaa tiedot asianmukaisesti.
Se ei ole suositus ostaa kahta korttia. Kahden eri koneen 16 ja 96 GB
eivät ole yhteinen osoiteavaruus eikä edes niiden summa riitä
tiheään tilaan. Koneet sopivat ensisijaisesti riippumattomien siementen
ja vertailuhaarojen laskentaan. Miljoonan saman talouden hajautuksessa
on ratkaistava kenen hallussa kukin varasto on, miten toisen koneen
tarjous tarkistetaan ja miten vältetään ostajien systemaattinen suosinta
yhteyden viiveen perusteella. Keinotekoiset suljetut kylät olisivat eri
talousmalli, eivät pelkkä laskentamenetelmä.

## G45: koko kierros 10 000–100 000 henkilöllä, CPU

[Kahdeksan mittausta](experiment_results/parallel_g45scale.json).
8 Rayon-työntekijää, matala prosessiprioriteetti, yksi talous kerrallaan.
Käytössä nopeutettu kokeellinen `deskdraw16books`, jossa 16 asiakasta
voi olla samaan aikaan liikenteessä. Eri toimijat voivat palvella
samaa asiakasta eri järjestyksessä eri toistoissa. Tällä haaralla on
**vanha** yhteyden muodostustapa. Laajennettu 10 000:n R250 ja A450,
suunnattujen tuttavuuksien osoitteet sekoitettu kopioiden välillä,
yksi lämmityskierros ja viisi mitattua. Lämmitys, aineiston valmistus ja
erillinen eheystarkastus eivät sisälly. Jokainen mitattu kierros sisältää
normaalin mittarilaskennan, eriarvoisuusraportin, JSONL-kirjoituksen ja
viides myös pakkaamattoman tarkistuspisteen. Ei dashboardin renderöintiä.

| Henkilöitä | R / A sekuntia askeleeseen | R / A raporttiin | R / A tallennus jaettuna viidelle | R / A yhteensä | 3 000 kierroksen laskennallinen kesto |
|---:|---:|---:|---:|---:|---:|
| 10 000 | 1,97 / 2,31 | 0,22 / 0,21 | 0,22 / 0,29 | 2,40 / 2,81 | 2,0–2,3 h |
| 20 000 | 3,93 / 4,18 | 0,34 / 0,41 | 0,52 / 0,56 | 4,78 / 5,15 | 4,0–4,3 h |
| 50 000 | 10,96 / 10,80 | 1,01 / 1,00 | 1,29 / 1,30 | 13,25 / 13,10 | 10,9–11,0 h |
| 100 000 | 24,55 / 23,89 | 2,46 / 2,54 | 3,17 / 2,74 | 30,18 / 29,18 | 24,3–25,2 h |

Kummassakin viimeisessä kokeessa käytettiin kymmentä miljoonaa
täytettyä paikkaa. Kauppoja syntyi keskimäärin 8,52 ja 9,59 miljoonaa
kierroksella. Uudet hinnat, varastot ja päätökset eivät olleet yhteisiä.
Ajanjaksot eivät ole riippumattomia otoksia koko suhdannekehityksestä.
Viimeinen sarake on vain keskiarvo × 3 000 / 3 600, ei luottamusväli.
Eri lähtötiloissa poikkeava tuotevalinta ja vaihtojen määrä muuttavat
kestoa. Miljoonan tiheää kokonaisajoa ei voi ekstrapoloida tällä koneella:
pelkkä tila ylittää muistin. Jos 100 000:n henkilökohtainen läpäisy
toistuisi koneella johon tila mahtuu, tulos olisi noin 10 vuorokautta.

## G43: kenen kannattaa tuntea kenet?

Erillinen Rust-koe, ei tuotantoasetusten muutosta. Käytössä ovat samat
paikkarajat, kahdenkeskiset heti sitovat kaupat ja päiväkohtainen
arvottu palvelujärjestys. Kolmessa viimeisessä vaihtoehdossa seuraavan
päivän oma osoitekirja muuttuu omistajan toimesta enintään yhdessä
kohdassa. Vapaa paikka täytetään ensin. Ellei parempaa ehdokasta ole,
yksi paikka käytetään uuden tuttavuuden kokeilemiseen. Tulokkaan vanhaa
paikkaa koskeva historia ei siirry hänelle. Jos käänteistä tuttavuutta ei
ole, käytetään vieraan alkuläpinäkyvyyttä. Myyjä saa silti kaikki
varastoon, hinnoitteluun ja myyntiin kuuluvat kirjaukset.

- `deskday16`: automaattiset yhteydet, aiempi aktiivisuusmuisti.
- `deskvisits16`: oma valinta, heikoin aktiivisuus korvataan.
- `deskown16`: oma valinta, muistissa ainoastaan **omilla**
  ostoskäynneillä koettu arvoylijäämä. Summa alenee kertoimella 0,8
  ja uusiin sopimuksiin lisätään saadun erän yksityinen ostoarvo
  miinus luovutettu bruttomäärä omalla myyntirajalla. Vain toteutunut
  kauppa voi lisätä tätä näyttöä.
- `deskbothways16`: lisäksi myyjä voi valita tämänpäiväisen
  asiakkaansa omasta havaitusta ylijäämästään. Asiakkaan täytyy
  ylittää sekä nolla että syrjäytettävän yhteyden arvo. Saapunut
  puhelu ei pakota vastavuoroisuuteen. Hyöty huomioidaan myös
  ennestään tutuista asiakkaista.

[350 henkilöä, 170 kierrosta, kaksi siementä](experiment_results/parallel_g43small.json).
Alla viimeinen kierros 2161 / 2167, ei keskiarvo eikä tasapaino.

| Sääntö | Yksisuuntaisia kaikista kaarista | Keskimääräinen saavutettu elintaso |
|---|---:|---:|
| Aiempi | 5,5 / 4,8 % | 29,5 / 22,1 |
| Aktiivisuus | 50,5 / 48,2 % | 20,2 / 16,2 |
| Omat käynnit | 67,7 / 67,3 % | 21,4 / 18,1 |
| Molemmat hyödyt | 5,7 / 5,6 % | 24,3 / 20,1 |

Kaksi viimeistä riviä eivät tarvitse pakotettua vastavuoroisuutta.
Niiden ero johtuu siitä, voiko hyvin palvellun asiakkaan arvo tehdä
hänestä itselle toivottavan tulevan toimittajan. Myyntihyödyn ja
ostohyödyn rinnastaminen on erillinen tutkittava oletus. Myös
verkoston täyttymisaika poikkeaa aiemmasta: alussa vain yksi uusi
paikka päivässä. Markkinat ja yhteyksien läpinäkyvyys voivat siksi
kehittyä eri vauhtia. Pienessä kokeessa peräti 100/349 muista on
tuttuja; miljoonalla vastaava osuus olisi 100/999 999.

[10 000, kolme kierrosta R250:stä](experiment_results/parallel_g43restart.json)
osoittaa teknisen toimivuuden, ei vakiintunutta verkkoa. Uuden
hyötymuistin lähtöarvo oli nolla kaikille kontakteille. Tätä ei voi
kutsua vanhan talouden keskeytyksettömäksi jatkoksi. Vanha tuotannon
tarkistuspiste ei sisällä koemuistia. [Toteutus](scripts/parallel_lab/relations.rs)
ja [kuittitarkistus](scripts/parallel_lab/network.py).

## G44: mitä historiasta on oikeasti pakko tallettaa?

[G41](scripts/parallel_lab/scale_memory.py) pakkaa oletusarvosta poikkeavat
ostot ja myynnit bittikartalla ja alkuperäisillä arvoilla. Siinä ei
ole pienimmän tapahtuman kynnystä. Kierroksesta 250 eteenpäin viidessä
10 000 hengen tilassa taulukoihin on kirjoitettu noin 15–19 % soluista,
sen sijaan läpinäkyvyyksistä lähes 99 % poikkeaa alkuarvosta. Tämän
vuoksi viimeinen taulukko kannattaa tässä muodossa säilyttää tiheänä.
Vastaavalla täyttöasteella miljoonalle yhden tilan tilantarve olisi
noin 78–82 GB. Ei sisällä osoitekirjan hyötyjä eikä työtilaa.

[G44](experiment_results/parallel_g44predict.json) tutki erikseen
läpinäkyvyyttä. Ennusteessa käytetään jo tallennettuja tietoja sekä
kahta julkistamisajankohtaa ja päivitysjärjestystä. Kaikki virheet
korjataan tallentamalla erot. [Purku](scripts/parallel_lab/transparency_codec.py)
palautti alkuperäiset float32-bitit. Yhden päivityksen näytteissä
R250, R450, R2000, A450 ja V450 tarvittiin 138–150 MB 400 MB:n sijaan.
Ainoastaan nykyhetken tietoon pohjautuva pakkaus vei 266–273 MB.
Vastaava tilatiheys ja G41:n hyödyntäminen toisissa taulukoissa
laskisivat miljoonan kuvitteellisen tallenteen noin **53–57 GB:uun**.
Tämä on mahdollisuus, ei toteutettu miljoonan GPU-ajotila. Erikseen
on osoitettava, että viimeisin tieto on käytettävissä ilman ylimääräistä
täysikokoista kopiota, päivitys onnistuu ajallaan ja purku sopii
kauppojen lähes satunnaisiin hakuihin. Uusi valintasääntö voi muuttaa
taulukoiden täyttöastetta. Tiheää 143 GB:n tarkistuspistettä ei voi
ladata ensin kokonaan 64 GB:n keskusmuistiin ja pakata vasta sen jälkeen.

## G47: kokonainen talouskierros ja yksisuuntaiset osoitteet GPU:lla

[GPU-koe](scripts/parallel_lab/day_trial.py), [tilakone](scripts/parallel_lab/day.py).
Rajattu R-asetuksiin. Kukin agentti käy omalla vuorollaan läpi
kulutuksen, vaihdot, tuotannon, varasto-ostot, vapaa-ajan ja yksityisten
odotusten päivityksen. Muualla ei ensin tyydytetä kaikkien perustarpeita.
Saman ryhmän aktiivisten välissä ei ole suoraa kaarta **kumpaankaan**
suuntaan. He voivat tavoitella samaa ulkopuolista kauppakumppania.
Saatavuus tarkistetaan kaupan hetkellä, sopimus sitoo heti molempia
ja vanhentunut yritys palautuu uudelleen laskettavaksi. Osoitteiden
valinta seuraavaksi päiväksi ei muuta jo tehtyjä kauppoja.
Verkon ajoitus, kulttuurinen kysyntä ja raportointi käyttävät myös CPU:ta.
Käänteishakua ei luovuteta agenttien päätöksentekoon.

[Sarjatarkistus](experiment_results/parallel_g47mature.json): R250:stä
sama omaan ostohyötyyn perustuva sääntö ja sama järjestys kuin
kokeellisessa Rust-haarassa, 10 000 ihmistä. Kaikki 1 031 443
yritystä täsmäsivät, 834 565 toteutui, 46 930 ilman vastasuuntaista
tuttavuutta. Tarkastettiin 71 taulukkoa ja valinnan hyötymuisti.
Raportoinnin summissa oli liukulukujen summausjärjestyseroja,
ei eri käyttäytymistilaa. Tämä ei ole vastaavuus vanhaan
automaattisesti tuttavuuksia lisäävään sääntöön.

128 ostajan enimmäisryhmällä 834 254 kauppaa, 33 698 vanhentuneen
yrityksen uutta käsittelyä, elintaso 42,311 (sarjallisessa 42,297).
[256 ostajan ryhmillä](experiment_results/parallel_g47phases.json)
tarkistettiin kaksi peräkkäistä kierrosta jokaisesta lähtöpisteestä
R50, R250, R450 ja R2000. Kauppakuitit täsmäsivät henkilö- ja
tuotetaseisiin ja osoitteiden valintaan. Näin lyhyt koe ei osoita
suhdanteiden tai eriarvoisuuden vastaavuutta.

[Nopeuskokeessa](experiment_results/parallel_g47clock.json) ilman
kuittien vientiä R250, viiden kierroksen keskiarvo lämmityksen jälkeen:
128 / 256 / 512 ostajalla noin 1,91 / 1,61 / 1,51 s mittareineen,
**ilman levylle tallennusta**. Ajat eivät ole vertailukelpoisia
G45:n tallennukset sisältävien lukujen kanssa.

## G43, laajempi vertailu: 1 000 henkilöä

[Kolme siementä, neljä versiota](experiment_results/parallel_g43med.json),
2161, 2167 ja 2171. Jokainen alkoi tyhjästä, 100 tuotetta, 100 mahdollista
tuttua. Verkon luvut kierrokselta 360. Muut luvut ovat ensin kunkin
ajon kierrosten 241–360 keskiarvoja ja sitten kolmen ajon keskiarvoja.
Mediaani on näin hetkellisten mediaanien keskiarvo. Gini koskee
saavutettua elintasoa, ei tuloja tai varallisuutta.

| Sääntö | Yksisuuntaisia | Elintaso | Mediaani | Gini | Kitka / tuotanto, arvo | Kauppoja / kierros | Välittäjiä¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aiempi | 6,32 % | 29,50 | 25,97 | 0,303 | 28,95 % | 80 011 | 14,07 % |
| Aktiivisuus | 66,99 % | 23,60 | 20,29 | 0,309 | 36,11 % | 83 650 | 11,77 % |
| Omat käynnit | 85,45 % | 19,68 | 17,88 | 0,274 | 39,55 % | 85 770 | 11,90 % |
| Molemmat hyödyt | 7,82 % | 31,12 | 27,44 | 0,304 | 28,72 % | 79 352 | 13,49 % |

¹ Välittäjäroolien osuus henkilö–tuote-pareista, ei henkilöistä.

Omat käynnit -mallissa koettu hyöty vastaanotetuista asiakkaista
ei vaikuta osoitevalintaan. Molemmat hyödyt -mallissa asiakkaan
valitseminen tuttavaksi on **mahdollisuus**, ei seuraus pelkästä
yhteydenotosta. Uuden asiakkaan arvo on koettava itse. Kun tietoa
sai käyttää, suurin osa kaarista oli vastavuoroisia, vaikka sitä
ei enää vaadittu. Keskielintasot 31,47 / 31,21 / 30,68 vs.
aiempi 31,62 / 29,84 / 27,04. Ero aiempaan vaihtelee ja vaihtaa
merkkiä: ei näyttöä paremmuudesta jokaisella siemenellä. Pelkkiin
omiin käynteihin verrattuna suunta oli sama kaikilla kolmella.
Tässä tutkimuskysymyksessä riippumaton havaintoyksikkö on ajo,
ei jokainen ihminen tai yksittäinen kierros.

Vanhassa mallissa tulokas voi saada yhteyden ja paikkakohtaista
tuotetuntemusta molempiin suuntiin. Uudessa omia vieraita asiakkaita
voi palvella, mutta nimeämättömille ei pidetä pysyvää käänteistä
paikkahistoriaa. Tämä voi itsessään kasvattaa kitkaa, eikä ostajan
ja myyjän suhteen vaikutusta pidä selittää vain verkon geometrian
tai valintojen suunnan perusteella. Vastavuoroinen suhde ei myöskään
vaadi, että henkilöiden vaihdanta olisi saman suuruista. Kiinteän
alkuperäiskorin mediaaniluvut 3,16 / 3,43 / 3,24 / 3,73 muistuttavat,
ettei elastisen elintason ero ole samanlainen fyysisen korin ero.
Lepo- tai keskeytysjaksot voivat vääristää seinäkellon aikoja, joten
näitä tuloksia ei käytetä ajoaika-arviossa.

## G48–G50: täysi kierros, asiakkaan oma valinta ja tallennus

**Koesääntö, ei tuotannon oletus.** Ostaja valitsee yhteyden ja tekee
tarjouksen, molemmat arvottavat kaupan itse. Saman myyjän saldoa ei
päivitä kaksi ostajaa yhtä aikaa. Vastaanottaja voi ansaitun edun
perusteella **valita** uuden asiakkaansa huomiseen osoitekirjaan.
Käynnistä ei synny oikeutta saada nimeä toisen listalle eikä oikeutta
tämän kirjanpitoon. Katso [vastaanotto](scripts/parallel_lab/day_book.cu)
ja [valinta](scripts/parallel_lab/day.cu). Voimassa olevat osoitteet
arvotetaan uudelleen ja omistaja vaihtaa enintään yhden osoitteen
kierroksella. Ilman voittavaa tulokasta mallissa on edelleen yksi
satunnainen kokeilu, ei täydellistä tietoa avoimista markkinoista.

[Harva sivutaulu](scripts/parallel_lab/day_pages.cu) säilyttää osto-
ja myyntilaskurit alkuperäisellä tarkkuudella. Kaikki 200 laskuria
osoitetta kohti voidaan esittää; neljä 16 luvun sivua osoitetta kohti
on yhteisen altaan kapasiteetti, ei rajoitus yhdelle tuttavuudelle.
Ylivuoto hylkää koko ajon. Kierroksen loppulukema ei ole hetkellinen
huippu. Vakiokokoisella sadan tuotteen varauksella:

- 200 tavun paikannus + 56 tavun hakemisto + neljä kertaa 68 tavua
  sivuja ja niiden osoittimia, yhteensä 528 tavua osoitetta kohti.
- Miljoonalla jo laskurit ja läpinäkyvyys vaatisivat 52,8 + 40 GB.
  Muu laskenta nostaisi kokonaisuuden noin 120 GB:uun. Nykyiset
  [rajat](scripts/parallel_lab/day.py), mm. 32-bittiset osoitteet ja
  kokonaisen isäntätilan tarve, estävät sellaisen ajon kapasiteetin
  lisäksi. Pelkkä lukurajan poistaminen olisi virhe.

[G49, pienet tapaukset](experiment_results/parallel_g49both.json)
ja [kypsä R250](experiment_results/parallel_g49mat.json): yksi aktiivinen
ostaja kerrallaan, tarkistus vastaavaa **kokeellista** Rustia vasten
(71 taulukkoa, omat hyödyt, kauppayritykset). Kahdella 10 000 hengen
kierroksella 834 565 ja 859 749 toteutunutta sopimusta. Rinnakkainen
järjestys saa poiketa. Siinä tarkistetaan kuitit, ajan ja tavaran
säilyminen sekä osapuolten omat arvot, ei samaa suhdannepäivää.

**Mittausvirhe, ei päätössääntö:** G48 ja G49 antoivat vajaan
odotusalitusten mittarin vajaassa isäntäkopiossa, koska kolme sen
tarvitsemaa kauppakenttää puuttui. Näitä lukuja ei käytetä.
[G50](experiment_results/parallel_g50audit.json) vertasi myös
osittaisina päivinä koostettuja mittareita täyteen raporttiin
lähtötiloissa R50, R250, R450 ja R2000, viisi kierrosta kussakin.
G49:n ensimmäinen kokotesti keskeytettiin: tallennuskoon testissä
vakio-osuus 5 600 tavua tuli mukaan jokaisesta kopiosta eikä kerran.
[Korjattu koe](experiment_results/parallel_g49sizes.json) valmistui.

### Seinäkello, yksi RTX 4090 Laptop

R250, 10 000 hengen tilasta laajennetut tilat. Virittävä kierros ja
viisi mitattua kierrosta, 100 tuotetta, 100 tuttua, enintään 512
aktiivista ostajaa erää kohti. G50:ssa [ryhmien muodostus](scripts/parallel_lab/bookings.rs)
tehdään Rustissa. Jos **kumpi tahansa** on merkinnyt toisen tutukseen,
he eivät voi olla samaan aikaan aktiivisia ostajia. Ei rajaa sille,
kuinka monella listalla myyjä esiintyy. Muut ostajat saavat silti
kohdistaa tarjouksensa samaan passiiviseen myyjään.

| Henkilöitä | G49 s/krs | G50 s/krs | G50 laitevaraus | Laskennalliset 3 000 krs, G50 |
|---:|---:|---:|---:|---:|
| 10 000 | 1,56 | 1,45 | 1,50 GB | 1,20 h |
| 20 000 | 2,95 | 2,72 | 2,70 GB | 2,27 h |
| 50 000 | 7,61 | 7,10 | 6,28 GB | 5,91 h |
| 100 000 | 15,70 | 14,08 | 12,25 GB | 11,74 h |

[G50-mittaus](experiment_results/parallel_g50size.json) sisältää
tavallisen markkinapäivityksen, päivittäisen raportin ja yhden
täyden tallennuksen viidessä kierroksessa. Ei alustusta, varmennusten
lisäkustannuksia eikä levyn välimuistin pysyvää tyhjentämistä.
[Uudelleenlataus](experiment_results/parallel_g50restore.json)
tarkistettiin erikseen 10 000 henkilöllä kahdessa tallennuksessa.
Laitemuisti on omien taulukoiden varaus, ei sovelluksen huippu.
Suurissa kokeissa historiataulujen isäntäkopioita tuettiin
levykartoituksella; niiden aiheuttama liikenne voi olla merkittävää.

Sadallatuhannella G50:n 14,08 sekunnista valmistelu 0,24 s,
laitelaskenta 4,60 s, vienti 0,78 s, markkina ja perusmittarit
2,55 s, lisämittarit ja raportti 2,74 s, tallennus 3,17 s/kierros.
Näin edes äärettömän nopea kauppalaskenta ei tekisi tästä kokoonpanosta
muutaman tunnin ajoa. G49:n 1,57 sekunnin valmistelukustannuksesta
paljon katosi. Kokonaisaikaa ei pidä tulkita tarkaksi saman työn
nopeutuskertoimeksi: eri järjestys ja varaukset voivat muuttaa kauppoja.

Nämä ovat kuormakokeita. Henkilöillä on omat saldot ja omat
valinnat, mutta lähtötilan hinta-, tuotanto- ja yhteysrakenteet
ovat osittain yhteistä alkuperää. Tällainen koe ei vahvista
100 000 tai miljoonan henkilön taloutta, ajastuksen pitkän aikavälin
neutraaliutta eikä edes sitä, että sivut riittäisivät 3 000 päiväksi.

## G51: onko asiakkaan tunnistaminen sama asia kuin oma valinta?

[Parivertailu](experiment_results/parallel_g51paired.json):
kolme samaa satunnaissiementä 2161 / 2167 / 2171, 1 000 henkilöä,
100 tuotetta, 100 paikkaa, GPU:lla enintään 512 samanaikaisesti
aktiivista ostajaa. Kukin lähti omasta tyhjästä historiastaan.
[Analyysi](scripts/parallel_lab/cohorts.py) tarkistaa päivämäärät,
parametrit, siemenparit ja jokaisen lopputilan kaarimäärän. Viimeiset
120 kierrosta kuten G43:ssa, osoitekirjat viimeiseltä päivältä.
TCE ja pilaantuminen lasketaan kitkaan, nimittäjä on tuotannon arvo.

| GPU-valinta | Erillinen käyntimuisti | Yksisuuntaisia | Elintaso | Mediaani | Gini | Kitka | Harvinaiset¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| Omat käynnit | ei | 85,56 % | 21,05 | 18,77 | 0,290 | 39,80 % | 11,16 % |
| Omat käynnit | kyllä | 85,45 % | 20,57 | 18,55 | 0,279 | 38,33 % | 11,89 % |
| Molemmat hyödyt | ei | 7,69 % | 30,42 | 26,99 | 0,300 | 28,94 % | 13,33 % |
| Molemmat hyödyt | kyllä | 8,32 % | 32,62 | 28,66 | 0,307 | 27,81 % | 13,18 % |

¹ Osuus vaihdonvälineindeksistä. Se **ei** ole maksujen osuus eikä
todiste siitä, että tietty tavara ostettiin maksuvalmiutta varten.

Käyntimuisti on kontrollikoe: jos A tuntee B:n mutta B ei valinnut
A:ta, B:n on mahdollista muistaa toistuvia kauppoja A:n kanssa.
Edellisen päivän loppuun mennessä toteutuneilla kaupoilla C
(0,8-kertainen paino per kierros) läpinäkyvyys on tällöin
0,70 + 0,30 × 0,70 × C/(C+100). Ei kaupan kokovaikutusta, tietoa
muista asiakkaista tai vastavuoroista osoitetta. Kontakti katkaistaessa
myös tämä muisti nollataan. Ei jatkuvaa tallennusta tässä haarassa.
Käyntimuisti ilman yhteyden valintaa ei riittänyt toistamaan eroa.
Sitä ei myöskään pidä ottaa vakioksi pelkästään elintason perusteella.

Asiakkaan hyötyyn perustuvan valintamahdollisuuden vaikutus ilman
lisämuistia oli +9,29 / +11,66 / +7,17 elintasokerrointa. Toteutuneita
vaihtoja oli silti vähemmän, 79 562 eikä 84 641 päivässä. Aiemman
yhteyden toinen pää puuttui 5,53 %:ssa eikä 81,83 %:ssa kaupoista.
Ero voi välittyä palvelusuhteen jatkuvuuden, tuttavuuskohtaisen
tuotetiedon ja kitkan kautta. Se ei ole puhdas mittaus
vastavuoroisuuden hyödystä: hyvä kauppa vaikuttaa myös siihen,
ketä valitaan. Sama tulos ei tarkoita, että 92 % olisi realistinen
osuus ihmisten verkostoissa.

Kierroksista 101–360 muodostetuissa kymmenen päivän jaksoissa
tarkasteltiin vähintään viiden prosentin pudotuksia aiemmasta
huipusta. Molemmat hyödyt ilman lisämuistia: elintason syvimmät
pudotukset 28,5 % / 20,8 % / 34,6 % ja palautumisia 1 / 4 / 2.
Vertailun CPU-versiossa vastaavasti 28,5 % / 23,7 % / 22,9 % ja
3 / 3 / 3. Myös tuotanto heilahteli. GPU:n keskimääräinen elintaso
oli samalla siemenellä 2,69 alempi / 2,66 ylempi / 2,06 alempi kuin
CPU:lla. Ginit, tuotannon keskittyminen ja rahamittarit eivät
romahtaneet, mutta rytmi muuttui. Pelkkiin omiin käynteihin perustuva
GPU-koe ilman käyntimuistia ei palautunut yhdelläkään siemenellä.
Siksi ajoituksen neutraaliutta ei voi olettaa. Kolme siementä ja
360 kierrosta ovat alustava tarkistus, eivät yleinen luottamusväli.

## G52: sama ostosmahdollisuus, eri määrä muita asiakkaita

[Suunnattu rasituskoe](scripts/parallel_lab/hubs.py): 10 000 lähtöhenkilön
osoitetyypit toistettiin, mutta jokainen 100 osoitteen suunnista arvottiin
itsenäisesti. Ei satunnaisverkko kaikkien miljoonan välillä: vastaava
toimittaja eri kopiosta. Yhteinen historia tyhjennettiin ja läpinäkyvyys
palautettiin arvoon 0,70 **molemmissa** vaihtoehdoissa. Tällä vältetään
toisen henkilön aiemman maineen antaminen uudelle myyjälle. Siksi
lukuja ei voi verrata sellaisenaan G42:n vakiintuneisiin suhteisiin.

Yhdessä vaihtoehdossa samanlaiset myyjät valittiin yhtä usein,
toisessa yhden prosentin ryhmä sai puolet miljoonan ihmisen sadasta
miljoonasta osoitevalinnasta. Ostajan mahdolliset tarjoukset ovat
aluksi sisällöltään samat. Kullakin myyjällä on oma, rajallinen varasto.
Keskittyminen on **koekuorma**, ei agenttien valintaperuste.
Molemmissa noin 99,08 % kaarista oli yksisuuntaisia. Yhteisiä
tuttuja kahdella ihmisellä oli keskimäärin 0,0102 tai 0,2571.
Suosituin kohde oli 242 tai 10 513 listalla.

| Miljoona, yksi varastoon ostamisen vaihe | Tasainen | Keskittynyt |
|---|---:|---:|
| [Samat ostajaryhmät](experiment_results/parallel_g52R.json), mediaaniaika | 7,14 s | 7,45 s |
| Toteutuneita kauppoja | 12,25 milj. | 11,55 milj. |
| Vanhentuneita tarjouksia / yritykset | 1,11 % | 1,31 % |
| [Ryhmät oikeasta verkosta](experiment_results/parallel_g52real.json), mediaaniaika | 7,26 s | 7,39 s |
| Toteutuneita kauppoja | 12,37 milj. | 11,70 milj. |
| Vanhentuneita tarjouksia / yritykset | 0,35 % | 0,48 % |

Kolmen lämmitetyn toiston mediaanit vaiheesta. Ryhmittely 2,7–3,2 s
erikseen. Aikaisempi laskelma ei lupaa tällaista ryhmittelyaikaa
riippumatta verkon keskittymisestä. Jälkimmäisessä kokeessa ryhmittely
tehtiin kullekin synteettiselle verkolle erikseen. Vanhentunut tarjous
ei ole toteutunut tappio eikä lukkoa odottavien määrä. Erillistä
jonoaikaa ei mitattu tässä sarjassa. Keskittyneellä verkolla syntyi
noin 5–6 % vähemmän kauppoja, vaikka laitteen ajat olivat melko lähellä
toisiaan. Alkuperäisillä hinnoilla valikoima pysyi samana, ei
saatavilla oleva määrä. Tunnusluvut eivät osoita, että 1 % valikoituisi
mallissa itsestään, että kaikkien osoitteet voisivat kohdistua yhteen
myyjään ilman viivettä tai että miljoona taloutta olisi ajettu
kokonaisia kierroksia.

## G53–G54: päivittäinen tilannekuva ja harvempi palautuspiste

[GPU-koonti](scripts/parallel_lab/readout.py) laskee elintason, eriarvoisuuden,
rahamittarit ja roolit joka päivä. Se ei tuo kaikkia kolmea
ihminen × osoite × tuote -taulukkoa takaisin joka kierroksella.
Neljä erillistä tuotantokyvyn ylärajaa puuttuvat oletuksesta, eivät
saa arvoa 0; `--bounds` laskee myös ne. Ne eivät vaikuta päätöksiin.
Mittaus on koko kokeellinen R-kierros, ei tuotantodashboard tai
kontrollin kanssa bitilleen sama aikajärjestys. Arvostus, oma valinta
molempien roolien perusteella, 100 tuotetta ja 100 paikkaa kuten G50.
Koko ryhmän enimmäisleveys 512; kukin ostaja käy omat kaksi vaihettaan,
eikä kukaan voi aktiivisesti palvella omaa suoraa naapuriaan samalla
kun tämä toimii ostajana. Yhteiset myyjät voivat vastaanottaa useita
asiakkaita, mutta hyväksyvät vain yhden sopimuksen kerrallaan.

[128 ja 350 henkilöä](experiment_results/parallel_g53small.json) sekä
[10 000, neljä lähtötilaa](experiment_results/parallel_g53audit.json):
koonti tarkistettiin koko tilan raporttia vasten. Laskurin, kierroksen ja
odotuksistaan jääneiden osuuden pitää täsmätä täsmälleen.
Tuotantoajan summassa oli enintään 4,77 × 10⁻⁷ aikayksikön pyöristysero,
suhdeluvuissa noin 10⁻¹⁵. Vaihtotositteet, varastot ja yksityiset
raja-arvot tarkistettiin erikseen. Sama tarkistus myös tiiviillä
laskurihakemistolla [pienille](experiment_results/parallel_g54small.json)
ja [kypsille talouksille](experiment_results/parallel_g54audit.json).
Ryhmäleveydellä 1 tarkistetaan lisäksi yritykset ja 71 taulukkoa Rustiin.

Lähtötila R250, verkon suunnattu laajennus eri osoitteisiin, ei
itsenäisesti kasvanut suurkaupunki. Yksi lämmittelykierros. Yksi
RTX 4090 Laptop. Mukana JSONL, markkina, valinnat ja yksi täysi
palautuspiste per sarakeajo. Ei aloitusta, erillistarkistuksia tai
graafista käyttöliittymää. Desimaaligigatavut.

| Henkeä | [5 pv, 1 tallennus](experiment_results/parallel_g53size.json) s/pv | [25 pv, 1 tallennus](experiment_results/parallel_g53sparse.json) s/pv | Jälkimmäinen × 3 000 | [Tiiviimpi 5 pv](experiment_results/parallel_g54size.json) s/pv | Laitevaraus ennen → jälkeen |
|---:|---:|---:|---:|---:|---:|
| 10 000 | 0,896 | ei mitattu | | 0,832 | 1,51 → 1,23 GB |
| 20 000 | 1,603 | 1,258 | 1 h 03 min | 1,573 | 2,70 → 2,16 GB |
| 50 000 | 3,954 | 2,772 | 2 h 19 min | 3,842 | 6,29 → 4,93 GB |
| 100 000 | 8,066 | 5,419 | 4 h 31 min | 7,452 | 12,27 → 9,55 GB |

Viisinkertainen väestö 20 000 → 100 000 vei 25 päivän keskiarvolla
4,31-kertaisen ajan. Siirtymä 50 000 → 100 000 oli jo 1,95-kertainen.
Suuremman ryhmän pienempi päällekkäisyys voi helpottaa rinnakkaisuutta,
mutta itsenäisiä hakuja on yhä yhtä monta kuin henkilöitä. Kokeesta
ei seuraa, että kymmenkertainen lisäys olisi enää olennaisesti
lineaarista halvempi. 25 päivän aikana 100 000:n laiteaika oli
4,287 s ja tallennus 0,531 s kierrosta kohti. [Tiiviimpi 25 päivän
muoto](experiment_results/parallel_g54cost.json) 5,338 s ei osoita
merkittävää nopeusetua; muistisäästö on hyöty. [Ylärajat joka
kierroksella](experiment_results/parallel_g54bounds.json) lisäsivät
erikseen mitattuna 0,056 / 0,128 / 0,310 / 0,593 s. Mittausväli ja
tallennustaajuus ovat valintoja, eivät ennuste koko pitkästä ajosta.

[Esitystesti](experiment_results/parallel_g54storage.json):
f32-läpinäkyvyys välillä [0,5; 1] jakaa saman yläoktetin. Jäljelle
jää 3 tavua ilman pyöristystä; tarkistus kaikilla 8 388 609 bittikuviolla.
Seitsemän 32 bitin sanaa kertoo, mitkä 200 osto- ja myyntilaskurista
ovat käytössä. Jokainen 16 laskurin sivu vie 64 tavua ja vapaaosoitteen
4 tavua. Mitään pientäkään f32-historiaa ei poisteta nopeuttamiseksi.

## G55–G56: voiko lyhyen muistikokeen yleistää?

Ei suoraan. Neljä sivua osoitetta kohti koko väestön yhteisessä
muistivarauksessa riitti G53:n ja G54:n R250-jaksoihin, ei aina
tyhjästä lähtevään talouteen. [1 000 henkilöä](experiment_results/parallel_g54fresh.json):
huippu 4,95 sivua/paikka kierroksella 158. [10 000 henkilöä,
510 kierrosta](experiment_results/parallel_g55fresh.json), siemen
2161, alusta lähtien itsenäiset osoitteet: 4,69 kierroksella 186 ja
4,64 lopussa. Huippu mitattu kierrosten lopusta ennen seuraavaa päivää,
ei kesken päivän ennen vanhojen paikkojen vapauttamista. Jokainen
suhde saa tarvitsemansa sivut, ei neljän tai kuuden sivun kattoa.
Kiintiön ylittyminen hylkää kokeen, ei typistä vaihtoehtoja.

Lopussa 72 986 / 1 000 000 valintaa oli yksisuuntaisia. Suosituin
henkilö esiintyi 206 listalla, suosituin prosentti keräsi 1,65 %
valinnoista ja kahden ihmisen yhteisten tuttavien keskiarvo oli 1,014.
Viimeisten 120 kierroksen keskiarvot: elintaso 32,33, elintason
mediaani 27,26, elintason Gini 0,327, kitka/tuotanto 30,7 %,
harvinaisten osuus vaihdonvälineindeksistä 10,7 % ja välittäjärooleja
15,3 %. Kierroksen 100 jälkeen 10 kierroksen keskiarvoissa viisi
vähintään 5 %:n pudotusta ja neljä palautumista, syvin pudotus 23,5 %.
Ei periodisuuden todistus, tulonjaon mitta tai ennuste miljoonalle.

[Toistuvien arvojen sanakirja](experiment_results/parallel_g56usage.json):
10 000 henkilöllä kierroksella 150 oli 66,34 milj. käytettyä lukua.
65 534 yleisimmän luvun jälkeen olisi silti jäänyt yli 23 miljoonaa
täyspitkää poikkeusta. Tämä vaatisi vielä koodikirjan ja uuden
osoitelaskennan, eikä sovi jatkuvasti muuttuvan muistin pääesitykseksi.
Kierroksella 300 mitattiin 4,78 sivua/paikka. Mittauksissa pidetään
erillään osoitteen olemassaolo, sellaisen tuotteen historia, jota ei
ole hetkeen vaihdettu, ja haastateltavan omalla vuorolla syntyvä tieto.

## G57: kenelle kauppahistoria kuuluu ja milloin se syntyy?

[Ajankohdan mukaan laskettu tuttuus](scripts/parallel_lab/day_quotes.cu)
ei korvaa A:n omaa tietoa B:n tuoreimmalla tiedolla. Yhteyden
viimeisessä arviossa käytetty paikallinen laskuri säilyy ennen
diskonttausta. Erikseen tiedetään ne toteutuneet kaupat, jotka
henkilö teki sen jälkeen sekä oliko B jo päivittänyt oman signaalinsa.
Tällä perusteella saadaan takaisin viimeisin A:n tuntema läpinäkyvyys.
Jokainen myöhempi kuitti lisätään erikseen kuten f32-referenssissä,
ei yhdellä pyöristykseltään erilaisella summalla. Jos vastasuuntaista
tuttavuutta ei ole, myyjän suhdekohtaiseen historiaan ei ilmesty
keksittyä osoitetta. Kaupan saamiset, menot ja myyjän tuotekokemus
kirjataan silti molemmille. [Toteutus](scripts/parallel_lab/day_pages.cu).

Ensimmäinen yritys käytti yhtä tavua suoraan päivitysmääränä.
[Osittainen mittaus](experiment_results/parallel_g57size.json)
keskeytyi, siivousvirhe peitti ensin varsinaisen syyn. Näkymät suljetaan
nyt myös poikkeuksessa. Uusinta 10 000:lla pysähtyi 255:n rajaan.
[16-bittinen tarkistus](experiment_results/parallel_g57v16.json)
osoitti todellisia yli 255:n määriä. 13 päivässä 11 095 796 kauppaa;
saman päivän, ostajan, myyjän, tuoteparin ja vaiheen vähintään kymmenen
kertaa toistuviin sarjoihin kuului 30 067 kauppaa (0,27 %).
Päivänä 260 agentti 5137 hankki g0:aa agentilta 4181 g95:tä vastaan
295 kertaa, välillä muita kauppoja. Päivänä 262 huippu oli 304
(g1 vastaan g93). Suurin yhden laskurin kirjauksien määrä osajaksolla
oli 306. Yksikään tarkistettu kuitti ei alittanut yksityisiä hyväksymisrajoja.
Tämä ei vielä todista usean kaupan ketjun järkevyyttä.
Yksi suhde voi tuottaa paljon tuttuutta mutta vain yhden eri hyväksyjän.
Tutki maksuvälinettä myös hyväksyjien määrällä ja vastikkeiden kirjolla,
ei pelkästään transaktioiden summalla.

Korjaus: koodit 0–223 ovat suoria määriä ja 224–255 osoittavat
omistajan poikkeustaulukkoon. Sivun siirrossa tunniste seuraa arvoa.
[Ääritesti](experiment_results/parallel_g57special.json) sisälsi
4 097 päivitystä, siirrot, päiväsulun, 32 poikkeusta ja pakotetun
33. poikkeuksen, joka hylkäsi ajon oikein. Poikkeustila ei oikeuta
jättämään mitään vaihtoehtoa käsittelemättä.
[Kuittitarkistus](experiment_results/parallel_g57spill.json):
11 peräkkäistä päivää, 9 407 576 tapahtumaa. Kahden 100 miljoonan
solun taulukon jokainen arvo täsmäsi itsenäisesti kuiteista rakennettuun
historiaan joka päivä. [Neljän lähtötilan tarkistus](experiment_results/parallel_g57sap.json)
kattoi lisäksi kahdeksan jäljitettyä päivää, 7 371 615 tapahtumaa, ja
[pienessä kokeessa](experiment_results/parallel_g57ssmall.json)
tarkistettiin myös sarjallinen Rust.

Käyttöperuste on **kapasiteetti, ei suurempi nopeus**.
R250:n laajennuksella, neljän sivun lyhyen aikavälin varauksella,
100 000 henkilöllä ja vanhaan tapaan aluksi ladatuilla tarjoustiedoilla
[5 päivän](experiment_results/parallel_g57ssize.json) tulos oli
8,01 s/päivä ja [25 päivän](experiment_results/parallel_g57scost.json)
5,79 s/päivä eli noin 8,5 % enemmän kuin G54:n jälkimmäinen tulos.
Alkutuonnissa tarvitaan ylimääräinen täysi tarjouskerros; sitä ei
tarvita päivän jälkeen tai tyhjästä lähdettäessä.

## G58: puhtaalta pöydältä ja jatkaminen

[Alustus ja palautus](scripts/parallel_lab/resident.py) käyttää
alkuperäistä lahjakkuusjakaumaa, parametreja ja lähtötilaa. Kolmea
tyhjää kontaktikuutiota ei varata isäntäkoneelle. Siinä jää taulukoihin
23 258 N + 5 600 tavua. Tämä ei ole koneen suurin RAM-tarve:
väliaikaiset taulukot ja itse ohjelma on lisättävä. Koko vanhan
miljoonan henkilön tarkistuspisteen lukeminen kerralla ei ole mahdollista
tällä 64 GB:n muistilla. Jo hetken tallennus voi muuten kuluttaa
enemmän kuin laskenta.

Tarkistuspiste sisältää talouden, hintamuistin, päiväjärjestyksen
selvittämiseen tarvittavat kohdat, osoitteet, hyödyt, markkinan,
historiat ja viimeisimmät tarjoukset. Se ei sisällä laskemattomia sivuja
tai sivuvarauksen hukkatilaa. 256 henkilön erissä viedään vain aktiiviset
solut, bittikartta sekä tiedot päivityksistä sulkemisen jälkeen.
Erillinen hakemisto/sukupolvi ja tarkistussumma. Ennen metatietojen
valmistumista sukupolvi ei ole ladattavissa. Tämä on koekäyttöön tarkoitettu
formaatti, ei tuotantodashboardin tarkistuspiste. Jatkettaessa samasta
tilasta GPU:n eri asiakkaiden keskinäinen palvelujärjestys saa vaihtua.

[128 ja 350](experiment_results/parallel_g58initial.json), [1 000](experiment_results/parallel_g58full.json)
ja [10 000](experiment_results/parallel_g58mid.json) henkilöä:
kaikki 71 taulukkoa, markkinan skalaarit, tuloshistoria ja yksityiset
hyötypisteet täsmäsivät. Sama tulos myös yhdellä lisäpäivällä, kun vanhasta
tilasta puretun ja palautetun talouden kohtaamisjärjestys oli sama.
10 000:lla kierroksella 202 tallenne oli noin 567,5 MB, 67,8 miljoonaa
historialaskuria, joista 637 854:ään oli tullut myöhempiä kuitteja.
Palautus noin 1,07 s. Kokeen samasta päivästä jatkettiin myös
rinnakkaisessa järjestyksessä. Ei todistus 3 000 täsmälleen samasta päivästä.

[100 000 henkilöä, 226 kierrosta](experiment_results/parallel_g58fresh100.json)
alkoi omasta satunnaistetusta maailmastaan eikä 10 000 hengen kopioista.
Kierrokset 101–210: täydet listat, GPU-ryhmän keskileveys 469,4 henkilöä
(enimmäisleveys 512). 8,33 miljoonaa kauppaa päivässä, joista 3,30 %
vastaanottajan listan ulkopuolelta. Päivä 4,991 s, 10. ja 90.
prosenttipiste 4,56 ja 5,40 s. Sisältää markkinan, mittarit ja päivittäisen
JSONL-kirjoituksen, ei täydellistä tallennusta, alustusta eikä erikseen
ajettavaa verkkoanalyysia. Tästä 4,524 s oli agenttiryhmien ja osoitteiden
laiteosuutta ohjauksineen. 9,122 GB varattuja laitepuskureita,
2,326 GB isäntäkoneen tilataulukoita. Vähimmillään vapaata
GPU-muistia havaittiin noin 6,52 GB päivän rajalla, mikä ei todista
hetkellistä maksimikulutusta. Kierroksella 211 tallennettiin noin 5,68 GB,
palautus 9,52 s. Jatkettiin 15 kierrosta palautetusta tilasta.
Osoitteiden, mittarien, otsakkeen ja tiedoston eheystarkistukset,
ei kahden täyden tilan rinnakkaisvertailua tällä koolla.

Päivän 226 lopulla 10 miljoonasta osoitteesta 697 176 yksisuuntaisia
ja 4 651 412 vastavuoroista paria. Suosituin henkilö 156 listalla,
keskiarvo täsmälleen 100, mediaani 102. Kahden eri ihmisen yhteisiä
tuttuja keskimäärin 0,101 ja tasaisen satunnaisvalinnan odotusarvo 0,100.
**Suuri vastavuoroisuus ja vähäinen yhteisten myyjien määrä ovat eri
asioita.** Toistensa kanssa kauppaa käyvät A ja B voivat valita
toisensa ilman, että A ja C valitsisivat saman B:n.

## G59: riittävätkö neljä bittiä?

Ainoastaan seuraavaa päivitystä odottava kappalemäärä (kuittien luku,
ei tavaran määrä tai hinta) saa tiiviimmän tunnisteen. Arvot 0–14
mahtuvat suoraan. Arvo 15 ohjaa erilliseen henkilökohtaiseen hakuun
avaimella osoitepaikka + tuote + suunta. 128 poikkeusta henkilöä
kohti, 16 bittiä poikkeusmäärään. Ei saturaatioita. Jos tila loppuu,
koko ajo hylätään. Poistuneen tuttavan poikkeukset poistetaan ennen
paikan uutta käyttöä. Pakkauksessa saman tavun kahta puoliskoa ei saa
tyhjentää samanaikaisesti kahdesta säikeestä. Niinpä vanhat
lisäykset luetaan ensin ja tyhjennys tehdään vasta paikallisen
synkronoinnin jälkeen. Varsinaisen historiatiedon tarkkuus ei muutu.

- [Ääritarkistus](experiment_results/parallel_g59store.json):
  4 097 lisäystä, sivurajat, 128 poikkeusta samalla henkilöllä, poisto,
  uudelleenkäyttö ja ylityksen määrätty hylkäys.
- [Sarjallinen ja rinnakkainen](experiment_results/parallel_g59serial.json):
  128 ja 350 henkilöä, 10 päivää, sarjallisen 71 taulukkoa ja yritykset
  Rustiin sekä molempien vaihtoehtojen tositteet ja suhteiden historiat.
  [Palautus](experiment_results/parallel_g59small.json) + lisäpäivä.
- [R50/250/450/2000](experiment_results/parallel_g59audit.json): viisi
  päivää kussakin 10 000 henkilön taloudessa. Ensimmäisen ja viimeisen
  päivän henkilöhistoriat ja sopimukset kuiteista, yhteensä 7 359 817
  kauppaa kahdeksana tarkistuspäivänä. Ei hyväksymisrajan alituksia.
- [10 000, 211 päivää](experiment_results/parallel_g59mid.json):
  850 poikkeusta päivänä 202 tallennettaessa. Palautus ja sarjallinen
  lisäpäivä täsmäsivät 71 taulukon vertailussa. Varaus 1,147 GB, aiempi
  1,191 GB. Aika 0,589 s/päivä vs. 0,582 s G58:ssa, kun alkulämmitys,
  tarkistukset ja palautus jätetään pois. Polut voivat erota palvelun
  järjestyksen vuoksi. Ei näyttöä nopeusedusta.

Kuuden sivun varauksella miljoonan teoriahyöty on 4,8 GB pienempi
tunnistepuskuri miinus 0,384 GB suurempi poikkeusvaraus = 4,416 GB.
Tämä on **valinnainen kapasiteettikoe**, ei oletus eikä lupaus mahtumisesta.
Pitkän kokeen tavalliseen 8 bitin versioon ei ole siirretty tätä riskiä.

## G60: 20 000 henkilöä, 100 tuotetta, 100 omaa osoitetta, 3 000 päivää

[Ajopäiväkirja](experiment_results/parallel_g60main.json),
[ohjaus](scripts/parallel_lab/resident_long.py),
[mittausversion lähdekoodi](https://github.com/REOLinturi/Emergent_Money_Agents/tree/542d20c40d335cb7497c6a73fd73e3b525ec04f1).
Uusi talous, siemen 2161. Suunnatut osoitteet, oma hyöty molemmissa
rooleissa (Both), R-hinnoittelu, 512 omistajan enimmäisryhmä, kahdeksan
historiasivun varaus osoitetta kohti keskimäärin. Ei neljän bitin
poikkeuskoetta. Yksi RTX 4090 Laptop, kahdeksan Rayon-työntekijää,
Idle-prioriteetti. Päivät 101–3 000: ryhmässä keskimäärin 349,4
omistajaa, ei 20 000 henkilöä yhtä aikaa.

- 4 781 851 348 toteutunutta vaihtoa. Koko työn seinäkello 3 641,936 s.
  Päivien summana 3 483,90 s (sis. kuusi tilatallennusta), erillinen
  verkon ja henkilöiden tarkkailu 137,82 s. Loput sisältävät mm.
  alustuksen, välituloksia ja palautuksen. Päivän 1 500 jälkeen tila
  purettiin ja palautettiin levyltä (2,31 s), ei aloitettu alusta.
- Täysillä osoitelistoilla 1,165 s/päivä ilman tilatallennusta
  (p10 / p50 / p90 = 1,043 / 1,171 / 1,265 s), josta GPU-vaihe
  ohjauksineen 1,073 s. Samassa ajossa 101–210 antoi 1,162 s, vain
  0,18 % pienemmän ajan. Tämä on yhden polun sisäinen vertailu, ei
  riippumaton toisto eikä ennusteväli.
- Historiasivujen käytön huippu päivän lopussa oli 4,782 sivua osoitetta
  kohti. Päivän sisäinen varaus voi olla suurempi. Puskuriraja ei saa johtaa
  havaintojen pudottamiseen.

Päiväkohtaisten tunnuslukujen aritmeettiset keskiarvot. Elintaso LS on
toteutunut elastinen kulutus jaettuna alkuperäisellä perustarpeella, ei
rahamääräinen tulo eikä jokaisen hyödykkeen yhtä suuri kerroin.
Kiinteä kori esitetään rinnalla. Gini koskee toteutunutta LS:ää.
Harv. = vähäisen alkuperäiskysynnän neljänneksen osuus vaihtovälineiden
kierto- ja kitkaindikaattorista, ei osuus kaikista kaupoista.

| Päivät | LS keskiarvo | LS mediaani | LS Gini | Kiinteä kori, mediaani | Kitka / tuotanto | Harv. |
|---|---:|---:|---:|---:|---:|---:|
| 101–500 | 29,56 | 25,70 | 0,306 | 3,32 | 29,09 % | 13,58 % |
| 501–1 000 | 32,46 | 27,31 | 0,326 | 2,42 | 31,54 % | 9,76 % |
| 1 001–1 500 | 34,07 | 28,67 | 0,332 | 2,37 | 32,36 % | 9,52 % |
| 1 501–2 000 | 34,27 | 28,66 | 0,336 | 2,39 | 32,15 % | 9,60 % |
| 2 001–2 500 | 33,77 | 28,29 | 0,334 | 2,58 | 32,19 % | 9,65 % |
| 2 501–3 000 | 34,63 | 29,05 | 0,332 | 2,34 | 32,43 % | 9,49 % |
| 101–3 000 | 33,25 | 28,02 | 0,328 | 2,54 | 31,71 % | 10,15 % |

Täyden verkon päivinä kitkan osista 26,33 % tuotannon aika-arvosta meni
vaihtokustannuksiin ja 5,38 % pilaantumiseen. Elintason p10 ja p90
keskimäärin 12,62 ja 60,37. Ylimmän kymmenyksen osuus saavutetusta
kulutuksesta 24,32 %, varastoarvon Gini 0,262. Odotuksista jäi keskimäärin
6,89 %. Harvinaisten osuus kauppiaiden määrämittarissa 3,31 % ja
arvopainotettuna 2,34 %. Tässä ajossa elintaso nousi ensimmäisen vaiheen
jälkeen ja jäi korkealle, mutta **alkuperäisen korin kattavuus ei seurannut
mukana**. Käyttöä maksamiseen syntyy, mutta tulos ei osoita harvinaisen
rahan hallitsevan eikä kerro toimijan aikomusta.

[Suhdannemittaus](scripts/parallel_lab/phenomena.py): jätä ensimmäiset
100 päivää pois. Laske peräkkäisten kymmenen päivän keskiarvot.
Laske vähintään 5 %:n pudotus huipusta pohjaan kerran, kunnes entinen
huippu saavutetaan uudelleen. Myös keskeneräinen lasku lasketaan.
Elintaso 9 laskua / 8 palautumista, mediaani 7/6, tuotanto 10/9,
kauppavolyymi 9/8. Suurimmat laskut 41,3 %, 45,1 %, 45,2 % ja 43,5 %.
Elintason pudotus päivistä 1 671–1 680 päiviin 1 801–1 810 palautui vasta
2 911–2 920. Lopussa oli uusi 39,2 %:n pudotus, päivän 3 000 LS oli
29,94. Viiden päivän lohkoilla LS-laskuja oli 10, kymmenen päivän lohkoilla
viisi päivää siirretyllä alulla 9 ja 20 päivän lohkoilla 8. Notkahdukset aiemman
huipun alla jäävät määritelmän ulkopuolelle. Ei testi säännöllisestä
periodista, kriisin syystä tai parametririippumattomuudesta.

## G61: kuka saa kutsua kenet?

[Tuttavuusvalinnat ja kuitit](experiment_results/parallel_g61report.json),
[kalenterit ja kahtiajaot](experiment_results/parallel_g61held.json),
[saavutettavuus](experiment_results/parallel_g61reach.json).
Suunnat kuvaavat kutsuja, **eivät maksun suuntaa**. Erota toisistaan
valittu osoite, toteutunut käynti ja sillä vaihdettu tavara.

1. Pitkän ajon lopussa 2 000 000 omaa osoitetta: 180 310 yksisuuntaista
   (9,02 %) ja 909 845 molemmin puolin valittua paria. Tarkistus:
   180 310 + 2 × 909 845 = 2 000 000. Kukaan ei jäänyt vaille valintoja.
   Mediaanihenkilö oli 97, 95. prosenttipiste 136, 99. prosenttipiste 175
   ja suosituin 306 listalla. **8 284** henkilöä oli yli sadalla listalla.
   Tasaisessa riippumattomassa valinnassa odotettu vastavuoroisuus on
   vain 100/19 999 eli 0,50 %. Nyt tavattu asiakas voi osoittautua hyväksi
   tuttavaksi. Valinnan säännöt, erityisesti mahdollisuus valita asiakas,
   vaikuttavat tulokseen. Vastavuoroisuus ei edellytä pakkoa, mutta ei
   synny tässä mallissa myöskään tyhjästä.
2. Henkilö valitsi 3 000 päivässä keskimäärin 2 108 eri henkilöä
   (1 101–2 743). Edellisenä päivänä valittu tulee käyttöön vasta seuraavana.
   Oman listan rajat eivät sido sisään tulevia yhteydenottoja. Kahdella
   suunnatulla askeleella lopussa saavutettavissa keskimäärin 7 786
   eri muuta henkilöä, henkilön mukaan 7 524–7 977. Käänteissuunnassa
   vaihtelu oli 2 973–15 418. Kaikista 128 satunnaisesta lähtöpisteestä
   kolmas askel riitti muihin 19 999 henkilöön. Kahden askeleen lasku
   on kattava, kolmen otos. Tämä on staattinen reittimahdollisuus, ei
   toimitusketju, käytettävissä oleva tieto eikä lupaus kaupan syntymisestä.
3. Täysien listojen 58 miljoonasta paikanvaihdosta 39,57 % oli oman kokemuksen
   perusteella valittuja aiempia asiakkaita. Muut olivat satunnaista
   etsintää; mukaan mahtuu aiemmin poistuneita. Valituista asiakkaista
   82,6 % ja kokeiluista 20,3 % pysyi listalla seuraavan päivän loppuun.
   Sadaksi päiväksi vastaavasti 37,0 % ja 14,7 %, viideksisadaksi 8,2 %
   ja 4,3 %. Mukana vain kokonaiset seurantaikkunat; poistuminen katkaisee
   jakson. Vanhat pisteet painavat seuraavana päivänä 0,8. Asiakas
   aloittaa jo positiivisella näytöllä, satunnaisella ei ole tällaista
   etumatkaa. Tämä **ei** ole satunnaistettu koe hyödyistä.
4. Satunnainen kokeilu syrjäytti positiivisen hyötypistemäärän 31,07 %:ssa
   kaikista paikanvaihdoista. Pistettä ei voi tulkita tulonmenetykseksi.
   Tarkistin lisäksi [henkilökohtaisen valinnan](scripts/parallel_lab/directed_cuts.py)
   kolmesta tallenteesta. Jokaisen päivän heikoin suhde jäljitettiin
   kuiteista, ja sitä verrattiin saman henkilön omien sadan suhteen
   pisteiden keskiarvoon. Jos keskiarvo ei ollut positiivinen, käytettiin
   suhdelukua nolla. Satunnaisessa etsinnässä 109 947 poistuneen suhteen
   suhteellinen pistemäärä oli keskimäärin 1,13 % ja 2,00 % niistä ylitti
   kymmenesosan oman listan keskiarvosta. Jo tunnetun asiakkaan tieltä
   väistyneillä 70 053 suhteella 2,51 % ja 4,39 %. Heikosta luopuminen
   ei yleensä merkitse vahvan asiakkuuden uhraamista. Testaa jatkossa
   erikseen päivittäisen pakollisen kokeilun hyöty ja syrjäytymiskustannus.

### Kutsut, vastaukset ja monen GPU:n raja

Aloitukset päivien 500, 1 500 ja 3 000 tallennuksista, kussakin yksi
jaon muodostava päivä ja **kolme erillistä jatkopäivää** (502–504,
1 502–1 504 ja 3 002–3 004). Nämä ovat haaroja, eivät alkuperäisen ajon
yhdeksän päivän tapahtumaloki. Siemenet 2282 ja 2283 koskevat jakoa,
eivät talouden riippumattomia uusintoja. Samat yhdeksän päivää laskettiin
kuittianalyysiin vain kerran.

- [Kuitit ja ainevirrat](scripts/parallel_lab/dated_receipts.py):
  14 484 535 toteutunutta sopimusta, ei tila- tai oman hyväksymisrajan
  rikkomuksia tarkistetussa otoksessa. Vertailussa molempien
  omat hinnat juuri silloin, kun vastapuoli oli tai ei ollut vielä sulkenut
  päiväänsä. Tavarataseen sallittu absoluuttinen poikkeama solua kohti
  on 0,00001 + 0,000002 × (valmistus + pilaantuminen). Tämä tarkistus
  ei takaa monen kaupan ketjun hyödyllisyyttä.
- 8 242 669 molemmin puolin nimetystä paripäivästä molemmat aloittivat
  toteutuneen vaihdon 18,66 %:ssa, ainakin toinen 64,50 %:ssa.
  Kaikista kuiteista 42,80 % kuului molempien aloittamien käyntien pareihin.
  Yksisuuntaisista 1 514 662 osoitepäivästä 29,48 % johti ainakin
  yhteen vaihtoon, kaikkiaan 919 485 kuittiin (6,35 %). Henkilö aloitti
  kaupan keskimäärin 40,56 eri tuttunsa kanssa päivässä. Nämä eivät
  ole 100 tutun sijasta haussa käytettyjä määriä.
- Vähintään kymmenen kertaa toistuneisiin sama aloittaja, kumppani,
  pyydetty ja tarjottu tuote sekä vaihe -sarjoihin kuului 53 193
  vaihtoa (0,367 %). Jos jommallakummalla puolella oli g0–g24,
  osuus 0,511 %, muulloin 0,310 %. Jatkopäivän 1 504 suurin sarja
  oli 1 003 g1:n varastohankintaa g7:ää vastaan samalta kumppanilta.
  Välissä saman henkilön 1 053 muuta vaihtoa yhden toisen kanssa;
  ei yhtään välitöntä toistoa eikä g7:n ostoa g1:llä tässä välissä.
  Yhden tuotteen läpinäkyvyyttä ei siksi pidä tulkita hyväksyjien määräksi.

| Laitteita | Satunnainen jako | Listojen mukaan | Edellisten kauppojen mukaan |
|---:|---:|---:|---:|
| 2 | 50,01 % | 32,31 % | 31,57 % |
| 4 | 75,00 % | 64,96 % | 66,53 % |
| 8 | 87,51 % | 80,86 % | 82,43 % |

Osuus **kuiteista**, joiden osapuolet olisivat eri laitteilla.
[Ositus](scripts/parallel_lab/partitions.py) ei ole usean GPU:n nopeustesti.
Kahdellakin laitteella edellispäivän mukaan jaettaessa 99,46 % henkilöpäivistä
sisälsi laiterajan ylittävän käynnin; yksisuuntaisista kaupoista rajan
ylittäisi 56,48 %. Jo tämä jättää hyvin vähän kokonaan paikallisia koreja.
Ensin yksi talous yhdellä GPU:lla. Eri siemenet eri koneille. Jos joskus
jaetaan sama talous, kullakin osapuolella on oltava yksi auktoritatiivinen
tila ja molemmat puolet sitova yhteinen vahvistus. Ei myöhäistä myyntien
yhdistämistä eikä lisätietoa agentille osituksen perusteella.

## G62: tilan koko ja verkostohistorian kustannus

[Muistilaskelma](scripts/parallel_lab/budget.py) ja
[tallennuksen testi](experiment_results/parallel_g62case.json).
G60:n kuusi tilatiedostoa veivät keskimäärin noin 1,13 GB kappaleelta.
Tavanomainen täysi GPU-päivä **ei tarvitse koko väestön neliömatriisia**.
Pitkän kokeen erillinen tutkimuskysymys oli, kuinka monta eri henkilöä
kukin on koskaan itse valinnut. G60:ssa tätä seurasi 50 MB:n bittitaulu;
miljoonalla sama seuranta maksaisi 125 GB. Sitä ei pidä varata.

[Erillinen valintapäiväkirja](scripts/parallel_lab/contact_journal.py)
kirjaa yhden 32-bittisen tunnisteen henkilöä ja päivää kohden. Käytössä
vain tutkimusajurin valitsimella `--journal`, ei tornin tavallisessa
ajossa. Ryhmittele ja poista uusinnat henkilölohkoissa ajon jälkeen.
Silloin saadaan myös eri lähettäjien määrä. Ei uusia tietoja toimijoille.
512 henkilön ja 120 päivän koe, tallennus ja palautus päivän 100 kohdalla:
245 760 tavua, 60 038 eri suunnattua yhteyttä. Regressiotestissä tarkka
vertailu pienen verkon bittitauluun. Miljoonalla 3 000 päivää tarkoittaisi
12 GB valintatiedostoa levyllä, ei GPU-muistissa. Tämä ei nosta laskennan
nykyistä henkilörajaa.

Miljoonalla henkilöllä olisi 100 miljoonaa suunnattua paikkaa ja 10 miljardia
paikan ja tuotteen yhdistelmää. G42 oli **osavaihe**, ei koko miljoonan
henkilön talouden kierros. Tiheiden
taulukoiden 143,26 GB ei mahdu kumpaankaan näytönohjaimeen. Nykyisen
tiiviin rakenteen arvio, GB desimaalina:

| Miljoona henkilöä | GPU-puskurit | Esitarkistuksessa vapaata vähintään |
|---|---:|---:|
| 8 tavallista historiasivua | 105,23 | 117,28 |
| 6 tavallista historiasivua | 88,43 | 98,80 |
| 6 sivua ja kokeellinen neljän bitin lisäys | 84,01 | 93,94 |

Tarkista aidosti vapaat tavut, ei pelkkää mallimerkintää tai GB/GiB-
nimikettä. Isäntäkoneen pysyviä taulukoita olisi noin 23,26 GB, **ei**
koko ohjelman kulutus. 64 GB:n koneella myös Windowsin sitoumusvara,
valmistelun ja palautuksen väliaikaiset taulukot ja kirjoitusmahdollisuus
on mitattava. Suoraviivainen 100 000:n aikojen kertominen kymmenellä
antaisi noin 49,9 s/päivä ja 41,6 h, kuusi kirjoitusta yhteensä noin
341 GB. Ei toteutettu nopeus eikä lupaus riittävästä muistista.
Kolmen tunnin vaade olisi 3,6 s/päivä eli lähes 14-kertainen läpimeno.
Tuo ei tarkoita 14 kortin hankintasuositusta.

## G63: siirtokoe Windowsissa

[Ohje ja komennot](GPU_TOWER_START.md), [Blackwell-käännös](experiment_results/parallel_g63blackwell.json),
[tuoreen Git-kopion ajo](experiment_results/parallel_g63clone20.json).
Lähdekoodista rakennettu erillinen MSVC/Rust-kirjasto. Toisen hakemiston
DLL:n tunniste erosi alkuperäisestä. Pythonissa käytettiin tämän koneen
valmiiksi asennettua 3.11-ympäristöä, ei uutta verkkoasennusta.
CUDA 12.9 NVRTC käänsi päivän, tilatiedoston ja raportoinnin ytimet
SM 12.0:lle. **Ei fyysisen Blackwell-kortin ajotesti.** Molemmat
mittaukset tässä tehtiin samalla RTX 4090 Laptopilla.

- Ensimmäinen 20 000 henkilön vertailuikkuna: 1,1625 s/päivä, uusi klooni
  1,1250 s/päivä. Saman siemenen toinen toteuma, ei sama kuittijono.
  Uusinnassa 1,98 % vähemmän kauppoja, LS 23,65 vs. 25,53, LS-Gini
  0,288 vs. 0,276 ja harvinaisten kiertoindikaattori 18,51 % vs.
  16,99 %. Jo toisena päivänä 327 987 vs. 327 995 vaihtoa.
  **3,3 %:n nopeussuhdetta ei pidetä optimointina.**
- Hallittu pysäytys päivään 109 (normaali tallennusväli 100),
  jatko uuteen hakemistoon päiville 110–114. Lisäksi alkuperäisen pitkän
  ajon mittarihistoria ja **vain** päivän 1 500 tilahakemisto kopioitiin
  puhtaaseen klooniin. Sieltä palautettu historia oli 1 500 riviin asti
  tavuittain sama. Päivä 1 501: 1 620 552 vs. alkuperäiset 1 620 644
  kauppaa, LS 31,678 vs. 31,683. Uuden suorituksen eroa ei pidä
  sekoittaa palautuneen lähtötilan eroon.
- Tarvitaan yhä todellinen mittaus kohteessa. Jos pelkkä GPU-vaihe
  ohjauksineen nopeutuisi 1,5- tai 2-kertaiseksi **ja muu aika ei
  muuttuisi**, 100 000:n ehdolliset ajat olisivat 2,91 tai 2,28 h.
  Miljoonalle vastaavat kertolaskut olisivat 29,1 tai 22,8 h.
  Eri CPU, muistiväylä, kortin kuormitus, tiedostot ja kauppojen
  lukumäärä voivat muuttaa tulosta. Vertaile ensin 20 000 / 210
  kierrosta, sitten 100 000 / 225. Ei automaattista pitkää jatkoa.

## G64: ennustaako verkostoasema myöhempää elintasoa?

[Menetelmä](scripts/parallel_lab/directed_mobility.py),
[laskelma](experiment_results/parallel_g64mobility.json).
Suosio tarkoittaa muiden meille kohdistamien valintojen määrää, ei
varallisuutta, kaverilistan kokoa tai verkoston välittäjäasemaa.
Kuudesta aidosta tallennuksesta laskettiin henkilökohtainen LS uudestaan
perustarpeen, tavoitetason, yhteisen lisäkorin ja jäljelle jääneen
puutteen avulla. Tarkistukset alkuperäiseen keskiarvoon, mediaaniin,
Giniin ja ylimmän kymmenyksen osuuteen. Kukaan ei saanut näitä
havaintoja päätöksentekoonsa.

Ennusteessa 16 000 opetus- ja samat 4 000 erillistä testihenkilöä joka
välillä. Selittäjinä kaikki 100 alkuperäistä lahjakkuutta ja ennustettavan
suureen oma lähtötaso sekä sen neliö. Lisäsarakkeeksi toinen suure
vakioituna opetusaineistossa. Taulukossa erillisen testijoukon selitysasteen
**lisäys prosenttiyksikköinä**, ei LS:n prosenttimuutos. Ryhmävertailun
kymmenyksien rajalle osuvat tasapelit painotettu murto-osin.

| Lähtö → loppu | Suosio ennustaa LS:ää | LS ennustaa suosiota | Myöhempi LS, alussa suosituin / vähiten suosittu kymmenys |
|---|---:|---:|---:|
| 500 → 1 000 | +0,96 | +1,08 | 45,4 / 30,9 |
| 1 000 → 1 500 | +0,22 | +0,85 | 41,6 / 28,4 |
| 1 500 → 2 000 | +1,48 | +0,46 | 42,2 / 27,5 |
| 2 000 → 2 500 | +3,02 | +0,96 | 55,4 / 33,7 |
| 2 500 → 3 000 | +0,84 | +0,76 | 41,4 / 26,6 |
| 500 → 3 000 | +0,11 | +0,06 | 33,9 / 27,2 |

Molempiin suuntiin ennustearvo oli positiivinen kaikilla viidellä
500 päivän välillä. Sekoitettu lisämuuttuja muutti selitysastetta
alle 0,07 prosenttiyksikköä kumpaankin suuntaan. Lahjakkuudet yksin
selittivät myöhemmästä LS-vaihtelusta 6,4–10,2 %. Yksi lisähajonta
suosiossa liittyi mallin mukaan noin 1,8–4,5 LS-yksikköä korkeampaan
tulevaan tasoon. Näillä muuttujilla ei selitetä suurinta osaa eroista.
Etu heikkeni pitkällä välillä: päivänä 500 suosituimmasta kymmenyksestä
22,7 % ylsi LS:n yläkymmenykseen päivänä 1 000 mutta 13,4 % päivänä
3 000. Vähiten valituista vastaavasti 6,8 % ja 7,5 %.

Havainto sopii kaksisuuntaiseen valikoitumiseen. Se ei ole osoitus siitä,
että tunnetuksi tekeminen nostaisi elintasoa tai että vauraus valuisi
kumppaneille. Henkilöt ovat toistensa naapureita, ainoastaan yksi
taloussiemen ja samat henkilöt eri aikoina. Alue, varastot, erikoistuminen
ja koetut hinnat voivat vaikuttaa molempiin. Seuraava testi olisi
ennalta lukittu usean siemenen ennuste ja erillinen parivertailu uusien
asiakkuuksien syntyhetkestä, eikä pelkän tasaisemman tai epätasaisemman
jakauman pitäminen onnistumiskriteerinä.

## G65–G66: sama lähtötilanne, eri kuittijono

[Kaksi mittausta](experiment_results/parallel_g65replay.json) ja
[tarkennettu uusinta](experiment_results/parallel_g66bridges.json),
[analyysiohjelma](scripts/parallel_lab/directed_receipts.py).
Ei muutoksia agenttien päätöksiin. Kuittien ajoitusmittaus lisää
synkronointia, joten näitä kokeita ei käytetä nopeusvertailuna.

- Toistettiin päivät 1–2 kummassakin tarkistuksessa neljästi. Päivän
  1 jälkeen ei kauppoja, kukin valitsi yhden henkilön. Tarkistettujen
  tilataulukoiden, ryhmäjaon ja suorituskalenterin tiivisteet täsmäsivät.
  Päivän 2 toteutumat 327 971–327 999. G66:ssa muuttui 232–257
  henkilön oma yritysloki 20 000:sta verrattuna saman sarjan ensimmäiseen.
  Ensimmäisen eron ryhmässä kukin ero koski kahden tai useamman samaa
  henkilöä tavoitelleen asiakkaan ryhmää. Tarkastetun vastapuolen
  ensimmäisessä eroavassa tapahtumassa seuraava asioija oli eri
  kaikissa kolmessa vertailussa. Esimerkiksi molemmat halusivat g80:aa
  henkilöltä 19 832. Sitoutumisjärjestys oli toinen. Vähäinenkin ero voi
  kasvaa talouden kehittyessä. Tämä osoittaa yhden toistettavan eron
  lähteen, ei takaa kaikkien myöhempien erojen syytä.
- Molemmissa mittauksissa palautettiin erikseen päivät 500, 1 500 ja
  3 000. Jatkettiin neljä päivää kussakin. Ei riippumattomia siemeniä.
  G65: 19 277 291 ja G66: 19 296 195 sopimusta, tarkistetuissa kuiteissa
  ei oman hyväksymisrajan tappioita eikä sallittua suurempia tasevirheitä.

Kumpikin luovutettu tuote lasketaan, ei oleteta kumpaakaan rahaksi.
Osuudet eivät ole varaston tai hintojen painottamia. Nimittäjä vaihtelee
kuten taulukossa, laskenta kootaan vasta päivittäisen ryhmittelyn jälkeen.

| Harvinaisten g0–g24 osuus | G65 | G66 |
|---|---:|---:|
| Kaikki luovutukset, 2 per sopimus | 14,64 % | 14,72 % |
| Sama henkilöpari ja samat kaksi tavaravirtaa kerran päivässä | 14,71 % | 14,78 % |
| Sama henkilöpari ja sama hyödyke vain kerran päivässä vastikkeista riippumatta | 18,03 % | 18,12 % |

Aloittajan vaihtuminen ei itsessään tarkoita tavaravirran kääntymistä.
G65:ssä vain 675 ja G66:ssa 661 kuittia kuului pareihin, joissa samat
kaksi tavaraa kulkivat saman päivän kuluessa myös täsmälleen toisin päin.
Ei edellytetä määrien yhtäsuuruutta, joten tämäkään ei ole 675 peruttua
kauppaa. Tavallisten tuotteiden luovutuksia oli noin 1,48 ja harvinaisten
1,16 per tuote, pari ja päivä. Ääritapausten perusteella muodostuva käsitys
harvinaisten yleisestä liikakierrosta ei tämän mittarin mukaan pidä paikkaansa.

**Vaihtuuko kumppani?** G66:ssa valittiin kunkin aloittajan omalta
varastointivuorolta jokainen hyväksytty kauppa, jota seurasi samana
päivänä samalla vuorolla toinen hyväksytty kauppa. Katsottiin, antoiko
hän juuri hankittua lajia seuraavassa sopimuksessa. Eriä ei yksilöidä.
Sama henkilö voi osallistua useaan havaintoon. Tässä kysytään aidosti
eri asiaa kuin edellä: oma aloitteellinen toiminta, ei maksusuunta.

| Hankittu laji | Mahdollisia jatkoja | Käytti seuraavassa | Sama kumppani, kolmas laji | Eri kumppani, kolmas laji | Eri kumppani, alkuperäinen laji |
|---|---:|---:|---:|---:|---:|
| g0 | 152 280 | 6 872 | 1 868 | 4 668 | 336 |
| g0–g24 | 4 150 717 | 120 587 | 7 819 | 101 813 | 10 955 |
| g25–g99 | 14 131 596 | 655 932 | 7 634 | 487 264 | 161 034 |

Saman henkilön kanssa ei näissä välittömissä jatkoissa kertaakaan
palattu samaan alkuperäiseen lajiin. Mutta 27,2 % g0:n välittömistä
uudelleenkäytöistä meni samalle vastapuolelle **kolmatta lajia** vastaan.
Kaikki nämä 1 868 tapausta tulivat vain 43 aloittaja-päivältä. Kun
kumppani ja vastike molemmat vaihtuvat, g0:lla oli 2 753 aloittaja-päivää.
Esimerkiksi G66:n päivänä 1 504 yksi henkilö hankki g0:aa g75:llä
169 kertaa. Väleissä oli 168 hankintaa g72:ta g0:lla saman toisen
henkilön kanssa. Se vastaa hinnan ja eräkoon jakamaa vaihtoa kolmen
lajin välillä; se ei yksin ole näyttöä verkostoa yhdistävästä rahasta.

Eri kumppanin ja kolmannen tavaran saanti per mahdollinen jatko:
g0 3,07 %, harvinaiset 2,45 %, muut 3,45 %. Ei välitöntä
harvinaisten ylivoimaa tässä ikkunassa. Tähän eivät sisälly seuraavat
päivät, muut aloitteentekijät eivätkä myöhemmät saman vuoron käytöt.
Saman ihmisen, saman päivän ja saman kumppaniparin toisto voi silti
kasvattaa paikallista tuttavuutta. Ennen mitään sääntömuutosta tutki
erikseen, mikä osa käytöstä **mahdollistaa** korin, jota samat osapuolet
eivät muuten saisi. Vakioi tarjottu määrä, vaihtoehtoinen vastike ja
kitka, eikä tulkita kahta peräkkäistä kuittia todisteeksi rahasta.

## Mittausten toistaminen

Tulosten tarkistus ilman uusia ajoja: [tornikoneohjeen](GPU_TOWER_START.md)
`Evidence`. Myös vanhempia historiakokeita on dokumentoitu, eikä kaikkea
raakadataa ole Gitissä. Uusien koetulosten nimiä ei saa käyttää uudestaan.
Pitkä tutkimusajo alla vaatii suoritettua `Setup`- ja `Verify`-vaihetta,
tilaa, noin tunnin lähtökoneella ja yksin käytettävän GPU:n. Aja tämä
vain haluttaessa uusi tutkimusotos, **ei** tavallisena asennustestinä.
Alkuperäinen G60-ajuri on linkitetty edellä. Uudempi ajuri lisää
valinnaisen G62-päiväkirjan ja levyn esitarkistuksen.

```powershell
$env:PYTHONPATH="$PWD\tmp\tower_native;$PWD\src"
$env:EM_TOWER_NATIVE="$PWD\tmp\tower_native"
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:CUPY_CACHE_DIR="$PWD\tmp\cupy_tower_cache"
$env:EM_NATIVE_BASKET_SEARCH='optimized'
$env:EM_PRICE_LIVE='1'
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$py='.\.venv\Scripts\python.exe'
$base='runs/recheck20'
$long='experiment_results/recheck20.json'
& $py -u -m scripts.parallel_lab.resident_long --out $long --root $base --population 20000 --seed 2161 --days 3000 --sample 50 --save 500 --restart 1500 --width 512 --pages 8
```

Saman talouden tallenteista, yksi komento kerrallaan:

```powershell
$frames=@("$base/gpu_0000500","$base/gpu_0001500","$base/gpu_0003000")
$cuts='experiment_results/recheck_cuts.json'
& $py -u -m scripts.parallel_lab.directed_cuts --folders @frames --seeds 2282 2283 --follow 3 --out $cuts
& $py -u -m scripts.parallel_lab.directed_report --long $long --cuts $cuts --out experiment_results/recheck_report.json
& $py -u -m scripts.parallel_lab.directed_reach --long $long --seed 2417 --sample 128 --out experiment_results/recheck_reach.json
& $py -u -m scripts.parallel_lab.directed_mobility --long $long --seed 22489 --out experiment_results/recheck_mobility.json
& $py -u -m scripts.parallel_lab.directed_receipts --folders @frames --replays 4 --days 4 --out experiment_results/recheck_receipts.json
```

G65:n ensimmäisen version tunniste on [6900054](https://github.com/REOLinturi/Emergent_Money_Agents/tree/6900054f983e554e87e7649b16984eafaf07822a).
G66 lisää siihen välittömät jatkot ja ensimmäisen yhteisen vastapuolen
eroavan palvelujärjestyksen. Mittareiden analyysi ei muuta taloutta.
Suurille tuotantokokeille käytä erillistä käynnistintä; yksityiskohtaisia
kuittikokeita ei ole mitoitettu yli 20 000 henkilölle.
