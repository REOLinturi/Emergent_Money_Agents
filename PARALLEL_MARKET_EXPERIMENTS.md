# Rinnakkainen työ ja kahdenvälisesti sitovat kaupat

[Edellinen CPU-vertailu](PRICE_SEARCH_PERFORMANCE.md) |
[Ajoprofiilit](PERSONAL_PRICE_TRIALS.md) |
[Aiempien aaltojen rajat](AGENT_WAVE_EXPERIMENTS.md).

**Kaksi eri kysymystä.** G1–27 tutkii, miten pitkälle voidaan nopeuttaa
säilyttämällä jopa tapahtumajälki. G28:sta lähtien tutkitaan myös
mallivaihtoehtoja. Yksittäisen kotitalouden polku ja suhdanteen vaihe
saavat vaihtua. Taloustulosten pitää olla uskottavia myös silloin, kun
suhdannehuiput eivät osu samoille kierroksille. Samaa laskentaa eri
tekniikoilla toteutettaessa tarkistetaan edelleen täsmällinen vastaavuus
virheiden löytämiseksi. Ilmiökokeen onnistumista ei päätellä tästä.

## Mikä tässä on mallin kannalta olennaista?

Kauppa muuttaa välittömästi molempien varastoja. Seuraava päätös samallakin
vuorolla voi paljastaa uuden maksuvälineen tai viedä aiemman maksukyvyn.
Jos yhteinen aalto aloittaa kaikkien kulutuksen yhtä aikaa, tämä muuttaa
itse markkinan toimintaa. Se ei ole vain tapa suorittaa sama lasku.

**Täsmävertailussa tietokone saa tehdä vertailulaskun ennen vuoroa. Agentti ei saa päättää
ennen vuoroaan.** Kukaan ei varaa tavaraa tai saa toisen toimijan ennustetta.
Ainoat hyväksyttävät vertailut koskevat omaa ja kyseisen suoran tuttavan
senhetkistä tilaa. Keskeneräinen valmistelu ei ole havainto, epäonnistunut
kauppa eikä syy nostaa luottamusta. Tavoitteet, sallittu määrä, ostoraja,
varastot, kontaktit, kustannukset ja valinnan sitovuus kuuluvat alkuperäiseen
järjestykseen. Yksi replan jokaisen kaupan jälkeen. Ei lisärajaa tuttaville
tai tuotteille. Tutkimuksen taloussääntöjä ei kalibroitu nopeuden vuoksi.

Vertailutaso on erillinen **combo**-koontiversio (ei aiempi Python-exact
eikä tuotantoasennus), SHA256
`bb1f01bd04b9a715034334a15521f909a28387bb463ab1c53a7c8f95863eca1a`.
R, A ja V ovat eri talouskokeita, eivät eri suorittimia. Jokainen menetelmä
verrataan aina saman tilan jatkoon. R = 2039, A = 2129 (buffer-hold),
V = 2131 (stocked-hold). 10 000 agenttia, 100 tuotetta, kaikki 100 tuttavapaikkaa
käytössä. Käytössä ovat syntyneet tuttavuudet, ei keinotekoisesti täytettyjä
kontakteja. Vertailukoneen CUDA-laite on RTX 4090 Laptop, ei toisen koneen
RTX 6000. Windows, Idle, muutoin kahdeksan Rayon-työntekijää ellei toisin mainita.

## Mittaus ja hyväksyminen

- [Profiili](experiment_results/parallel_combo_profile.json) on instrumentoidun
  askeleen erittely; osittain sisäkkäisiä aikoja ei saa summata. R251:llä
  alkupisteytykseen ja ensimmäiseen valintaan meni yhteensä 1,24 s; noin
  4,68 s askeleesta. Vaikka koko tämä osuus katoaisi, muu työ jäisi jäljelle.
  Se on yhden vaiheen optimistinen raja, ei yleinen alaraja.
- Nopeuden seulonta: ensin lämmitys, sitten vastakkaiset suoritusjärjestykset
  ja samat lähtötilat. Seula on vähintään neljä paria, vähintään 75 % voittoja,
  nopeussuhteen mediaani yli 1 + max(0,02; mediaanipoikkeama) ja molemmissa
  järjestyksissä yli 1. Se ei ole tilastollinen merkitsevyystesti. Eri
  konekuorma, kellotaajuudet ja muuttuva aktiivisten kauppojen määrä
  rajoittavat yleistämistä.
- **Askel** sisältää koko `engine.step()`-kutsun, ei levylle vientiä.
  **Kokonaisaika** sisältää lisäksi raportin muodostuksen ja JSONL-flushin
  joka kierroksella sekä pakkaamattoman tarkistuspisteen joka viidennellä.
  Tarkistusajo, ohjelman käynnistys, lukeminen vertailua varten, kopiointi
  ja käännös eivät ole nopeusmittauksia. Erillistä dashboardia ei ajeta.
- Varmennuksessa vaaditaan sama alkuperäinen järjestys ja samat tulokset,
  myös hylätyt yritykset (13 kenttää: osapuolet, vaihe, tavarat, tuttavapaikka,
  syy, pisteet, tavoite, toteutunut määrä, vaihtosuhde, molemmat kitkat),
  71 tilataulukkoa tavuina, skalaarit, historia, yhdeksän laskuria ja
  raportti. Yrityslokia ei käytetä ajoitusmittauksessa.
  Tämä on tekninen vastaavuus testatuilla poluilla. Se ei todista
  talousmallin yleistä realismia tai ilmiöiden toistumista muilla siemenillä.

## Riippuvuudet

[Kuusi mittausta](experiment_results/parallel_exposure.json) kertovat,
kuinka suuri osa toteutuneiden vuorojen työstä altistui aikaisemmalle
kirjoitukselle samassa kahdeksan ryhmässä (paino max(1, yritysmäärä)).
Tämä **ei ole** peruttujen kauppojen tai välttämättömien uusintojen osuus.

| Tila, seuraava kierros | Koko tuttu tai itse | Tarkempi kosketus | Vain oma tai jo sulkeutunut tuttu |
|---|---:|---:|---:|
| R51 | 38,6 % | 37,2 % | 2,9 % |
| R251 | 69,6 % | 62,8 % | 9,4 % |
| R451 | 71,0 % | 64,5 % | 12,8 % |
| R2001 | 73,1 % | 67,4 % | 20,3 % |
| A451 | 70,6 % | 66,0 % | 15,6 % |
| V451 | 71,9 % | 68,1 % | 11,3 % |

Tarkempi sarake = omaan tilaan, julkaistuun tuttavaan, kontaktiin,
kelpoisuusrajan muutokseen tai yritetyn tuotteen varastoon osunut muutos.
Tuttavalisäys lasketaan varovaisesti vaikka linkki olisi jo ollut olemassa.
Viimeinen sarake ei turvallisesti riittäisi tarkistukseksi. Aiempien
toimijoiden vaihdoilla on myös epäsuoria vaikutuksia. Kokonaisten vuorojen
optimistinen simulointi kopioimalla ja tarvittaessa uusimalla kaikki ei
ole ensisijainen reitti. Erillisten siementen ajo eri laitteilla säilyttää
riippuvuudet, mutta kasvattaa tutkimuksen läpäisyä, ei lyhennä yhden
talouden kestoa.

## Mitä kokeiltiin?

1. **Silmukoiden vaihto ja SIMD.** Kutakin omaa maksuvaihtoehtoa kohti
   arvioidaan yhdelle tuttavalle enintään kahdeksan myytävää tuotetta
   vektorina. Esimerkiksi R251:llä tuttava tarjoaa keskimäärin 53,1
   kyseiselle toimijalle mahdollista tavaraa, mutta kelpuuttaa vain 3,35
   maksuvaihtoehtoa. Liukulukulaskun järjestys säilyy, ei yhdistettyä
   kerto-yhteenlaskua eikä jakolaskun likiarvoa. Tasapisteissä vanha
   tuote-, paikka- ja maksuvälinejärjestys. Myös kaikki varavaihtoehdot
   jäävät mukaan. [Pelkkä järjestys](experiment_results/parallel_column.json)
   ei ohittanut vakaasti vertailua; [AVX2](experiment_results/parallel_lanes.json)
   oli selvästi lupaavampi. Nämä ovat kahden toiston esikokeita.
2. **Lomittuva ennakointi.** CPU tai GPU muodostaa vain ehdokasavaimia.
   Tieto on vanhaa jo vuoron sisällä, koska varastohaku seuraa kulutusta
   ja tuotantoa. Uusi tarjonta ei siis ole harvinainen poikkeus.
   Jokaisen rivin avaushetkellä säilytetään vanhat positiiviset avaimet
   vain muuttumattomilta tutuilta ja yhä mahdollisista yhdistelmistä.
   Uudet maksut arvioidaan kaikille nykyisille tuotteille, yhteiset maksut
   uusille tuotteille. Jos tarjous muuttuu, koko kyseisen tuttavan vanha
   joukko poistetaan. Tuotteen loppuminen ei estä sen uutta käyttöä
   myöhemmän täydennyksen jälkeen. Myös valittu ykkönen tarkistetaan.
3. **Välimuistin oikeellisuus.** Ensimmäinen
   [CPU](experiment_results/parallel_cpu_audit1.json)- ja
   [GPU](experiment_results/parallel_gpu_audit1.json)-versio tarkisti koko
   hintapaketin ja laski sen kokonaan uusiksi yhdenkin muutoksen jälkeen.
   R251:llä 16 vuoron ikkunassa näin kävi 1 745 vuorolle.
   Ensimmäisessä osakorjauskokeessa agentin 9 yritys indeksillä 3 328
   valitsi väärän tuttavan: yhden tuttavan osataulukko käytti läpinäkyvyyttä
   paikasta 0 eikä paikasta 3. Kokeilu pysäytettiin. Korjattiin alkuperäisen
   paikan indeksi molemmissa laskentareiteissä, ei hintasääntöä. Erillinen
   täysi bittivertailu kuittasi korjauksen. [R251, V451 CPU](experiment_results/parallel_win3_cpu_audit.json)
   ja [GPU](experiment_results/parallel_win3_gpu_audit.json) täsmäsivät myös
   yritys yritykseltä. R251:llä korjattavia paikkoja oli vain 1 981 / 1 000 000.
4. **GPU koe-eränä.** [Alkuperäisten vaihtojen otos](experiment_results/parallel_panels.json)
   ja [toisto laitteella](experiment_results/parallel_replay.json): 6 × 512
   oikeaa ensimmäistä varastohakua, 48 303 404 kelpoista vertailua,
   5 358 907 positiivista avainta mukaan lukien jatkovaihtoehdot. Molemmat
   CUDA-jaot tuottivat samat avaimet ja niiden bittiarvot. Ryhmä 32, neljä
   lohkon sisäistä 32 säikeen ryhmää tuttavaa kohti: valmiilla laitesyötteellä
   noin 1,0–1,4 µs/vuoro, siirtoineen 29–40 µs. Tämä ei sisällä hintojen
   pakkausta, muuttuneiden tietojen korjaamista eikä kauppoja. Ei kerrota
   näitä lukuja kokonaiskierroksen nopeutuksena.
5. **Koko kaupan kirjanpito.** Vastapuolen omien aikasarjojen päivityksen
   voi kerätä kuiteiksi, purkaa FIFO-järjestyksessä juuri ennen omaa vuoroa
   ja lopuksi eri henkilöiden jäljellä olevat kirjaukset rinnakkain.
   Varaston, kelpoisuuden ja linkkien päivitys ei viivästy.
   [Vastaavuus](experiment_results/parallel_post1_audit.json) säilyi, mutta
   [samalla versiolla](experiment_results/parallel_ledger_screen.json)
   kahdeksalla työntekijällä tehty loppupurku voitti pelkän vektorihaun
   vain 2/4 kummassakin taloudessa. Tätä lisämutkaa ei suositella.
6. **Kaksi erillistä GPU-siirtokoetta.** [Ikkunan limitys](experiment_results/parallel_win4_gpu.json)
   sallii laskennan yhdellä aiemmin kopioidulla paketilla samalla kun pääsäie
   julkaisee edellisen ikkunan. Työntekijällä ei ole kirjoitusoikeutta yhteiseen
   tilaan. [Hintahakemisto GPU:lla](experiment_results/parallel_g5_screen.json)
   pienensi siirtokuormaa, mutta kasvatti pakkaus- ja synkronointityötä:
   4,36 / 5,50 s vastaan saman kokeen vektorihaku 4,03 / 5,12 s (R251 / V451).
   [1, 4 tai 8 vaihtoehdon palautus](experiment_results/parallel_g6_screen.json):
   jokaisen tuoterivin viimeinen palautettu täsmällinen kokonaisjärjestysavain
   on piilossa olevien vaihtoehtojen yläraja. Kun jäljellä oleva voittaja ei
   enää kata rajaa, arvioidaan koko rivi uudelleen. Kyse ei ole karsimisesta.
   [Kärki](experiment_results/parallel_g6_1_audit.json) ja
   [neljän palautus](experiment_results/parallel_g6_4_audit.json) täsmäsivät
   tarkistuslokiin, mutta mikään syvyys ei voittanut molemmissa talouksissa.
7. **Valinnan ja haun erottelu.** [Pelkkä rivilopputulosten vektorimaksimi](experiment_results/parallel_g7_screen.json)
   auttoi V:ssä mutta ei R:ssä; pelkkä rinnakkainen hintojen pakkaus hävisi
   molemmissa. [Vastinpaikat ja saatavuusindeksi](experiment_results/parallel_g8_screen.json)
   tuottivat lupaavamman yhdistelmän. Jos aiemman vastinpaikan sisältö vaihtui,
   alkuperäinen haku ratkaisee uuden. Puuttuva linkki ei voi syntyä ilman
   jompaakumpaa toimijaa: saman parin lisäys päivitetään myös kulutusvaiheessa.
   Vain tarjousten saatavuusmaskien muutokset tarvitaan käänteisindeksin
   päivittämiseen. [Tarkistus](experiment_results/parallel_g8_audit.json) laskee
   rinnalle myös jokaisen suoran hintapaketin, paikan ja indeksin.
8. **Yhdistetty työ ja myöhäinen tarkistus.** Työntekijä muodostaa saman
   toimijan indeksin ja hinnat, pisteyttää ne ja siirtyy seuraavaan
   tehtävään. Kun vain saatavuus muuttuu, vanha arvio voi säilyä jonossa:
   se ei pääse lopputulokseen ilman elävää varastosääntöä. Jos hinta,
   tuttu tai vastavuoroisuus muuttuu, koko paikan arviot poistetaan ja
   uudet avataan *ennen* voittajan valintaa. Saatavuuden palautuminen
   lisää vaihtoehdon aina uudestaan. [Vertailu](experiment_results/parallel_g9_screen.json):
   32 toimijan ikkuna 3,47 / 4,33 s vastaan vektorihaku 3,90 / 4,93 s,
   parikohtaisten suhteiden mediaanit 1,133 ja 1,134. Erillinen
   [16 toimijan loki](experiment_results/parallel_g9_audit.json). Pelkkä
   suurempi ikkuna ei ratkaise riippuvuuksia: W32:ssa R251:n 1 000 000
   paikasta täytyi laskea uudelleen 3 982, mutta vain tämän vuoksi olisi
   jouduttu hylkäämään kokonaan 3 098 toimijan valmistelu.
9. **Vierekkäin sama suure, ei kaikki yhden tuotteen tiedot.**
   [Koe](experiment_results/parallel_g10_screen.json) ja
   [tarkistus](experiment_results/parallel_g10_audit.json). Aiemmin tarjoukset
   kerättiin ensin tiiviiksi vektoriksi. Suorassa järjestyksessä kahdeksan
   rinnakkaista jakoa edellyttävät vain muutamaa vierekkäistä lukua.
   Sama toiminto palvelee myös kesken vuoron avautuvia maksuvaihtoehtoja.
   Kaikki saman vertailun luvut ovat saman binäärin lämmityksen jälkeisiä
   neljän toiston mediaaneja, eivät peräkkäisiä kierroksia:

| 10 000 / 100 / 100 | R251, s | V451, s |
|---|---:|---:|
| Vektorihaku koottuna | 3,843 | 4,811 |
| Suora vektorihaku | 3,459 | 4,013 |
| Suora haku, 16 ennakointia, indeksit | 3,286 | 3,868 |
| Lisäksi myöhäinen tarkistus ja yhdistetty työ | 3,148 | 3,832 |

10. **Myös mahdollisesti myöhemmin tarjottavat maksutavat GPU:lla.**
    Yksi 128 bitin maski jokaiselle ennakointihetkellä tuttavan hyväksymälle
    maksutuotteelle, myös kun sitä ei vielä omisteta. Nollabitti sulkee pois
    vain täsmälleen ei-positiivisen neuvotteluvaran: kaikkien sallittujen
    roolien kertoimet ovat positiivisia. Ei virallista maksuvälinelistaa.
    Puuttuva tieto tai hinnan muutos palauttaa tavallisen haun.
    [CUDA- ja CPU-maskit](experiment_results/parallel_g11_audit.json)
    täsmäsivät 5 511 502 + 26 654 177 tapauksessa. Mukana ovat taulukon
    viimeisen ositetun 32 tuotteen ryhmän käyttämättömät bitit.
    [Pakotettu ylivuoto](experiment_results/parallel_g11_overflow.json):
    R51:n 10 000 toimijaa joutuivat kaikki käyttämään kokonaista varahakua;
    kaikki 1 689 208 päätöstä täsmäsivät. R51:lla 811 293 tuttavuutta
    miljoonasta paikasta oli käytössä, R251:llä ja V451:llä miljoona.
    Ei sekoiteta luonnollisia tyhjiä paikkoja laskentakarsintaan.

11. **Mitkä voitot ovat aidosti rinnakkaisuudesta?**
    [Eristetyt prosessit, neljä vertailuparia/tila](experiment_results/parallel_g10_workers.json).
    Verrokeista sekä yhden että kahdeksan Rayon-työntekijän suorassa
    haussa oli sama SIMD-koodi. Pelkkä säikeiden lisääminen ei vaikuttanut
    siihen (suhde 0,995). Työn valmisteleminen ikkunaan maksaa:

| Askel, mediaani s | R251 | V451 |
|---|---:|---:|
| Aiempi combo, 8 | 4,370 | 5,930 |
| Suora vektorihaku, 1 | 3,539 | 3,987 |
| Sama + W32, 1 | 4,066 | 4,872 |
| Sama + W32, 8 | 3,277 | 3,777 |

    W32 1 → 8: parimediaani 1,286×. Mutta W32 8 vs suora 1 vain
    1,056×; yhdistelmä vs combo 1,492×, 8/8 voittoa. Nopeutuskertoimia
    ei kerrota keskenään. W32 8 käytti CPU-aikaa noin 1,50 kertaa
    seinäkelloajan. Kahdeksan työntekijää ei tarkoita kahdeksan jatkuvasti
    toimivaa ydintä. Tässä W32 tarkoittaa 32 etukäteen laskettua
    hintapakettia, ei yhtään ennenaikaisesti tehtyä päätöstä.

12. **Riippumattomat kokeet.** [Kolme maailmaa rinnakkain](experiment_results/parallel_g10_ensembles.json).
    Yksi Rayon-työntekijä per simulaatio, suora vektorihaku. Kaksi askelta
    kussakin kolmessa maailmassa RAM-muistista, 4 vuorottelevaa paria.
    Kolmen yhteisaika 20,914 → 10,217 s; nopeussuhteiden mediaani 2,048×.
    Yhden maailman oma askel päinvastoin *hidastui*: 3,29 → 4,23,
    3,13 → 4,18 ja 4,06 → 5,11 s. Tämä on hyvä tapa kerätä havaintoja
    eri siemenillä, ei saavuttaa nopeampaa aikasarjaa samasta taloudesta.
    Ei ajanottoon mukaan tiedostojen lukua, raportteja tai tallennusta.

13. **Parhaan CPU-haun haastaminen.** Ensimmäinen
    [CUDA-vertailu](experiment_results/parallel_g11_screen.json) näytti
    edulliselta hitaampaa hakua vastaan. Kun sekä CPU että GPU saivat
    suoran asettelun ja samaan kokeeseen otettiin nopein CPU,
    [kuusi toistoa](experiment_results/parallel_g12_screen.json) eivät
    vahvistaneet etua. CPU:n W32 ilman etumerkkejä 3,27 / 3,84 s,
    CPU:n W64 etumerkeillä 3,19 / 3,69, GPU W64 etumerkeillä tavallisena
    3,39 / 3,83, suorana 4,13 / 4,56. Hitaampi ja nopeampi CUDA-tulos
    vaihtoivat paikkoja osassa toistoja. Ei tulkita tulosta pelkästään
    ytimen tai muistikaistan aiheuttamaksi.
    [CPU](experiment_results/parallel_g12_cpu_audit.json) ja
    [GPU](experiment_results/parallel_g12_gpu_audit.json) täsmäsivät
    yrityslokiin. [Koottujen kirjanpitorivien](experiment_results/parallel_g13_screen.json)
    etu jäi alle rajan (R 1,019×, V 0,991×), vaikka
    [loki](experiment_results/parallel_g13_audit.json) täsmäsi.

## Kuinka moni yhteinen tuttava todella muuttaa tarjoajan valintaa?

Lähtötieto on aina alkuperäisen sarjallisen polun tila. Ryhmän alussa
otetaan erillinen kopio vain tuttavien hintapaketeista, saatavuuksista,
määristä, tarpeista ja rajoista. Toimijan oma tilanne, aiempi kulutushaku,
vaihtuneet tuttavat ja kulutusvaiheessa jo asioidut vastapuolet pidetään
ajantasaisina. Muilla samoina pysyneillä tuttavilla käytetään vertailussa
ryhmän alkuhetken tietoja, joihin lisätään saman istunnon omat kaupat.
Vertailu koskee siis **toisten tarjousten vanhenemista ehdollisena
todelliselle omalle tilanteelle**. Se ei ole koko vuoron kelpoisuustodistus.
Varjomaailma ei lähetä mitään markkinan osapuolille.

[Ensimmäinen valinta](experiment_results/parallel_shadow8.json): R251,
W8, varastohaku. Tarjouspaketissa tai määrärajassa oli eroa 3 717
toimijalla. Ainakin yhden halutun tuotteen paras vaihtoehto vaihtui
874:llä, mutta koko haun ensimmäinen vaihtoehto vaihtui vain 27:llä.
Sama valinta ei vielä takaa samaa määrää. Tarkistetaan myös loppupolku.

Koko istunnon vertailussa pysähdytään ensimmäiseen eroon valinnassa
(myös kauppojen loppuminen), pisteessä, syykoodissa, ehdoissa tai
määrässä. Mukana ovat myös hylkäykset ja korin sisällä uudestaan avautuvat
maksutavat. Sama historia siis riittää omien tavoitteiden vertailuun
vain tähän kohtaan asti. W1:n pitää olla virheetön. Kaikkien kuuden
ikkunan toimiva talous täsmäsi keskenään ja kontrolliin 6 771 408
yrityksessä ikkunaa kohden; alla on **vain varjolaskun** tulos. Luvut ovat
vaihteluvälejä kuuden eri lähtötilan välillä, eivät luottamusvälejä.

| Etukäteen laskettuja | Koko varastokori sama | Ensimmäistä eroa edeltävien yritysten osuus |
|---|---:|---:|
| [1](experiment_results/parallel_prefix1.json) | 100 % | 100 % |
| [2](experiment_results/parallel_prefix2.json) | 93,0–97,3 % | 94,6–98,1 % |
| [4](experiment_results/parallel_prefix4.json) | 81,9–91,8 % | 85,4–94,4 % |
| [8](experiment_results/parallel_prefix8.json) | 64,7–82,6 % | 71,5–88,0 % |
| [16](experiment_results/parallel_prefix16.json) | 44,3–68,4 % | 54,1–78,1 % |
| [32](experiment_results/parallel_prefix32.json) | 26,8–50,7 % | 37,0–64,6 % |

Esimerkiksi R251:llä W8:n 1 742 muuttuneesta varastokorista vain 37
erosi jo ensimmäisellä yrityksellä, 729 vasta vähintään 50 yrityksen
jälkeen. Siksi pelkkä ensimmäisen tarjouksen oikeellisuus ei kelpaa
oikotieksi. Toisaalta koko ikkunan hylkääminen jo yhdestä kontaktista
haaskaa työtä. Ennakoinnin on oltava halpaa, tarkistuksen paikallinen ja
uudelleenlaskennan mahdollisimman rajattu.

[Uusi vaiheprofiili](experiment_results/parallel_g14_profile.json):
R251:n avaus 280 ms (aiemmin 1 241), mutta valmistelu nyt 430 ms
(aiemmin 15). Muut valinnat 667 ms, kirjaus ja päivitykset 721 ms,
sulkeminen 449 ms. V451:llä vastaavat 538, 508, 688, 1 042 ja 490 ms.
Ajat eivät ole riippumattomia, instrumentointi lisää omaa kustannusta.

## Hintavertailu vai koko korin ennakointi?

Perusversio G16 säilyttää etumerkkitiedot myös maksutavoille, joita
toimijalla ei vielä ole. Ennen vuoroa lasketaan lisäksi ensimmäiset
positiiviset avaimet ja omista kokemuksista saatavat hyväksyntäluvut.
Aiempi kauppa tai uusi linkki omalle riville hylkää kokemusten ennakon,
oma kulutusvaihto merkitsee muuttuneen tuotteen uudelleen laskettavaksi.
Jos maksutuote y on yhä käytettävissä ja valittu vastapuoli ottaa
sitä edelleen, muut y:llä maksettavat ehdotukset eivät menetä asemaansa
tämän maksun takia. Ostetun ja myydyn tavaran tavoitteet lasketaan silti
uudestaan. Uudet kelpoisuudet käsitellään erikseen.

- [CPU W32](experiment_results/parallel_g16_audit.json) ja
  [CUDA W64](experiment_results/parallel_g16_gpu_audit.json):
  kumpikin 4 711 008/4 711 008 samaa yritystä kuin combo. Lisäksi suora
  hinnan, etumerkin, kontaktipaikan ja indeksin tarkistus. R51, R251,
  R2001 ja V451. GPU:n rajat eivät katkaisseet yhdenkään toimijan laskua.
- [Kuusi paria/tila](experiment_results/parallel_g16_gpu.json):
  CPU W32 molemmat ennakot 2,890 / 3,633 s, ilman etumerkkejä 3,183 / 3,907 s;
  GPU W64 molemmat ennakot 3,260 / 3,925 s, pelkät etumerkit 3,355 / 3,856 s.
  Luvut ovat lämpimän askeleen mediaaneja R251 / V451.
- [Kokonaisaika](experiment_results/parallel_g16full.json) on sen sijaan
  seuraavassa taulukossa **aritmeettinen keskiarvo** kymmenestä
  peräkkäisestä kierroksesta (451–460), työjärjestys vuoroteltu.
  Raportit ja tallennukset mukana. Lisätarkistuksena kokeellinen kopio
  palautettiin levyltä kierroksen 455 jälkeen. Tarkistus ja ylimääräinen
  palautus eivät kuulu mitattuun aikaan. Kaikki 30 tilaa ja raporttia
  täsmäsivät, kaikissa pareissa kokeellinen CPU nopeampi. Yritysmääriä
  oli yhteensä 31 932 511, ei tässä mittauksessa yrityslokia.

| Tila | Combo askel | G16 askel | Combo kaikki | G16 kaikki | Kokonaisnopeutus |
|---|---:|---:|---:|---:|---:|
| R | 4,146 | 2,675 | 4,537 | 3,031 | 1,50× |
| A | 4,156 | 2,980 | 4,536 | 3,363 | 1,35× |
| V | 6,578 | 3,660 | 6,979 | 4,061 | 1,72× |

Kokeilut G17–19 ovat vaihtoehtoja, eivät jatkossa tarvittavia päätössääntöjä.
Työntekijä jäljittelee molemmat korit ja välissä tapahtuvan tuotannon.
Sama tavoite-, hintakatto-, määrä-, kulutus- ja tuotantosääntö; ei henkilökohtaista
julkaisemista, uutta suhdetta tai oppimista. Uusi satunnainen tuttavuus
lisää toimijan siihen asti listan ulkopuolisen henkilön listalle, ei
toimijan omalle. Ainoastaan oikea vuoro tekee kirjaukset, lisää tuttavan
ja laskee jokaisen valitun määrän nykyisestä maailmasta.

1. G17 vaatii saman oman lähtötilan, hinnat ja tarkat kosketetut
   kaverikohtaiset varastot. Yhtään uutta sallittua vaihtoehtoa ei saa
   syntyä. [Yksi](experiment_results/parallel_g17a1.json) täsmäsi myös
   ilman varmistushakuja. [Kahdeksan](experiment_results/parallel_g17a8.json):
   46,15 % ja 40,81 % koreista läpäisi tiukan kokeen; liian usein
   määrän pieni muutos ei oikeasti rajoittanut kauppaa.
2. [G18](experiment_results/parallel_g18audit.json) hyväksyy myös
   muuttuneen saldon, jos saatavuus ja vastaanottokyky ovat samat.
   Tarkista jokainen määrä, syykoodi ja muuttunut kelpoisuus kyseisen
   kaupan kohdalla. Muutoksesta alkaen jatka tavallista hakua nykyisillä
   varastoilla, replanilla ja hylkäyksillä. Ei jo tehtyjen kauppojen
   perumista, koko vuoron tai ryhmän uudelleenajoa.
3. [G19](experiment_results/parallel_g19audit.json) hyväksyy lisäksi
   kelpoisuusrajan muutoksia. Jokainen uusi mahdollisuus testataan myös
   kaikkia myöhemmin omistettavia maksutuotteita vastaan ja kummallakin
   hintarajalla. Jos jokin voi muuttua positiiviseksi, uusi haku.
   Kadonnut mahdollisuus ei paranna mitään, mutta kelpoisuus tarkistetaan
   aina ennen valintaa. W16: 55,6–78,5 % vuoroista eteni tähän tarkistukseen,
   ennusteesta saatiin 46,2–59,3 % kaikista valinnoista. Mukana on myös
   viimeinen oikein valittu tarjous, jonka määrä muuttui. Jokaisen
   valinta ja toteutus olivat lopulta samat kuin vertailussa.

| Kokeen sisäinen vertailu, R251 / V451 | CPU W32 ilman koriennustetta | Ennuste W16 |
|---|---:|---:|
| [Tiukka](experiment_results/parallel_g17screen.json) | 3,173 / 3,565 | 3,119 / 3,910 |
| [Sama kelpoisuus](experiment_results/parallel_g18screen.json) | 2,897 / 3,536 | 2,952 / 3,914 |
| [Lisärajat](experiment_results/parallel_g19screen.json) | 2,912 / 3,308 | 2,952 / 3,807 |

Neljä toistoa; myöskään muut kokeillut ryhmäkoot eivät voittaneet molempia
tiloja. Toimijan omat kaupat, kirjaus ja ennusteiden tarkistus jäävät
sarjalliseksi työksi. Kannattavampaa on valmistella muuttumattomampaa
tietoa kuin jäljitellä kaikki kaupat varmuuden vuoksi.

## Kuinka paljon vähemmän voi siirtää GPU:lle?

Jokaiselle tuttavalle monistettujen hintojen sijasta GPU voi käyttää
kierroksen alussa julkaistua taulukkoa. Ennen seuraavaa ennakkohakua
laite saa juuri suljettujen toimijoiden muuttuneet hinnat. Taulukon
olemassaolo ei salli yhtään uutta lukijaa. GPU lukee vain valmiiksi
yksilöityyn suoraan kohtaamiseen kuuluvia hintoja. CPU tarkistaa
mahdollisesti vanhentuneet tiedot vuorolla. Tarjouspaketissa voi lisäksi
lähettää paluusuunnan läpinäkyvyyden vain vastapuolen senhetkisille
maksutavoille: jos uusia syntyy, CPU tarkistaa ne kokonaan. Mitatut tavut
ovat hyötykuormaa, eivät PCIe-väylän laitteistolaskureita. Kustannuksena
on nyt mm. tiivistäminen, palautettavien valintojen purku ja synkronointi.

[Ensimmäinen pieni puskuri](experiment_results/parallel_g20sparse.json)
pakotti 9 959 / 10 000 V451-toimijaa tekemään varahaun, vaikka R251:llä
vastaava luku oli nolla. Siksi [tuota aikaa](experiment_results/parallel_g20screen.json)
ei pidä käyttää GPU-suorituskyvyn mittana. Uusinta 4 096:lla:
[hinnat](experiment_results/parallel_g20capbook.json) ja
[hinnat sekä harva käänteissuunta](experiment_results/parallel_g20capsparse.json)
vastasivat vertailua ilman ylivuotoa. Myöhemmin tulostilan kooksi
valittiin erän todellinen tarve pyöristettynä 256:een, aina varahaku
mahdollinen. Hinnan päivitys samalla CUDA-virralla ennen lukemista,
ei enää jokaiselle osalle omaa odotusta.

| Koe, W64 ellei muuta mainittu | MB/sykli molempiin suuntiin, R / V | Askel s, R / V |
|---|---:|---:|
| [G20 CPU W32](experiment_results/parallel_g20capscreen.json) | 0 / 0 | 3,177 / 3,698 |
| GPU suora | 2704 / 2704 | 3,357 / 3,938 |
| GPU hintataulukko | 1528 / 1528 | 3,407 / 3,817 |
| GPU + harva paluusuunta | 1276 / 1276 | 3,271 / 3,822 |
| [G22 CPU W32](experiment_results/parallel_g22screen.json) | 0 / 0 | 2,966 / 3,790 |
| [GPU yhteinen lähetys](experiment_results/parallel_g21fused.json) | 634 / 1111 | 3,317 / 3,788 |
| GPU sama W32 | 629 / 1101 | 3,219 / 3,941 |
| GPU lisäksi alkuhetken tuttavuudet | 638 / 1115 | 3,528 / 4,161 |

R = R251, V = V451. Neljä lämmintä toistoa; G20:n ja G22:n sisällä
on omat verrokit. Yksi lähes tasatulos ei ole näyttö nopeusedusta.
Koko suoran läpinäkyvyyden kopiointi kerran maksaa edelleen noin
400 MB: toimijoiden omat rivit tarvitaan kaikki yhden kerran joka
kierroksella. Vastapuolen rivit voivat muuttua jo saman kierroksen
aikana. Pelkkä laitteen suuri muistikapasiteetti ei poista tätä.

**Merkittävä oikeellisuushavainto:** ensimmäisessä koko kierroksen
läpinäkyvyyskokeessa G21 suora CPU-maskitarkistus pysäytti R251:n
ennen tuloksen hyväksymistä. Vanhan kumppanin poistuminen ja paluu
samalle paikalle voi nollata kokemuksen. Henkilötunnuksen yhtäsuuruus ei
riitä: R251:llä 188 tällaista paikkaa, ensimmäinen toimija 2146,
paikka 32, kumppani 961 (indeksit alkavat nollasta). Korjattu versio
seuraa uuden linkin todellisia kirjoituksia sekä kaupan että satunnaisen
tutustumisen yhteydessä. [G22](experiment_results/parallel_g22resident.json):
R51 0, R251 188, R2001 131, V451 83 paluuta; 4 711 008 yhdenmukaista
yritystä, ei ylivuotoa. Suora CPU-ikkuna ei käytä kierroksen alun
suhteita: jos sama henkilö olisi palannut ikkunan aikana, hän itse oli
vuorossa, mikä jo sellaisenaan mitätöi kyseiset hinnat. Myös omaan riviin
kirjoittaminen mitätöi oman kokemuksen ennakon.

[CUDA-rajatesti](experiment_results/parallel_cuda_edges.json) on riippumaton
NumPy-vertailu 34 tapaukselle, tuotteita 1–128. Mukana 32:n rajan
molemmat puolet, täsmällinen tasatilanne ja lähimmät naapurit, tyhjät
paikat, eri henkilö, saman henkilön paluu ja puskurin ylivuoto. Ylivuoto
ei saa antaa lupaa käyttää epätäydellistä joukkoa.

## Valinnan jälkeen ja työn ajoitus

- [G23](experiment_results/parallel_g23screen.json) kokeili maksuvälineen
  loppumisen tarkistusta vain valitun parin kohdalta, voittajien
  myöhäistä tarkistusta ja yhden ehdokkaan muistipuskurin kierrätystä.
  R251 / V451 perusmenetelmä 2,931 / 3,323 s. Kohdistettu 3,104 / 3,526,
  myöhäinen 2,917 / 3,556, kierrätys 3,000 / 3,670.
  [Kohdistettu](experiment_results/parallel_g23direct.json) ja
  [myöhäinen + kierrätys](experiment_results/parallel_g23lazy.json)
  säilyttivät valinnat. Mikään ei läpäissyt ajoitusrajaa.
- [G24](experiment_results/parallel_g24screen.json): kun aiemman erän
  kauppoja sitovasti suoritetaan, seuraavan erän etumerkkejä ja
  avausvaihtoehtoja voi valmistella erillisellä kopioidulla aineistolla.
  Maksuna on vanhempi tieto ja useampia korjauksia. Ensimmäisessä
  seulassa W16 limitys vs W32 ilman limitystä antoi 1,024× / 1,031×.
  Sama limitys W32 ei auttanut. Myöskään etumerkin läpäisseiden tuotteiden
  käsittely uudestaan vektoreina ei voittanut molemmissa. [Yhdistetty
  tarkistus](experiment_results/parallel_g24pipe.json) W32:lla
  4 711 008 yhdenmukaista yritystä.
- [Erillinen säiemittaus](experiment_results/parallel_g24workers.json).
  Jokaiselle säiemäärälle oma prosessi, yksi mitattu talous kerrallaan.
  Aluksi yritysloki ja lämmittely eivät kuulu kellotukseen. Seuraavaksi
  neljä käännettyä ja kierrätettyä toistoa kummassakin tilassa. Alla
  mediaanit askeleesta; CPU-aika / seinäkello on laskettu koko prosessin
  aikojen summista, ei yhtä aikaa varattujen ydinten määrästä.

| Menetelmä | R251 s | V451 s | CPU / aika R | CPU / aika V |
|---|---:|---:|---:|---:|
| Combo 8 | 4,531 | 6,142 | 1,03 | 1,01 |
| Suora SIMD 1 | 3,719 | 4,266 | 1,03 | 1,02 |
| Suora SIMD 8 | 3,571 | 4,279 | 1,04 | 1,04 |
| G16 W32 1 | 3,911 | 5,177 | 1,00 | 1,00 |
| G16 W32 2 | 3,511 | 4,308 | 1,23 | 1,27 |
| G16 W32 4 | 3,104 | 3,697 | 1,42 | 1,48 |
| G16 W32 8 | 3,222 | 3,560 | 1,51 | 1,69 |
| W16 limitys 8 | 2,831 | 3,507 | 1,82 | 2,08 |

Saman W32-algoritmin 1 → 8 parimediaanit 1,210× / 1,454×,
mutta W32:lla 4 → 8 yhteinen parimediaani vain 1,005× (4/8 voittoa).
Kukin ylimääräinen säie ei lisää nopeutta. W16 limitys päihitti W32:n
kahdeksalla kaikissa kahdeksassa parissa, mutta V451:n etu (1,019×)
jäi juuri alle rajan. Suoraan yhden työntekijän SIMD-hakuun nähden
W16 limityksen etu oli 1,320× / 1,248×. Tähän viimeiseen vertailuun
sisältyy myös uutta laskentatapaa, ei vain työntekijöiden määrä.

## Erillinen suppea CPU-versio

Kokeista erotettiin oma `-Ordered`-kooste: G16, W32. Se ei sisällä Python-
CUDA-siltaa, täyden korin ennustusta, ns. aaltoja, vaihtoehtoisia
tulokirjauksia tai niiden valitsimia. Tavallinen laaja live-kori ja
alkuperäinen ajoitus ovat edellytyksiä; alle 64 tuotetta tai alle
16 tuttavapaikkaa jättää voimaan aiemman koontiversion haun. Yli 128:n
mitoilla aiemmankaan version yhden kokonaisluvun bittijoukko ei sovellu.
Ei muutosta tuettuihin ajanhetkiin, kysyntään tai tuotekohtaiseen valintaan.
Varmistusasetus `EM_ORDERED_VERIFY=1` laskee lisäksi suorat kontrolleja
vastaavat hinnat, vastinpaikat, hyväksynnät ja etumerkit. Ei ajoituslukuihin.

- [Kaksi kierrosta kuudesta lähtötilasta](experiment_results/parallel_ordA_audit.json):
  välissä palautus tiedostosta. 13 650 668 yritystä, joista 10 812 363
  hyväksyttiin. Kaikki 13 yrityskenttää ja kierrostulokset samat.
- [Yksi](experiment_results/parallel_ordA_edges1.json) ja
  [kahdeksan](experiment_results/parallel_ordA_edges.json) työntekijää:
  11 uutta pientä taloutta × 20 kierrosta, välissä tallennus ja palautus.
  Samat 720 813 yritystä ja 709 805 hyväksyntää kummassakin, ei lasketa
  samoja päätöksiä kahdeksi riippumattomaksi otokseksi. Mukana myös
  osittainen viimeinen ikkuna, ei lisästandardointia, ei
  maksuvalmiuslisää, täydellinen alkuläpinäkyvyys sekä molempien
  ulottuvuuksien yläraja. Kokeita ei tarvitse käynnistää isolla aineistolla.
- [Viiden askeleen parit](experiment_results/parallel_ordA_pairs.json)
  R251–255 keskiarvo 4,641 → 2,831 s, V451–455 6,440 → 3,322 s,
  ei erillisen raportin eikä tallennuksen aikaa.

### Pidempi parivertailu 451–500

[Kolme viidenkymmenen kierroksen jaksoa](experiment_results/parallel_ord50.json).
Jokainen aloitettiin saman talouden tilasta 450. Järjestys vuorotteli,
välissä tehtiin tarkistuspalautus 475:n tallennuksesta. Mittarivektori,
historia, laskurit, skalaarit ja 71 tilataulukkoa tarkistettiin jokaisella
kierroksella. Yrityslokia ei otettu kellotuksen aikana. Luvut ovat
aritmeettisia keskiarvoja (s/kierros), eivät parhaan suorituksen aikoja.

| Koetalous | Combo askel | Ordered askel | Combo kaikki | Ordered kaikki | Nopeutus |
|---|---:|---:|---:|---:|---:|
| R | 4,532 | 2,943 | 4,935 | 3,354 | 1,47× |
| A | 4,284 | 2,986 | 4,697 | 3,396 | 1,38× |
| V | 6,675 | 3,707 | 7,084 | 4,131 | 1,71× |

Kaikissa 150 parissa Ordered oli nopeampi. Summa 835,82 → 544,07 s
(1,54×; ajan säästö 34,9 %). Kummassakin 152 123 640 yritystä,
121 947 630 hyväksyntää. Raportti vei keskimäärin 0,17–0,18 s ja
tarkistuspisteen osuus 0,23–0,24 s/kierros. Samalla vauhdilla 3 000
kierrosta veisi noin 2 h 48 min – 3 h 27 min. Tämä on jaksoihin
perustuva laskuesimerkki, ei kokonaisen pitkän ajon mittaus.
Uusi koontiversio `6a1591cbfd42a8ba6b2dd3c5dd58843726e697869c35059fb15d06d9641196a2`
on erillinen tutkimusversio. Todistusaineisto koskee näitä asetuksia
ja vertailua comboon, ei yleistä nopeussuhdetta GPU:hun tai Pythoniin.

### Työnjako ja yksityiset päivitykset

G24: kun kolme maailmaa eteni yhtä aikaa, siirrettiin V:n etumerkit
GPU:lle. Kaksi askelta kussakin, kuusi vuoroteltua paria, ei tiedostotyötä.
[Yksi työntekijä maailmaa kohti](experiment_results/parallel_g24mix1.json):
koko erän mediaani 15,28 → 13,57 s, parien nopeutuksen mediaani 1,12×,
6/6 voittoa. [Kaksi](experiment_results/parallel_g24mix2.json):
12,12 → 11,24 s, 1,10×, 5/6. Tämä auttaa samalla CPU-algoritmilla, ei
voita aiempaa kolmen rinnakkaisen suoraviivaisen CPU-haun 10,22 s
tulosta. Yhden talouden kierrosajaksi ei saa ilmoittaa erän kestoa
jaettuna talouksien ja askelten määrällä.

[G25](experiment_results/parallel_g25screen.json): neljän tuotteen
yhtäaikainen läpinäkyvyyspäivitys sekä oman kokemuksen muistiasettelun
muutos. W32:n 2,823 / 3,584 s verrattuna yhdistettyyn W16:n limitykseen
2,760 / 3,450 s. Hyöty ei erottunut molemmissa vaihtelusta, eivätkä
muutokset yksin auttaneet johdonmukaisesti. Ei mukaan Ordered-koosteeseen.

## Kun sama laskentapolku ei ole vaatimus

Tämän osan kokeet ovat erillisiä tutkimushaaroja. Yllä vertailu
yksittäisiin päätöksiin kertoo **ohjelmiston oikeellisuudesta**, ei
siitä, mitä muita uskottavia käytösmalleja voisi olla. Myös eri
tapahtumajärjestys voi olla hyvä kuvaus vaihtokaupasta.

1. Tekniset erot eristetään samoilla säännöillä: esimerkiksi saman
   oppimissäännön CPU- ja GPU-versioiden tulee läpäistä vertailu.
   Havaintoviiveen nollaversio tarkistetaan ennen varsinaista koetta.
2. Sitovia ovat toteutushetken määrät, molempien omat rajat, ajan ja
   varastojen riittävyys sekä jo tehdyt kaupat. Koko kulutusta ei aloiteta
   yhdessä aallossa. Vain omat ja suoriin tuttavuuksiin liittyvät havainnot
   ovat käytettävissä. Ennakkolista ei varaa tavaraa eikä kartuta kokemusta.
3. Ennakko-odotus ei ole tietty rahan muoto, korkea tai matala Gini
   tai tietty huippukierros. Verrataan tasoja, jakaumia, ajoitusvaihtelua,
   laskuja ja toipumisia, tuotannon keskittymistä, välitystä ja
   maksukäyttöä useilla siemenillä. Muutosta verrataan toisaalta
   lähtömallin satunnaisvaihteluun, toisaalta samanmerkkisen siirtymän
   toistumiseen pareissa. Pelkkä samankaltainen keskiarvo ei riitä.
4. Sama käyttäytyminen ei riitä nopeuspäätökseen: mitataan myös
   todellinen aika kaikkine työvaiheineen. Ilmiökokeen otanta-auditoinnin
   tai yksittäisen GPU-ytimen aikaa ei verrata täyteen tuotantokierrokseen.

### G26–27: voiko jokaisella olla oma GPU-laskija?

Ei 10 000 fyysistä GPU:ta vaan samalla RTX 4090 Laptopilla yksi looginen
128 säikeen CUDA-lohko omistajaa kohti. GPU päivittää omistajan yksityiset
tuotekohtaiset estimaatit, hinnat, roolit, varastorajat, pilaantumisen,
kokemuksen ja läpinäkyvyyden. Sen ei tarvitse lukea muiden yksityistä
kirjanpitoa. Kahdenväliset sitoumukset käsittelee Rust. Testi ei siis
ole 10 000 itsenäisen GPU-kauppiaan asynkroninen markkina.

- [Omistajatoisto](experiment_results/parallel_ownFull.json), kuusi
  10 000 / 100 / 100 -tilaa. Kun jokaisen **todelliset vuoron lopun**
  syötteet annetaan valmiina, kaikki päivitykset residentteinä 24,3–25,4 ms.
  Tätä ei voi suoraan sijoittaa kierroksen alkuun. Myöhempi vuoro voi
  tarvita aiemman tulosta. Peräkkäisillä riippumattomilla sulkuryhmillä
  146–416 ms, täysi sivutettavan muistin edestakainen toisto 322–478 ms
  (noin 1,14 + 1,54 GB). Erillisiä kokeita, ei yhteen laskettavia aikoja.
- Keskimääräinen yhtä aikaa julkaistavien sulkujen määrä R51:ssä 14,73,
  R451:ssä 6,67 ja R2001:ssä 5,13. Kaikki luettavat ja kirjoitettavat
  tuttavat varaamalla kokonaisille vuoroille vastaavasti 3,06 / 1,54 /
  1,47. Tämä on kyseisen peräkkäisen ryhmittelyn tulos eikä yläraja
  toiselle algoritmille. Kauden alun kokemukseen lukittuminen muuttaisi
  vähintään yhtä läpinäkyvyysalkiota 9 916–9 964 omistajalla; 16 vuoron
  ryhmät 541–3 290 omistajalla. Muuttuvien alkioiden keskimääräinen
  itseisarvoero koko kierroksen viiveellä 0,0021–0,0031. Kyseessä on
  herkkyys samoilla lähtötiedoilla, ei ennuste seuraavista kaupoista.
- Kypsässä tilassa pienet diskontatut lukumäärät paljastivat eron:
  CuPyn käyttämä käännösreitti lisäsi `-ftz=true`, joka nollasi
  alilukuja. Hylättiin tuo reitti. [Suora NVRTC](scripts/parallel_lab/private_nvrtc.py)
  ja [uusintatesti](experiment_results/parallel_ownerFTZ.json), neljä
  pientä tapausta × 8 sekä R451 ja R2001, säilyttivät myös ne.
- [Oikeat GPU-päivitykset kauppojen välissä](experiment_results/parallel_g27live.json):
  6 tilaa × 2 kierrosta sisältäen uudelleenlatauksen, 13 650 668 yritystä,
  10 812 363 kauppaa. Samat valinnat ja hylkäykset, tila ja raportit kuin
  combolla. [Pienet vertailut](experiment_results/parallel_g27edges.json):
  9 toteutusta samoissa 6 tapauksessa × 8 kierrosta, katko neljännen
  jälkeen, kussakin menetelmässä samat 146 078 yritystä, 137 916 kauppaa.
  Tarkistettu myös hyvin pienen CUDA-tuloskapasiteetin varareitti.

[Neljä toistoa](experiment_results/parallel_g27screen.json), täydellinen
`step`, s, mediaanit samassa ajossa. Koneen kuorma vaihteli eri sarjoissa;
vertailukohta on **tämän** taulukon ensimmäinen rivi.

| Toteutus | R251 | V451 |
|---|---:|---:|
| W32 CPU | 4,367 | 6,718 |
| Vain kontaktipäivitykset CPU-ryhminä | 5,757 | 6,813 |
| Vain kontaktipäivitykset CUDA-ryhminä | 10,949 | 11,734 |
| Kaikki omat päivitykset CUDA-ryhminä | 12,824 | 14,890 |
| CPU etumerkki ja avaus samalla läpikäynnillä | 4,989 | 6,586 |
| CUDA etumerkki ja avaus yhdessä | 5,560 | 6,939 |
| Sekä CUDA-avaus että omat päivitykset | 10,250 | 14,468 |

Edes yhdistetty haku ei korvannut jatkuvaa pienryhmien siirtoa ja
odottelua. Ei valintaa käyttöön. Peruste suurempien itsenäisten
laskentatehtävien tutkimiselle on edelleen olemassa.

### G28–29: ennalta sovittu ilmiövertailu

Perusmalli `live`. `news`: muilta suoraan saatava standardoitumisen
signaali on tiedossa kierroksen alusta, oma oppiminen ajantasaista.
`dusk`: lisäksi toteutuneiden kontaktien koko päivitys kerran kierroksen
lopussa. Roolit, henkilökohtaiset hinnat ja saldot eivät odota iltaa.
`duskserial`, `dusk` ja `duskcuda` tekevät saman eri suorittimilla.
`list8` ja `list16`: kotitalous kartoittaa kaikki vaihtoehtonsa oman
vuoronsa ryhmän alussa, ei varaa saldoa. Oman tilan muutos, käytetyn
suoran tarjouksen vanheneminen tai poikkeava toteuma palauttaa elävän
uudelleenhaun. Uutta parempaa tarjousta listan ulkopuolelta ei välttämättä
huomata. Ei ryhmän yhteistä optimointia. `list1` on nollaviivekoe.

[Alkutarkistus](experiment_results/parallel_g28full.json), R251–254:
elintaso viimeisellä kierroksella 43,53 (live), 43,48 (news),
43,68 (kaikki iltaversiot), 43,47 (listat). Ilta-CPU:n ja -GPU:n tulos
sama. Tämä **ei** riitä sykleistä eikä nopeudesta päättämiseen.
Taseauditoinnissa määrä voi hieman ylittää pyöristämättömän tavoitteen:
R251:ssä 79 / 843 307, enintään 3,463 yksikköä. Yläraja tarkistetaan
ehdolla `q <= float32(tavoite - puskuri)` ja erikseen tarkistetaan
toteuma, fyysinen tase ja molempien kokema hyöty. Ei hintasäännön tai
saldon pyöristyksen muutosta.

**Vertailuperusteet ennen laajempaa valintaa.** Ensimmäinen seulonta
1 000 / 100 / 100, siemenet 2161, 2167, 2171 ja 2179, kierrokset 101–340,
lopputasona myös viimeiset 50; mittausväliä ei valita osuman perusteella.
Verrataan saman siemenen eroja sekä kaikkien eri siementen lähtömallien
keskinäisiä eroja. Tarkistetaan erityisesti myös heikoimman kymmenyksen
raja ja kiinteä kori, molemmat Ginit, erikoistuminen, kauppa,
välittäjien osuus ja maksuvarojen käyttö. Yhden ihmisen saman tuotteen
käyttö vähintään kahdelle saajalle vähintään kahden eri kulutustavaran
hankintaan saman vuoron aikana on yksi lisämittari. Se ei todista
varastohankinnan tarkoitusta eikä jakeluketjun pituutta. Laskut ja
toipumiset tarkastetaan myös 5, 10 ja 20 kierroksen tasoituksilla ja
10 kierroksen siirretyillä jaksoilla. Lyhyt sarja ei osoita
säännöllistä periodia. 100 tuttavaa 1 000:sta on eri markkina
kuin 100 tuttavaa 10 000:sta. Valinta vaatii myös suuremman kokeen.

[Koko sarja](experiment_results/parallel_g28line.json) ja
[parit](experiment_results/parallel_g28summary.json), 5 440 askelta.
Alla ensin kunkin ajon keskiarvo kierroksilta 101–340, sitten neljän
siemenen mediaani; lasku ja palautumiset lasketaan kuitenkin kustakin
aikasarjasta erikseen. Viimeiset kaksi käyttömittaria koskevat vain
tarkistuskierroksia. Vertailujen havaintoyksikkö on siemen, ei kauppa.

| Mittari | live | news | dusk | list8 |
|---|---:|---:|---:|---:|
| Elintaso, keskiarvo | 27,06 | 28,26 | 27,36 | 27,98 |
| Elintason P10 | 10,01 | 10,29 | 10,04 | 10,64 |
| Kiinteä kori, mediaani | 4,63 | 3,98 | 3,75 | 4,55 |
| Elintaso-Gini | 0,311 | 0,311 | 0,308 | 0,309 |
| Varastoarvo-Gini | 0,246 | 0,243 | 0,243 | 0,244 |
| Suurin elintason lasku huipusta, 10 kierroksen jaksot | 36,2 % | 38,1 % | 45,3 % | 34,2 % |
| Paikalliset lasku–palautumisparit, 10 % / 10 % | 3 | 2,5 | 3 | 2,5 |
| Oma päätuote fyysisestä tuotannosta | 78,4 % | 78,8 % | 78,5 % | 78,6 % |
| Kauppiasroolien osuus | 12,27 % | 12,16 % | 12,55 % | 11,94 % |
| Harvinaiset, exchange-media-arvio | 15,19 % | 15,09 % | 14,62 % | 15,15 % |
| Monta saajaa ja ostolajia / käytetyt henkilö-tuoteparit | 28,56 % | 29,87 % | 29,20 % | 29,91 % |
| Harvinaisten osuus tällaisista maksutapahtumista | 4,65 % | 4,99 % | 4,98 % | 4,40 % |

Kaikissa 16 sarjassa havaittiin vähintään kaksi paikallista elintason
laskua ja toipumista 10 kierroksen tasoituksella. Palautuminen tarkoittaa
nousua pohjalta, ei välttämättä paluuta ennätystasolle. Tasoituksen
pidentäminen 20 kierrokseen peitti yhdessä dusk-ajossa kaikki parit.
240 tarkistuskierrosta, 20 459 445 hyväksyttyä vaihtoa, ei havaittua
kummankaan osapuolen tappiota käytetyillä yksityisillä hinnoilla.
Suurin tasevirhe 3,06 % sallitusta pyöristysvarasta, ei 3,06 % tuotannosta.

Olennaisin vastaesimerkki pelkälle yleisen elintason testille on
`dusk`: kiinteän korin mediaani laski kaikissa neljässä parissa,
parierojen mediaani −0,793, vertailusiementen keskinäisen itseisarvoeron
mediaani 0,496. Kitka/tuotanto 25,39 → 26,64 %. `news` nosti
toistuvasti käytettyjen maksupositioiden osuutta kaikilla siemenillä
(pariero +1,42 prosenttiyksikköä, vertailuhajonta 0,35).
`list8` nosti kaikilla siemenillä tällaisten maksujen osuutta
(+1,67 prosenttiyksikköä) ja vei jokaisessa parissa enemmän aikaa
myös kauppaa kohti. Ajokertojen kestoon vaikuttaa myös konekuorma.
Monen mittarin ja neljän parin joukossa samanmerkkisiä muutoksia voi
syntyä sattumalta. Ei päätelmää syy-yhteydestä tai tasavertaisuudesta
eikä iltapäivityksen tai listan nostoa oletukseksi.

[1 000 agentin vertailun fyysinen tarkistus](experiment_results/parallel_g28physical.json):
samoina tarkistusaikoina kiinteän korin mediaanien keskiarvon mediaani
neljästä siemenestä live 4,55 ja dusk 3,63 (näiden päivien raportti
4,53 ja 3,63). Aiempi havainto ei katoa, vaikka lasketaan toteutuneet
tavaramäärät eikä sovelleta seuraavan kierroksen koripainoja.

### G29: itsenäiset asioijat ja yhteinen kauppakumppani

`desk1` on nollaviive: koko vuoro yhdellä yksityisellä tilalla, omaan
koriin ei kuulu yhtäkään rinnakkaista asiakasta. `deskserial8` alkaa
enintään kahdeksan asioijan samanaikaisesta paikallisesta tarjontakuvasta
mutta palvelee yhden kerrallaan. `desk8` antaa asioijien myös toimia yhtä
aikaa. `deskreadyK` saa poimia enintään K valmista asioijaa seuraavan
64 vuoron joukosta. Se ei saa ohittaa aikaisempaa avointa suoraa suhdetta
kummassakaan suunnassa, ei myöskään tälle vuorolle arvottua uutta
kontaktia. Välillinen järjestys voi muuttua. Ajoittaja saa lukea vain
tunnisteet ja yhteydet. Se ei priorisoi nopeinta, varakkainta,
arvokkainta ostosta eikä suosituinta tuotetta.

- Aktiiviset eivät ole toistensa vastapuolia. He voivat asioida samoilla
  kauppiailla. Jokainen etenee kulutusostoksista omaan tuotantoon ja
  varastohankintoihin toisista riippumatta. Ei yhteistä tarvetilaa.
- Asioija näkee aluksi vain omat yhteytensä. Saldot ja hinnan ehdot
  tarkistetaan ennen luovutusta, yhden vastapuolen lukolla. Vaihto
  vaikuttaa molempien saldoihin heti. Jos vastapuolen hyväksyntä tai
  tarjonta puuttuu, tiedot päivitetään, lukko vapautetaan ja etsitään
  uusi paras vaihtoehto. Uudesta mahdollisuudesta toisaalla ei välttämättä
  saada tietoa kesken asioinnin. Tämä on ero välittömästi päivittyvään
  *kaikkien* suorien tarjousten malliin. Kukaan ei jää odottamaan toista
  lukkoa ensimmäisen kanssa.
- Kuitit julkaistaan toteumajärjestyksessä. Samalla tarkistetaan
  vastapuolten saldojen, kontaktien ja aktiviteetin täsmääminen
  kirjanpitoon auditointikierroksilla. Havaintojen päivitys ei ole uusi
  tilaisuus muuttaa kaupan ehtoja. Koko ryhmän jälkeen suljetaan sen
  aktiivisten omat kaudet ennen kuin seuraava ryhmä saa lukea ne.
- [Palvelujärjestyskoe](scripts/parallel_lab/service_order.py): sama
  kotitalous, sama tarjontakuva, sama alkusaldo. Vaihdetaan koko
  ryhmän järjestys etuperin ja takaperin. Toinen toteuma heitetään pois.
  Pariton keskimmäinen ei ole aikainen eikä myöhäinen; yhden henkilön
  ryhmä ei saa muuttua. Varjokoe ei saa muuttaa julkaistua tilaa tai
  yksittäistäkään kirjattua yritystä. Tämä eristää ajoituksen välittömän
  vaikutuksen, ei pitkän aikavälin työvuorojen tai verkoston etua.

[Pienet taloudet](experiment_results/parallel_g29rows.json): 132 / 100 / 100,
2 siementä × 12 kierrosta. [Suuri talous](experiment_results/parallel_g29spot.json):
R251–254. Sarjallinen yhden asioijan tapaus vastasi W32-verrokkia
tilan, raporttien ja tarkistusotosten osalta. Ryhmien toteumat saavat
poiketa; ensimmäinen näkyvä poikkeama ei ole todistus teknisestä virheestä.
[Alustava leveysseula](experiment_results/parallel_g29Rprobe.json) ei
riitä valintaan (kaksi mitattua toistoa).

[Palvelujärjestys, ryhmä enintään 8](experiment_results/parallel_g29bias.json).
Huom.: kulutus tarkoittaa tässä henkilökohtaista tavoitekoria vähennettynä
jäljellä olevalla puutteella jaettuna peruskorilla. Ei varaston ostovoima
eikä tuotannon arvo. Arvostus on saadun tavaran yksityinen ostoraja, ei
voitto. Ero on saman henkilön aikainen miinus myöhäinen suoritus.

| Tila | Henkilöitä joilla järjestys vaihtui | Kauppoja lisää | Saadun arvon ero | Kulutus, ero | Kulutus parempi / huonompi |
|---|---:|---:|---:|---:|---:|
| R51 | 9 790 | 1,132 | +0,480 % | +0,000025 | 4 / 1 |
| R251 | 9 534 | 0,278 | +0,086 % | +0,000076 | 4 / 2 |
| R451 | 9 396 | 0,317 | +0,092 % | +0,000202 | 14 / 1 |
| R2001 | 9 112 | 0,516 | +0,149 % | +0,000005 | 8 / 1 |

Aikaisuus on pieni mutta johdonmukainen etu hankinnoissa. Pieni keskiarvo
ei tarkoita ettei yksilötason eroja olisi: R2001:ssä suurin kulutusero
0,88 peruskoria. Tilat samasta jatkumosta, ei neljää toisistaan
riippumatonta koetta.

[Vuorotellut kokonaisaskeleet](experiment_results/parallel_g30timer.json),
neljä lämmintä toistoa samasta tallenteesta kumpaankin suuntaan
kierrätetyssä järjestyksessä, **ei** latausta, auditointeja, erillistä
raporttijulkaisua eikä levykirjoitusta. Sekunnit ovat mediaaneja ja
nopeutukset samojen toistojen suhdelukujen mediaaneja.

| Toteutus | R251 s | V451 s | R / V nopeus vs live |
|---|---:|---:|---:|
| live (CPU W32) | 4,025 | 4,113 | 1 / 1 |
| news | 3,471 | 4,420 | 1,08 / 1,01 |
| dusk | 3,077 | 3,705 | 1,13 / 1,12 |
| list8 | 3,517 | 4,221 | 1,11 / 0,99 |
| desk16 | 2,655 | 2,856 | 1,49 / 1,46 |
| deskready16 | 2,359 | 2,539 | 1,72 / 1,66 |
| deskready32 | 2,329 | 2,737 | 1,75 / 1,60 |

deskready16:ssa todellinen keskikoko 15,60 / 13,97. Työntekijöitä
kahdeksan. Noin miljoonasta lukituksesta heti ensimmäisellä yrityksellä
epäonnistui 234 / 138; viive ei hallinnut aikaa. Vanhentuneita
tarjonta- tai maksuehtoja tarkistettiin 6 687 / 5 209. Laskija ei
saa olettaa, että hyvältä näyttävä tarjous toteutuu. R251:n 2,36
sekunnista asiointiin 0,84 s, julkaisuihin 0,58 s, omien kausien
päättämiseen 0,58 s. Loppu sisältää markkinavaiheita, aikataulutusta
ja mittaamatonta työtä. Näitä eri mediaaneja ei pidä tulkita yhdeksi
tarkaksi aikaseurannaksi.

### G30: kokonainen oma varastokori GPU:lla

[Keruu](scripts/parallel_lab/turns.rs) tuottaa vain vuoron ensimmäisen
varastokaupan *edeltävän* tilan. Ensimmäisen prototyypin keruu keskeytyi,
koska kaveriton asiakas ehti poistua ennen näytettä. Siirrettiin keruu
ennen poistumista: nollakaupat mukana. [CUDA](scripts/parallel_lab/inventory.cu)
valitsee yhden toimijan korin, laskee määrät, tarkistaa hylkäykset,
maksuerät ja välittömän uudelleenvalinnan. Yksi 128 säikeen lohko per
asiakas, ei yksi kokonainen näytönohjain. Tulosten ulkopuolinen Rust-loki
ei päädy laitteelle. Tuloskapasiteetin ylitys tai esittämiskelvoton
saldo keskeyttää vertailun; kumpaakaan ei saa tulkita talouspäätökseksi.

- [Pienet](experiment_results/parallel_g30edge.json): viisi taloutta ×
  8 kierrosta, 3 808 kokonaista varastovuoroa, 127 695 yritystä,
  120 937 hyväksyttyä, kaikki 13 kenttää ja saldot samat.
- [Kuusi suuresta lähtötilasta otettua näytettä](experiment_results/parallel_g30full.json):
  512 tasavälein valittua asiakasta per tarkistuskohta, 331 000 yritystä,
  262 763 hyväksyttyä, kaikki kentät ja 31 027 200 saldolukua samat.
  Tämä on 512 vuoron rinnakkainen toisto **eri** hetkiltä. Samaa myyjää
  koskeva saldo on kunkin vuoron aloitushetkeltä, eikä tällä toteutuksella
  voi sitovasti suorittaa kahta kauppaa samaan varastoon.

| 512 varastovuoroa, 7 toiston mediaani ms | R51 | R251 | R451 | R2001 | A451 | V451 |
|---|---:|---:|---:|---:|---:|---:|
| GPU:n tiedot valmiina | 343,9 | 94,7 | 130,3 | 101,0 | 149,8 | 98,6 |
| Myös sisään ja vastaus takaisin | 366,0 | 118,3 | 153,9 | 124,3 | 172,3 | 120,9 |

Syöte 207,3 MB ja vakioitu vastauspuskuri 33,6 MB. Ei syötteen koontia,
täydellisiä oppimiskuitteja eikä muita vaiheita. Ei suoraan verrattavissa
Rustin kokonaisaskeleen eikä yksittäisen rivin vaihtoehtojen aikaan.

### G30–31: suhdanteet, toimeentulo ja yksilön tilit

[4 080 askeleen sarjat](experiment_results/parallel_g30line.json),
[parit ja tarkistukset](experiment_results/parallel_g30summary.json).
Sama ennalta rajattu koe kuin G28:ssa. 1 000 kotitaloutta, 100 / 100,
siemenet 2161, 2167, 2171 ja 2179, kierrokset 101–340. Ensimmäinen
ryhmittely (desk16) katkaisee jonon ensimmäiseen suoraan riippuvuuteen.
Toinen (deskready32) voi ottaa jonosta myös myöhempiä riippumattomia
asioijia. Todelliset keskikoot 2,89 ja 3,77, eivät 16 ja 32.
Tässä ei ole vielä erillistä vuoroarvontaa. Live-verrokin samat siemenet
kuin G28:ssa eivät ole neljä uutta riippumatonta havaintoa.

| Mittari (ensin aikayhteenveto, sitten siementen mediaani) | live | desk16 | deskready32 |
|---|---:|---:|---:|
| Elintaso keskimäärin | 27,06 | 27,06 | 28,00 |
| Elintaso, viimeiset 50 | 32,10 | 31,87 | 29,22 |
| Elintason P10 | 10,01 | 10,11 | 10,08 |
| Kiinteä kori, mediaani | 4,63 | 4,23 | 4,31 |
| Toteutunut kiinteä kori otospäivinä, mediaani | 4,55 | 4,21 | 4,22 |
| Elintason Gini | 0,311 | 0,307 | 0,308 |
| Varastoarvojen Gini | 0,246 | 0,242 | 0,240 |
| Suurin elintason lasku huipusta, 10 kierroksen jaksot | 36,2 % | 30,3 % | 35,3 % |
| Lasku ja toipuminen, 10 % / 10 % | 3 | 3 | 2,5 |
| Oma päätuote, fyysinen osuus | 78,4 % | 78,3 % | 78,4 % |
| Johtavan valmistajan keskimääräinen osuus/resurssi | 19,2 % | 18,7 % | 18,6 % |
| Kauppiasroolien osuus | 12,27 % | 12,18 % | 12,20 % |
| Kitka / tuotanto arvoina | 25,39 % | 25,85 % | 25,90 % |
| Harvinaiset, exchange-media-arvio | 15,19 % | 15,13 % | 14,93 % |
| Usealle vastaanottajalle ja eri ostoksiin / maksupositiot | 28,56 % | 28,95 % | 28,63 % |
| Harvinaiset / tällaiset maksut | 4,65 % | 4,96 % | 4,86 % |
| Keskiaskel ilman auditointia koko polulla, ms | 255 | 225 | 212 |

Paikallisia laskuja ja toipumisia kymmenen kierroksen tasoituksella
3/3/3/3, 3/3/2/3 ja 2/2/3/4. Kahdenkymmenen kierroksen tasoituksella
jokaisessa jäi 1–2 paria. Nousu ja taloudellinen eriytyminen eivät
kadonneet. Kiinteän korin erot eivät ole yhdenmerkkisiä (kummassakin
2 ylös / 2 alas). Joustavassa jonossa monikäyttöisten maksupositioiden
osuus nousi kaikissa neljässä vertailussa, mutta parimuutoksen mediaani
0,20 prosenttiyksikköä jäi alle vertailusiementen tyypillisen 0,35:n.
Ei näyttöä siitä, että harvinaiset tuotteet erityisesti rahaistuisivat.
Viimeinen 50 kierroksen jakso antaa eri järjestyksen kuin koko jakso.

180 tarkistuskierrosta, 15 344 946 vaihtoa. Kaksi pyöristyksen
suuruusluokan negatiivista yksityistä marginaalia; huonoin suhteellinen
alitus 4,36e−9. Suurin poikkeama tuotekohtaisessa taseessa 6,77 %
sallitusta pyöristysvarasta. Ei kokonaisen virheettömän ajon takuuta.

**G31: erota työvaihe ja käyttäytymisero.** Vuoroarvonta tapahtuu
vasta kelpoisuusryhmän muodostuttua omalla satunnaisvirrallaan.
`close` jakaa toisistaan riippumattomat henkilökohtaiset
tuttavuus- ja läpinäkyvyyspäivitykset CPU-työntekijöille. `fifo`
kerää vastapuolen vielä lukemattomat myynti- ja ostokirjaukset
toteumajärjestyksessä tämän omaan jonoon. Saldoa, tuttuuden katoamista
tai kaupan sitovuutta ei viivästetä. `books` yhdistää nämä.
[22 pienessä vertailuhaarassa](experiment_results/parallel_g31small.json)
12 askeleen lopputila, raportointi ja jokaisen askelen yritysjälki
vastasivat kontrollia, kun käytettiin samaa sarjallista asioimisjärjestystä.
Samanaikaisessa kokeessa vain luotettavasti lasketut tulokset ja ilmiöt
ovat vertailun kohteena.

[R251–252, kuusi vertailuhaaraa](experiment_results/parallel_g31checks.json):
live, desk1 ja desk1books tekivät samat 1 690 649 vaihtoa; sama arvottu
palvelujärjestys deskwalk16 ja deskwalk16books antoi samat 1 697 132
vaihtoa. Samanaikainen deskdraw16books teki 1 696 092. Jälkimmäisellä
kaupat voivat vuorotella saman myyjän kohdalla kesken kummankin ostoskorin.

[G31, neljä lämmintä toistoa kummassakin tilassa](experiment_results/parallel_g31clock.json).
Yksi kokonainen askel, sekuntien mediaani. Vain tämän saman taulukon
sisäinen vertailu: koneen nopeustaso oli eri kuin G30:ssa.

| 10 000 / 100 / 100, CPU | R251 | V451 |
|---|---:|---:|
| live (saman tutkimuskoosteen W32) | 2,848 | 3,298 |
| deskready16 | 1,768 | 1,959 |
| + close | 1,592 | 1,781 |
| + fifo | 1,696 | 1,874 |
| + molemmat | 1,532 | 1,839 |
| + molemmat ja ryhmäarvonta | 1,512 | 1,804 |

Kaikki vaihtoehdot alittivat live-ajan 4/4 kummassakin lähtötilassa.
Arvonnan kanssa nopeuskertoimien mediaani 1,86 ja 1,84. V:ssä tulokset
eivät riitä osoittamaan molempien päivitysmuutosten olevan yhdessä
parempia kuin pelkkä close. Ero arvonnalla ja ilman sitä pieni suhteessa
vaihteluun. Seuraava nopeusvertailu suppeaa Ordered-koostetta vastaan,
myös kirjoitusaika mukana. Seuraavaksi ilmiökokeeseen valittu
`deskdraw16books` on ehdokas, ei uusi oletus.

### G31–32: voiko jokainen GPU-asioija päättää omasta välityskoristaan?

[Pienet rajat](experiment_results/parallel_g31cudaedge.json),
[laajat lähdöt](experiment_results/parallel_g31cuda.json),
[voittajan säilytys, rajat](experiment_results/parallel_g32keepedge.json)
ja [laajat](experiment_results/parallel_g32keep.json). Samat 458 695
tarkistettavaa yritystä kuin G30:ssä, myös nollaostajat. Jokaista
toteutustapaa verrattiin tuoreeseen Rust-jälkeen ja kaikkien osapuolten
loppusaldoihin. Ei eroja. Nämä ovat samoja päätöksiä monta kertaa, ei
uutta aineistoa ilmiöistä. G32:ssa myös virhepolku muutettiin siten,
ettei yhden säikeen virhe voi muuttaa yhteistä lopetusehtoa ennen
kuin kaikki muut ovat ohittaneet edellisen ehdon.

- `warp`: 32 säiettä etsii samalle ostettavalle tuotteelle uuden parhaan
  vastikkeen. Tasatilanteessa alkuperäinen valintajärjestys.
- `evidence`: päivitetään vain muuttuneen maksutavaran *omaa*
  myyntihavaintoa; luetaan rinnakkain, lasketaan yhteen samassa
  järjestyksessä. `both` yhdistää nämä.
- `keepwarp`: jos paras tarjous ei menettänyt kelpoisuuttaan, pidä
  se vertailussa. Uusi tarjonta, uudelleen maksukelpoiseksi tullut
  tuote, uusi hyväksyntä tai tavoite voivat silti avata paremman
  vaihtoehdon. Maksuomaisuuden katoaminen ei tee siitä pysyvästi kelvotonta.

| 512 eri hetkiltä otettua varastovuoroa, ms / erä | R51 | R251 | R451 | R2001 | A451 | V451 |
|---|---:|---:|---:|---:|---:|---:|
| G31 base, vain laite | 342,2 | 94,3 | 129,6 | 101,1 | 149,8 | 98,8 |
| G31 warp | 83,0 | 34,5 | 44,6 | 37,8 | 64,8 | 24,8 |
| G31 evidence | 312,9 | 86,0 | 115,1 | 92,7 | 132,8 | 92,8 |
| G31 both | 58,0 | 27,3 | 32,6 | 33,6 | 51,0 | 21,3 |
| G32 both | 58,1 | 29,2 | 37,6 | 36,0 | 51,1 | 24,5 |
| G32 keepwarp | 54,1 | 22,8 | 29,0 | 31,6 | 45,4 | 16,8 |
| G32 keepwarp ja siirto edestakaisin | 74,8 | 43,4 | 49,7 | 52,6 | 66,0 | 37,4 |

[Kuinka paljon ryhmän koosta riippuu?](experiment_results/parallel_g32width.json)
128 vuoron joukosta erikseen 16, 32 ja 64 vuoron osat, kaksi eri
suoritusjärjestystä. Keepwarp, pelkkä GPU-aika keskimäärin millisekuntia
asioijaa kohti: R251 0,453 / 0,299 / 0,204; V451 0,496 / 0,286 / 0,171.
Eräkoolla 16 jopa tämä yksi osavaihe ilman siirtoja on kalliimpi
henkeä kohti kuin CPU:n kokonaisen rinnakkaisaskeleen keskiarvo.
512 samanaikaisen asiakkaan korkea läpäisy ei ole realistinen oletus
tässä verkossa. Kokeen nopeudet eivät sisällä tiedon keräystä.

[G32 jaettu varasto](experiment_results/parallel_g32shared.json):
[koejärjestely](scripts/parallel_lab/shared_inventory.py). Yhteinen
lähtötila, satunnaisessa järjestyksessä poimitut keskenään ei-suorat
asioijat. Heillä voi olla samoja vastapuolia. Vain yhden vastapuolen
saldo lukitaan kerrallaan avausmäärien tarkistuksen ja sitovan
kirjauksen ajaksi. Ryhmän muut ostajat eivät saa kuittia tästä.
Tieto omasta vanhentuneesta tarjouksesta johtaa uuteen valintaan.
Lukon saannin aikaraja on tekninen virhe; sen ylittyessä **koko**
simuloitu koe hylätään. Jonossaan päättämättä jäänyt ei kirjaudu
markkinoilta syrjäytyneeksi.

1, 2, 48 ja 128 ostajaa tavoittelemassa samaa viimeistä erää:
jokaisessa tarkistuksessa yksi onnistui. Yhteen lukitusyritykseen
pakottaminen aiheutti odotetun keskeytyksen testikoneella.
R51, R251, R2001 ja V451, 16, 64 ja 256 asioijaa, kolme versiota,
kaksi auditointia kussakin: 3 316 844 kirjausta, 2 095 348 onnistunutta
vaihtoa, 1 089 836 vanhentunutta tarjousta ja 2 934 lukon odotusta.
[CPU-tarkistus](scripts/parallel_lab/shared_inventory.py) toisti
kirjausjärjestyksessä kunkin vaihdon yksityiset ehdot, kompensaation,
määrät ja fyysiset saldot. Kaikki saldot täsmälleen samat.
Tässä vaiheessa ei vielä tarkistettu, olisiko ollut parempi vaihtoehto.

| 256 asioijaa samasta avauksesta | R51 | R251 | R2001 | V451 |
|---|---:|---:|---:|---:|
| base ms | 831,4 | 138,0 | 102,9 | 94,6 |
| both ms | 664,2 | 73,6 | 56,0 | 44,9 |
| keepwarp ms | 680,2 | 72,0 | 55,6 | 43,0 |
| keepwarp vanhentumisia, ensimmäinen tarkistus | 142 580 | 10 083 | 8 634 | 6 206 |

Mediaani viidestä käynnistyksestä, tieto jo laitteella, ilman
tarkistuskirjanpitoa. Kaikki tässä ryhmässä menevät suoraan
varasto-ostoksille ennen tuotantoa tai kulutusta. Yhteinen alku voi
siksi synnyttää epärealistisenkin ruuhkan. Hinnat ja kontaktit eivät
muutu kokeen sisällä. Nämä ovat lukitus- ja kuormitustestejä, eivät
suhdannesarjoja. Ero G30–31:n yksityisiin tilannekuviin ei mittaa
pelkästään lukituksen hintaa.

### G33: ratkaiseeko työjonon paikka, kuka menestyy?

[Koe](scripts/parallel_lab/positions.py), [neljä siementä](experiment_results/parallel_g33pos.json).
1 000 henkilöä, 100 tuotetta, 100 tuttavapaikkaa, 100 alkukierrosta ja
140 mittauskierrosta. Ryhmän aloitusjärjestyksen ensimmäinen puolikas
saa merkin +1, toinen –1; parittomassa ryhmässä keskimmäinen jää pois.
"Toistuvasti samalla puolella" = yli 75 % vertailtavista vuoroista
samalla puolella, vähintään 35 vertailuvuoroa. Mittari koskee ryhmän
sisäistä järjestystä, ei koko päivän ensimmäistä ja viimeistä asiakasta.
Työtehtävien järjestyksen satunnaistus tehdään ryhmän muodostamisen
jälkeen. Vain arvotussa sarjaversiossa myös asiointi tapahtuu varmasti
arvotussa järjestyksessä. Rinnakkain ensimmäinen kauppa voi tapahtua
vasta usean muun toimijan jälkeen.

| Aloitustapa | Samalla puolella, henkeä, vaihteluväli | Alku/loppupuoliskon korrelaatio | Ero kaupoissa | Elintaso ennen / nyt / 20 myöhemmin |
|---|---:|---:|---:|---:|
| Sarja, järjestetty ryhmä | 659–712 | 0,582 | +2,93 | +0,679 / +0,689 / +0,745 |
| Sarja, arvonta | 0–0 | –0,003 | +2,24 | +0,033 / +0,043 / +0,094 |
| Rinnakkain, ei arvontaa | 493–565 | 0,498 | +0,83 | +0,074 / +0,070 / +0,009 |
| Rinnakkain, arvonta | 0–0 | –0,004 | +0,10 | –0,007 / –0,012 / +0,040 |

Ero = ryhmän aikaisin aloittaneiden keskiarvo miinus myöhään
aloittaneiden, sarakkeittain neljän siemenen mediaani. Korrelaatio
koskee kotitalouden keskimääräistä aloituspuolta kahdessa 70 kierroksen
jaksossa. Ei summia elintasoerojen yli, ei 140 000 riippumatonta
havaintoa. Arvotussa rinnakkaisessa versiossa puolimerkin keskiarvon
keskimääräinen neliö 0,00849 (suuruusluokan vertailuluku riippumattomalle
arvonnalle 0,00844), ilman arvontaa 0,38492. Ilman arvontaa
rinnakkaisversion saman päivän elintasoeron merkki jakautui 2/2;
jo ennen vuoroa ero oli usein lähes sama. **Jonopaikan pysyvyys on
todellinen, pysyvä toimeentuloetu ei siten osoitettu.** 112
tarkistuskierrosta ja 9 272 959 hyväksyttyä vaihtoa, näissä ei yhtään
oman tarjousrajan alitusta. Tämän kokeen aineistotarkistus käytti vielä
tunnistejärjestyksen mukaista avausta, ei myöhempää kuittien aikajärjestystä.

[10 000 henkilöä](experiment_results/parallel_g33ten.json),
R251–290. Vähintään kymmenen luokiteltavaa vuoroa. Neljässä
yllä olevassa järjestyksessä vastaavat määrät olivat 7 148, 6, 2 921
ja 10; korrelaatiot 0,758, –0,0003, 0,527 ja 0,012. Satunnaistettu
rinnakkaisversio: 0,54 kauppaa enemmän aikaisin aloittaneilla ja
elintasoero +0,069 / +0,051 / +0,099. Vertailukelpoisia oli 99,7 %
ryhmänsisäisistä aloituksista. Ilman arvontaa 2,01 kauppaa enemmän,
elintasoero +0,040 / +0,013 / +0,093. 12 auditointia, 9 851 363
kauppaa, ei yhtään havaittua rajatappiota. Yksi lähtötila, lyhyempi
seuranta kuin pienellä populaatiolla. Arvonta korjaa pysyvää aloitusetua
**ryhmän sisällä**, ei koko päivän tunnistejärjestystä. Ei perustetta
muuttaa yksilöiden tuottoa tai siirtää tuloja jonojärjestyksen perusteella.

### Lisäkriteerit ennen isompaa koetta

[Tarkistuskirjanpito](scripts/parallel_lab/work_roles.py) ei koskaan
palauta tietoa yksilölle. Kierroksen alun osaamisella laskettu
tuotantoaika tuotetta kohti, suhteessa koko aikabudjettiin ja käytettyyn
tuotantoaikaan. Erikseen yli 50 % ja yli 90 % koko budjetista yhteen
tuotteeseen. Ei tuotevaihtoihin käytettyä aikaa. Hallitseva aikakohde voi
olla eri kuin aiemmissa fyysiseen kappalemäärään perustuvissa sarjoissa.

Ellei tuotteen päivän avaussaldo ja koko oman työn tulos riitä kattamaan
muille **nettona toimitettua** määrää, erotus on pitänyt hankkia
päivän sisällä. Vähennä yhä jokaiselle vastapuolelle enintään se määrä,
jonka olisi voinut saada samalta vastapuolelta, riippumatta siitä onko
saanto tapahtunut ajoissa. Vähennä pieni pyöristysvara. Vasta jäljelle
jäävä osa on varmasti joltain muulta saatua tavaraa, ei palautusta
samalle ostajalle. Ei eräoletusta (FIFO/LIFO). Rajaus sallii oman
tuotannon käytön selityksenä myös silloin, kun sitä ei olisi vielä tehty.

- `transfer`: molempien luovuttamat tuotteet, ei kuvitteellista
  maksusuuntaa. Suoraan kulutukseen ostettua ei voi myydä uudelleen.
- `payment`: erikseen vain toimijan omaa kulutuskoria tavoitellessa
  antama tuote. Hänen tuotantonsa on vielä tekemättä ja varasto-ostot
  aloittamatta. Jätä tulopuolelle vain hänen passiivisena ennen
  omaa vuoroaan saamansa vastikkeet. Anna silti koko aamun varasto
  mahdolliseksi rahoituslähteeksi kulutuksesta riippumatta.
- Kummassakin `cross` on edellä kuvattu alaraja; `relay` ennen
  saman kumppanin vähennystä. Tarkastellaan sekä tavaramäärää että
  tuotteittain yhtäläisesti painotettua osuutta ja ihmisten määrää.
  Kyseessä eivät ole arvo-osuudet. Nollatulos ei sulje pois pitkää
  jakeluketjua, aiempaa ostoerää eikä monen päivän maksukäyttöä.
  Positiivinen havainto ei mittaa aikomusta hankkia rahaa.

## G34–37: vanhentunut tarjous ja oikeellisuuden hinta

Rajaus on tärkeä: kasvava joukko ihmisiä kilpailee samasta varastosta.
Yhteisen alkutilan **varastokaupan** laskenta ei kata kulutusta, tuotantoa,
päätöshintojen oppimista, yhteyksien ylläpitoa eikä raportointia. Pienempi
aika ei myöskään tarkoita samaa yksittäisten kohtaamisten järjestystä.

- [G34, 256 yhtäaikaista asioijaa](experiment_results/parallel_g34crowd.json):
  epäonnistunut varaus vanhentuneeseen tarjoukseen kertoo vain nähtyjen
  kahden tuotteen muuttuneesta tilanteesta. Päivitä nämä portit molempiin
  suuntiin. Avaa uudelleen myös aiemmin mahdottomat tarjoukset, jos
  tuotteita tulee lisää. Tämä korvaa koko tarjoustaulukon uusimisen
  (`keepwarp` → `delta`), ei sulje kauppakumppaneita tai tuotteita pois.
- [Riippumaton uudelleenhaku](experiment_results/parallel_g34oracle.json):
  64 otettua koria kummallakin menetelmällä, 27 517 ja 27 552 ehdotusta.
  Myös viimeinen päätös lopettaa tarkistettiin koko vaihtoehtojoukosta.
  Ruuhkakokeen 16+16 korissa vielä 7 187 ja 7 327 ehdotusta. Kirjanpito
  uusittiin myös muille otosryhmien tapahtumille. Yhden erän kilpailussa
  128 yrittäjää sai yhteensä yhden kaupan, ei 128 toimitusta. Lukon
  uudelleenyritysten ylärajan ylitys hylkää koko kokeen.
- [G37, lohkon sisäiset kellot](experiment_results/parallel_g37profile.json):
  kuuden erillisen lähtötilan varastokoreissa parhaan vaihtoehdon korvaus
  käytti 51,8–65,6 % lohkojen yhteenlasketuista kellopykälöistä ja
  70,4–82,9 % pisimmän lohkon ajasta. Havaintojen osuus 9,7–19,4 %.
  Tämä on työtä ja synkronointia sisältävä laiteprofiili, ei seinäkellon
  prosenttiosuus koko taloudesta.

| Jaettu varasto, ms, mediaani | R51 | R251 | R2001 | V451 |
|---|---:|---:|---:|---:|
| Täysi päivitys vanhentuneesta tarjouksesta | 680,68 | 72,07 | 55,69 | 49,58 |
| Kahden hyödykkeen päivitys | 73,85 | 32,66 | 24,47 | 15,88 |

**Hylätty CPU-nopeutus:** suunnittele asiointi rinnakkain itsenäisessä
kopiossa, vahvista sitten etukäteen arvotussa järjestyksessä. Jos jo
julkaistu tapahtuma kirjoitti luettuun saldoon tai pyyhki alkuperäisen
vastavuoroisen yhteyden, laske vuoro uudestaan. Ei kuljeteta toisen
asiakkaan ostoslistaa päätöksentekijälle. Käytössä on sama paikallisen
avauksen tietoraja kuin sarjallisessa verrokissa `deskwalk16books`,
ei täydellisesti joka hetki uusittu markkinanäkymä.

[132 henkilön reunaehdot](experiment_results/parallel_g36small_ok.json),
[700 henkilön koe](experiment_results/parallel_g36medium.json) ja
[10 000 henkilön testi](experiment_results/parallel_g36large.json):
kussakin ennalta valitussa palvelujärjestyksessä sarjallisen ja
spekulatiivisen version tilat ja tarkastuspäivien päätökset täsmäsivät
myös koko päivän erikseen arvotulla järjestyksellä. Yhteensä 321
haara-päivää, 13 730 500 kuitin tarkistusta (samat tapaukset voivat
esiintyä useassa haarassa). Ei havaittua hyväksymisrajan alitusta.
Ensimmäisessä pienkokeessa tilat täsmäsivät, mutta tarkistusten saldovirhe
ryhmiteltiin eri tavoin. Uusi vertailu tarkistaa myös sarjallisen
kuittien aikajärjestyksessä. Ei muutosta simulaation tilaan.

R251: 6 892/10 000 ennakkokoria uusiksi. Kun koko päivän järjestys
arvottiin, 6 506/9 999 uusiksi. [Neljän toiston mittaus](experiment_results/parallel_g36clock.json)
R251 / V451: spekulointi noin 3,8 / 4,7 s ja alkuperäisen järjestyksen
`live` noin 3,1 / 3,6 s. Samanaikaiset kassapäätökset ilman
ennakkolaskentaa noin 1,6 / 1,8 s. Vain `step`, ei erillistä raportointia
tai tallennusta. Synkronoinnin poistaminen jakamalla sama raha kahdelle
käyttäjälle ei ole hyväksyttävä optimointi.

## G37 / G41: vuorottainen kokonaismittaus

[10 000, R](experiment_results/parallel_g37fields.json) sekä
[3 000 ja 10 000, A ja V](experiment_results/parallel_g41cpu.json).
Kolme eri historiaa ja sääntöjoukkoa, **eivät** kolme saman talouden
satunnaissiementä. Vertailu vain kunkin historian sisällä. Ensimmäinen
koe päättyi suunnitellun 50 R-kierroksen jälkeen seuraavan lähtötilan
tarkistukseen: koe edellytti suhteellista kulutusta. A ja V sallittiin
erillisessä kellotuksessa niille ominaisella pohjakorin kulutussäännöllä,
ei sovitettu R:n materiaalilaskentaa väärään sääntöön.

Kaksi erillistä prosessin sisäistä taloutta. Samasta syklin 450
tallennuksesta, lämmitettynä, ensin ajettavaa vaihdellen. Aito `step`,
eriarvoisuusmittarit, JSONL ja joka viides kierros pakkaamaton tallennus.
Lataus kierroksilla 475 ja 500, vertailu oman haaran alkuperäiseen tilaan
ja jatko uudelleen ladatusta. Tarkistukset, lataukset ja lämmitys eivät
sisälly aikoihin. 8 CPU-työntekijää, matala prosessiprioriteetti.

| Historia, koko | W32 sarjallinen, s | Samanaikaiset kassapäätökset, s | Suhde | Uuden haaran askel + raportti + tallennus/kierros |
|---|---:|---:|---:|---|
| R, 10 000 | 3,037 | 1,941 | 1,56 | 1,532 + 0,168 + 0,242 |
| A, 3 000 | 0,990 | 0,735 | 1,35 | 0,607 + 0,053 + 0,075 |
| A, 10 000 | 3,619 | 2,247 | 1,61 | 1,814 + 0,182 + 0,251 |
| V, 3 000 | 1,283 | 1,038 | 1,24 | 0,903 + 0,054 + 0,081 |
| V, 10 000 | 4,499 | 2,742 | 1,64 | 2,314 + 0,176 + 0,252 |

`deskdraw16books` voitti 50/50 päivää joka rivillä. Se sallii
kohtaamisjärjestyksen vaihtelun. **Ei ole GPU-ajo.** R:n keskimääräinen
elintaso 37,30 → 37,06, Gini 0,346 → 0,345, harvinaisten osuus
vaihdonvälineindeksistä 10,81 → 10,70 %. Vastaavasti A 19,95 → 19,97,
0,050 → 0,050, 16,90 → 16,81 % ja V 50,69 → 51,05, 0,524 → 0,527,
3,26 → 3,20 %. Harvinaisuus ei ole estimoinnin hyväksyntätavoite.
Lyhyt lähitulevaisuus säilyi paljon paremmin kuin eri talouksien
lähtötasot vastasivat toisiaan. Ei vielä näyttöä 3 000 kierroksen
poluista, aidosta rahakysynnästä tai tasanne- ja lamajaksojen kestosta.

## G41–: väestön koko ja itse valitut tuttavuudet

[Jatkokokeet: yksi tai useita GPU:ita, muisti, 20 000–1 000 000
henkilöä ja koko päivän mittaukset](GPU_POPULATION_SCALING.md).
Kokeen ostaja saa arvioida myös aikaisemmin palvelemiaan asiakkaita,
mutta vain oman toteutuneen hyötynsä perusteella. Valinta A → B
ei aiheuta vastasuuntaista osoitetta B → A. Tähän ei riitä pelkkä
tuotannon sallitun tuttavamäärän muuttaminen. Älä sekoita tätä
aiemman sarjallisen polun tai pakotettua vastavuoroisuutta käyttävän
vertailun tuloksiin.
