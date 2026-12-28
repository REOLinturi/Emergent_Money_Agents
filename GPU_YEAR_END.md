# Vuodenvaihteen G60-vertailu | 27.12.2026

[Tornin ohje ja postin kuittaukset](GPU_RELAY.md) |
[Havaintojen määritelmät](GPU_MONEY.md) |
[Ensimmäisen verrokin tulokset](GPU_MONEY_10K_RESULTS.md) |
[Ensimmäisen parin erillinen määrätarkistus](GPU_ROUTE_CHANGES.md) |
[Osakaupat ja käytön laajuus](GPU_TURN_BREADTH.md) |
[Väkiluvun ja rinnakkaisuuden mittaukset](GPU_GROUP_HEADROOM.md) |
[Miljoonan henkilön muistirajat](GPU_HISTORY_SCALING.md) |
[Viisi 10 000:n toistoa](#viisi-10-000n-toistoa)

## Kysymys ennen lisäajojen valmistumista

Muuttuuko maksuna vastaanotetun ja eri suuntaan uudelleen luovutetun
tavaran tunnistettu osuus, kun väestöä kasvatetaan mutta kukin voi yhä
pitää enintään sataa aktiivista tuttavaa? Eroa ei oleteta positiiviseksi.
Sekä kymmenentuhannen ensimmäinen tulos että aiemmat lyhyet otokset
tunnettiin ennen tätä ohjelmaa. Tämä on ennalta kirjattu jatkovertailu,
ei riippumaton ensimmäisen hypoteesin keksimistesti tai julkinen ennakkorekisteröinti.

- Pidä simulaattori 37d3d617c8d542916051b7f9b189f216d7bc0022, G60 Both,
  100 tuotetta, 100 aktiivista suunnattua tuttavapaikkaa, 8 sivua, leveys
  512, -Money, tallennusväli 500 ja 3 000 kierrosta alusta. Ei
  päätösheuristiikan, läpinäkyvyyden, varaston, kaupparajojen tai ytimen
  muutoksia. Kaverisuhteen ei tarvitse olla vastavuoroinen.
- Kannettava mittaa 10k ja 20k sekä torni 20k, 50k ja 100k siemenillä
  2161–2165. Ensimmäisellä siemenellä myös torni 10k. Varaus ei ole
  lupaus, että kaikki työt valmistuvat. Turvarajojen takia työt voivat
  keskeytyä. Tavoitteena on 26 täyttä sarjaa, **ei** 26 riippumatonta
  saman asetuksen toistoa. Aiempi saman ehdon täysi tornimittaus korvaa
  samannimisen uuden kokeen, ei tule sen lisäksi. Alkuperäinen ilman
  havainnoijaa on erillinen talousvertailu eikä maksuhavainto.
- Vain loppuun ajettu, ehjä, yhteensopiva 1–3 000 sarja päävertailuun.
  Vaiheen 1–100 aikana tuttavat vasta karttuvat. Käytä 101–3 000
  (290 täyttä kymmenen kierroksen jaksoa). Jos sama mittaus jakautuu
  osiin, vaadi yhtenäinen havaintohistoria, täsmäävät laite-, ohjelma-
  ja tilatiivisteet. Älä liitä tuloksia vain siemenen perusteella.
  Raportoi erikseen keskeneräiset, keskeytyneet ja puuttuvat tulokset.
  Ensimmäisen 10k:n ennen ohjelmaa keskeytynyt pilotti on kuvattu
  alkuperäisessä raportissa.
- Päävertailu on **torni 100k miinus torni 20k** samalla siemenellä.
  Toissijaisesti torni 50k miinus 20k, torni 100k miinus 50k sekä
  kannettava 20k miinus 10k. Tarkistuspareissa vertaa tornia kannettavaan
  samalla väestöllä, samoilla päivillä ja samalla siemenellä. Vain yhden
  laitteen väestöeroa ei voi suoraan päätellä eri laitteiden eri kokoisista
  ajoista. Lisäkokeena 2161:llä molempien 10k → 20k -muutosten erotus.
  Sama siemen ei lukitse GPU:n ajoitusjärjestystä, eikä eri väestöillä
  ole samoja agenttihistorioita.
- Yksi pari antaa yhden erotuksen. Esitä kaikki siemenkohtaiset erot,
  niiden mediaani, vaihteluväli sekä positiivisten ja negatiivisten
  lukumäärät. Ei merkitsevyysväitteitä 2 900 kierroksen tai miljoonien
  kauppojen käsittelemisestä riippumattomina havaintoina. Älä päättele
  syytä tai tehoa pelkästä samanmerkkisyydestä. Epäonnistuminen voi
  valikoida tulosta, joten näytä onnistuneet parit suhteessa suunniteltuihin.

## Mittarit ja tulkinnan rajat

1. **Ensisijainen:** maksureitin alaraja / kaikkien luovutusten aika-arvo.
   Summat yli tuotteiden ja päivien, ei prosenttien keskiarvo. Laskenta käyttää
   kunkin jakson avauksen aikahintoja. Varastosta, omasta tuotannosta ja
   vaihtoehtoisista lähteistä selitettävissä oleva kierto sekä mahdolliset
   paluut hyvitetään ensin. Ei oletusta, että jokaisessa vaihtokaupassa olisi
   maksaja. Pitkään säästössä ollutta välinettä voi jäädä tunnistamatta.
2. **Tuoterooli:** g0–g24 sekä alkuperäisen ryhmän ulkopuolelta edellisen
   päivän toteutuneen kulutuksen alimpaan neljännekseen tulleet tuotteet
   erikseen. Näytä sekä osuus tunnistetusta maksureitistä että kontribuutio
   kaikista luovutuksista. Seuraa myös osuuksia maksukerroista, maksun
   yksityisestä arvosta, oman ryhmän luovutuksista ja jakelusta. Ryhmän
   vaihtuminen voi seurata talouden muutosta. Se ei ole etukäteisominaisuus.
   Tarkista nettokattavuus (siirtokitka lisäksi vähennetty), vastakkainen
   jakeluketjun alaraja ja yksityisin hinnoin laskettu maksureitti.
3. **Vakaus:** varhaisen kypsän vaiheen 101–500 ja myöhäisen 2 501–3 000
   erot, eniten käytettyjen tuotteiden osuudet, keskittyminen ja vaihtuvuus.
   Tarkastele elintasoa keskiarvolla, mediaanilla ja kiinteällä korilla.
   Elintaso- ja varastoarvojen Ginit eivät ole rahatulon Ginejä.
   Tuotannon pääerikoistuminen on määristä, ei työajasta. TCE ja
   pilaantuminen ovat eri tappioita. Suhdannelasku on mediaanielintason
   10 kierroksen keskiarvon pudotus vähintään 20 % paikallishuipusta
   ja palautuminen vähintään 25 % pohjasta; tarkista herkkyys 5, 10 ja 20
   kierroksen ikkunoille ja eri alkukohdille. Lukumäärä ei todista periodisuutta.
4. **Suorituskyky:** kirjaa erikseen päiväkello ilman tallennuskuluja sekä
   tallennukset sisältävät päivät. Älä tulkitse niitä koneen kokonaiskäyttöajaksi.
   Älä sekoita aiempaa mittaroimatonta torniajoa samaan nopeusvertailuun.
5. Jos aineisto poikkeaa ehdoista, merkitse vertailukelvottomaksi. Uutta
   siementä tai lyhennettyä ikkunaa ei saa valita tuloksen näkemisen jälkeen
   alkuperäisen korvaajaksi. Mahdolliset poikkeamat kirjataan erillisinä.

Kaikki luvut ovat simulaation sisäisiä. Mittaus ei muuta agentin tietoja
eikä ratkaise, mikä kauppiaan tarkoitus oli.

## Lisähavainnot alkuperäisen tornituloksen saavuttua 27.12.

Nämä ovat kuvailevia lisämittareita, eivät muutoksia päätulosmittariin.
Pidä erillään seuraavat kolme kysymystä:

1. **Kenet valittiin?** Täydellä listalla omistaja vaihtaa yhden paikan
   kierroksessa. Ulkopuolinen asiakas, joka aloitti kaupan omalta listaltaan,
   voi ylittää heikoimman paikan omistajalle antaman hyödyn. Muussa tapauksessa
   valitaan uusi satunnainen tuttava. Omistaja ei näe muiden listoja tai
   kokemuksia. Sama saapunut asiakas kirjataan vain kerran kierroksessa;
   saman asiakkaan arvoon kootaan saman kierroksen kauppojen oma hyöty.
   Vastavuoroisuus ei ole ehto eikä automaattinen seuraus valinnasta.
2. **Keitä listalla on?** Jakson viimeisen kierroksen päätteeksi
   yksisuuntaisten osoitteiden osuus kaikista suunnatuista osoitteista,
   tunnetuimman prosentin osuus saapuvista osoitteista ja suurin saapuvien
   osoitteiden määrä. Sama agentti voi olla useamman kuin sadan listalla.
   Puuttuva kuva ei tarkoita nollaa eikä sitä korvata viereisellä ajankohdalla.
3. **Kenen kanssa käytiin kauppaa?** Yksisuuntaiset toteutuneet kaupat
   suhteessa jakson kaikkiin toteutuneisiin kauppoihin ennen osoitekirjan
   päivän lopun muutosta. Yhteyksien ja kauppojen osuudet eivät ole sama luku.

Ensimmäinen torniajo (100 000, 2161): 3 000. kierroksen 10 000 000 osoitteesta
941 126 yksisuuntaista, 4 529 437 vastavuoroista paria. Tunnetuimman prosentin
osuus 2,02 %, tunnetuimman henkilön saapuvat osoitteet 372. Kierrosten
101–3 000 kaupoista 6,82 % yksisuuntaista yhteyttä pitkin, tuttavavalinnoista
39,85 % saapuneista asiakkaista. Tämän vanhan ajon rahareittejä ei mitattu.
Muilla koneilla tai toisilla satunnaissiemenillä syntyneistä eroista ei voi
eristää pelkkää populaation vaikutusta. [Toistomittareiden nimittäjät](GPU_TURN_BREADTH.md)
ovat puolestaan eri asia kuin uusia tuttavia koskevat tiedot.

## Tee vertailu postista

Käytä puhdasta, tarkistettua erilliskopiota, ei käynnissä olevan simulaation
hakemistoa. Päivitä vain postikopio kuten [torniohjeessa](GPU_RELAY.md).
Python 3.11:n vakiokirjasto riittää. Käynnistä lukijan juuresta:

~~~powershell
$box = (Resolve-Path ..\EM-posti).Path
$stamp = git -C $box rev-parse --short HEAD
python -m scripts.gpu_pairs --box $box --out "tmp/vertailu-$stamp.json" --html "tmp/vertailu-$stamp.html"
~~~

Valitse ainutkertainen nimi, jos lukija tai työpuu on muuttunut. Vanhaa
raporttia ei korvata. Ei verkkokutsuja eikä asennuksia. HTML:n ensimmäinen
taulu on kyseisen postiversion tilanne, ei elävä prosessiseuranta. Vertailu
laskee vain mittaukset oikeasta 100/100-kokoonpanosta ja rahahavainnoijan
versiosta. Sen lisäksi tarkista paikallinen koekohtainen aineisto
GPU_MONEY.md-ohjeen mukaan ennen tuloksen lähettämistä. Postista ei voi
varmistaa paikallisten tiedostojen eheyttä eikä todentaa koneen käyttäjää.

JSON: measurements sisältää täydet ajot. existing_tower kuvaa myös
alkuperäisen ilman jatkuvaa rahamittausta tehdyn ajon taloutta aineiston
saavuttua. jobs näyttää valitun aineiston ja esteet. contrasts sisältää
siemenittäin erot, niiden mediaanin sekä suunnitellut ja toteutuneet parit.
Osuudet ovat JSON:ssa suhdelukuja, HTML:n pp on prosenttiyksikkö.
Puuttuva nimittäjä merkitään null, ei nollaksi.

## Lisäkysymys: voiko ensimmäisen torniajon indeksiä käyttää maksamisen sijasta?

Ei sellaisenaan. Vanha g0–g24-kiertoindeksi on osuus kaikkien tuotteiden
pisteistä. Pisteisiin vaikuttavat sekä kitka, varastot ja vaihdon volyymi
suhteessa tarpeeseen että käytön laajuus ja ostojen ja myyntien tasapaino
([laskenta](scripts/parallel_lab/readout.py)). Se ei seuraa, luovuttiko joku
tuotetta kulutusoston vastikkeena tai käyttikö saatua vastiketta myöhemmin
toisella kumppanilla. Aiemman 100 000:n ajon 23 vahvistetussa laskussa
kiertoindeksi nousi 12 kertaa. Elintason Gini nousi 22 kertaa. Nämä voidaan
mitata; alla kuvattuja maksukertoja ei voida palauttaa niistä.

Vertaile uuden raportin kohdassa 04 saman laskun huippua ja pohjaa sekä
pohjaa ja ensimmäistä vähintään 25 % palautumista. Jokaista päivämäärää
vastaa siihen päättyvä kymmenen kierroksen jakso. Jätä keskeneräiset laskut
ja keskeytyneet ajot pois. Puuttuva muutos tai tasatulos ei kuulu
samansuuntaisuuden nimittäjään. Määrävertailussa laske kerrat ja eri
maksuyhteydet erikseen tuhatta agenttia ja kierrosta kohti. Ryhmän osuus
maksukerroista voi laskea myös toisten tuotteiden käytön kasvaessa.

Ensimmäinen tarkistus neljällä valmiilla mittaroidulla kannettavan ajolla
([posti bd43f4f](https://github.com/REOLinturi/Emergent_Money_Agents/tree/bd43f4f)).
Muutos on pohja miinus huippu, raportissa jaksonmuutosten mediaani.
Taulukon maksu on suoraan kulutukseen ostetun tuotteen vastike.

| Väestö, siemen | Laskut | g0–g24 osuus maksukerroista, muutos | g0–g24 kerrat / 1 000, muutos | g0–g24 yhteydet / 1 000, muutos | Indeksin ja maksuosuuden sama suunta |
|---|---:|---:|---:|---:|---:|
| 10 000, 2161 | 23 | −4,46 pp | −171,00 | −171,55 | 10/23 |
| 10 000, 2162 | 23 | −3,77 pp | −162,84 | −165,84 | 14/23 |
| 10 000, 2163 | 22 | −4,30 pp | −164,68 | −160,78 | 7/22 |
| 20 000, 2161 | 22 | −4,52 pp | −171,64 | −163,44 | 11/22 |

Ryhmän maksuosuus pieneni 86/90 laskussa ja nousi 81/90 palautumisessa.
Myös g0–g24-maksukertojen määrä pieneni 85 laskussa, muiden tuotteiden määrä
vain 45:ssä. Samasta maksajasta, vastaanottajasta ja maksutuotteesta vain
yksi kerta päivässä laskien g0–g24-yhteyksien määrä pieneni 85 laskussa.
Maksajan arvostuksella mitattu maksuosuus pieneni vain 50:ssä.
Tunnistetun maksureitin aika-arvosta tämän ryhmän erittäin pieni osuus
puolestaan kasvoi 77:ssä (mediaanimuutokset noin +0,003–0,004 pp).
Indeksi ja ryhmän osuus maksukerroista liikkuivat samaan suuntaan vain
42/90 kertaa. Luku kertoo suuntien vastaavuudesta näissä tapahtumissa,
ei mittareiden yleisestä korrelaatiosta tai riippumattomista toistoista.

**Jatkotarkistus, ei koeohjelman päätulos.** Tarkista seuraavissa valmiissa
10 000:n ajoissa (2164, 2165) samoilla rajoilla, vähenevätkö laskujen
mediaanilla sekä osuus että kerrat ja eri yhteydet. Käännä vertailu myös
pohjasta palautumiseen. Älä korvaa keskeytynyttä mittausta uudella
siemenellä äläkä käsittele eri väestöä samana kokeena. JSON:n cycle_check
sisältää kummankin vaiheen havaintomäärän, suunnat, mediaanin ja vertailun
indeksiin. Siinä osuudet ovat suhteita, määrät per 1 000 ja kierros.

## Viisi 10 000:n toistoa

[Postin versio 8324d40](https://github.com/REOLinturi/Emergent_Money_Agents/tree/8324d40).
Kannettavan viisi 10k-ajoa valmistuivat. Yhteensä 15 000 kierrosta,
11 980 601 222 toteutunutta vaihtoa, 30 tilatallennetta ja 1 500
kymmenen kierroksen mittausjaksoa. Koko sarjan päiväkello tallennuksineen
10 183 s, ajojen vaihteluväli 0,672–0,691 s/kierros. Ei asennus-,
käynnistys- eikä erillisen verkkotarkistuksen aikaa. Tarkistuksissa ei
ollut eroa tarkastettujen tilatallenteiden varastoissa eikä yksikään
jakson alun pienikulutuksisten luettelo muuttunut tasetarkistuksessa.
Yhden vuoron pisin havaittu yrityssarja oli 7 195.

**Kierrokset 101–3 000.** Reitti = vastikkeena saatu ja eri henkilölle
eri hyödykettä vastaan edelleen annettu vähimmäismäärä, arvostettuna
kunkin jakson alun aikahinnoin. Kattavuuden nimittäjä on kaikki luovutukset,
kahden viimeisen sarakkeen nimittäjä on vain tunnistettu maksureitti.
Uusi ryhmä on vaihtuva joukko g25–g99-tuotteita, joita edellisenä päivänä
kulutettiin vähiten (kaikkien tuotteiden alin neljännes).

| Siemen | Keskielintaso | Elintason Gini | Laskut | Kattavuus | g0–g24 maksukerroista | g0–g24 reitistä | Uusi ryhmä reitistä |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2161 | 32,38 | 0,3265 | 23 | 4,987 % | 13,82 % | 0,00645 % | 74,78 % |
| 2162 | 33,94 | 0,3315 | 23 | 5,073 % | 13,91 % | 0,00614 % | 78,01 % |
| 2163 | 33,01 | 0,3256 | 22 | 5,078 % | 13,91 % | 0,00656 % | 78,43 % |
| 2164 | 33,77 | 0,3304 | 22 | 4,967 % | 13,91 % | 0,00666 % | 76,74 % |
| 2165 | 32,84 | 0,3258 | 18 | 5,030 % | 14,20 % | 0,00633 % | 75,21 % |

Kaikissa viidessä koko jakson suurin maksureittituote oli **g99**,
osuus 11,06–13,51 %. Tämä ei ole pysyvä yksinomainen raha. Uuden ryhmän
fyysinen kulutusosuus oli vain 2,64–2,99 %, mutta reitin jaksokohtainen
ykkönen oli siinä 264–274 kertaa 290:stä. Pieni kulutus ei ole
alkuominaisuus: tuotteen käyttötarkoitus, kulutustottumukset ja paikalliset
hinnat voivat muuttua yhdessä. Alaraja suosii nopeasti todennettavaa
kiertoa; pitkään säilytetyn varannon käyttö voi jäädä tunnistamatta.
Maksureitin nettokattavuuden mediaani oli 2,97 % ja tunnistetun jakelun
bruttokattavuuden mediaani 0,190 %. Niiden suhde ei mittaa koko talouden
rahan ja jakelun suhdetta.

**Erillinen tarkistus 2164–2165.** Edellä ennen valmistumista kuvattu
suunta toistui. Muutosten mediaanit huipusta pohjaan olivat −5,08 ja
−4,65 prosenttiyksikköä g0–g24:n maksuosuudessa, −159 ja −174 maksua sekä
−166 ja −168 eri maksuyhteyttä tuhatta agenttia ja kierrosta kohti. Pohjasta
palautuessa vastaavasti +3,67 ja +3,04 pp, +125 ja +131 maksua, +128 ja
+126 yhteyttä. Suunta ei ole jokaisessa laskussa sama: osuus pieneni
22/22 ja 16/18 laskussa. Indeksi oli samansuuntainen vain 7/22 ja 7/18.

Vain 10k-ajoissa 108 vahvistetun laskun aikana kaikkien kauppojen
määrä väheni 108 kertaa, Gini nousi 103, kiinteän korin mediaani laski
98 ja g0–g24:n osuus maksukerroista laski 104 kertaa. Pohjasta
palautumiseen vastaavat päinvastaiset suunnat 108, 101, 99 ja 95 kertaa.
Vanha kiertoindeksi ja maksuosuus liikkuivat laskuissa samansuuntaisesti
45/108 kertaa. Tämän ryhmän osuus tunnistetusta maksureitistä **kasvoi**
91 laskussa, mutta vain noin 0,004 prosenttiyksikköä (siemenkohtaisten
mediaanien mediaani). Havaintoa maksukertojen osuuden pienenemisestä ei
pidä laajentaa koskemaan kaikkia rahan ominaisuuksia. Laskujen määrä
vaihtelee myös ikkunasta riippuen: viiden kierroksen jaksoilla ja eri
alkukohdilla 25–29, kymmenellä 16–24 ja kahdellakymmenellä 7–16 per ajo.

**Väestö ei ole sama kuin työnjako.** Kannettavan yhden 20k/10k-parin
kattavuusero +0,028 pp ja keskielintason ero −0,19 ovat molemmat pienempiä
kuin viiden 10k-toiston vaihteluvälien leveydet 0,111 pp ja 1,55. Tämä ei
todista vaikutuksen puuttumista. Tuotteen suurimman valmistajan osuus
tuotannosta, keskiarvo yli tuotteiden, sen sijaan putosi 3,35 %:sta
1,89 %:iin. Ero −1,46 pp ylitti selvästi 10k-vaihteluvälin leveyden
0,093 pp. Aiemmassa eri koneen 100k-ajossa osuus oli 0,54 %. Toimijan
päätuotteen osuus omasta fyysisestä tuotannosta oli silti kaikissa
lähellä 80 %:a, ei työajasta mitattuna. Paikallinen erikoistuminen
voi pysyä korkeana, vaikka koko talouden tuotanto jakautuu useammalle.
20k-siemenet 2162 ja 2163 katkesivat yritysrajaan. Ei korvaavia uusintoja.
Tornin 100k:n ja 20k:n maksureittivertailu on yhä avoin.

Saat vertailun tämän tiedoston yllä olevalla komennolla. JSON-kenttä
`repetitions` näyttää yhden koneen ja väestön valmiiden toistojen
mediaanin ja rajat mittarikohtaisesti. Yksi siemen saa yhden äänen.
Parittaiset erot käyttävät edelleen vain kumpaankin soluun valmistuneita
siemeniä. Näitä kahta laskutapaa ei saa sekoittaa.

## Ryhmän sisäinen kierto ja varastosta maksaminen

Miten paljon vähän kulutetun tavaran vähäisestä maksukierrosta johtuu
sen pienestä volyymista? Taulukon ensimmäinen prosentti on osuus kaikesta
luovutetusta aika-arvosta. Sen jälkeen jaetaan kunkin ryhmän **omalla**
luovutusarvolla. Viimeinen sarake on eri lasku: siitä alla. Jokainen
luku on viiden 10k-ajon mittarikohtainen mediaani, joten eri mediaanien
ei pidä odottaa summautuvan sataan. Kunkin ajon sisällä ryhmäjako on
kattava, kun g0:aa ei lasketa toista kertaa.

| Tuotteet | Luovutuksista | Muualta saatu | Eri suuntaan | Maksureitti | Jakelu | Päivän alkuvarastosta |
|---|---:|---:|---:|---:|---:|---:|
| g0 erikseen | 0,000486 % | 30,02 % | 8,65 % | 0,0195 % | 1,238 % | 91,71 % |
| g0–g24 | 1,77 % | 13,47 % | 6,60 % | 0,0184 % | 1,049 % | 84,68 % |
| Uusi pienikulutuksinen ryhmä | 43,13 % | 59,84 % | 19,70 % | 9,0113 % | 0,036 % | 23,56 % |
| Loput g25–g99 | 55,08 % | 32,93 % | 11,85 % | 2,0981 % | 0,278 % | 52,30 % |

Tulkinta portaittain: kymmenen päivän alun varastolla ja omalla tuotannolla
ei voi selittää kaikkia luovutuksia (muualta saatu). Kun vielä hyvitetään
mahdolliset paluut samalle ihmiselle tai samaa vastiketta vastaan, jää
sarake *eri suuntaan*. Siitä on tunnistettavissa kaksi erilaista
aloitejärjestystä: saadaan toisen aloitteesta ja annetaan oman ostoksen
vastikkeena, tai hankitaan oman aloitteen perusteella ja toimitetaan
toisen ostokseen. Nämä ovat eri alarajoja. Jäljelle jäävää osaa ei voi
jakaa maksamiseen ja jakeluun. Ryhmän suhteellinen pienuus ei siis yksin
selitä sitä, miksi varmistettua maksureittiä havaitaan vähän.

**Päivän alkuvarastosta** on alaraja siitä, kuinka suuri osa välittömien
kulutusostojen vastikkeiden omasta arvosta edellytti avaavaa saldoa.
Vähennetään kaikki ennen omaa ostosvuoroa saapuneet erät ja pyöristysvara.
Henkilön oma tuotanto tulee vasta tämän ostosvaiheen jälkeen. Käytetään
maksajan yksityistä myyntirajaa, ei kymmenen päivän avauksen aikahintaa.
Tämä ei kerro, oliko varasto alun perin itse tehty, saatu vaihdossa,
tarkoitettu puskuriksi vai sattumalta jäänyt käyttämättä. Alkuvarastoa
käyttävä maksu voi olla tunnistamaton myös siksi, että mittaus hyvittää
koko kymmenen päivän alkuvaraston. Päivän ja kymmenen päivän avaavat
varastot eivät ole sama suure. Niitä ei voi vähentää toisistaan.

Siksi vertailu ei ratkaise, syntyikö pitkäaikainen arvonsäilyttäjä.
Seuraava mittaus tarvitsee hankinnan alkuperää ja ikää koskevan tiedon
useamman jakson yli. Älä oleta, että jokainen aiempi hankinta oli tarkoitettu
maksamiseen. Mittaa ensin, kuinka suuri osa on selitettävissä omalla
tuotannolla ja suorilla palautuksilla myös pidemmässä seurannassa.

## Selittääkö hidas varaston kierto pienen osuuden?

Osittain mahdollinen mittausrajoite, mutta ei riitä selittämään pois
g0–g24-ryhmän pientä osuutta toteutuneiden maksujen aika-arvosta.
Tässä jälkitarkistuksessa kaupat, roolit ja arvostus pidetään samoina.
Myös omaan varastoon ostettaessa luovutettu vastike lasketaan mukaan.
Kaikkia tällaisia luovutuksia ei pidä nimittää rahaksi.

Kannettava, kierrokset 101–3 000. Viiden 10k-siemenen 2161–2165
mittarikohtaiset mediaanit. Viimeinen rivi on yksi erillinen 20k-ajo
(2161). Luokka "uusi" tarkoittaa g25–g99-tuotteita, jotka edeltävänä
päivänä kuuluivat 25 vähiten kulutetun joukkoon. Luokitus on lukittu
kymmeneksi kierrokseksi ennen jaksoa; se ei tarkoita ensi kertaa
mukaan tulleita tuotteita.

| Tuotteet | Varasto / luovutukset, kierrosta | Varasto / kulutus, kierrosta | Osuus kulutusmaksuista, brutto | Kaikki vastikkeet, netto | Tunnistetut maksureitit, brutto | Väljä yläraja, brutto |
|---|---:|---:|---:|---:|---:|---:|
| g0 erikseen | 6,25 | 15,45 | 0,00180 % | 0,000148 % | 0,00000190 % | 0,00245 % |
| g0–g24 | 6,21 | 10,28 | 3,20 % | 0,361 % | 0,00645 % | 6,80 % |
| Uusi | 3,47 | 59,24 | 41,64 % | 59,71 % | 76,74 % | 97,05 % |
| Loput g25–g99 | 5,01 | 13,17 | 55,16 % | 39,93 % | 23,25 % | 87,73 % |
| 20k, g0–g24 | 6,20 | 10,44 | 3,13 % | 0,358 % | 0,00582 % | 6,77 % |

Kahden ensimmäisen sarakkeen osoittaja on kierrosten avaavien varastojen
summa, nimittäjä bruttoluovutusten tai kirjatun kulutuksen summa. Käytetään
aina samaa tuotekohtaista jakson avaavaa aikahintaa saman jakson molemmille
puolille. Ensimmäinen saldo on kierroksen 100 lopusta. Mukana on kaikkien
varasto, myös tavara joka ei liikkunut. Luku ei ole erän ikä, aika ostosta
myyntiin eikä yhden ihmisen varastopäivien keskiarvo. Uuden ryhmän suuri
kulutuskate voi osin johtua jo valinnasta vähäisen kulutuksen perusteella.
Vastaavaa etua ei rakennettu luovutuskertymään. Sama erä voi liikkua
useita kertoja.

Kolmas sarake ottaa vain suoraan kulutukseen ostettaessa annetut
vastikkeet ennen kitkaa. Neljäs käyttää **kaikkia vastikkeita** mutta
vain niiden vastaanottajille todella jäänyttä määrää. Viides on vanha
tunnistetun reitin osuus. Kaikissa osuuksissa nimittäjä on vastaava
virta kaikilla tuotteilla. Ne vastaavat eri kysymyksiin.

### Ylärajan lasku

1. Anna tarkasteltavalle ryhmälle G kaikki sen vastikkeet riippumatta
   alkuperästä ja varastoiästä. Nettomäärä N = pay_net + change_net.
   Bruttomäärää rajataan ylhäältä arvolla U = N + leg_loss. Jälkimmäinen
   antaa sille liikaakin: mukana on saman tuotteen hävikki myös silloin,
   kun sitä pyydettiin vastikkeen sijasta. Pilaantumista ei lisätä.
2. Jätä **muilla** tuotteilla voimaan vain jo vahvistettu maksureitti M.
   Käännä suureet jakson avauksen aikahintaan ja summaa ensin tuotteittain
   ja jaksoittain. G:n suurin mahdollinen osuus on enintään
   U(G) / [U(G) + M(muut)]. Nettotarkistuksessa U korvataan N:llä ja M
   vastaavalla medium_net-alarajalla. Kunkin ryhmän yläraja on eri äärikoe.
   Niitä ei voi laskea yhteen tai pitää piste-ennusteina.
3. Tarkistus pätee vain maksureitin **laajennukseen**, joka säilyttää
   muiden ryhmien jo tunnistetut reitit ja saman vastikesuunnan. Se ei
   sido toista rahamääritelmää, toisen hintajärjestelmän tulosta,
   uudelleen jaksotettua alarajaa eikä vielä tekemättömiä kauppoja.
   Erityisesti havainto ei ratkaise, mikä toimii arvonsäilyttäjänä.

10k-ajoissa g0–g24:n bruttoraja oli 6,77–6,97 % ja nettoraja 6,24–6,49 %.
Nettovastikkeiden havaittu osuus riippumatta alkuperästä oli 0,356–0,363 %.
Sen mediaani ensimmäisillä täysillä listoilla (101–500) oli 0,423 %,
lopussa (2 501–3 000) 0,347 %. Jakson pidentäminen ei yksin muuta
toteutunutta vastikevirtaa. Pitkän varastoinnin todellista osuutta ei voi
laskea ilman pidempää erien seurantaa.

Yksityisillä hinnoilla kaikki luovutetut vastikkeet voidaan arvostaa
**päivän** avaavilla myyntirajoilla: g0–g24:n osuus 1,281 % (brutto).
Sitä ei saa yhdistää reittikirjan **jakson** avaaviin hintoihin.
Aiempi koelasku (v1, noin 14 %) teki tämän virheen, eikä kelpaa rajaksi.
Versio 2 käyttää jakson yksityisillä hinnoilla G:lle kaikkia luovutuksia
molempiin suuntiin (issued_private), muille medium_private. Näin saatu
väljempi yläraja on 29,18–29,87 %. Ei arvio toteutuneesta rahankäytöstä.

Toisto: [paikallinen tarkistin](scripts/gpu_payment_bounds.py) tarvitsee
yhden täydellisen, [tarkistetun](GPU_MONEY.md) mittaroidun ajon. Uusi
tulosnimi, schema=2. Ei laskentakoodin muutosta. Pelkästä tornin
julkisesta koosteesta ei saa tuotekohtaisia päiväsaldoja eikä tappioita.

~~~powershell
python -m scripts.gpu_payment_bounds --run runs/gpu10_money_routes_2161 --out tmp/varastokoe-10k-2161.json
~~~
