# Vuodenvaihteen G60-vertailu | 27.12.2026

[Tornin ohje ja postin kuittaukset](GPU_RELAY.md) |
[Havaintojen määritelmät](GPU_MONEY.md) |
[Ensimmäisen verrokin tulokset](GPU_MONEY_10K_RESULTS.md) |
[Ensimmäisen parin erillinen määrätarkistus](GPU_ROUTE_CHANGES.md) |
[Osakaupat ja käytön laajuus](GPU_TURN_BREADTH.md)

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
