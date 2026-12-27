# Minkä ostoksen maksamiseen viimeinen erä kannattaa käyttää?

[Jatko viimeisen erän tutkimukselle](LAST_RESERVE.md). Pelkkä havainto siitä,
että yksi ostos onnistuu vain tietyllä maksuvälineellä, ei riitä. Lisäksi
pitää arvioida **kuinka paljon toinen ostos todella pienentäisi tätä
ostosmahdollisuutta ja mitä sen säilyttämisestä joutuisi maksamaan**.

Tämän vertailun perusteella maksujen kohdistamisella voi joskus parantaa
yhden agentin ostoskoria selvästi. Koko kulutusvaihdannan mittakaavassa
tutkittu mahdollisuus oli hyvin pieni. Agenttien sääntöjä ei muutettu.

## Esimerkki

Siemen 2039, kierros 418, agentti 1094. Kumppani 1078 oli valmis
toimittamaan 1 421,095 yksikköä g14:ää joko 326,068 yksiköllä g25:tä
tai 228,022 yksiköllä g16:ta. Agentin omilla hinnoilla g16:lla
maksaminen maksoi 23,92 enemmän. Toinen kumppani 1083 olisi toimittanut
g22:ta, johon g25 oli ainoa käypä maksu koko tutussa piirissä.
Maksamalla ensin g25:llä agentti vaaransi tästä tarjouksesta arviolta
70,14 yksikköä omaa nettohyötyä.

Kun alkuperäisen g14-ostoksen maksoikin g16:lla ja suunnitteli lopun
uudelleen, g14:n määrä säilyi, g22:n määrä kasvoi 207,506:sta
458,882:een ja koriin tuli myös 43,356 yksikköä g27:ää. Koko korin
yksityinen netto parani 54,74 ja oman valmistusajan laskennallinen
nettosäästö oli 67,06 aikayksikköä. g25:tä luovutettiin lopulta lähes
yhtä paljon kuin ennen: 2 097,623 eikä 2 097,665. Kyse oli maksun
kohdistamisesta, ei varaston kasvattamisesta.

## Asetelma

- Alkuperäiset 3000/30/100-ajot, tarkat varastot ja inventory_bid, siemenet
  2039 ja 2053. Kaikki 100 tuttavapaikkaa käytössä. Ei standardointikoetta.
  Kierrokset 380–450, yhteensä 10 138 195 kauppaa. Niistä 695 555 oli
  omalla vuorolla tehtyjä kulutusostoja 196 666 ostovuorolla.
- 129 016 vuorolla alkutilan tarjousaineistossa oli ostomahdollisuus
  vähintään kahdelle eri tarpeelle. Nämä seulottiin tarkempaan vertailuun.
  Tarjous ei vielä takaa, että kauppa toteutuu. Aineistossa oli
  197 081 vuoroa, joilla oli vähintään yksi alkutarjous.
- Nämä vuorot toistettiin kukin neljällä erillisellä kopiolla samasta
  paikallisesta tilasta. Alkuperäinen järjestys oli kontrolli. Kolmessa
  vaihtoehdossa vaihdettiin enintään yksi valinta, ensimmäinen kunkin
  ehdon täyttävä. Jokaisen kaupan jälkeen Rustin normaali uudelleenhaku
  päivitti loppukorin muuttuneilla tarpeilla ja kummankin osapuolen
  saldoilla. Myös korvaavan maksuvälineen muu käyttö voi siis estyä.
  Ei edellytetty, että toiseksi ajateltu kauppa toteutuisi seuraavaksi.
- Kokeessa tarkasteltiin aktiivisen ostajan koko **kulutusostovaihetta**.
  Vaihtokaupalle ei oleteta yleistä rahapuolta. Varastokauppoja,
  kumppanien myöhempiä vuoroja ja seuraavaa kierrosta ei simuloitu
  vaihtoehtoisesta tilasta. Eri vuorojen muutokset eivät ole yksi
  yhteisesti toteuttamiskelpoinen talouspolku.

### Mitä agentti voisi tietää?

Agentti aikoo ostaa X:n Y:llä. X:n voi ostaa myös Z:lla, mutta toisen
vielä avoimen tarpeen U voi juuri nyt maksaa vain Y:llä. Valinta perustuu
omiin tarpeisiin, saldoihin, hinta-arvioihin ja suoraan tuttavilta
saatavissa oleviin määriin ja vaihtosuhteisiin. Vastapuolen yksityiset
rajat ovat mukana tarjouksen toteuttamiskelpoisuuden laskennassa,
eivät agentille annettuna tietona. Edellytys on, että agentti voi kysyä
näitä tarjouksia: toteuttamiskelpoiset tarjoukset eivät ole lokiin
kirjattuja tosiasiassa saatuja vastauksia tai hylkäyksiä. Lisäkyselyjen
aikakustannusta ei veloitettu. Ei tietoa myöhemmistä kaupoista, muiden
verkostoista, yleisestä hinnasta eikä harvinaisuusluokasta.

1. **U ensin** (priority): tehdään parhaan yksityisen nettohyödyn tarjoava
   vain Y:llä maksettava ostos ensin, vaikkei Y olisi loppumassa.
2. **U ensin, jos Y ei riitä** (tight): sama, mutta vain jos suunniteltu
   maksu pienentäisi U:n ostettavissa olevaa määrää tai alittaisi
   käyttökelpoisen saldon rajan. Valitaan paras vaarantunut tarjous.
3. **X ensin, maksa Z:lla** (switch): samassa tilanteessa kuin kohdassa 2
   ostetaan X korkeimman yksityisen nettohyödyn antavalla muulla maksulla.
   Myyjä voi vaihtua.

**Valikoiva lisäehto** vertaa kohtia 2 ja 3 täsmälleen samassa
päätöksessä. Z:lla pitää saada vähintään alkuperäinen määrä X:ää.
Arvioidaan, kuinka paljon U:ta jäisi saamatta, jos Y:tä ensin käytettäisiin
X:ään, huomioiden oman tarverajan, pyöristyspuskurin ja minimierän
vaikutus. Tämä määrä kerrotaan U-tarjouksen nettohyödyllä yksikköä kohti.
Tuloksen pitää ylittää sekä nolla että Z-maksun lisäkustannus samalle
X-määrälle. Vain kustannusvertailu suhteutetaan samaan määrään:
kaupat toteutetaan mallin sallimilla täysillä erillä. Jos ehto ei täyty,
valikoivassa vertailussa säilyy alkuperäinen kori. Myöhempiä tilanteita
ei seulota uudelleen tällä lisäehdolla.

## Tulos

Korin yksityinen netto = vastaanotetut nettomäärät omilla ostorajoilla
miinus luovutetut bruttomäärät omilla myyntirajoilla summattuna koko
ostovaiheelta. Kitkaa ei vähennetä toista kertaa. Muutos yli 0,01
tai alle −0,01 luetaan voitoksi tai tappioksi suhteessa alkuperäiseen
koriin. Muu on tasatulos. Tappio vertailussa ei tarkoita tappiollista
yksittäistä kauppaa. Summat ovat yksityisten arvioiden indeksejä, eivät
yhteistä rahaa tai utiliteettia.

| Vertailu alkuperäiseen | Tilanteet | Parempi | Huonompi | Neton muutos | Aikavaje poistui / syntyi |
|---|---:|---:|---:|---:|---:|
| U ensin | 43 321 | 5 212 | 9 536 | −97 607 | 94 / 10 |
| U ensin, jos Y ei riitä | 1 031 | 348 | 677 | −24 972 | 13 / 1 |
| X ensin, maksa Z:lla jos Y ei riitä | 1 031 | 407 | 491 | −5 435 | 13 / 2 |
| U ensin, valikoiva lisäehto | 336 | 250 | 84 | +8 965 | 3 / 0 |
| X ensin, maksa Z:lla, valikoiva lisäehto | 336 | 273 | 29 | +18 324 | 2 / 0 |

Rivejä ei lasketa yhteen. Kahdella viimeisellä rivillä maksun vaihto
voitti kiirehtimisen suoraan verrattuna 166 kertaa, hävisi 107 kertaa
ja 63 päättyi käytännössä tasan. Sama suunta kummallakin siemenellä.
Jos tavoite on välttää kokonaan oman ajan loppuminen, laaja kiirehtiminen
auttoi useampaa, mutta teki sen huomattavalla yksityisellä kustannuksella.
Se lisäsi ostosten arvoa 2 023 601 ja maksujen arvoa 2 121 208.

### Mikä selittää valikoivan maksunvaihdon tulosta?

- 336 tilannetta koski 314 eri siemen-agenttiparia, vain 0,260 % seulotuista
  vuoroista. Neton muutos +18 324 = vastaanotettu lisäarvo 76 997 miinus
  maksettu lisäarvo 58 673. Se on +5,57 % näiden korien lähtönetosta
  (329 135), +0,0280 % seulottujen lähtönetosta (65 430 695) ja
  +0,0253 % kaikkien kulutusostojen lähtönetosta (72 421 172), kun
  muihin ei kosketa. Ei prosenttimuutos elintasossa.
- 184 tapauksessa U:ta saatiin lisää menettämättä X:ää (määrätoleranssi
  0,001). Niistä 178:ssa koko korin netto parani, kuudessa heikkeni.
  Nämä 184 tuottivat +11 624 eli 63 % nettomuutoksesta. Muissa 152:ssa
  hyötyä saattoi tulla muista ostoksista; koko erotusta ei pidä lukea
  korvaamattoman maksuvälineen ansioksi.
- 278 kertaa korvaava maksu oli alkuperäiselle X-määrälle kalliimpi.
  Näistä 221 paransi ja 25 heikensi koria. Kun lisäksi myyjä ja
  ostomäärä pysyivät samoina (ero alle 0,001), luvut olivat 44 ja 5
  yhteensä 51:stä. Pieni osajoukko, mutta hyöty ei vaadi halvempaa
  ostosta, toista myyjää tai suurempaa ensimmäistä erää.
- 695:ssä lisäehdon ulkopuolelle jääneessä tilanteessa maksun vaihtaminen
  antoi 134 voittoa, 462 tappiota ja −23 760 nettoa. Pelkkä viimeinen
  käyttökelpoinen maksuerä antoi 466 tilanteessa 180 voittoa ja 214
  tappiota. Lisäehdon täyttäneissä 149 viimeisen erän tilanteessa
  vastaavat luvut olivat 123 ja 12. Aiemman tutkimuksen 110 varoituksesta
  82 osui samaan päätöskohtaan: 71 voittoa, 7 tappiota. Muissa kohdissa
  ensimmäinen mahdollinen poikkeama ei välttämättä ollut sama.
- Siemen 2039: 165 tilannetta, 135 voittoa, 16 tappiota, +8 027.
  Siemen 2053: 171 tilannetta, 138 voittoa, 13 tappiota, +10 297.
  Vain kaksi talouspolkua; peräkkäiset vuorot eivät ole riippumattomia.

### Aika, tarpeet ja hintaherkkyys

Jäljelle jäävien tarpeiden omaan valmistukseen vaadittava aika laski
yhteensä 74 962 aikayksikköä. Kun maksetuille varastoille veloitettiin
niiden tekeminen uudelleen agentin omilla tuottavuuksilla, säästö oli
26 529. Tämä on vaihtoehtoiskustannus, ei todellinen varaston hankinta-aika.
252:ssa aikanetto parani ja 50:ssä heikkeni. 247 koria parani sekä
aikanetolla että yksityisellä nettoarvolla.

Alkuperäisessä 336 korin ryhmässä 44:n jäljellä oleva aika ei riittänyt
kaiken puuttuvan valmistamiseen. Suhteellisesti jaetun omatuotannon jälkeen
arvioitu puute omilla ostorajoilla pieneni 29:ssä, ei suurentunut yhdessäkään.
Vain kaksi aikavajetta poistui kokonaan, uusia ei syntynyt. Tämä ei kerro
seuraavan kierroksen saavutetusta kulutustasosta.

Jos jokainen muuttunut vastaanotto ja maksu arvostetaan erikseen
epäedullisimpaan suuntaan enintään 10 % toisin, 111 voittoa kestää.
Myös 14 tappiota säilyy edullisimmalla uudelleenarvostuksella. Määrät
ja valinnat pidettiin tässä herkkyystestissä ennallaan.

### Harvinaiset maksuvälineet

Y:n luokitus perustuu alkuperäisen perustarpeen alimpaan ryhmään,
ei fyysiseen niukkuuteen eikä havaittuun rahakäyttöön.

| Suojattava Y | Ehdon täytti | Voitto / tappio / tasan | Lisää U:ta ilman X:n menetystä | Neton muutos ryhmän lähtönetosta |
|---|---:|---:|---:|---:|
| g0–g7 | 92 | 62 / 7 / 23 | 32 | +930 eli +2,15 % |
| g8–g29 | 244 | 211 / 22 / 11 | 152 | +17 394 eli +6,09 % |

g0:lla oli vain 16 tilannetta (+42 yksityistä nettoa, −4 aikanettoa).
Tämä ei tue erityistä harvinaisuusbonusta. Tuotteita ei satunnaistettu
samanarvoisiin tilanteisiin. Yhden ostajan kahden tarpeen välinen kilpailu
ei vielä osoita, että Y:tä hankittiin alun perin rahaksi tai että se
kelpaisi yleisesti uusissa kauppasuhteissa.

## Kuinka paljon enemmän voisi saada?

Jos kumppaneilta voisi pyytää myös ehdollisen seuraavan tarjouksen,
kahden seuraavan kaupan yhteisnetolla valinta alkuperäisen, kiirehtimisen
ja maksun vaihdon kesken muuttuisi 505 kertaa. Koko kori parani 338 ja
heikkeni 143 kertaa, yhteensä +23 941. Tämä käyttää mallin laskemaa
seuraavaa kauppaa, ei pelkkää ensimmäisen päätöksen tietoa.

Vertailuna kolmen tarjouksen paikallisiin ominaisuuksiin sovitettu
säännöllistetty lineaarinen malli opetettiin aina toisen siemenen
kierroksilla 380–414 ja arvioitiin toisella siemenellä 419–450.
473 tilanteesta 216 valintaa muuttui (150 voittoa, 42 tappiota, +7 581).
Samalla myöhäisjaksolla yksinkertainen lisäehto ja maksun vaihto
muutti 160 valintaa (128 voittoa, 18 tappiota, +7 197). Malli käyttää
opetuksessa vaihtoehtoisia lopputuloksia, joita agentti ei todellisuudessa
näe. Tämä ei ole näyttöä agenttien omasta oppimisesta.

Jos jokaisen kokonaisen korin lopputuloksen saisi tietää etukäteen,
paras neljästä tutkitusta vaihtoehdosta parantaisi 5 378 koria yhteensä
173 135 eli 0,265 % seulottujen lähtönetosta. Tämä on vain näiden neljän
vaihtoehdon jälkikäteisvertailu, ei kaikkien maksujärjestysten yläraja.

**Jatko:** ennen sääntömuutoksia kannattaa mitata, miten usein saman
maksuvälineen kysyntä toistuu eri kumppaneilla yli ostovuorojen ja kuinka
paljon toteutuneista lisäostoista jäisi saamatta, jos käytettävissä olisivat
vain aiemmin kuullut tai erikseen kysytyt tarjoukset. Erota tarpeiden
kattaminen yksityisen nettoarvon maksimoinnista. Toista toisessa
suhdannevaiheessa ja uusilla siemenillä ennen yleistämistä.

## Toisto

Edellyttää [tarjousaineistoa](EQUAL_COST_LIQUIDITY.md),
[varastopositioita](PAYMENT_POSITIONS.md) ja [viimeisen erän
paneeleita](LAST_RESERVE.md). Käytä [eristettyä rakennusta](TRANSPARENCY_TRIAL.md)
hakemistoilla `tmp/basket_order_wheel` ja `tmp/basket_order_native`.
Tutkimusmoduuli ensin PYTHONPATH-muuttujaan, ei tuotantokirjaston vaihtoa.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = "$PWD\tmp\basket_order_native;$PWD\src"
$env:RAYON_NUM_THREADS = '8'
$env:EM_NATIVE_BASKET_SEARCH = 'optimized'
& $py -u -m scripts.basket_order_capture
& $py -u -m scripts.basket_order_results
$env:EM_NATIVE_BASKET_SEARCH = 'auto'
& $py -m pytest -q -o 'pythonpath=tmp/basket_order_native src' tests/test_basket_order.py tests/test_last_reserve.py tests/test_necessity_forecast.py tests/test_payment_positions.py tests/test_acceptance_joint.py tests/test_payment_access.py tests/test_equal_cost.py tests/test_mature_payments.py --junitxml=experiment_results/basket_order_tests.xml
```

[Paikallinen uusinta](native/legacy_search/src/basket_order.rs),
[tallennus](scripts/basket_order_capture.py), [mittarit](scripts/basket_order_results.py),
[tulokset](experiment_results/basket_order.json), [testit](experiment_results/basket_order_tests.xml).
Raakalokit ovat paikallisesti hakemistossa `runs/order_2039_2053`.
JSON: pooled.switch.signal on päävertailu, pooled.tight.signal saman
tilanteen kiirehtiminen, paired niiden suora vertailu. arms sisältää
siemenkohtaiset taulut, tarkisteet ja esimerkit.

Kontrollia verrattiin kierroksilla 375–450 alkuperäisiin mittareihin,
kauppoihin, varastoihin ja tuotekohtaiseen TCE:hen, koko tilaan kohdissa
385 ja 410. Kopioiden kontrollin jokainen kulutusosto tarkistettiin
kumppania ja netto- ja bruttomääriä myöten, muiden haarojen myös alku ennen
poikkeamaa. Alkuhinnat tarkistettiin erillisestä positioaineistosta.
Tutkimuskopioiden kaupat eivät päivity agenttien muistiin tai talouteen.
