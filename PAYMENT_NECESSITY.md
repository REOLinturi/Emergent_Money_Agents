# Ennustaako kokemus ainoasta maksuvaihtoehdosta tulevaa maksuvalmiutta?

**Kokemus on hyödyllinen lisätieto, ei hyväksyntäkertojen korvaaja.**
Kun agentti oli jo maksanut tuotteella, tieto muiden maksuvälineiden
puuttumisesta erotteli tulevaa maksuvalmiutta paremmin kuin pelkkä menekki.
Tuotteiden keskinäinen järjestys parani vain vähän, etenkin harvinaisten
kesken. Uuden lisäerän hankinnan kannattavuudesta ei saatu vastaavaa näyttöä.
Tämä on [varautumistutkimuksen](ANTICIPATORY_PAYMENTS.md) jatko. Agenttien
päätössääntöjä, parametreja ja käytössä olevaa natiivikirjastoa ei muutettu.

## Mitä agentti voisi tietää?

Viisi edellistä täyttä kierrosta, sama agentti ja tuote:

- **Hyväksynnät A:** kaikki toteutuneet luovutukset myös vastapuolen
  aloitteesta, ei luovutettu määrä eikä eri vastaanottajien lukumäärä.
  Tämä on havaintolaskuri, ei tuotantokoodin vaimennettu tilamuuttuja.
- **Omat maksut P:** kuinka usein agentti luovutti tuotetta oman
  kulutushankintansa vastikkeena. Vaihdolla ei oleteta olevan yleistä
  maksusuuntaa.
- **Ainoat maksut K:** kuinka monessa P:n tapauksessa samalla hetkellä
  mikään muu agentin käytettävissä oleva tuote ei riittänyt edes
  vähimmäiserän hankintaan miltään senhetkiseltä suoralta kumppanilta.
  Samalle tuotteelle vaihtoehtoinen myyjä ei riitä korvaajaksi.

K on [paikallisen toteutettavuuden jälkitarkistus](native/legacy_search/src/payment_access.rs#L296)
todellisessa päätöstilanteessa. Se ei ole lokitettu tieto siitä, että toimija
olisi itse neuvotellut jokaisen tarjouksen ja kuullut kaikki kieltäytymiset.
Nykyinen haku voi lopettaa löydettyään voittajan. Siten K mittaa sitä, mitä
täydellisestä oman piirin tarjousvertailusta voisi päätellä, ei nykyiseen
muistiin kirjattua havaintoa. Jos jatkossa käytetään vain aidosti saatuja
vastauksia, pitää erottaa tutkimatta jätetty vaihtoehto hylätystä. Ennusteelle
ei annettu globaalia hintaa, tuote-ID:tä, harvinaisuusluokkaa, siementä tai vaihetta.

**Tuleva hyöty**: agentilla on kierroksen alussa omaa tarvettaan yli yhden
yksikön suurempi varasto. Poistetaan siitä vain omaa tarvetta ylittävä osa
varjolaskelmassa. Uudet saannot eivät kasvata poistettavaa määrää. Jos
aloituskierroksella tai kahtena seuraavana kierroksena jokin todella tehty
kulutushankinta jää ilman mitään mahdollista maksua, lähtövarasto oli
ratkaiseva. [Menetelmä ja rajat](PAYMENT_POSITIONS.md). Mukana myös
varastot, joilla ei makseta lainkaan. Yksi kyllä/ei-havainto per
agentti, tuote ja aloituskierros. Sama tuote saattaa olla ainoa vaihtoehto
vaikka alkusaldo ei olisi ratkaiseva, esimerkiksi uuden saannon ansiosta.
Kohde on maksun toteutettavuus, ei hyvinvointivoitto tai lisäoston kannattavuus.

## Koeasetelma

3 000 agenttia, 30 tuotetta, kaikki 100 tuttavapaikkaa käytössä. Analysoitu
g0–g7 erikseen. Käytettiin kahden kypsän talouden aiempia varmennettuja
kauppoja ja alkusaldojen poistokokeita (2039 ja 2053). Uusittiin neljän
[standardointiajon](STANDARDIZATION_COMPARISON.md) otokset (2063 ja 2081,
molemmilla 0,50 ja 0,75). Kaikki 16 kymmenen kierroksen uusintaa täsmäsivät
alkuperäisiin kierrosmittareihin ja kauppamääriin, ja 500:n tilataulukot
tarkistettiin. Muistia varten viisi ensimmäistä kierrosta, ennustehetket 46,
156, 306 ja 496, seuranta kolme kierrosta. Ei oletusta jatkuvasta muutoksesta
näiden otosten välillä.

- Sovitus: 2039 ja 2053, alkukierrokset 380–413 kolmen välein, 1 752 023
  varastohavaintoa. Viimeinen opetustulos kierrokselta 415.
- Aikatesti: samat taloudet, alkukierrokset 419–449 kolmen välein,
  1 572 563 havaintoa, joista 36 581 ratkaisevaa. Testin ensimmäinen
  muistijakso 414–418, ensimmäinen kohde 419–421. Mikään kohde ei vuoda
  oman ennustehetkensä tietoihin. Myöhemmissä ennusteissa jo tapahtuneet
  maksut saavat tulla muistiin.
- Siirtotesti: neljä muuta ajoa, 1 165 377 havaintoa, 28 147 ratkaisevaa.
  Ei uutta sovitusta, ei ennustetta samasta polusta. Vain kaksi uutta
  siementä; saman siemenen parit tai saman agentin havainnot eivät ole
  riippumattomia talouksia.
- Ennusteet ovat tutkijan sovittamia logistisia malleja, eivät agenttien
  omia päätössääntöjä. Samat muunnokset jokaiselle laskurille: nollan
  osoitin, log(1+x) ja sen neliö. Keskitys, skaalaus ja sovitus vain
  opetusaineistolla. Ennustetarkkuutta verrataan samoissa havainnoissa.
  Pienempi logaritminen tappio ja Brierin neliövirhe ovat parempia.
  Osumatesti valitsee yhden tuotteen kunkin agentin omista tämänhetkisistä
  varastoista ja jakaa tasatulokset tasan. Se ei muuta kaupankäyntiä.

## Ennuste ennen seuraavia maksuja

Harvinaiset, 481 138 havaintoa aikatestissä ja 339 175 siirtotestissä.
Osumaprosentti on osuus niistä agenttivuoroista, joilla vähintään yksi
harvinainen oli vapaasti käytettävissä. Kaikkien tuotteiden yhteinen malli,
ei erikseen harvinaisille kalibroitu.

| Ennustetieto | Log-tappio aika / siirto | Brier aika / siirto | Ykkösvalinta osui aika / siirto |
|---|---:|---:|---:|
| A | 0,10474 / 0,09508 | 0,02628 / 0,02324 | 11,96 / 10,07 % |
| K | 0,11254 / 0,10114 | 0,02581 / 0,02273 | 9,02 / 7,69 % |
| A + K | 0,10029 / 0,09085 | 0,02517 / 0,02221 | 12,00 / 10,24 % |
| A + P | 0,10111 / 0,09150 | 0,02554 / 0,02252 | 11,99 / 10,19 % |
| A + P + K | 0,10007 / 0,09057 | 0,02515 / 0,02219 | 11,99 / 10,26 % |
| Paikalliset tiedot | 0,09760 / 0,08950 | 0,02503 / 0,02250 | 12,32 / 10,42 % |
| Paikalliset tiedot + K | 0,09683 / 0,08811 | 0,02473 / 0,02203 | 12,32 / 10,44 % |

K yksin heikensi log-tappiota ja ykkösvalintaa, mutta paransi hieman
neliövirhettä. K ei erottele tuotteita, joilla ei maksettu lainkaan.
Ratkaisevista harvinaisista varastoista 5 763 / 14 066 ja 3 410 / 8 718
(41,0 ja 39,1 %) oli vailla omaa maksua viidellä edeltävällä kierroksella.
Rajattaessa jo maksuna käytettyihin harvinaisiin tuotteisiin K yksin
pienensi log-tappiota A:han verrattuna 3,02 ja 2,02 %, muttei voittanut
ykkösvalintaa. A + K pienensi tappion koko harvinaisten ryhmässä 4,24
ja 4,45 % A:sta. A + P:n päälle K:n lisähyöty oli 1,03 ja 1,02 %.
Nämä ovat ennustevirheen suhteellisia muutoksia, eivät hyötyprosentteja.

Paikalliset tiedot = A, P, rooli, eri vastaanottajien ja kauppakumppanien
määrät, vapaan varaston yksityinen arvo ja kate omaan tarpeeseen sekä
aiempi luovutettu bruttomäärä. Näiden lisäksi verrattiin saman toimijan
kaikkien nyt käytettävissä olevien tuotteiden lukumäärää, yhteisarvoa ja
yhteenlaskettua A-, P- ja K-historiaa. Tällöin juuri kyseisen tuotteen K
pienensi log-tappiota harvinaisilla 0,57 / 0,54 %. Siirtotestissä suunta
oli sama 14/16 otoksessa. Poikkeamat: molemmat 0,50-ajot kierroksella 46.

- Ykkösvalinta harvinaisista: 8 203 → 8 229 / 65 795 ja 5 013 → 5 046 /
  47 687. Lisäys vain 0,04 / 0,07 prosenttiyksikköä.
- Ykkösvalinta kaikista: 12 176 → 12 471 / 65 826 ja 9 372 → 9 577 /
  47 815. Lisäys 0,45 / 0,43 prosenttiyksikköä. Vaikutus ei keskity
  harvinaisiin tuotteisiin.
- Malli aliarvioi edelleen harvinaisten merkitystä: kattavin malli ennusti
  2,30 ja 2,01 %, toteumat 2,92 ja 2,57 %. Ennustetta ei pidä käyttää
  sellaisenaan varaston mitoitukseen.

## Samanlaiset tilanteet

Molempien vanhojen siementen kolmen kierroksen välein otetut lähtöhetket
380–449. Vertailtiin vain jo kulutusmaksuissa käytettyjä tuotteita (P > 0),
sama tuote, rooli, 15 kierroksen kausi, varastokate kaksinkertaistuvissa
luokissa, **täsmälleen sama A ja P**. Kummassakin ryhmässä solun paino
on pienempi havaintomäärä. Tämä kuvaa yhteyttä eikä eristä vaikutusta.

| Harvinaiset, paino 13 914 kummallakin puolella | Muukin maksutuote aina mahdollinen | Ainakin kerran ainoa |
|---|---:|---:|
| Käytettiin myöhemmin omassa kulutusmaksussa | 23,85 % | 24,57 % |
| Lähtövarasto ratkaisi maksun | 7,19 % | 9,77 % |
| Ratkaisi maksun uudessa suhteessa | 0,79 % | 1,16 % |
| Ratkaisi maksun uuden kumppanin kanssa eri vastikkeesta | 0,56 % | 0,74 % |
| Ratkaisi maksun, johon oma vapaa aika ei riittänyt | 1,73 % | 2,25 % |

Uusi = ei kummankaan aloittamaa vaihtoa viiteen edelliseen kierrokseen
eikä aiemmin seurantaikkunassa. Eri vastike = ei samaa luovutus–vastikeparia
tässä suunnassa samassa historiassa. Ei tarkoita koko historian ensimmäistä
kohtaamista. Aikatesti käyttää ennustekohteena ajan riittämättömyyttä
toteutuneen ajanvarauksen pohjalta, ei havaittua elintason laskua.

Molemmilla siemenillä korvaamattomuuden yhteys tulevaan ratkaisevaan
varastoon oli myönteinen (7,36 → 9,97 % ja 7,04 → 9,59 %). Kun P oli
tasan yksi, tulos oli 6,43 → 8,61 %. Muilla tuotteilla päävertailu oli
4,89 → 7,74 %. Hyöty ei siis ole harvinaisten erityisominaisuus.

**Ajallinen tarkistus.** Verrattiin saman agentin samaa tuotetta eri
aikoina, A ja P täsmälleen samat, sama varastokateluokka. Jos havainnot
ovat vain 3–7 kierrosta erillään, ensimmäisen tulos voi itse olla toisen
muistissa. Ehdollistaminen sille, että K muuttuu, valikoi tällöin vertailuun
juuri tietynlaisia toteutuneita maksuja. Harvinaisilla tulos kääntyikin
näennäisesti negatiiviseksi (26,75 → 4,92 %). Sitä ei pidä tulkita
ennakoinnin haitaksi.

Kaikilla vähintään 8 kierroksen etäisyyksillä (8–70), jokaisen päivän
havainnoista, harvinaisten 3 605 parissa 351 → 403 ratkaisevaa tapausta
(9,74 → 11,18 %). Sama suunta molemmilla siemenillä sekä samalla roolilla
(9,57 → 10,94 %). Parit eivät ole riippumattomia. Uudessa suhteessa
suunta ei pitänyt (57 → 44 tapausta). Myös verrattaessa eri agentteja
tarkemmin varaston arvon, hyväksyjien määrän ja kontaktien mukaan uuden
suhteen ero kääntyi (0,74 → 0,46 %, paino vain 1 303). Näyttö ei riitä
yleispätevästä maksuvälineestä.

## Ostaako lisää?

[Saman panoksen aineistossa](EQUAL_COST_LIQUIDITY.md) valinta kahden
toteuttamiskelpoisen eri tuotteen välillä: sama agentti, hetki, rooli ja
luovutettu bruttomäärä. Alkuperäinen aineisto rajautuu vastikevalikoiman
laajuudeltaan erilaisiin vaihtoehtoihin. Kolmen edeltävän maksuhistorian
mittarin vertailu käyttää viittä edeltävää kierrosta. Opetettavat mallit
sovitettiin toisen siemenen kierroksilla 380–414, testattiin 419–450.
Tasan menevä ennuste puolitetaan. Ei oletusta, että valitsematon kauppa
olisi tapahtunut tai parantanut koko taloutta.

| Osuus paremmista valinnoista, kun netto erosi | Suurempi A | Suurempi K | Paikallinen malli | Sama + K |
|---|---:|---:|---:|---:|
| Erä yksin, seuraava vuoro, 2 653 paria | 66,53 % | 57,29 % | 66,64 % | 66,64 % |
| Erä yksin, paras tilaisuus kolmessa vuorossa, 5 322 paria | 67,72 % | 55,61 % | 68,87 % | 68,75 % |
| Lisäerä nykyisen muun varaston rinnalla, 162 paria | 35,49 % | 47,53 % | 67,90 % | 66,05 % |

Ensimmäiset kaksi vertailua 9 718 parista, jälkimmäinen 8 401 parista,
joissa muut toteutuneet velvoitteet voitiin kattaa. Netto on arvio
omasta säästyvästä tuotantoajasta hankintatyön ja pilaantumisen jälkeen.
Erillistä erää koskeva ostovoima ei ole lisäerän hyöty nykyisen varaston
päälle. Jälkimmäisessä vain 46 parissa sekä K että netto erosivat; vain
27 erilaiseen nettoon johtanutta paria koostui kahdesta harvinaisesta
tuotteesta. Tämä ei riitä yksittäisen tuotteen hankintasäännön perusteluksi.

**Jatko:** [Viimeisen maksuerän tutkimus](LAST_RESERVE.md) vertaa
suojaamista lisäostamiseen liittyvän kysymyksen jatkona. Olisiko agentti voinut
välttää myöhemmän maksuvaikeuden jättämällä viimeisen käyttökelpoisen
erän vaihtamatta? Vertaa siihen, mitä se olisi joutunut jättämään nyt
saamatta tai maksamaan toisin. Rajaa signaali todellisiin paikallisiin
tarjouksiin ja tunnettuihin hylkäyksiin; ei globaalia raha- tai
harvinaisuusluokkaa. Ei vielä sääntömuutosta.

## Toisto

Alkuperäiset paikalliset aineistot: [varastot](PAYMENT_POSITIONS.md),
[historian tarkistukset](ACCEPTANCE_PERSISTENCE.md), [eräparit](EQUAL_COST_LIQUIDITY.md)
ja [standardointiajot](STANDARDIZATION_COMPARISON.md).
Käytä [eristettyä tutkimusympäristöä](TRANSPARENCY_TRIAL.md).
Uusinta lukee olemassa olevat varmennetut otokset, jos ne löytyvät.
Uuden täyden laskennan saa vaihtamalla otoshakemiston nimen.

```powershell
& $py -u -m scripts.necessity_capture runs/standardization_3000_30_100_500_2063_2081 runs/necessity_2063_2081
& $py -u -m scripts.necessity_forecast runs/necessity_2063_2081 experiment_results/necessity_forecast.json
& $py -u -m scripts.necessity_lags experiment_results/necessity_lags.json
& $py -u -m scripts.necessity_wallet runs/necessity_2063_2081 experiment_results/necessity_wallet.json
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/transparency_native src' tests/test_necessity_forecast.py tests/test_payment_positions.py tests/test_acceptance_joint.py tests/test_payment_access.py tests/test_equal_cost.py tests/test_mature_payments.py --junitxml=experiment_results/necessity_tests.xml
```

[Ennusteet, tasaukset ja ostovalinnat](experiment_results/necessity_forecast.json),
[ajallinen tarkistus](experiment_results/necessity_lags.json),
[muun varaston kontrolli](experiment_results/necessity_wallet.json),
[36 testiä](experiment_results/necessity_tests.xml).
Ennusteiden loss ja brier ovat summia, jaa n:llä. hits on osumien määrä,
jaa baskets-luvulla. comparisons-osassa narrow = K nolla, wide = K positiivinen,
jaa summat weight-luvulla. Laskennat:
[otosten keruu](scripts/necessity_capture.py),
[ennusteet](scripts/necessity_forecast.py),
[aikavälit](scripts/necessity_lags.py) ja
[varastokontrolli](scripts/necessity_wallet.py).
