# Rahamaista välitystä vai hankinta- ja jakeluketjuja?

**Harvinaiset tuotteet välittävät vaihtoa, mutta tässä vaiheessa niiden
käyttö ei erotu omaksi maksuverkostokseen.** Tavaran määrään suhteutettuna
harvinaiset liikkuvat pitkälle. Vastaanottajan tarpeeseen suhteutettuna
etu katoaa. Yleistenkin tuotteiden välittäjät toimivat monien ihmisten ja
tuotteiden välillä. Tuloksesta ei seuraa, että kaikki vaihto olisi
jakelua tai että rahaa ei voisi syntyä myöhemmin.

## Mitä seurattiin?

[Aiemman jäljityksen](INVENTORY_CIRCULATION_20_50.md) tutkimusreferenssi,
ei vanha v2. Siemenet 2039 ja 2053, 3000/30/100, kaikki 100 tuttavapaikkaa
aktiivisina, oma varasto-oston hintaraja ja 64-bittiset varastot ja TCE.
Kierroksilla 20–50 oli 3 658 654 + 3 578 483 = 7 237 137 vaihtoa.
Molempien luovuttamat tavarat seurattiin symmetrisesti.

1. B saa tavaraa A:lta varastoon vastikkeella x. B luovuttaa sitä C:lle
   saaden y:tä. A, B ja C ovat eri henkilöitä. Kummaltakin osuudelta
   rajattiin pois aiemman analyysin tappioikkunat, merkityt kolmiot,
   saman vuoron toistot ja vuorottelevat parit (`third_no_repeat`).
2. Perusjoukko on **C:lle kitkan jälkeen saapunut näin jäljitetty määrä**
   kierroksilla 25–47. Nimittäjä ei ole kaikki vaihdanta, arvo, kauppojen
   lukumäärä eikä puhtaasti kauppiasroolissa tehty vaihto. Avausvarastoa
   tai omaa tuotantoa ei luettu A:lta hankituksi. Kierrokset 20–24
   kerryttävät havaintohistoriaa, mutta eivät poista vasemman reunan
   epävarmuutta. Jokainen välitysvaihe voi synnyttää uuden havainnon.
3. C:n vastaanottamasta erästä seurattiin välitön käyttö ja loppukierros
   sekä kolme seuraavaa kierrosta loppuun. C:ltä eteenpäin päätyneeksi
   laskettiin D:n nettosaanto, kun D ei ole A eikä B ja siirto läpäisi
   samat suodattimet. C:n kulutus tarkoittaa suoraa tarvetta tai
   varastosta omaan käyttöön otettua määrää. Jos D kuluttaa heti, se on
   silti välitystä C:ltä. Pitkä ketju ei yksin tunnista motiivia.
4. Siirrettävillä yksiköillä ei ole tunnisteita. Vanhin tai uusin erä
   käytettiin ensin (FIFO/LIFO). Samaan toimitukseen yhdistyneet
   lähtöerät jaettiin suhteellisesti. Vaihteluvälit ovat kahden siemenen
   ja kahden kirjaustavan ääripäät, eivät luottamusvälejä tai neljä
   toisistaan riippumatonta koetta.

## Mihin tavara päätyi?

| Osuus C:lle välitetystä määrästä | Harvinaiset g0–g7 | Yleiset g8–g29 |
|---|---:|---:|
| C käyttää itse | 37,1–41,0 % | 47,8–48,9 % |
| Jatkaa neljännelle D | 31,4–32,3 % | 28,4–29,1 % |
| Palaa A:lle tai B:lle | 2,5–2,9 % | 1,3–1,5 % |
| Muu suodattimeen jäävä jatkosiirto | 2,8–3,7 % | 2,1–2,7 % |
| Jatkosiirron kitka | 4,2–4,3 % | 3,9–4,0 % |
| Pilaantuu C:llä | alle 0,03 % | alle 0,01 % |
| Jää C:lle havaintorajan yli | 17,7–19,8 % | 15,2–15,3 % |

Osuudet summautuvat sataan kussakin laskennassa ennen pyöristystä.
Jatkokauppaan päätyminen yleistyi molemmissa ryhmissä: kierroksilla
25–32 osuudet olivat 24,1–26,6 % ja 20,0–22,0 %, kierroksilla 41–47
32,5–34,6 % ja 31,5–32,1 %. Harvinaisten etumatka ei kasvanut.
g0 erikseen: 29,7–32,3 % jatkoi neljännelle, 38,2–41,4 % päätyi
C:n käyttöön. Paluut tässä ovat eri asia kuin aiemman raportin
kaikkien toimitusten paluut: jo ensimmäinen paluu A:lle rajattiin pois.

## Ratkaiseva vertailu: kuinka suuri erä?

| C:ltä edelleen D:lle | g0–g7 | g8–g29 |
|---|---:|---:|
| Havaittu ilman vakiointia | 31,4–32,3 % | 28,4–29,1 % |
| Sama fyysinen kokoluokka | 41,8–42,5 % | 23,8–24,0 % |
| Sama kokoluokka alkuperäiseen perustarpeeseen nähden | 24,3–26,0 % | 32,7–33,2 % |
| Sama kokoluokka C:n ajankohtaiseen tarpeeseen nähden | 27,3–28,0 % | 31,1–31,3 % |
| Edellinen ja sama kauppiasasema vastaanotoissa | 27,5–28,2 % | 29,3–29,7 % |

Sata yksikköä g0:aa vastaa sataa alkuperäistä perustarvetta, sata
yksikköä g29:ää vain yhdeksäsosaa yhdestä. Toteutuneesta harvinaisten
välitysmäärästä 44,4–46,0 % tuli toimituksissa, joiden koko ylitti
kolminkertaisen C:n ajankohtaisen tarpeen; muilla 22,5–22,8 %.
Ero voi siis syntyä jo siitä, että yksittäisellä vastaanottajalla on
paljon tavaraa suhteessa omaan käyttöön. **Eräkoko voi myös olla seuraus
ennakoidusta maksukäytöstä**, joten vakiointi ei kumoa tätä mekanismia.
Näyttö koskee sitä, näkyykö eron lisäksi poikkeuksellista jatkokäyttöä.

Jokaisessa vakioinnissa verrataan saman siemenen ja kirjaustavan sisällä
jaksoa (25–32, 33–40, 41–47), B:n säilytysaikaa kokonaisina kierrosnumeroiden
eroina, saman vuoron vaihtoa ja koko B→C-toimituksen nettokokoluokkaa,
ei yksittäisen lähtöerän osaa. Luokat ovat kahden potenssien välit.
Kunkin solun paino on pienempi ryhmien suhteellisista määristä,
normalisoituna yhteisellä summalla. Tämä päällekkäisyys on fyysisessä
vertailussa 51–53 %, alkuperäiseen tarpeeseen suhteutettuna 70–71 %
ja henkilökohtaisessa 75–78 % (pyöristettynä). Vertailut eivät siten
kohdistu identtisiin toimitusjoukkoihin. Neljä kertaa tiheämmät
henkilökohtaisen eräkoon luokat antoivat saman suunnan (27,3–28,0 %
vs. noin 31,0 %). Roolivakioinnissa käytetään B:n ja C:n vastaanottohetken
kauppiasroolia kyllä/ei, ei oleteta tiettyä maksusuuntaa.

Henkilökohtainen mittakaava on sama kuin [analytiikassa](src/emergent_money/analytics.py):
perustarve + max(taso − 1, 0) × kierroksen elastinen lisäkori.
C:n taso päivittyy hänen oman vuoronsa alussa. Siksi ennen omaa vuoroa
käytetään avaustasoa ja oman vuoron alusta uutta tasoa. Tämä ei ole
jäljellä oleva kulutusvaje eikä toteutunut kulutus. Kummankin siemenen
kierrokset 1–50 toistettiin, mittarit tarkistettiin joka kierroksella
ja loppuvarastot tarkistettiin tapahtumatallenteisiin kierroksilta 20–50.

## Kuinka monipuolista välitys on?

Vertailuyksikkö on yksi B ja yksi välitettävä tuote. Lasketaan viidestä
eri tulokaupasta ja viidestä eri lähtökaupasta ilman palautusta valitun
otoksen odotettu kirjo. Jos n kaupasta m koskee tiettyä kumppania,
tämän mukaan pääsyn todennäköisyys on 1 − C(n−m,5)/C(n,5).
Odotusarvot summataan; molemmilla puolilla esiintymiselle kerrotaan
tulo- ja lähtöotosten todennäköisyydet. Erän osia ei lasketa eri
kaupoiksi. Mukana on 14 603–15 363 harvinaisten ja 44 004–47 424
yleisten välittäjä-tuoteyhdistelmää laskentaa kohti, vähintään 97,9 %
ja 98,7 % määristä. Jokaisella kelpoisella yhdistelmällä on sama paino.

| Odotettu lukumäärä viiden kaupan otoksessa | g0–g7 | g8–g29 |
|---|---:|---:|
| Eri toimittajia | 2,98–3,21 | 2,91–3,22 |
| Eri vastaanottajia | 3,87–3,91 | 3,83–3,86 |
| Kumppaneita molemmissa otoksissa | 0,22–0,24 | 0,19–0,20 |
| Eri vastikkeita hankittaessa | 3,62–3,66 | 3,66–3,70 |
| Eri vastikkeita luovutettaessa | 4,12–4,13 | 4,22–4,23 |
| Vastikkeita molemmissa otoksissa | 0,66–0,69 | 0,67–0,71 |

Kummassakin on monelta monelle suuntautuvaa kauppaa ja usein eri
toimittajat ja asiakkaat. Pieni yhteisten kumppanien määrä kahdessa
pienessä otoksessa ei yksin todista yksisuuntaisuutta. Kolmen kaupan
otannalla ryhmäero jää samoin pieneksi.

**Vertailu suoraan kulutukseen päättyvään jakeluun.** B:n aiempi
monipuolisuus mitattiin vain kierroksilta 25–36. Kierrosten 37–47
toimituksista verrattiin saman tuotteen, eräkokoluokan, säilytysajan,
vuorotyypin ja jakson sisällä C:n käyttämää osaa D:lle jatkavaan osaan.
Aiemman viiden kaupan otoksen eri vastaanottajien määrän ero jäi alle
0,03:n molemmissa ryhmissä. Aiempi leveä asiakaspiiri ei siten yksin
erottanut tapauksia. Aiemman historian ehto kattoi harvinaisilla 74–76 %
ja muilla 84–87 % myöhemmästä määrästä ennen soluvakiointia.

**Verkostosilta.** Tarkasteltiin A→B→C-ketjuja, joiden molemmat vaihdot
olivat kierroksilla 37–47. Kierrosten 20–36 kaikissa toteutuneissa
kaupoissa A ja C olivat jo asioineet suoraan vain 1,2–1,3 %:ssa
välitetystä määrästä kummassakin ryhmässä. A:lla ja C:llä ei ollut
suoraa kauppaa eikä B:n lisäksi toista havaittua yhteistä kumppania
52,0–52,8 %:ssa harvinaisten ja 52,5–53,1 %:ssa muiden määrästä.
g0:n luku oli 49,7–51,9 %. Myös C:llä kulutettu tavara ylitti tällaisen
rajan usein (kummassakin ryhmässä noin 53–54 %). Kyse ei ole tiedosta
koko tuttavaverkostosta tai tilastollisesti riippumattomista yhteisöistä.

## Miten g0 silti poikkeaa?

Harvinaisten välityksessä x ja y olivat eri tuotteita 90,9–91,9 %:ssa,
muilla 87,2–89,3 %:ssa. Vielä selvempi ero näkyi, kun x:n ja y:n
alkuperäisten perustarpeiden suhde oli vähintään 10:1 jompaankumpaan
suuntaan. Tämä on kuvaileva raja, ei väite toimialoista tai arvosta.

| Suuri vastike-ero | Havaittu | Paikallisen valikoiman perusteella odotettu |
|---|---:|---:|
| g0 | 13,2–13,9 % | 13,6–14,0 % |
| g0–g7 | 5,4–5,8 % | 5,5–5,9 % |
| g8–g29 | 3,1–3,3 % | 3,2–3,3 % |

Vertailutasossa säilytettiin saman B:n, saman välitettävän tuotteen ja
saman enintään kahdeksan kierroksen jakson toteutuneet määräpainotetut
vastikejakaumat. Vastikkeiden yhteisjakauma korvattiin niiden erillisten
jakaumien tulolla. g0:n toteuma poikkesi odotuksesta alle 0,4 prosenttiyksikköä
jokaisessa laskennassa. Koko 23 kierroksen käyttö yhtenä jaksona ei muuta
päätelmää. Tämä on kuvaileva laskennallinen vertailu: satunnaispari ei
välttämättä olisi ollut ajallisesti tai taloudellisesti mahdollinen kauppa.
**g0:n erikoisuus näkyy siinä, mitä vastaan se liikkuu, ei siinä, miten
välittäjä parittaa juuri nämä vastikkeet.**

Vielä tiukemmassa ketjussa neljä henkilöä ja kaikki kolme vastiketta ovat
eri ja kumpikin välittäjä luovuttaa tuotteen eri vuorolla kuin sai sen.
Tähän päätyi 16,2–22,6 % harvinaisten ja 12,8–19,0 % muiden määrästä.
Henkilökohtaisella eräkokovakioinnilla ryhmien erot jäivät enintään
1,1 prosenttiyksikköön. Tämäkään kriteeri ei sulje pois jakelua.

## Seuraava tutkimuskysymys

[Päätöskohtainen jatkotutkimus ja tulokset](INVENTORY_PAYMENT_CHOICES.md).

Tutki nyt **ennakoitua hyväksyntää**, ei uutta harvinaisuusbonusta:
kun henkilö saa erilaisia käyttökelpoisia tarjouksia, hyväksyykö hän
tietyn tuotteen varastoon vielä oman tarpeen ollessa katettu, ja
ennustaako aiempi menestys sillä maksamisessa hyväksyntää yli tulevan
kulutuksen ja välityskatteen? Tätä varten tarvitaan myös tarjolla olleet
mutta valitsematta jääneet vaihtoehdot sekä oma varasto ja arvio juuri
ennen päätöstä. Nykyinen hyväksyttyjen kauppojen aineisto ei ratkaise
motiivia. Tulosta ei pidä yleistää kypsään talouteen.

## Toisto

Käytä [aiempaa tutkimuskoontia ja aineistoa](INVENTORY_CIRCULATION_20_50.md#toisto).
Tulokset: [erät ja monimuotoisuus](experiment_results/inventory_diversity.json),
[vastikevertailu](experiment_results/inventory_countergoods.json),
[verkosto](experiment_results/inventory_contacts.json),
[testit](experiment_results/inventory_diversity_tests.xml).
Väliaineisto säilytetään paikallisesti. Laskenta käyttää vain tutkimuskoontia.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH='tmp/inventory_bid_native;src'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='8'
$env:EM_NATIVE_BASKET_SEARCH='auto'
$pairs='runs/inventory_pairs_3000_30_100_2039_2053'
$trace='runs/inventory_circulation_20_50_2039_2053'
$out='runs/diversity_20_50'
$report='experiment_results/inventory_diversity.json'
& $py scripts/trace_inventory_diversity.py $trace $out
& $py scripts/analyze_inventory_diversity.py $out $trace $pairs $report
& $py scripts/inventory_countergoods.py $out $report experiment_results/inventory_countergoods.json
& $py scripts/inventory_contacts.py $out $trace experiment_results/inventory_contacts.json
& $py -m pytest -q -o 'pythonpath=tmp/inventory_bid_native src' tests/test_inventory_circulation.py tests/test_inventory_pairs.py tests/test_stock_reversals.py tests/test_inventory_diversity.py --junitxml=experiment_results/inventory_diversity_tests.xml
```
