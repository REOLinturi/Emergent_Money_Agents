# Välitys vai näennäinen kierto? Kierrokset 20–50

**Uudella hintarajalla harvinaiset tuotteet todella siirtyivät eteenpäin.**
Arviolta 45–47 % niiden toimitetusta määrästä oli saatu toiselta
kumppanilta tämän seurantajakson aikana. Vastaava osuus yleisillä
tuotteilla oli 42 %. Tämä on näyttöä välityksestä, ei vielä rahan
vakiintumisesta. Harvinaisin tuote g0 palasi tavallista useammin samalle
kumppanille. Vanhassa v2:ssa oli sekä enemmän välitystä fyysisinä
yksikköinä että huomattava määrä tappiollista kiertoa.

## Koe ja nimittäjät

[Kahden siemenparin](INVENTORY_BID_REPLICATION.md) kierrokset 20–50
toistettiin alusta saakka (2039 ja 2053, 3 000 agenttia, 30 tuotetta,
100 aktiivista tuttavapaikkaa). Tutkimusreferenssi on tarkat varastot
ja TCE sekä aloittajan varasto-oston raja min(oma ostoraja, oma
myyntiraja). V2 on kontrolli: sama tarkkuus mutta erillinen edestakaisen
vaihdon esto hintarajan sijaan. Ei muita sääntömuutoksia.

Tarkistuksessa oli 124 kierrosta ja **15 596 701 toteutunutta vaihtoa**.
Kummankin osapuolen luovuttama tavara seurattiin, ei oletettua
raha- tai ostosuuntaa. Kunkin kierroksen mittarit täsmäsivät aiempiin
ajoihin, vaiheittaisen jäljityksen loppuvarastot ja tuotekohtainen
kitka tavalliseen Rust-kierrokseen. Tapahtumaloki on vain jälkianalyysiä
varten. Agentit eivät näe sitä.

Ellei muuta mainita, prosentit ovat **osuus g0–g7:n kaikista vastaanottajille
kitkan jälkeen saapuneista yksiköistä**. Mukana on myös suora kulutus.
Jokainen siirto lasketaan, joten sama erä voi synnyttää useita havaintoja.
Tämä ei ole rahallinen arvo, työaika, uniikkien tavaroiden määrä eikä
dashboardin kiertopisteiden osuus. Suurempivolyymiset lajit saavat
enemmän painoa. Kun jokaiselle lajille annetaan yhtä suuri paino, uuden
rajan välitysosuus on 44,7–47,0 %, muilla 42,2–42,9 %.

## Mistä toimitettu tavara tuli?

Taulukossa vanhin varastoerä käytetään ensin (FIFO). Sarakkeet ovat
erillisiä luokkia ja muodostavat yhteensä 100 %. Tappioikkuna on
aloittajan saman varastovuoron 2–12 peräkkäistä vaihtoa, joissa minkään
tuotteen saldo ei kasva ja vähintään yksi pienenee (toleranssi 10⁻⁸).
Jakson molemmat tavaravirrat merkitään kerran myös jaksojen limittyessä.

| Siemen, sääntö | Itse tuotettu tai alkuvarasto | Tappioikkunassa | Saatu tappioikkunassa, nyt muu vaihto | Takaisin samalle | Kolmannelle |
|---|---:|---:|---:|---:|---:|
| 2039, raja | 50,79 % | 0 | 0 | 2,18 % | 47,03 % |
| 2053, raja | 52,71 % | 0 | 0 | 2,12 % | 45,17 % |
| 2039, v2 | 26,05 % | 22,33 % | 6,77 % | 8,29 % | 36,56 % |
| 2053, v2 | 26,09 % | 21,95 % | 6,67 % | 8,05 % | 37,24 % |

Tilasto erottaa tappioikkunoihin liittyvät siirrot ennen kuin se luokittelee
palautukset tai kolmannelle välittämisen. Tappio tarkoittaa aloittajan
fyysistä nettotappiota koko jaksossa, ei jokaisen sen sisältämän kaupan
tappiollisuutta kummallekin osapuolelle. Saman kumppanin takaisinosto
voi olla perusteltu. Alkuvarasto on kierroksen 19 lopun varasto, josta ei
päätellä aiempaa alkuperää. Tuotteen päätyminen kolmannelle edellyttää
kolmea eri toimijaa ja oikeaa aikajärjestystä, ei pelkkää samanaikaista
osto- ja myyntiaktiivisuutta.

Mallissa erät eivät ole tunnistettavissa. Kun uusin erä käytetään ensin
(LIFO), kolmannelle välitetty osuus on rajalla 47,37 ja 45,69 %,
v2:lla 37,19 ja 37,99 %. Vaihteluvälit eivät ole luottamusvälejä.

**Eräjärjestyksestä riippumaton varovainen alaraja** on rajalla 38,81
ja 37,26 %. Agentti- ja tuotekohtaisesti hyvitetään ensin jokaiseen
puhdasta virtaa koskevaan toimitukseen saman kumppanin aiemmat puhtaat
varastotoimitukset enintään kerran. Jäljelle jäävästä nettomäärästä
vähennetään koko alkuvarasto, kaikki oma varastotuotanto ja
tappioikkunoista saatu määrä, kuitenkin korkeintaan nollaan asti.
Tämä sallii jopa myöhemmän tuotannon ja jo kulutettujen määrien käytön
selityksenä ja ohittaa kitkan rahoitustarpeen. Jäännöksen on siis
täytynyt tulla muilta. Tulos ei edellytä oletusta jälleenmyyntiaikeesta.
Pilaantuminen on kirjattu mallissa 32-bittisenä, joten alaraja on
raportointitarkkuudella, ei matemaattisesti tarkka viimeiseen desimaaliin.

## Kuinka vahvaa on näyttö maksuvälineestä?

Alla vaihteluväli molemmista siemenistä ja molemmista eräjärjestyksistä.
Jokainen rivi on osuus kyseisen tuoteryhmän toimituksista, ei edellisen
rivin osuus. Tunnusluvut ovat osin päällekkäisiä.

| Kriteeri, uusi hintaraja | g0–g7 | g8–g29 |
|---|---:|---:|
| Toiselta saatu, kolmannelle toimitettu | 45,2–47,4 % | 41,8–42,3 % |
| Sama, ilman välittömän kauppasarjan toistoja | 36,6–37,5 % | 34,7–35,6 % |
| Lisäksi eri vuoro, eri vastike ja saanti varastoon | 26,8–31,6 % | 23,6–29,0 % |
| Vähintään neljän eri toimijan ketjun viimeinen siirto, ilman toistoja | 11,6–12,5 % | 10,1–10,4 % |

Toistoksi lasketaan saman vuoron sama kumppani ja saman suuntainen
tavarapari ensimmäisen kerran jälkeen sekä saman parin vuorottelu
kahden kumppanin kanssa vähintään neljän peräkkäisen kaupan ajan.
Suodatuksessa tarkistetaan molemmat siirrot, neljän toimijan ketjussa
kaikki kolme. Yhteen toimitukseen yhdistettyjen erien alkuperäosuudet
kulkevat sen jälkeen mukana samassa suhteessa. Toisto voi olla myös
hyödyllistä välitystä. Suodatus on herkkyystarkistus, ei uusi kauppasääntö.

Rajan tapauksessa välittäjä oli tuotteen kauppiasroolissa sitä
vastaanottaessaan 71–73 %:ssa kolmannelle toimitetusta määrästä.
Toisaalta kolmannen osapuolen toimituskin voi olla osa tavallista
jakeluketjua. Tiukempikaan kriteeri ei yksin tunnista rahaa: eri
vastikkeilla hankittu ja luovutettu maito voi jatkaa tukusta kauppaan.

### Mihin varastoon hankittu tavara päätyi?

Eri kysymys ja nimittäjä: jokainen 20–50 varastoon saatu erä
ensimmäiseen seuraavaan käyttöön asti, viimeistään kierrokselle 50.
Raja, FIFO, ei suoraan tarpeeseen toimitettuja eriä.

| Siemen | Toiselle kumppanille netto | Takaisin antajalle netto | Oma kulutus | Vaihtokitka | Pilaantui | Vielä varastossa |
|---|---:|---:|---:|---:|---:|---:|
| 2039 | 47,34 % | 2,19 % | 28,81 % | 5,29 % | 0,02 % | 16,35 % |
| 2053 | 45,48 % | 2,14 % | 30,35 % | 5,19 % | 0,02 % | 16,82 % |

Lopussa olevat erät eivät ole epäonnistuneita sijoituksia: niiden
seuranta-aika on lyhyempi. Myös yleisiä tuotteita välitettiin runsaasti,
mutta niitä käytettiin useammin itse (FIFO 37,8 %).

## Mikä paisutti v2:n kiertoa?

| Osuus g0–g7:n nettomäärästä | 2039 v2 | 2053 v2 | Raja kummallakin |
|---|---:|---:|---:|
| Aiemman laskurin tappiolliset kolmiot | 2,22 % | 2,24 % | 0 |
| Suljetut, lyhentämättömät tappiojaksot | 14,33 % | 14,21 % | 0 |
| Kaikki lyhentämättömät tappiojaksot | 19,77 % | 19,42 % | 0 |
| Kaikki 2–12 kaupan tappioikkunat | 22,33 % | 21,95 % | 0 |
| Kahdensuuntainen määrä saman parin varastovuorossa | 31,16 % | 30,34 % | 1,96–2,04 % |

Lyhentämätön jakso ei sisällä lyhyempää tappiollista osajaksoa.
Suljetussa jaksossa saatujen ja maksettujen tuotelajien joukot ovat samat.
Viimeinen rivi on erillinen testi: kahdesti kumppanikohtaisten vastakkaisten
nettomäärien minimi per tuote ja vuoro. Se kertoo, mikä osuus olisi
netottavissa määrällisesti, ei olisiko kaupan voinut jättää tekemättä.
Rivejä ei summata. Tarkistus ei kata mielivaltaisen pitkiä tai eri
vuorojen yli ulottuvia tappiojaksoja.

Aiempi kolmiolaskuri edellytti juuri saadun tuotteen käyttöä seuraavassa
vaihdossa. Käänteinen järjestys lisäsi yksin vain 0,23 ja 0,25
prosenttiyksikköä. Esimerkiksi v2:ssa siemenellä 2039 kierroksella 40
agentti 1 vaihtoi saman kumppanin 1777 kanssa kolmesti. Aloittajan
varastomuutokset kitka mukana:

| Kauppa | g0 | g24 | g25 |
|---|---:|---:|---:|
| 1 | 0 | +35,96 | −75,05 |
| 2 | −9,45 | 0 | +7,67 |
| 3 | 0 | −37,70 | +35,45 |
| Yhteensä ennen pyöristystä | −9,45 | −1,75 | −31,93 |

Ensimmäistä ja kolmatta kauppaa erotti toisen tuotteen käyttö.
G0:aa ei ostettu takaisin. Tämä on tappiollinen jakso, mutta ei suljettu
kolmen tuotteen kierto. [Jaksoerittely](experiment_results/inventory_loss_windows.json)
sisältää myös neljän ja useamman kaupan sarjat.

V2:n 663 ja 684 miljoonasta toimitetusta harvinaisesta yksiköstä
kolmannelle jatkui FIFO-arvion mukaan 243 ja 255 miljoonaa. Rajalla
vastaavat luvut olivat 204 ja 196 miljoonasta 96 ja 89 miljoonaa.
V2:n ylimääräisestä virrasta noin 31–32 % osui suoraan tappioikkunoihin
ja 32–35 % oli lisävälitystä kolmannelle. Loput olivat aiemmista
tappioikkunoista peräisin olevia eriä, palautuksia sekä omaa tuotantoa
tai alkuvarastoa. Tämä on kuvaileva erotus, ei yksittäisen kaupan
kausaalivaikutus. Rajalla välitys oli suhteellisesti puhtaampaa, mutta
myös sen absoluuttinen määrä väheni.

## Ajoitus ja g0

| Kierrokset | Rajalla kolmannelle, FIFO | V2:lla kolmannelle, FIFO | V2:n tappioikkunoissa |
|---|---:|---:|---:|
| 20–29 | 31,7–32,1 % | 31,6–32,4 % | 9,7–10,9 % |
| 30–39 | 44,6–45,3 % | 39,5–40,6 % | 20,7–21,1 % |
| 40–50 | 48,6–51,2 % | 35,8–36,3 % | 23,5–23,9 % |

Ensimmäinen yli 10 %:n tappiollinen osuus v2:ssa oli kummallakin
siemenellä kierroksella 27. Alun tuntematon varasto vaimentaa havaittua
välitystä jakson alussa, joten ajallista nousua ei voi tulkita kokonaan
käyttäytymisen muutokseksi. Samoin varastoon jääneistä ei tiedetä,
käytetäänkö ne myöhemmin kulutukseen vai maksuun.

**G0 ei johda.** Rajalla 40,3–45,0 % g0:n virrasta jatkui kolmannelle,
mutta 10,4–17,1 % palautui edelliselle antajalle. Eräjärjestyksestä
riippumaton saman vuoron kahdensuuntainen määrä oli 10,3–17,3 % g0:lla
ja vain 1,0–1,7 % g7:llä. V2:ssa g0:n kahdensuuntainen osuus oli
47,9–49,2 %, ja 37,9–38,4 % sen kaikista toimituksista liittyi
tappioikkunoihin. Nämä kaksi osuutta ovat osin päällekkäisiä.

### Tarpeen vaikutus

[Kierros 50](experiment_results/inventory_flow_scale.json), g0–g7.
Tarve on analytiikan käyttämä elastinen kulutustarve, ei toteutunut
kulutus. Se saadaan tuotekohtaisesta loppuvarastosta jakamalla se
mittarin suhteellisella varastolla. Lähteenä ovat samojen ajojen
tuoteotokset ja tapahtumasarjat.

| Mittari | 2039 v2 | 2039 raja | 2053 v2 | 2053 raja |
|---|---:|---:|---:|---:|
| Toimitettu tällä kierroksella, milj. | 38,31 | 14,89 | 42,10 | 12,93 |
| Varasto lopussa, milj. | 141,78 | 46,17 | 148,45 | 46,44 |
| Kulutustarve, milj. | 2,30 | 3,68 | 2,23 | 3,77 |
| Historiaa painottava vaihtovirta, milj. | 171,20 | 53,07 | 179,46 | 48,96 |
| Historiavirran summa / tarpeen summa | 74,59 | 14,43 | 80,35 | 12,98 |
| Tuotekohtaisten suhteiden keskiarvo | 131,40 | 16,11 | 146,19 | 14,99 |
| Osuus dashboardin kiertopisteistä | 60,3 % | 36,8 % | 61,4 % | 34,6 % |

V2:n hetkellinen määrä oli 2,6–3,3-kertainen. Tuotekohtaisten
virta/tarve-suhteiden keskiarvo oli 8,2–9,8-kertainen. Eroa kasvattivat
aiempien kierrosten vaikutus, pienempi nimittäjä ja pienten lajien
yhtä suuri paino. [Kiertopisteet](src/emergent_money/analytics.py#L242)
ovat vielä eri mittari. Niihin sisältyy myös muun muassa verkoston laajuus,
varasto ja kitka. Fyysistä 22 %:n osuutta ei voi vähentää suoraan
dashboardin prosentista.

## Johtopäätös ja jatko

Pidetään hintaraja ja 64-bittiset varastot. V2:n suurin alkuvaiheen
signaali oli osittain näennäinen, mutta vanha sääntö kasvatti myös
verkostossa etenevää vaihtoa. Korkeampi kiertopistemäärä ei ole peruste
palata siihen. Rajalla harvinaiset välittyvät jonkin verran yleisiä
tuotteita useammin, mutta g0:n poikkeuksellinen edestakaisuus ja
yleistenkin tuotteiden pitkät ketjut estävät puhumasta yhden tuotteen
rahasta. Kaksi siementä ja 31 kierrosta eivät ratkaise pysyvyyttä.

[Jatkoanalyysi valmistui](INVENTORY_DIVERSITY.md). Tehtävänä oli
verrata tallennetuista tapahtumista saman tuotteen maksajaa
ja seuraavaa vastaanottajaa: kuinka monesta toisistaan riippumattomasta
tuote- ja kumppaniryhmästä sitä saadaan ja kuinka moneen se kelpaa
edelleen? Verrokkeina olivat samankokoiset ja samanpituisesti varastoidut
yleisten tuotteiden erät. Lisäksi selvitettiin, päättyykö ketju nopeasti
kulutukseen. Tavoitteena on erottaa jakelu yleiskäyttöisestä maksamisesta
ilman tietoa motiivista tai harvinaisuuden suosimista.

## Toisto

Käytä [aiempaa erillistä koontia ja aineistoa](INVENTORY_BID_REPLICATION.md#toisto).
Nimetty asetus on [research_config](scripts/run_inventory_pairs.py).
Tuotannon DLL, taloussäännöt ja aiemmat tallenteet säilyivät.
Ajuri käyttää yhtä Idle-prosessia, kahdeksaa Rayon-työntekijää ja
rajattua AwakeGuardia. Välitiedostot menevät erilliseen ajohakemistoon.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH='tmp/inventory_bid_native;src'
$env:OPENBLAS_NUM_THREADS='1'
$pairs='runs/inventory_pairs_3000_30_100_2039_2053'
$trace='runs/inventory_circulation_20_50_repeat'
$report='tmp/inventory_circulation_20_50.json'
& $py scripts/trace_inventory_circulation.py $pairs $trace
& $py scripts/analyze_inventory_circulation.py $trace $report
& $py scripts/inventory_loss_windows.py $trace $report tmp/inventory_loss_windows.json
& $py scripts/inventory_flow_scale.py $trace $pairs $report tmp/inventory_flow_scale.json
& $py -m pytest -q -o 'pythonpath=tmp/inventory_bid_native src' tests/test_inventory_pairs.py tests/test_stock_reversals.py tests/test_inventory_circulation.py
```

[Tulosaineisto](experiment_results/inventory_circulation_20_50.json) ja
[22 testiä](experiment_results/inventory_circulation_tests.xml). Kentät
`third`, `returned` ja `loss_window` koskevat toimituspäivää; `onward`,
`used`, `held` ja muut varastoon saapuneiden erien kohtalot on kohdistettu
vastaanottopäivälle. Eri alajaksoja ei pidä sekoittaa näiden välillä.
Tapahtumakohtaiset paikalliset tallenteet: `runs/inventory_circulation_20_50_2039_2053`.
