# Milloin varasto-osto on varautumista tulevaan maksuun?

[Avaa neljän ajon dashboard](experiment_results/payment_dashboard.html).
Sivu toimii ilman palvelinta. Valitse **Run** (siemen ja standardointikerroin),
**Payment good** ja **Observation window**. Ajoa vaihtaessa tuote ja jakso
säilyvät. Vain Payment access vaihtuu tuotteen ja jakson mukaan. Muut
kortit kuvaavat valitun ajon loppua ja kuvaajat sen 500 kierrosta.

**Tulos:** omien maksujen historia lisää etenkin harvinaisten tuotteiden
ostoja, mutta useimmiten vähän. Talouden kypsyessä useampi maksu jää
riippumaan harvinaisten tuotteiden varastosta suhteessa muihin tuotteisiin.
Silti maksuhistorian suorasta vaikutuksesta syntyviä lisäostoja tekevien
osuus ei kasva. Varaston olemassaolon arvo ja viimeisen lisäerän arvo
ovat eri asioita.

## Aineisto ja mittaus

[Standardointiparit](STANDARDIZATION_COMPARISON.md): 3 000 agenttia, 30
tuotetta, 100 aktiivista tuttavaa, 500 kierrosta. Siemenet 2063 ja 2081,
paikallisen standardoitumisen kertoimet 0,50 ja 0,75. Harvinaisia ovat
peruskysynnältään pienimmät g0–g7. Harvinaisuus on tässä luokittelu
tulosten tarkastelua varten. Uusia sääntöjä tai tietoja ei annettu agenteille.

Dashboard erottaa seuraavat mittaukset:

- **Rare circulation**: osuus kaikkien tuotteiden kiertopisteistä ilman
  vanhan exchange-media-mittarin suoraa TCE-hävikkipainoa. Myös jakeluketjut
  kasvattavat pisteitä. Muutoksia kitkassa ei ole poistettu kaupoista.
  Vanha mittari säilyy vertailua varten. Kiertopisteet lasketaan nykyisestä
  tilasta, ei jälkikäteen interpoloituna aikasarjana.
- **Payment access**: 576 482 kulutushankintaa viiden kierroksen otoksissa.
  Maksuksi kutsutaan aloitteentekijän luovuttamaa tuotetta vain silloin,
  kun hän tavoittelee omaa kulutusta. Vaihtokaupalle ei oleteta yleistä
  suuntaa. Taulukon jokaisessa sarakkeessa nimittäjä on sarakkeen kaikkien
  tuotteiden summa. Only feasible good poistaa koko maksutuotteen,
  Decisive reserves vain viiden edeltävän kierroksen oma-aloitteisesti
  hankitun oman tarpeen ylittävän varaston vielä poistettavissa olevan
  osuuden. Ratkaiseva tarkoittaa, ettei yhdeltäkään sen hetken suoralta
  kumppanilta saisi edes vähimmäiserää tarvittavaa tuotetta. Within group
  jakaa jälkimmäiset tapaukset vain valittujen tuotteiden maksukerroilla.
  Work arvioi saadun tavaran oman valmistusajan ostajan tuottavuudella,
  ei nettohyötyä.
- **Buying ahead**: kunkin otoksen ensimmäisen kierroksen varasto-ostot.
  Kaikkiaan 1 202 467 toteutunutta oma-aloitteista varasto-ostoa. Mukaan
  kelpuutettiin 664 030, joissa juuri tämän tuotteen yhden oman korin
  tarve oli jo katettu eikä tuotetta käytetty samalla kierroksella
  omaan kulutusmaksuun. Tämä rajaa pois ilmeistä täydentämistä, ei
  aiempien kierrosten ehtymistä tai kaikkea tulevaa omaa kulutusta.
- **Distinct agents** laskee ostajat vain kerran ryhmää ja otoskierrosta
  kohti. Osuus on koko väestöstä, ei ostajista. Sama agentti voi kuulua
  sekä harvinaisten että muiden ostajiin. Saatavilla ryhmille ja g0:lle.
  Vain varmennetut otokset esitetään; puuttuva mittaus ei tarkoita nollaa.

## Mikä saattoi ohjata ostoa?

Käytössä oli paikallisen maksuvalmiuden varastokerroin 1,0,
hyväksyntäkynnys 2,0 ja historia-asetus 4. Erillinen
`experimental_exchange_media_reserve_bias` oli **0,0**. Agentilla ei
siis ollut kyseistä erillistä reservitavoitetta, mutta paikallinen
hyväksyntä saattoi kasvattaa varastotavoitetta. [Tavoitteen laskenta](native/legacy_search/src/lib.rs#L4541)
huomioi myös muut varastointiperusteet. [Paikallinen pisteytys](native/legacy_search/src/lib.rs#L4949)
käyttää hyväksyntäkertymiä, hyväksyvien kumppanien osuutta, läpinäkyvyyttä
ja kierron tasapainoa. Se ei suoraan arvioi, olisiko aiempi maksu
onnistunut jollakin muullakin tavaralla.

1. Viisi kierrosta ennen ostoa aloitettiin rinnakkainen kopio paikallisesta
   luovutuskertojen muistista. Kopioon ei lisätty agentin omia maksuja
   kulutukseen tähtäävissä kaupoissa. Aiempi muisti, vaimentuminen, muut
   luovutukset, toteutuneet varastot, hinnat ja muut tietokanavat säilyivät.
2. Saman varastotarjouksen toteuttamiskelpoinen määrä laskettiin molemmilla
   muisteilla. **Payment-sensitive** tarkoittaa pienentymistä tai poistumista.
   **Choice depends on memory** vaatii lisäksi koko valitun tarjouksen
   poistumista ja vähintään yhtä erilaista edelleen mahdollista tuotetta
   toteutuneen haun loppuvaihtoehdoissa. Tämä ei sulje pois saman tuotteen
   hankkimista toisella tarjouksella. **Extra outlay** arvottaa vain erotuksen
   ostajan luovuttaman tuotteen yksityisellä myyntiarvolla kitka mukaan
   lukien ja jakaa sen kaikkien kelpuutettujen ostojen vastaavalla arvolla.
3. Kolmella seuraavalla kierroksella tarkistettiin, maksettiinko samalla
   tuotteella toiselle kumppanille eri tuotteesta kuin alkuperäinen
   vastike. Tämä ei tarkoita välttämättä uutta tuttavuutta, eikä yksittäisten
   tavarayksiköiden alkuperää tunneta. Yksi maksu voi liittyä useaan ostoon.
   Kullekin ostolle tehtiin erillinen poistokoe juuri ennen maksua:
   poistettiin vain muistista johtunut vielä käytettävissä oleva lisä.
   Muut toteutuneet kaupat säilytettiin eikä vastiketta palautettu.

## Kuinka paljon varautumista havaittiin?

Kaikki otokset ja ajot yhdistetty lukumääristä. Ostorivejä ei tule
tulkita riippumattomiksi henkilöiksi tai siemeniksi.

| Mittari | g0–g7 | g8–g29 |
|---|---:|---:|
| Kelpuutetut varasto-ostot | 167 102 | 496 928 |
| Maksumuisti kasvatti ostoa | 6 737 (4,03 %) | 9 062 (1,82 %) |
| Valittu tarjous katosi | 257 (0,154 %) | 339 (0,068 %) |
| Katosi ja toinen tuote jäi mahdolliseksi | 248 (0,148 %) | 316 (0,064 %) |
| Lisämäärän osuus kelpuutettujen hankintojen arvosta | 0,118 % | 0,078 % |
| Tuotetta käytettiin myöhemmin maksuun, osuus kasvaneista ostoista | 1 545 (22,9 %) | 1 678 (18,5 %) |
| Ilman lisämäärää alkuperäistä kauppaa olisi pitänyt pienentää tai vaihtaa | 48 | 28 |
| Ilman lisämäärää mikään maksu ei onnistunut | 1 | 0 |

Ainoa ratkaiseva lisäerä oli g6, ostokierros 156, siemen 2063,
kerroin 0,50. Tässä tapauksessa ei säilynyt toisen tuotteen tarjousta
tiukassa testissä. Tiukan ehdon täyttäneistä 248 harvinaisen tuotteen
ostosta 72 liittyi myöhempään maksuun, mutta yhdessäkään juuri lisäerä
ei ollut korvaamaton. Yksittäinen havainto ei osoita elintason menetystä.

Aiemmin maksuna käytettyihin tuotteisiin rajattuna maksuhistoria vaikutti
22,24 %:iin harvinaisten ja 7,95 %:iin muiden kelpuutetuista ostoista.
Harvinaisilla maksukäyttöä seurasi 22,93 %:ssa kasvaneista ostoista,
mutta **38,93 %:ssa** niistä aiemmin maksuna käytettyjen tuotteiden ostoista,
joiden määrä ei muuttunut. Ryhmät eivät ole vertailukelpoisia esimerkiksi
varaston, hinnan tai aktiivisuuden suhteen. Tätä ei voi tulkita lisäoston
haitaksi. Se osoittaa, ettei korkea myöhemmän käytön osuus yksin riitä
todisteeksi ennakoinnin onnistumisesta.

**g0**: 932 / 17 557 eli 5,31 % ostoista kasvoi, lisäarvo-osuus oli
0,296 %. Tiukka ehto täyttyi 29 kertaa. Tuotetta käytettiin myöhemmin
maksuun 220 kasvaneen oston yhteydessä, lisäerä ei ollut ratkaiseva.
g0–g2:n vastaava kasvuosuus oli 5,39 % ja arvo-osuus 0,213 %.

## Aika ja standardointi

Harvinaisten tuotteiden tulokset. Agenttiosuuksissa neljä 3 000 agentin
ajohavaintoa per kierros; saman siemenen parit eivät ole uusia populaatioita.

| Ostohetki | Enemmän ostaneita väestöstä | Tiukka ehto väestöstä | Kasvaneita ostoista | Lisäerän arvo-osuus | Myöhempi maksu kasvaneista |
|---|---:|---:|---:|---:|---:|
| 46 | 13,03 % | 0,47 % | 4,48 % | 0,199 % | 15,6 % |
| 156 | 10,55 % | 0,60 % | 4,94 % | 0,189 % | 25,8 % |
| 306 | 8,93 % | 0,39 % | 3,46 % | 0,100 % | 27,5 % |
| 496 | 8,91 % | 0,42 % | 3,30 % | 0,105 % | 26,0 % |

Kierroksella 496 harvinaisten tuotteiden lisäostoja teki yhteensä
1 069 / 12 000 agenttihavaintoa (235–299 / 3 000 ajosta riippuen).
Näistä 231 teki useita lisäostoja. Tiukan ehdon täytti 50 / 12 000
(8–19 per ajo), g0:lla 5 / 12 000. Muilla 22 tuotteella vastaavasti
1 340 ja 50. Harvinaisten etu ostokertaa kohti ei tarkoita enemmistöä
väestöstä. Alku- ja loppuotoksen välillä lisäostoja tekevien osuus laski
kaikissa ajoissa. g0 yksin oli lähellä samaa tasoa (1,59 → 1,56 %).

| Siemen / kerroin | Kasvaneet harvinaiset ostot | Arvo-osuus | Myöhempi käyttö | Tiukka ehto, kpl |
|---|---:|---:|---:|---:|
| 2063 / 0,50 | 4,16 % | 0,110 % | 23,9 % | 72 |
| 2063 / 0,75 | 4,04 % | 0,136 % | 21,7 % | 59 |
| 2081 / 0,50 | 3,91 % | 0,102 % | 22,0 % | 52 |
| 2081 / 0,75 | 4,01 % | 0,120 % | 24,3 % | 65 |

Kerroin 0,50 → 0,75: lisäoston osuus 4,04 → 4,02 %, tiukan ehdon
tapaukset 124 → 124 ja myöhempi käyttö 22,95 → 22,92 %. Arvo-osuus
nousi molemmilla siemenillä, yhdistettynä 0,106 → 0,128 %. Kahden siemenen
pohjalta ei ole näyttöä laajemmasta ennakoivasta omaksumisesta.

## Johtopäätös

Kierroksilla 496–500 harvinaiset muodostivat 3 210 / 5 655 eli 56,8 %
ratkaisevista viimeaikaisten varastojen maksuista mutta vain 24 719 /
99 314 eli 24,9 % kaikista kulutusmaksuista. Ensimmäinen luku koskee
kokonaista viimeaikaista varastopositiota, jälkimmäinen maksukertoja.
Kumpikaan ei ole todiste ostomotiivista. Varasto voi syntyä tavallisen
välityksen sivutuotteena ja silti olla arvokas maksuväline.

Näyttö tukee maksuhistoriaan reagoivaa varastointia, ei laajaa tietoista
varautumista maksuvälinepulaan. Yhden kanavan poisto ei mittaa muissa
muuttujissa säilynyttä maksukokemusta, tekemättä jääneitä tarjouksia,
pitkän aikavälin vakuutusarvoa eikä nettotuottoa. Seuraava koe ilman
sääntömuutoksia: verrataan samassa päätöstilassa samanarvoisia vaihtoehtoja
pidemmässä seurannassa ja tutkitaan, ennustaako itse koettu aiempi
korvaamattomuus lisähankintaa paremmin kuin pelkkä hyväksyntämäärä.
Arvotetaan myös menetetty vaihtoehto, omavalmistus ja pilaantuminen.

[Jatkotutkimus: korvaamattomuuden ennustearvo](PAYMENT_NECESSITY.md)
erottaa olemassa olevan varaston hyödyllisyyden ja uuden erän nettohyödyn.

## Toisto

[Kierrosten ja kauppojen tarkistus](scripts/anticipatory_payments.py)
käytti samaa erillistä tutkimuskirjastoa kuin alkuperäiset ajot. Kaikkien
16 uusinnan kierrosmittarit täsmäsivät. Päätöskierros ajettiin myös
uudelleen eräseurantaa varten ja jokainen kauppa tarkistettiin; kierroksella
500 verrattiin tallennettuja tilataulukoita. Ostajalaskenta tarkisti
tuotekohtaiset lukumäärät samoiksi. [Aineisto](experiment_results/anticipatory_payments.json),
[ostajat](experiment_results/anticipatory_buyers.json), [kooste](experiment_results/anticipatory_summary.json)
ja [testit](experiment_results/liquidity_dashboard_tests.xml).

Käytä [tutkimusympäristöä](TRANSPARENCY_TRIAL.md), [alkuperäisiä aineistoja ja
maksuikkunoita](STANDARDIZATION_COMPARISON.md). Ensimmäiset kaksi komentoa
jatkavat kesken jäänyttä aineistoa. Valitse uudet tulosnimet kokonaan
uuteen laskentaan. Kaksi viimeistä vaihetta eivät vaadi uusinta-ajoa.

```powershell
$root = 'runs/standardization_3000_30_100_500_2063_2081'
$orders = 'experiment_results/anticipatory_payments.json'
$buyers = 'experiment_results/anticipatory_buyers.json'
& $py -u -m scripts.anticipatory_payments $root $orders
& $py -u -m scripts.anticipatory_payments $root $buyers --buyers-for $orders
& $py -m scripts.publish_liquidity $root --orders $orders --buyers $buyers
& $py -m scripts.export_payment_dashboard experiment_results/payment_dashboard.html "$root/2063_control" "$root/2063_strength" "$root/2081_control" "$root/2081_strength"
```

[Julkaisija](scripts/publish_liquidity.py) lisää kunkin ajon viereen
`payment_audit.json`-tiedoston, ei muuta alkuperäisiä mittareita tai
tallenteita. Dashboard tarkistaa asetukset ja mittarilokin tiivisteen.
Muilla ajoilla ilman varmennettua uusintaa näkyy kiertopiste, ei
kuvitteellisia maksuhavaintoja. [Offline-vienti](scripts/export_payment_dashboard.py)
tallentaa vertailun yhdeksi paikalliseksi HTML-tiedostoksi.
