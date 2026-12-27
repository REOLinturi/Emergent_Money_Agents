# Miksi yksi varastovuoro voi ylittää 10 000 yritystä?

[Vuodenvaihteen vertailu](GPU_YEAR_END.md) | [Maksut ja toistot](GPU_TURN_BREADTH.md)

Tämä on vuoden 2026 G60-kokeiden jälkikäteinen vianetsintä. Ei päätösmuutosta,
uutta vertailusiementä, mittausrajan nostoa eikä luvanvaraista tuotantoajoa.
Keskeytynyt koe ei muutu hyväksytyksi tällä menettelyllä.

## Mitä todella havaittiin?

Kannettavan 20 000 / 100 / 100, G60 Both, 8 sivua, leveys 512, Money:

| Siemen | Valmiita kierroksia | Katkennut kierros | Varastovuoron tila | Hyväksyttyjä | Vanhentuneita | Muita hylkäyksiä |
|:--|--:|--:|:--|--:|--:|--:|
| 2162 | 246 | 247 | -1 | 9 987 | 1 | 12 |
| 2163 | 2 614 | 2 615 | -1 | 9 956 | 4 | 40 |

Tila -1: 10 000 yritystä yhdessä vuorossa ja edelleen ehdokas. Se ei
tarkoita lukon odotusta (-3), numeerista kirjausvirhettä (-2) eikä
10 000 erillistä kumppania. Viimeistä päivää ei hyväksytty. Tornin
ensimmäinen mittaroitu 100k / 2161 ilmoitti katkoksen 101 valmiin päivän
jälkeen. Pelkkä keskeytysviesti ei sisällä syytä. Ensimmäinen 100k ilman
uutta rahamittaria valmistui normaalisti.

Kumpikaan kannettavan alkuperäinen katkos ei säilyttänyt koko kesken
jääneen vuoron tapahtumajälkeä. Uusinnassa jo ensimmäinen kierros voi
poiketa lukitusjärjestyksen vuoksi. Siemenen 2163 erillinen diagnoosi
tallenteesta 2500 päiville 2501–2630 antoi heti 1 462 297 hyväksyntää
alkuperäisten 1 462 101 sijaan. Yhdeksässä vähintään 1 200 yrityksen
vuorossa 16 980 hyväksyntää, ei negatiivista välitöntä hyötyä kummallakaan
osapuolella. Pisin: 4 793 yritystä päivänä 2576. Siinä 2 337 saman
kumppanin Z → Y → X -sarjaa. Kaikissa suoran parin aiempi yritys toiseen
vastapuoleen oli törmännyt vastaanottotilaan. Sama koski 2162:n ensimmäisen
diagnoosin päivän 107 kaikkia 2 199 sarjaa. Nämä eivät ole itsenäisiä havaintoja.

Lisädiagnoosissa 2162 alusta päivään 320 tutkittiin 38 914 vähintään 500
yrityksen vuoroa. Suoran kulutuksen vuoroja 386; taulukko kuvaa varastovaihetta:

| Yrityksiä | Vuoroja | Saman kumppanin sarjoja | Niitä edelsi suoran parin tilahylkäys muualla | Vuoroja joissa tällainen havainto |
|:--|--:|--:|--:|--:|
| 500–999 | 38 096 | 32 703 | 29 091 | 1 285 |
| 1 000–1 499 | 424 | 7 349 | 5 292 | 39 |
| vähintään 1 500 | 8 | 9 215 | 9 213 | 7 |

Yhteensä 43 596 / 49 267 (88,5 %) valittujen vuorojen sarjoista.
**Ei osuus kaikesta kaupasta, agenteista, vuoroista eikä rahasta.**
Yksi hylkäys voi edeltää tuhansia saman vuoron kauppoja. Ei tietoa
tämän mekanismin vaikutuksesta elintasoon tai muista toistuvista reiteistä
lyhyemmissä vuoroissa.

## Kaksi eri mekanismia

1. **Määräraja on vastapuolikohtainen, hylkäys ei ole.** GPU:n
   [inventory.cu](scripts/parallel_lab/inventory.cu) käyttää rivejä
   hankittavan tuotteen mukaan. Kun tarjous epäonnistuu esimerkiksi toisen
   kauppiaan vastaanottotilaan (koodi 3 tai 4), samalla tuotteella maksaminen
   saman tuotteen hankkimiseksi estyy loppuvuoroksi myös muilla kumppaneilla.
   Kyse ei ole kaikkien tuotteiden kiellosta. Vanhentunut havainto (7) ei ole
   tällainen kielto. [Rustin sarjallisessa korissa](native/legacy_search/src/lib.rs)
   tavallisen määrähylkäyksen avain on myös (need_good, offer_good), ei
   kumppani. Erityiset kirjaus- ja takaisinostotapaukset käsitellään erikseen.
   Kyse ei siis ole vain GPU:n rinnakkaisuudesta.
2. **Yksittäisen kaupan järjestys ei optimoi koko ostoskoria.** A haluaa X:ää
   ja sillä on Z:aa. Kun se maksaa Y:llä ja ostaa samalta B:ltä Y:tä takaisin
   Z:lla, pieni Y:n vastaanottotila vapautuu aina uudelleen. X kulkee nettona
   B:ltä A:lle, Z päinvastoin, Y:tä häviää kitkaan. Kaksi peräkkäistä vaihtoa
   eivät ole saman tavaraparin peilikauppoja. Kumpikin osapuoli voi saada
   molemmissa välitöntä koettua hyötyä. Jo kahden ehdot täyttävän tarjouksen
   pistejärjestys voi toistaa tämän ilman mitään aiempaa hylkäystä.

## Eristetty koe

Yksi omistaja, yksi vastapuoli, tarvittaessa toinen vastaehdokas.
100 tuotepaikkaa ja 100 tuttavapaikkaa kuten ytimessä, vain kolme tavaraa
ja kyseiset tarjoukset aktiivisia **ainoastaan tässä keinotekoisessa testissä**.
Ei väestöä, oppimista, uutta päivää eikä muita samanaikaisia säikeistöjä
muuttamassa saldoja. Arvot on pyöristetty ja valittu ilmiön rajaamiseen;
ei kopio alkuperäisestä vuorosta. X = g85, Y = g0, Z = g58.
Sama ohjelma tarkistaa kaikki 4 asetelmaa × 2 avausta × 7 varastorajaa.
Kaikki 56 tuottivat samat yritykset, saldot ja havainnot ytimen perus-
ja välimuistiversiolla, eikä negatiivista välitöntä hyötyä havaittu.
Kaikki 56 yrityslokin tiivistettä täsmäsivät myös toisessa suorituksessa.

A:lla 22 749 ja B:llä 3,55 yksikköä Y:tä. Taulukossa yritysmäärät:

| B:n Y-raja | A ja B | Kolmas ei mahdu portista | Kolmas mahtuu, erä ei riitä | Vain A ja B, välikaupat pisteissä ensin |
|--:|--:|--:|--:|--:|
| 100 | 1 | 1 | katkos | katkos |
| 200 | 1 | 1 | katkos | katkos |
| 400 | 1 | 1 | 7 880 | 7 882 |
| 760 | 1 | 1 | 4 412 | 4 416 |
| 1 500 | 1 | 1 | 2 578 | 2 582 |
| 3 000 | 1 | 1 | 1 688 | 1 692 |
| 10 000 | 1 | 1 | 1 160 | 1 162 |

Toisen ja kolmannen tulossarakkeen ainoa muutos on kolmannen kauppiaan
Z-alkuvarasto 11 → 10, kun raja on 12. Kahden yksikön vapaa tila päästää
korkeimman tarjouksen pisteytykseen. Se riittää vain 0,159 X-yksikköön,
alle minimierän 0,5. Jos vapaa tila on yksi, tarjous karsiutuu ennen
pisteytystä eikä sulje A:n ja B:n suoraa vaihtoa. Rajalla 760 A saa
suorassa vertailussa 360 011 X:ää ja tilahylkäyksen jälkeen 164 485.
Loppusaldot, vastikkeet ja kitka muuttuvat. Tämä ei ole hyvinvointimittari.

Kun A aloittaa vain 71 ja B 98 Y-yksiköllä, pieni yhteisvarasto kuluu
nopeammin: jälkimmäisten sarakkeiden luvut 391 ja 395 kaikilla rajoilla.
Pelkkä varastorajan nosto ei siis ole yleinen ratkaisu. Neljännessä
sarakkeessa muutetaan hintajärjestystä usealla arvolla eikä eristetä
yhden hinnan vaikutusta. Hankintalupaus tai yhden kaupan hyöty ei ole
lupaus tulevan vaihdon onnistumisesta.

## Voiko suoran vaihdon oikeasti tehdä?

Uudessa, erillisessä mittauksessa tallensimme myös muiden samassa ryhmässä
asioivien ostajien toteutuneet muutokset tarkasteltavien kumppanien
varastoihin. Vastapuolen lukon sisällä annettu kuittinumero määrää tapahtumien
järjestyksen. Kukin tarkistus alkaa ryhmän avaussaldoista. Se pitää erillään
aloitteentekijän tarjouksista ja paikallisista tarkistuksista päivitetyn
näkymän ja kumppanin todellisen varaston. Jälkimmäistä ei anneta agentille.
Ytimen hinnat ovat kiinteät vuoron ajan. Vain onnistunut kauppa muuttaa
saldoja. Kun Z → Y ja Y → X ovat peräkkäiset toteumat ja X on eri tuote
kuin Z tai Y, ensimmäinen ei muuta X-tavoitetta. Käytämme toisen vaihdon
tavoitemäärää molemmissa tarkistuksissa. Suoran vaihdon kokeessa ohitetaan
vain aiempi tuoteparin kielto; eräkoko, rajoitteet, hintaväli, kitka ja
pyöristys tarkistetaan. Pistevertailu on tiukka, ei tasapelitulkintaa.

| Uusinta, eri polku kuin edellä | 2162, 1–320 | 2163, 2501–2630 |
|:--|--:|--:|
| Valitut varastovuorot, vähintään 1 500 yritystä | 5 | 1 |
| Omat toteumat / muut saldoihin vaikuttavat kaupat | 8 943 / 752 | 3 603 / 111 |
| Saman kumppanin Z → Y → X -sarjat | 3 109 | 2 177 |
| Ennen Y:n hankintaa suora Z → X sallisi jonkin erän molemmissa näkymissä | 3 109 | 2 162 |
| Todellinen suora erä riittäisi vähintään myöhemmin saatuun X-määrään | 3 107 | 1 298 |
| Suora mahdollinen molemmissa ja pisteiltään parempi kuin ensimmäinen vaihto | 1 195 | 2 162 |
| Edellinen ehto sekä aiempi tilahylkäys eri kumppanilla | 1 194 | 1 298 |
| Y:n hankinnan jälkeen molemmissa mahdollinen ja parempi kuin toinen vaihto | 3 107 | 420 |

Kaikki tarkastetut yrityskoodit, toteumamäärät, pisteet sekä omat ja
kumppanien loppusaldot täsmäsivät. Ensimmäisen aineiston yhdessä sarjassa
parempi suora vaihtoehto oli aikaisemmin estynyt saman kumppanin kanssa:
puskurin jälkeen määrä oli 0,448, vaikka myöhemmin tilaa oli taas.
Kypsän talouden vuoro on päivältä 2595. Sen toistuva ketju
g60 → g0 → g50 → g91 antaa kaksi osittain päällekkäistä sarjaa.
Yksi puuttuva vaihtoehto voi vaikuttaa koko loppuvuoroon; lukuja ei saa
laskea yhteen menetettynä määränä tai hyötynä. Parempi kuin yksi toteuma
ei myöskään tarkoita parasta kaikista tarjouksista. Mitään useamman
kaupan vaihtoehtoista loppusaldoa tai elintasovaikutusta ei tästä päätellä.

**Jatkokokeen rajaus, ei tämän sarjan päätössääntö:** testaa ensin, onko
toisen kauppiaan vastaanottotila mielekäs peruste sulkea sama tarjous
muilta. Luonteva vastakoe muistaisi hylkäyksen vain kyseisen vastapuolen
ja tavaraparin osalta ja arvioisi tilanteen uudelleen, kun havaittu rajoite
muuttuu. Vaikutus välikaupan pistejärjestykseen on eri kysymys. Älä tee
muutosta kesken G60-verrokkien, kierrä turvarajaa tai valitse onnistuneita
uusintoja keskeytyneiden tilalle.

## Näkyikö ennen keskeytystä varoitusmerkki?

Jälkikäteen valittu raja, ei päätössääntö. Kierroksesta 101 alkaen
tarkastetaan päivän pisin vuoro molemmista vaiheista. Yksi päivä voi antaa
enintään yhden merkin kullekin rajalle. Aineisto: kannettava, täydet
10k-siemenet 2161–2164, täysi 20k/2161 ja 20k/2162–2163 vain hyväksytyn
etuliitteen osalta. Yhteensä 17 160 päivää. Ei muita uusintoja eikä
tornihavaintoja. Nämä eivät ole toisistaan riippumattomia koetilanteita.

| Vuoron yrityksiä vähintään | Merkkipäiviä | Katkos seuraavana päivänä | Katkos 1–2 päivässä | Ei katkosta 1–2 päivässä |
|---|---:|---:|---:|---:|
| 1 500 | 160 | 1 | 2 | 158 |
| 3 000 | 34 | 1 | 2 | 32 |
| 5 000 | 8 | 0 | 0 | 8 |

Kaksi tapausta: 3 319 yritystä päivänä 246, katkos 247. Toisessa ajossa
3 427 yritystä päivänä 2613, seuraavan päivän huippu **770**, katkos 2615.
Yhdestäkään näistä huippuluvuista ei tiedetä, oliko kyse myöhemmin
rajan saavuttaneesta agentista, samasta tuotteesta tai edes samasta
päätösvaiheesta. Viimeistä puutteellista päivää ei lasketa tavalliseksi
päiväksi. Jos jatkoa ei tunneta koko määräajalta eikä yritysrajan
ylitystä havaittu, merkkiä ei luokitella vääräksi hälytykseksi.
Yhden ja viiden päivän ikkunoissa suunta on sama. **Rajoja ei pidä käyttää
automaattipysäytykseen.** Halvempi diagnostinen vaihtoehto on säilyttää
itse vikatapahtuman tiedot suojatusti niiden syntyhetkellä.

### Keskeytyksen paikallinen tarkistus

Uusi [lukija](scripts/gpu_turn_risk.py) on erillinen, vain päättyneille
G60 Money -kokeille tarkoitettu tarkistin. Python 3.11:n vakiokirjasto;
ei GPU:ta, verkkoa tai laskentakoodin päivitystä. Käytä tarkistettua
tutkimushaaran työkopiota, ei käynnissä olevaa laskentakansiota.
Anna omalta levyltä valittujen ajojen absoluuttiset kansiot ja uusi
tulosnimi. Esimerkiksi:

~~~powershell
python -m scripts.gpu_turn_risk --run $runA --run $runB --out tmp/paikallinen-vuorotarkistus.json
~~~

Käytä yhdelle ajolle vain yhtä --run-valintaa. Tulos **ei ole postivastaus**
eikä oikeuta uusintaan. Pidä se paikallisena. Työkalu vertaa progress.json-,
days.jsonl- ja money.jsonl-kirjauksia. Jos ne eivät täsmää, se pysähtyy.
Pelkkä interruption tai huippuluku ei ole syy. Käytä keskeytyksen
luokittelussa vain kenttää settlement_rejection: -1 on yritysraja, -2
kirjausongelma, -3 lukon aikakatkaisu, -10 suorittamatta jäänyt vaihe
(ei itsessään aiheuttaja). Näyte sisältää enintään kymmenen negatiivista
tilaa; truncated kertoo, jos osaa ei tunneta. Puuttuva näyttö tai pelkät
suorittamattomat vaiheet jättävät syyn avoimeksi. Tuloste ei sisällä
aloittajien tunnuksia, lähdepolkuja, ajon nimiä tai vapaata virhetekstiä.

## Toisto

Käytä [tarkistettua GPU-ympäristöä](GPU_TOWER_START.md), vain yhtä
laskentatehtävää kerrallaan. Diagnoosi ei jatka eikä korvaa yhtään sarjaa.
Käytä uusia nimiä; säilytä vuorot, kuittinumerot ja NPZ paikallisina.

~~~powershell
& $py -m scripts.gpu_dyad_probe --output experiment_results/dyad-new.json
& $py -m scripts.gpu_long_turn --population 20000 --seed 2162 --days 320 --threshold 1500 --output runs/diag-new
& $py -m scripts.gpu_long_turn --population 20000 --seed 2163 --from-run gpu20_money_routes_2163 --from-day 2500 --days 130 --threshold 1200 --output runs/diag-restore-new
& $py -m scripts.gpu_turn_summary --turns runs/diag-new/turns.jsonl --out experiment_results/turns-new.json
$files = @(Get-ChildItem runs/diag-new -File -Filter 'day*-1.npz' | ForEach-Object { $_.FullName })
if ($files.Count) { & $py -m scripts.gpu_bridge_replay --out experiment_results/bridges-new.json @files }
~~~

Laajemman otoksen vastaava kynnys on 500. Kooste lukee valmiita
diagnooseja (versio 2 tai 3); saldojen toisto edellyttää version 3 NPZ:aa.
Älä yhdistä eri diagnooseja toisiinsa tai lisää niitä koeparitauluun.
