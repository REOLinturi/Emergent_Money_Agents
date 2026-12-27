# Montako vaihtoa, montako käyttäjää? | 27.12.2026

[Vuodenvaihteen vertailu](GPU_YEAR_END.md) | [Rahareitit](GPU_MONEY.md) |
[Vaihtosarjan jäljitys ja kontrollikoe](GPU_SETTLEMENT_DIAGNOSIS.md)

Tämä on jälkikäteinen vianetsintä ja lisäanalyysi. Se ei ole uusi peruste valita
siemeniä, muuttaa kokeiden sääntöjä tai tulkita kaikkia pitkiä vuoroja virheiksi.

## Miksi koe voi katketa?

Kannettavan 20 000 / 100 / 100, siemen 2162, pysähtyi vuoron varastovaiheessa
kierroksella 247. Valmiina oli 246 kierrosta, ei vielä ensimmäistä 500:n
tilatallennetta. Tila [-1, 9987, 1] tarkoittaa, että 10 000 ehdokkaan jälkeen
oli vielä ehdokas: 9 987 hyväksyntää, 1 vanhentunut havainto ja 12 muuta
hylkäystä. Se ei ole lukon aikakatkaisu. Viimeistä päivää ei hyväksytä.
Saman siemenen GPU-aikataulu ei toista täsmälleen samoja kauppoja.
Ei uusintaa korvaavana aineistona.

Erillinen rajattu diagnoosi, sama kokoonpano ja siemen, 320 kierrosta:
kynnys 1 500 yritystä, 7 vuoroa sen yläpuolella, 20 097 yritystä ja 19 744
toteumaa. Kaikki olivat varastovaiheessa. Ei yhtään toistunutta rajan ylitystä,
ei saldo- tai vaihtosuhde-eroa eikä välittömään yksityiseen arvoon laskettua
negatiivista kauppaa näissä vuoroissa. Päivän 247 pisin vuoro oli tällä kertaa
eri agentin, 2 313 yritystä. Diagnoosi ei todista alkuperäistä syytä.

Pisimmässä vuorossa (päivä 107) 4 501 vaihdosta 2 199 kertaa yritysten
väliset hylkäykset sivuuttaen esiintyi kahden peräkkäisen toteuman kuvio:
g58 vastaan g0 ja g0 vastaan g85 tai g97 **saman** kumppanin kanssa.
Ei yhtään tavaraparin välitöntä käänteistä kauppaa saman kumppanin kanssa.
Kumppanin g0:n varastoraja oli noin 760, oma tarve 3,55. Toistuva
g0-hankinta oli noin 747 yksikköä. Yhteensä näissä kohdissa saatiin
1 448 314 g0-yksikköä, luovutettiin takaisin bruttona 1 470 229 ja molempien
g0-siirtosuuntien kitkaan jäi noin 22 663 eli 0,77 % niiden yhteisestä
bruttomäärästä. Paluu ei välttämättä käyttänyt samaa erää. Prosentti ei ole
koko kaupan TCE eikä hukkaan menevän ajan osuus.

Suoran Z vastaan X -vaihdon hintaväli oli näissä 2 199 tapauksessa avoin.
Alaraja on vastapuolen X-myyntiraja jaettuna sen Z-ostorajalla ja
X-siirtokertoimella; yläraja on oma X-ostoraja kertaa Z-siirtokerroin
jaettuna omalla Z-myyntirajalla. Tarkistus käyttää paketin jäädytettyjä
arvoja ja ytimen nimittäjäsuojaa. Se ei ratkaise eräkokoa, ostotavoitetta,
samanaikaista saatavuutta, pisteytystä eikä tulevia kauppoja. Ei siksi ole
näyttöä, että suora vaihto olisi ollut mahdollista toteuttaa tai molemmille
parempi. Pienellä välivarastolla tuotettu ositus on uskottava selitys erittäin
pitkiin vuoroihin, ei osoitus rajattomasta rahankysynnästä.

## Välittäminen vai maksukertojen pilkkoutuminen?

Aineisto: kolme ensimmäistä ehjää kannettavan sarjaa, 101–3 000. Sama
ja eri tarkoittavat vastapuolta, kun omassa **varastovuorossa** kaksi
peräkkäistä hyväksyttyä vaihtoa muodostavat Z → Y → X; kaikki kolme tuotetta
ovat eri. Kyseessä on saman tuotteen tunnistus, ei tavaraerän seuraaminen.
Henkilö lasketaan keskukseksi kerran per päivä, välituote ja sarjatyyppi.
Osuuksien nimittäjät ovat vastaava määrä kaikkien tuotteiden yli. Toistot
eivät edellytä täsmälleen samaa kumppania eri sarjoissa. Eri tuotteen
keskukset eivät ole eri henkilöitä, eikä henkilöpäiviä pidä laskea henkilöiksi.

| Siemen / väestö | g0: saman kauppakumppanin sarjoista | g0: saman tyypin keskuksista | kertoja / g0-keskus | g0: eri kumppanien sarjoista | g0: eri tyypin keskuksista |
|---|---:|---:|---:|---:|---:|
| 2161 / 10k | 15,51 % | 0,89 % | 39,80 | 1,03 % | 0,68 % |
| 2161 / 20k | 14,53 % | 0,90 % | 38,18 | 1,01 % | 0,68 % |
| 2162 / 10k | 13,92 % | 0,92 % | 35,63 | 1,08 % | 0,69 % |

Esim. 20k:ssa 547 674 saman kumppanin g0-sarjaa ja 14 344 keskusta,
mutta **1 394 831** eri kumppanien g0-sarjaa ja 700 302 keskusta.
Saman kumppanin toistot ovat runsaita, mutta eivät enemmistö g0:n
kolmen tuotteen sarjoista. Eri kumppanien ketjuja on kaikilla tuotteilla
paljon enemmän. g0:n osuus suorista kulutusmaksuista on 0,47 % ja
yksityisestä maksuarvosta vain 0,0028 %. Alkuperäisten g0–g24 osuus
tunnistetun maksureitin aika-arvosta on 0,0058 %. Eri mittareilla on eri
nimittäjät; pieni alaraja ei todista maksukäytön puuttumista.
Lisäanalyysi ei muuta varsinaista mittaria. Se hyvittää ennestään sekä
omalla vuorolla saadun tavaran että mahdolliset paluut ennen alarajan laskua.

Tarkista tulevilla siemenillä suunnasta riippumatta kolme asiaa:
kasvaako saman kumppanin sarjojen määrä vain yhtä keskusta kohti,
kasvaako peitto eri kumppaneilla, ja näkyykö vastaava kasvu myös
maksureitin arvossa. Älä korvaa keskeytynyttä paria uusinnalla.

## Mitä jos molemmat sarjatyypit lasketaan mukaan?

Neljä ensimmäistä varmennettua täyttä sarjaa, kierrokset 101–3 000.
Luvut koskevat g0:aa. Tapahtuma on aina kahden peräkkäisen toteutuneen
varastokaupan muodostama kolmen eri tuotteen sarja, paitsi viimeisessä
sarakkeessa, joka mittaa suoran kulutusoston maksuyhteyttä.

| Siemen / väestö | Kaikista sarjoista | Kaikista keskuksista | Eri kumppanien keskuksista | Kpl / keskus, sama | Kpl / keskus, eri | Maksuyhteyksistä |
|:--|--:|--:|--:|--:|--:|--:|
| 2161 / 10k | 1,424 % | 0,679 % | 0,676 % | 39,80 | 2,04 | 0,541 % |
| 2161 / 20k | 1,367 % | 0,686 % | 0,683 % | 38,18 | 1,99 | 0,509 % |
| 2162 / 10k | 1,461 % | 0,697 % | 0,693 % | 35,63 | 2,11 | 0,529 % |
| 2163 / 10k | 1,382 % | 0,677 % | 0,674 % | 38,46 | 2,03 | 0,539 % |

Ensimmäinen osuus on (sama + eri) / (sama + eri kaikilla tuotteilla),
ei kahden prosenttiluvun keskiarvo. Toinen käyttää samaa laskua laskien
yhden aloitteentekijän kerran **tuotetta, päivää ja tyyppiä** kohden.
Henkilö voi olla saman päivän molemmissa tyypeissä. Näistä ei saa
erillisten ihmisten määrää. Viimeisessä jakaja on kaikilla tuotteilla
yhteensä havaittujen maksaja–vastaanottaja–tuote–päivien määrä.

Toistot selittävät huomattavan osan g0:n näkyvyydestä lukumäärissä.
Niiden poistaminen välitapahtumien tunnusluvusta ei kuitenkaan ole sama
kuin ostokäyttäytymisen muuttaminen. Ensisijaista maksureitin aika-arvoa
ei oikaista tällä luvulla: se käyttää jo eri, palautukset hyvittävää laskentaa.
Tilannekuvan saa [parivertailun](GPU_YEAR_END.md) HTML-raporttiin myös
lyhyemmissä jaksoissa. Nämä ovat toteutuneiden vaihtojen kuvauksia.

## Toisto

Valmiin postin luku ei käytä GPU:ta eikä kirjoita postiin. Korvaa polku ja
tunnus omalla varmennetulla aineistolla, anna uusi tulosnimi.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.gpu_turn_breadth --box tmp/gpu_exchange_box --job laptop-020k-m2161 --out experiment_results/breadth_20k_2161.json
& $py -m pytest -q tests/test_gpu_turn_breadth.py tests/test_gpu_long_turn.py
~~~

Erillinen GPU-diagnoosi vain, jos GPU on vapaa ja lupa voimassa. Käytä
samaa käynnistysympäristöä, varmennettua natiiviversiota, PYTHONPATH- ja
CUDA-asetuksia kuin [G60-ajossa](GPU_TOWER_START.md). Työhakemiston
runs/ on oltava olemassa. Työkalu käyttää Idle-prioriteettia Windowsissa,
laskentalukkoa, rajattua AwakeGuardia ja samaa Verify-tarkistetta.
Ei mittaa nopeutta, ei jatka vanhaa ajoa eikä kelpaa koepariin.

~~~powershell
& $py -m scripts.gpu_long_turn --population 128 --seed 2162 --days 12 --threshold 2 --output runs/diag_128_turns_new
& $py -m scripts.gpu_long_turn --population 20000 --seed 2162 --days 320 --threshold 1500 --output runs/diag_20k_turns_new
~~~

Tarkistin käyttää jo kerättävää maksuhavainnoijan lokia. Se lukee ryhmän
jälkeen yritysmäärät, täsmäyttää hyväksynnät ja vanhentuneet tiedot sekä
kokoaa aloitteentekijän 100 saldoa täsmällisessä kauppajärjestyksessä.
Suoraan kulutettu erä ei tule varastoon. Ensimmäinen versio ei rekonstruoinut
kumppanien saldoja ja tallensi vain vähintään 4 000 yrityksen vuorot. Versio 3
tallentaa valituista vähintään 1 500 yrityksen vuoroista myös ryhmän niiden
muiden ostajien toteutumat, jotka muuttavat tarkasteltavien kumppanien saldoja.
Aineisto on paikallisessa NPZ-tiedostossa. Älä julkaise näitä tai
vuorokohtaisia lokeja. Epäonnistuneen vuoron jälkeen laskenta keskeytetään.
Ensimmäisessä pienessä tarkistuksessa 1 966 vuorosta löytyi 84 722 toteumaa;
saldot täsmäsivät. Sama siemen ei takaa samoja lukumääriä.
