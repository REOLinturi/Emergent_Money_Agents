# Tornin 50 000:n ja 100 000:n erilliskokeet

29.12.2026 · [Säännöt](GPU_PROPOSAL_LIMIT.md) · [Määritelmät](GPU_MONEY.md) · [Alkuperäinen ohjelma](GPU_YEAR_END.md)

**Väestön kaksinkertaistaminen ei tässä parissa nostanut elintasoa eikä
alkuperäisten harvinaisten tavaroiden osuutta maksukierrosta.** Kummassakin
taloudessa muutamat alun perin suuren kysynnän tuotteet nousivat maksureittien
kärkeen. Juuri silloin niitä kulutettiin usein vähän. Saman tuotteen maksukierto
oli yleensä vahvistunut jo ennen kuin se siirtyi vähän kulutettujen joukkoon.

Vertailussa on **yksi** samaa versiota käyttävä pari, siemen 2161.
Se ei kerro, että väestövaikutus olisi nolla. Saman siemenen eri väestöt
tai GPU:n suoritukset eivät ole samoja agenttihistorioita. Molemmissa
100 tuotetta, 100 suunnattua tuttavapaikkaa, G60 Both, 8 sivua ja
enintään 512 aloitteentekijää ryhmässä. Kaikki kierrokset 1–3 000 ovat
kummankin oman mittauksen tietoja. Vanhojen ajojen viimeiset vahvistetut
päivät 262 ja 101 eivät ole näiden ajojen alkuosia. Korjattu ehdotuslaskuri
estää yhdistämisen vanhaan koesarjaan. Ei korvaavaa 100k–20k-tulosta.

## Aika ja ehdotusraja

[Mitä tästä voi päätellä miljoonan kokeesta?](GPU_PROPOSAL_SCALE.md)

| 3 000 kierrosta, sama torni | 50 000 | 100 000 |
|---|---:|---:|
| Päiväkellojen summa tallennuksineen | 2 h 27 min 35 s | 4 h 45 min 41 s |
| Sekuntia / kierros tallennuksineen | 2,952 | 5,714 |
| Sekuntia / kierros 101–3 000 ilman tallennuksia | 2,953 | 5,714 |
| Kuusi tallennusta yhteensä | 25,31 s | 55,68 s |
| Henkilökierroksia sekunnissa | 16 940 | 17 502 |
| Toteutuneet kaupat | 11 958 079 903 | 23 907 264 841 |
| Raja lopetti varastovuoron | 4 | 6 |
| Raja lopetti kulutusvuoron | 0 | 0 |
| Vaihtoehdot loppuivat itsestään juuri rajalla | 0 | 0 |
| Eniten tarkistuksia / eniten ehdotuksia | 10 001 / 10 000 | 10 008 / 10 000 |

**Aika ×1,936, läpimeno +3,32 %.** Samalla ryhmäleveydellä aika kasvoi
lähes väestön suhteessa. Jälkimmäisen työn kesto oli noin 9 min 28 s lyhyempi
kuin kaksi kertaa ensimmäinen. Pelkistä ajoista ei voi osoittaa, kuinka paljon
erosta johtui rinnakkaisuudesta. Ei verrata ilman maksuhavainnoijaa mitattuun
aikaan eikä ennusteta eri ryhmäleveyden talousvaikutusta näiden perusteella.

Kellot sisältävät mallin vaiheet, maksuhavainnoinnin, mittaririvin ja
tallennuksen. Niiden ulkopuolelle jää muun muassa verkoston jälkilaskentaa
ja tiedonsiirto. Kyse ei ole käyttöjärjestelmän kokonaisajasta.
Alussa tuttavat kertyvät, joten 101–3 000 ilman tallennusta ei ole sama
otos kuin kaikki 3 000 kierrosta tallennuksineen.

Vain 0,027 ja 0,020 varastovuoroa miljoonaa mahdollista henkilöpäivää
kohti osui rajaan ehdokkaan vielä ollessa tarjolla. Se ei tarkoita yhtä
menetettyä kauppaa vuoroa kohden eikä takaa, ettei yksittäinen rajaosuma
muuttaisi myöhempää kehitystä. Suuremman kokeen kaikki kuusi tapausta
sijoittuvat tilanneviestien perusteella päiviin 915–1 215. Emme tiedä,
olivatko ne samalla henkilöllä tai samana päivänä. Tarkistusten ja
ehdotusten maksimit voivat olla eri vuoroilta.

## Elintaso ja työnjako

Jäljempänä vain päivät 101–3 000. Elintasot ja Ginit ovat päivittäisten
tunnuslukujen keskiarvoja. Ne kuvaavat toteutunutta kulutusta ja
varastojen arvoa, eivät rahatuloja.

| Mittari | 50 000 | 100 000 |
|---|---:|---:|
| Keskielintaso / mediaani | 32,73 / 27,56 | 32,65 / 27,41 |
| Kiinteän korin mediaani | 2,52 | 2,50 |
| Elintason P10 / P90 | 12,49 / 59,43 | 12,48 / 59,29 |
| Elintason Gini / varastoarvon Gini | 0,3281 / 0,2620 | 0,3294 / 0,2627 |
| Osuus, joka jää tavoitteestaan | 6,89 % | 6,86 % |
| Pääerikoistuminen omasta fyysisestä tuotannosta | 79,58 % | 79,78 % |
| Suurimman valmistajan osuus, keskiarvo tuotteista | 0,905 % | 0,539 % |
| Kauppoja / henkilö / kierros | 78,79 | 78,79 |
| Siirtokitka / tuotannon aika-arvo | 26,39 % | 26,35 % |
| Pilaantuminen / tuotannon aika-arvo | 5,56 % | 5,23 % |
| Kauppoja yksisuuntaisessa tuttavuudessa | 6,64 % | 6,57 % |
| Viimeisenä päivänä yksisuuntaisia tuttavuuskaaria | 8,69 % | 8,20 % |
| Eniten saapuvia tuttavuuksia lopussa | 351 | 432 |

Oma erikoistuminen pysyy korkealla, mutta yksittäisen tuotteen suurimman
valmistajan osuus koko talouden tuotannosta laskee. Päätuotteen osuus
mitataan määristä, ei työajasta. Sataa lähtevää valintaa ei ole pakotettu
vastavuoroisiksi. Vaikka osa ihmisistä on satojen muiden listoilla, valtaosa
tuttavuuksista on vastavuoroisia ja suurin osa kaupoista tehdään
vastavuoroisissa tuttavuuksissa.

## Laskut ja palautumiset

Kymmenen päivän mediaanielintasojen keskiarvon pudotus paikallisesta huipusta
vähintään 20 % ja sitä seuraava palautuminen vähintään 25 % pohjasta.

| Tapahtuma | 50 000 | 100 000 |
|---|---:|---:|
| Vahvistettu lasku ja palautuminen | 27 | 20 |
| Lasku ilman havaittua palautumista ajon lopussa | 0 | 1 |
| Vahvistetun laskun mediaanisyvyys | 27,19 % | 26,00 % |
| Elintason Gini nousi laskussa | 27/27 | 19/20 |
| Gini laski palautuessa | 27/27 | 19/20 |
| Kiinteän korin mediaani laski | 23/27 | 19/20 |
| g0–g24:n osuus välittömien ostojen maksukerroista pieneni | 27/27 | 19/20 |
| g0–g24:n maksukerrat henkilöä kohti vähenivät | 26/27 | 17/20 |
| g0–g24:n osuus maksukerroista kasvoi palautuessa | 25/27 | 20/20 |

Ginin mediaanimuutos laskuvaiheessa oli +0,030 ja +0,029. Osuus
maksukerroista pieneni mediaanilla 5,02 ja 5,10 prosenttiyksikköä.
Tunnistetun maksureitin **sisällä** g0–g24:n osuus sitä vastoin kasvoi
23 ja 14 laskussa, mediaanilla vain 0,00268 ja 0,00133 prosenttiyksikköä.
Kertojen väheneminen ei tarkoita kaiken rahankäytön vähentymistä.

Alkukohdan vaihtelu antaa kymmenen päivän jaksoilla 25–28 ja 18–21
vahvistettua laskua. Viiden päivän jaksoilla väli on 30–31 ja 27–30,
20 päivän jaksoilla 13–17 ja 8–10. Käänteitä esiintyy kummassakin,
mutta niiden täsmällinen lukumäärä riippuu mittaustavasta. 100 000:n
viimeinen lasku ylitti 20 prosentin rajan vasta viimeisessä jaksossa.
Havaitsematta jäänyt palautuminen ei todista jatkuvaa taantumaa.

## Mikä toimii maksuvälineenä?

Reittimittari etsii vähimmäismäärää, joka on täytynyt saada vastikkeena
ja käyttää omalla vuorolla eri kumppanille eri tuotetta vastaan. Se hyvittää
ensin alkuvaraston, oman tuotannon, omaan varastoon aktiivisesti ostetut
erät sekä mahdolliset paluut. Jakelu mittaa päinvastaista roolia.
Kumpikaan alaraja ei todista henkilön tarkoitusta tai kata kaikkea kiertoa.
Aika-arvot on laskettu kunkin kymmenen päivän jakson avaushinnalla.
Osuudet jaksojen yli ovat summien suhteita.

| Osuus | 50 000 | 100 000 |
|---|---:|---:|
| Maksureitti / kaikki luovutukset | 5,015 % | 4,917 % |
| Sama siirtokitkan vähentämisen jälkeen | 2,967 % | 2,894 % |
| Maksureitti, jakson alun yksityisin hinnoin | 5,443 % | 5,327 % |
| Jakelureitti / kaikki luovutukset | 0,195 % | 0,199 % |
| g0–g24 / välittömien ostojen maksukerrat | 12,59 % | 12,28 % |
| g0–g24 / samojen maksujen yksityinen arvo | 4,42 % | 4,27 % |
| g0–g24 / tunnistetun maksureitin aika-arvo | 0,00580 % | 0,00589 % |
| g0–g24:n maksureitti / kaikki luovutukset | 0,000291 % | 0,000290 % |
| g0–g24:n maksureitti / ryhmän omat luovutukset | 0,0164 % | 0,0166 % |
| Muut vähän kulutetut / kirjatut kulutusyksiköt | 2,85 % | 2,91 % |
| Muut vähän kulutetut / maksureitti | 76,49 % | 76,62 % |
| Näiden maksureitti / kaikki luovutukset | 3,836 % | 3,767 % |
| Näiden maksureitti / ryhmän omat luovutukset | 8,80 % | 8,78 % |

**Ristiriita on näennäinen.** g0–g24-tuotetta voi käyttää omasta
varastosta vaikkapa ruoan maksuun tarvitsematta olla saanut sitä ensin
toiselta maksuna. Niiden välittömien ostojen vastikkeiden yksityisestä
arvosta vähintään 84,84 % ja 85,05 % edellytti päivän alkuvarastoa;
vähän kulutetuilla muilla vastaavat luvut olivat 23,47 % ja 23,39 %.
Tässä käytetään päivän alun omia myyntirajoja, ei jakson alun
aikahintoja. Aiemman maksun säästäminen yli havaintoikkunan voi jäädä
reittimittarilta piiloon. Tuloksesta ei voi päätellä, että varastointi oli
ennakoivaa tai ettei g0–g24:llä ollut mitään maksuvalmiusarvoa.

Muut vähän kulutetut ovat g25–g99-tuotteita, jotka kuuluivat edeltävänä
päivänä kulutusmäärältään alimpaan neljännekseen. Luokitus on kiinteä
seuraavat kymmenen päivää. Ryhmässä oli keskimäärin 8,04 ja 7,88 tuotetta.
Sen tuote johti 272 ja 270 kertaa kaikkiaan 290 jaksosta. Kaikkien jaksojen
yhteenlasketun reittiarvon kärjessä olivat g98 (10,18 %) ja g99 (12,31 %).
Yksikään g0–g24-tuote ei johtanut yhdessäkään jaksossa.

| Päivät 101–500 → 2 501–3 000 | 50 000 | 100 000 |
|---|---:|---:|
| Elintason mediaani | 24,67 → 26,70 | 26,05 → 26,99 |
| Maksureitti / kaikki luovutukset | 4,22 → 5,34 % | 3,81 → 5,25 % |
| g0–g24 / maksureitti | 0,01468 → 0,00489 % | 0,01915 → 0,00413 % |
| Muut vähän kulutetut / maksureitti | 55,79 → 76,85 % | 53,15 → 79,45 % |

Kierto vahvistui alusta loppuun verrattaessa, mutta ei tasaisesti.
Myöhäisvaihe ei kummassakaan kääntänyt reittiosuutta kohti alun perin
harvinaisia hyödykkeitä. Suuren alkuperäisen kysynnän ja myöhemmän
vähäisen kulutuksen välinen ero on tärkeä.

## Sama tuote eri jaksoina

Käytetään aiempaa [vertailutapaa](GPU_ROUTE_CHANGES.md), ei
tuotevalintaa lopputuloksen perusteella. Vertailukelpoisia g25–g99-tuotteita
oli kummassakin ajossa 15, mutta joukot eivät ole täysin samat. Vaaditaan
vähintään 15 kymmenen päivän jaksoa ryhmässä ja 15 sen ulkopuolella.

| Maksureitin osuus tuotteen omista luovutuksista | 50 000 | 100 000 |
|---|---:|---:|
| Ryhmässä / ulkona, tuotteiden keskiarvot | 8,54 % / 5,70 % | 8,15 % / 4,69 % |
| Osuus suurempi ryhmässä | 15/15 | 15/15 |
| Sama nettokierrolla | 15/15 | 15/15 |
| Sama yksityisillä hinnoilla | 14/15 | 15/15 |
| Jakelun osuus suurempi ryhmässä | 0/15 | 0/15 |
| Tuote- ja jaksokeskiarvot poistava regressiokerroin | +2,42 pp | +2,74 pp |

Kun vaadittiin 29 tai 58 jaksoa kummassakin tilassa, suunta pysyi samana
kaikilla mukana olleilla tuotteilla. Vain yhden jakson vaatimuksella luvut
olivat 20/21 ja 23/24. Kyseessä on kuvaileva yhteys, ei kausaalinen vaikutus.

**Ajoitus:** vertaillaan jaksoja, jotka päättyivät 30 ja 10 kierrosta
ennen luokittelupäivää. Vaaditaan vähintään kaksi peräkkäistä jaksoa
molemmissa tiloissa ja viiden jakson seuranta molempiin suuntiin.
Maksureitin osuus omista luovutuksista oli jo noussut 114/148 ja 112/127
siirtymässä ryhmään. Poistumista ennen se oli laskenut 116/141 ja
95/122 tapauksessa. Luokittelun muutos ei siis yleensä ole ensimmäinen
havaittu muutos. Syyksi ei voi erottaa maksukysyntää, tuotantoa tai
kolmatta tekijää. Osuuden kasvu ei myöskään osoita fyysisen virran kasvua.
Siihen tarvittaisiin tornin omien fyysisten erien erillistarkistus.

## Toisto

Tarkista [viestihaaran aineisto](https://github.com/REOLinturi/Emergent_Money_Agents/tree/e7fe00731f68c667dbe8703947e1ffd7dd755596)
lukijalla [4f417d0](https://github.com/REOLinturi/Emergent_Money_Agents/tree/4f417d02e4f270910803a52498a4e94172a6087e)
tai tarkistetulla yhteensopivalla versiolla. Älä suorita viestihaaran sisältöä.
Käytä uusia tulosnimiä. Kumpikin kooste on tarkistettu erikseen ja molemmat
vastaanotot on kuitattu. Lukijassa on erikseen päivän 100 verkosto,
kuusi tallennetta ja niiden kuusi verkostoa.

~~~powershell
$box = (Resolve-Path ../gpu_exchange_box).Path
python -m scripts.gpu_proposal_pair --box $box --out output/pari.json --html output/pari.html
python -m scripts.gpu_money_within --reply "$box/responses/tower-050k-p2161/0001-3000-complete-15af9a7de032.json" --out output/sisainen50.json
python -m scripts.gpu_money_within --reply "$box/responses/tower-100k-p2161/0001-3000-complete-b998f13969b3.json" --out output/sisainen100.json
~~~

Jälkimmäisten tiedostojen series-tiivisteiden tulee täsmätä ensimmäisen
tiedoston reports-kentän vastaaviin tiivisteisiin. Tarkistus ei sisällä
yksilötietoja eikä aja simulaatiota uudelleen.
