# Ostajaryhmä, kaupan ajoitus ja kulutuskori | 28.12.2026

[Miljoonan päivän kuormakoe](GPU_HISTORY_SCALING.md) |
[Osto- ja maksureitit](GPU_ROUTE_SCALING.md) |
[Tutkimusohjelma](GPU_YEAR_END.md)

**Miksi lisäostot eivät näy samassa suhteessa elintasossa?** Suora
kulutusosto paikkaa pienen jäännöksen vasta ostajan omalla vuorolla.
Suurin osa korista otetaan silloin jo hallussa olevasta varastosta.
Kun ostajaryhmää levennetään, useampi ehtii ostaa ennen toisten
varasto-ostoja. Myyjällä voi olla tavaraa, mutta se ei enää tarvitse
ostajan tarjoamaa vastiketta. Nämä ovat eri ilmiöitä kuin
maksuliikenteen kirjaamisen rinnakkaistaminen toteutuneiden kauppojen jälkeen.

## 1. Mistä kulutus tuli tavallisessa ajossa?

[Kuusi valmista ajoa, 1 740 ikkunaa ja 17 400 päivää](experiment_results/gpu_consumption_sources_complete.json).
Kierrokset 101–3 000, G60 Both, 100 tuotetta, 100 aktiivista suunnattua
tuttavuuspaikkaa, ryhmäraja 512. Vain loppuun ajetut rahamittarilliset
kannettavan sarjat; kesken jääneitä ei käsitellä onnistumisina. Ei ole
satunnaisotos kaikista siemenistä. Kolme ensimmäistä osuutta ovat saman
ajon erilaisten **fyysisten yksiköiden** summista. Viimeiset sarakkeet
käyttävät tuotekohtaisia jakson avauksen aikahintoja.

| Väestö, siemen | Varastosta % | Itse heti % | Suora osto % | Suora osto arvosta % | Ikkunoittain % |
|---|---:|---:|---:|---:|---:|
| 10k 2161 | 98,741 | 0,874 | 0,384 | 0,485 | 0,351–0,691 |
| 10k 2162 | 98,822 | 0,808 | 0,370 | 0,469 | 0,357–0,656 |
| 10k 2163 | 98,771 | 0,847 | 0,382 | 0,484 | 0,361–0,674 |
| 10k 2164 | 98,771 | 0,853 | 0,376 | 0,474 | 0,366–0,651 |
| 10k 2165 | 98,735 | 0,881 | 0,384 | 0,496 | 0,361–0,805 |
| 20k 2161 | 98,723 | 0,898 | 0,378 | 0,473 | 0,352–0,704 |

- Varasto on tilanne **oman vuoron alkaessa**, ei päivän alussa. Siihen
  voi sisältyä aiempaa omaa tuotantoa, aiemmin ostettua ja samana
  päivänä jo vastaanotettuja vastikkeita. Varaston suuri käyttö ei
  tarkoita omavaraisuutta eikä osoita varastojen olevan liian suuria.
- Tarkistus A: toteutunut kori = varastosta kulutettu +
  (tuotanto − ylijäämätuotanto) + suoraan kulutukseen ostettu nettomäärä.
  Suurin päiväkohtainen suhteellinen jäännös oli alle 2,3 × 10⁻⁷.
  Kahdesta ensimmäisestä lähteestä päiväkirja antaa tähän erittelyyn
  yhteismäärät, ei erillisiä tuotekohtaisia arvopainoja.
- Tarkistus B, jokainen tuote ja päivä: kulutus ≈ tuotanto −
  vaihdantakitka − pilaantuminen − varaston muutos. Päivälle 101
  käytetään oikeaa päivän 100 loppuvarastoa. Itseisarvoisten erojen summa
  jaettuna kulutuksella oli alle 9,2 × 10⁻⁸ jokaisessa ajossa.
  Vaihdantakitkaa ja pilaantumista ei yhdistetä. Kumpaakaan eroa ei
  tasoiteta lisäämällä sitä ostoihin.
- Arvo-osuus = Σ(p × direct_net) / Σ(p × consumed), ei päiväprosenttien
  keskiarvo. Painot pysyvät samoina kymmenen päivän ajan ja vaihtuvat
  sitten. Se ei ole kiinteähintainen kansantuote eikä agentin oma hyöty.
- Kymmenen päivän mediaanielintasosarjasta tunnistettiin viidessä 10k:n
  ajossa 108 erillistä laskua (vähintään 20 % ja palautuminen vähintään
  25 % pohjasta). Pohjalla suora osuus oli huippua suurempi arvolla
  mitattuna 74 ja kappaleissa 99 kertaa, vaikka kauppojen lukumäärä
  kasvoi vain 38 kertaa. Yhdessä 20k:n ajossa vastaavasti 17, 20 ja 7
  kertaa 22:sta. Osuus voi kasvaa kulutuksen laskiessa. Kyseessä eivät
  ole riippumattomat kokeet eikä tulos osoita laskun syytä.

## 2. Kasvaako ostomäärä vai ostettujen erien lukumäärä?

Jatkettiin 20k:n 2161:n tiloista 500, 1 500 ja 3 000 kymmenen päivää
kerrallaan. Sama testi viidelle yhteen kytketylle kopiolle (100k).
Siinä yhteydet ohjataan samojen vastapuolten eri kopioihin säilyttäen
suunnat, tuttavuuspaikat ja mahdollinen vastavuoroisuus. Ei 100 000 uutta
riippumatonta historiaa. Kussakin lähtötilassa kaksi toistoa per leveys
vastakkaisissa järjestyksissä. Taulukossa lähtötaso 512 ja leveimmän
ryhmän ero. Lukumäärät ja arvot on ensin summattu; elintaso ja Gini ovat
päivätunnuslukujen keskiarvoja. Muutokset prosentteja, paitsi Gini erotuksena.

| Lähtö | Raja | Suoria kauppoja | Ostajia/päivä | Kauppoja/ostaja | Arvo/kauppa | Ostoarvo | Kulutuksen arvo | Elintaso keski / med. | Gini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [20k / 500](experiment_results/gpu_basket_mix_e20k.json) | 1024 | +6,08 | +2,06 | +3,93 | −2,21 | +3,74 | +0,02 | −0,027 / −0,024 | −0,00001 |
| [20k / 1500](experiment_results/gpu_basket_mix_d20k.json) | 1024 | +5,98 | +2,14 | +3,77 | −1,30 | +4,61 | +0,09 | +0,067 / −0,032 | −0,00032 |
| [20k / 3000](experiment_results/gpu_basket_mix_c20k.json) | 1024 | +4,48 | +2,20 | +2,23 | −1,50 | +2,92 | −0,02 | −0,005 / −0,085 | −0,00017 |
| [100k / 500](experiment_results/gpu_basket_mix_e100k.json) | 4096 | +17,72 | +4,41 | +12,75 | −6,19 | +10,43 | +0,21 | +0,160 / +0,052 | +0,00050 |
| [100k / 1500](experiment_results/gpu_basket_mix_d100k.json) | 4096 | +16,55 | +4,57 | +11,46 | −5,04 | +10,68 | +0,18 | +0,140 / +0,076 | +0,00001 |
| [100k / 3000](experiment_results/gpu_basket_mix_c100k.json) | 4096 | +10,52 | +4,30 | +5,96 | −3,04 | +7,16 | +0,19 | +0,124 / +0,160 | −0,00018 |

Kauppoja/ostaja käyttää vain kyseisenä päivänä vähintään yhden suoran
oston tehneitä. Sama ihminen voi olla mukana eri päivinä. `direct_edges`
on ostaja × myyjä × hankittu tuote × päivä, ei eri myyjien lukumäärä.
Arvo on **nettona vastaanotettu kulutustuote**, samoilla avauspainoilla
kaikille saman haarautumisen vaihtoehdoille. Se ei ole koko vaihdon
molempien puolien bruttoarvo.

| Lähtö | Tuotteita, joilla keskierä pieneni | Tuotteen sisäinen % | Ostojen rakenne % | Yhteensä % |
|---|---:|---:|---:|---:|
| 20k / 500 | 81 / 100 | −2,97 | +0,76 | −2,21 |
| 20k / 1500 | 78 / 100 | −2,22 | +0,92 | −1,30 |
| 20k / 3000 | 78 / 100 | −1,90 | +0,40 | −1,50 |
| 100k / 500 | 95 / 100 | −8,69 | +2,50 | −6,19 |
| 100k / 1500 | 91 / 100 | −7,76 | +2,72 | −5,04 |
| 100k / 3000 | 89 / 100 | −4,85 | +1,81 | −3,04 |

Molemmilla puolilla oli suoria ostoja kaikissa sadassa tuotteessa.
Kun p on tuotteen osuus ostojen lukumäärästä ja x tuotteen yhden oston
keskimääräinen arvo, muutos summassa Σ px jakautuu täsmälleen osiin
Σ keskiarvo(p) × Δx ja Σ Δp × keskiarvo(x), suhteessa lähtötasoon.
Molempien osuuksien merkit toistuivat myös 2 048:lla. Rakenne peittää
osan keskierän pienenemisestä. Se ei selitä sitä.

| Lähtö | s/päivä | Vanhentui / 100 kauppaa | Suora osuus % | Tunnistettu maksureitti % |
|---|---:|---:|---:|---:|
| 20k / 500 | 1,274 / 1,077 | 9,44 / 14,74 | 0,495 / 0,513 | 6,088 / 6,071 |
| 20k / 1500 | 1,318 / 1,122 | 9,55 / 14,88 | 0,487 / 0,509 | 5,132 / 5,140 |
| 20k / 3000 | 1,238 / 1,035 | 7,84 / 13,01 | 0,399 / 0,411 | 2,896 / 2,908 |
| 100k / 500 | 5,546 / 4,120 / 4,012 | 1,93 / 7,88 / 15,36 | 0,464 / 0,486 / 0,512 | 6,055 / 6,067 / 6,071 |
| 100k / 1500 | 5,661 / 4,237 / 4,092 | 1,91 / 7,74 / 14,83 | 0,456 / 0,476 / 0,504 | 5,072 / 5,086 / 5,120 |
| 100k / 3000 | 5,362 / 3,990 / 3,795 | 1,59 / 6,45 / 12,55 | 0,384 / 0,395 / 0,410 | 2,863 / 2,871 / 2,892 |

Rajat järjestyksessä 512 / 1 024 (20k) ja 512 / 2 048 / 4 096 (100k).
Aika on kahden kymmenen päivän ajon yhteisaika / 20 RTX 4090 Laptopilla.
Mukana kirjaus, päivänvaihdot ja ikkunan sulkeminen; ei lähtötilan
palautusta, levytallennusta eikä erillistä kaksoiskirjaustarkistusta.
Yhteinen 4 096:n työtila, 2²² toimitusta siirrossa, 24 tavun kirjaukset,
Idle, 8 Rayon-säiettä. `stale` kattaa molemmat kauppavaiheet ja on
suhteutettu hyväksyttyihin kauppoihin, ei yritysten osuuteen.
Maksureitti on avaushinnoilla laskettu `baskets.medium / baskets.issued`.
Nimittäjä on koko vaihto, ei kulutus. Kyseessä on rajatun havaintoikkunan
kirjanpidollinen arvio, ei todiste ostajan rahamotiivista.
20k:n ja 100k:n ensimmäinen erillinen kirjanpitotarkistus käyttää samaa
20k:n lähtötilaa. Sillä ei väitetä todennetun sadantuhannen eri polkuja
keskenään identtisiksi.

## 3. Miten nopeusvalinta muuttuu kauppojen ajoitukseksi?

Erillinen kysymys: kuinka paljon eroista selittyy toisten ostajien jo
tekemillä varastokaupoilla? Käytetään [yhden päivän tilaa](scripts/gpu_scale_turn.py)
ja [uusia havaintoja](scripts/gpu_direct_order.py). Nyt 10k 2161
lähtöaineistona, kytketty verkko kymmenellä tai sadalla kopiolla. Ei
muutoksia agenttien päätöksiin. Eri ostajilla on omat saldot ja omat
päätökset, yhteiset myyjäkohtaiset saldot ja välittömästi sitovat kaupat.
Saman värin jäsenet eivät ole toistensa kontakteja kumpaankaan suuntaan.
Kolmas myyjä voi silti olla monen yhteinen. Kullekin korkeintaan 4 096
hengen ryhmälle palautetaan täsmälleen sama lähtöhetki, myös jo tehdyt
kaupat, niiden kuitit ja myyjien omien vuorojen tila.

1. A: 512 ostajaa kerrallaan, kumpikin kauppavaihe ja oma tuotanto
   tavallisesti. Tämä on ainoa haara, joka jatkaa seuraavaan ryhmään.
2. B: samat enintään 512:n osaryhmät. Kunkin suorat kulutusostot tulevat
   voimaan; ennen seuraavaa osaryhmää ei vielä tehdä varasto-ostoja.
   Muiden henkilökohtaisten loppuvaiheiden puuttuminen ei vaikuta ryhmän
   muihin aloittajiin: he eivät voi kohdata toisiaan tänään tässä ryhmässä.
3. C: sama ryhmä suoraan yhtenä eränä. Vain kulutusvaihe B:n tavoin.
   Eri lukitusjärjestys, tarjousten vanheneminen ja osaryhmien sisäinen
   järjestys voivat vaikuttaa. Luvut ovat näiden **nettovaikutuksia**.

B ja C ovat purettavia havaintokokeita, eivät maailmanlaajuisia vaiheita.
Molempien jälkeen palautetaan saldot, kuittiketjujen päät ja linkit,
laskurit sekä varausosoitin. Alkuperäisiin tarjouksiin ei siinä vaiheessa
ole kirjoitettu uusia arvoja. Vasta A:n jälkeen seuraava ryhmä saa edetä.
A ja B käyttävät samaa tapahtumaseurantaa. C:ssä kirjataan määrät ilman
yrityskohtaista nauhaa. Vain B−A eristää aiempien varasto-ostojen
vaikutusta, mukana voi silti olla satunnaista suorituksen järjestyseroa.
C−B ei ole pelkkä rinnakkaislaskennan kustannus. Nämä eivät ole
kellotuksia eivätkä kolme erillistä talouden päiväpolkua.

### Tarkistukset

- Ensikoe [aamu](experiment_results/gpu_direct_order_mature.json): 12 ryhmää
  kummastakin verkosta, kahdesti, aina uuteen aamun tilanteeseen siirrettyinä.
  100k:ssa B−A nosti ostoarvoa 27,76 %, 1M:ssä 4,03 %. Aamua ei voi kertoa
  koko päivälle. [Ositettu tarkistus](experiment_results/gpu_direct_order_midday.json):
  30 ryhmää kahdesti todellisissa päivän kohdissa, edelleen valikoiva otos,
  ei väestötulos. Miljoonassa 30 ryhmän muutos oli noin 1,00 %.
- Lopullinen havainto käsittää kaikki henkilövuorot kahdessa lähtötilassa.
  Jos ryhmän koko on enintään 512, sen havaittu tulos on yhteinen kaikille
  kolmelle sarakkeelle. Myös nämä ostot kuuluvat nimittäjään. Mittaus
  käsittää yhden toteutuksen per lähtötila. Pisteiden desimaalit
  helpottavat vertailua, eivät mittaa ennusteen tarkkuutta.
- Kolmen vaihtoehdon valmistelun jälkeen jäljellä oleva kysyntä täsmäsi
  ostajittain ja tuotteittain. Kukaan ei ollut oman ryhmänsä myyjä.
  Erillisessä 32 ostajan, 3 200 eri myyjän kokeessa saman henkilön suorat
  ostomäärät, yritykset, onnistumiset ja vanhentumiset täsmäsivät. Yhteisten
  myyjien tapauksessa ensimmäisten 512:n A/B-ero mittaa myös satunnaista
  vaihtelua, ei vielä varastokauppojen vaikutusta. Päivän lopussa jokainen
  myyjälle kirjattu avauskuitti oli luettu ja lukot vapaita.

### Koko päivä

Kaikki erot ovat prosenttia A:n tasosta. Arvosarakkeet (B−A) ja
(C−B) summautuvat sarakkeeseen (C−A) ennen pyöristystä. Arvotus
vastaanotetun tuotteen avaushinnalla. Vain A tuottaa todellisen
yhtenäisen päiväkirjan. C−A ei ole sama kuin kahden itsenäisesti etenevän
kokopäivän ero, sillä ennen jokaista vertailuryhmää lähtötila palautetaan
A:n polulle. Pidemmän ketjuvaikutuksen näkee kohdan 2 kokeissa.

| Lähtö | A, ostoja | C−A ostokertoja % | B−A arvo % | C−B arvo % | C−A arvo % | C−A ostajia % | C−A kpl % |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1500 / 100k](experiment_results/gpu_direct_order_all1500.json) | 316506 | 8,55 | 5,164 | −0,0123 | 5,152 | 3,60 | 2,52 |
| [1500 / 1M](experiment_results/gpu_direct_order_all1500.json) | 3124239 | 1,10 | 0,528 | −0,0005 | 0,528 | 0,40 | 0,26 |
| [3000 / 100k](experiment_results/gpu_direct_order_all3000.json) | 314496 | 10,13 | 7,343 | −0,0195 | 7,324 | 3,81 | 3,33 |
| [3000 / 1M](experiment_results/gpu_direct_order_all3000.json) | 3137380 | 1,37 | 0,875 | −0,0006 | 0,875 | 0,39 | 0,41 |

Kun muiden varasto-ostot eivät ehdi väliin, leveän ryhmän lisävaikutus
on suuruusluokaltaan sadasosia prosentista tai pienempi. Tämä ei tarkoita,
että samat yksilöt voittavat ja häviävät tai ettei ajoituksella olisi
merkitystä. Erityisesti on erotettava todelliset muutokset saldoissa
ja jo vanhentuneen tarjouksen uudelleen tarkistaminen.

## 4. Tavaraa vai vastaanottokykyä?

Mitä B:n toteutuneelle kaupalle olisi tapahtunut A:n osaryhmän alussa?
Poistetaan ensimmäinen osaryhmä, jolla ei ole aiempia asiakkaita tässä
kokeessa. Tarkastellaan samaa myyjää, tavaraa ja vastiketta. Jos myyjän
saldo ei ylitä omaa tarvetta yhdellä yksiköllä, myytävää ei ole (X).
Jos vastikkeen saldo ei alita vastaanottorajaa yhdellä yksiköllä,
maksu ei kelpaa (Y). Välittäjäroolissa rajana on varastoraja, muuten
oma tarve. Rooli koskee juuri maksutavaraa. Käytetään samoja float32-rajoja
kuin [kauppaytimessä](scripts/parallel_lab/inventory.cu), saldoja doublella.

| Lähtö | B:ssä tutkittu, kpl | Y % | X % | Y tai X % | Sama erä Y % | Sama erä X % | Y välittäjällä % | Y muilla % | Käänteinen Y % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1500 / 100k | 288024 | 11,47 | 0,97 | 12,17 | 12,89 | 1,09 | 3,59 | 31,87 | 1,49 |
| 1500 / 1M | 2743118 | 1,32 | 0,11 | 1,42 | 1,54 | 0,13 | 0,39 | 4,47 | 0,18 |
| 3000 / 100k | 284829 | 15,02 | 1,71 | 16,31 | 16,34 | 1,90 | 3,89 | 34,27 | 1,42 |
| 3000 / 1M | 2758849 | 1,82 | 0,22 | 2,01 | 2,05 | 0,26 | 0,46 | 4,95 | 0,16 |

- Kpl on tutkittujen suorien hyväksyntöjen lukumäärä, muut sarakkeet
  vastaanotetun tuotteen arvosta. Perusrajoille nimittäjä on niiden
  hyväksyntöjen arvo, jotka täyttivät molemmat ehdot jo oman osaryhmän
  alussa B:ssä. Molempien ehtojen rikkoutuminen on unionissa vain kerran.
  Sama erä testaa erikseen myydyn erän bruttotarpeen (netto/läpinäkyvyys)
  ja myyjän saaman vastikkeen määrän riittävyyden. Sen oma nimittäjä
  rajataan eriin, joille molemmat määrät riittivät B:n avauksessa.
- Roolisarakkeissa jako oman luokan arvolla. Käänteinen koe käyttää A:n
  toteutuneita ostoja ja tarkistaa B:n vapaan vastaanottotilan. Myös
  varastokauppa voi siis avata maksutilaa. Tuloksia **ei vähennetä**
  toisistaan: jakaumat ja nimittäjät eroavat.
- Samoilla ehdoilla voi syntyä useita toimituksia. Tämä ei ole yksilöllisten
  myyjien määrä eikä erien yhteinen toteutettavuus. Aiemmat valinnat voivat
  muuttaa seuraavia kauppoja. Kaupan estyminen näillä ehdoilla ei tarkoita
  hyväksytyn ostoksen arvon suuruista hyvinvointitappiota.

## 5. Onko harvinaisella tuotteella vaikeampi maksaa tässä aikaikkunassa?

Erillinen toisto kummastakin lähtötilasta käänteisessä väestöjärjestyksessä.
H = maksu g0–g24, M = g25–g99. Luokitus on **annettu vastike**, paino on
**saatu kulutustuote** avauksen yhteisillä hinnoilla. Vain B:ssä todella
tehdyt suorat ostot ja edellä määritetty Y-testi A:ssa. Tästä ei voi
laskea hylkäystodennäköisyyttä kaikille mahdollisille tai edes kaikille
yritetyille maksuille, eikä tarkoitusta, jolla maksuväline hankittiin.

| Lähtö | Välittäjälle H % | M % | Y: H % | M % | Rakenne, %-yks. | Ryhmien sisällä, %-yks. | Vakioitu H % | M % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [1500 / 100k](experiment_results/gpu_direct_order_split1500.json) | 43,97 | 73,94 | 22,32 | 10,77 | 8,57 | 2,98 | 18,11 | 15,13 |
| [1500 / 1M](experiment_results/gpu_direct_order_split1500.json) | 52,85 | 78,63 | 2,88 | 1,23 | 1,13 | 0,52 | 2,31 | 1,79 |
| [3000 / 100k](experiment_results/gpu_direct_order_split3000.json) | 39,33 | 64,99 | 26,29 | 14,24 | 7,83 | 4,22 | 22,67 | 18,45 |
| [3000 / 1M](experiment_results/gpu_direct_order_split3000.json) | 47,64 | 71,17 | 3,51 | 1,71 | 1,18 | 0,62 | 2,90 | 2,29 |

Kahdeksan havaintoryhmää: vastaanottaja välittää kyseistä maksutavaraa
tai ei, on valinnut aloittajan omalle tuttavalistalleen tai ei, on käyttänyt
oman vuoronsa tai ei. Kaikissa soluissa molempia tuoteryhmiä. Jos p on
solun osuus oman tuoteryhmän ostoarvosta ja y sen Y-osuus, ero Σ p_H y_H
− Σ p_M y_M = Σ Δp keskiarvo(y) + Σ keskiarvo(p) Δy. Viimeiset sarakkeet
käyttävät samaa kahden jakauman keskiarvoa. Ensimmäinen termi kattoi noin
65–74 % erosta. Tämä on kuvaileva jako, ei tunnistettu syyvaikutus.

- Molemmissa miljoonan mittauksissa välineen vastaanottaja oli harvemmin
  sen välittäjä, jos maksu oli H-tuotetta. Vakioinnin jälkeen eroa oli
  0,52–0,62 prosenttiyksikköä. Yhteiset myyjät, vaihdettavat määrät ja
  yksityiset hinnat voivat edelleen poiketa saman solun sisällä.
- Yksisuuntaisilla suhteilla Y-osuus oli suurempi molempien lähtötilojen
  kummassakin verkossa. Miljoonassa 3,57 ja 4,49 %, jos vastaanottaja
  ei listannut aloittajaa; 1,17 ja 1,61 %, jos listasi. Nämä ovat
  vakioimattomia eroja. Myös aiemmin omalla vuorolla ollut vastaanottaja
  erosi vielä vuoroaan odottavasta (1,51 ja 2,01 % vs. 0,89 ja 1,38 %).
  Tieto suunnasta ei luo puuttuvaa vastasuhdetta.
- **Hypoteesi, ei päätössääntö:** tarve ottaa maksua yli oman tarpeen
  ratkaisee, kuinka nopeasti vaihdannan väline menettää käyttökelpoisuutensa
  välitysketjussa. Pieni kysyntä voi rajoittaa maksukäyttöä silloin, kun
  seuraava myyjä ei odota voivansa antaa tuotetta eteenpäin. Pelkkä
  tuotteen edullisuus ei auta, jos sitä ei oteta vastaan. Vahvistaminen
  edellyttää havaintoja myös muista kuin tällä tavalla onnistuneista
  ostoista, tulevista käyttötilanteista ja toistuvista suhteista.

## Johtopäätös nopeudesta

Leveyden kasvatus on taloudellinen järjestysvalinta, ei ilmainen
laitteistoparannus. Sama 4 096 on miljoonalla paikallisesti lähempänä
512:n tulosta kuin sadallatuhannella. Vertailukelpoinen vuoden lopun
sarja on silti 512, ei automaattisesti vaihdettu leveys. Ensimmäinen
miljoonan mittakaavan nopeuskoe voisi vertailla 512:ta ja 4 096:ta.
Muisti, kuittirajat, erityisen pitkät vuorot ja kokonaisen tilan jatko
on varmistettava ensin. Ei oletusta, että pieni paikallinen ero säilyy
pienenä 3 000 kierroksen ajan. Ei muutoksia perusheuristiikkaan,
varastorajoihin tai rahamääritelmään.

## Toisto

Aineistojen tarkistus ei edellytä uutta ajoa. Käytä projektin Pythonia
ja lähdekoodipolkua [kehitysympäristön](GPU_TOWER_START.md) mukaisesti.
[Koonti](scripts/gpu_direct_report.py) hyväksyy vain päivän kattavan
erittelyn, ei aamu- tai osittaistestejä. Testit lukevat myös hylkäystapauksia,
toistavat lähdetaseet, ostoerien erittelyn, päiväsummat ja ristiintaulukoinnin.

~~~powershell
$r = 'experiment_results/gpu_direct_order_'
& $py -m scripts.gpu_direct_report "${r}all1500.json" "${r}all3000.json" "${r}split1500.json" "${r}split3000.json"
& $py -m pytest -q tests/test_gpu_basket_mix.py tests/test_gpu_consumption_sources.py tests/test_gpu_direct_order.py
~~~

Uusintakokeet vaativat paikallisia, tarkistettuja mittarillisia ajoja ja
GPU-ympäristöä. Alla käytetyt asetukset, yksi työ kerrallaan ja uusi
tulosnimi joka kokeelle. Käännöksen tiivisteet ja lähtötilan tunnisteet ovat
koosteissa. Ensimmäisen kokeen jälkeen lisättiin päivänsisäinen vertailu,
sitten kaikkien ryhmien kattavuus, viimeksi kahdeksan ositteen erittely ja
niiden g0–g24-osa. Siksi havaintoskriptin tiivisteet ja koosteiden kentät
eroavat; kauppaydin pysyi samana. Lukitusjärjestys voi vaikuttaa uusiin
kauppoihin myös samoissa asetuksissa. Yksilöpäiväkirjoja ei julkaista.

~~~powershell
$ten = 2161..2165 | ForEach-Object { "runs/gpu10_money_routes_$_" }
& $py -m scripts.gpu_consumption_sources @ten runs/gpu20_money_routes_2161 --out tmp/sources_complete.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0000500 --copies 1 --widths 512 1024 1024 512 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_e20k.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0001500 --copies 1 --widths 1024 512 512 1024 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_d20k.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0003000 --copies 1 --widths 512 1024 1024 512 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_c20k.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0000500 --copies 5 --widths 2048 512 4096 4096 512 2048 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_e100k.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0001500 --copies 5 --widths 4096 2048 512 512 2048 4096 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_d100k.json
& $py -u -m scripts.gpu_history_joint runs/gpu20_money_routes_2161/gpu_0003000 --copies 5 --widths 512 2048 4096 4096 2048 512 --baskets --common-buffer --shared --guarded --chunk 4194304 --transit on --out tmp/gpu_basket_mix_c100k.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0003000 --copies 10 100 --groups 12 --repeats 2 --out tmp/gpu_direct_order_mature.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0003000 --copies 10 100 --groups 30 --repeats 2 --live --out tmp/gpu_direct_order_midday.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0003000 --copies 10 100 --groups 0 --repeats 1 --live --out tmp/gpu_direct_order_all3000.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0001500 --copies 10 100 --groups 0 --repeats 1 --live --out tmp/gpu_direct_order_all1500.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0003000 --copies 100 10 --groups 0 --repeats 1 --live --out tmp/gpu_direct_order_split3000.json
& $py -u -m scripts.gpu_direct_order runs/gpu10_money_routes_2161/gpu_0001500 --copies 100 10 --groups 0 --repeats 1 --live --out tmp/gpu_direct_order_split1500.json
~~~
