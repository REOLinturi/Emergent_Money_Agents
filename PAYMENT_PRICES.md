# Nostaako välittäjä maksuvälineen arvoa liian nopeasti?

[Jatko maksujärjestysvertailulle](BASKET_PAYMENT_ORDER.md). Jälkilaskenta:
ei uusia kauppoja, oppimista, muutoksia malliin tai seuraaville kierroksille
siirtyviä hintoja. Kaksi inventory_bid-ajoa 3000/30/100, siemenet 2039
ja 2053. Harvinaiset ovat g0–g7 alkuperäisen perustarpeen mukaan.

## Kenen hinnan pitää nousta?

A haluaa X:ää ja tarjoaa Y:tä B:lle. Olkoon b ostoraja, s luovutusraja
ja t toimituksesta perille tuleva osuus. [Tarjouksen](native/legacy_search/src/lib.rs#L5011)
positiivinen neuvotteluvara edellyttää normaalilla lukualueella

    (b_A(X) / s_B(X)) × (b_B(Y) / s_A(Y)) × t_X × t_Y > 1.

A:n korkea s_A(Y) vaikeuttaa maksamista. B:n korkea b_B(Y) helpottaa.
Y:n molempien rajojen kertominen samalla luvulla ei muuta tätä ehtoa,
mutta vaihtomäärä ja varastorajat voivat silti muuttua. Tuotteen korkea
arvo ei ole sama asia kuin osapuolten välinen arvostusero.

Kierrokset 380–450. Tarkistettu kumpaisenkin osapuolen kaupantekohetken
hinnat puolitetun neuvotteluvaran avulla kaikkien 10 138 195 kaupan
vaihtosuhdetta vasten. Ennen omaa vuoroaan kumppani käyttää vanhaa
hintaa ja vuoronsa jälkeen uutta. Varastohankinnassa aloittajan ostoraja
on enintään oma myyntiraja. Maksu tarkoittaa aloittajan antamaa tuotetta;
kyseessä ei ole oletus kaikkien näiden tuotteiden rahaluonteesta.

| Kulutusostot | Kauppoja | B arvosti Y:tä yli A:n luovutusrajan | Ilman tätä etua X:n arvostusero ei riittäisi kitkaan | 5 % korkeampi luovutusraja sulkisi hintavälin |
|---|---:|---:|---:|---:|
| g0–g7 | 172 296 | 73,72 % | 57,25 % | 9,84 % |
| Muut | 523 259 | 44,13 % | 29,94 % | 7,17 % |

Neljäs sarake tarkistaa vain ehdon b_A(X) × t_X × t_Y ≤ s_B(X).
Harvinaisten maksuissa osuus oli siemenittäin 57,0 ja 57,5 %.
Varasto-ostoissa vastaavat ryhmät olivat 35,0 ja 17,2 %. Viimeinen
sarake koskee toteutuneiden kauppojen hintaväliä, ei toteutumatonta
kysyntää eikä sitä, jäisikö ostos tekemättä. Pelkkä arvojen lähentyminen
voi kaventaa vaihdantaa, vaikka hinnat eivät karkaisi.

## Välittäjän oman luovutusrajan päivitys

[Vuoron lopussa](native/legacy_search/src/lib.rs#L3357) varaston pitää olla
enintään oma tarve, myyntejä vähintään kaksi ja myyntimäärän vähintään
ostomäärä puolen yksikön toleranssilla, myyntiä positiivisesti.
Kauppaa kohti kirjataan luovutusraja kertaa oman hyötysuhteen neliöjuuri,
kun kummankin korjauskerroin ylittää yhden. Kaikki myynnit lasketaan
nimittäjään. Kaupan koolla ei painoteta yksikköarvoa. Vanhan, ensin
alarajaan korjatun hinnan paino on yksi havainto. Katto on 1,30 kertaa
tämä lähtöhinta, ei välttämättä 1,30 kertaa edeltävän kierroksen hinta.

Kierrokset 381–450, havaintoyksikkö agentti × tuote × oma vuoron loppu
päivityksen jälkeisessä välittäjäroolissa. Erot alle noin 0,001 %
sivuutettu. Laskettu alaraja on oma nykyinen yksikköaika kertaa
ylivarastokorjaus jaettuna 0,95:llä. Korotus luokitellaan opituksi, jos
hinta ylitti sekä edellisen hinnan että uuden alarajan. Ei väitettä,
että alaraja olisi kauppahistoriasta riippumaton.

| Havainto | g0–g7 | Muut |
|---|---:|---:|
| Hinta nousi | 164 969 | 516 063 |
| Uusi alaraja yksin riitti nousuun | 162 885 | 483 960 |
| Opittu nousu alarajan yli | 2 084 | 32 103 |
| Näistä nousu vähintään 20 % lähtöhinnasta | 1 242 | 14 905 |
| Näistä 30 % katolla (kaikista opituista) | 958 | 9 765 |
| Suurimman havainnon neutralointi leikkaa yli puolet opitusta noususta | 950 | 20 413 |

Neutralointi korvaa yhden korkeimman arvon kauppaa edeltäneellä
luovutusrajalla. Kauppojen lukumäärää, saldoja tai korotusehtoa ei muuteta.
Harvinaisissa 289 opittua nousua häviäisi tällä tavalla kokonaan.
Yksittäinen havainto voi siis vaikuttaa voimakkaasti, vaikka yksittäinen
myynti ei yksin ylitä lukumäärärajaa.

Harvinaisten alarajaperusteisista nousuista 81,2 % tapahtui samalla kun
oma valmistustehokkuus laski. 84,9 % kaikista harvinaisista välittäjä-
havainnoista oli alarajalla. Välittäjällä oman tekemisen kallistuminen ei
välttämättä tarkoita kalliimpaa hankintaa tuttavilta. Tutkittava erikseen
säilyttäen käyttöarvon suoja ja ostorajan johdonmukaisuus.

## Yksi vai useampi kierros?

[Aloitus](src/emergent_money/legacy_cycle.py#L130) nollaa määrät koko
talouden kierroksen alussa, mutta [havaintolaskurit ja hintasummat](native/legacy_search/src/lib.rs#L3477)
nollataan kunkin oman vuoron lopussa. Aiemman oman vuoron jälkeen saman
kierroksen loppupuolella tehty kauppa vaikuttaa siis seuraavan hintajakson
havaintoihin, ei sen myynti- ja ostomääriin. Täydellä omalla määräjaksolla
12 015 kaikkiaan 34 187 opitusta korotuksesta ei läpäisisi myyntiehtoa.
Vastaavasti 8 805 aiemmin suljettua tilannetta voisi päästä hintalaskentaan.
Kaikki eivät johtaisi nousuun. Harvinaisilla vastaavat luvut ovat 242 ja
1 268, joten aikarajan korjaaminen voi myös lisätä korotuksia.

Vertailu kierroksilla 384–450, jotta saatavilla on neljä täyttä omaa
havaintojaksoa. Vaihtoehdoissa kysytään aina viimeiseltä täydeltä omalta
jaksolta, täyttyykö määräehto; nykyisen päivityksen varasto-, rooli- ja
myyntikertarajat säilyvät. Vain korotus arvioidaan uudelleen, ostorajat
ja olemassa olevat hinnanalennukset suojataan. Kukin arvio lähtee
todellisesta hintahistoriasta, ei edellisestä vaihtoehtoarviosta.

| Hinnan päivitystapa | Opittuja nousuja | Vähintään 20 % | Näistä g0–g7 | 30 % katolla, kaikki |
|---|---:|---:|---:|---:|
| Nykyinen | 32 882 | 15 521 | 1 206 | 10 300 |
| Yksi yhtenäinen oma jakso | 29 069 | 14 013 | 1 718 | 9 590 |
| Kahden jakson kaupat yhdessä | 29 751 | 17 072 | 1 826 | 10 156 |
| Neljän jakson kaupat yhdessä | 29 993 | 17 944 | 1 886 | 10 081 |
| Kahden jakson erillisten hinta-arvioiden keskiarvo | 29 758 | 12 309 | 1 420 | 3 607 |
| Neljän jakson erillisten hinta-arvioiden keskiarvo | 30 016 | 8 711 | 1 043 | 1 196 |

Kaupat yhdessä: yksi lähtöhintahavainto koko ikkunaan. Siten vanha hinta
voi saada erittäin pienen painon. Neljän jakson kaupoilla lisävaatimus
myynneistä vähintään kahdella eri jaksolla jätti yhä 17 771 suurta nousua.
Erilliset arviot: jokaiselle jaksolle oma samalla nykyisellä lähtöhinnalla
ankkuroitu ja 30 % kattoon rajattu arvio. Myynnitön jakso antaa lähtöhinnan.
Näiden aritmeettinen keskiarvo, ei kaikkien kauppojen keskiarvo.
Havaintojen puuttuminen ei yksin tarkoita hinnanlaskua. Korotusta ei
lykätä neljäksi kierrokseksi eikä samaan aikaan kaikille agenteille.

## Neljä jäädytettyä tilaa

Kierrosten 385 ja 410 päätöstilat molemmilla siemenillä. Kukin agentti
testataan erikseen, kuluttaen nykyinen kori ja suojaten seuraava
samansuuruinen kori. Muut saldot, seuraavan kierroksen alun tarvetasot,
tuttavat ja vastapuolten hinnat pysyvät samoina. Ei normaalia vuorojen
ketjua, elämäntason muutosta eikä yhteistä toteutusta. Huomioidaan
kaksisuuntainen kitka, varastot, vastaanottokyky ja vähimmäiserä. 65 890
puutetta vähintään yksi yksikkö, joista 53 266:een löytyi ainakin yksi
mahdollinen kauppa. Yhteensä 258 397 eri maksutapaa (ostaja, ostos,
maksutuote ja tilanne; eri myyjiä ei lasketa erikseen).

| Erillinen muutos | Uudet / menetetyt maksutavat | Uudet / menetetyt ostettavat tuotteet |
|---|---:|---:|
| Viimeinen opittu nousu puoliksi | 41 / 0 | 3 / 0 |
| Viimeinen opittu nousu pois | 104 / 0 | 10 / 0 |
| Yhtenäinen oma jakso | 39 / 18 | 5 / 2 |
| Neljä tasapainoista kierrosarviota | 52 / 33 | 6 / 2 |
| Kaikki välittäjän alarajan ylittävä osa pois, ei alle ostorajan | 1 561 / 73 | 226 / 16 |
| Viimeisin pelkän alarajan aiheuttama nousu pois, ei alle ostorajan | 744 / 5 | 105 / 0 |
| Alarajalla olevan välittäjän osto- ja myyntirajan ero puoliksi | 2 553 / 6 | 272 / 0 |
| Välittäjän luovuttaman maksun hävikkiosuus puoliksi | 17 112 / 47 | 2 072 / 8 |

Viimeinen opittu nousu pois avasi 13 harvinaista maksutapaa, ei yhtään
niillä ensi kertaa ostettavaa tuotetta. Vastaavasti 4 jakson keskiarvo
avasi 9 harvinaista maksutapaa. Halvempi luovutusraja voi myös vähentää
toteuttamiskelpoisuutta: sovittu maksuerä kasvaa ja voi ylittää
vastaanottokyvyn pienimmälläkin erällä. Eri kokeet ovat erisuuruisia,
eikä niitä voi tulkita yhtä vahvojen muutosten vaikutusvertailuna.
Kun läpinäkyvyyttä parannettiin juuri sen verran, että hintaraja muuttui
saman verran kuin alarajan marginaalin puolituksessa, saatiin näissä
tiloissa samat vaihtoehtomäärät. Kitkan muutos vaikuttaisi silti
toteutuneiden kauppojen materiaalitaseeseen eri tavalla.

**Suositus:** ensin yhtenäinen ajanjakso omasta vuoron lopusta seuraavan
loppuun. Vertaa tähän neljän jakson yhtä painotettuja arvioita erillisenä
kokeena. Älä muuta alarajaa yhtä aikaa. Tarkista erityisesti, vaimentaako
keskiarvo aitoon niukkuuteen reagointia, heikentääkö se varaston
täydentymistä ja näkyykö muutosta usean kumppanin välityksessä,
kulutuskorin täyttymisessä tai hyvinvoinnissa. Jäädytetyt vertailut
eivät vastaa näihin eivätkä osoita rahan syntymisen syytä.

Jatko: [omat havaintojaksot, tasoitus ja välittäjän alaraja erillisinä
ajoina](PERSONAL_PRICE_TRIALS.md).

## Toisto

[Ohjelma](scripts/payment_prices.py), [tulokset](experiment_results/payment_prices.json),
[testit](tests/test_payment_prices.py), [testitulos](experiment_results/payment_prices_tests.xml).
Käytä [maksujärjestysvertailun](BASKET_PAYMENT_ORDER.md) ympäristöä ja
paikallisia position-, trade-, pre-, q- sekä payment_access-tallenteita.

```powershell
& $py -m scripts.payment_prices
& $py -m pytest -q -o 'pythonpath=tmp/basket_order_native src' tests/test_payment_prices.py
```

Hinnat, määrät, myyntikerrat ja arvokertymät tarkistetaan tallenteista.
JSON: trades = toteutuneet kaupat, updates = vuorojen päivitykset,
windows = hintajaksot, quotes = tilannekuvat ja arms = siemenkohtaiset tiedot.
