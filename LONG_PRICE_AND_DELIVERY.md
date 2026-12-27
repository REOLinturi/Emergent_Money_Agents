# Talouden, kulutuksen ja jakelun kehitys

## Koe ja rajaus

Siemen 2129. Kaksi aikaisemmin varmennettua 3 000/30/100-ajoa
kierrokseen 500 ja kummallekin jatko samasta omasta tilastaan
kierrokseen 3 000. [Tulokset](experiment_results/price_long.json),
[tekninen toisto](PRICE_TRIAL_HANDOFF.md), [eräseuranta](DISTRIBUTION_CHAINS.md).
Kumpaakaan ei asetettu tuotannon oletukseksi. Kaikki 30 nimikettä ja
100 tuttavapaikkaa käytössä. Aiemman jakson taseita ei päätellä
jälkikäteen myöhäisistä havainnoista.

Aikapuskurin (buffer-hold) korotusvaraa verrataan korin
jälleenhankintakustannukseen. Varastopuskuri (stocked-hold)
hyväksyy myös käsillä olevan tavaran lisävaraan ja sallii nykyisen
tason säilyttämisen, jos siihen on varaa. Aiempi lyhyempi
[pause-hold-välivertailu](PRIVATE_BUDGET_CHECKS.md) auttaa erottamaan
tason säilyttämisen tavaran hyväksymisestä lisävaraksi. Kaikissa
on kulutuksen perustarvesuoja, tarkat varastot, yksityinen osto- ja
myyntiraja, täyden havaintojakson hintapäivitys ja -hold-ehto.
Aikapuskurin ja varastopuskurin ero ei ole yksittäinen
erillinen parametri. Vertailu ei eristä kaikkia syyvaikutuksia.

### Tarkistukset

Kauppoja 232 915 779 ja 187 590 970. Jälkimmäisen 1 206. kierroksella
vaihto 8 439 (indeksi nollasta) tuotti ainoan uudelleen hinnoittelussa
havaitun negatiivisen erotuksen. Toimijat 220 ja 2130, tavarat g3 ja
g7, varastokauppa. Piste-ero f32:lla +1,1921 × 10⁻⁷ ja f64:llä
−9,6262 × 10⁻⁸. Suurempi osapuolen laskennallinen tappio 0,001660,
2,55 × 10⁻⁸ vastikkeen vertailuarvosta ja 1,16 × 10⁻⁷ vertailukitkasta.
Ei 0,01:n ylityksiä. Kyseessä on rajatapaus, ei näyttö siitä,
että kaikki heuristiikan päätökset olisivat rationaalisia. Ei
muutosta päätösjärjestykseen eikä kynnysarvoihin.
Molemmilla 501–3 000 tarkistettu henkilötase ja 25 kierroksen
tallennuslohkoittain myös tallennetun tilan lukeminen.

## Erot kehityksessä

Luvut ovat kierrosmittarien keskiarvoja. Mediaani ja p10 ovat
ensin väestön sisäisiä. LS on kulutusmäärien summa jaettuna
peruskorin yksiköillä, ei tulotaso. Kiinteä on henkilön heikoiten
täyttyvä hyödyke suhteessa sen perusmäärään. Kitka ja pilaantuminen:
arvosummien suhde jakson tuotannon arvoon, eivät prosenttiosuuksia
fyysisistä yksiköistä. Maksuosuus on g0–g7 suoraan tarpeeseen
tehdyissä vaihdoissa annetuista vastikkeista tapahtumina.
Ei näkyvyyttä ostomotiiviin.

| Sääntö | Jakso | LS keskiarvo | Mediaani | p10 | Gini | Kiinteä mediaani | Vaje yli 1 % | Kitka | g0–7 maksuista |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aika | 101–500 | 11,75 | 11,31 | 3,87 | 0,307 | 1,57 | 1,77 % | 23,58 % | 18,77 % |
| Aika | 501–1 000 | 13,59 | 14,80 | 5,41 | 0,255 | 1,53 | 1,08 % | 26,80 % | 16,88 % |
| Aika | 1 501–2 000 | 14,06 | 15,50 | 6,04 | 0,231 | 1,65 | 0,88 % | 26,81 % | 14,91 % |
| Aika | 2 501–3 000 | 14,14 | 15,67 | 5,95 | 0,229 | 1,67 | 0,90 % | 26,80 % | 14,72 % |
| Varasto | 101–500 | 17,02 | 6,52 | 1,31 | 0,631 | 1,24 | 7,07 % | 28,36 % | 20,27 % |
| Varasto | 501–1 000 | 29,54 | 8,04 | 1,39 | 0,729 | 1,07 | 7,14 % | 36,75 % | 27,90 % |
| Varasto | 1 501–2 000 | 36,52 | 8,82 | 1,46 | 0,759 | 1,05 | 6,39 % | 38,33 % | 31,98 % |
| Varasto | 2 501–3 000 | 35,20 | 8,71 | 1,46 | 0,755 | 1,05 | 6,33 % | 38,02 % | 31,99 % |

Viimeiset 500 kierrosta: tuotanto 490 ja 1 168 miljoonaa
määräyksikköä/kierros, hyväksyttyjä vaihtoja 77 439 ja 61 418.
Pilaantuminen 1,71/2,82 % tuotannon arvosta. Vähintään yhden
prosentin perustarpeen alituksia 0; yli 20 % tavoitevajeita
0,38/3,69 % henkilöjaksoista. Sama annettujen g0–g7 vastikkeiden
osuus maksajan yksityisellä hinnalla 10,59/32,09 %. Dashboardin
toisilla tavoilla mitatut osuudet (arvopainotettu varastovälitys
2,22/17,65 % ja kiertoa painottava rahamittari 9,00/3,68 %)
eivät tarkoita samaa. Niistä ei voi päätellä, että raha olisi tai ei
olisi syntynyt. Myöskään g0:n suuri mahdollinen tuotantokyky ei tarkoita
täyttä erikoistumista. Jaksolla sen suurimman valmistajan osuus oli
keskimäärin 5,93/8,87 %, tämän valmistajan työaikaosuus 9,96/34,62 % ja
tehollinen valmistajamäärä 50,67/24,62. G29:n vastaavat osuudet
1,85/2,25 %, työaikaosuudet 97,89/99,80 %, teholliset määrät 153,34/117,67.
Huippuvalmistaja saa vaihtua kierroksittain.

### Suhdanteet

Tunnista yhtäjaksoinen lasku aiemmasta elintason huipusta, sen pohja ja
ensimmäinen palautuminen vähintään samaan tasoon. Uutta laskua ei kirjata
saman kuopan sisällä. 101–3 000, erilliset 10 kierroksen jaksot,
vähintään 5 %:n pudotus keskiarvossa ja vähintään viiden prosentin
lasku ainakin puolella samoista henkilöistä. Jos tuotanto ja
kauppavolyymi molemmat laskivat ja huippu saavutettiin uudestaan,
episodeja oli 6 ja 7. Vastaavasti 10 %:n keskiarvokynnyksellä 1 ja 4.
Aikapuskurin suurin lasku 11,19 % osui alun jaksolle 121–130 →
141–150, palautuminen 171–180. Varastopuskurin suurin lasku 28,72 %
jaksolta 2 721–2 730 jaksolle 2 951–2 960, tuotanto −27,28 % ja
kauppa −27,87 %. Ei palautunut aiempaan huippuun seurannan loppuun
mennessä. Aiempi 24,0 %:n lasku palautui. Vaihdettaessa ikkunaa
5, 10 ja 20 kierroksen välillä sekä siirrettäessä alkua puolella
jaksolla suurin lasku vaihtelee 5,9–12,3 ja 26,9–29,2 %. Jälkimmäisen
neljä palautunutta isoa yhteislaskua säilyivät kaikissa kuudessa
vaihtoehdossa. Tämä on kuvaus laskuista ja palautumisista, ei todiste
säännöllisestä jaksosta, hyvin toimivasta taloudesta tai taantuman syystä.

### Tulot ja polkuriippuvuus

Kierrosten 2 501–3 000 henkilökohtaisista 500 kierroksen keskiarvoista
tulovastineen Gini 0,175/0,401, tuotannon arvon Gini 0,227/0,194,
varastoarvon Gini 0,321/0,607. Elintason ja tuotannon arvon
järjestyskorrelaatio +0,625/−0,038 mutta elintason ja tulovastineen
+0,993/+0,982. Jälkimmäinen ei ole riippumaton havainto, koska
tulovastine sisältää kulutuksen. Huomattavaa on, että eriarvoisemman
elintason taloudessa valmistuksen arvo jakautui tasaisemmin.

101–3 000: kun lasketaan ensin kullekin henkilölle oma keskielintaso
ja vasta sitten väestön mediaani, järjestys vaihtuu: 13,92/18,48.
Pitkän ajan henkilökeskiarvon p10 8,87/6,72. Ylimmän kymmenyksen
osuus kierroskohtaisesti ryhmitellen 16,24/61,87 %, henkilöajan
keskiarvoista 14,06/42,29 %. Kierroksilta 101–200 viimeisille
sadalle keskielintaso laski yli viidenneksen 16,57/27,83 %:lla.
Tulovastineen järjestyskorrelaatio kierroksilta 501–600 viimeisille
sadalle 0,249/0,153. Yksilöiden asema ei siis ole vakio,
mutta hetkellinen eikä pitkäkestoinen epätasaisuus sinänsä kelpaa
virheen tunnusmerkiksi.

### Mitä sama ihminen kokee?

[Aikajakaumat](experiment_results/price_long_welfare.json),
[laskenta](scripts/price_consumption_history.py). Laske ensin kunkin
henkilön jakauma kierroksilla 101–3 000, sitten näiden tunnuslukujen
mediaani väestöstä. Kumpikin koe alkaa samoista yksilöistä. Vertailu
ei tarkoita, että nämä henkilöt saisivat samat myöhemmät mahdollisuudet.

| Henkilön oma historia | Aikapuskuri | Varastopuskuri |
|---|---:|---:|
| Aritmeettinen keskielintaso | 13,92 | 18,48 |
| Tavallinen kierros (mediaani) | 15,20 | 8,71 |
| Geometrinen keskiarvo | 12,49 | 8,99 |
| Keskiarvo ilman henkilön parasta kymmenesosaa | 13,14 | 11,54 |
| Parhaiden 10 %:n osuus henkilön elintasolukujen summasta | 15,01 % | 43,01 % |
| Henkilön alaraja 10. prosenttipisteessä | 6,24 | 1,49 |
| Alkuperäisen korin mediaani | 1,59 | 1,07 |
| Sadan kierroksen jaksojen keskiarvojen mediaani | 14,93 | 11,88 |
| Henkilön heikoin sadan kierroksen keskiarvo | 5,26 | 3,02 |
| Kierroksia alle kaksinkertaisen perustason | 1,21 % | 14,88 % |
| Pisin tällainen jakso, kierroksia | 19 | 39 |
| Pisin yli 1 % odotuksista vajaa jakso, kierroksia | 6 | 13 |

Jaksot ovat peräkkäisiä, eivät päällekkäisiä. Katkaisu havaintoajan
rajoilla. 66,57 % saa korkeamman aritmeettisen keskiarvon varastopuskurilla,
mutta 40,23 % koko väestöstä saa juuri tällöin matalamman oman mediaanin.
Korkea keskiarvo ja matala tavallisen ajan elintaso voivat syntyä
**samalle henkilölle**, eivät vain väestön vaihtuville ryhmille.
Geometrinen keskiarvo on herkkyyskoe suhteellisille laskuille, ei
oletus agenttien hyötyfunktiosta. Huippujen poistaminen ei puolestaan
ole hyvinvoinnin oikea mitta, vaan kuvaa riippuvuutta huipuista.

### Mistä ero syntyy kirjanpidossa?

[Tulovastineen erittely](experiment_results/price_long_accounts.json)
ja [tarkistus](scripts/price_trade_income.py). Arvota jokaisen kierroksen
kaikki erät samoilla kyseisen kierroksen valmistuskustannusarvioilla;
varastosta vain määrämuutos. Tulovastine = kulutus + varaston määrämuutos
= tuotanto + saadut netot − annetut brutot − pilaantuminen − laskentajäännös.
Kyse ei ole rahapalkasta, toteutuneesta kauppiaan katteesta eikä
kummankaan osapuolen kokemasta tappiosta. Vaihtohävikki sisältyy
jo nettoihin. Koko talouden suhteellinen tasepoikkeama viimeisellä
500 kierroksella alle 2 × 10⁻⁹.

| Kierrokset 2 501–3 000, henkilöä ja kierrosta kohti | Valmistus | Nettosiirrot | Pilaantuminen ja jäännös | Tulovastine |
|---|---:|---:|---:|---:|
| Aika, alin tulokymmenys | 6 020 | −2 662 | 7 | 3 350 |
| Aika, ylin | 10 571 | −379 | 463 | 9 729 |
| Varasto, alin | 9 277 | −6 823 | 19 | 2 435 |
| Varasto, ylin | 10 994 | +11 826 | 1 567 | 21 253 |

Kymmenyksiin jako saman ajanjakson tulosta valikoi ääripäät.
Kun varastopuskurin asema lukitaan **edellisen** 500 kierroksen
tulovastineella, seuraavan jakson alin ja ylin saavat 2 955 ja
16 379, valmistavat 8 190 ja 10 554 ja saavat nettosiirtoja
−5 197 ja +7 107. Aikapuskurilla samoin luokiteltujen tulovastineet
ovat 4 298 ja 8 634, nettosiirrot −2 031 ja −1 242.
Ero liittyy sekä tuotantoon että vaihdannan kautta saatuihin määriin
ja arvostuksiin. Ei todista syyksi lahjakkuutta, sijaintia, välitystä
tai virheellistä hintaa.

Kierrosten 2 981–2 990 tulovastineen ylin kymmenesosa
valmisti 13,20/64,81 % ja kulutti 14,32/55,24 % seuraavien
kymmenen kierroksen aikana sekä valmistetusta että muille
kulutukseen päätyneestä jäljitetystä määrästä. Kahden tai useamman
välikäden reiteillä ensimmäisenä välittäjänä 9,21/22,68 %,
kaikkien välitettyjen toimitusten viimeisenä välittäjänä 7,84/19,66 %.
Tehollisen kumppanilaajuuden aiempi kärki vastaavasti ensimmäisenä
9,21/22,68 %:n sijasta 14,59/35,39 %. Aiempi asema ennakoi
eri tehtäviä eri tavoin. Nämä ovat fyysisiä osuuksia ja etenkin
varastopuskurin tulokseen vaikuttaa hyvin suuri määrä pieniä
harvinaistuotteita. [Tarkista myös tuotepainot](DISTRIBUTION_CHAINS.md).
Suurista määristä ei voi päätellä, että ylin kymmenys ansaitsi
saman osuuden vaihdannan arvosta tai maksuvalmiushyödystä.

## Sama koe 3 000 ja 10 000 hengellä 24.12.2026

[Parivertailu](experiment_results/price_matched_scale.json),
[mittaus](scripts/price_matched_scale.py). Kaksi siementä, 2129 ja
2131, sama kokeellinen Rust-kirjasto, 30 tuotetta ja 100 aktiivista
tuttavapaikkaa. Kaikki kahdeksan taloutta alusta kierrokseen 500.
Asetuksissa muuttuu parin sisällä vain väestö. Sama siemen **ei**
tee väestöistä samoja henkilöitä eikä takaa samoja kauppakumppaneita.
Tuttavapaikkojen määrä säilyy, osuus muista henkilöistä pienenee
3,33 %:sta 1,00 %:iin. Koe ei erota väestön kasvua verkoston
suhteellisen tiheyden muutoksesta.

**401–500.** Ensin lasketaan jakauma kullakin kierroksella, sitten
kierrosten keskiarvo. Gini koskee toteutunutta kulutusta, ei tuloja
tai varastojen arvoa. Viimeinen sarake on eri mittaus: kunkin henkilön
oma mediaanitaso koko jaksolla 101–500, näistä mediaani.

| Sääntö | Siemen | Väestö | LS | Mediaani | p10 | Gini | Kiinteä mediaani | Henkilö 101–500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aika | 2129 | 3 000 | 13,06 | 13,42 | 4,91 | 0,279 | 1,422 | 10,94 |
| Aika | 2129 | 10 000 | 12,96 | 13,23 | 5,18 | 0,272 | 1,417 | 11,31 |
| Aika | 2131 | 3 000 | 13,07 | 13,59 | 4,89 | 0,275 | 1,484 | 11,26 |
| Aika | 2131 | 10 000 | 12,85 | 12,78 | 5,18 | 0,274 | 1,422 | 11,29 |
| Varasto | 2129 | 3 000 | 22,47 | 7,16 | 1,39 | 0,690 | 1,088 | 6,38 |
| Varasto | 2129 | 10 000 | 24,17 | 7,11 | 1,34 | 0,704 | 1,086 | 6,39 |
| Varasto | 2131 | 3 000 | 23,87 | 7,23 | 1,33 | 0,703 | 1,079 | 6,19 |
| Varasto | 2131 | 10 000 | 23,84 | 7,28 | 1,35 | 0,701 | 1,088 | 6,40 |

Aikapuskurilla suuremmassa väestössä viimeisen sadan kierroksen
keskiarvo ja mediaani laskevat vähän, mutta p10 nousee kummallakin
siemenellä. Varastopuskurilla suunta riippuu siemenestä. Henkilön
pidemmän jakson mediaanien mediaani nousee kaikissa neljässä parissa,
mutta kahdessa alle 0,03. Varastopuskurin 10 000 hengen ajossa
henkilöiden 400 kierroksen **keskiarvojen** mediaani on 11,32/11,27,
selvästi mediaanien mediaania suurempi: harvat korkeat jaksot
vaikuttavat myös saman ihmisen keskiarvoon. Ei näyttöä, että
väestön kasvu yksin tuottaisi olennaisen elintasoloikan tai että
tasaisempi tai epätasaisempi jakauma olisi itsessään mallivirhe.

**Suhdannekysymys.** Yllä kuvattuja laaja-alaisia vähintään 5 %:n
laskuja, joissa tuotanto ja kaupankäynti laskevat ja aiempi LS-taso
saavutetaan uudestaan, kierroksilla 101–500 (10 kierroksen lohkot,
alkaen 101): aikapuskurilla pienessä väestössä 3/2 ja suuressa 2/1;
varastopuskurilla 0/3 ja 2/1. Suurimmat LS-laskut 10 000:lla
12,34/11,31 % ja 22,78/20,95 %, laskettuna myös kesken jääneistä
ja vähemmän laajoista laskuista. Lohkon leveydellä 5/10/20 ja
siirtämällä alkua puoli lohkoa löytyi suurissa ajoissa 0–3
tiukat ehdot täyttävää jaksoa. Alttiutta vaihtelulle näkyy, mutta
ei luotettavaa arviota jaksosta tai kääntymisajasta.

**Harvinaiset g0–g7 ja kustannukset, 401–500, %**. Siemenet
järjestyksessä 2129 / 2131. Maksu on tapahtumaosuus kulutushankintojen
vastikkeista, arvomaksu samojen vastikkeiden bruttomäärä painotettuna
antajan omalla myyntirajalla. Kierto on dashboardin
`rare_goods_exchange_media_share`, ei maksuosuus. Kitkan nimittäjä
on tuotannon aika-arvo, ei kaupan määrä.

| Sääntö | N | Maksu | Arvomaksu | Kierto | Kitka |
|---|---:|---:|---:|---:|---:|
| Aika | 3 000 | 19,78 / 16,74 | 15,02 / 12,76 | 10,96 / 11,00 | 26,40 / 25,98 |
| Aika | 10 000 | 18,70 / 19,11 | 13,20 / 13,99 | 11,20 / 10,97 | 26,14 / 26,10 |
| Varasto | 3 000 | 24,32 / 25,31 | 22,98 / 24,66 | 5,20 / 4,84 | 33,57 / 34,72 |
| Varasto | 10 000 | 26,70 / 26,64 | 25,83 / 25,68 | 4,33 / 4,58 | 36,20 / 35,35 |

Varastopuskurilla harvinaisten osuus maksuista kasvoi, mutta osuus
kiertomittarista pieneni kummallakin siemenellä. Kun 10 000 hengen
taloudessa henkilö käytti tällä kierroksella harvinaista tuotetta
maksuun, samalla nimikkeellä sai vähintään kahta eri tuotetta
noin 35 %:ssa henkilö–maksuväline–kierroksista, muilla nimikkeillä
31 %:ssa. Aikapuskurilla vastaavasti 29–30 % ja 38–39 %.
Vertailu koskee toteutunutta käyttöä, ei tilaisuutta tai
maksuvalmiusmotiivia. Eri mittareiden muutosta ei voi kuitata
yhdellä rahan syntyä koskevalla luvulla. [Ketjuvertailu](DISTRIBUTION_CHAINS.md)
erottaa tähän liittyvän tavaravirran, ei ostajan aikomusta.

**Tarkistus.** Pienissä 143 251 270 toteutunutta vaihtoa, suurissa
477 457 644. Uudelleen hinnoittelussa kaksi negatiivista poikkeamaa,
molemmat 10 000 / 2131 / varastopuskuri: kierroksella 63 toimijat
4000 ja 9582, kierroksella 463 toimijat 579 ja 1157. Kummankin
hyväksyntäero f32:lla +1 viimeisen paikan yksikkö ja f64:llä
lievästi negatiivinen. Toteutunut Y/X oli kahden vastakkaisen
rajan aritmeettinen keskiarvo. Suurempi laskennallinen tappio enintään
0,0000220 eli 2,53 × 10⁻⁹ vastikkeesta ja 7,42 × 10⁻⁹ kitkasta.
Ei muutosta hyväksyntäehtoon. Näitä lukuja ei lisätä 3 000 kierroksen
kokeen määriin, sillä 2129:n alku on sama.
