# Keräily, tukku ja jakelu vaihtotaloudessa

## Ennalta määritelty tarkastelu 23.12.2026

Kysymys ei ole vain siitä, monenko henkilön tarpeen valmistaja ehtii kattaa.
Voiko useilta erikoistuneilta tuottajilta lähtenyt tavara ylittää heidän
oman kumppanipiirinsä ja päätyä samoja väliportaita pitkin laajaan
kulutukseen? Tarkista myös päinvastainen mahdollisuus: yksi valmistaja voi
toimittaa tukkuun ilman keräilyä tai jakaa suoraan itse.

Tulkinta elintarvikkeilla: useat tilat toimittavat pieneriä kerääjälle,
joka toimittaa harvemmille vastaanottajille; tukku kokoaa ja jakaa eri
kerääjien virtoja; paikallinen myyjä palvelee useita kotitalouksia.
Sama toimija voi hoitaa usean tehtävän. Tämä on testattava rakenne, ei
oletus kaikkien tuotteiden normaalista reitistä. Mallissa ei ole eri tuotteita
toisikseen muuttavaa jalostusta, rekkakuormia, reittejä tai sopimuksia. Edes
toteutunut keräily ei sellaisenaan osoita logistista mittakaavaetua.

### Havaintoyksikkö ja päättelyrajat

1. Jäljitä kunkin **tuotteen** molemmat tavaravirrat toimijoiden
   oikeassa vuorojärjestyksessä. Ei yleistä ostajan tai myyjän suuntaa.
   Jokaisessa siirrossa lähteeltä poistuu brutto, vastaanottajalle jää netto.
   Pilaantuminen on eri tapahtuma. Varastosta syödään omalla vuorolla ennen
   hankintoja. Suora tarpeen tyydytys päättää jäljen heti.
2. Erottele omaan käyttöön tehty tuotanto, tuntematon alkuvarasto, suora
   toimitus, yksi välikäsi, kaksi välikättä ja vähintään kolme välikättä.
   Erota paluut samalle ihmiselle ja liian pitkät jäljet. Älä korvaa
   puuttuvia lenkkejä sillä, keiden kanssa olisi voinut vaihtaa.
   Kaikki vaiheet ajoitetaan, mitään tulevaa erää ei saa käyttää aiemmin.
3. Perusyksikkö on lopulta **kulutettu nettomäärä**. Sama litra lasketaan
   vain kerran, ei joka kaupasta. Ei pelkkää agenttilaskentaa tai
   agenttiroolilipun tulkintaa. Käyttämättä jäänyt tai pilaantunut tavara
   ei ole toimitusta loppukäyttäjälle. Ilmoita erikseen osuus kaikesta
   kulutuksesta ja ulkoa tulleesta jäljitetystä kulutuksesta. Näytä
   tuotekohtainen kuva myös silloin kun suurivolyymiset hallitsevat summaa.
4. Yksilöityjä eriä ei synny simulaatiossa. Pura sama historia kahdesti,
   ensin vanhin erä ensin (FIFO) ja sitten uusin ensin (LIFO), myös
   pilaantumisessa. Nämä ovat mahdollisia kirjanpitoja, eivät todettuja
   päätöksiä eivätkä matemaattisia minimi- ja maksimirajoja.
   Älä kutsu tuntematonta alkusaldoa tuottajaksi. Raportoi alkusaldon
   vaikutus; jätä ennen mittausjaksoa aikaa sen kiertämiseen.
5. Kauppojen ketju ei vielä kerro tarkoitusta. Myös maksuväline saattaa
   päätyä kulutukseen. Erota ainakin, onko välissä luovutettu juuri tätä
   tuotetta oman välittömän tarpeen saamiseksi. Erottelu perustuu
   tarpeen tyydyttymiseen, ei kaupankäynnin aloittajan nimikkeeseen.
   Tämä ei määritä rahaa eikä tee jäljelle jääneistä puhdasta jakelua.

### Rakenteet ennen mittauksia

Käytä vain tunnetusta tuotannosta lähteneitä, loppuun kulutettuja,
palautumattomia toimituksia. Laske kullekin henkilö–tuote-parille
tehollinen kumppanimäärä N = (summa määrästä)^2 / summa(neliöistä).
Laske määrät samoista kulutetuista yksiköistä, ei eri aikaan kerätyistä
rooleista. Pieni häntä ei saa muuttaa yhden tilan toimintaa keräilyksi.

- **Keräily**: ensimmäinen välikäsi. Tämän kohdan tulovirta tulee suoraan
  tuottajilta. Tuottajien N vähintään 3 ja vähintään kaksinkertainen
  seuraaviin vastaanottajiin nähden. Erottele edelleen välittäjälle
  jatkunut virta ja suoraan päättynyt toimitus.
- **Loppujakelu**: viimeinen välikäsi. Lopullisten kuluttajien N vähintään
  3 ja vähintään kaksinkertainen välittömiin toimittajiin nähden.
- **Tukku**: sisempi välittäjä, joka saa välittäjiltä ja toimittaa
  välittäjille. Kummankin puolen N vähintään 2. Ilmoita rinnalla
  konvergenssi ja hajaantuminen ilman tätä ehtoa.
- **Yhdistetty toimija**: sama välikäsi sekä ottaa suoraan valmistajilta
  että toimittaa suoraan kuluttajille, kummankin N vähintään 3.
- **Koko rakenne**: samat kulutukseen päätyneet yksiköt kohtaavat
  erillisen kerääjän, vähintään yhden tukkurin ja loppujakelijan oikeassa
  järjestyksessä. Vertaa lyhempiin ketjuihin ja laske erikseen
  kerääjä → jakelija ilman erillistä tukkua. Testaa myös löysempi
  tunnistus (N vähintään 2 ja suhde vähintään 1,5, sisällä molemmat
  vähintään 1,5), ettei tulos riipu yhdestä kynnysarvosta.
- **Pysyvyys**: tunnista tehtävät ensin yhdessä jaksossa, edellytä
  seuraavassa jaksossa samoja henkilö–tuote-tehtäviä. Erottele
  samojen tehtävien ja täsmälleen samojen kauppasuhteiden pysyvyys.
  Mittaa samalla valmistajien ja perille päätyneiden virtojen
  keskittyminen sekä loppukäyttäjien määrä valmistajaa kohden.
  Kumulatiivinen tavoittavuus ei yksin todista verkostorajan ylitystä,
  koska tuttavat vaihtuvat.

Nämä ovat havaintorajoja, eivät agentin sääntöjä. Vähäinen keräily
voi kertoa myös hyvin keskittyneestä tuotannosta tai suoran jakelun
edullisuudesta. Vahva keräily ilman jatkojakelua ei ole sama ilmiö kuin
laaja, pysyvästi porrastunut jakeluketju. Vertaa [verkostoasemaan](NETWORK_AND_DISTRIBUTION.md).

Lisätarkistus: laske eri vaiheiden yhteisesiintymän vertailutaso
tuotteittain, samanpituisissa ketjuissa, erikseen suoran vastiketavaran
käytön kanssa ja ilman. Kerro vaiheiden määräpainotetut osuudet
keskenään ja ryhmän määrällä. Tämä säilyttää tehtävien yleisyyden,
ei tuttavuusverkostoa. Se on kuvaileva vertailutaso, ei simulaatio
tai merkitsevyystesti. Tarkista myös, kuinka paljon jälkipuoliskon
tavarasta kulkee alkupuoliskolla tunnistettujen henkilöiden kautta
vaatimatta samanaikaista uutta luokitusta.

Erottele **toimijan tehtävä** ja **yksittäisen erän kokoaminen**.
Kirjaa jokaisen toteutuneen tavaransiirron järjestysnumero. Tarkista
vähintään kolmen luovutuksen toimituksista, yhdistyikö samassa toisessa
luovutuksessa eri alkuperien tuotetta ja jakautuiko sama toiseksi viimeinen
luovutus usealle loppukäyttäjälle (kummassakin N ≥ 1,5, eli esimerkiksi
75/25 käy, 99/1 ei). Raportoi yhteisesiintymä myös erikseen koko ketjussa.
Kriteeri koskee vain niitä osuuksia, jotka päätyivät kulutukseen samassa
mittausikkunassa, ei koko lähetetyn kuorman koostumusta. Se aliarvioi
myöhemmin kulutettavan erän monipuolisuutta. FIFO- tai LIFO-tulos ei ole
erätunnisteilla havainnoitu todellinen käyttäytyminen.

## Tekninen mahdollisuus ja kysyntä

Jos perustarve on b, kaikkien yhteinen aika T, historian kerroin h
ja aktiivisuuden säilyvä osuus d, kokonaan yhdelle tuotteelle
erikoistuneen lahjakkaan tekijän ylärajan saa kiintopisteestä
Q = T e ja h b e² = 1 + Q/(1−d), huomioiden taitolattian.
Tämä ei toteudu, ellei tuotantoa voida jatkuvasti myydä tai varastoida.
Äärellisen kysynnän D tapauksessa käytetään laskennassa todellista
valmistusmäärää D/k eikä Q:ta taitoa laskettaessa (k yhtä suurta
valmistajaa). Jokainen välitys, jossa säilyy osuus r, kasvattaa
tarvittavan lähtömäärän kertoimeen 1/r. Neljässä peräkkäisessä 90 %
siirrossa kuluttaja saa 65,61 %. Tämä on herkkyyslaskelma, ei mitattu
läpinäkyvyys. Vastikkeen kitkaa, varastohävikkiä tai tarvetta hankkia
muut tuotteet ei ole mukana. Laske erikseen valmistus-, myynti- ja
jakelukyky.

Esimerkki kehitysaineistosta 3 000/30/100, kierros 500, siemenet
2111 ja 2113, buffer (ei hold): g0:n tavoite oli 300–428 perusyksikköä
henkilöä kohti. Valmistajia oli 204–208, tehollisesti 33–39, suurimman
osuus 6,2–6,3 %. G29:n tavoite oli 1,43–1,47 kertaa perustarve,
valmistajia 1 992–2 251, tehollisesti 193–257, suurimman osuus 1,4 %.
Kopioitaessa nämä kysyntätasot 10 000 hengelle g0:n valmistajaksi
riittäisi teoriassa yksi riittävästi harjaantunut agentti. **Havaittu**
paras taito riittäisi koko ajalla ilman hävikkiä vain 7 359–9 728
henkilölle. G29 tarvitsisi vähintään 104–107 tekijää ilman hävikkiä,
158–163 edellä oletetulla neljän siirron hävikillä. Ei 10 000 hengen
ajotulos. Ei oletusta, että kysyntä tai oppiminen pysyisi samana.

Jos jokainen 10 000 hengestä kuluttaisi jokaista 30 tuotetta
20-kertaisen kiinteän peruskorin, tuotekohtaisten minimien summa
olisi 9 457 ilman hävikkiä ja 14 402 neljällä 90 % siirrolla.
Yleisen g29:n osuus vastaavasti 1 450 ja 2 210. Tämä on karkea
kapasiteettivertailu, ei kokonaisoptimi. Kokonaislukuisten minimien
summa voi yliarvioida työvoimatarvetta, jos työntekijä valmistaa
useaa tuotetta. Näillä ehdoilla myös laskettu murto-osien työaika
ylittää käytettävissä olevan ajan jälkimmäisessä tapauksessa.
100 tuotteella aikabudjetti vaihtuu 9 455:stä 338 350:een.
Tuotemäärän kasvattaminen ei siten ole pelkkä testi siitä, montako
nimikettä mahtuu sadan tuttavan piiriin.

[Laskelma](scripts/price_capacity.py) ja [lähtötiedot ja herkkyysluvut](experiment_results/price_capacity_buffer.json).

## Ensimmäinen aineisto 23.12.2026

[Avattava raportti](experiment_results/price_distribution.html) toimii ilman
palvelinta. [Ensimmäisen vertailun luvut](experiment_results/price_distribution_validation.csv)
ja [auditointipolut](experiment_results/price_distribution_validation.json).
Siemenet 2129 ja 2131, 3 000 henkilöä, 30 tuotetta ja 100 aktiivista
tuttavapaikkaa. Kaikissa vertailuissa lasketaan kaikki vaihtoehdot,
suoritetaan vuorot sarjassa ja uudelleensuunnitellaan kaupan jälkeen.
Kolme aiemmin valittua [päätössääntöä](PRIVATE_BUDGET_CHECKS.md), ei
muutoksia talouteen. Kaksikymmentä kierrosta jäljen muodostamiseen ja
kaksikymmentä kulutuksen mittaamiseen, kolme ajankohtaa.
Yhteensä 18 ikkunaa, 720 toistettua kierrosta ja 56 781 345 toteutunutta
vaihtoa. Päätösten, hintojen, tarjousten ja 78 mittarin toistuminen
tarkistettiin joka kierroksella. Ensimmäiset kaksi vaihtoehtoista
eräkirjanpitoa ja niistä riippumaton varovainen alaraja on laskettu
myös erillisistä toistoista. Aiemmasta erikseen talletetusta aineistosta
tarkistettiin lisäksi [kierrosvaiheet](experiment_results/price_chain_phases.json).
Nämä ovat laskennan tarkistuksia, eivät uusia satunnaisotoksia.

Luvut ovat osuuksia **samassa ikkunassa jäljitetystä ulkopuolisesta
kulutuksesta**. Painotus tuoteryhmän sisällä kulutetulla määrällä, ei
hinnalla. Siemenillä ja kirjanpitotavoilla sama paino; kaksi kirjanpitoa
ei lisää riippumattomien ajojen määrää. Eri rivien tehtävät voivat
koskea samaa yksikköä. Mittarit eivät perustu simulaation roolikoodiin.

| Kierrokset 321–340, % | Peruskori | Aikapuskuri | Varastopuskuri |
|---|---:|---:|---:|
| Vähintään yksi välikäsi | 26,47 | 35,55 | 36,21 |
| Ei havaittua tuottajan ja käyttäjän suoraa suhdetta | 24,91 | 33,38 | 34,18 |
| Vähintään kolme välikättä | 3,10 | 5,06 | 4,07 |
| Yksi toimija kokoaa ja jakelee suoraan | 2,45 | 5,48 | 4,37 |
| Erikoistuneen kerääjän kautta | 0,035 | 0,035 | 0,053 |
| Kerääjältä vielä toiselle välittäjälle | 0,013 | 0,017 | 0,020 |
| Loppujakelijan kautta | 17,00 | 21,27 | 23,27 |
| Koko tiukka keräily–tukku–jakelu | 0,0018 | 0,0021 | 0,0028 |
| Sama, luokitus pelkästä tukkukanavasta | 0,0050 | 0,0082 | 0,0079 |
| Sama, lisäksi väljät rajat | 0,033 | 0,062 | 0,058 |
| Useasta alkuperästä itse erässä, ≥ 3 siirtoa | 0,60 | 1,20 | 1,10 |
| Lisäksi jakautuminen usealle loppukäyttäjälle | 0,30 | 0,63 | 0,63 |

Aikapuskurilla välitetty osuus oli jaksoissa 61–80, 171–190 ja
321–340 ensin 41,87 %, sitten 45,18 % ja lopuksi 35,55 %. Vastaavat
varastopuskurin osuudet 41,03 %, 48,38 % ja 36,21 %. Tuotekohtainen
erottelu on olennainen. Viimeisessä ikkunassa g22–g29:n välitetty osuus
oli 59,72/66,74 %, g0–g7:n 28,65/26,63 % (aika/varasto). Usealta
tuottajalta yhdistyneessä erässä vastaavat 3,34/8,26 % ja 0,66/0,36 %.
Tiukasti tunnistetun jakelijan sama tehtävä jatkui ikkunan puoliskosta
toiseen 13,07/16,00 %:ssa jälkipuoliskon toimituksista, kerääjän
0,00042/0,00051 %:ssa. Kyse on kahdesta kymmenen kierroksen jaksosta,
ei elinikäisestä ammatista. Havaittua peräkkäistä vaihtoa ei tule
nimetä tukkukaupaksi tai rahankäytöksi ilman muuta näyttöä.

**Toinen nimittäjä:** kaikesta kulutuksesta välikäsien kautta jäljitettiin
23,20/30,14/30,64 %. Tuntemattomasta alkusaldosta tuli 3,30/4,87/3,56 %
ja paluita sisältäviltä reiteiltä 0,50/0,71/0,88 %. Ainakin
5,25/7,98/12,87 % tarvitsi vähintään kaksi tavaransiirtoa riippumatta
erien purkujärjestyksestä. Tämä alaraja sallii myös paluut, eikä se
mittaa erikoistuneen välittäjän osuutta.

[Alarajan algoritmissa](scripts/price_chain_bounds.rs) annetaan
alkuvarastolle ja omalle tuotannolle edullisin mahdollinen alkuperä.
Jokaiselle toimitukselle yläraja mahdollisimman lyhyestä polusta
lasketaan riippumatta muille toimituksille annetuista eduista. Samaa
kapasiteettia saa käyttää optimistisissa arvioissa eri luovutuksiin.
Paikallista käyttöä varten vähennetään ensin mahdollisimman lyhyttä
varastoa, eikä yhdelle luovutukselle annettu hypoteettinen etu pienennä
muita siirtoja koskevaa ylärajaa. Toisessa laskelmassa käydään
kulutuksesta taaksepäin läpi pakolliset toimitukset ja hyvitetään
lähettäjältä niiden kattamiseen kaikki mahdollinen oma valmistus ja
alkuvarasto ajallaan. Kahden siirron alarajaksi valitaan tuotekohtaisten
alarajojen suurempi, ei summaa. Tarkistukset: molemmat kirjanpitotavat
ja pienet tyhjentävästi luetellut esimerkit. Lyhyet ikkunat ja
optimistiset hyvitykset tekevät alarajasta tarkoituksellisesti väljän.

## Lisäkysymys: kuka tavaran kerää?

Seuraavat erittelyt kirjattiin ensimmäisen tuloksen jälkeen ennen
erillistä mittausta. Ei muutoksia hinnanmuodostukseen tai vaihtoihin.
Tunnista tehtävä vain niistä toimituksista, joilla on vähintään kaksi
välikättä. Nimittäjä on koko jäljitetty ulkopuolinen kulutus.

1. **Itse keräävä tukku**: ensimmäinen välittäjä hankkii vähintään
   kolmelta teholliselta alkuperältä ja toimittaa vähintään kahdelle
   teholliselle jatkovälittäjälle. Tarkista erikseen usean alkuperän
   toteutunut yhdistyminen samassa luovutuksessa ja sitä seuraava jako.
2. **Erillinen kerääjä ja heti sen jälkeen tukku**: kerääjän lähteet
   vähintään kolme ja vähintään kaksi kertaa jatkoasiakkaiden määrä.
   Seuraavan välittäjän hankintalähteitä ja seuraavia välikäsiä on
   kumpiakin tehollisesti vähintään kaksi. Tässä tukun molempien
   puolten laskentaan kelpaavat vain jatkovälittäjille päätyvät
   toimitukset. Älä edellytä loppujakelijan erikoistumista. Tiukemmassa
   rinnakkaistarkistuksessa huomioi molemmin puolin vain erikoistuneilta
   kerääjiltä edelleen välittäjille päätyvät yksiköt. Vertaa myös
   tapaukseen, jossa suoraan loppukäyttäjille jakeleva keskus kelpaa.
3. **Sekahankinta**: yhdistä suoraan valmistajilta ja ensimmäisiltä
   välittäjiltä tukun kautta edelleen välittäjille toimitetut virrat.
   Sama toimittaja lasketaan vain kerran. Yhteensä vähintään kaksi
   tehollista lähdettä ja jatkoasiakasta; hankinnoista kumpaakin,
   suoraa ja erikoistuneen kerääjän kautta tulevaa, vähintään 10 %.
   Sama erä lasketaan yhteenlasketussa osuudessa vain kerran, vaikka
   sen reitille osuisi molempia tapauksia.
4. Tiukkojen rajojen lisäksi yllä mainitut väljät rajat. Kahden lähes
   yhtä suuren toimittajan 60/40-jako antaa vain 1,923 tehollista.
   Lisääntyvä osallistujamäärä ei takaa tehollisen määrän kasvua.
   Rivit eivät ole summattavia eivätkä kaikki sisäkkäisiä.

Tulkinta: välittyvätkö saman tuotteen yksiköt tosiasiallisesti vai
ainoastaan samaan aikaan saman henkilön kautta? Onko usean alkulähteen
yhdistäminen pysyvästi eri tehtävä kuin vähittäisjakelu? Vertaa
saman siemenen 3 000 ja 10 000 hengen ikkunat, ei kahden siemenen
keskiarvoa yhden uuden siemenen tulokseen. Tutki pidemmät jaksot
erikseen. Vertaile ensin samojen tuotteiden tuloksia, koska
tuotejakauman muutos yksin muuttaa määräpainotettua kokonaistulosta.

### Mitä elintarvikeketjusta voidaan verrata?

[FAO:n kuvaus keräilymarkkinoista](https://www.fao.org/4/a0159e/a0159e03.htm)
erottaa tuottajien toimitusten kokoamisen, tukkukaupan ja vähittäisjakelun
sekä suorat toimitukset ja toisen osapuolen lukuun tehdyt ostot.
[Eurostatin meijeritilaston kuvauksessa](https://ec.europa.eu/eurostat/cache/metadata/EN/apro_mk_esqrsmk_at.htm)
meijerin hankinta voi tulla tilalta tai keräilykeskukselta. Toimialan
sisäisiä siirtoja ei pyritä laskemaan vuosikokonaisuuteen toistuvasti.
[Meijereiden keräämä määrä](https://ec.europa.eu/eurostat/databrowser/product/page/tag00037)
ei siksi mittaa erillisen kerääjän osuutta, ketjun pituutta eikä kaikkea
tilan tuotantoa. Vertailuun tarvittaisiin myös toimitusten vastapuolet.
[Maidon keräilyssä](https://www.fao.org/dairy-production-products/processing/collection-and-transport/en)
pienerien kuljetus, pilaantuvuus ja etäisyys voivat tehdä yhteisestä
järjestelystä hyödyllisen. [Valion kuvaama osuuskuntarakenne](https://www.valio.fi/yritys/osuustoiminta/)
ei ole sarja riippumattomia tavarakauppiaita. Myös [tilastoluokituksessa
välityspalvelu](https://data.census.gov/profile/425120_-_Wholesale_Trade_Agents_and_Brokers?codeset=naics~425120)
erotetaan omaan lukuun ostavasta tukkukaupasta.

Sama maitoauto voi noutaa kymmeneltä tilalta käymättä kymmentä omaan
lukuunsa tehtyä kauppaa. Malli näkee hallinnan siirrot mutta ei erillistä
kuljetuspalvelua. Tukkuliikkeen omat hankinnat tai yksi keräävä ja
jakeleva kauppias voivat olla järkevämpi rakenne kuin useiden itsenäisten
välittäjien ketju. Raakamaidon muuttuminen juustoksi vaatisi lisäksi
tuotteiden välisen valmistusreseptin. Esimerkin nykyiseen laskentaan
sopiva analogia on muuttumaton tuote, esimerkiksi saman laatuluokan
perunat. Rakenne ei kerro, olisiko kuljetuksessa oikeasti säästetty.

Lisähavainnot, eivät agentin uusia lähtötietoja:

- Alun omassa tuttavaluettelossa niiden valmistajien määrä, joiden
  tavaraa myöhemmin todettiin päätyneen jonkun toisen kulutukseen.
  Päällekkäiset, oma tunniste ja tyhjät paikat pois. Kyseessä on
  jälkikäteen havaittu mahdollisuus, ei saatavissa ollut tarjous.
  Vertaa ensimmäisen vastaanottajan lähteitä, edelleen luovuttamia
  lähteitä sekä jatkovälittäjälle luovuttamia lähteitä erikseen.
  Jälkimmäisissä myös toisen osapuolen aloittamat ja myöhemmillä
  kierroksilla syntyneet suhteet kelpaavat. Nämä eivät ole yhden
  suljetun ryhmän peräkkäisiä todennäköisyyksiä.
- Kun erä jakaantuu, seuraa läpäisyä kertomalla sen toteutuneet
  netto/brutto-suhteet. Perille päätyneen määrän q osuus alkuperäisestä
  on q jaettuna tällä kertoimella. Raportoi 1 − Σq / Σalkuperä.
  Ei mukaan vastikkeiden kitkaa, varaston pilaantumista tai tavaraa,
  jota ei kulutettu tässä ikkunassa. Toinen luovutus mitataan myös
  erikseen perille tulleella määrällä painotettuna. Laske kuormakoko
  kerran kutakin luovutusta kohti. Läpinäkyvyys ei ole
  kiinteän lastauskustannuksen malli; eräkoon ja hävikin yhteys ei
  yksin osoita keräilyn vaikutusta.
- [Väestökoon vertailussa](scripts/compare_price_chains.py)
  osuuksien muutoksen kaksi osaa ovat Σ (w₀+w₁)/2 × (s₁−s₀)
  ja Σ (s₀+s₁)/2 × (w₁−w₀), missä s on tuotteen sisäinen osuus,
  w nimittäjää vastaava tuotteen paino. Ensimmäinen on muutos
  samoissa tuotteissa, toinen koostumusvaikutus. Tarkista summa
  ennen siemen- tai eräkirjanpitokeskiarvoja. Samalla siemenellä
  väestökoon vaihto ei säilytä verkostoa tai kaikkia satunnaispolkuja.

### Kenen kautta ja kenen hyväksi?

Ryhmittele ihmiset kulutusjakson ensimmäisellä puoliskolla
[tulovastineen, elintason ja muiden lähtömittarien](NETWORK_AND_DISTRIBUTION.md)
mukaan. Tasan olevat jaetaan kymmenysrajalla painoin. Vertaile heitä
**vasta jälkipuoliskolla valmistettujen ja kulutettujen** tavaroiden
valmistajina, ensimmäisinä välittäjinä, muille välittäjille toimittajina,
viimeisinä jakelijoina ja loppukäyttäjinä. Nimittäjä on koko kyseisen
tehtävän jäljitetty määrä. Vertaa myös, mikä osuus kulkee jo ensimmäisellä
puoliskolla samalle tuotteelle samaa tehtävää hoitaneiden kautta tai
saman tehtävän aiemman kärjen kautta. Kärki on enintään väestön kymmenys.
[Menetelmä](scripts/price_chain_people.py). Päällekkäisiä rooleja
ei summata. Jälkipuoliskon vaatimus aliedustaa hitaasti kulkevia eriä.
Tämä ei ole ansaittu kate eikä satunnaistettu koe asemasta.

[Tämän tarkistuksen](scripts/price_collection.py) eräkoko on toisen
luovutuksen koko bruttomäärä, vaikka kulutukseen olisi ehditty jäljittää
vain osa siitä. Eräkoko lasketaan luovutusta kohti, ei joka käyttäjälle
uudestaan. Suurempaan erään siirtynyttä määrää verrataan sen oman
ensimmäisen luovutuksen koko nettomäärään. Mitataan siis toteutunutta
tavaran yhdistymistä, ei geneeristä tilauskokoa. Koko reitin
vaihtohävikissä saman alkuperäerän osat jaetaan lopputoimituksille
niitä vastaavin osuuksin. Sekä vaihtoehtoiset varaston purkujärjestykset
että tämä kohdistus oletetaan; varaston todelliset tapahtumat,
siirtojen brutot ja netot ovat havaintoja.

## Painotus, toisto ja kontrollit

Mittayksikön vaikutusta ei voi ratkaista nimeämällä yhden tuotteen
yksikkö toisen yksikön arvoiseksi. [Uudelleenpainotus](scripts/price_chain_indices.py)
lukee kutakin toistoa edeltävän tilan hajautussumman perusteella.
Aikapuskuri ja varastopuskuri rinnakkain, siemen 2129.
Tarkastelun 2 981–3 000 kustannusarvio on kierrokselta 2 950.
Se on markkinataulun `average_price`: aiemman tuotannon ja uuden
yksikkötyön painotettu arvio, joka päivittyy vain, kun tuotantomäärä
ylittää kysynnän päivitysehdon. Ei myyntihinta eikä toteutuneen
logistiikan kustannus. Nämä painot ovat vain tutkijan käytössä.

| 2 981–3 000, % aika / varasto | g0–g7:n paino | Välitetty | Vähintään kolme välikättä | Itse keräävä tukku | Kerääjä ennen tukkua |
|---|---:|---:|---:|---:|---:|
| Jäljitetty ulkopuolinen määrä | 27,53 / 92,16 | 24,57 / 25,68 | 4,19 / 2,66 | 2,805 / 0,998 | 0,0066 / 0,0127 |
| Määrä × jakson oma kustannusarvio | 8,86 / 28,45 | 36,95 / 49,98 | 9,72 / 15,80 | 6,182 / 7,002 | 0,0139 / 0,1747 |
| Tuotteet tasapainoin | 26,67 / 26,67 | 33,62 / 50,84 | 8,82 / 17,17 | 5,663 / 7,021 | 0,0091 / 0,1563 |
| Alkuperäinen tarve × yhteinen kustannus | 0,15 / 0,15 | 55,83 / 57,55 | 20,22 / 21,83 | 13,230 / 12,345 | 0,0193 / 0,3875 |

Yhteinen kustannus = tuotekohtainen geometrinen keskiarvo kahden
säännön alkutilan arvioista. Alkuperäisen korin painotus antaa
g22–g29:lle 80,18 % painosta. Se on vertailu samalla teoreettisella
korilla, ei toteutunut rakenne. Myös toteutuneet määrät voi arvottaa
samoilla kustannuksilla. [Painot ja luvut](experiment_results/price_distribution_weights.json).

[Hajotelma](experiment_results/price_chain_comparisons.json):
varastopuskuri − aikapuskuri, 2 981–3 000. Välitetyn määrän ero
+1,11 prosenttiyksikköä = +18,15 samoissa tuotteissa ja −17,04
tuotejakaumasta. Suoraan keräävän tukun ero −1,807 = +1,448 − 3,255.
Siten osuuden lasku ei osoita yleistä jakeluverkoston heikkoutta.
Erillinen kerääjä ennen tukkua oli kuitenkin kaikilla painoilla
paljon harvinaisempi kuin itse keräävä tukku. Tasapainoin viidessä
myöhäisessä otoksessa aikapuskurin osuudet erilliselle keräilylle
olivat 0,009–0,014 %, varastopuskurin 0,122–0,156 %. Ei näyttöä
väistämättömästä siirtymisestä erilliseen keräilyportaaseen.
Roolit ovat mahdollisesti päällekkäisiä, eivät vaihtoehtoisia
tavaraluokkia. Erillistä kerääjää ei rajoiteta vain tukuilleen
myyvään tukkukauppiaaseen: yksi havaittu erä erikoistuneelta
kerääjältä voi riittää, jos tukulla on muitakin jatkovälittäjille
toimittavia hankintalähteitä.

### Kontakti ei vielä merkitse keräilyä

Kierroksilla 2 981–3 000 lähtöverkossa vähintään kolme kyseisen
tuotteen muille toimittanutta valmistajaa oli 99,37/99,68 %:lla
henkilö–tuote-pareista, tehollisesti kolmelta 77,05/37,19 %:lla.
Ainakin kolmen valmistajan toimituksia tuli 67,25/34,09 %:lle.
Kolmen eri alkuperän tavaraa edelleen luovutti 24,20/12,49 % ja
toiselle välittäjälle asti 15,03/8,65 %. Viimeinen ehto vähintään
kolmella tehollisella alkuperällä: 4,13/1,38 %. Alkutilan henkilöiden
painona on koko otoksen jäljitetty toimitusmäärä muille, ei yksittäiselle
ostajalle tarjottava määrä. Onnistuneesta saatavuudesta ei voi päätellä
hintaa, toimituksen oikea-aikaisuutta eikä agentin tietoisuutta.

Usean alkuperän toisissa siirroissa 59,69/76,11 % perille saadusta
määrästä oli ensimmäistä vastaanotettua suuremmassa erässä.
Muissa vastaavissa siirroissa 18,38/24,92 %. Toisen luovutuksen
vaihtohävikki 9,19/7,75 % kootuissa ja 9,98/7,66 % muissa.
Kokoaminen ei siis johdonmukaisesti poista kitkaa. Koko reitillä
suoran toimituksen laskennallinen menetys 11,37/8,07 %, yhdellä
välikädellä 19,95/16,12 %, kahdella 28,60/23,85 % ja vähintään
kolmella 47,25/41,37 %. Reitit valikoituvat. Tätä ei voi suoraan
tulkita saman erän lähettämisen lisäkustannukseksi.

### Ennen seuraavaa koetta: samat suhteet vai vain samannäköinen ketju?

[Tarkistus](scripts/price_chain_repeats.py) jakaa kulutusjakson tasan.
Luokittele kummassakin puoliskossa vain saman puoliskon aikana sekä
valmistettu että kulutettu, tunnettu ja silmukaton tavara. Sama tuote
ja sama tehtävä on tunnistettava erikseen kummassakin jaksossa.
Raportoi jälkimmäisen puoliskon tehtävään päätyneestä määrästä:

- Ensimmäinen välittäjä hoiti tehtävää jo aiemmin; molemmat väliportaat
  hoitivat tehtävää, eivät välttämättä keskenään.
- Sama suunnattu toimijapari esiintyi jo aiemmin samassa tehtävässä;
  tiukemmin myös sama valmistaja toimitti parin kautta.
- Rinnalla sama aiempi linkki ilman roolivaatimusta, ja verrokkina
  aiempien roolilinkkien yleisyys kaikilla saman tuotteen, siirtoluvun
  ja välittömän maksukäytön luokan reiteillä. Painota verrokkia
  tarkastellun tehtävän jälkipuoliskon määriä vastaavasti. Tämä on
  kuvaileva vertailutaso, johon kohdekin sisältyy, ei tilastollinen
  riippumattomuusoletus tai koe siitä, mitä ilman kerääjää tapahtuisi.
- Laske erikseen eri kerääjä–tukku-suhteet sekä näillä siirtyneet erät.
  Kuluttajille jakautuminen ei lisää alkupään erien lukumäärää.
  Vastaava ensimmäinen linkki itse keräävällä tukulla on tukku → jatkojakelija.

Lyhyiden otosten lisäksi ennalta valittu väestöparin tarkistus:
alku kierrokselta 300, 150 kierroksen seurannan jälkeen jakso
451–500 jaettuna kahtia. Pidempi jakso muuttaa myös todennäköisyyttä
saavuttaa roolirajat. Siksi sitä ei pidä tulkita lyhyiden otosten
trendin seuraavaksi vertailukelpoiseksi havaintopisteeksi.
Pitkän toiston aloitus menee päällekkäin 321–340-otoksen kanssa;
päällekkäiset tarkistukset eivät kasvata riippumattomien otosten määrää.

### Ennakkorajat ennen 10 000 hengen reittitarkistusta

Aikaisempi kokoarvio perustui kehitysaineiston kysynnän kertomiseen.
Mittaa 3 000/30/100 ja 10 000/30/100, molemmat säännöt, 2129.
Tarkista myös toisella aiemmin käytetyllä 3 000:n siemenellä 2131.
Samat kulutusjaksot 61–80, 171–190, 321–340 ja 451–500.
Käytä ensisijaisesti saman tuotteen havaintoa ja vierekkäin
määräpainotusta, tasapainotusta ja alun kustannusarvioita. Ilmoita
kumpikin suunta, suuruusluokka ja molempien kirjanpitotapojen
vaihtelu. Kaksi siementä ei riitä muodolliseen tilastolliseen
päättelyyn. Erottele myös 3 000:n ajot keskenään.

- **Kapasiteetti ja tavoittavuus.** Käytä kummankin väestön omia
  kysyntöjä ja parhaita havaittuja taitoja kierroksilla 300 ja 500.
  Erottele aktiivit, tehollinen määrä ja ensimmäinen osuus kaikesta
  valmistuksesta. Vertaa jäljitettyjen lähtöjen suurimman tuottajan
  koko asiakasmäärään, teholliseen asiakasmäärään ja niihin, jotka
  saivat vähintään 10 % tai puolet jäljitetystä ulkoisesta saannistaan
  kyseiselle nimikkeelle. Etäasiakkaaksi hyväksytään vasta, jos ei
  havaittu edes yhden suunnan tuttavuutta eikä suoraa vaihtoa minkään
  tuotteen osalta koko toistossa. Tieto ennen toistoa jää avoimeksi.
- **Ketjun muoto ilman roolirajaa.** Jokainen siirtoluku 1–5 erikseen.
  Laske saman tavaran kulutukseen päätyneelle määrälle tuottajien,
  välivaiheiden ja käyttäjien lukumäärät ja teholliset määrät.
  Neljän siirron reitillä testaa N0 > N1 > N2 < N3 < N4 ja erikseen
  vain N0 > N1 sekä N3 < N4. Tee testi tuotteen sisällä ennen
  yhdistämistä. Samanlainen ryhmäkeskiarvo voisi syntyä, vaikka
  yksikään tuote ei täytä ehtoa. Muoto ei yksin tunnista tukkuja:
  yhdellä suurella tuottajalla ensimmäinen ehto on mahdoton.
  Toista ilman reittejä, joilla tavara annettiin välitöntä käyttöä
  vastaan. Tämä ei takaa, ettei tavara palvelisi toisessa vaihdossa
  maksuvälineenä.
- **Sama lähetys kahdessa tulkinnassa.** Vertaa jälkimmäisen puoliskon
  uudelle tavaralle samalla tuotteella, suunnatulla tapahtumatunnuksella,
  samoilla osapuolilla sekä brutoilla ja netoilla tunnistettua toista
  siirtoa. Raportoi yhteiset sekä vähintään toisen luokittelemat
  siirrot. Yksi todellinen siirto voi päätyä moneen erilaiseen
  loppukäyttöön. Yhteinen siirto ei edellytä identtistä edeltävää
  tai seuraavaa polkua. Havainnollistava esimerkki on etusijalla,
  jos kumpikin kirjanpito osoittaa sekä aiemman tehtäväparin että
  usean alkuperän yhdistymisen erässä. Sitten kokoaminen, sitten toisto.
  Ryhmän sisällä tasatilanteessa ensimmäinen tuote ja siemen,
  tuotteen sisällä suurempi molempiin kirjoihin kohdistettu määrä
  (pienempi kahdesta), erässä kummankin kirjan suurin jäljitetty osa.
  Ei edustava eikä tilastollinen alaraja.
- **Oliko useampi lähde pakollinen?** [Erillinen Rust-lukija](scripts/price_assembly_bounds.rs)
  pitää agentin ja tuotteen varastosaldon sekä jokaisen välittömän
  toimittajan mahdollisen enimmäisosuuden. Jokainen enimmäisosuus
  saa yksin täyttää jäljellä olevan varaston; mitään tiettyä erää ei
  oleteta luovutetuksi. Tuntemattomalle alkuvarastolle ja omalle
  tuotannolle annetaan sama suosiollinen kohtelu. Suorilta valmistajilta
  saaduista hankinnoista lasketaan varmoiksi vain netto-osat, joita
  luovuttaja ei olisi mitenkään voinut kattaa alkuvarastolla tai
  aiemmilla hankinnoillaan. Loput lisätään vapaaseen massaan.
  Jos vastaanotettu netto ylittää vapaan massan ja yhden (kahden)
  suurimman ylärajan, eri toimittajia tai suoria valmistajia täytyy
  olla ainakin kaksi (kolme). Testaa myös, tarvitaanko ensimmäisen
  lisäksi yli 10 % tai 25 % erästä. Marginaali 10⁻⁶ + 10⁻⁹ × netto.
  Pieniä pyöristysrajoja ei tulkita näyttönä.
- Tämä viimeinen ehto mittaa tavaran koostumusta juuri kyseisessä
  luovutuksessa ja antaa kitkan kohdistua kokonaan muille osille.
  Tarkastellaan tapahtumia ja tapahtumien koko nettomäärää, ei
  kulutusta, asiakkaita tai vain sitä osaa, joka tuli toiselta
  toimittajalta. Erottele varastovaihtojen molemmat suunnat, suoraan
  kulutukseen tullut ja viimeksi mainitusta vastikkeena luovutettu
  tavara. Myös paluut ja käyttämättä jäänyt tavara ovat mukana.
  Erillisessä ristiintarkistuksessa kysytään, kuinka moni yhteinen
  toinen siirto läpäisee tämän ehdon. Ehdon täyttyminen ei tarkoita,
  että kaikki lähetyksen lähteet päätyivät juuri kyseiselle kuluttajalle.
  Täyttymättä jääminen ei osoita yhtä alkuperää.

[Erilliset testit](tests/test_price_collection.py) erottavat
6 → 2 → 1 → 2 → 6 -ketjusta yhden henkilön monta toimitusta,
jakautuneen lähetyksen, saman tuottajan kaksi kauppaa, vanhan
varaston ja vaihtuvat yhteistyökumppanit. Alarajojen laskennassa
riippumattomat tuotteet voidaan käsitellä peräkkäin tiedoston
osissa; vaihtokaupan molempien tavaroiden taseet tarkistetaan, ei uutta
kauppapäätöstä. Lyhyet kontrollit todentavat vaihtoehtoiset
osamäärät yksiosaista toteutusta vasten. Keskusmuistista riippumatta
ei koskaan hajoteta talouden päätöksentekoa erillisiin tuoteryhmiin.

### Lisäkoe: edeltääkö hajautunut tuotanto keräilyä?

Ensimmäisen siemenen kierroksen 500 kapasiteettia ja varhaisinta
3 000:n toistoa katsottu. Käytä tätä seuraavassa ennustekokeessa
kysymyksen muodostamiseen, ei riippumattomana vahvistuksena.
Erota kaksi kysymystä: suosivatko monet valmistajat erillistä
kerääjää vai voiko saman tehtävän hoitaa itse keräävä tukku?
Älä oleta, että kokoaminen on tarpeen harvinaiselle tai yleiselle
tuotteelle vain sen numeron perusteella.

- Vierekkäiset aineistot päättyen 80 → 190, 190 → 340 ja 340 → 500.
  Myöhemmän otoksen jälkipuoliskon aikana tuotettu ja jo kulutettu
  tavara, erikseen itse keräävä tukku ja ennen tukkua toimiva kerääjä.
  Myös jo aiemmalla puoliskolla samassa tehtävässä olleen suhteen
  kautta kulkeneet määrät. Nimittäjä on koko tuon tuotteen tuoreeksi
  tunnistettu ulkopuolinen toimitusmäärä. Uusi erä ei ole vanhaa
  varastoa, vaikka vanha varasto voi vaikuttaa hankintapäätökseen.
- Selittäjä on aikaisemman jakson kierroksittaisten tehollisten
  valmistajamäärien keskiarvo. Raportoi tuotekohtainen järjestysyhteys,
  rinnalla saman tuotteen siementen välisen eron yhteys myöhempään eroon.
  Erota samaan suuntaan, vastakkaiseen suuntaan ja tasan menneet tuotteet.
  Osuus on usein nolla: kaikki tuotteet mukaan, ei valikointia tuloksen mukaan.
- Opeta kummallakin siemenellä erikseen 30 tuotteen kuvaileva lineaarinen
  malli ja testaa toisella saman kokoisen talouden, ajankohdan ja
  päätössäännön siemenellä. Vakiotermi ja log(g+1), sitten lisäksi
  edellisen ikkunan vastaava osuus, sitten log(teholliset valmistajat).
  Rajaa ennuste välille 0–1. Vertaa tuote- ja siemenkohtaisesti samalla
  painolla absoluuttista virhettä sekä neliövirhettä. Rinnalla vakio
  nolla ja muuttumaton edellinen osuus. Sovitus tehdään jälkikäteen
  erikseen kummallekin eräoletukselle. Tämä ei ole tulevaisuuden
  ajanjaksoista erillinen ennustetesti, eikä mittareita anneta agenteille.
- Pidemmästä yhden siemenen aineistosta vain ajallinen yhteys, ei
  siementen välisen ennustekyvyn koetta. Kaksi pääsiementä ja näiden
  kuvailevat erot eivät erota kausaalista vaikutusta kysynnästä,
  toiminnan kypsyydestä, säilyvyydestä tai verkoston muutoksesta.

## Ensimmäinen toimitustason tarkistus 23.12.2026

[12 ikkunaa](experiment_results/price_repeat12.html) ja
[eräkohtaisista rajoista lasketut määrät](experiment_results/price_repeat12_proof.csv).
3 000/30/100, molemmat puskurit, 2129 ja 2131, kolme 20 kierroksen
kulutusjaksoa ja kussakin 20 aiempaa seurantakierrosta. 480 toistettua
kierrosta ja 37 926 640 vaihtoa. Toteutunut sama vaihto ei yksin kerro,
mistä eri lähteistä sen tavara tuli. Tarkistus koskee vasta jälkipuoliskolla
valmistettua ja silloin myös kulutettua tavaraa.

| Toisen luovutuksen luokitus | Ainakin yksi kirjanpito | Molemmat | Molemmissa koottu erä | Molemmissa toistuva suhde | Molemmissa koottu ja toistuva |
|---|---:|---:|---:|---:|---:|
| Itse keräävä tukku toimittaa jatkovälittäjälle | 136 257 | 15 291 | 515 | 1 183 | 57 |
| Erillinen kerääjä toimittaa tukkuun | 970 | 17 | 8 | 0 | 0 |
| Usealta erikoistuneelta kerääjältä usealle jatkovälittäjälle | 17 | 0 | 0 | 0 | 0 |

Summat vain kaikista tuotteista, keskenään päällekkäisiä tehtäviä ei
summata. Ensimmäisen rivin 15 291 lähetyksestä 523 vaati saldon
perusteella vähintään kaksi eri toimittajaa ja 32 vähintään kaksi
eri suoraa valmistajaa. Jälkimmäisen rivin 17:stä luvut ovat 5 ja 0.
[Tuotekohtainen yhteisraja](scripts/price_collection_proof.py):
57 kootusta ja toistuvasta ensimmäisen rivin tapauksesta vähintään
yksi ja enintään viisi täytti myös kahden suoran valmistajan
saldokriteerin. Tämä ei ole yläraja todelliselle keräilylle.
Tapahtumakohtainen yksimielisyys on paljon heikompaa kuin rakenne
osuuksissa voisi antaa ymmärtää. Kumpikaan kirjanpito ei todista
todellista alkuperää, eikä samaa tunnistettua toimitusta lasketa
uudestaan sen jakautuessa useille loppukäyttäjille.

Kierroksilla 321–340 normaali koko jakson mittari antoi itse keräävän
tukun osuudeksi 3,493/1,969 % ja erillisen kerääjän kautta tukkuun
0,0169/0,0136 % jäljitetystä ulkopuolisesta toimitusmäärästä
(aika/varasto, siemenillä ja kirjoilla sama paino). Nämä eivät ole
osuuksia yllä olevista lukumääristä. 10 000 hengen reittitarkistus
sekä [aiemman hajautumisen ennustekoe](scripts/price_collection_prediction.py)
odottavat päivityksen jälkeistä jatkoa.

## Lisäkysymys ennen tuottajavertailua 23.12.2026

Neljän siirron reitin loppupää näyttää leventyvän usein, alkupää
harvemmin (3 000, 321–340). Syntyykö myös keräilyverkkoja, vaikka
niiden koko ei riitä hallitsemaan koko tuotteen reittejä? Toimittaako
pieni valmistaja monelle suoraan vai jääkö sen tuote jakamatta?

1. Käytä jaksoa 451–475 luokitukseen, 476–500 tulokseen, aikapuskuri
   ja varastopuskuri, 3 000 ja 10 000 henkeä, 2129 ja 2131.
   Henkilö ja tuote yhdessä ovat havaintoyksikkö. Jaa ensimmäisessä
   jaksossa varastoon tuottaneet tuotekohtaisesti alimpaan puoliskoon,
   seuraavaan 40 %:iin sekä ylimpään 10 %:iin, tasatulokset painoin.
   Erota nollatuottajat omaksi vertailuksi. Välitön omavalmistus
   ei mene jakeluun. Myös omaan käyttöön jäävä varastotuotanto kelpaa:
   älä valikoi aineistoa tulevan myynnin perusteella.
2. Jäljitä vain myöhemmin sekä valmistettu että kulutettu tavara.
   Vertaa saman jakson riippumattoman pitkän jäljityksen tuoreisiin
   määriin ja tehtäväosuuksiin kummallakin käyttöjärjestyksellä.
   Ilmoita kaikki henkilöt, jatkaneet tuotantoa, muille perille
   toimittaneet ja vähintään kolme tehollista suoraan kuluttavaa
   vastaanottajaa tavoittaneet. Erittele myös ne, joilla oli vain
   epäsuoria toimituksia. Laske määrät lisäksi erikseen,
   tuoteryhmässä yhtä suurin nimikepainoin ja toteutunein määrin.
3. Erota suora loppukäyttö, yksi välikäsi, useita välikäsiä,
   itse keräävä tukku ja erillinen kerääjä ennen tukkua. Raportoi
   näiden lisäksi ensimmäisen välikäden monelta harvalle kulkeva
   virta, vaikka seuraava osapuoli ei täyttäisi tukun ehtoa.
   Tarkista, syntyykö keräilijän oman tuotevirran kaventumista,
   vaikka koko tuotteen toimijamäärä ei ensimmäisessä vaiheessa
   pienenisikään. Nämä eivät ole toisensa poissulkevia osuuksia.
4. Näytä myös jälkipuoliskon varastoon valmistettu määrä,
   suoraan omalta hyllyltä kulutetut ja ulkoisille käyttäjille
   päätyneet määrät. Jäljittämättä jäänyt osa ei tarkoita tappiota:
   varastoon jääminen, vaihtokustannukset, pilaantuminen ja rajatut
   reitit ovat kaikki mahdollisia. Hidas kierto voi pudota pois.
   Aiempi tuotanto ei ole agentin koko eikä maantieteellinen sijainti.
   Tämä on jälkikäteinen ryhmävertailu, ei tuotanto- tai ostosääntö.

### Mitä verrataan valmistajan koon suhteen?

[Toimituslaskenta](scripts/price_supplier_routes.py) pitää mukana myös
aineistossa havaitun maksukäytön. Herkkyystarkistuksessa jätetään
luokitusta ja nimittäjää muuttamatta osoittajasta pois ne erät, joissa
tavara annettiin jossakin ketjun vaiheessa suoraan kulutukseen menevän
tavaran vastikkeeksi. Varastoon vaihdettujen tavaroiden tarkoitus ei ole
tiedossa. Tätä rajausta **ei** pidä tulkita rahakäytön ylärajaksi.

[Pienet vastaan suuret](scripts/price_supplier_contrasts.py) vertaa
kunkin tuotteen sisällä pienten ja suurten **aiempien** valmistajien
myöhempiä osuuksia. Jos tavara päätyy perille mutta ketju puuttuu,
havainto on nolla. Jos toimituksia ei ole, osuus niistä puuttuu.
Jokainen tunnusluku lasketaan vain niille tuotteille, joille havainto on
molemmilta ryhmiltä, molemmilta siemeniltä ja kummallakin kirjanpidolla.
Tuotteet, siemenet ja kirjanpidot saavat yhtä suuren painon. Näytä
nimikkeiden määrä ja vaihteluväli neljästä siemen- ja kirjanpitoparista.
Koon vaikutusta ei tunnisteta kausaalisesti. Vähäinen valmistus voi
johtua esimerkiksi lyhyestä toimintahistoriasta tai ostajien puutteesta.

Tarkista myös tulos, johon puuttuva myynti **vaikuttaa**: montako
aiemmin valmistanutta valmistaa edelleen ja monenko tavaraa päätyy
muualle. Määräosuus kaikesta myöhemmin varastoon valmistetusta
(`traced_share`) ei ole sama kuin epäsuorien reittien osuus ulkoisiin
toimituksiin asti päätyneestä tavarasta (`one_share + onward_share`).
`direct_clients` mittaa vähintään kolme tehollista suoraa loppuasiakasta
tavoittaneiden osuutta ulkopuolisille toimittaneista, ei asiakkaiden
keskimääräistä lukumäärää.

### Jälkitarkistus: sama kauppa eikä pelkkä sama toimijapari

Kysymys täsmentyi 2129:n 10 000 hengen varastopuskurin g15-esimerkin
jälkeen. [Yhteistarkistus](scripts/price_collection_joint.py)
toistaa 301–500:n saman tapahtumavirran alkuperäisestä tarkisteesta
lähtien. Se ei tuota uutta taloutta eikä lisää siementen määrää.
Kohde on yhden suunnan fyysinen luovutus, jonka molemmat
varastokirjanpidot tunnistivat samassa tehtävässä saman tuotteen
toisena siirtona. Vertaa seuraavia ehtoja:

- `pooled_repeat`: molemmissa kootuksi luokiteltu erä ja samassa
  tehtävässä aiemmin samalla tuotteella toiminut suunnattu pari.
  Kirjanpidot voivat tunnistaa eri aikaisemmat lähetykset.
- `pooled_same_prior`: vähintään yksi sama suunnattu aikaisempi
  lähetys molemmissa kirjoissa kierroksilla 451–475. Jälkimmäinen
  havainto eri toimituksesta ja eri tuotannosta kierroksilla 476–500.
- Vastaanotettuun nettoon tarvittiin vähintään kahta tai kolmea eri
  toimittajaa. Vielä vahvempi ehto: vähintään kaksi tai kolme
  suoraan itse tuotetun tavaran toimittajaa. Koko erän ehto, ei
  välttämättä juuri tietylle loppukäyttäjälle saakka seuranneen osan.
  Näyttö voi puuttua, vaikka valmistajia todellisuudessa oli monta.

[Alkuperäisten marginaalien rajat](scripts/price_collection_proof.py)
testataan tapahtumatason leikkauksille. Vaikka saldoraja ei riipu
kirjanpidon järjestyksestä, tehtäväluokitus riippuu. Näin erotetaan
toistuva paikallinen tehtävä, saman erän yhdistely ja alkuperän
pakollinen monipuolisuus. Ne eivät yhdessäkään osoita tietoista
erikoistumista keräilijäksi tai kuljetuspalvelun olemassaoloa.

## Väestökoe ja keräilyn ennustaminen 24.12.2026

**Tuotteiden harvinaisuusero riittää erikoistumisen mahdollisuuteen,
mutta ei yksin synnytä yhtä valtakunnallista toimittajaa.** Erotettava
(1) kykeneekö joku teoriassa tuottamaan, (2) kenelle tavara päätyy ja
(3) minkälaiset toimijat kokoavat sitä. Näyttöä on eniten suoraan monelta
hankkivan ja usealle kauppiaalle toimittavan tukun kaltaisesta toiminnasta.
Sitä edeltävä erillinen kerääjä on paljon harvinaisempi.

[Selattava aineisto](experiment_results/price_distribution.html) ja
[tunnusluvut](experiment_results/price_distribution.json) sisältävät
yhteensä 54 ikkunaa ja 482 253 177 kauppaa laskettuna kunkin toiston
alusta. Mukana on päällekkäisiä ajanjaksoja, erillisiä aiempia kontrolleja
ja pidemmän kokeen näytteitä. Luku ei ole itsenäisten havaintojen määrä.
Väestövertailu on kahdeksan taloutta: siemenet 2129 ja 2131, 3 000 ja
10 000 henkeä, 30 tuotetta, kaikki 100 kontaktipaikkaa, kaksi eri
puskurisääntöä. A = aikapuskuri (`buffer-hold`), V = varastopuskuri
(`stocked-hold`). Taulukoissa siemenillä sama paino; eräkirjoista
esitetään kahden tulkinnan keskiarvo ellei toisin mainita. Ei neljää siementä.

### Tekninen ja havaittu kapasiteetti

[Mitattu kysyntä ja tekniikka](experiment_results/price_measured_capacity.json).
Alla 10 000 henkilön toteutuneesta tilasta. Valmistajat ja teholliset
valmistajat ovat yhden kierroksen virtoja. Viimeiset sarakkeet ovat
oletuksia: kaikki käyttävät koko tuotantoajan yhteen tuotteeseen ja
saavuttavat taitokäyrän tasapainon, ei varaston lisäystä eikä
pilaantumista. Luvut ovat kahden kokonaislukutuloksen keskiarvoja.

| Sääntö, kierros | g0 valm. / tehollisia | Nopeimman g0-kapasiteetti, henkeä¹ | g0 / g7 / g29, ei kitkaa² | g0 / g7 / g29, 4 siirtoa² |
|---|---:|---:|---:|---:|
| A 300 | 717 / 93 | 16 964 | 1 / 40 / 109 | 1 / 60,5 / 166 |
| A 500 | 713 / 129 | 8 226 | 1 / 43,5 / 116,5 | 1 / 66 / 177,5 |
| V 300 | 1 101 / 41 | 41 184 | 1 / 86 / 98 | 1 / 131 / 149 |
| V 500 | 1 159 / 58 | 13 999 | 1 / 82 / 104,5 | 1 / 125,5 / 159 |

¹ Nykyinen suurin valmistusnopeus × koko aika / kyseisen väestön
keskiarvotarve. Yksikkönä ihmisten määrä ennen kitkaa. Ei todellinen
asiakasmäärä eikä pitkän ajan erikoistuneen tuottajan nopeus.
² Tarvittavia eri valmistajia, jos taito on jo kehittynyt ja
jokaisessa vaiheessa jää 90 % tavarasta (oikeanpuoleinen sarake).
Tämä 90 % on vertailuoletus eikä mitattu keskiarvo.

Kierroksella 500 havaituilla taidoilla, neljän tällaisen vaihdon jälkeen
ja täysipäiväisesti valmistettuna g0:aa riittäisi 5 312–5 482 henkilölle
(A) tai 8 142–10 228 henkilölle (V). Vain yksi neljästä ylittää 10 000.
Suurimman valmistajan todellinen osuus g0:n tuotannosta oli 2,38–2,47 %
(A) tai 4,92–5,19 % (V), ei lähelläkään koko markkinaa. Saman henkilön
taitoa ei saa monistaa vaivatta muille. Malli ei myöskään lupaa koko
väestön havaittua kysyntää yhdelle myyjälle. Näitä lukuja ei voi summata
kaikkien tuotteiden yhteiseksi hyvinvointioptimiksi.

### Kuinka kauas suurimman toimittajan tavara päätyy?

Kulutukset 451–500, jäljitys ja kontaktit 301–500. Lasketaan erikseen
kunkin tuotteen ulkopuolisille perille päätyneellä määrällä suurin
alkuperäinen toimittaja, ei yhden kierroksen suurinta valmistajaa.
Etäinen = alkuperäisen valmistajan ja loppukäyttäjän välillä ei näy
kummankaan suunnan tuttavuutta eikä suoraa kauppaa millään tuotteella
koko 200 kierroksen aikana. Ei tietoa sitä aikaisemmasta suhteesta.
10 % ja 50 % ovat osuuksia juuri kyseisen henkilön kyseisen tuotteen
jäljitetyistä **ulkoa** saaduista määristä. Lukumäärät eivät ole samanaikaisia
kontakteja. Kaikki-sarakkeeseen riittää pienikin jäljitetty osuus.

| Väestö ja sääntö, g0 | Suurimman osuus | Kaikki | Teholliset | Vähintään 10 % | Etäiset ≥10 % | Etäiset ≥50 % |
|---|---:|---:|---:|---:|---:|---:|
| 3 000 A | 5,15 % | 1 501 | 208 | 304 | 152 | 11 |
| 10 000 A | 1,83 % | 2 049 | 229 | 329 | 140 | 11 |
| 3 000 V | 10,10 % | 1 515 | 116 | 547 | 327 | 40 |
| 10 000 V | 3,09 % | 2 386 | 96 | 538 | 284 | 35 |

10 000:n A-ajossa jopa 10 %:n etäraja vaihtelee välillä 92–184, V:ssä
276–292. Tuotteen g29 vastaavat keskiarvot ovat 48 ja 61. Tarkistettaessa
**kaikkia** toimittajia, ei vain suurinta, yksikään tuote ei ylitä sataa
etäistä vähintään puolet saavaa käyttäjää (enimmillään 21/72 A/V
10 000:ssa ja 31/76 3 000:ssa). On todellista jakelua yli tuttavapiirin,
mutta monelle asiakkaalle toimitus on vain osa useilta saaduista määristä.
Sadan kontaktin raja ei estä tätä, eikä se myöskään pakota ketjuun.

### Muuttuuko toimitusrakenne?

[Parittainen vertailu](experiment_results/price_chain_scale.csv).
Luvut ovat prosentteja jäljitetystä ulkopuolisille päätyneestä
nettomäärästä, ellei erikseen mainita. Päämittaus 451–500. Tuntemattomasta
alkuvarastosta tuli 0,046–0,112 % ja samalle toimijalle palaavista
ketjuista 0,82–0,86 % kaikesta kulutuksesta ryhmäkeskiarvoissa. Näitä
ei ole lisätty normaaliin jakeluun. Määritelmät voivat olla päällekkäisiä.

| Havainto | 3 000 A | 10 000 A | 3 000 V | 10 000 V |
|---|---:|---:|---:|---:|
| Vähintään yksi välikäsi | 32,71 | 33,23 | 32,92 | 33,14 |
| Ei havaittua suoraa suhdetta | 27,56 | 31,60 | 27,99 | 31,62 |
| Vähintään kolme välikättä | 5,53 | 5,50 | 3,53 | 3,67 |
| Itse keräävä tukku | 5,565 | 5,707 | 2,795 | 2,903 |
| Edellinen, yhdistelmä samassa erässä | 0,721 | 0,739 | 0,556 | 0,552 |
| Erillinen kerääjä ennen tukkua | 0,01642 | 0,01704 | 0,01164 | 0,01532 |
| Edellinen, yhdistelmä samassa erässä | 0,00419 | 0,00475 | 0,00532 | 0,00549 |
| Koko ketju erillisine tehtävineen | 0,00175 | 0,00228 | 0,00155 | 0,00174 |
| Vähintään yksi välikäsi, kaikesta kulutuksesta | 29,39 | 29,87 | 28,90 | 28,96 |
| Varmasti vähintään 2 siirtoa, kaikesta kulutuksesta¹ | 10,85 | 11,06 | 13,24 | 13,08 |

¹ Eri laskenta kuin eräkirjoissa. Saldoraja ei osoita tiettyä ketjua,
ja mukaan voi tulla myös paluita.

- Etätoimitusten osuus kasvoi kaikissa pareissa (A +3,47…+4,57,
  V +3,26…+3,99 prosenttiyksikköä). [Tuotehajotelma](experiment_results/price_chain_comparisons.json)
  antaa A +4,04 = +4,09 samojen nimikkeiden sisällä − 0,05
  tuotejakaumasta, V +3,63 = +4,43 − 0,81 (pyöristys).
  Samalla sadan kontaktin peitto on suuremmassa väestössä pienempi.
  Tämä on tavoittavuutta, ei todiste suuremmasta tehokkuudesta.
- 10 000:ssa ulkoisen välityksen osuus (A/V) oli 61–80 noin 42/42 %,
  171–190 noin 46/48 %, 321–340 noin 35/37 % ja 451–500 noin 33/33 %.
  Ensimmäisissä ikkunoissa on vain 20 kierrosta esihistoriaa ja 20
  mittausta. Etäisyyttä tai alkuvaraston osuutta ei voi verrata
  viimeiseen ikkunaan ikään kuin havaintoaika olisi sama.
- Painotus muuttaa tulkintaa. Itse keräävän tukun osuus kasvaa raakoina
  määrinä, mutta laskee samanpainoisilla nimikkeillä 9,66 → 9,36 %
  (A) ja 11,34 → 11,13 % (V). [Kiinteän korin ja yhteisen kustannuksen
  painoilla](experiment_results/price_distribution_weights.json) se
  laskee 22,57 → 21,10 % ja 22,97 → 21,66 %. Erillisen kerääjän
  osuudeksi samoilla koripainoilla saadaan 0,021 → 0,023 % ja
  0,170 → 0,216 %. Jälkimmäisen muutos ei ole kaikissa pareissa
  samansuuntainen. Ei valuuttamääräistä liikevaihtoa.
- Kun välittömän tarpeen saamiseksi annettuja tuotteita ei hyväksytä
  ketjuun, 10 000:n A/V-luvut ovat 5,669/2,888 % ja 0,01692/0,01524 %.
  Löysempi tehtäväraja puolestaan antaa 8,908/5,559 % ja 0,08392/0,08492 %.
  Erillinen kerääjä ei siksi puutu vain yhden rajavalinnan vuoksi.
  Suoraan maksetun osuuden poistaminen ei sulje pois kaikkia rahareittejä.
- Kaikilla 30 tuotteella oli neljän siirron reittejä kaikissa kahdeksassa
  taloudessa. Niiden kokonaismäärästä 100 % osui tuotteisiin, joilla
  tehollinen määrä kasvoi viimeisessä vaiheessa; ensimmäisessä vaiheessa
  määrä pieneni 0 %:ssa (A) ja 9,29/4,29 %:ssa (V, 3 000/10 000).
  Yhdessäkään tuotteessa ei syntynyt täyttä viiden kohdan suppiloa
  koko tämän reittiluokan tasolla. Tulos ei muutu poistamalla suorat
  maksureitit tai käyttämällä tavallisia henkilömäärien vertailuja
  suppilon testissä. Paikallinen keräily voi silti olla tärkeää.

### Ennustaako hajautunut tuotanto myöhempää keräilyä?

[Siementen välinen testi](experiment_results/price_collection_prediction.json),
30 tuotetta × 48 suuntaa / kohdemuuttuja. Sama tuote, väestö, sääntö,
erätulkinta ja ajankohta, toinen siemen opettaa, toinen testaa ja
päinvastoin. Ei 1 440 riippumatonta taloutta. Taulukossa keskimääräinen
absoluuttinen virhe **prosenttiyksikköinä**, pienempi on parempi.

| Ennustettava osuus | Aina 0 | Entisellään | Nimike¹ | + aiempi osuus | + teholliset valmistajat |
|---|---:|---:|---:|---:|---:|
| Itse keräävä tukku | 2,6480 | 1,7791 | 1,9570 | 1,4277 | 1,4485 |
| Sama, sama aiempi tehtäväpari | 0,3927 | 0,3556 | 0,4305 | 0,3808 | 0,3874 |
| Erillinen kerääjä ennen tukkua | 0,01881 | 0,01983 | 0,01952 | 0,01990 | 0,01990 |
| Sama, sama aiempi tehtäväpari | 0,00050 | 0,00085 | 0,00104 | 0,00105 | 0,00106 |

¹ Vakiotermi ja log(g+1), ei nimiketunnusta agentin valintasääntönä.

Nimikkeiden välillä aiempi tehollinen valmistajamäärä korreloi myöhemmän
itse keräävän tukun osuuden kanssa (keskimääräinen järjestyskorrelaatio
0,765). Pelkkä tuotejärjestys korreloi vielä vahvemmin (0,854).
Saman tuotteen kahden siemenen **erojen** välinen yhteys on 0,090,
erillisessä keräilyssä −0,016. Ensimmäisessä valmistajien lisääminen
huonontaa myös neliövirhettä 2,47 %. Jälkimmäisessä se parantaa
neliövirhettä 4,35 % aiemman osuuden malliin nähden, mutta ei voita
pelkän nimikkeen mallia. Toistuvan erillisen kerääjän kohdalla 705/720
tuoteparista on tasatuloksia tai vertailu jää sidotuksi. Nollaennusteen
hyvyys absoluuttivirheessä kertoo ilmiön pienuudesta, ei olemattomuudesta.

Näyttö ei tue yleistä sääntöä, jossa hajanaisempi tuotanto itsessään
selittäisi keräilyn kasvun. Vaihtoehtoja ovat tuotteen tarve, oman
tuotannon kannattavuus, säilyvyys, verkoston rakenne ja se, että mallissa
yksi välittäjä voi tehdä molemmat tehtävät ilman erillistä kuljetusta.
Tämä ei ole peruste ohjelmoida agentteihin kerääjän roolia.

### Pienet ja suuret valmistajat samoilla tuotteilla

[Henkilö- ja määrätaulukko](experiment_results/price_suppliers.csv),
[parivertailu ja tuotehajotelma](experiment_results/price_supplier_contrasts.json).
Pieni / suuri = varastoon valmistaneiden alempi puolikas / ylin kymmenesosa
**samalla nimikkeellä** 451–475. Sama henkilö voi kuulua eri tuotteissa eri
ryhmiin. Toimitus on syntynyt ja päätynyt toiselle kulutukseen 476–500.
Kaikki 30 nimikettä mukana samalla painolla, kummallakin siemenellä ja
molemmilla kirjanpidoilla. Osuudet prosentteina, jokaisessa solussa
**pienet / suuret**.

| Aiemman valmistajan myöhempi toiminta | 3 000 A | 10 000 A | 3 000 V | 10 000 V |
|---|---:|---:|---:|---:|
| Valmisti edelleen kyseistä tuotetta varastoon | 47,8 / 99,4 | 47,4 / 99,5 | 27,7 / 97,6 | 28,0 / 97,6 |
| Toimitti ulkopuolisille | 34,9 / 99,3 | 35,0 / 99,4 | 9,4 / 97,3 | 10,5 / 97,2 |
| Toimitti ulkopuolisille, ehdolla että valmisti | 71,6 / 99,9 | 72,4 / 99,9 | 33,2 / 99,7 | 36,9 / 99,7 |
| Ulkopuolisille toimittaneista väh. 3 tehollista suoraa käyttäjää | 35,6 / 99,3 | 35,6 / 99,3 | 24,4 / 91,3 | 23,6 / 90,4 |
| Ulkopuolisille toimittaneista vain välikäsien kautta | 4,47 / 0,03 | 4,71 / 0,02 | 11,88 / 0,21 | 10,85 / 0,34 |
| Valmistetusta määrästä perille muille | 34,0 / 53,5 | 36,7 / 53,4 | 28,6 / 45,2 | 29,2 / 43,3 |
| Perille muille toimitetusta määrästä suoraan | 68,0 / 65,6 | 67,0 / 64,6 | 68,6 / 51,1 | 67,3 / 50,6 |
| Perille muille toimitetusta ≥ 2 välikäden kautta | 12,9 / 14,6 | 13,2 / 14,9 | 14,3 / 24,5 | 14,8 / 25,6 |
| Perille muille toimitetusta itse keräävän tukun kautta | 4,67 / 3,86 | 4,99 / 3,73 | 3,98 / 5,13 | 3,16 / 5,04 |
| Perille muille toimitetusta erillisen kerääjän ja tukun kautta | 0,023 / 0,007 | 0,019 / 0,008 | 0,033 / 0,046 | 0,050 / 0,064 |

**Moni aiempi pieni ei enää valmista tätä tuotetta varastoon**.
Valmistusta jatkaneistakin vain osa sai tuotetta jakson aikana muiden
kulutukseen asti. Tämä ero suurten hyväksi sekä vähintään kolmen
tehollisen suoran käyttäjän ero pitivät jokaisella tuotteella molemmissa
väestöissä ja molemmissa kokeissa. Havainto ei ole osoitus pysyvästä
syrjäytymisestä: toimija voi vaihtaa tuotetta tai roolia, jäädä
varastoimaan, tehdä omiin tarpeisiin tai lopettaa vain hetkeksi.

**Tuottajien määrä ja tuotteiden määrä kertovat eri asioita.**
Aiemmin pienistä suhteellisesti useampi tarvitsi kaikissa havaituissa
toimituksissaan välikäden. Silti pienten suurimmat onnistuneet erät
voivat kulkea suoraan kulutukseen. Nimikkeiden sisällä vain välikäsien
kautta muille toimittaneiden osuus oli pienillä suurempi molemmissa
siemenissä kummallakin kirjanpidolla 29/30 tuotteessa (10 000 A) ja
25/30 tuotteessa (10 000 V), ei yhdessäkään johdonmukaisesti pienempi.
Kaikkien **raakayksiköiden** jäljitetyistä ulkopuolisista toimituksista
aiempien pienten osuus oli 1,42/0,11 % ja suurten 35,77/73,46 % (10 000,
A/V). Jäljellä ovat väliryhmä ja uuden tuotannon aloittaneet. Tämä
ei ole vertailuhintainen arvo-osuus.

**Tuotejakauma voi kääntää vertailun.** Seuraava jälkikäteen tarkennettu
hajotelma käyttää saman tuotteen pienten ja suurten toteutuneiden
nimikepainojen keskiarvoa, ei taulukon tasapainoja. Hajotelma laskettiin
erikseen ennen siementen ja eräkirjojen keskiarvoa. 10 000, pienet miinus
suuret, prosenttiyksikköä koko ulkopuolisesta tuoreesta toimitusmäärästä:

| Reitti | Ryhmien toteutunut ero | Sama tuotejakauma | Koostumus |
|---|---:|---:|---:|
| A, vähintään kaksi välikättä | +2,704 | +0,061 | +2,643 |
| V, vähintään kaksi välikättä | +3,956 | −5,280 | +9,236 |
| A, itse keräävä tukku | +2,675 | +1,529 | +1,146 |
| V, itse keräävä tukku | +1,633 | −0,885 | +2,518 |
| A, erillinen kerääjä ja tukku | +0,0104 | +0,0113 | −0,0010 |
| V, erillinen kerääjä ja tukku | +0,0400 | −0,0050 | +0,0450 |

Esimerkiksi V:ssä vähintään kahden välikäden osuus oli pienillä raakana
11,08 %, suurilla 7,13 %, mutta yhteisellä tuotejakaumalla **pienempi**
pienillä kaikissa neljässä tulkinnassa. Myös 3 000 V:ssä +5,63 =
−6,25 + 11,88. Itse keräävän tukun osuus on 10 000:ssa suurempi
pienillä A:ssa ja suurilla V:ssä myös jätettäessä välitön maksukäyttö
osoittajasta pois (+1,52 ja −0,88). Erilliselle keräilijälle V:n
yhteispainoin lasketun eron merkki vaihtelee. Ei yleistä johtopäätöstä,
että juuri pienten valmistajien pitäisi elättää erillinen kerääjä.
Ryhmien tilanne ei ole satunnaistettu, eikä suora toimitus todista,
ettei muiden luovutusten vastikkeeksi olisi tarvittu välittäjää.

### Ennakkotarkistus: tuottajan oma päätös

Havaittu ero teknisen kapasiteetin ja markkinaosuuden välillä ei kerro,
puuttuuko tekijältä aikaa, kannattavia valmistuskohteita, hyllytilaa vai
asiakkaita. Mittaa seuraavaksi 451–500:n aiemmin tarkastelluista
talouksista ja 2 951–3 000:n pitkien ajojen loppuvaiheesta:

- Kutakin nimikettä kohti mittausjakson alun suurin viimeaikainen
  tuottaja, alun taitavin ja erikseen kunkin kierroksen suurin
  toteutunut tuottaja. Tasatulokset pienimmällä tunnisteella. Tarkista
  myös kärkipaikkojen pysyvyys. Kaikki 30 nimikettä.
- Mittaa tuotanto vuoron alun taidoilla eikä jo opitulla taidolla.
  Netota kumppanien aiemmat vaihdot aikajärjestyksessä ja ota huomioon
  oma käyttö sekä ennen ylijäämätuotantoa tehdyt kulutuskaupat. Erota
  omien tarpeiden työ, syntyneet tavarat, omaan hyllyyn tehty tuotanto,
  toteutuneiden myyntien bruttomäärä ja vapaa tila ennen valmistusta.
- Jäljennä tuotantopäätös. Tarkista henkilöittäin ja nimikkeittäin,
  selittävätkö hyllytilan raja, tuottajan oman arvion alittama
  valmistuskustannus tai kilpailu muiden valmistusvaihtoehtojen kanssa
  sen, miksei aikaa käytetty enemmän tarkasteltavaan tuotteeseen.
  Muuttumatonta päätöstä kuvaavat ehdot voivat olla päällekkäisiä.
  Laske erikseen päättävä ehto ja muut samanaikaiset esteet.
  Ei markkinoiden kysyntäkoetta: myynti voi koskea myös ostettua
  tavaraa, ja hyllyraja voi seurata aiemmista myynneistä.
- Alun taitavimman vaihtoehtoinen kapasiteetti nyt, heti omien
  pakollisten työosuuksien jälkeen ja lisäksi varastorajan kanssa.
  Kaikissa vertailuissa käytetään samaa hetkeä muiden kauppojen
  muuttumatta. Se ei ole koko markkinan tuotantoennuste.

### Kerättiinkö samaan erään pakosta usealta tuottajalta?

[Toimituskohtainen uusinta](experiment_results/price_joint.csv) täsmäsi
aiempiin lukumääriin ja niiden yhteisjakauman rajoihin. Kahden siemenen,
kahden säännön ja kahden väestön yhteensä 4 896 tarkistusriviä
(34 tuotevalintaa, kolme tehtävää ja kuusi ehtoa). Ne eivät ole
riippumattomia havaintoja. Alla lasketaan vain **yksi** kaikkien
tuotteiden rivi kussakin kahdeksassa taloudessa ehtoa ja tehtävää kohti.
Lähetykset ovat jälkimmäisen puoliskon osoitettuja siirtoja, eivät
eräkappaleita, kulutukseen päätyneitä yksiköitä tai toimijoita.

| Käytetty ehto | Itse keräävä tukku | Erikseen kerääjältä tukulle |
|---|---:|---:|
| Sama siirto ja tehtävä molemmissa kirjoissa | 262 141 | 411 |
| Näistä saldo vaatii ≥2 suoraa valmistajaa | 947 | 12 |
| Molemmissa koottu erä | 6 267 | 51 |
| Toistuva suhde, koottu tai ei | 13 573 | 10 |
| Koottu ja toistuva | 727 | 4 |
| Koottu ja toistuva, myös sama aiempi luovutus | 648 | 4 |
| Viimeisen ehdon täyttäviä suunnattuja tuote–toimijapareja | 479 | 1 |
| Näistä 648 / 4 lähetyksestä saldo vaatii ≥2 eri toimittajaa | 281 | 3 |
| Vastaavasti ≥2 suoraa valmistajaa | 76 | 2 |
| Vastaavasti ≥3 suoraa valmistajaa | 10 | 0 |

Kaksi viimeistä ehtoa koskevat **koko jälkimmäistä lähetystä**.
Kymmentä viimeisen rivin tapausta ei lisätä 76:een. Vielä tiukemmalla
vaatimuksella, että tukun laajuusehdot täyttyvät vain erikoistuneilta
kerääjiltä edelleen välittäjille päätyvällä tavaralla, yhteisiä
lähetyksiä ei ollut. Taulukon tehtäviä ei pidä summata markkinaosuuksiksi.

[Esimerkin laskenta](experiment_results/price_joint/10000_2129_stocked-hold.json):
10 000, varastopuskuri, 2129, **g15**, kerääjä 6031 → tukku 6423.
Kuusi samaa aiempaa luovutusta, mm. 66927656. Jälkimmäisellä jaksolla
kymmenen yhteistä luovutusta tällä suhteella, neljä koottua.

| Suuntatunnus | Netto | Reitille kohdistettu, vanhin / uusin ensin | Mitä saldo edellyttää ainakin |
|---:|---:|---:|---|
| 74683086 | 94 237 | 12 260 / 23 038 | 2 suoraa valmistajaa |
| 75527478 | 110 268 | 8 585 / 14 604 | 3 toimittajaa, mukana 2 suoraa valmistajaa |
| 76803224 | 286 037 | 30 695 / 29 364 | 3 toimittajaa, ei näyttöä kahdesta suorasta valmistajasta |
| 79784136 | 128 607 | 2 925 / 4 265 | Useaa toimittajaa ei voi todistaa |

Kahdessa ensimmäisessä yhden valmistajan ulkopuolelta tarvittiin
suoraan tuotettua tavaraa yli 10 % koko netosta. Kolmannessa eli
[raportin](experiment_results/price_distribution.html) suurimmassa
yhteisessä esimerkissä ei. Tämä on ero **monen toimittajan** ja
**monen valmistajan** välillä. Samoista luvuista ei voi nimetä
tietyn loppukäyttäjän ostoksen valmistajia. Esimerkki löytyi
jälkikäteen; se ei vahvistunut siemenessä 2131 eikä aikapuskurilla.

Itse keräävän tukun 76 vahvinta kahden valmistajan tapausta
jakautuivat 3 000:n A/V:lle 3/18 ja 10 000:n A/V:lle 5/50.
Niistä 70 oli g22–g29:llä, kuusi g8–g21:llä ja nolla g0–g7:llä.
Tämä sopii ajatukseen, että keräilijä yhdistää usean tuottajan
suuret toimitustarpeet. Nämä ovat lukumääriä eivätkä huomioi eroa
kauppatilaisuuksien määrässä. **Keräilyä esiintyy. Jatkuva erillinen
keräilykerros ennen tukkua on paljon heikommin osoitettu kuin
tukun oma keräily.** Havainto koskee lyhyttä ikkunaa ja omistajan
vaihdoksia; ei ole syytä vaatia elintarvikeketjun fyysistä
kuljetusvaihetta erilliseksi vaihtokaupaksi.

### Pysähdytäänkö ajan vai tavaran menekin takia?

[Tuottajan päätöksen tarkistus](scripts/price_supplier_focus.py) ja
[tulokset nimikkeittäin](experiment_results/price_supplier_focus).
Kymmenen 50 kierroksen mittausta, 67 704 624 kauppaa. Jokaisen
kierroksen omaan käyttöön tehty tuotanto erotettiin ensin. Kaikkien
erityistaitoja vastaavien tuotteiden toteutuneet tuotantomäärät
täsmäsivät itsenäisesti laskettuihin. Kummankin 3 000 kierroksen
jatkon viimeiset 20 kierrosta tarkistettiin vielä erikseen
[selattavan vertailun](experiment_results/price_distribution.html)
lyhyempää ketjuikkunaa varten. Tämä toinen tarkistus ei kasvata otosta.

**Kullakin kierroksella eniten valmistaneen** g0-tuottajan työaika,
markkinaosuus (fyysinen tuotanto), loppuiko hyllytila ennen ajan loppua
sekä eri kärkinimien määrä. Työaika sisältää omaan tarpeeseen tehdyn.
Vapaana on aika omien pakollisten töiden ja velan jälkeen mutta ennen
ylijäämätuotantoa, ei käyttämätön aika kierroksen lopussa.

| Väestö | Sääntö | Siemen | Kierrokset | Vapaana % | Työ g0 % | Tuotannosta % | Tila rajasi % vuoroista | Eri kärkiä | Työ g29 % |
|---:|:---:|---:|---|---:|---:|---:|---:|---:|---:|
| 3 000 | A | 2129 | 451–500 | 83,43 | 5,92 | 8,17 | 100 | 11 | 99,82 |
| 3 000 | A | 2131 | 451–500 | 91,18 | 3,95 | 7,02 | 100 | 13 | 98,39 |
| 3 000 | V | 2129 | 451–500 | 48,58 | 4,10 | 19,70 | 100 | 17 | 99,71 |
| 3 000 | V | 2131 | 451–500 | 34,58 | 2,74 | 12,97 | 98 | 14 | 99,83 |
| 10 000 | A | 2129 | 451–500 | 86,09 | 5,24 | 2,74 | 100 | 21 | 99,55 |
| 10 000 | A | 2131 | 451–500 | 85,97 | 5,20 | 2,43 | 100 | 19 | 99,72 |
| 10 000 | V | 2129 | 451–500 | 47,15 | 5,47 | 5,07 | 96 | 20 | 99,82 |
| 10 000 | V | 2131 | 451–500 | 42,04 | 6,78 | 5,50 | 98 | 23 | 99,91 |
| 3 000 | A | 2129 | 2 951–3 000 | 94,82 | 15,67 | 8,00 | 100 | 18 | 97,92 |
| 3 000 | V | 2129 | 2 951–3 000 | 84,23 | 32,97 | 8,64 | 92 | 8 | 99,87 |

**Yhden henkilön erikoistuminen ei ole alan keskittyminen.**
10 000 hengen ajossa aikapuskurilla 24/23 tuotteessa ja varastopuskurilla 27/27 tuotteessa 30:stä tuotantokärki käytti ainakin
90 % ajastaan tähän tuotteeseen vähintään 45 kierroksella 50:stä.
(Lukujen järjestys 2129/2131.) Puuttuvat ovat g0–5 / g0–6 ja
g0–2 / g0–2. Silti g29:n kärjen osuus koko tuotannosta on
vain 0,55–0,64 %. Tuotteessa g0 järjestys on päinvastainen.
Viimeisessä V-ikkunassa 3 000:n g0-kärki käyttää tuotteeseen jo
kolmanneksen ajastaan, mutta osuus koko valmistuksesta on pienempi
kuin samalla siemenellä 451–500. Luku ei ole saman yrityksen aikasarja.

**Alussa taitavin** (valittu kierroksen 450 jälkeen, ei valita
uudestaan). Yhden ihmisen mahdollinen tuore **varastotuotanto**
suhteessa koko 10 000 hengen saman kierroksen g0-tavoitteeseen,
suhteiden keskiarvo %. Ensimmäinen sarake antaa myös omiin tarpeisiin
käytetyn ajan tälle tuotteelle. Oikealle mentäessä rajat lisätään
peräkkäin. Ei kitkaa, jakelua eikä tulevan oppimisen lisähyötyä.

| Sääntö | Siemen | Koko aika | Omien töiden jälkeen | Lisäksi nykyinen tila | Lisäksi myyntiraja | Toteutui |
|:---:|---:|---:|---:|---:|---:|---:|
| A | 2129 | 70,27 | 69,99 | 0,96 | 0,96 | 0,96 |
| A | 2131 | 91,91 | 78,99 | 0,30 | 0,30 | 0,30 |
| V | 2129 | 165,34 | 69,27 | 2,07 | 2,07 | 2,07 |
| V | 2131 | 183,80 | 108,04 | 2,96 | 2,96 | 2,96 |

**Tulkinta.** Lisätyöaika ei riitä ratkaisemaan nykyistä g0-rajaa.
[Varastotavoite](native/legacy_search/src/lib.rs) lasketaan oman
käytön varmuudesta ja äskettäisten myyntien kertymästä. Se voi
kasvaa enintään 20 % tai supistua enintään 5 % per vuoro. Ennen
valmistusta jo hyllyllä oleva tavara vähennetään tästä määrästä.
Alun taitavimmalla oli tilaa enintään yhdelle lisäyksikölle 34/84 %
(A) ja 20/22 % (V) vuoroista. Usein myyjä siis täyttää rajaan
vain sen, mikä on aiemmin poistunut. Vaikka tila on välitön
pysäytysehto, se voi kertoa aiemmasta menekistä, ei väärästä
säännöstä. Luku ei vielä osoita mahdollisen lisämyynnin määrää.
Suurempi tila voisi myös syrjäyttää hyödyllisempää tuotantoa.

### Erottelukoe ennen hyllymuutoksia

Tämän jatkokysymyksen herätti edellinen havainto. Ei uusia
talouksia eikä varastojen suurentamista. [Mittaus](scripts/price_supplier_demand.py)
tehdään erillisellä [koekirjastolla](scripts/price_shelf_check.patch)
ja tarkistetaan aiempien päätösten, tila- ja raporttihistorian perusteella.

1. Pidä kiinteänä jakson alun taitavin ja erikseen viime aikojen
   tuotantokärki kultakin 30 tuotteelta yllä olevissa 50 kierroksen
   ikkunoissa. Tunteeko kyseinen myöhempi toimija saman kierroksen
   jo toimineen valmistajan? Tarkista tuttavuudet tämän ihmisen vuorolla.
2. Jäikö hänen kulutuskoristaan tai varastokoristaan jäljelle
   hankittavaa? Puuttuiko myyjältä juuri silloin oman tarpeen ylittävä
   tarjonta? Tarjoaisiko ostaja ylijäämää, ottaisiko myyjä sen vastaan,
   jättääkö vaihtosuhde molemmille positiivisen erotuksen?
3. Laske ehto, jossa myyjä olisi voinut jatkaa tämän tuotteen valmistusta
   tilarajaan pysähtymisen hetkellä käyttämällä kaiken silloin jäljellä
   olleen ajan. Tämä on väljä tilannekuva eikä pidä muuta tuotantoa
   muuttumattomana. Tiukemmin: enintään 10 % entisestä tuoterajasta
   lisää, enintään se, mitä muiden erikoistuotteiden jälkeen jääneellä
   ajalla ehti tehdä, eikä lisäerä saa ylittää todellisen sulkemishetken
   pilaantumiskynnystä. Tämäkin voi syrjäyttää jäljelle jäävällä ajalla
   tehtävää muuta tuotantoa. Molemmat pitävät muut kaupat, rajat ja
   hinnat toteutuneina; kyse ei ole käyttäytymisen ennusteesta.
4. Sama ehdotuksen suunnittelija ja määräsäännöt. Ei hylättyjä
   tarjouspareja, ylittynyttä yritysmäärää tai ajan lainaamista
   seuraavalta kierrokselta. Näytä rinnalla, löytyykö kannattava pari
   jo oikeilla varastoilla, ja sulkeeko jokin aiempi hylkäys sen pois.
   Tarkastele erikseen, muuttaisiko kieltäytymisen sivuuttaminen
   tulkintaa. Sekä havaintoja että valmistajan vuoroja joilla ainakin
   yksi osuma, ei kaikkien vaihtoehtojen summattuja määriä.
5. Ei kateta aikaisempien vuorojen ostajia, väliin jo tehtyjä kauppoja,
   jo osittain tyydytettyä mutta vielä tarjottavissa olevaa myyntierää,
   kokonaan tekemättä jäänyttä tuotevalintaa tai sitä, olisiko lisäerä
   muuttanut myyjän omaa koria. Nolla jäljellä olevia tilaisuuksia
   ei osoita optimaalista varastorajaa.

### Pysäyttikö hylly myös seuraavan kaupan?

**Harvinaisimman tuotteen kärjen kauppoja ei näissä tilanteissa estänyt
lisävaraston puute.** Yllä määritelty erottelukoe, 10 ikkunaa ja
67 704 624 alkuperäistä kauppaa tarkasteluikkunoissa.
[Henkilö- ja tuoterivit](experiment_results/price_supplier_demand)
ja [vertailutarkisteet](experiment_results/price_supplier_reference).
Kaikki alkuperäiset päätöstarkisteet ja raportit olivat samat joka
kierroksella, myös 3 000:n pienemmistä välitallenteista lähteneillä
lämmittelevillä kierroksilla. Kaikki lopputilat ja tuottajavalinnat
täsmäsivät. Tavallisen uusinnan lukija hylkäsi ensin eri kirjaston aivan
oikein. Alkuperäinen kirjasto tarkistaa alkuperäiset historiat, julkaisee
kierrostarkisteet ja sitoo ne tuotantokärkien alkuperäiseen uusintaan.
Mittauskirjasto ei saa hyväksyä omaa historiaansa vertailuksi.

Alla aiempi tuotantokärki, jäädytetty **ennen** ikkunaa. Ei välttämättä
sama kuin jokaisen päivän suurin. Kukin valmistaja–tuotevuoro on yksi
mahdollisuus valmistaa. Henkilö voi olla usean nimikkeen kärjessä.
Osallistuminen vertailevan ostajan kulutus- ja varastokoriin tuottaa
kaksi mahdollista havaintoa, ei kahta itsenäistä ihmistä.

| Väestö ja jakso | A/V | Tilaan pysähtyneitä valmistusvuoroja / seurattuja | Jäljellä tavoitetta | Näistä puuttui myyjän tarjonta | Ratkeaisi valmistamalla |
|---|---|---:|---:|---:|---:|
| 10 000, 451–500 | A | 1 235 / 3 000 | 82 876 | 49 705 | 0 |
| Sama | V | 316 / 3 000 | 151 734 | 117 512 | 0 |
| 3 000, 451–500 | A | 1 326 / 3 000 | 87 078 | 56 024 | 0 |
| Sama | V | 391 / 3 000 | 127 876 | 91 521 | 1 |
| 3 000, 2 951–3 000 | A | 762 / 1 500 | 36 747 | 26 270 | 0 |
| Sama | V | 212 / 1 500 | 59 829 | 37 866 | 0 |

Keskimmäiset sarakkeet ovat myöhempien henkilöiden **kori–valmistaja–
tuotehavaintoja** oman korin lopussa, eivät vain tilaan pysähtyneitä
vuoroja. 546 140 tilanteesta 378 898:ssa tarjonta puuttui. Silti
vain **kerran** puuttuvan tarjonnan rinnalla oli sekä molemmille
kelpaava vastike että tilarajaan pysähtynyttä lisäkapasiteettia.
Erillinen johtajahetken valmistusnopeuden kärki antaa saman
yksittäisen tapauksen, ei toista kauppaa. Tiukkakin lisäeräraja
riitti. [Siemen 2131, V, kierros 499](experiment_results/price_supplier_demand/3000_2131_stocked-hold_451_500.json):
989:n varastokori, 913:n g13, mahdollinen nettoerä 9 895,33.
Tämä on todellinen laskennallinen mahdollisuus, ei toteutunut
luovutus. Toteutuneella hyllyllä ei löytynyt yhtään vastaavaa
sallittua lisäkauppaa. Aiemman hylkäyksen ohittaminen näyttäisi
lisäksi 26 mahdollista tilannetta oikeilla hyllyillä; ylimääräisen
valmistuksen tulos ei muutu. Yritysten yläraja ei selittänyt tätä.

**g0:** 10 000:ssa A/V:llä kärjen valmistus pysähtyi tilaan
83/78 kertaa sadasta. Tavoitetta oli jäljellä 484/1 169 korissa
(88/462 kulutuksessa, 396/707 varastoon). **Kaikissa** myyjällä
oli oman tarpeen ylittävää tarjontaa. 3 000:ssa vain V:n 451–500
ikkunoissa g0 puuttui myyjän hyllyltä 130 kertaa; 70:ssä oli
sopiva hintasuhde, mutta ei tilan estämää lisävalmistusta.
Kumpaakaan ei siis pidä tulkita yleiseksi osoitukseksi siitä, että
tuottaja ei pystyisi valmistamaan riittävästi tai tavaraa olisi
kaikkialla liikaa.

Rajat: ainoastaan jo toimineet kärjet tuttavina oman korin lopussa.
Jo maksuissa käytetyt tuotteet eivät enää ole vastikkeita. Kokeesta
puuttuu myyjän **seuraavaan omaan vuoroon asti** ulottuva kysyntä,
jos ostaja on vasta seuraavan kalenterikierroksen alussa.
Laskenta ei kata suuremman erän seurauksena muuttuvia hintoja,
tukkuostajia tai niiden myöhempää kysyntää. Aiempi hylkäys voi
olla perusteltu. Osuuksia ei tulkita toteutuvan tuotannon lisäyksinä.

### Kitkan erottelu ennen uusia sääntöjä

Jäljellä olevaa tavoitetta ei vielä saa kutsua menetetyksi kaupaksi.
Toista kustakin yllä olevasta jäljestä tarkasti sama tilanne, rajaa
myyjiin, joilla on vielä tarjottavaa. Jaa puuttuva vastike,
vastaanottotilan tai käyttötarpeen puute, yksityisten hintarajojen
epäyhteensopivuus jo ilman kitkaa, aiempi hylkäys ja pienin
kauppaerä erikseen. Laske suunnittelijalla kaupalle uusi keskipiste
poistamalla laskennallisesti vain saapuvan, vain lähtevän tai
kummankin jalan hävikki; tarkista molempien ylijäämä nettomääristä.
Ei tyhjennetä aiempaa kieltolistaa. Tarkista erikseen, kun yksi
poisto riittää, kumpi tahansa riittää tai vasta molemmat riittävät.
Erien muuttuva suhde voi rikkoa sisäkkäisyyden määrärajoilla. Kokemus,
hinnat, muiden kaupat ja oppiminen pidetään ennallaan. Kyseessä
on äärirajatarkistus, ei ennuste kitkattomasta taloudesta.

### Kitkan merkitys, kun kärjellä oli vielä tarjottavaa

[Alkuperäiset ikkunat](experiment_results/price_shelf_friction) ja
[toistettava yhteenveto](experiment_results/price_shelf_summary.json),
[laskenta](scripts/price_shelf_summary.py). 10 ikkunaa ja samat
67 704 624 kauppaa. Jokainen alkuperäinen yritys-, kauppa-, hinta-
ja raporttitarkiste, aiemmat hyllyhavainnot ja kunkin ikkunan
lopputila tarkistettu. Havaintoyksikkö on ostajan korin vaihe,
päivä, tuote X ja ennalta valittu suora valmistajakontakti.
Vastike Y voi olla mikä tahansa muu tavara. X:n suunta ei tee
Y:stä rahaa. Sama henkilö voi esiintyä useita kertoja.

Aiempi tuotantokärki. Jäljellä oli 546 140 tuotetavoitetta,
joista 378 898 osui tilanteeseen, jossa kärjellä ei ollut
oman tarpeensa yli tarjottavaa. Alla **toiset 167 242**.
Mahdollisuus tarkoittaa toteutuskelpoista vaihtoa pysäytetyssä tilassa,
ei yhteenlaskettavia kauppoja, lisäarvoa tai ennustetta.

| Ensimmäinen estävä ehto tai ratkaiseva muutos | Tilanteet | g0 näistä |
|---|---:|---:|
| Ei omaa annettavaa | 26 784 | 3 006 |
| On annettavaa, muttei yhtään myyjälle tarpeellista tai sen hyllyyn mahtuvaa | 130 488 | 2 275 |
| Ei yhteistä hintaväliä edes täysin hävikittä | 6 825 | 18 |
| Hintasuhde voisi sopia, mutta vastaava vaihtoehto oli jo hylätty | 1 424 | 61 |
| Jäljelle jäävä määrä tai kirjaus ei riitä edes hävikittä | 3 | 0 |
| Yhden jalan poistoista vain ostettavan X:n hävikin poisto riittää | 76 | 0 |
| Yhden jalan poistoista vain tarjottavan Y:n hävikin poisto riittää | 604 | 25 |
| Kumpi tahansa yksin riittää | 531 | 2 |
| Tarvitaan kummankin hävikin poisto | 507 | 4 |
| Yhteensä | 167 242 | 5 391 |

Ei ainuttakaan valmiiksi toteutuskelpoista ja edelleen sallittua
kauppaa, ei yhtään yrityskattoon jäänyttä. Ehdot ovat poissulkevat.
Kun yhden jalan korjaus riittää, toinenkin voidaan tässä aineistossa
poistaa. Kumman tahansa riittäminen ei edellytä samaa Y:tä molemmissa
testeissä. Eri kokeissa hyväksyttävä suhde ja määrä laskettiin uudelleen.
Aiemmin suljettua tuoteyhdistelmää ei avata tämän kokeen yhteydessä.

- 94,0 % pysähtyi omaan tai toisen fyysiseen rajaan. Jos ostajalla
  vielä oli vastike, vain **7,10 %**:ssa löytyi myyjälle kelvollista
  tilan tai kulutustarpeen kannalta. Tämä edeltää hintaa.
- Molempien hävikin poisto auttaa 1 718:ssa eli 1,03 %:ssa kaikista
  167 242:sta, mutta 17,23 %:ssa 9 970 fyysisesti yhteen sopivasta.
  Näistä 1 718:sta varastokoreja 1 464, kulutuskoreja 254.
  Hintaväliä koskeva ehto jo hylätytkin ehdokkaat huomioiden ei
  ole sama kuin muutoksen vaikutus edelleen sallittuun joukkoon.
- Tarkistuksena aiemmin nopeimman valmistajan mukaan 1 723 / 169 709
  (1,02 %). Ei lasketa kahta kärkivalintaa yhteen. Aiemman volyymikärjen
  g0–g7:ssä 496 / 44 647 (1,11 %) ja g8–g29:ssä 1 222 / 122 595
  (1,00 %). Nämä ovat tapausmääriä, eivät tasapainotettuja tuoteosuuksia.

| Jakso | Kaikki X: molempien poisto / tarjontaa A, V | g0 X:nä A, V |
|---|---|---|
| 10 000, 451–500 | 556 / 33 171; 284 / 34 222 | 0 / 484; 17 / 1 169 |
| 3 000, 451–500 | 416 / 31 054; 278 / 36 355 | 0 / 374; 2 / 2 181 |
| 3 000, 2 951–3 000 | 152 / 10 477; 32 / 21 963 | 12 / 172; 0 / 1 011 |

**Mitä tästä ei seuraa:** g0:n hävikin nollaus yksin auttaisi vain
kahdessa korissa **g0:aa hankittaessa**. Se ei testaa g0:n tarjoamista
maksuksi kaikissa muissa koreissa, eikä vaikutusta aiempiin hävinneisiin
vaihtoehtoihin, hintojen oppimiseen tai hankintoihin.
Huono kohtaanto korin lopussa voi olla seurausta siitä, että
paras vastike kului hyödylliseen kauppaan. Erottele seuraavaksi samat
ehdot jo korin alussa, ja ratkaise, mikä merkitys on vastikkeen
käyttöjärjestyksellä verrattuna alun perinkin puuttuvaan kysyntään.
Tuloksesta ei seuraa perustetta alentaa harvinaisen tavaran kitkaa
ulkopuolisella kertoimella.

### Ennakkorajaus: olisiko toinen maksujärjestys auttanut?

Sama havaintojoukko ja samat tuottajat kuin kitkatestissä.
Tarkista myös kummankin korin alku ennen ensimmäistä tarjousta.
Vertaa loppuun **jääneistä** tarpeista ja edelleen tarjolla
olevista tuotteista, oliko alussa maksukykyä ja myyjällä tilaa, ja
oliko edes yksi vaihto jo silloisilla hinnoilla ja kitkoilla
molemmille mahdollinen. Erottele myöhemmin vasta syntyneet tarpeet.
Erota tästä tilanteet, joissa ostettiin X:ää samalta tai muulta
toimijalta, ja tilanteet, joissa ei saatu yhtään X:ää tässä
korivaiheessa. Jos kaikki alun toteutuskelpoiset Y:t katosivat
ostajan tarjonnasta, edellytä kirjatun maksun näyttöä.
Tarkista myös, milloin g0 tai g0–g7 olisi Y:nä auttanut muita
toimituksia, jos vain sen hävikki olisi nolla. Ei summata
päällekkäisiä Y-vaihtoehtoja. Lähtötilanteen mahdollinen kauppa
ei osoita, että sen tekeminen olisi parantanut koko korin tai
seuraavan päivän tulosta. Aiemman valmistuskärjen ja nopeimman
valmistajan tulokset raportoidaan erikseen.

## Tuotemäärän koe: ennakkorajaus 24.12.2026

**Voiko harvinaisen tuotannon keskittyminen ja keräily muuttua eri
suuntiin?** Vertaillaan samankokoisia 10 000 hengen talouksia, joissa
on koko ajan 100 aktiivista tuttavapaikkaa, 30 tai 100 tuotetta, samat
siemenet (ensin 2129, sitten 2131), A ja V, 500 kierrosta alusta.
Koko ajan sama sarjallinen vuorojärjestys. Saman siemenen henkilöt ja
taitoprofiilit eivät vastaa toisiaan tuoteavaruuden muuttuessa.
Ei rinnasteta aiemman nopeuskokeen eri siementä ja sääntöä näihin.
Ensisijainen kysymys koskee jakelua, ei ajoaikaa.

Hypoteesit, joita tuloksella voidaan myös heikentää:

- Suhteellisesti pienimmän kysynnän nimikkeillä suurin valmistaja voi
  palvella harvempien muiden valmistajien kanssa suurempaa markkinaosuutta.
  Vaihtoehto: valmistus on helppoa, mutta henkilökohtainen kysyntä ja
  hylly rajalliset. Suurin keskittyminen voi siksi osua välimuotoihin.
- Kun jokaisen tuttavapiiriin ei mahdu useita kunkin hyödykkeen
  erikoistujia, hankinnat yhden tai useamman välikäden kautta
  yleistyvät. Tämä **ei** edellytä, että samassa tuotteessa syntyisi
  erillinen kerääjä ja tukku. Valmistuksen voimakas keskittyminen voi
  jopa vähentää keräilyn tarvetta.
- Harvinaisen tavaran käyttö useiden eri tuotteiden maksamiseen ja
  sen osuus tavaravirrasta ovat eri havaintoja. Jos ensimmäinen kasvaa
  ilman pitkien toimitusten kasvua, se on kannustin tutkia maksuvalmiutta,
  ei todiste varautumisesta.

Aikaisemman 30 tuotteen kokeen vertailujaksot 1–100, 101–500,
301–400 ja erityisesti 401–500. Henkilökohtaiset tilit ja
elintason jakauma, peruskori, laajat laskut ja palautumiset,
todellisten kulutusostojen maksut, niiden yksityinen arvo sekä
monipuolisuus mitataan erikseen. Tuotteista erityisesti g0 ja
g29/g99, alhaisimman peruskysynnän neljännes (8/25 tuotetta), muu
ryhmä, herkkyytenä samat kahdeksan pienintä molemmissa. Seurataan
myös hallitsevan maksutavaran vaihtumista: yksi ja sama vai eri
tuote eri kierroksilla. Älä käytä yli 32 nimikkeelle 30 tuotteen
vanhaa bittimittaria sellaisenaan.

Jakelun ensisijainen tarkistus 451–500 samalla erämenetelmällä,
vuorot 301–450 aiempien varastojen erottamiseen. Molemmat mahdolliset
eräjärjestykset; osuus jäljitetystä ulkopuolisesta kulutuksesta sekä
sama paino jokaiselle tuotteelle. Ilmoita myös tuntemattomat ja
paluureitit. Keräily yhdistettynä jakeluun, kerääjältä erilliseen
tukkuun, tiukat peräkkäiset roolit sekä lyhyemmät vaihtoehdot.
Arvioi riippuuko havainto tuoteryhmästä tai kustannusten ja
alkuvaraston käsittelystä. Huomioi yksittäiset toimitukset ja
toistuvuus erikseen ennen johtopäätöstä pysyvästä rakenteesta.

**Tulkintaraja:** vaihdetaan tietoisesti koko tuoteavaruus,
ei pelkästään lukumäärää. Peruskorin laskennallinen työaika
9 455 → 338 350, viimeisen tuotteen perustarve 900 → 10 000,
g0:n 1 → 1. Myös oppimisen mahdollisuudet, kysyntäjakauma ja
satunnaiset kohtaamiset muuttuvat. Ei verrata raakoja yksiköitä
vaurauden mittana eri kokoonpanojen välillä. Tuotteiden määrän
puhdas kausaalivaikutus edellyttäisi erillistä koetta. Tämä ei ole
peruste muuttaa kysyntää tai oppimista samalla kertaa.

## Mitä menetettiin ostoskorin aikana? 24.12.2026

[Vertailu sekä tarkistusluvut](experiment_results/price_shelf_boundary_summary.json)
kattaa 10 edellä rajattua ikkunaa ja samat 67 704 624 kauppaa.
Havainnon yksikkö on ostajan, valitun suoran tuttavan, tuotteen X,
korivaiheen ja kierroksen yhdistelmä. Mukana on vain jo vuoronsa
pitänyt toimittaja ja tämän jälkeen aktiivisena asioiva ostaja.
Tuottaja valitaan aiemman tuotantomäärän perusteella ennen ikkunaa.
Jokaista **alussa** mahdollisen kaupan maksutavaraa Y verrataan
loppuhetkeen ja toteutuneisiin kauppoihin. Korivaiheen alussa
valittu eri kauppa ei saa muuttaa mittauksen lähtötilannetta.
Mikään kuvitteellinen maksu ei siirry kirjanpitoon.

| Tilanne | Kulutustarve | Varastohankinta | Molemmat |
|---|---:|---:|---:|
| Alussa aktiivinen kohde ja myyjällä tarjottavaa | 63 965 | 370 756 | 434 721 |
| Alussa vähintään yksi molemmille toteutuskelpoinen vaihto | 7 355 | 175 167 | 182 522 |
| Lopussa vielä tavoite ja tarjontaa | 45 912 | 121 330 | 167 242 |
| Edellisistä ostettavissa jo alussa | 201 | 18 656 | 18 857 |
| Näistä ei lainkaan X:ää tässä korissa | 13 | 8 165 | 8 178 |
| Näistä kaikki alkutilan kelpoiset Y:t pois tarjonnasta | 9 | 7 346 | 7 355 |
| Näistä ei mitään muuta tarjottavaa kuin X itse | 0 | 25 | 25 |

Lopun 167 242 tilanteesta 3 659 syntyi uutena tavoitteena ja
neljässä myyjän tarjonta avautui vasta vaihdon aikana. Muista
163 579:stä 137 615:ssä ei kummallakaan mittaushetkellä löytynyt
myyjän varastoon tai käyttöön mahtunutta vastiketta. Ei tiedetä,
olisiko hetkellinen mahdollisuus ollut olemassa korin keskellä.

**Tulkinta:** kun X oli jo alussa ostettavissa, 7 380 tapauksessa
ostettiin ainakin osa kyseiseltä tuottajalta ja 3 299:ssa toiselta
muttei tältä. Siksi 18 857 ei tarkoita 18 857 menetettyä toimitusta.
Jäljelle jää 4,89 % lopun tilanteista, kulutuskorissa 0,028 %,
varastokorissa 6,73 %. Näissä 8 178:ssa oli 7 357 kertaa vain yksi
kelvollinen maksulaji. Kun kaikki alun sopivat lajit hävisivät
tarjonnasta, 6 650 kertaa ne käytettiin vain muihin suhteisiin,
646 kertaa ne maksoivat ainakin osittain saman toimittajan muita
tuotteita ja 59 kertaa eri lajeja käytettiin molemmilla tavoin.
Luokitus perustuu siihen, maksettiinko kullakin lajilla tälle
toimittajalle; samaa lajia on voitu antaa muillekin. Vastikkeen
poistuminen tarjonnasta tarkoittaa oman tarverajan alittamista,
ei nollavarastoa. Kaikki poistumiset tarkistettiin toteutuneista
maksuista. Nopein valmistaja otantaperusteena vastaavasti 8 435 /
169 709 (4,97 %), joista 7 575 (89,8 %) menetti kaikki alussa
kelvanneet vastikelajit. Otoksia ei summata.

| Ikkuna | Kulutuskori: ei X:ää / lopun tilanteet A; V | Varastokori: ei X:ää / lopun tilanteet A; V |
|---|---|---|
| 10 000, 451–500 | 6 / 5 984; 2 / 12 008 | 1 932 / 27 187; 1 238 / 22 214 |
| 3 000, 451–500 | 2 / 5 717; 0 / 12 970 | 2 016 / 25 337; 1 227 / 23 385 |
| 3 000, 2 951–3 000 | 3 / 1 687; 0 / 7 546 | 870 / 8 790; 882 / 14 417 |

**g0 hankintana ja maksuna ovat eri kysymyksiä.** g0:aa tavoiteltaessa
284 / 5 391 täytti edellä olevan tiukemman ehdon. Kaikki 284 olivat
varastohankintoja, 248:ssa kelvolliset maksulajit poistuivat
käytöstä, eikä kulutuskorissa ollut yhtään tällaista g0-tapausta.
Vastaavasti 8 178 tapauksesta vain yhdessä g0 oli alun ainoa
mahdollinen **maksu**. Vain g0–g7 kävi 40, vain g8–g29 kävi
8 116 ja kummankin ryhmän vastike kelpasi 22 tapauksessa.
Harvinaisella maksaminen ei silti ole mahdotonta: 182 522
alkutilanteen mahdollisuudesta 17 295:ssä olisi voinut käyttää
jotakin harvinaista ja 2 658:ssa g0:aa.

**Hävikki vain maksupuolelta pois**, muut hinnat, tavaramäärät ja
tähänastiset hylkäykset ennallaan, vaihtosuhde ja toteutettavuus
lasketaan uudelleen. Korin alussa 25 uutta tilaisuutta g0:lla
(552 millä tahansa harvinaisella, 1 758 millä tahansa maksulla).
Lopussa 24 g0:lla (joista 22 vain sillä), 333 jollakin harvinaisella,
858 jollakin yleisellä. Näillä yhdistetyistä 1 135 tilaisuudesta
56:ssa auttaisi jompikumpi ryhmä, joten niitä ei lasketa kahdesti.
Kyse on lisätilaisuuksista, ei rahavirroista tai jo kelvanneesta
maksusta saatavasta paremmasta vaihtosuhteesta. Ulkoa annettava
harvinaisuusetu ei seuraa tuloksista.

Tulos koskee ostajan välitöntä valinnanvaraa tässä otoksessa, ei
käyttämättä jäänyttä hyvinvointia. Ensimmäisen vaihtoehdon ottaminen
olisi voinut sulkea arvokkaamman toisen kaupan. Vasta saman alkutilan
kahden toteuttamiskelpoisen tapahtumaketjun vertailu kaikissa
ostoksissa osoittaisi, mikä ero oli koko korin kannalta. Myös
tulevien tuotanto- ja kulutusvuorojen arvon mittaaminen on eri koe.
Varastokori ei tarkoita yksinomaan maksuvälinettä.

### Tuotemäärän kokeen tarkennukset ennen myöhäistä ikkunaa

Kierroksille 451–500 käytetään samoja tuotantotarkistuksia
kuin 30 tuotteella. Aiemman 10 000/30/100 ajon neljä tulosta
luetaan vasta, kun alkusaldo, päättävä tila, kirjasto, lähetysten
päätöstarkisteet ja laskentakoodi on tarkistettu. Sadan tuotteen
kokeessa tuotanto lasketaan vastaavasti erikseen alkaen kierroksen
450 jälkeen. Valitaan etukäteen kaksi tuottajaa (korkein havaittu
tehokkuus, suurin viimeaikainen tuotanto) sekä erikseen kunkin
päivän toteutunut tuotantokärki. Nämä eivät välttämättä ole sama henkilö.
Erotellaan myös se, kuinka usein sama henkilö on kärjessä ja kuinka
usein kaksi peräkkäistä kärkeä ovat samat. Tasamäärissä kirjanpito
valitsee pienimmän henkilötunnisteen; kyseessä ei ole markkinapäätös.
Näytetään tietoista eroa erikoistumisen (oma aika), keskittymisen
(tuotantomäärä), jakelun (jäljitetty kulutus) ja pysyvyyden välillä.

**Tarkistus aineistolle 30, A, 2129:** ensimmäisen uuden
reittianalyysin vertailu hylättiin, koska tuottajaluokitus ei täsmännyt.
Reittikoe aloittaa eräseurannan kierroksesta 301. Tuottajakoe aloittaa
kirjanpidon kierroksen 450 loppusaldosta. Ensin mainitussa yksi yli
rajan säilynyt erä voi olla monta pientä kirjausta, toisessa sama
loppusaldo on yksi kirjaus. Kierrosten 451–500 laskenta molemmilla
aloituksilla samoista siirroista: suurin ero tavaramäärässä
4,77 × 10⁻⁷ noin 1,24 miljardin yksikön virrassa, mutta myös
positiivisen viimeisen jäännöksen perusteella laskettavassa luokassa
enintään neljän henkilön ero (g27, vain suorat toimitukset).
Tarkistuksessa 4 259/11 100 kenttää ei ollut bittitarkasti samoja.
Ei vaikutusta tuotantoon eikä päätöksiin. Vanhaa tuottajakoetta
varten avataan myös uudessa laskennassa sama 450-alkusaldo;
varsinaiset toimitusreitit saavat yhä 150 kierroksen esihistorian.

[Neljä vertailua samalla alkuehdolla](experiment_results/price_assortment_routes/30_2129_buffer-hold.json):
61 042 562 yritystä, 52 037 457 toteumaa, jokaisen 200 kierroksen
päätökset ja tilatarkistukset sekä kummankin eräkirjanpidon reitti-,
kanava-, yhteisten lähetysten ja tuottaja-analyysit täsmäsivät.
Kierrokset 451–500 sisälsivät 13 071 235 näistä kaupoista.
Lisäksi tarkistettiin 30 tuotteen molempien sääntöjen molemmista
siemenistä [2 000 kierroksen maksut](experiment_results/price_assortment_payments/verified.json).
Hyvin pieniä jäännöksiä sisältävän reitin yksittäistä esiintymää ei
tule tulkita pysyväksi tai volyymiltaan merkittäväksi suhteeksi.

### Riittääkö reitin pituus, ja ennustaako hajanaisuus keräilyä?

24.12.2026: aiemman 30 tuotteen kokeen tulokset ja ensimmäisen
100 tuotteen siemenen kokonaistilastot tiedossa, 100 tuotteen
yksilöityjä kuljetusreittejä ei vielä avattu. Tutkiva jatko ennen
reittianalyysiä. Toimitus on tässä **tavaran siirtymistä vaihdossa**,
ei erillinen kuljetuspalvelu.

1. Jaksot 451–475 ja 476–500. Vain samalla puoliskolla valmistettu ja
   kulutettu, tunnettu ulkopuolinen alkuperä ilman paluuta. Käytä kahta
   eräjärjestystä ja samoja tiukkoja ehtoja kummallekin valikoimalle.
   Jälkipuoliskon toimituksista määritä osuus, jolla on kylliksi
   välikäsiä (tukku kerää itse: vähintään kaksi; erillinen kerääjä ennen
   tukkua: vähintään kolme). Erottele osuudesta **näillä reiteillä**
   tunnistettu rakenne ja näistä saman tuote–tehtäväparin aiempi
   esiintyminen. Pelkkä henkilöiden tuttuus ei ole sama ehto.
2. Kokonaisosuus = riittävän pitkä osuus × tehtäväosuus pitkistä.
   Jaa erot kahden tekijän symmetrisellä keskiarvolla. Esitä myös
   tuoteosuuksien keskiarvo yksikköpainotuksen rinnalla. Tyhjä
   ehdollinen nimittäjä ei ole nolla. Vertaa tunnistettujen parien
   toistumista kaikkiin pituudeltaan ja maksuvälinekäytöltään samoin
   painotettuihin reitteihin. Kuvailua, ei satunnaiskoetta.
3. Tarkista erikseen molempiin eräjärjestyksiin jäävät samat toimitukset
   ja fysikaalisesti välttämätön usean tuottajan osuus. Älä tulkitse
   koko jakson roolia jokaisen yksittäisen pikkutoimituksen ominaisuudeksi.
4. Siementen välinen ennuste: ennusta tuotteittain jälkipuoliskon osuutta
   ja toistuvan parin osuutta ensimmäisen puoliskon tuotannon hajanaisuudella
   vasta perustarpeen ja saman tehtävän aiemman osuuden lisäämisen jälkeen.
   Vertaa myös nollaan ja muuttumattomaan osuuteen. Sama etukäteen valittu
   [ennustetapa](scripts/price_collection_prediction.py), nyt lähekkäisillä
   mutta erillisillä jaksoilla. Hedelmällisin kysymys on, onko vaikutus
   vakaa siemenissä ja säännöissä. Tarjoaako hajanaisuuden mittari uutta
   tietoa, kun peruskysyntä on jo tiedossa?

### Valikoima ja tuttavapiirin kattavuus

Jatkotarkistus 24.12.2026 ennen sadan tuotteen toimitusreittien avaamista.
Kolmenkymmenen tulokset, sadan kokonaisluvut ja se, että kussakin
kahdeksassa 300. tilassa jokainen lista on täysi, tiedossa.
Kysymys: **onko kaveripiiri sattumaa parempi paikka tavoittaa
valmistajia ja missä vaiheessa keräily jää toteutumatta?**

- Pidä kiinteänä toteutuneiden valmistajien lukumäärä. Laske ilman
  palautusta arvotun sadan tuttavan joukon todennäköisyydet vähintään
  yhdelle ja kolmelle lähteelle. Ei itseä tuttavaksi. Arvioi jokaista
  tuotetta erikseen ja vertaa saman väestön todellisiin listoihin.
- Ota kolmesta kierroksen päätöstilasta 300, 450, 500 erikseen
  tuottajarooli, tuottaja jolla on tarjottavaa, välittäjä jolla on
  tarjottavaa ja kuka tahansa jolla on tarjottavaa. Rajana sama
  oma tarve plus yksi kuin tarjoushaussa. Tämä on kuva tilanteesta
  **ennen seuraavaa vuoroa**, ei väite sovittavasta hinnasta,
  yhteisestä näkyvyydestä tai tavaran riittävyydestä kaikille.
  Tarkista myös, kuinka monta tuotetta henkilöltä puuttuisi ilman
  muuta kuin tuttujen valmistajien tarjontaa. Vertaile ylä- ja
  alakymmenystä saman päivän kulutuksen mukaan, ja erota myös
  henkilön oma tarjottava ylijäämä.
- Lisäksi 300. kierroksen luettelo ja myöhemmän 451–500 jäljitetyn
  ulkopuolisen kulutuksen toteutuneet alkuperät kummallakin
  eräjärjestyksellä. Vertaa kolmen tällaisen tuttavan osuutta
  satunnaiseen lähtöluetteloon, ensimmäisenä saatujen, toiselle
  toimitettujen sekä toiselle välikädelle edelleen toimitettujen
  alkuperien määriin ja teholliseen monimuotoisuuteen. Koko polun
  havaintoa ei saa syöttää päätöksiin eikä käyttää ennusteena.
- Tarkista tunnistettujen koottujen toisten erien koko ja niiden
  vaihtohetken hävikki vastaavien muiden toimitusten rinnalla.
  Erota siirtojen kertautuva hävikki kulutukseen päätyneelle
  osalle ja toisessa siirrossa vaihdetun erän hävikki. Ei vastikkeen
  kitkaa eikä pilaantumista näihin lukuihin. Ovatko suhteet
  samanlaisia myös silloin, kun kutakin tuotetta painotetaan yhtä
  paljon? Älä tulkitse välityskustannuksen eroa saman erän kokeeksi.

Edeltävän laskelman sattumavertailu olettaa kunkin henkilön listan
tasaiseksi otokseksi muista. Se ei pidä vakiona sisään tulevien
linkkien määrää, aiempaa yhteistyötä tai tehtäviä. Näin erotetaan
mahdollisuuksien runsaus valikoitumisesta, ei osoiteta verkoston
kausaalista vaikutusta tuotantoon tai vaurauteen.

## Valikoima ja keräilyn pysyvyys

25.12.2026. [Asetelma ja kokonaistulokset](ASSORTMENT_AND_DELIVERY.md#jakelu-harvemmilta-valmistajilta-kauemmas)
ja [avattava vertailu](experiment_results/price_assortment.html).
Tässä vain 10 000 henkilöä, 100 tuttavapaikkaa, 30 tai 100 tuotetta,
siemenet 2129 ja 2131, A = aikapuskuri ja V = varastopuskuri.
Vaihteluvälit kattavat molemmat siemenet ja kummankin eräkirjauksen.
Saman talouden kaksi tapaa kohdistaa tavara kulutukseen eivät ole
riippumattomia otoksia.

**Johtopäätös:** toimitus voi yltää kauas ilman pysyvää kerääjää.
Vielä 30 tuotteella erotettiin toisinaan pientuottajilta eriä
kokoava oma porras ennen tukkua. Sadan tuotteen aineistossa
yksittäisiä vastaavia reittejä löytyi, mutta samalla tuotteella
saman kerääjän samalle tukulle toistuvasta tehtävästä ei ollut
tiukalla ehdolla näyttöä. Yksinkertaisin havainto ei ole
”tuttavia liian vähän” vaan se, että lähellä voi olla monta sellaisen
valmistajan tavaraerää, joista vain harva on määrältään merkittävä.
Tämä ei yksin tunnista syytä.

### Riittikö pituus?

[Ositus](experiment_results/price_assortment_chronology.json)
koskee vain 476–500 valmistettua ja samalla jaksolla loppuun
kulutettua uuden tuotannon osaa. Ei avausvarastoa, omaa käyttöä,
paluuta tai tuntematonta alkuperää. Vertailujaksolla 451–475 sama
rajaus. 50 kierroksen päätarkastelun eri nimittäjää ei käytetä.
Itse keräävän tukun reitille riittää kaksi välittäjää, erillisen kerääjän
tielle tukkuun tarvitaan vähintään kolme.

| Koe | ≥2 välittäjää % | Näistä keräävä tukku % | ≥3 välittäjää % | Näistä erillinen kerääjä ja tukku % |
|---|---:|---:|---:|---:|
| A30 | 8,82–10,06 | 21,65–25,82 | 3,32–3,85 | 0,215–0,272 |
| A100 | 8,23–10,76 | 6,53–9,08 | 3,07–4,16 | 0,034–0,053 |
| V30 | 6,58–7,72 | 12,42–14,12 | 2,09–2,40 | 0,295–0,313 |
| V100 | 8,93–10,41 | 1,12–1,60 | 2,94–3,42 | 0,011–0,015 |

Esim. V100:n viimeinen luku on osuus **riittävän pitkistä**
reiteistä. Osuus kaikista ulkoa saaduista lasketaan kertomalla
saman rivin vastaavat osuudet kussakin aineistossa erikseen.
V:ssä pituus muuttui molemmilla siemenillä päinvastaiseen
suuntaan kuin tunnistettu työnjako. A:ssa pituudet menivät
päällekkäin. Kummassakaan pelkkä reitin pituus ei selitä
näin määritellyn työnjaon vähenemistä. Tiedostossa `splits` erotellaan muutos
pituuden ja ehdollisen osuuden muutokseksi käyttämällä toisen
tekijän kahden tilanteen keskiarvoa. Laskennallinen jako ei ole
kausaalinen vaikutusarvio.

### Sama toimija, sama tehtävä vai vakiintunut suhde?

Itse keräävän tukun läpi jälkijaksolla kulkeneesta tuoreesta
määrästä seuraavat osuudet toistivat aiempaa rakennetta. Henkilön
on oltava samassa tehtävässä samalla tuotteella. Parissa vaaditaan
myös sama seuraava välittäjä samassa suunnassa; kolmikossa lisäksi
sama valmistaja. Vertailu painottaa saman tuotteen muita ja
kohteena olevia riittävän pitkiä reittejä samaan jakaumaan reitin
pituuden ja maksukäyttölipun mukaan. Se ei pidä vakiona toimijoita,
varastoja tai verkostoa.

| Koe | Sama ensimmäinen henkilö % | Sama pari % | Vertailu parille % | Sama kolmikko % |
|---|---:|---:|---:|---:|
| A30 | 12,63–22,64 | 4,65–10,69 | 2,88–6,37 | 1,41–3,78 |
| A100 | 13,97–20,61 | 7,06–10,35 | 5,10–7,10 | 1,57–3,11 |
| V30 | 16,96–27,21 | 8,48–15,42 | 4,74–7,41 | 3,06–6,99 |
| V100 | 6,88–10,88 | 3,81–6,20 | 0,61–0,84 | 2,01–3,34 |

Tukun itse keräämästä **pienestä** virrasta löytyy siis jatkuvuutta.
Esim. V100:ssa toistuvien parien osuus kaikesta jälkijakson
edellä rajatusta ulkoisesta kulutuksesta on kuitenkin vain
0,004–0,010 %. Vertailu on kuvailua, ei testi sattumasta riippumattomalle
suhteelle. Kun erillisen kerääjän ehtoa höllennetään, myös V100:n
tällaisista toimituksista 0,19–0,65 % ja A100:n 0,03–0,70 %
toteutuu aiemmalla samalla parilla. Nollatulos ei ole määritelmästä
riippumaton.

### Konkreettisia toimituksia

[Luettelo](experiment_results/price_chronology_links.csv) ja
[yhteenveto](experiment_results/price_assortment_chronology.json) (`details`):
pidä vain **sama todellinen jälkijakson siirto** ja sille
**sama aikaisempi vertailusiirto** molemmissa eräkirjauksissa.
Jälkimmäisen jakson lähteiden tehollinen määrä yksittäisessä
kootussa siirrossa on vähintään 1,5 sen kulutukseen asti
jäljitetyssä osassa. Aiemmalta siirrolta vaaditaan sama tehtävä
ja pari, ei välttämättä erien yhdistämistä. Varaston rajoista
voidaan vielä joissakin tapauksissa osoittaa, ettei yhden
valmistajan suora toimitus yksin riitä. Tällainen ehto on
vahvempi kuin kahden kirjaustavan yhtäpitävyys.

| Keräävä tukku | Toimituksia | Eri tuote–parisuhteita | Näistä vähintään 25 kierroksen väli | Toimituksia, joissa ≥2 suoraa valmistajaa välttämättömiä |
|---|---:|---:|---:|---:|
| A30 | 49 / 52 | 48 / 48 | 15 / 11 | 0 / 5 |
| A100 | 11 / 8 | 10 / 8 | 0 / 0 | 3 / 1 |
| V30 | 194 / 204 | 138 / 135 | 58 / 58 | 25 / 25 |
| V100 | 22 / 21 | 17 / 16 | 10 / 7 | 2 / 1 |

Siemenet 2129 / 2131. Sama suhde voi tuottaa monta toimitusta.
V30:ssa 37 / 39 suhteella toimituksia oli vielä kahdella tai
useammalla jälkipuoliskon kierroksella, V100:ssa 2 / 4.
**Erillisen kerääjän** kriteeri täyttyi kummallakin kirjauksella
ja samalla aiemmalla siirrolla vain V30:n siemenellä 2129, g15,
6031 → 6423, neljä myöhempää toimitusta, joista kahdessa
tarvittiin vähintään kahta valmistajaa. Sama havainto kuin
aiemmassa 30 tuotteen kokeessa, ei uusi replikaatio.
Tiukimmalla usean kerääjän ja edelleenjakelijan yhteisrajauksella
ei yhtään tällaista toistuvaa, koottua toimitusta. Tapahtumalista
sisältää myös väljemmän rinnakkaistarkistuksen, jossa aiempi
tapahtumatunnus ei välttämättä ole sama. Älä laske rinnakkaisia
tunnisteita yhteen eri tehtävistä tai eri varastokirjauksista.

### Missä määrin keräilijällä on useita lähteitä?

[Henkilö–tuotepareista](experiment_results/price_chronology_delivery.csv)
osuus prosentteina. Kukin tuote yhtä painava. Tässä 451–500
jäljitetty ulkopuolinen kulutus, myös aikaisempi tunnettu tuotanto.
”Listalla” vertaa kierroksen 300 omaa 100 tuttavan listaa myöhemmin
toteutuneisiin valmistajiin. ”Arvonta” arpoo pelkästään vertailulistan
ilman palautusta, ei itseä mukaan. ”Sai” tarkoittaa ensimmäistä
vastaanottajaa näillä poluilla. ”Toimitti” edellyttää, että vastaanottaja
myös siirsi tavaran jollekulle, ja ”edelleen” että seuraava vastaanottaja
oli itsekin välikäsi. Joka sarakkeessa vaaditaan vähintään kolme eri
valmistajaa juuri tässä vaiheessa. Viimeisessä vaaditaan lisäksi
kolmen lähteen tehollista määrää. Lähteiden ei tarvitse olla samoja
kuin alkuluettelossa. Ei nähdä myymättä tai kuluttamatta jäänyttä
tavaraa eikä koko toteutumatta jäänyttä tarjontaa.

| Koe | Arvonta | Listalla | Sai | Toimitti | Edelleen | Edelleen, tehollinen |
|---|---:|---:|---:|---:|---:|---:|
| A30 | 99,85–99,90 | 99,91–99,94 | 87,2–89,3 | 44,4–44,9 | 27,7–28,0 | 8,99–9,56 |
| A100 | 99,97–99,99 | 99,98–99,99 | 73,5–81,1 | 36,1–39,2 | 24,9–25,5 | 4,40–4,96 |
| V30 | 99,47–99,64 | 99,61–99,77 | 64,0–67,4 | 26,2–28,7 | 18,0–20,0 | 3,90–4,45 |
| V100 | 78,70–81,10 | 80,79–83,14 | 24,0–28,5 | 10,6–12,6 | 7,62–8,98 | 0,45–0,56 |
| g0, V30 | 88,95–92,67 | 90,38–94,30 | 39,64–51,62 | 12,01–15,76 | 6,18–8,34 | 0,20–0,43 |
| g0, V100 | 18,95–24,97 | 19,84–25,95 | 4,14–7,97 | 1,32–2,92 | 0,82–1,65 | 0–0,01 |

V100:n alimmassa kysyntäneljänneksessä kolme myöhempää alkuperää oli
listalla 49,54–52,68 %:ssa, satunnaislistassa 42,52–45,70 %:ssa.
Kun **listalle** vaaditaan kolmen valmistajan tehollinen määrä
heidän kaikille ulos toimittamansa määrän mukaan, jäljelle jää
3,06–3,27 %. A100:ssakin vastaava suhde on 99,95–99,98 %
vastaan 21,99–22,64 %. Tuotteella g0 V100:n vastaava tehollinen
osuus on vain 0,23–0,48 %. Jo tuotannon ja toimitusten keskittyminen
voi vähentää keräilyn mahdollisuutta tai tarpeellisuutta. Tässä aineistossa
g0:n jakelu ulottui kauas, vaikka usean merkittävän lähteen
suoria toimituksia samoille henkilöille oli vähän. Toisin päin tämäkään ei todista,
että jokin niistä olisi kattanut juuri kyseisen henkilön tarpeen
hyväksyttävään hintaan. Ks. [tarjottavissa ollut määrä](ASSORTMENT_AND_DELIVERY.md#ovatko-toimittajat-tuttuja).

### Eräkoko ja kitka

Vain kulutukseen asti seurattu tuote, ei sen vastiketta eikä
pilaantumista. Peräkkäisten säilymäosuuksien tulolla palautetaan
kulutettu määrä tuotantopäässä tarvittuun määrään. Eri reiteillä
toimitettavat tuotteet, ihmiset ja ajankohdat eroavat.

- V100: kulutettuihin yksiköihin kohdistuva siirtohävikki suhteessa
  lähdemäärään suorassa toimituksessa 8,58–8,66 %, yhden välikäden
  kautta 15,08–15,15 %, kahden 22,35–22,51 % ja useamman
  38,68–39,59 %. A100: 10,91–11,04 / 18,75–18,89 /
  26,11–26,30 / 41,09–41,29 %. Sama järjestys myös molemmissa
  30 tuotteen kokeissa ja tuotteita yhtä paljon painotettaessa.
- Kun toinen siirto kokosi usean valmistajan tavaraa, sen lähetysmäärä
  oli useammin edeltävää vastaanottoerää suurempi. Ero muihin
  vastaaviin reitteihin oli 38,6–49,7 prosenttiyksikköä yksiköillä
  ja 38,5–45,4 prosenttiyksikköä samalla painolla tuotteille.
  Vertailu käyttää alkuperäisen erän saapuvaa nettoa ja toisen
  erän lähtevää bruttoa. Paino on kulutettu määrä, ei vaihtokertojen
  lukumäärä. Yksi iso erä voi jakautua monelle.
- Toisen siirron kitka oli A30:ssä kootulle erälle 0,56–0,61,
  A100:ssa 0,18–0,30 ja V30:ssä 0,26–0,37 prosenttiyksikköä
  pienempi. V100:ssa se oli 0,17–0,33 prosenttiyksikköä **suurempi**.
  Tuotteita yhtä paljon painottaen V100:n ero on −0,09…+0,08.
  Kun painotetaan koko toista toimituserää bruttomäärällä
  kerran tunnistetta kohti, erot ovat A30 −0,85…−0,70, A100
  −0,61…−0,49, V30 −0,26…−0,15 ja V100 −0,06…+0,24.
  Yleistä eräkokoon perustuvaa kustannusetua ei siten havaita.
  Ei koe, jossa sama erä olisi reititetty kahdella tavalla.

### Ennustaako tuottajien hajanaisuus?

[Ennustevirheet](experiment_results/price_assortment_chronology.json),
kentät `forecasts` ja `seed_contrasts`. Sovita yhden siemenen
tuotteilla ja arvioi toisella, vaihda sen jälkeen osat. Mukana
vakio, perustarpeen neliöjuuren logaritmi, tehtävän aiempi osuus
ja viimeisenä valmistajien tehollisen lukumäärän logaritmi.
Vertailu jälkimmäisen tiedon lisäämisestä, **ei** ennuste
pelkästä tuotantokeskittymästä. Testisiemenen jälkipuoliskoa ei
käytetä sovituksessa. Luvut ovat tuotteittaisen absoluuttisen
ennustevirheen keskiarvoja prosenttiyksikköinä kahden suunnan
ja kahden kirjaustavan yli. Pienempi on parempi.

| Itse keräävä tukku | Aina 0 | Tarve | Sama kuin ennen | Tarve + aiempi | Myös valmistajat | Virhe pieneni lisätiedolla |
|---|---:|---:|---:|---:|---:|---:|
| A30 | 4,277 | 3,388 | 4,104 | 3,438 | 2,488 | 4/4 |
| A100 | 0,859 | 1,413 | 0,929 | 1,099 | 0,993 | 4/4 |
| V30 | 4,887 | 2,653 | 1,650 | 1,589 | 1,548 | 3/4 |
| V100 | 0,600 | 0,538 | 0,353 | 0,368 | 0,362 | 4/4 |

A100:ssa jopa **nolla** on tarkempi keskimääräisellä itseisarvovirheellä.
Neliövirhe parani A100:ssa vain kahdessa neljästä. V100:ssa
muuttumaton osuus ennustaa lisämuuttujaa paremmin. A30:n saman
tuotteen siementen välisten muutosten järjestyskorrelaatio
hajanaisuuden muutokseen on −0,31 / −0,22, V100:n +0,41 / +0,47.
Selvä ennustehyöty eri tuotteiden välillä ei siksi tarkoita
samanlaista muutosta saman tuotteen sisällä.

Erilliselle kerääjälle valmistajamuuttuja paransi absoluuttista
virhettä vain 3/4, 1/4, 1/4 ja 0/4 (taulukon järjestys). Toistuvan
tukkuparin ennusteessa vastaavat luvut 2/4, 0/4, 2/4 ja 1/4.
Erillisen kerääjän toistuvan parin osuus oli sadan tuotteen koko
testissä nolla. Sitä ei voi käyttää osoituksena hyvästä
ennustekyvystä eikä tyhjälle vertailulle lasketa korrelaatiota.
Yhteenveto: valmistajien hajanaisuus auttaa joskus löytämään
keräilytuotteen, ei vielä nimeämään pysyvää toimittajasuhdetta.

### P-vertailun jakeluehdot ennen kokeen alkua 25.12.

Pidä aiempi [erottelukokeen rajaus](PRIVATE_BUDGET_CHECKS.md#erotuskoe-ennen-uuden-säännön-harkintaa).
Tarkista myös P:n 301–500 toimitukset, jos molemmilla siemenillä
samaan suuntaan A → P tai P → V muuttuu joko jakson 401–500
kierrosmediaanien keskiarvo vähintään 10 % tai elintason päivittäinen
Gini vähintään 0,05 yksikköä. Viimeinen ehto on asetettu A ja V
nähtyä, mutta ennen P:n aloitusta; ei tilastollinen testausraja.
Tee samat saatavuuden, välityksen, reittipituuden, keräilyn,
edelleenluovutuksen, pysyvyyden ja jäljityksen tarkistukset.
Erityisesti g0:n tavoittavuus ja kerääjän suhde tukkuun. Kaikki
tuotteet ja tuttavat aktiivisina ja yksilöiden tietoraja ennallaan.

Erota koontiosuuden muutos jokaiselle parille A → P, P → V, A → V.
Kun x on tuotteen oman jakelukanavan osuus ja w tuotteen paino,
lasketaan Σ (x₂ − x₁)(w₁ + w₂)/2 samojen tuotteiden sisäiseksi
muutokseksi, Σ (w₂ − w₁)(x₁ + x₂)/2 koostumukseksi. Summa on
täsmälleen koontiosuuden muutos. Kirjaa myös samansuuntaisten
tuotteiden lukumäärä. Yksiköiden ja yhteisen hinnan painot
jäljitetystä ulkopuolisesta kulutuksesta, sama 300. kierroksen
A/V-arvostus kiinteäksi kaikille kolmelle, ei uutta arvostusta P:stä.
Tasapainotetussa tuoteluettelossa koostumus ei voi vaikuttaa.
Jakelu ei ole ennuste huomisen käytöstä maksuvälineenä. Ei oletusta
välittäjän menestyksestä tai ehdollistamista suurimpaan
hyvinvointiin. Samojen lähtöhenkilöiden toteutuneet reitit voivat
poiketa; erottelu ei ole suora/epäsuora syyvaikutus.

### Erien ja myyntipäivien tarkistus ennen lisälaskentaa 25.12.

Jatko [kirjanpidon tarkistukselle](ASSORTMENT_AND_DELIVERY.md#kirjaustavan-tarkistus-2512).
Selvitä erikseen, perustuuko havainto työnjaon pysyvyydestä
pieneen aikaisempaan erään, samaan henkilön ja tavaran yhdistelmään,
samaan toimitussuhteeseen vai säännöllisiin huomattaviin toimituksiin.
A ja V, 30 ja 100 tuotetta, 10 000 henkilöä ja kaikki 100 tuttavapaikkaa,
siemenet 2129 ja 2131. Ensisijainen tehtävä: ensimmäinen välittäjä
toimittaa toiselle. Vertaa viimeiseen välittäjään ennen kuluttajaa
sekä tiukkoihin keräävän tukun ja erillisen kerääjän rooleihin.
Aiempi jakso 451–475, myöhäisempi 476–500. Vain samassa jaksossa
valmistettu ja loppuun kulutettu, tunnettu ja palaamaton
ulkopuolinen toimitus. Kullakin jaksolla tehtävän tunnistus vain
kyseisen jakson tuotannosta ja toimituksista.

1. Erota pieninkin aiempi määrä sekä vähintään 0,1, 1 tai 10
   saman tuotteen henkilökohtaista yhden kierroksen perustarvetta
   vastaava aiempi määrä. Älä käytä hintaa tai joustavaa tarvetta.
   Vertaa myös aiempaan vain käyttöhetkellä ajoitettuun mittariin.
2. Laske päivät avainparille (henkilö, tuote) ja kolmikolle
   (lähettäjä, seuraava vastaanottaja, tuote) **toteutuneen
   toimituksen** päivällä, ei valmistus- tai käyttöpäivällä.
   Yksi siirto lasketaan vain yhtenä päivänä, vaikka erää
   käytettäisiin monesti. Älä hyväksy useita saman päivän kauppoja
   useaksi päiväksi.
3. Pääluku: osuus myöhäisemmän tehtävän koko määrästä, jonka
   käsitteli sama toimija tai pari vähintään kolmena päivänä
   kummassakin jaksossa, jokaisena laskettuna päivänä vähintään
   perustarpeen verran loppukäytössä mitattuna. Vertaa yhteen
   ja viiteen päivään sekä vaatimukseen ilman määrärajaa.
   Erota aiemman tehtävän perusteella ennakoitavissa oleva osuus
   molemmille jaksoille asetetusta jälkikäteisestä vaatimuksesta.
   Eri tuotesarjoille tasapaino ja yksikköpainotus rinnakkain.
4. Sama toisto FIFO- ja LIFO-kirjauksella. Tarkista kussakin
   hakupäätökset, eräsummat suhteessa koko 200 kierroksen kirjanpitoon
   ja viimeinen tallenne. Tarkastele tapausta g15, 6031 → 6423
   erikseen. Jo havaittu esimerkki ei ole riippumaton varmennus.
   Ei agentille annettua kynnystä, ei väitettä vakiintuneesta
   toimialasta pelkän kahden jakson perusteella.

### Pito ja keräily

25.12. [Yhteenveto samoista talouksista ja reittien nimittäjät](ASSORTMENT_AND_DELIVERY.md#pito-muuttaa-myös-toimitusreittejä).
Vertailu koskee vain 10 000 henkilöä, 100 lajia, 100 tuttavapaikkaa,
siemeniä 2129 ja 2131. A = aikapuskuri ja pakollinen muutos,
P = aikapuskuri ja lupa pitää katettava tavoite, V = pito ja
tavaravaraus. Luvut ovat kahden siemenen ja kahden eräkirjauksen
ääripäät, ellei erikseen mainita.

| Osuus 451–500:n jäljitetyistä ulkopuolisista yksiköistä (%) | A | P | V |
|---|---:|---:|---:|
| Tukku kerää itse | 2,41–2,73 | 1,79–2,18 | 0,336–0,448 |
| Kerääjä toimittaa tukulle | 0,00530–0,00731 | 0,00505–0,00599 | 0,00075–0,00143 |

**Tukun oma keräily** vähenee P → V yhteensä 1,41–1,80
prosenttiyksikköä. Kun painot pidetään samoina kummallekin
säännölle tuotekohtaisen keskimääräisen osuuden perusteella,
muutos on vain −0,079…+0,010 prosenttiyksikköä. Pääosa erosta
selittyy erilaisella tuotejakaumalla (−1,72…−1,42). **Erillisen
kerääjän** pieni osuus sen sijaan väheni 78–84 tuotteessa.
Välityksen lisääntymisestä ei voi päätellä, että monien
pientuottajien tavaraa koottaisiin yhä enemmän erilliseen tukkuun.

Eri rajaus: vain **476–500 sekä tuotetut että kulutetut** ulkopuoliset
toimitukset. P:ssä 7,34–9,13 % määristä kulki ainakin kahden
välittäjän kautta, ja näistä 6,72–8,18 % täytti itse keräävän tukun
ehdot. Ainakin kolmen välittäjän kautta kulki 2,73–3,53 %; **niistä**
0,040–0,077 % täytti erillisen kerääjän ja tukun ehdot. A:n ja V:n
vastaavat luvut yllä kohdassa [Riittikö pituus?](#riittikö-pituus).

Vaadittaessa sama aikaisempi siirto 451–475 sekä sama myöhempi
koottu siirto kummallakin kirjaustavalla (`pooled_same_prior`),
P:n itse keräävän tukun tapauksia oli **9 / 6** siemenillä
2129 / 2131. Jokainen oli eri tuote–parisuhde. Niistä 2 / 2 vaati
varastorajoilla vähintään kahta suoraa valmistajaa; 0 / 1 ulottui
vähintään 25 kierroksen päähän aiemmasta tapahtumasta. Yksikään
näistä suhteista ei toistunut tällä ehdolla kahtena myöhäisen jakson
eri päivänä. Erilliselle kerääjälle ei löytynyt yhtään tällaista
paria. Jos aiemman tapahtuman ei tarvitse olla sama molemmissa
kirjauksissa, tukun omien koottujen toimitusten määrä on 10 / 10 ja
erillisen kerääjän edelleen 0 / 0. Tämä ei ole näyttöä siitä, ettei
erillinen kerääjä voisi syntyä pidemmässä tai toisenlaisessa taloudessa.

[Tulosaineiston](experiment_results/price_pause_routes.json) polut
`results → siemen → cases → sääntö → supplement → links → all`
ja `supplement → books → kirjaus → groups → all → units → depth`.
Toimitusten kertautuminen ei vielä kerro, oliko saman suhteen kautta
toistuvasti liikkunut taloudellisesti huomattavia määriä.

### Ennakkorajaus: jatkuuko keräilysuhde vielä uusissa erissä?

25.12.2026. Siemenellä 2129 havaittiin 10 000 / 30 / 100 V:ssä
g15-pari 6031 → 6423. Myös päivän määrärajan tarkistus piti.
Tämä on jo löydetty esimerkki. Erottelu tehdään **ennen** jatkamista
kierroksesta 500. Onko kyse pitkäikäisestä tehtävästä, laajemmasta
kauppasuhteesta vai tilapäisestä saman tuotteen välityksestä?
Kysymys koskee kaikkia ehtoon päässeitä pareja eikä vain tätä yhtä.
Ei etsitä uutta esimerkkiä positiivisen vastauksen saamiseksi.

- Ota kaikki alkuperäisen **30 tuotteen ja 10 000 henkilön**
  myyntipäiväkokeen taloudet, A ja V, siemenet 2129 ja 2131.
  Ei uutta siementä, toimialaa, kauppasääntöä tai tuttavarajausta.
  Uusi itsenäinen ajanjakso, ei riippumaton otos. Pidä historiallinen
  500 kierroksen koe muuttumattomana. Tarkista uusinta 451–500
  myyntipäiväaineistoa, päätöksiä ja lopputilaa vasten.
  Tämän jälkeen laske 501–550 samoilla asetuksilla erilliseen
  hakemistoon. Tarkista jatko uudelleen 525:n jälkeen ja kirjaa
  jokainen kohdistus. Jos ensimmäinen portti ei täyty, älä
  yhdistä vertailukelvottomia historioita.
- Neljä erillistä jaksoa: 451–475, 476–500, 501–525 ja 526–550.
  Käytä vain samassa osajaksossa valmistettua ja kulutettua,
  tunnettua, ei palaavaa tai katkaistua, ulkopuolelta saatua tuotetta.
  Tehtävä on määriteltävä jokaisessa osajaksossa uudestaan.
  Perusyksikkö on sama tuote, lähettäjä ja vastaanottaja
  samassa **tavaran** suunnassa. Kummassakin ensimmäisessä
  jaksossa vähintään kolme eri myyntipäivää, joiden kautta
  kulutukseen päätyy saman päivän myynnistä vähintään yksi
  perustarve. Pääkriteeri vaatii **samoja päiviä** FIFO:ssa
  ja LIFO:ssa. Raportoi myös kirjaukset erikseen. Kuluttajien
  lukumäärä ei kerro montako kertaa lähetys myytiin.
- Pääkysymys: moniko lähtöparista hoitaa edelleen samaa tehtävää
  samalla lajilla kolmen päivän ehdolla **kummassakin** uudessa
  jaksossa? Nimittäjä on lähtöparit; tyhjän ryhmän osuutta ei
  lasketa. Rinnalla yksi uusi jakso, myöhempi paluu sekä
  voimakkuusrajat yksi ja viisi päivää. Tulokset erikseen
  kerääjältä tukulle, itse keräävältä tukulta eteenpäin,
  ensimmäiseltä välittäjältä toiselle ja viimeiseltä kuluttajalle.
- Pidä erillään 1) tehtävä, 2) tavaran myynti samassa suunnassa
  riippumatta myöhemmästä käyttötarkoituksesta ja
  3) mikä tahansa tosiasiallinen vaihto näiden kahden välillä.
  Jos tehtävä vaihtuu, tarkista, jatkuuko se samalla henkilöllä
  samalla tuotteella toiselle ostajalle. Raportoi erikseen kuinka
  paljon uusia tehtävän täyttäviä pareja ilmaantuu, vaikka vanhat
  poistuvat. Mittaa myös **kaikkien** lähtöroolin uusien erien
  loppukäyttö, ei vain toistuneiden.
- Tarkista g15-parilta toteutuneet päivät ja mahdollinen suunnan
  muutos. Tuloksia ei käytetä myyjien valintaan tai hintarajoihin.
  Kahden 25 kierroksen lisäikkunan toisto ei todista pysyvää
  instituutiota. Yksittäisen kerääjän katoaminen ei osoita
  tilapäiseksi koko kansantalouden keräilyä.

### Kenen myynti toistuu? Päiväkohtainen tarkistus 451–500

[Selattava aineisto, osio 05](experiment_results/price_ladder.html) ·
[Myyntipäivät](experiment_results/price_sale_day_apv.json) ·
[Taulukot](experiment_results/price_sale_day_apv.csv) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md)

Kymmenen uusintaa: 2129 ja 2131, 10 000 henkilöä ja kaikki 100
tuttavapaikkaa, 30 tuotetta (A/V) ja 100 (A/P/V). Samat
364 243 728 vaihtoyritystä, 292 483 033 kauppaa ja kaikki lopputilat
kuin aiemmin. Näistä kirjataan molemmat tavarat erikseen.
Yksi vaihto tai toimitus ei tarkoita yhtä lopullista kuluttajaa.
Päivä on mallin kierros, ei väite reaalisesta kuljetusajasta.

**Useammin toistuu työ kuin saman ostajan palveleminen.** Valmistus ja
loppukäyttö molemmat jaksolla 451–475 tai molemmat jaksolla 476–500.
Sama henkilö ja tuote, parilta lisäksi sama seuraava vastaanottaja
tavaran suunnassa. Kummankin jakson vähintään kolmena eri myyntipäivänä
jokaisena vähintään yksi tuotteen perustarve loppukäyttöön asti.
Alla prosentit kyseisen tehtävän jälkimmäisen jakson koko määrästä,
ei henkilöistä. Vaihtelu kahdesta siemenestä ja kahdesta eräkirjauksesta
erikseen laskettuna; ei luottamusväli. Roolit voivat esiintyä samalla
reitillä, eikä prosentteja lasketa yhteen.

| Lajit ja sääntö | Ensimmäinen välittäjä toiselle: sama myyjä | Sama pari | Viimeiseltä kuluttajalle: sama pari | Itse keräävältä tukulta eteenpäin: sama pari |
|---|---:|---:|---:|---:|
| 30 A | 40,8–54,7 | 2,36–5,45 | 5,65–9,70 | 0,97–3,17 |
| 30 V | 61,5–70,6 | 9,32–16,82 | 18,77–23,90 | 2,61–7,32 |
| 100 A | 34,3–53,2 | 1,70–6,01 | 6,17–11,63 | 0,14–1,22 |
| 100 P | 28,3–43,9 | 1,56–4,95 | 4,83–9,74 | 0,18–0,68 |
| 100 V | 58,5–69,0 | 12,50–21,77 | 21,43–28,77 | 1,39–3,06 |

Ensimmäiseltä välittäjältä toiselle, sadan lajin V:
jos ensimmäisessä jaksossa riittää pienikin aiempi toimitus samalle
parille, osuus on 28,40–40,37 %. Jos vaaditaan aiemmalla jaksolla
yhteensä kymmenen perustarvetta, 24,78–37,03 %. Kolme päivää ilman
määrärajaa kummassakin jaksossa antaa 13,19–22,74 %.
Kolmen riittävän suuren päivän vaatimus vain aiemmalla jaksolla antaa
13,96–23,88 %, molemmilla 12,50–21,77 %. Viiden päivän ehdolla
jäljelle jää 6,31–13,43 %. Vastaava kolmen päivän pääluku lajeittain
tasan painotettuna on 9,41–16,84 %. Se, että tuote oli samalla
henkilöllä välitettävänä aiemmin, on paljon väljempi ehto:
vanhan varaston mukaan lukevassa kirjauksessa 84,86–90,46 %,
kahden uuden eräjakson tarkistuksessa 73,74–81,89 %.
Vasta todellinen toimituspäivä erottaa toistuvat tilaukset aiemman
myynnin osittaisesta käytöstä. Jos nimittäjänä onkin koko ulkoa saatu
jäljitetty kulutus, toistuva ensimmäinen–toinen-välittäjäpari kattaa
sadan lajin V:ssä vain 1,12–2,27 %.

**Erillinen kerääjä ja tukku** on selvästi harvinaisempi kuin tukku,
joka kerää itse. Jälkimmäisen 25 päivän tuoreesta jäljitetystä
ulkoisesta kulutuksesta 30 lajin V:ssä erillisen kerääjän ja tukun
kautta kulki 0,0062–0,0075 %, itse keräävän tukun kautta 0,82–1,09 %.
Erillisen kerääjän ja tukun kolmen päivän pariehdon täytti ainoastaan
30 lajin V, siemen 2129 (kaksi suhdetta kummallakin kirjauksella);
muissa kokeissa ei yksikään. Tarkistettavana ollut g15, 6031 → 6423:
B = 256, ensimmäisellä jaksolla 7 / 6 riittävän suurta myyntipäivää
(vanhin / uusin ensin), joista 6 yhteistä; toisella 13 / 10, joista
10 yhteistä. Näkyy raportin päivittäisestä taulukosta.
Saman vastaanottajan säilyminen ei vielä todista ammattitukkua
eikä tuotteen rahakäyttöä. Pitkän varastoinnin ketjut jäävät tässä
tarkoituksella varovaisen rajauksen ulkopuolelle. Katso edeltä
neljän jakson uusinnan ennalta rajattu ehto.

### Lisätarkistus ennen 501–550-ajoa: näkyykö kumppani listalla?

Pääkriteeri ei muutu. Kerää alkuhetkellä 500 ja jokaisen uuden
kierroksen lopussa tieto siitä, onko aiempi seuraava vastaanottaja
lähettäjän tuttavalistalla, lähettäjä vastaanottajan listalla vai
molemmat. Erota kummankin, yhden ja ei kummankaan listalle kuuluminen.
Tarkista myös, säilyykö vähintään yksi suunta kaikissa 51 mittauspisteessä.
Ristiintaulukoi vanhojen roolisuhteiden jatko, muu saman tavaran
toimitus, muu kauppa ja kaupan puuttuminen toiselta tai molemmilta
jaksoilta. Laske edelleen tuote–myyjä–ostaja-kolmikoita: sama
henkilöpari voi olla mukana eri tuotteilla. Ei anneta tietoa agentille.

Avausvaiheessa esimerkkipari oli jo tiedossa ja molemmilla toistensa
listoilla. Jatko ei ole tiedossa. Listanäyte ei näytä kaikkia
kierroksen sisäisiä muutoksia. Kauppa voi palauttaa tuttavan listalle
ja aktiivisuus voi edesauttaa siellä pysymistä. Läsnäolosta ei siksi
voi päätellä, että suhteen säilyttäminen olisi ulkopuolelta arvottu
syy kaupoille, eikä yhteyden katoamisesta, ettei olisi haluttu ostaa.

## Vaihtuuko tuote, työ vai kauppakumppani?

[Seuranta 451–550](experiment_results/price_relationships.json) ·
[Laskenta](scripts/price_relationships.py) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md#uudet-jaksot-501550-erillinen-keräilyseuranta)

**Toistuva työ säilyi kansantaloudessa paljon paremmin kuin tietty
toimitussuhde.** Esimerkki g15 (V, 2129): 6031 toimitti 6423:lle
tukkukriteerin täyttäviä eriä 6, 10, 0 ja 0 päivänä. Viimeiset
kaksi nollaa eivät johdu vain eräkirjauksesta: g15 ei kulkenut
kumpaankaan suuntaan. Muuta kauppaa he kävivät edelleen kierroksilla
501, 503, 505, 508–511 ja 514. Kerääjä piti tukkurin listallaan
kierroksen 525 loppuun, tukku kerääjän 512:een ja uudestaan 514:llä.
Kierroksilla 526–550 kumpikaan ei ollut toisen listalla kierroksen lopussa.
Kauppojen muutos siis havaittiin **ennen** yhteyden menetystä.
Ei voida päätellä, kumpi aiheutti kumman tai eikö tuotetta tarvita enää.

Neljä taloutta 10 000/30/100, A ja V, siemenet 2129 ja 2131.
451–500:n uusinnassa 55 740 799 yritystä ja 46 655 708 vaihtoa.
Aiemmat päätöstarkisteet, raportit, loppu ja aiempi
tuotteittainen päivien luokitus täsmäsivät. Jatko 501–550:
55 507 436 yritystä, 46 549 680 vaihtoa. Uusi itsenäinen jatkaminen
525:n tallenteesta tuotti samat loput 25 raporttia, päätökset ja
tilan; ei laskettu lisähavainnoiksi.

**Pääehto:** sama tehtävä, tuote, myyjä ja seuraava vastaanottaja;
yhdeltä myyntipäivältä vähintään yhden perustarpeen verran lopulta
kulutettua tavaraa, vähintään kolme eri myyntipäivää kummankin
kirjanpidon samoina päivinä jokaisessa 25 kierroksen jaksossa.
Historia = molemmat jaksot 451–500. Jatko = molemmat 501–550.
Mukana vain saman jakson sisällä valmistettu ja kulutettu, tunnettu,
ei palaava eikä katkaistu, ulkoa saatu tavara. Loppumyyjä tarkoittaa
viimeistä välittäjää, ei suoraan valmistajalta saatua tavaraa.
Rooli on reitin kuvaus, ei henkilön ammattinimike.

| Tehtävä | Historiassa | Sama tehtävä jatkui | Lisäksi sama tavara¹ | Lisäksi muu kauppa² | Katkos³ | Lopussa ehdon täytti | Näistä uusia |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kerääjä → tukku | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Itse keräävä tukku → välittäjä | 219 | 0 | 40 | 95 | 84 | 175 | 175 |
| Ensimmäinen välittäjä → toinen | 2 289 | 16 | 649 | 846 | 778 | 2 020 | 2 004 |
| Viimeinen välittäjä → kuluttaja | 48 815 | 1 422 | 17 780 | 17 821 | 11 792 | 42 737 | 41 315 |

¹ Sama laji ja suunta ainakin kerran **molemmissa** uusissa jaksoissa,
mutta ei koko tehtävän ehtoa. ² Muu vaihto molemmissa, muttei
samaa tavaraa samaan suuntaan molemmissa. ³ Jommassakummassa tai
molemmissa ei yhtään keskinäistä vaihtoa. Nämä kolme ja jatkajat
summautuvat historiaksi. Uusi = ei täyttänyt lähtöehtoa, ei
välttämättä ensi kertaa tuttu. Taulukossa neljän historian
lukumäärät yhteensä. Sama henkilöpari voi esiintyä usean tuotteen
yhteydessä ja sama erä useassa eri tehtävässä. Ei yhteenlaskettavia
rivejä eikä lukumäärän verran riippumattomia henkilöitä.

**Ensimmäinen välittäjä → toinen, erikseen.** Järjestyksessä
lähtöjoukko, molemmissa uusissa jaksoissa sama tehtävä samalla
ostajalla, sama myyjä jatkoi mutta ainakin toisessa jaksossa
riittävä toisto vain muille, sama tavara samaan suuntaan, mikä
tahansa kauppa. Viimeiset kaksi saraketta sisältävät jatkajat.

| Koe | Aluksi | Sama | Muualle | Sama tavara | Tavara tai muu kauppa |
|---|---:|---:|---:|---:|---:|
| A 2129 | 410 | 2 | 49 | 152 | 307 |
| A 2131 | 405 | 1 | 33 | 127 | 300 |
| V 2129 | 793 | 6 | 120 | 209 | 486 |
| V 2131 | 681 | 7 | 108 | 177 | 418 |

Yhteensä 16 / 2 289 eli 0,70 % säilytti tehtävän samalla parilla.
Ehdon täytti heti seuraavassa jaksossa 134 ja viimeisessä 100,
joista 84 palasi vasta jälkimmäiseen. 326 lähtösuhteen myyjä siis
jatkoi tehtävää jollekin, 310:ssä näistä vaadittu toistuvuus
jäi alkuperäiselle vastaanottajalle saavuttamatta ainakin kerran.
Loppujakelussa vastaavat luvut ovat 16 011 ja 14 589.
Tämä ei ole erillisten myyjien lukumäärä.

**Listat ja katkokset.** Välittäjäpareista 2 183 / 2 289 oli
kummankin listalla alussa. Kaikissa 51 mittauspisteessä vähintään
yhdessä suunnassa: 16/16 jatkaneista, 641/649 muista saman tuotteen
myyjistä, 807/846 muuta kauppaa käyneistä, 120/778 katkoksista.
Molemmilta listoilta puuttui lopussa 656/778 katkoksista. Toisaalta
1 448 tapauksessa vähintään yksi listaus säilyi ja kauppa jatkui,
mutta vanha tehtävä ei täyttänyt ehtoa molemmissa jaksoissa.
Koko tulosta ei selitä tuttavien vaihtuminen.

**Herkkyys ja taloudellinen koko.** Kun yhteisiä myyntipäiviä riitti
yksi, välittäjäpareista jatkoi 584/36 402; viidellä 2/329.
Kolmen päivän ehto vain vanhin ensin: 68/7 272, vain uusin ensin:
363/15 866. Itse keräävän tukun 0/219 muuttui 3/962:een ja
8/2 093:een. Tämä on nimenomaan *tiukasti tunnistettava*
jatko, ei väite ettei muita jatkuvia suhteita voisi olla.
Kummankin eräkirjan erillisessä käsittelyssä jatkuvien
välittäjäparien osuus 501–550:n kaikesta kyseisen tehtävän
loppuun kulutetusta määrästä oli A:ssa 0,014–0,227 % ja V:ssä
0,219–0,795 %. Loppujakelussa vastaavasti 0,284–0,857 % ja
1,19–2,04 %. Ennakkoon valittua g15-esimerkkiä ei vaihdettu.

Kaikkien **itse keräävien tukkujen** kautta kulki A:ssa 1,76–2,39 %
ja V:ssä 0,71–0,92 % jälkijaksojen tuoreesta jäljitetystä ulkoisesta
kulutuksesta. **Erillisen kerääjän ja tukkurin** kautta A:ssa
0,0065–0,0087 % ja V:ssä 0,0057–0,0084 %. Nämäkin ovat molempien
kirjojen ja kahden siemenen vaihteluvälejä raakamäärin painotettuna;
saman erän useita kauppoja ei summata. Lukuihin sisältyvät myös
satunnaiset toimitukset tehtävän täyttäneiltä. Toimiva mutta vaihtuva
järjestelmä ei yksin osoita elintarviketukkua vastaavia pitkäaikaisia
asiointisuhteita.

### Vertailurajaus ennen aiempien asiakkaiden tarkistusta

Lähtökohtana on jo nähty tulos 16 / 2 289. Pelkästään alhainen
osuus ei tarkoita, että saman vanhan asiakkaan jatko olisi yhtä
todennäköistä kuin minkä tahansa aiemman asiakkaan. Tarkastellaan
samaa neljää taloutta. Tämä on uusi kuvaileva tarkistus jo käytetystä
aineistosta, ei uutta seurantaa tai satunnaiskoetta.

- Pääkysymys on saman tuotteen välitys ensimmäiseltä välittäjältä
  toiselle. Ehto kuten edellä, kolme päivää molemmissa kirjoissa
  samoina päivinä. Rinnalla itse keräävä tukku, kerääjä → tukku ja
  loppuvälittäjä → kuluttaja. Mittaa myös yksittäisen tuotteen
  myynti samassa suunnassa ilman roolivaatimusta, vähintään yhtenä
  tai kolmena päivänä kummassakin uudessa jaksossa, ja sama rooli
  heti ensimmäisessä uudessa jaksossa.
- Asiakaskunta on samalta myyjältä samaa tavaraa kumpanakin
  **lähtöjaksona** ainakin kolmena eri päivänä saaneet. Mukana
  myös maksuna saaneet. Älä valitse uuden jakson perusteella.
  Tarkista ensin, että kaikki vanhan roolin täyttäneet ovat tässä
  joukossa ja jälkijaksojen raakaluvut palauttavat aiemmat määrät.
- Vertaa kolmea tilannetta: S = vain sama myyjä ja tuote, K =
  lisäksi samat aiempien myyntipäivien luokat erikseen kummallekin
  jaksolle (3–5, 6–10, 11–25) ja sama kierroksen 500 tuttavuuden suunta
  (molempien, vain myyjän, vain ostajan tai ei kummankaan listalla). M = lisäksi
  sama ostettu nettomääräluokka, kummankin jakson summa suhteessa
  perustarpeeseen kahden potenssien välein. Suosion, eräkoon
  ja ostajan jatkomyynnin yhteyttä ei kokeellisesti vakioida.
- Ryhmässä n ostajaa, a aiemman roolin täyttävää ja b lopputuloksen
  täyttävää. Jos roolimerkinnästä ei saisi muuta tietoa, ryhmän
  laskennallinen päällekkäisyys olisi a×b/n. Summaa odotetut
  ja havaitut lukumäärät vain, kun on sekä roolisuhteita että
  verrokkeja. Ilmoita kattavuus ja vertaa myös verrokkien riskiä
  painottamalla niitä aiempien roolisuhteiden määrällä.
  Jos vertailu ei ole mahdollinen, sitä ei korvata nollalla.
  Ei riippumattomuusoletusta havaintojen kesken eikä p-arvoja.
- Seuraa etukäteen valitun g15-esimerkin kummankin henkilön
  g15-siirtoja, suuntia ja vastapuolimääriä jaksoissa 451–550.
  Erottele kahdenkeskiset ja kaikki kaupat. Uusi erä, sama päivä
  tai maksukäyttö ei ole välttämätön g15:n toteutuneelle siirrolle.
  Tämä ei ratkaise, kuka halusi lopettaa suhteen tai miksi.

## Ennustaako aiempi välityssuhde uutta?

[Tulokset ja tarkisteet](experiment_results/price_customer_match.json) ·
[Kaikki vertailut](experiment_results/price_customer_match.csv) ·
[Laskenta](scripts/price_customer_match.py)

**Kyllä lyhyesti, paljon heikommin pysyvästi.** Ensimmäinen
välittäjä → toinen, sama tavara, vähintään kolme päivää molemmissa
kirjoissa. Saman myyjän asiakkaat, aiemmat myyntipäivät ja
tuttavuuden suunta kuten yllä (K). Seuraavassa jaksossa aiempi
tehtävä toistui 6,44 %:ssa ja muilla vastaavilla asiakkailla
1,68 %:ssa. Ero oli positiivinen kaikissa neljässä historiassa
(+1,58…+6,70 prosenttiyksikköä). Tavaran luovutus sinänsä
**ei** jatkunut muita useammin molemmissa jaksoissa: 32,73 vs
35,71 %. Kolmena päivänä kummassakin 18,52 vs 17,74 %.
Tehtävän ennustaminen ei tarkoita kaikkea kauppaa koskevaa etua.

| Sama tehtävä molemmissa uusissa jaksoissa | Verrokin ehto | Aiemmista mukana | Verrokkeja | Jatkoi / sekoituksessa odotettu | Osuus % | Verrokit % | Ero %-yks. |
|---|---|---:|---:|---:|---:|---:|---:|
| Ensimmäinen → toinen välittäjä | S | 2 204 | 23 690 | 16 / 2,89 | 0,73 | 0,07 | +0,65 |
| Sama | K | 1 274 | 2 549 | 12 / 5,72 | 0,94 | 0,18 | +0,77 |
| Sama | M | 328 | 394 | 4 / 2,33 | 1,22 | 0,30 | +0,91 |
| Viimeinen välittäjä → kuluttaja | S | 42 315 | 137 054 | 1 222 / 763,30 | 2,89 | 1,32 | +1,57 |
| Sama | K | 20 737 | 30 374 | 543 / 437,95 | 2,62 | 1,62 | +1,00 |
| Sama | M | 7 216 | 8 122 | 151 / 125,02 | 2,09 | 1,38 | +0,71 |

1 364 445 aikaisemman asiakkaan, myyjän ja tuotteen yhdistelmää
neljässä historiassa. Luvut yhdistetty laskemalla havainto- ja
odotemäärät yhteen, osuudet aiempien roolisuhteiden määrällä
painottaen. Sarake *verrokit %* ei ole sekoitusodote: se on
vastaavien, lähtöehtoa täyttämättömien osuus. Ei uusia riippumattomia
siemeniä. Uusinnat tarkistivat 111 248 235 yritystä ja 93 205 388
kauppaa, tilat, aiemmat toimitusmäärät ja 16 jatkajaa.

- Ensimmäisessä välityksessä jäi M-ehdolla 328 / 2 289 vertailuun,
  vain viisi ryhmiin, joissa lopputulos vaihteli. Kolme neljästä
  jatkajasta oli samalla V-siemenellä 2131. K-ehdolla yhdellä
  neljästä ero oli jopa negatiivinen. **Ei vahvaa näyttöä
  pitkästä erityissuhteesta.**
- Loppujakelussa M-ehdon ero oli kaikissa neljässä positiivinen
  (+0,44…+1,01 prosenttiyksikköä). Toistuvuutta on helpompi
  tunnistaa. Sekin voi johtua esimerkiksi yhteensopivista
  tuotanto- ja kulutusrooleista. Vakiointi ei satunnaista asiakkaita.
- Itse keräävän tukun 219 suhteesta yksikään ei toistunut molemmissa
  uusissa jaksoissa; vertailuryhmien sekoitusodotekin oli nolla.
  Sama tavara kulki yhteen suuntaan molemmissa vähintään kolmena
  päivänä 20/219. Erillisen kerääjän ainoa suhde ei riitä vertailuun.

### Mitä tapahtui g15-tuotteelle?

Esimerkki 6031 → 6423. Aiemman tukkurin 6423 saamat ja luovuttamat
g15-erät **nettona vastaanottajalle** / erillisten vastapuolten
määrä. Molemmat suunnat, kaikki siirtotavat; mukana myös maksut.
Ei ehdotonta rajaa sadalle eri henkilölle usean päivän aikana.
Tämä ei ole varastotase, sillä luovuttajalta kuluu enemmän.

| Jakso | Kaikilta saatu / lähteitä | Kaikille luovutettu / vastaanottajia | Päiviä 6031 → 6423 | Päiviä 6423 → 6031 |
|---|---:|---:|---:|---:|
| 451–475 | 4 079 347 / 45 | 3 642 997 / 105 | 15 | 9 |
| 476–500 | 12 593 432 / 46 | 9 076 844 / 109 | 14 | 14 |
| 501–525 | 0 / 0 | 973 952 / 77 | 0 | 0 |
| 526–550 | 759 911 / 7 | 1 269 747 / 77 | 0 | 0 |

**Tulkinta muuttuu:** ensimmäisen uuden jakson aikana ei vain
vaihdettu 6031:tä toiseen toimittajaan. Tukku ei ottanut vastaan
yhtään g15-erää koko 25 kierroksen jaksolla. Se luovutti sitä silti
kaikkina 25 päivänä. Myös 6031:n omien lähteiden määrä supistui
41:stä kahteen ja nousi uudelleen 17:ään. Viimeisessä jaksossa
molemmat toimijat saivat ja luovuttivat g15:tä taas monille,
mutta eivät toisilleen. Toimitusreitillä aiempi yhden suunnan
tulkinta ei saa peittää toiseen suuntaan toteutuneita muita kauppoja.

### Ennen jatkoerittelyä: purkaako välittäjä varastoaan?

g15:stä on jo nähty juuri yllä olevat luvut ja loppuvarastot.
Seuraava on mekanismin etsintää samalla aineistolla, ei vahvistus
uudella siemenellä. Toistetaan laskenta kaikille 2 289 vanhalle
välittäjäparille. Yksi aineellinen virta kumpaankin suuntaan
vaihtokauppaa kohti. Vastaanotto nettona, luovutus bruttona,
kitka erotuksena; ei toista vähennystä. Tarkistetaan tilit
henkilöittäin tavaralajeittain.

- Molemmissa uusissa 25 kierroksen jaksoissa erotellaan saman
  tavaran toimitus samaan suuntaan, kummankin jatkunut tavarakauppa
  muiden kanssa, aiemman vastaanottajan **kaikkien saantojen**
  tauko, luovuttajan kaikkien toimitusten tauko ja molempien tauko.
  Sekä raaka siirto että jatkunut välitystehtävä ovat eri kysymyksiä.
- Käytetään myös yhtä havaintoa per vastaanottaja ja laji riippumatta
  siitä, moneltako taholta aiemmin osti. Mittaa varaston purku,
  vastaanottaminen ja luovuttaminen seuraaville. Laske erikseen
  aiemmat vastaanottajat, joilla ei ollut yhtään uutta saantoa
  mutta jotka yhä luovuttivat tavaraa. Mikä osuus luovutuksista
  **vähintään** täytyi rahoittaa avausvarastosta, vaikka kaikki
  oma uusi tuotanto ja saadut tavarat luettaisiin ensin luovutuksiin?
- Vertaa ennen jaksoa vallinnutta varaston suhdetta perusrajaan.
  Suhde yli yhden ei tarkoita, että ostaminen on mahdotonta.
  Omaehtoista hankintaa voi kasvattaa oma likviditeettihavainto,
  vastapuolena tavaraa vastaanotetaan eri ehdolla ja varasto
  muuttuu kesken vuoron. Aiemmat tehtävät ja hintarajat eivät ole
  satunnaistettuja. Paljon varastoineen ostotauko voi olla seuraus
  myös heikosta menekistä, ei varaston syy.
- Erottele 6031:n ja 6423:n g15:lle avausvarasto, saannot, valmistus,
  suora kulutus, bruttoluovutus, sen sisältämä kitka, pilaantuminen ja
  loppu. Kytke aineistoon jo tallennetut 500, 525 ja 550 tilat.
  Ei agenttien päätösten muutoksia.

## Varaston purku vai kauppa toisten kanssa?

[Henkilötilit ja esimerkki päivittäin](experiment_results/price_drawdown.json) ·
[Laskenta](scripts/price_drawdown.py) ·
[Toistaminen](PRICE_TRIAL_HANDOFF.md#vanhojen-toimitussuhteiden-varastotase)

**Katkennut toimitus ei yleensä johdu siitä, ettei vastaanottaja
ottaisi enää samaa tuotetta keneltäkään.** Se laji, myyjä ja
vastaanottaja, joilla aiempi toistuva välitystehtävä oli havaittu,
tarkistettiin uudestaan. Nyt yksikin aineellinen siirto riitti.
Molemmat luovutukset ovat mukana, myös mahdollinen maksaminen.
Siksi toisten kanssa jatkaminen ei osoita tietoista kilpailutusta.

| Tapahtuma / 2 289 aiempaa suhdetta | 501–525 | 526–550 |
|---|---:|---:|
| Aiempi myyjä luovutti tämän tuotteen samalle vastaanottajalle | 1 247 | 900 |
| Ei keskenään tähän suuntaan, mutta myyjä luovutti muille ja vastaanottaja sai muilta | 827 | 1 179 |
| Vain vastaanottajan kaikki saannot pysähtyivät | 165 | 142 |
| Vain myyjän kaikki luovutukset pysähtyivät | 41 | 63 |
| Molemmat pysähtyivät | 9 | 5 |

Toisten kanssa jatkoi molemmissa tehtävissä 827/1 042 = 79,4 %
ja 1 179/1 389 = 84,9 % **puuttuvista yhteyksistä**. Vaihtelu eri
siemenillä ja säännöillä 70,9–82,8 % ja 79,4–97,1 %. Samaa tavaraa
siirtyi samaan suuntaan molemmissa jaksoissa aiemmin raportoidut
665 kertaa eri suhteilta laskettuna. Ei vaadita, että toiselta
saatu erä olisi sama kuin joltakulta toiselta aikaisemmin saatu
tai ettei samassa parissa olisi vastakkaista virtaa.

### Päällekkäiset toimittajat pois

Nyt yksi tapaus per vastaanottaja, tuote ja talous: 2 197.
Perusraja on kunkin jakson alun varastoraja, ei fyysinen
enimmäismäärä. Oma hankintatavoite voi olla suurempi.

| 25 kierroksen tilanne | 501–525 | 526–550 |
|---|---:|---:|
| Ei yhtään saantoa | 164 / 2 197 | 138 / 2 197 |
| Ei saantoja, avausvarasto yli rajan | 148 / 932 (15,9 %) | 116 / 1 075 (10,8 %) |
| Ei saantoja, avausvarasto enintään rajalla | 16 / 1 265 (1,3 %) | 22 / 1 122 (2,0 %) |
| Ei saantoja, mutta luovutti edelleen | 147 | 110 |
| Näistä varasto pieneni | 139 | 103 |
| Näistä luovutuksia ei voinut kokonaan kattaa uudella tavaralla | 137 | 99 |

Rajan ylittäneillä tauot yleisempiä kaikissa kahdeksassa
historia–jakso-yhdistelmässä. **Kaikkien 148 ja 116 tauolla olleen
ylittäjän varasto pieneni**. Erillinen määräraja lasketaan kullekin
vastaanottajalle ja lajille ennen summausta:
`max(0, bruttoluovutus − tuotanto − nettosaanto)`. Mukaan luetaan
jopa myöhemmin samassa jaksossa tuotettu tavara, joten tämä on
varovainen alaraja, ei erien ajoitusta hyödyntävä arvio. Niillä,
jotka aloittivat yli rajan, eivät saaneet mitään ja silti luovuttivat,
vähintään 99,99 / 74,65 % bruttomäärästä oli vanhaa. Kaikilla ilman
saantoja luovuttaneilla vastaavasti 45,29 / 21,21 %. Tuotemäärät
eivät ole hinta- tai aikapainotettuja. Pieni joukko suuria
valmistajia voi hallita määrää. Kauppasuhteen luokitus ei takaa,
että vastaanottaja olisi vain välittäjä.

### G15:n aineellinen tase

V, 2129. Määrä pyöristetty yksiköiksi. Luovutus sisältää kitkan.
Pilaantuminen on eri tapahtuma. Tasetta ei muodosteta
vähentämällä kitkaa toistamiseen.

| Jakso, henkilö | Alku | Saanto | Valmistus | Oma kulutus | Luovutus | Siitä kitkaa | Pilaantui | Loppu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 501–525, 6031 | 607 749 | 52 963 | 0 | 209 490 | 153 215 | 18 026 | 61 533 | 236 473 |
| 501–525, 6423 | 2 628 726 | 0 | 0 | 335 145 | 1 079 916 | 105 964 | 220 006 | 993 659 |
| 526–550, 6031 | 236 473 | 537 026 | 0 | 20 520 | 517 616 | 59 493 | 0 | 235 363 |
| 526–550, 6423 | 993 659 | 759 911 | 3 301 | 34 656 | 1 404 964 | 135 217 | 0 | 317 251 |

Tukun 6423 varasto **yksin** kattoi ensin kaikki lähdöt ja oman
kulutuksen. Vähenemisestä 59,6 % päätyi muille, 20,5 % omaan
käyttöön, 13,5 % pilaantui ja 6,5 % kului kitkaan. Ensimmäinen
uusi saanto vasta kierroksella 532. Edellisen kierroksen lopussa
varasto oli 410 468 ja raja 403 377; kierroksella 532 lopussa
261 742 ja 484 053. Seuraavan 25 kierroksen bruttoluovutuksista
vielä vähintään 45,68 % oli jakson alun varastoa. Eri asia on,
olisiko juuri entisen kerääjän tarjous ollut toteuttamiskelpoinen.

### Virhetarkistus: kahden suuren luvun erotus

Ensimmäinen laskenta keskeytettiin: V 2129, 501, henkilö 11,
g2. Henkilö valmisti 298,471069, mutta tavoitteesta 87 095,375
vähennetty jäljellä oleva tarve antoi 298,468750. Kummatkin
lähtöluvut ovat yksitarkkuudella. Kummallakaan varastolla tai
vaihdolla ei ollut tässä solussa osuutta. Ei talousmallin muutosta.
Kirjattu kulutus ja varsinainen tapahtumien tase pidetään erillään.

Uusinnassa sama 111 248 235 yrityksen ja 93 205 388 vaihdon
historia, eivät uusia havaintoja. Viimeiset 50 kierrosta jokaisessa
neljässä taloudessa: 60 miljoonaa henkilö–tuote–kierrosta. Jokainen
uusi aineellinen tase läpäisi alkuperäisen rajan, enintään 3 %
sallitusta virheestä. Kulutus laskettiin avausvarastosta vuorolle
asti jo toteutuneet vaihdot huomioiden, suorista toimituksista ja
omaan käyttöön valmistetuista eristä. Tarkistus koko kierroksen
tavaravirrasta, alku- ja loppusaldosta. Menetelmiä ei pidä tulkita
kahdeksi riippumattomaksi aineistoksi.

Kirjatun ja näin saadun kulutuksen ero ylitti saman tiukan
aineellisen tarkistusrajan V:ssä 5 541 ja 6 013 kertaa, A:ssa ei
kertaakaan. Suurin ero 0,08463 yksikköä. Yksikään ero ei vaihtanut
alle 99 %:n perustarveluokkaa eikä yhtään tällaista puutetta
havaittu. Väärää kirjaustapaa ei käytetä toteutuneena virtana.
Ensimmäisen kesken jääneen version tulosta ei yhdistetä uuteen.

### Ennakkorajaus: säilyykö keräily molempiin suuntiin?

Aiempi seuranta koski seuraavaa vastaanottajaa. Se ei mitannut,
tuliko saman välittäjän tavara edelleen samoilta valmistajilta.
Selvitetään tämä **samoilla jo päätetyillä V-historioilla**:
10 000 henkilöä, 100 tuttavapaikkaa, 30 ja 100 tuotetta,
2129 ja 2131. Ensimmäiset kaksi osajaksoa 451–475 ja 476–500,
uudet 501–525 ja 526–550. Ei jatkoajan valintaa jakelutulosten
perusteella eikä kehityksestä riippuvaa muutosta sääntöihin.

- Tuore saman jakson sisällä tuotettu, vastaanotettu ja kulutettu
  ulkoinen tavara; reitti tunnettu ilman paluuta tai katkaistua
  loppua. Määrä on lopulta kulutettu, ei alkuperäinen bruttomäärä.
  Luetaan valmistajan luovutuspäivä ja ensimmäisen välittäjän
  luovutuspäivä kauppanumeroista, ei tuotannon tai kulutuksen päivästä.
- Mukaan ensimmäinen välittäjä, joka luovuttaa seuraavalle
  välittäjälle. Aiemman tiukan ehdon mukainen itse keräävä tukku
  sekä erillinen kerääjä ennen tukkua tarkastellaan omina tehtävinään.
  Ensisijainen havainto on henkilö–tuote, ei jokaista ostajaa kohti
  uudestaan painotettu henkilö.
- Työn toistuminen edellyttää merkittävää saantoa ja merkittävää
  luovutusta kumpaakin ainakin kolmena eri päivänä **kussakin**
  osajaksossa. Nämä eivät välttämättä ole samat kolme päivää.
  Myös tässä vähintään yksi tuotteen perustarve vastaanotetuksi
  asti per päivä ja samat päivät molemmilla eräkirjaustavoilla.
  Raportoidaan myös yhden ja viiden päivän rajoilla. Rinnalla
  molemmat eräkirjat erikseen.
- Erotetaan työn jatkuminen, vähintään yhden saman toimittajan
  jatkuminen, vähintään yhden saman asiakkaan jatkuminen, nämä
  molemmat sekä vielä tiukemmin: **kyseisen valmistajan tavara
  todella kulkee saman välittäjän kautta samalle vastaanottajalle**.
  Myös yksittäisen pysyvän sidoksen ja kolmikon on ylitettävä oma
  päivärajansa. Kolmikolle tarkistetaan molemmat siirrot. Näin
  kahta toisistaan riippumatonta suhdetta ei kutsuta pysyväksi
  toimitusreitiksi. Kerrotaan lisäksi vaihtuvuus jaksoittain:
  lähtöjoukko, molemmissa uusissa jaksoissa toistuva osa,
  uusiin jaksoihin ilmaantuneet. Ei tulkintaa kuljetusten tai
  yritysten olemassaolosta.
- Ensimmäisellä 50 kierroksella toistetaan aiemmat tuotekohtaiset
  myyntipäivät molemmissa kirjanpidoissa. Kaikkien neljän jakson
  vastaanottajamäärät ja niiden leikkaukset verrataan 30 tuotteen
  aiempaan kokeeseen. Kaikissa täsmäytetään myös 501–550:n
  yritykset, kaupat, raportit, tallenteet ja päätökset ennustetestiin.
  Yksittäistä tuottaja–välittäjä–vastaanottaja-yhteyttä ei päätellä
  suoraan kolmesta peräkkäisestä kaupasta.
- Erikseen yhteiset tuotteet g0–g29 ja vain laajassa valikoimassa
  olevat g30–g99. Raportoidaan yhteiset ja tuotekohtaiset määrät,
  osuudet omasta lähtöjoukosta, tyhjälle joukolle ei prosenttia.
  Kyseessä on koko valikoiman, aikabudjetin ja markkinoiden
  muutos, ei tuotevalikoiman puhdas kausaalivaikutus.

### Pysyvyys on hankintapäässä, ei välttämättä koko ketjussa

[Selattava taulukko, osio 07](experiment_results/price_grid.html#assembly) ·
[kaikki havainnot](experiment_results/price_sourcing.json) ·
[tuoterivit](experiment_results/price_sourcing.csv) ·
[laskenta](scripts/price_sourcing.py)

Vain V, samat kaksi siementä 2129 ja 2131 kumpaakin valikoimaa kohti.
Uusintakirjaus kattoi 245 423 482 yritystä ja 195 262 084 kauppaa.
Tarkastelun perusyksikkö on **saman ajon henkilö ja tuote**, ei
henkilö, myyty määrä eikä sama agentti kahdessa eri taloudessa.
Lähtö = ehto täyttyy molemmissa ensimmäisissä 25 kierroksen jaksoissa.
Jatkaa = kaikissa neljässä. Hankinta ja asiakas = jatkavalla vähintään
yksi pysyvä toimittaja tai yksi pysyvä seuraava välittäjä. Molemmat ei
vielä takaa, että saman toimittajan tavara päätyy pysyvälle asiakkaalle.
Vasta viimeisessä sarakkeessa todetaan tämäkin. Kolmen päivän raja
ja yhteinen kirjaus yllä määritellyllä tavalla.

| Tehtävä ja valikoima | Lähtö | Jatkaa | Hankinta | Asiakas | Molemmat | Sama reitti |
|---|---:|---:|---:|---:|---:|---:|
| Ensivälittäjä, 30 | 10 331 | 1 893 | 175 | 13 | 5 | 0 |
| Ensivälittäjä, 100 | 38 849 | 6 264 | 2 305 | 115 | 84 | 8 |
| 100:sta vain g0–g29 | 6 001 | 1 192 | 696 | 68 | 53 | 6 |
| 100:sta vain g30–g99 | 32 848 | 5 072 | 1 609 | 47 | 31 | 2 |
| Itse keräävä tukku, 30 | 514 | 36 | 1 | 0 | 0 | 0 |
| Itse keräävä tukku, 100 | 80 | 4 | 1 | 0 | 0 | 0 |
| Erillinen kerääjä ennen tukkua, 30 | 1 | 0 | 0 | 0 | 0 | 0 |
| Erillinen kerääjä ennen tukkua, 100 | 0 | 0 | 0 | 0 | 0 | 0 |

- 30 tuotteen kokeessa jatkavista ensivälittäjistä 9,2 % säilytti
  toimittajan. Sadan tuotteen kokeessa osuus oli 36,8 %, **samoilla
  tuotteilla** g0–g29 peräti 58,4 %. Näillä 30 tuotteella osuus oli
  suurempi 57:ssä 59 vertailukelpoisesta tuote–siemenparista, yksi
  tasan, yksi pienempi; yhdestä puuttui nimittäjä. Ero ei rajoitu
  siihen, ketkä ylipäänsä pysyvät työssä. Kaikista lähtöjaksojen
  säännöllisistä hankintasuhteista säilyi 194/5 479 (3,5 %) vastaan
  775/5 284 (14,7 %) samoilla tuotteilla. Suunta oli tämä 51/60:ssa.
- Varsinainen reitti toistui sadan tuotteen kokeessa g12:lla
  ensimmäisellä siemenellä, toisella g6, g13, g27, g28, g29 sekä
  kahdesti g35:llä. Jatkavia täydellisiä reittejä löytyi 8/2 741
  lähtöreittiä vastaan 0/117. Asiakassuhteita voi säilyä vaikka
  toimituserän alkuperä vaihtuisi. Pienen reittimäärän perusteella
  ei voi päätellä, että tietty tuote olisi yleinen maksuväline.
- Täysin eri parit voivat täyttää saman tehtävän myöhemmin.
  Ensivälittäjinä toimivia oli kahdessa viimeisessä jaksossa
  10 285 ja 32 980. Näistä 8 392 ja 26 716 eivät olleet mukana
  molemmissa ensimmäisissä. Uusi tässä mielessä ei tarkoita
  ensikertalaista. Tehtävän säilyminen taloudessa ei siis edellytä
  sen säilymistä samalla ihmisellä.
- Itse keräävän tukun lähtöjoukko sadan tuotteen kokeessa alkoi
  **g45:stä** kummallakin siemenellä. Todisteita ei tässä rajauksessa
  saatu siitä, että g0–g29:n uusi pysyvä tuottajasuhde olisi yleensä
  osa keräilijän ja tukun muodostamaa pysyvää porrasta.

#### Kuinka paljon kirjaustapa ratkaisee?

Ensivälittäjät, luvut ovat jatkavia henkilö–tuotepareja. Viimeiset
kolme saraketta ovat jatkavien osajoukkoja, eivät keskenään erillisiä.

| Tuotteita | Erät ja päiviä | Jatkaa | Hankinta | Asiakas | Sama reitti |
|---:|---|---:|---:|---:|---:|
| 30 | molemmat 1 | 6 860 | 1 668 | 316 | 4 |
| 30 | molemmat 5 | 771 | 37 | 2 | 0 |
| 30 | vanhin ensin 3 | 3 912 | 461 | 45 | 2 |
| 30 | uusin ensin 3 | 6 530 | 1 065 | 176 | 12 |
| 100 | molemmat 1 | 21 155 | 11 088 | 1 458 | 256 |
| 100 | molemmat 5 | 2 694 | 811 | 12 | 0 |
| 100 | vanhin ensin 3 | 12 436 | 4 937 | 331 | 109 |
| 100 | uusin ensin 3 | 22 380 | 9 716 | 1 209 | 530 |

Hankintapuolen suurempi pysyvyys säilyy, mutta yksittäisten
ketjujen määrä riippuu vahvasti tunnistuksesta. Itse keräävällä
tukulla ei ole kummassakaan valikoimassa yhtään samaa kokonaista
reittiä edes yhteisellä yhden päivän rajalla tai erillisissä
kolmen päivän kirjanpidoissa. Tämä ei tarkoita, ettei keräilyä
esiintyisi. Harvakseltaan, yli 25 kierroksen vaihteen tai
pitkästä varastosta toimitettu tavara jää mittarista pois. Malli
ei nimeä fyysisiä eriä, alueita, kuljetusmatkoja eikä sopimuksia.
Ero on kuvaileva, ei hinta- tai valikoimakäsittelyn syyvaikutus.

### Ennen jatkolaskentaa: selittääkö valmistajien vähyys pysyvyyttä?

Edellinen taulukko tunnetaan jo. Jälkikäteinen selitystesti
**ensivälittäjästä** kahdella V-siemenellä, ei riippumaton toisto
eikä ehdotus toimijan tietojen laajentamiseksi. Erota sijainti
verkossa ja tuotannon keskittyminen. Tarkastellaan samojen lajien
g0–g29 **muutosta** suppeasta laajaan talouteen. Tavoite on osuus
säännöllisistä hankintasuhteista, joka säilyy 451–550 (täyttää ehdon
kaikissa neljässä jaksossa / kahdessa ensimmäisessä). Toissijaisena
sama asiakassuhteille. Päämittaus molemmille kirjoille yhteisellä
kolmen päivän rajalla, erikseen yksi ja viisi sekä kirjat erikseen.
Ilman yhtäkään alkuperäistä suhdetta ei lasketa osuutta eikä eroa.

1. Ennen tunnistusjaksoa 426–450 havaittujen tuotannon tehollisten
   valmistajamäärien (päivän käänteinen HHI) keskiarvo. Erikseen
   kierroksella 450 tarjottavaan määrään yltävät tuottajaroolit
   koko väestössä ja heidän keskimääränsä tuttavalistoilla.
   Tee ero todellisten ja satunnaisesti koottujen listojen välillä.
   Muutokset mitataan asteikolla log(1 + luku). Markkinatiedot
   lasketaan vain jälkikäteen.
2. Kuinka usein tuotannon tai tarjonnan keskittyminen ja pysyvyys
   muuttuvat samansuuntaisesti? Entä kun muutosta on enemmän:
   onko myös pysyvyyden muutos suurempi? Ilmoita erot, järjestys-
   korrelaatio ja nollat rehellisesti. Suunta yksin ei riitä.
3. Sovita muutoksen ennuste yhden siemenen tuotteisiin ja mittaa
   toisella, vaihda osat. Kaikkien vertailukelpoisten tuotteiden
   paino sama. Ei valintaa jälkijakson tuloksilla. Vertaa nollaan,
   koulutuksen keskiarvoon ja vakioon + log(g+1), sitten lisää
   tuotantoluku, tarjoajien luku tai oman verkon keskimäärä
   yksi kerrallaan. Tarkista erikseen lisätieto tarjoajien
   satunnaisodotukseen nähden. Tavallinen pienimmän neliösumman
   sovitus ilman leikkausta, keskimääräinen itseis- ja neliövirhe
   (myös neliöjuuri). Toista päätarkistus myös erikseen saman
   talouden **eri tuotteiden** tasoeroille; tuotejakauman ja
   talouden koon vaikutuksia ei pidä sekoittaa toisiinsa.
4. Näillä muuttujilla ei havaita, mitä juuri tietty ostaja tiesi,
   olisiko toiselta saanut saman erän, tai mikä on syy ja seuraus.
   Henkilöiden havaintoja ei käsitellä riippumattomina kokeina.
   Tuottajarooli tilakuvassa ja tavaran valmistaja todellisessa
   jäljityksessä eivät määritelmällisesti ole sama joukko.

### Valmistajien määrä ja tutut tarjoajat ennen seurantaa

[Hankintasuhteet ja tarjonta tuotteittain](experiment_results/price_sourcing_scale.csv)
· [ennusteet ja aineistot](experiment_results/price_sourcing_scale.json)
· [laskenta](scripts/price_sourcing_scale.py)

**Samat tavarat kahdessa erikokoisessa valikoimassa.** V, molemmissa
10 000 henkilöä, 100 tuttavapaikkaa. Kaikissa 60 tuote–siemenparissa
valmistajien tehollinen määrä pieneni. Lajien g0–g29 mediaani meni
163 → 71 ja 160 → 69. Myytävää omistavien tuottajaroolien mediaani
meni 258 → 110 ja 222 → 110. Eri asia on, montako heistä päätyi
tuttavalistoille: keskimääräisen lukumäärän mediaani 2,73 → 1,36 ja
2,26 → 1,39 (satunnaisluetteloilla vastaavat odotukset 2,58 → 1,10
ja 2,22 → 1,10). Viimeksi mainittu vertailu ei vaihda tuttavia
simulaatiossa.

**Suurempi keskittymisen muutos ei ennustanut suurempaa
pysyvyyden muutosta.** Samojen tavaroiden hankintasuhteiden pysyvyysero
oli keskimäärin +14,13 ja +11,07 prosenttiyksikköä (samanpainoiset
tuotteet). Spearmanin järjestyskorrelaatio keskittymisen kasvuun
oli −0,10 / −0,03, tarjoajien vähenemiseen −0,14 / −0,18 ja
tuttavapiirissä olevien tarjoajien vähenemiseen −0,19 / −0,25.
Yhden talouden sisältä katsoen tuotannon keskittyminen ja suhteen
pysyvyys korreloivat suppeassa taloudessa +0,35 / +0,32 mutta
laajassa −0,45 / −0,42. Vertailut eivät mittaa samaa asiaa.

| Ennuste 30 yhteisen tuotteen pysyvyyden **muutokselle** | Testi 2129: MAE / RMSE | Testi 2131: MAE / RMSE |
|---|---:|---:|
| Ei muutosta | 16,00 / 18,09 | 12,95 / 15,46 |
| Toisen siemenen keskimääräinen muutos | 9,58 / 11,71 | 9,00 / 11,21 |
| Perustarpeen mittakaava | 7,94 / 9,48 | 7,95 / 9,55 |
| Lisäksi tuotannon keskittyminen | 7,76 / 9,23 | 8,06 / 9,58 |
| Sen sijasta tarjoajien määrä | 7,49 / 9,24 | 7,79 / 9,23 |
| Sen sijasta keskimäärä omilla listoilla | 7,58 / 9,29 | 7,85 / 9,36 |
| Sen sijasta satunnaislistan odotusarvo | 7,47 / 9,20 | 7,78 / 9,18 |
| Satunnaisodotus ja todellinen poikkeama | 7,95 / 9,43 | 7,27 / 8,42 |

Virheet prosenttiyksikköinä. Viimeiset viisi riviä sisältävät myös
perustarpeen. Kun satunnaisodotus on täsmälleen sadasosa tarjoajien
määrästä, noiden kahden rivin ero johtuu log(1+x)-asteikosta.
Oman verkon poikkeama satunnaisodotuksesta korreloi pysyvyyden
muutokseen +0,25 / +0,55. Sillä ei silti saada johdonmukaista
parannusta molempiin virheisiin ja molemmille siemenille. Tarjoajien
lukumääränkin pieni etu katoaa esimerkiksi yhden päivän rajalla.
Saman talouden **tasojen** ennustamisessa valmistajaluvun lisääminen
pienentää MAE:tä suppeassa kummallakin, laajassa vain toisella
siemenellä. Asiakassuhteissa muutoksen keskiarvo on 0,00 / +1,79 pp,
molemmissa yksi tyhjä nimittäjä ja kymmenen tasatulosta. Yksi
g20-suhde, joka säilyi suppeassa 1/1 mutta laajassa ei yksikään,
riittää liikuttamaan ensimmäistä tulosta noin 3,45 pp.

**Aineistosta löytynyt erottelu, ei ennalta päätetty raja:**
kun sadan tuotteen kokoonpano korvasi 30 tuotteen kokoonpanon,
juuri g0–g3:n pysyvyys aleni molemmilla siemenillä jokaisella
neljällä lajilla. Ensimmäisellä siemenellä yksikään muu laji ei
laskenut, toisella laski lisäksi g5 (−0,15 pp). Raakasuhteista:

| Tavarajoukko | 30 lajia, säilyi | 100 lajia, säilyi |
|---|---:|---:|
| g0 | 8/90 (8,9 %) | 3/74 (4,1 %) |
| g0–g3 | 58/461 (12,6 %) | 19/407 (4,7 %) |
| g4–g29 | 136/5 018 (2,7 %) | 756/4 877 (15,5 %) |

g0–g3-ryhmän suunta säilyi kummallakin siemenellä, kun riitti
yksi päivä tai kun kolmen päivän havaintoon käytettiin kirjanpitoja
erikseen. Viiden päivän yhteisrajalla toisessa kokeessa 5/81 → 4/63,
eli osuuden suunta juuri vaihtui. Pelkällä g0:lla jo yhden päivän
raja antaa eri suunnan. Neljän lajin rajaa ei käytetä agentin
säännöissä eikä sitä kutsuta rahallistumiskynnykseksi.

### Seuraava erittely: kuka vaihtoi kumppania?

Tarkistetaan sama 451–550 aineisto ensimmäisen välittäjän ja tämän
toimittajan kannalta erikseen. Erota kaksi eri lähtöjoukkoa:
henkilö–tuote, joka hankkii ja välittää eteenpäin, sekä
valmistaja–välittäjä–tuote, jossa sama valmistaja toimittaa tuoretta
kulutettavaa tavaraa tähän käyttöön. Jälkimmäinen ei yksin vaadi
yhdeltä välittäjältä toistuvia luovutuspäiviä. Henkilöjoukosta
erotetaan tehtävässä jatkaminen, saman säännöllisen toimittajan pito,
vaihtaminen ja ilman yhtä säännöllistä toimittajaa jääminen.
Alkuperäisestä suhteesta erotetaan, jatkuuko tämän valmistajan toimitus
toiselle, tämän henkilön hankinta toiselta, itse suhde tai ei kumpikaan.
Tarkista myös samojen ihmisten välinen muu kauppa, molempien
tuttavalistat ja lyhyemmät reitit. Havaittujen toimitusten loppumista
ei pidä tulkita vapaaehtoiseksi kumppaninvaihdoksi.

Jälkikäteen havaittu g0–g3 käsitellään vain selitettävänä esimerkkinä.
Raportoi kaikki tuotteet ja g4–g29 vertailuksi, kolme päivää yhteisenä
ensisijaisena ehtona ja muut rajat kuten yllä. Erota kumpaakin uutta
jaksoa koskeva ehto ja sen täyttyminen vain satunnaisesti. Jos
henkilöä ei näy pitkällä reitillä, hänen tavaransa voi silti päätyä
välittäjän omaan käyttöön tai suoraan kuluttajalle. Ei uutta siementä,
ei uutta taloussääntöä.

### Miksi sama toimittaja ei näy enää? 26.12.2026

[Toimittajien vaihto](experiment_results/price_grid.html#upstream)
| [kaikki tavarat](experiment_results/price_supplier_switch.csv)
| [luvut kummallakin siemenellä](experiment_results/price_supplier_switch.json)
| [toistaminen](PRICE_TRIAL_HANDOFF.md#toimittajien-ja-tehtävien-vaihtuminen)

**Harvinaisimman neljän tuotteen ryhmässä tehtävän toistuminen
samalla ihmisellä harveni, mutta siinä jatkavat pitivät aiempaa
useammin kiinni samasta lähteestä.** Muut yhteiset tuotteet
poikkesivat tästä. Kyse on tavaran kulusta, ei toimijan ilmoittamasta
tarkoituksesta tai siitä, että samaan yritykseen olisi palkattu eri
ihminen. V eli tavarapuskuri, 10 000 henkilöä, 100 tuttavapaikkaa,
siemenet 2129 ja 2131 summattu. Uusinnat tarkistettiin 451–550
aiempia päätöksiä, laskureita, tiloja ja raportteja vasten.
Samat historiat kuin edellä, ei uusia toistoja näyttömäärään.

#### 1. Sama välittäjä ja sama tuote

Lähtöjoukko: valmistajan jälkeinen ensimmäinen välittäjä, joka
hankki ja siirsi tuotetta seuraavalle välittäjälle ja jolla oli
**vähintään yksi sama säännöllinen valmistaja** molemmilla
ensimmäisillä 25 kierroksen jaksoilla. Tehtävässä voi jatkaa,
vaikkei yksikään valmistaja yksin riittäisi säännölliseksi.
Kolme päivää sekä saantoa että luovutusta jaksoa kohti molemmilla
kirjaustavoilla. Sama henkilö kerran tuotetta kohden. Kunkin rivin
neljä viimeistä lukua muodostavat lähtöjoukon.

| Tavara | Lajeja | Lähtöjoukko | Sama lähde | Toinen lähde | Ei säännöllistä | Ei jatka tehtävässä |
|---|---:|---:|---:|---:|---:|---:|
| g0–g3 | 30 | 389 | 51 | 27 | 44 | 267 |
| g0–g3 | 100 | 311 | 15 | 2 | 6 | 288 |
| g4–g29 | 30 | 4 036 | 124 | 260 | 401 | 3 251 |
| g4–g29 | 100 | 4 151 | 681 | 158 | 151 | 3 161 |
| g30–g99 | 100 | 23 430 | 1 609 | 920 | 1 115 | 19 786 |

- g0–g3: tehtävässä jatkavien osuus 122/389 → 23/311
  (31,4 → 7,4 %). **Jatkavista** saman lähteen piti 51/122 → 15/23
  (41,8 → 65,2 %). Kummallakin siemenellä samat suunnat:
  2129: 58/177 → 14/177 ja 23/58 → 10/14;
  2131: 64/212 → 9/134 ja 28/64 → 5/9. Yksin g0:lla
  jälkimmäinen vertailu on 7/9 → 2/2. Kahta jatkajaa ei pidä yleistää.
- g4–g29: tehtävässä jatkoi 785/4 036 → 990/4 151 (19,5 → 23,8 %),
  sama lähde säilyi 124/785 → 681/990 (15,8 → 68,8 %).
  Jälkimmäinen osuus 18,1 → 68,5 % ja 12,7 → 69,1 % siemenittäin.
  Ei edellytetä yksinomaista kumppania.
- Henkilö–tuotepareista laskettu pysyvyys on näiden kahden osuuden
  tulo. g0–g3:ssa muutos on −8,29 prosenttiyksikköä. Jaettaessa
  yhteisvaikutus puoliksi tehtävän jatkumisen osuus muutoksesta
  on −12,82 ja saman tuottajan pito jatkajilla +4,54 pp. g4–g29:
  +13,33 = +1,86 ja +11,47 pp. Laskukaava on kummankin tekijän
  muutos kertaa toisen kahden arvon keskiarvo. Luvut pyöristetty.
  Tämä on kirjanpidollinen jako, ei syyvaikutus: jatkajat valikoituvat.
- Ensivälittäjien koko joukko, myös ilman yhtä säännöllistä lähdettä:
  g0–g3 709 → 728 henkilö–tuoteparia suppean talouden seurannassa,
  405 → 251 laajassa. Jälkimmäisistä 251:stä 226 ei täyttänyt
  alkuperäistä tehtäväehtoa molemmissa aikaisemmissa jaksoissa.
  Kyse ei ole pelkästä samojen tehtäväpaikkojen haltijoiden vaihdosta.

#### 2. Sama tuottaja, välittäjä ja tuote

Hankintasuhde määritellään tuottajalta saadun, toisen välittäjän
kautta kulutetun tavaran saantipäivistä. **Ei vaatimusta**
luovutuspäivien määrästä. Siksi suhteiden lähtöjoukkoa ei voi jakaa
edellisen taulukon henkilömäärällä. Seuraavat neljä saraketta
jakavat katkenneet suhteet sen mukaan, löytyikö saman tuotteen
säännöllistä toimitusta muun kumppanin kanssa samassa tehtävässä
molemmilta myöhemmiltä jaksoilta. Muu kumppani voi olla vanha rinnakkainen
toimittaja tai vastaanottaja, ei välttämättä vastikään löytynyt.

| Tavara | Lajeja | Säilyi / lähtö | Katkesi | Molemmilla muu | Vain tuottajalla | Vain välittäjällä | Ei kummallakaan |
|---|---:|---:|---:|---:|---:|---:|---:|
| g0–g3 | 30 | 58/461 | 403 | 8 | 125 | 27 | 243 |
| g0–g3 | 100 | 19/407 | 388 | 1 | 129 | 1 | 257 |
| g4–g29 | 30 | 136/5 018 | 4 882 | 61 | 784 | 313 | 3 724 |
| g4–g29 | 100 | 756/4 877 | 4 121 | 92 | 1 722 | 116 | 2 191 |
| g30–g99 | 100 | 1 930/28 723 | 26 793 | 780 | 13 034 | 819 | 12 160 |

**Katkennut suhde ei yleensä tarkoita, etteivätkö samat henkilöt
enää kohtaisi.** Sadalla tuotteella g0–g3:ssa:

- 263/388 pysyi vähintään toisen luettelossa kaikissa 51 tilakuvassa
  ja vaihtoi jotain kummallakin myöhemmällä jaksolla. Vain 33/388
  ei tehnyt keskenään yhtään kauppaa 50 kierrokseen.
- 214/388 (55,2 %; siemenittäin 110/213 ja 104/175) toimitti
  samaa tuotetta edelleen samaan suuntaan molemmilla jaksoilla,
  määrään tai määränpäähän katsomatta. 39/388 täytti pitkän reitin
  ehdon vielä kerran tai useammin kummallakin jaksolla; 59/388
  täytti täyden kolmipäiväisen ehdon lyhyemmällä reitillä: 41 omaan
  kulutukseen ja 38 suoraan kuluttajalle, joista 20 kumpaankin.
  Nämä havainnot eivät erottele jäljelle jäänyttä vanhaa käyttöä
  uuden käyttötarkoituksen synnystä eivätkä muodosta erillisiä osia.
- g4–g29-suhteista 2 325/4 121 toimitti yhä samaa tavaraa ja
  862/4 121 täytti lyhyemmän ehdon. Vain 263/4 121 jäi kokonaan
  ilman keskinäistä vaihtoa. 30 lajin vastaavat luvut:
  g0–g3 193, 47 ja 54 / 403, g4–g29 1 351, 138 ja 889 / 4 882.

#### 3. Miten vakaa tulkinta on?

g0–g3: myös yhden päivän rajalla tehtävässä jatkamisosuus putoaa
(32,2 → 12,3 %) ja jatkavien saman lähteen osuus nousee
(51,1 → 72,1 %). Sama kummallakin siemenellä, myös vanhin tai uusin
erä ensin erikseen kolmen päivän ehdolla. Viidellä päivällä jatkajien
määrä on laajassa taloudessa vain 11 ja lähteen säilymisen osuus
ei muutu samaan suuntaan kummassakin taloudessa. g4–g29:n
saman lähteen osuus jatkajilla kasvaa kummallakin siemenellä
kaikilla viidellä rajauksella. Tehtävässä jatkaneiden osuus
ei ole tässä ryhmässä yhtä vakaa: yhden päivän ehdolla laskee.
Tarkat luvut riippuvat jakson pituudesta, rajan ylittämisestä ja siitä,
että tavara valmistetaan sekä kulutetaan saman jakson sisällä.

Yhteenveto: valmistajan asiakaskunta voi vaihtua ilman, että
tuote katoaa kaupasta. Erityisesti neljän ensimmäisen lajin
vakaa välittäjäjoukko on suppea. Tämä ei vielä kerro, mihin
rahaa voisi käyttää. Toistuva toimitus yhdeltä tuottajalta voi olla
osa hyvin toimivaa jakelua, vaikka maksuvalmiushyöty olisi nolla.
Toisaalta satunnaisinakin päivinä ketjuun lähtevä erä voi olla
vastaanotettu nimenomaan maksuvälineeksi. Tätä ei voi erottaa
päättelemällä motiivi virtaussuunnasta.

#### 4. Jäivätkö saannit vai luovutukset vajaiksi?

Tarkennus edellä olevan henkilötaulukon viimeiseen sarakkeeseen.
Kummankin ehdon on täytyttävä **molemmilla** myöhemmillä jaksoilla.
Alla vain alkutilanteessa säännöllisen lähteen omaavat, jotka eivät
jatkaneet tällä rajauksella. Kolme ensimmäistä syytä ovat toisensa
poissulkevat. Viimeiset sarakkeet erittelevät erikseen satunnaisuutta.

| Tavara | Lajeja | Ei jatka | Vain saanti | Vain luovutus | Molemmat | Molemmat silti vähintään 1 pv/jakso | Ei yhtään päivää |
|---|---:|---:|---:|---:|---:|---:|---:|
| g0–g3 | 30 | 267 | 20 | 10 | 237 | 61 | 67 |
| g0–g3 | 100 | 288 | 8 | 3 | 277 | 33 | 113 |
| g4–g29 | 30 | 3 251 | 84 | 103 | 3 064 | 594 | 1 002 |
| g4–g29 | 100 | 3 161 | 128 | 83 | 2 950 | 491 | 806 |
| g30–g99 | 100 | 19 786 | 287 | 473 | 19 026 | 2 849 | 7 946 |

Sadan tuotteen g0–g3: 277/288 (158/163 ja 119/125) ei täyttänyt
kumpaakaan ehtoa läpi seurannan. Ne saattavat alittua eri aikoina.
57 täytti täyden kolmipäiväisen tehtäväehdon vain jaksolla 501–525,
32 vain 526–550 ja 199 ei kummallakaan. Jos vaaditaan samalta
lähtöjoukolta vain yksi päivä kumpaakin, 156/288 täytti sen ainakin
yhdessä jaksossa ja 33/288 kummassakin. Jälkimmäinen **ei** ole
sama kuin valita myös alkujoukko yhden päivän perusteella.
Vastaava molemminpuolinen alitus myös muilla kirjaustavoilla:
vanhin ensin 559/584, uusin ensin 1 244/1 324.

Rajoitus on olennainen. Molemmat päivät luetaan **samoista eristä**,
joiden tiedetään jatkaneen seuraavalle välittäjälle ja päätyneen
kulutukseen. Niiden yhteinen väheneminen voi tulla jo tunnistuksesta.
Ei yhtään päivää tarkoittaa, ettei kumpaankaan mittariin löytynyt
perustarverajan ylittävää päivää, ei sitä että myynti ja hankinta
olisivat loppuneet. Ei näyttöä, että ongelma alkaisi joko tuottajasta
tai ostajasta. Tätä varten pitäisi mitata kunkin osapuolen
kaikki oman tuotteen toimituspäivät, myös varastoon jääneet,
ennen tietoa lopullisesta käyttötarkoituksesta.

Laskennan tarkistus: aiempi koonti ei sisältänyt erillistä seurannan
toimittajasuhteiden kokonaismäärää. Väärä kenttäviittaus pysäytti
ensimmäisen julkaisun. Seurannan määrä tarkistetaan nyt erikseen
päiväkirjoista ilman reittien yhdistelyfunktiota, lähtöjoukko ja
säilyneet suhteet myös aiemmasta koonnista. Kaikki 1 300 tuote-,
siemen- ja kirjaustapavertailua täsmäsivät. Sama henkilö tai pari
voi kuulua useaan tuotteeseen, eivätkä ne ole riippumattomia otoksia.

#### Ennen vastatestiä: tarvitseeko tilanteen tunnistus loppukäyttötiedon?

Päävertailu on edelleen sama henkilö–tuote, jolla oli ensimmäisen
välittäjän tehtävä ja säännöllinen lähde molemmilla ensimmäisillä
jaksoilla (kolme päivää yhteisesti). Erottele tehtävässä jatkavat
ja päiväehdon menettäneet, kummallakin siemenellä erikseen.
Tee sama jaottelu muillakin aiemmilla päivä- ja kirjausrajoilla.

Tutki **kummankin myöhemmän 25 kierroksen** toteutuneita tapahtumia.
Älä edellytä tuotantoa tai kulutusta samalla jaksolla. Vain varastoon
tulleet nettoerät (kummaltakin osapuolelta, mutta ei heti omaan
kulutukseen mennyttä hankintaa) ja vastapuolille luovutetut nettoerät
riippumatta siitä, menivätkö ne kulutukseen vai uuteen varastoon.
Laske saman päivän pienet erät yhteen. Raportoi erikseen:

- Riittävätkö saanti- ja luovutuspäivät vielä molemmilla jaksoilla,
  jos kummallekin riittää perustarve päivässä? Entä kun myös pienin
  positiivinen määrä kelpaa? Mikä osuus todella jäi ilman yhtäkään
  luovutusta tai varastoon tullutta erää kyseisellä tuotteella?
- Mikä osuus toimitti kummallakin jaksolla varmasti myös muilta
  saatuja eriä? Anna alkuvaraston ja oman tuotannon **kokonaan**
  selittää kaikki toimitukset ensin. Tarkista alaraja myös jokaisen
  kierroksen lopussa siihen mennessä toteutuneen tuotannon perusteella.
  Raportoi sekä aineellinen (ainakin yhden perustarpeen verran) että
  tiukempi, vähintään kymmenyksen osuus toimituksista.
- Päättyykö toiminta vai loppuuko vain havainto pitkällä reitillä?
  Ei syy- tai motiivitulkintaa. Vastapuolet voivat vaihtua, tavara
  voi palata aiemmalle haltijalle, ja sama toimija voi olla myös
  tuottaja. Tässä ei siis osoiteta verkoston pituutta, rahakysyntää
  eikä kerääjien osuutta kansantuotteesta.

Toisto vain 501–550. Tarkista sekä materiaalitase että kaikkien
kauppojen ja kirjattujen havaintojen vastaavuus. Ei muutosta kysyntään
tai kauppasääntöihin.

Lisätarkistus keräilystä kummallakin 25 kierroksen jaksolla:
anna myös jokaisen vastapuolen palauttaa koko mahdollinen määrä
samalle välittömälle kumppanille. Voiko lopun vielä selittää
yhdellä ainoalla sisääntulevalla lähteellä tai yhdellä asiakkaalla?
Laske varovainen alaraja myös näiden hyvitysten jälkeen. Kohdista
lähtövarasto ja oma tuotanto aina testattavan selityksen eduksi,
vaikka se ei olisi ajallisesti mahdollista. Lähde tarkoittaa tässä
suoraa vastapuolta, ei välttämättä alkuperäistä tilaa. Kaksi
toimittajaa saman jakson eri päivinä ei tarkoita kahden lähteen
sekoittumista yhteen toimitukseen. Yhden toimituksen koostumuksesta
on erillinen tutkimus aiemmin.

## Onko keräily tai jakelu välttämätöntä myös ilman erien seurantaa?

V-polku, 10 000 toimijaa ja 100 aktiivista tuttavaa, siemenet 2129 ja
2131. Seurataan vain niitä toimija–tuotepareja, joilla oli 451–475
ja 476–500 sama säännöllinen toimittaja ja jotka välittivät tuotetta
edelleen seuraavalle välittäjälle. Aiemman tutkimuksen pääraja
`joint_3`: kummassakin kirjaustavassa riittävästi samoja päiviä,
vähintään yhden perustarpeen määrä päivässä ainakin kolmena päivänä
kummassakin jaksossa. Tämä on valikoitunut lähtöjoukko, ei prosentti
kaikista tuottajista, välittäjistä, asiakkaista eikä tavaramääristä.

Seurannassa 501–525 ja 526–550 **ei edellytetä** samaa toimittajaa,
samaa ostajaa, seuraavaa välittäjää tai lopullista kulutusta. Lasketaan
molempien vaihtosuuntien todelliset nettotoimitukset. Vastaanottoon
lasketaan oma varastohankinta ja maksuna saatu tavara, ei suoraan
omaan kulutukseen menevää erää. Päiväraja on erillinen kuvaileva mittari.

| Tuotteita | Ryhmä | Lähtöpareja | Säännölliset tulot ja lähdöt | Muille välitys tarpeen | Vähintään 2 lähdettä | Vähintään 2 vastaanottajaa | Molemmat | Molemmat, 10 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | g0–3 | 389 | 281 | 207 | 24 | 161 | 24 | 9 |
| 30 | g4–29 | 4 036 | 2 394 | 1 771 | 906 | 1 377 | 861 | 603 |
| 100 | g0–3 | 311 | 177 | 122 | 0 | 78 | 0 | 0 |
| 100 | g4–29 | 4 151 | 3 244 | 2 153 | 121 | 1 664 | 119 | 48 |
| 100 | g30–99 | 23 430 | 13 266 | 10 890 | 5 759 | 8 992 | 5 463 | 3 736 |

Alarajat, laskettu **kummallekin seurantajaksolle erikseen**:

1. Lahjoita kaikki lähtövarasto ja oma tuotanto, myös omaan käyttöön
   mennyt ja vasta myöhemmin valmistuva määrä, toimitusten hyväksi.
   Vähennä myös jokaisen päivän tasevirheen itseisarvo ja pyöristysvara.
2. Salli jokaisen kumppanin saada koko mahdollinen määrä takaisin:
   vähennä kumppaneittain vastaanotetun ja toimitetun määrän minimi.
   Jos lähdöistä jää yli vähintään yhden perustarpeen verran,
   muualta hankittua on täytynyt toimittaa muulle kumppanille.
3. Vähennä jäljelle jäävästä myös suurin nettotulo yhdeltä toimittajalta.
   Tee toinen, **erillinen** testi vähentäen suurin nettolähtö yhdelle
   asiakkaalle. Useampaa tarvitaan, jos vastaavaan jäämään mahtuu
   yksi perustarve kummallakin jaksolla. Viimeisessä sarakkeessa
   molempien jäämien pitää olla lisäksi vähintään 10 % toimituksista.
   Suurin kumppani saa vaihtua jaksoittain. Kyse on eri välittömistä
   vastapuolista, ei välttämättä eri alkutuottajista.

**Pitkän ketjun katkeaminen ei tarkoita kaupankäynnin loppumista.**
Sadan tuotteen g0–3-ryhmän 311 välittäjästä 288 ei enää täyttänyt
aiempaa pitkän ketjun ehtoa. Näistä 154 hankki ja luovutti edelleen
säännöllisesti, 99 tarvitsi muille välitystä ja 98 täytti nämä
molemmat ehdot. Vain yhdeltä puuttuivat kokonaan sekä varastoon
tulevat että muille menevät toimitukset. Jatkaneista 23:sta kaikki
tarvitsivat välitystä ja 22 useampaa vastaanottajaa.

**Keräily ennen jakelua näkyy eri tavoin eri tuotteissa.** Sadan
tuotteen g30–99-ryhmässä usean toimittajan tarve näkyi 24,6 %:lla
(2 915/11 818 ja 2 844/11 612). Molempia puolia tarvittiin jopa
tiukalla 10 %:n rajalla 15,9 %:lla. Saman g4–29-valikoiman usean
toimittajan osuus oli 30 tuotteen kokeessa 22,4 %, sadan tuotteen
kokeessa 2,9 %. Tämä ero näkyi kummallakin siemenellä. Valikoima
muuttaa myös aikabudjettia, valikoitumista ja suhteellista kysyntää,
joten ero ei eristä yhden tuotteen harvinaisuuden kausaalivaikutusta.

Sadan tuotteen g0–3:ssa molemmat siemenet antoivat nollan usean
toimittajan **välttämättömyydelle**, eivät nollaa käytölle.
Erikseen vanhimmat ensin tulos oli 4/629 ja uusimmat ensin 17/1 654.
Kun yhdenmukaisia päiviä vaadittiin vain yksi, tulos oli 17/1 803,
viidellä päivällä 0/113. Monelle jakelu näkyy selvemmin kuin monelta
keräily. g0–3 on jälkikäteen rajattu ryhmä, ei rahamittarin alin
neljännes. Tulokset eivät vielä todista, että kaksi lähdettä sekoittui
samaan erään tai että vaihtoerä haluttiin rahana.

Neljä 50 kierroksen uusintaa: 119 603 032 päätösriviä, 94 979 374
toteutunutta vaihtoa. Tarkistukset alkuperäisiin tunnuslukuihin,
päätöstunnisteisiin ja tallennettuihin tiloihin. [Koonti](experiment_results/price_supplier_activity.json)
ja [tuotekohtaiset tulokset](experiment_results/price_supplier_activity.csv).
