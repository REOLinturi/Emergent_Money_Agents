# Milloin varasto todella auttoi maksamaan?

**Tulos:** Harvinaisesta lisävarastosta tuli kummassakin ajossa selvästi
useammin ratkaiseva maksutapa talouden kehittyessä. Sen sijaan näyttö
erityisestä kriisihyödystä on ristiriitainen. Maksamiseen soveltuva tuote,
ennakolta maksamista varten ostettu erä ja yleisesti hyväksytty raha
ovat kolme eri asiaa. Tämä vertailu tukee ensimmäistä.

## Mitä verrattiin?

Samat 3000/30/100-ajot (2039, 2053) kuin [päätöstutkimuksessa](INVENTORY_PAYMENT_CHOICES.md).
Koko 100 kumppanin lista, 30 tuotetta, tarkat varastot ja TCE, varasto-oston
hintaraja, alkuperäinen peräkkäinen Rust-kori ja uusi suunnitelma kaupan
jälkeen. Harvinainen = alkuperäisen **kulutustarpeen** alin neljännes
pyöristettynä ylöspäin (g0–g7), ei määritelmän mukaan vaikea valmistaa,
kallis tai hyvin säilyvä tuote. Luokitus on vain tutkijan.

Kahdeksan ikkunaa kummastakin ajosta, yhteensä 150 mitattua kierrosta,
450 000 agenttivuoroa ja 930 383 vuorossa olevan agentin toteuttamaa
ostoa suoraan kulutukseen. Kaikkia hyväksyttyjä vaihtoja oli 11 483 713.
Varastoa vastaan maksetut varasto-ostot eivät kuulu 930 383:een.
Tutkimme onnistuneita hankintoja, emme mahdollisuuksia, joita ei
alun alkaenkaan ollut varaa käyttää. Kierrokset eivät ole riippumattomia
toistoja. Ikkunat valittiin jo tunnetuista elintaso- ja tuotantosarjoista.

Kunkin kaupan edellä tarkistettiin, saako ostaja samaa tavaraa juuri
silloin, jos vain hänen käytettävissään olevaa maksusaldoaan vähennetään.
Kaikki senhetkiset kumppanit ja maksutuotteet tarkistetaan, ei vain
lopullisia ehdokkaita. Tarkistus käyttää samat yksityiset rajat, kitkat,
saatavuuden, kumppanin vastaanottokyvyn, vähimmäismäärän, istunnon estot
ja kaupantekolaskurin kuin varsinainen kauppa. Vaihtoehto ei muuta
varastoja, tuttavuuksia, muistia eikä seuraavaa päätöstä.

- **Lisävarasto (lot):** vähennä käytetystä tuotteesta viiden edeltävän
  kierroksen aikana oma-aloitteisesti varastoon ostettu, yhden oman
  kulutuskorin ylittänyt ja vielä poistettavissa oleva osuus. Ensimmäinen
  varjotili alkaa nollasta viisi kierrosta ennen mittausta. Sama pituus
  säilytetään kuudella kiertävällä tilillä. Kulutusostot tapahtuvat ennen
  kyseisen vuoron varasto-ostoja.
- **Koko maksutuote (good):** sulje kyseinen tuote maksamisesta kokonaan.
  Mukana on tällöin myös oman tuotannon, aiempien saldojen ja muiden
  aloitteesta saatujen tavaroiden vaikutus. Tämä ei ole lisäoston hyöty.
- **Kaikki lisävarastot (all):** vähennä samalla tavoin kaikkien
  maksutuotteiden viimeaikainen lisävarasto. Ei poista maksuhistoriaa.

Lisävarastotili kasvaa nettosaannilla, enintään oman tarpeen ylittävään
saldoon. Kummankin osapuolen luovutus rajaa tilin jäljellä olevaan
ylijäämään, kulutus ja pilaantuminen jäljellä olevaan fyysiseen saldoon.
Oma tuotanto ja passiiviset saannot eivät kasvata tiliä. Näin aiempia
toteutuneita veloituksia ei peruta eikä samaa poistettavaa määrää kasvateta
takaisin tuotannolla. Kyse on **fyysisestä liikkumavarasta**, ei tietystä
FIFO-erästä tai osoituksesta, että kaikki aikaisemmat päätökset olisi tehty
samoin pienemmällä varastolla. Alkuperäisestä ostosta annettua vastiketta
ei palauteta. Yhden havainnon vaihtoehtoa ei siirretä seuraavaan.

## Kypsyyden yhteys

**Ei maksua** tarkoittaa, ettei lisävaraston poiston jälkeen yksikään
vaihtoehto tuottanut edes vähimmäiserää tarvittua tavaraa. Nimittäjä on
kaikki kyseisen ryhmän maksukerrat kulutukseen. **Hallussa** tarkoittaa
niiden agentti–tuote–kierrosten osuutta, joilla tuli vähintään yksi
tällainen tilanne, kun lisävarastoa oli maksettavaksi heti oman varaston
kulutuksen jälkeen. Usea maksu samalla tuotteella lasketaan tässä kerran.
H = harvinainen, M = muu. Osuudet on laskettu havaintomääristä, ei
siemenprosenttien keskiarvoina.

| Kierrokset | Elintaso | H kaikista maksuista | Ei maksua H / M | Hallussa H / M |
|---|---:|---:|---:|---:|
| 46–55 | 4,57 | 13,34 % | 3,38 / 1,71 % | 0,32 / 0,42 % |
| 111–120 | 10,92 | 19,73 % | 11,18 / 3,89 % | 0,86 / 0,52 % |
| 136–145 | 9,80 | 22,29 % | 12,53 / 3,73 % | 1,01 / 0,51 % |
| 306–315 | 13,93 | 25,14 % | 11,71 / 3,72 % | 1,03 / 0,48 % |
| 331–340 | 13,33 | 21,75 % | 11,35 / 3,39 % | 0,77 / 0,42 % |
| 391–400 | 16,26 | 25,24 % | 12,34 / 3,62 % | 1,00 / 0,41 % |
| 416–425 | 15,22 | 24,63 % | 13,30 / 3,67 % | 0,94 / 0,41 % |
| 496–500 | 17,09 | 24,18 % | 13,05 / 4,00 % | 0,95 / 0,45 % |

Alun 1 084 / 32 026 muuttui lopun 1 507 / 11 552:ksi. Siemenittäin
3,09 → 12,11 % ja 3,71 → 13,81 %. Jokaisen g0–g7-tuotteen molemmat
tunnusluvut kasvoivat alusta loppuun kummassakin ajossa. Harvinaisten
kierroskohtainen osuus ilman korvaavaa maksua vaihteli alussa 2,66–4,44 %
ja lopussa 10,91–14,60 %. Kasvu ei ollut jatkuvaa: suuri osa erosta näkyi
jo sadan kierroksen jälkeen.

Harvinaisten maksujen lukumäärä per agentti ja kierros itse asiassa
**laski** 0,534 → 0,385. Muiden maksujen määrä laski enemmän, 3,466 →
1,207. Harvinaisen lisävaraston varassa olleita maksuja oli kuitenkin
1,81 → 5,02 sataa agenttivuoroa kohti. Osuuden kasvu ei siis ole vain
nimittäjäilmiö. Lopussa 1 160 / 122 475 harvinaisen lisävaraston
hallussapitokerrasta oli tällaisia, muilla 1 192 / 265 639.

### Osittaiset vaihtoehdot ja hinta

Lopun 11 552 harvinaisella maksetusta hankinnasta:

- 7 485 olisi onnistunut samoin samalla kumppanilla ja maksutuotteella.
- 2 057:ssa alkuperäinen vaihto olisi pienentynyt, mutta yksi muu vaihtoehto
  riitti koko ostoon. Näistä 1 893:ssa (92,0 %) halvinkin täysimääräinen
  vaihtoehto oli kalliimpi ja 144:ssä halvempi, loput käytännössä tasan.
  Alussa kalliimpia oli 57,4 %. Tämä on ostajan omalla myyntirajalla
  arvostettu bruttoveloitus per saatu nettoyksikkö, ei markkinahinta.
  Verrataan yksikkökustannusta, vaikka toinen tarjous olisi suurempi.
- 503:ssa jokin osa olisi saatu, muttei koko ostosta yhdellä kaupalla.
  28:ssa löytyi riittävä yhdistelmä eri maksutuotteita ja eri toimittajia,
  404:ssä edes tarjousten optimistinen summa ei riittänyt. 71 jäi avoimeksi.
  Yhdistelmätesti käyttää suurinta kapasiteettia ensin ja huomioi laskevan
  tarpeen sekä pyöristysvaran. Se ei optimoi koko ostoskoria. Summatesti
  voi laskea saman varaston useasti eikä takaa toteutusta.
- 1 507:ssä ei jäänyt osittaistakaan maksutapaa. Jos poistetaan koko
  käytetty maksutuote, luku on 5 418 (46,9 %). Jos poistetaan kaikkien
  tuotteiden tuoreet lisävarastot mutta jätetään vanhat saldot, se on
  2 074 (18,0 %). Eri poistot eivät ole yhteenlaskettavia.

### Työaika, varaston arvo ja elintaso

Kun mitään vaihtoa ei enää ole, oma valmistusaika on ostettu nettomäärä
jaettuna kyseisen agentin kyseisen tuotteen senhetkisellä tehokkuudella.
Verrataan tätä myös oman välttämättömän tuotannon jälkeen jäävään
aikaan. Malli voi joutua luopumaan myyntituotannosta, vaikka kulutustaso
säilyisi. Tämä on valmistusajan vastine, **ei nettosäästö**: maksuvaraston
hankintakustannusta, säilyttämistä, muita vaihtoehtoisia käyttötapoja tai
tulevien kauppojen vaikutuksia ei vähennetä.

| Ryhmä | Aika / hallussapito alku → loppu | Aika / 10 000 varastoarvoa | Osuus korvaamattomien ostojen omasta valmistusajasta |
|---|---:|---:|---:|
| g0–g7 | 0,29 → 3,46 | 4,86 → 3,32 | 11,57 → 53,54 % |
| g8–g29 | 0,92 → 1,38 | 1,61 → 1,35 | 88,43 → 46,46 % |
| g0 yksin | 0,027 → 0,876 | 11,57 → 23,28 | 0,12 → 1,64 % |
| g4 yksin | 0,24 → 6,50 | 7,41 → 4,55 | 2,08 → 12,53 % |

Nimittäjä toisessa sarakkeessa on hallussapitokertojen määrä, kolmannessa
käytettävissä olevan tuoreen lisävaraston määrä kertaa haltijan oma
myyntiraja, summattuna samoilta kerroilta. Yksityiset rajat eivät ole
yhteismitallisia markkina-arvoja. Keskimääräinen harvinainen lisävarasto
kasvoi tällä mittarilla noin 602:sta 10 433:een. Hyöty hallussapitoa
kohti kasvoi, mutta ei samassa suhteessa kuin varaston arvo. G0:n
suhdeluku sen sijaan kasvoi molemmilla siemenillä. G0 oli lopussa
korvaamaton 17,4 %:ssa omista maksukerroistaan. Sen avulla maksettujen
korvaamattomien ostosten oma valmistus olisi vaatinut keskimäärin 56
aikayksikköä, g4:n tapauksessa 422. Suuri suhteellinen käyttökelpoisuus
ei tarkoita suuren ostovoiman keskittymistä g0:aan.

Lopun 53,54 % koskee **vain korvaamattomien ostojen valmistusaikaa**.
Siemenittäin osuus oli 48,85 ja 57,41 %. Kaikkien kulutusostojen
valmistusaikavastineesta harvinaisen lisävaraston yksin mahdollistamat
ostot olivat 2,42 %, koko aikabudjetista noin 0,15 % (14,12 / 9 455
per agentti ja kierros). Ei siis 53,54 % kaikesta rahasta tai elintasosta.

Lopun 1 507 tapauksessa oma vapaa aika olisi yksittäin riittänyt
1 213:ssa. 294:ssä ei, mutta 286:ssa aika oli jo ennen lisätehtävää
riittämätön ja vain **kahdeksassa** yhden oston menetys yksin käänsi
laskelman riittävästä riittämättömäksi. Nämä eivät ole kahdeksan
toteutunutta elintason laskua. Laskelma pitää muut hankinnat kiinteinä
ja käyttää samaa vapaata aikaa eri vertailuissa. Se ei huomioi kasautuvia
puutteita tai ehdollista siirtymistä seuraavalle elintasoportaalle.

## Laskusuhdanteet

Vertailu koskee sisäsyntyisiä laskuja eikä satunnaistettuja häiriöitä.
Saman ikäisen toisen ajon käyttö vertailuna auttaa havaitsemaan samaan
aikaan tapahtuvan kypsymisen, ei takaa yhteistä trendiä.

| Siemen, jaksot | Elintaso | Ei maksua H | Verrokki H | Muutosten ero | Aika / H-hallussapito, laskuajo |
|---|---:|---:|---:|---:|---:|
| 2039, 111–120 → 136–145 | 11,08 → 9,06 | 10,72 → 13,92 % | 11,64 → 11,37 % | +3,46 %-yks. | 1,43 → 1,89 |
| 2039, 306–315 → 331–340 | 13,95 → 12,17 | 11,91 → 10,85 % | 11,50 → 11,92 % | −1,47 %-yks. | 2,64 → 1,87 |
| 2053, 391–400 → 416–425 | 17,48 → 14,91 | 12,00 → 13,19 % | 12,72 → 13,41 % | +0,51 %-yks. | 3,16 → 2,96 |

Ensimmäisessä laskussa korvaamattomuus **maksua kohti** kasvoi selvästi.
Kuitenkin aikavastine kasvoi tuolloin verrokissa vielä enemmän,
1,47 → 2,49 per hallussapito. Hallussapidon tapahtumataajuus muuttui
laskuajoissa 0,85 → 0,99 %, 1,07 → 0,79 % ja 1,04 → 0,98 %.
Myöhäisessä laskussa harvinaisten osuus korvaamattomien maksujen
aikavastineesta kasvoi 50,6 → 56,3 %, mutta niiden absoluuttinen
aikavastine laski 382 013 → 377 305. Muut laskivat enemmän.
Näistä ei voi päätellä yleistä pakoa harvinaiseen rahaan kriisissä.

## Entä juuri maksukokemuksen vuoksi valittu erä?

Erillinen [eräkohtainen seuranta](experiment_results/payment_lots.json)
toisti aiemman otoksen: kierrokset 25–44, yksi kymmenesosa toimijoista
vuorotellen, oma tarve katettu, maksukokemuksen poistolla olisi menetetty
ehdotus mutta toinen säilynyt, ei samaa maksua samana päivänä.
Ostetun erän poistettavaa osuutta seurattiin erikseen kolme seuraavaa
kierrosta. Samalle agentille samana päivänä hankittuja saman tuotteen
eri eriä ei yhdistetty. Vain eri kumppanille eri tuotteen kulutusostoon
käytetty maksu hyväksyttiin. Luvut ovat alkuperäisiä ostoksia, eivät
myöhempiä maksukertoja.

| Tuote | Hankintoja | Sama tuote maksuksi | Juuri erä vaikutti alkuperäisen maksun määrään | Ei täyttä korvaajaa | Ei lainkaan maksua |
|---|---:|---:|---:|---:|---:|
| Harvinainen | 96 | 29 | 2 | 1 | 0 |
| Muu | 218 | 53 | 3 | 0 | 0 |

Kaikissa viidessä määrään vaikuttaneessa tapauksessa löytyi ainakin
yksi myöhempi maksu, jossa koko kyseinen erä oli yhä fyysisesti
poistettavissa. Siemenellä 2053 agentti 1149 osti kierroksella 40
93,08 g4:ää. Kierroksella 42 hän sai 84,57 g23:a. Ilman erää olisi
saanut enintään 23,49; muita kelpaavia tarjouksia ei ollut. Koko erän
g23 valmistusaika oli 18,88 ja vapaata aikaa 8 315, joten puuttuvan osan
olisi ehtinyt tehdä. Havainnolla on paikallinen maksuhyöty, mutta se ei
osoita maksuvalmiusmotiivia eikä pelastettua elintasoa. Varhaista
314 erän otosta ei voi yleistää kypsään talouteen.

## Toisto ja rajaukset

[Kierros- ja tuotetason tulokset](experiment_results/payment_access.json),
[207 testiä](experiment_results/payment_access_tests.xml),
[tutkimusversio](native/legacy_search/src/payment_access.rs).
Tuotantoasennus ja käyttäytymissäännöt ennallaan. Lataa ensin
[alkuperäiset aineistot](INVENTORY_PAYMENT_CHOICES.md#jatko-ja-toisto).
Uudet välitilat tehtiin alkuperäisellä inventory-bid-kirjastolla. Jokaisen
uudelleen ajetun kierroksen mittarit verrattiin alkuperäiseen lokiin.
Molemmat pitkittäisotokset tarkistivat jokaiselle tutkitulle maksulle
alkuperäisen tarjoajan, määrän ja vaihtosuhteen löytymisen vaihtoehtohausta.
Kierroksilla 46–50 tarkistettiin lisäksi kulutuskaupat, loppuvarastot
ja TCE aikaisemmasta kaupankäyntiaineistosta. Pienkokeessa verrattiin
kaikkia tilataulukoita sekä kulutuskauppoja 18 kierroksella.

Käytä projektin virtuaaliympäristöä, kahdeksaa Rayon-työntekijää ja
[eristettyä koontia](TRADE_MEMORY_COMPARISON.md#toisto). Älä korvaa
asennettua kirjastoa. Alla uudet tulosnimet; valitse tyhjät hakemistot
toistoon. Pitkät skriptit asettavat Idle-prioriteetin ja AwakeGuardin.

```powershell
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON=$py
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
$pairs='runs/inventory_pairs_3000_30_100_2039_2053'
$trace='runs/inventory_circulation_20_50_2039_2053'
$states='runs/payment_access_repeat'
$env:PYTHONPATH='tmp/inventory_bid_native;src'
& $py scripts/payment_access_states.py $pairs $states
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/access_repeat_wheel -i $py
& $py -m zipfile -e tmp/access_repeat_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/access_repeat_native
$env:PYTHONPATH='tmp/access_repeat_native;src'
& $py scripts/payment_access.py $pairs $states $trace tmp/access_repeat.json
& $py scripts/payment_lots.py $pairs $trace runs/inventory_payment_20_50 tmp/lots_repeat.json
& $py scripts/report_payment_access.py tmp/access_repeat.json --out tmp/access_summary.json
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q -o 'pythonpath=tmp/access_repeat_native src' tests/test_payment_access.py tests/test_inventory_circulation.py tests/test_inventory_choices.py tests/test_inventory_diversity.py tests/test_inventory_pairs.py tests/test_stock_reversals.py tests/test_basket_stock.py tests/test_basket_production.py tests/test_basket_realism_audit.py tests/test_legacy_cycle_native.py tests/test_long_run.py tests/test_analytics.py tests/test_basket_acceleration.py
```

Aineistossa avaimen loppu on lähtötila ennen viittä valmistelukierrosta.
Esimerkiksi 2039_385 mittaa 391–400. Kentät ovat summia: n = maksut,
impaired = alkuperäinen maksu ei riitä ennalleen, recent_exposed =
hallussapitokerrat, recent_value = käytettävissä olevan lisävaraston
arvosumma. Etuliitteille lot/good/all: none = ei maksua, incomplete =
ei täyttä kertakauppaa, mixed = erilliset osat riittävät, sum_short =
edes summa ei riitä, time = ilman maksua jäävien ostojen valmistusaika,
pairs = niiden agentti–tuote–kierrokset, new_short = aiemmin riittävä
aika ei riitä. Affected on agenttien lukumäärä kierroksittain, ei
yhteenlaskettava uniikkien henkilöiden määrä. Esimerkeiksi on poimittu
suuria tapauksia, ei satunnaisotosta.

**Jatkotutkimus ilman sääntömuutoksia:** [kypsän vaiheen erävertailu](MATURE_PAYMENT_LEARNING.md)
yhdisti maksukokemuksen ja toteutuneen hyödyn kierroksilla 380–450.
Siinä tutkittiin myös saman agentin vaihtoehtoja sekä vakioitiin erän
arvo, varastokate ja aikaisempi menekki. Seuraa jatkossa koko varastoa ja
kolmannen osapuolen kautta tehtyjä varastohankintoja. Erota etukäteen heikentynyt saatavuus
yleisestä tuotannon laskusta. Useammat siemenet tarvitaan ennen
kriisivaikutuksen yleistämistä.
