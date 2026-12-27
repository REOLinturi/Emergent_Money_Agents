# Maksaminen ja välitys GPU-ajossa

[10 000 henkilön tulokset](GPU_MONEY_10K_RESULTS.md) | [Ajokoneiden yhteistyö](GPU_EXCHANGE.md) | [GPU-koneen valmistelu](GPU_TOWER_START.md)

Aiemmat G60-ajot mittasivat etenkin kauppiaan roolia ja kiertoa. G67 tarkasteli
maksamista ja G71 ainevirtoja lyhyissä tallenteista tehdyissä uusinta-ajoissa.
Nyt saman mittauksen saa suoraan koko ajon ajalta ilman uutta taloussääntöä.

## Käyttö

Valmistele ympäristö ja erillinen tutkimuksen Rust-kirjasto ensin käynnistysohjeen
mukaan. Alla uuden asennuksen oletusnimet. Käytä aina uutta ajotunnusta.
Koko käyttöliittymään tai tuotanto-CPU-polkuun ei tarvita muutoksia.

~~~powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Verify
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Check -Population 10000 -Seed 2161 -Target 3000 -SaveEvery 500 -Money
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Run -RunId gpu10_money_routes_2161 -Population 10000 -Seed 2161 -Target 3000 -SaveEvery 500 -Money
~~~

Seuranta erillisessä PowerShellissä:

~~~powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Status -RunId gpu10_money_routes_2161
Get-Content .\runs\gpu10_money_routes_2161\money.jsonl -Tail 1 | ConvertFrom-Json
~~~

Ilman -Money-valitsinta tehdään aiempi G60-ajo, eikä uusia mittareita
synny. Uusi valinta ei muuta agentin tietoja, käyntijärjestyksen sääntöä,
hintoja, säilyvyyttä, tuttavuuksia eikä vaihtoehtojen määrää. Havainnoija lukee
G60:n olemassa olevan kuittinauhan samassa GPU-virrassa vaihdon jälkeen.
Suunnattu tuttavuus ei edellytä vastavuoroisuutta. Rinnakkain samalle
osapuolelle saapuvien palvelujärjestys voi vaihdella myös täysin samalla
koodilla. Älä tulkitse tilastointikustannusta laitteiden nopeuseroksi.

## Määritelmät

**Maksu ei ole kaupalle ulkoapäin määrätty suunta.** A omalla vuorollaan saa X
ja luovuttaa Y:n B:lle. Erotamme kaupan vaiheesta näkyvän käyttötavan
ja laskemme kummankin fyysisen siirron. Mikään kenttä ei ole hyödykkeen
ennalta oletettu raharooli.

| Sarja | Havainto | Oikea nimittäjä |
|---|---|---|
| pay | A:n antama Y, kun A ottaa X:n suoraan kulutukseen | kaikki vastaavat maksukerrat |
| direct | Saman kaupan heti kulutettu X | yhtä monta kuin pay, eri tuotteet |
| active, change | A:n varastoon ottama X ja sen vastike Y | kaikki A:n varastokaupat kumpikin erikseen |
| pay_value | Bruttoveloitus Y × luovuttajan oma myyntiraja päivän alussa | vastaavien maksujen yksityinen arvo, ei yhtenäinen rahahinta |
| both | Molemmat puolet kummassakin vaiheessa | 2 × toteutuneet kaupat |
| pay_edges | Sama maksaja, vastaanottaja ja Y vain kerran samana päivänä | kaikkien tuotteiden erilliset maksuyhteydet |
| pair_good | Sama järjestämätön henkilöparin ja tuotteen yhdistelmä kerran päivässä, molemmat vaiheet ja suunnat | kaikki pari-tuotepäivät |
| pay_people, pay_distinct_peer | Eri maksajat ja eri vastaanottajat erikseen, per tuote ja päivä | väestö, jos kerrotaan tuotteen väestöpeitto |
| pay_both | Maksaja käyttää samaa Y:tä vähintään kahdelle kumppanille ja vähintään kahteen eri ostokseen (eri X) | maksaja-tuotepäivät |
| same_three, other_three | Heti peräkkäiset hyväksytyt varastokaupat Z → Y → X. Kolme eri tuotetta. Sama tai eri kumppani | ilmoita erikseen, kumpaa sarjaa käytät |
| same_two, other_two | Kuten edellä, mutta viimeinen tuote on sama kuin ensimmäinen | havainto, ei todistus arvottomasta silmukasta |
| same_centres, other_centres | Edellisten kolmen tuotteen sarjojen eri aloitteentekijät per Y ja päivä | keskukset, ei ketjujen lukumäärä |
| prior_value | Varhaisempien passiivisten tulojen jälkeenkin avaavasta varastosta tarvittu vähimmäismäärä, arvostettuna kuten pay_value | pay_value. Ei näyttöä siitä, että varastoa kasvatettiin juuri maksamista varten |

Maksajan oma myyntiraja voi poiketa vastapuolen näkemyksestä. Päivän alun
hinta on yhdenmukainen arvostustapa, ei havainto kummankin senhetkisestä
hyödystä. Sarjat *_net ovat fyysisiä nettomääriä; leg_loss on siirrossa
kadonnut määrä, ei pilaantumista. Kaikki käyttäjäluvut ovat päiväkohtaisia.
Niiden summasta ei saa ajanjakson yksilömäärää.

**Eri harvinaisuudet.** rare tarkoittaa alkuperäistä g0–g24-ryhmää.
small on edellisen päivän toteutuneelta kulutukseltaan 25 pienintä nimikettä,
new niistä ne, jotka eivät olleet g0–g24, retained leikkaus. Tasatilanteessa
pienempi indeksi ensin. Ensimmäisen päivän ryhmä on tuntematon. Jaksoluvuissa
sama luokitus lukitaan ennen jaksoa edellisen päivän perusteella, ei
lopputuloksesta. Jatko aloittaa oman uuden havaintoikkunansa.

## Mitä välitysreitti todistaa?

Kymmenen päivän aikana jokaiselle henkilölle ja tuotteelle annetaan
mahdollisimman paljon selitysvaraa: alkuvarasto, oma tuotanto, pieni
laskentavara ja palautukset samalle henkilölle tai samaa vastahyödykettä
vastaan. Palautukset hyvitetään jopa silloin, kun ajoitus ei sallisi sitä,
ja samat paluut voidaan hyvittää kahdesti. Siksi kyseessä on konservatiivinen
alaraja, ei tavaraerien täsmäseuranta.

- issued = kaikki kyseisen henkilön kyseisen tuotteen bruttoluovutukset.
- outside = se osa, johon oma alkuvarasto ja oma tuotanto eivät riitä.
- different_goods = jäljelle jäävä vähimmäisvirta eri osapuolelle ja eri vastikkeeseen.
- medium = mitä omalla vuorolla vastikkeena antamiseen jää vielä
  selittämättä, kun myös kaikki itse varastoon valitut hankinnat hyvitetään.
  Vastaava määrä on pitänyt saada jonkun toisen kaupan vastikkeena.
- distribution = käänteinen rooli: itse valittua tavaraa on täytynyt
  toimittaa toiselle tämän omalla vuorolla. Tämä erottaa osan tavallisesta
  jakelusta, mutta ei luokittele kaikkea jäljelle jäävää vaihtoa rahaksi.
- *_net vähentää vielä vastaavan puolen kaiken siirtokitkan, vähintään nollaan.
  Sekä medium että distribution ovat alarajoja. Niiden suhde ei mittaa
  maksamisen ja jakelun todellista kokonaissuhdetta.

Päätunnusluku kattavuudelle on summa(medium × avauksen aikahinta) /
summa(issued × sama aikahinta). Harvinaisten osuus tunnistetusta
maksureitistä käyttää **eri nimittäjää**, kaikkien tuotteiden medium-arvoa.
Vastaavat *_private-sarjat painottavat agenttikohtaisella jakson avauksen
myyntirajalla. NPZ-tiedostojen perussarjat ovat fyysisiä määriä; jakso-JSON
käyttää edellä mainittua yhteistä aikahintaa reittisarjoissa. Jaksojen yli
summataan ensin osoittajat ja nimittäjät, ei prosentteja. Yksiköitä,
kauppakertoja ja hintoja ei yhdistetä yhdeksi indeksiksi.

## Tarkistettavuus ja rajat

- money.jsonl: yksi päivän yhteenveto ryhmineen. Nimittäjän puuttuessa null.
- money/NNNNNNN.npz: kymmenen päivän 100 tuotteen sarjat ja jakson
  virtalaskenta. Tiedostonimi on jakson viimeinen päivä. Ei yksilömatriiseja.
- money_windows.jsonl: aloitus- ja päättymispäivä, ennalta luokitellut tuotteet,
  sarjojen summat, osuudet, kärjet, täyttöaste ja NPZ-tiedoston tarkiste.
- progress.json: viimeksi valmistunut päivä sekä viimeinen suljettu
  havaintojakso. result.json: valmiin tai hallitusti pysäytetyn ajon yhteenveto,
  molempien JSONL-tiedostojen tarkisteet ja ajon alkuperä. Keskeytyneellä
  jaksolla ei saa korvata puuttuvia päiviä. Uusinta eri tunnuksella.
- [Kuittitarkistus](scripts/parallel_lab/money_check.py) laskee erillisellä
  CPU-toteutuksella 40 päivä- ja 14 reittisarjaa. Tarkistaa myös tunnettujen
  tapahtumaketjujen suunnat, lähetyksen ilman vastavuoroisuutta, jatkamisen
  kesken ikkunan ja kaikki 71 tilataulukkoa sarjallisessa kontrollissa.
- [Havainnoija](scripts/parallel_lab/money_flow.py) tarkistaa jakso- ja
  päivätaseet, vaihdon molemmat puolet, TCE:n ja vanhan kiertoindeksin.
  Hylätty selvitys, täysi tilikirja tai virheellinen tase keskeyttää työn;
  tapahtumia ei pudoteta eikä vajaan päivän tietoja julkaista tuloksina.
- 10 000 henkilöllä mittarin varaus on noin 4,02 GB erikseen G60:n päälle.
  100 000:lla havaintokirjan tilantarve on noin 28,16 GB, ei mitattu
  suorituskykylupaus. Tarkista aina Check -Money. Älä siirrä suuren koneen
  asetuksia sellaisenaan kannettavalle.

## Tulosten lukeminen

Maksukirja ei ole agenttien käytettävissä. Päivän ja jakson lyhyet tiedot
näkee progress.json-tiedostosta. Kun ajo on päättynyt, luo interaktiivinen
HTML ja komponenttikooste luotetusta koodikopiosta. Tiedostot ovat paikallisia,
ja vastaanotetulle aineistolle on [oma ohje](GPU_EXCHANGE.md).

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$dir = 'runs/gpu10_money_routes_2161'
& $py -m scripts.gpu_money_report --run $dir --out tmp/talous.json --html tmp/talous.html
& $py -m scripts.gpu_money_audit --run $dir --out tmp/tase.json
~~~

Raportti käyttää vain vakiokirjastoa. Jälkimmäinen täydentävä tarkistus vaatii
NumPyn, paikallisen raakadatan ja tilatallenteet. Se lukee tiedostoja, ei lataa
CPU- tai GPU-simulaattoria. Vapaaehtoinen --matched lisää alkuperäisessä
tutkimustyöpuussa vertailun G67- ja G71-haaroihin. Se tarvitsee myös tiedostot
population_states_20k.json, parallel_g67payments.json ja parallel_g71alllegs.json
experiment_results-kansiosta. Näitä ei tarvita vastauksen vastaanottamiseen.

Kansantalouden perusvertailussa numerot ovat samojen kierrosten keskiarvoja.
Ensimmäiset sata kierrosta esitetään tarvittaessa erikseen. Lasku tarkoittaa
täysien kymmenen kierroksen jaksojen mediaanielintasojen keskiarvon pudotusta
vähintään 20 % juoksevasta huipusta, palautuminen vähintään 25 % nousua paikallisesta
pohjasta. Palautuminen ei siis vaadi paluuta vanhaan huippuun. Jaksot eivät
ole riippumattomia otoksia. Tarkistus vertailee lisäksi siirrettyjä jaksorajoja.

**Mittausraja:** vanhan G60:n elintasoluvussa efektiivisen lisäkorin laskenta
alkaa jo tason 1 yläpuolella. Kun tavoitetaso on alle 1,05, päiväkohtainen
kulutuspäätös perustuu kuitenkin vain peruskoriin. Yhteismitallisuuden vuoksi
raportin makrovertailu säilyttää vanhan määritelmän kummallekin väestölle.
Uusi kulutuksen tuotejakauma käyttää kirjattua kulutusta eli päivän todellista
tavoitetta vähennettynä täyttymättömillä tarpeilla. Kun suorassa ostossa
puuttumaan jää alle 0,5 yksikköä, alkuperäinen ostosääntö kuittaa jäännöksen
nollaksi (inventory.cu). Puskurivähennys on 1/3 yksikköä. Lisäksi mm.
pilaantumisen raportointi käyttää osittain 32-bittisiä lukuja. Kirjattu
kulutus ei siksi ole sama asia kuin mitattu tavaraerä. Paikallinen tarkistus
laskee myös tuotekohtaisen taseen: tuotanto − vaihtohävikki − pilaantuminen
− varastomuutos. Se ilmoittaa poikkeamat jokaisen peräkkäisen päivän
tuoteryhmässä (ensimmäistä päivää edeltävää varastoa ei päätellä) sekä
erikseen jakson alussa käytetyssä luokituksessa. Luokitusta ei muuteta
jälkikäteen. Vanhassa otsikkoluvussa myös joustavat kysyntäpainot ovat
päivän lopusta, toteutuneessa kulutuksessa päivän alusta. Siksi tarkistin
laskee jokaisesta tilatallenteesta uudestaan sekä joustavan korin että
niukimman tuotteen rajoittaman kiinteän korin. Vain ryhmäluvut tallennetaan.

**Ennakoivuustarkistus** vertaa edellisen jakson maksukärkien ja viimeisen
kierroksen vanhan kiertoindeksin viittä kärkituotetta seuraavan jakson toteumaan.
Sama viiden tuotteen määrä ja sama seuraava jakso, ei jälkikäteistä valintaa.
Alle viisi positiivista havaintoa sisältävät jaksot jätetään tästä laskusta pois.
Ryhmitelty aineisto ei osoita kenenkään odotuksia tai syy-seuraussuhdetta.
