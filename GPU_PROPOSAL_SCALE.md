# Miljoonan henkilön suunnittelurajat maksuhavainnoinnin kanssa

29.12.2026 · [Mitattu 50k ja 100k](GPU_PROPOSAL_RESULTS.md) ·
[Aiempi muisti- ja nopeustutkimus](GPU_HISTORY_SCALING.md) ·
[Laskuri](scripts/gpu_proposal_scale.py) ·
[Kooste](experiment_results/gpu_proposal_scale_2161.json)

**Mitattu:** 100 000:n torniajo kesti päiväkelloilla 4 h 45 min 41 s
tallennuksineen. Se käytti maksuhavainnoijaa ja 512:n ryhmiä. Kun väestö
oli 50 000:n sijasta 100 000, aika kasvoi 1,936-kertaiseksi, ei esimerkiksi
1,5-kertaiseksi. Ajoja oli yksi kummassakin ryhmässä.
**Ei mitattu:** 1 000 000 × 3 000 tornissa. Nykyisen täyden ajo-ohjelman yläraja
on edelleen 100 000. Tätä arviota ei pidä käyttää käynnistyslupana.

## Kaupankäynti ei ole koko kierros

Suora lineaarinen vertailukohta nyt **47,61 tuntia**. Aiempi 45,69 h
koski eri mittausta ilman uutta maksukirjanpitoa. Aikaeroa ei voi
kirjata sellaisenaan havainnoijan kuluksi.

Seuraava herkkyyslasku siirtää *vain kaupankäynnille* neljä aiemmin
mitattua [yhden päivän aikasuhdetta](GPU_HISTORY_SCALING.md).
Mittaukset tehtiin kannettavalla keinotekoisesti laajennetussa
verkossa, vanhalla yritysrajalla. Aikakellon muut osat oletetaan
lineaarisiksi väestön suhteen. Kyseessä eivät ole luottamusvälit,
ennätysajat tai todellinen miljoonan taloushistoria.

| Kaupankäynnin oletettu osuus 100k:ssa | 1M, sama 512 | 1M, leveys 4 096 |
|---|---:|---:|
| 50 % | 46,5–47,0 h | 37,3–38,4 h |
| 70,1 % (vanha kannettavan osuus) | 46,0–46,8 h | 33,1–34,8 h |
| 85 % | 45,7–46,6 h | 30,0–32,0 h |

Lasku: 100k:n tunnit × (osuus × kaupankäynnin aikakerroin +
(1 − osuus) × 10). Saman leveyden vertailu kertoo, miksi väestön
lisääminen yksin ei riitä. Leveyden vaihto muuttaa myös sitä,
ketkä voivat osua samalle myyjälle. Sen vaikutus elintasoon tai
rahaan on tarkistettava erikseen. Ensimmäiseksi kannattaa mitata
samasta tallenteesta tornin työvaiheosuudet, saman väestön kaksi eri
leveyttä ja niiden muistihuiput. Pelkkä päiväkello ei kerro niitä.

## Neljä erilaista lukurajaa

1. **Vuoron tarkistukset.** Jokaisessa vaiheessa on enintään 10 000
   varsinaista ehdotusta ja erillinen 10 000 vanhentuneen tiedon
   tarkistuksen turvaraja. Aito hylkäys kuluttaa ehdotuksen. Vanhentunut
   tieto ei synnytä kauppaa. Yläraja täydelle jäljelle on siis 20 000
   paikkaa vaihetta ja aloittajaa kohden, ei 20 000 kuittia.
2. **Päivän järjestysnumero.** Pahimmassa tapauksessa tarkistuksia on
   2 × N × 20 000. Tornin rajakorjauksessa käytetty etumerkitön 32-bittinen
   laskuri riittää 100 000:lle, mutta ei yli 107 374 henkilön sallittuun
   enimmäismäärään. Miljoonalle tarvitaan 40 miljardia eli 36 bittiä,
   hyväksytyillekin 20 miljardia eli 35 bittiä, jos numerointi kattaa
   koko päivän. Vaihda täyden jäljen numerointi 64-bittiseksi tai
   käytä järjestyksen säilyttävää vaihe-, ryhmä- ja paikallisnumeroa.
   Varmista myös lukijat, lajittelu ja tarkistukset. Yläraja ei väitä,
   että tavallisena päivänä käsiteltäisiin miljardeja tapahtumia.
3. **Hyväksyttyjen kuittien puskuri.** [Kokeellinen kirjaaja](scripts/gpu_cash_tickets.py)
   varaa yhden ryhmän verran lisätilaa. Kun leveys on 4 096 ja
   peruspuskuri 2^22, raakojen tarkistusten mukainen varaus olisi
   86 114 304 paikkaa, mikä ei mahdu 26-bittiseen osoitteeseen.
   Vain hyväksytyille riittää 45 154 304 paikkaa, koska jokainen
   kauppa käyttää yhden ehdotuksen. Pidä tarkistusjäljen pituus,
   kuittirivin askel ja puskurin lisävara erillään. Tilaa ei saa
   pienentää täydeltä jäljeltä. Aiempi 82,18 GB:n GPU-arvio koski
   tiivistä erilliskoetta, ei tornin täyden jäljen korjausta.
4. **Kymmenen päivän kuittivarasto.** Vuosikokeiden uusissa
   aineistoissa keskiarvo oli 796,9–797,2 kauppaa henkilöä kohti
   kymmenessä päivässä. Tavallisen ikkunoituksen huippu, päivät 11–20,
   oli 1 523,3–1 528,2. Vastaava miljoonan huippu olisi 36,56–36,68 GB
   tiiviinä 24 tavun siirrossa, 48,75–48,90 GB 32 tavun kuiteilla.
   Liukuvista ikkunoista 14–23 antoi 1 606,3 ja 1 599,6.
   Silloin kokeellinen 1 600 × N -katto ylittyisi 50k:n tapauksessa
   ja 100k:ssa varaa jäisi vain 37 849 kuittia. Älä siirrä ikkunan
   alkua huomaamatta jatkettaessa. Tämä on kuormitusarvio, ei kysynnän
   eikä kauppojen sallittu katkaisu. Älä hylkää kuittia tilan puutteen takia.

**Johtopäätös:** 96 GB näytönohjaimessa ei yksin ratkaise ongelmaa.
Tiiviin, vain onnistumiset tallentavan reitin ja tarkistusjäljen täytyy ensin
antaa samoista toteutuneista kaupoista samat määrät ja järjestys.
Todellinen GPU:n vapaa tila, 64 GB:n isäntäkoneen vapaa fyysinen muisti,
sitoumusvara ja tallennuksen huippu on mitattava erikseen. Rajatarkistuksia
ei poistettu eikä [varsinaista laskentaa](GPU_PROPOSAL_LIMIT.md) muutettu.

## Toisto

Käytä [tarkistettua aineistoa](https://github.com/REOLinturi/Emergent_Money_Agents/tree/e7fe00731f68c667dbe8703947e1ffd7dd755596)
vain datana ja anna uusi tulosnimi. Ei GPU-ajoa eikä työpyyntöä.
Työkalun skenaariot eivät laske simulaatiota tai päättele maksutarkoitusta.

~~~powershell
python -m scripts.gpu_proposal_scale --box ../gpu_exchange_box --out output/skaalaus.json
python -m pytest -q tests/test_gpu_proposal_scale.py
~~~
