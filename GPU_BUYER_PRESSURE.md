# Kilpailevatko ostajat samoista myyjistä? | 28.12.2026

[Nopeuskokeet](GPU_HISTORY_SCALING.md) | [Ostojen ajoitus](GPU_BASKET_TIMING.md) |
[Suunnattu verkko](GPU_GROUP_HEADROOM.md) | [Yhden ostajan pitkä vuoro](GPU_SETTLEMENT_DIAGNOSIS.md)

**Kyllä, enemmän kuin tuttavaverkko yksin ennustaa.** Ostajat valikoivat
samoja vastapuolia erityisesti hakiessaan tuotteita suoraan kulutukseen.
Silti miljoonan kuormituskokeessa ryhmä 4 096 sopi keskenään paremmin
yhteen kuin sadantuhannen ryhmä 512. Kilpailua syntyy ennen kaikkea
muuttuvista saldoista, ei saman GPU-lukon yhtäaikaisesta odottamisesta.

Tämä on saman päivän **mittaus**, ei talouden uusi päätössääntö eikä
pitkäajo. Ostaja tarkoittaa aloitteentekijää ja myyjä vastapuolta.
Molemmat luovuttavat ja saavat hyödykkeitä; tässä ei päätellä rahan suuntaa.

## Määritelmä

Käsitellään yksi aloittajaryhmä ja yksi vaihe kerrallaan. Vaiheet ovat
suorat kulutusostot ja ostot varastoon. Ryhmäraja ei ole fyysisesti yhtä
aikaa ajavien lohkojen määrä. Saman vaiheen aloittajilla on samasta
avaushetkestä muodostetut tarjoukset, mutta kunkin vaihdon hetkellä
varastot tarkistetaan ja kauppa sitoo heti.

- **Yhteinen osoite:** ainakin kahden aloittajan omissa listoissa on
  sama vastapuoli. Vastavuoroisuutta ei edellytetä.
- **Yhteinen yritys:** ainakin kaksi aloittajaa yritti kauppaa saman
  vastapuolen kanssa. Yksi aloittaja saa yrittää useasti.
- **Jaettu myyjä:** vähintään kaksi aloittajaa toteutti kauppoja saman
  vastapuolen kanssa. Kauppojen osuudessa kaikki nämä kaupat lasketaan.
  Asiakassuhteiden määrässä huomioidaan kukin ostaja kerran per myyjä.
- **Vanhentuminen:** yrityksen hetkellä myyjä ei enää voinut luovuttaa
  tai vastaanottaa tarjottua tuotetta. Tämä ei ole lopullinen hylkäys.
- **Lukon odotus:** yrityksessä ensimmäinen vastapuolen lukitus epäonnistui.
  Tämä on tapahtumalaskuri, ei odotusaika. Odotus ja vanhentuminen voivat
  osua samaan yritykseen. Lukon saa usein heti, vaikka vastapuolen saldo
  on jo muuttunut ryhmän alkuhetkestä.

## Toteutunut paine

Vaihteluvälit neljän lähtötilan välillä, yksi laskenta per yhdistelmä.
Kolmas sarake koskee luetteloiden *paikkoja*, kaksi seuraavaa toteutuneita
*kauppoja*. Kaksi viimeistä saraketta koskevat varastovaihetta, mutta
niiden nimittäjät ovat eri: onnistumiset ja kaikki yritykset.

| Väestö | Ryhmäraja | Yhteinen osoite % | Kulutuskauppoja jaetulla myyjällä % | Varastokauppoja jaetulla myyjällä % | Vanhentumisia / 100 kauppaa | Lukon odotuksia / 100 yritystä |
|---:|---:|---:|---:|---:|---:|---:|
| 100 000 | 512 | 40,0–40,3 | 3,4–6,4 | 23,5–25,6 | 1,23–2,19 | 0,160–0,215 |
| 100 000 | 4 096 | 94,7–95,0 | 21,1–32,2 | 78,0–81,1 | 8,43–14,68 | 0,149–0,201 |
| 1 000 000 | 512 | 5,1–5,2 | 0,36–0,70 | 2,8–3,1 | 0,13–0,22 | 0,016–0,021 |
| 1 000 000 | 4 096 | 33,7–34,1 | 2,8–5,1 | 19,5–21,1 | 1,00–1,73 | 0,015–0,020 |

Esimerkiksi päivän 3 000 jälkeisessä 1M/4 096-varastovaiheessa oli
97 121 338 yritystä, 77 720 585 kauppaa, 1 176 737 vanhentumista ja
19 313 yritystä, joissa lukkoa piti yrittää useasti. Yhdelle myyjälle
kertyi enimmillään 1 020 kauppaa päivän aikana, mutta enintään yhdeksän
eri ostajaa yhden varastovaiheen saman ryhmän sisältä. Nämä maksimit
eivät välttämättä kuulu samalle myyjälle. Tämä ei osoita lukituksen
aikakustannusta tai sitä, että sen voisi poistaa.

## Mitä verkon rakenne selittää?

Merkitään toteutuneiden eri asiakkaiden määrää myyjällä j luvulla dⱼ.
Lasketaan asiakaspareja: summa dⱼ(dⱼ−1)/2 yli myyjien ja ryhmien.
Sama ostajapari lasketaan uudelleen, jos se käy kauppaa myös toisen
yhteisen myyjän kanssa. Yhden ostajan lukuisat käynnit samalla myyjällä
eivät kasvata tätä lukua.

Vertailussa ostaja i valitsisi omalta k=100 tuttavan listaltaan
yhtä monta eri myyjää mᵢ kuin se todellisuudessa valitsi, mutta satunnaisesti
ilman palautusta. Ostajien valinnat olisivat toisistaan riippumattomia.
Jokaisen yhteisen osoitteen kohdalla ostajien i ja h osuus odotusarvosta
on mᵢmₕ/k². Laskenta käyttää tarkkaa summaa, ei satunnaisotosta.
Tämä jälkikäteen laskettu vertailu **ei** tarkoita, että kaikki tutut
olisivat myyneet sopivaa tavaraa tai suostuneet samaan maksuun.

| Väestö ja ryhmä | Eri myyjiä / aloittaja, kulutus | Asiakasparit / satunnaisodotus, kulutus | Eri myyjiä / aloittaja, varasto | Asiakasparit / satunnaisodotus, varasto |
|---|---:|---:|---:|---:|
| 100k / 512 | 1,82–2,32 | 2,09–3,20 | 39,08–41,38 | 1,25–1,29 |
| 1M / 4 096 | 1,81–2,31 | 2,09–3,13 | 39,04–41,35 | 1,25–1,28 |

Konkreettisesti 1M/4 096:n hiljaisen päivän varastokaupoissa toteutui
4 131 747 asiakasparia, kun odotus oli 3 297 349. Eri ostajien mukaan
suosituin prosentti myyjistä sai miljoonan leveässä ryhmittelyssä
4,17–4,70 % päivän kulutusasiakassuhteista ja 2,59–3,12 %
varastoasiakassuhteista. **Keskittyminen ja päällekkäisyys ovat eri asioita.**
Kulutusostot suuntautuvat suhteellisesti voimakkaammin samoille myyjille,
mutta niitä tehdään niin harvojen eri kumppanien kanssa, että samassa
ryhmässä myyjän jakaa useammin varasto-ostaja. Yhteinen tuotevalinta,
erikoistuminen, hinnat, sopiva vastike tai varastot voivat kaikki selittää
valikoitumista. Tästä ei voi päätellä tiettyä syytä tai rahakysyntää.

## Tarkistukset

[Havainnoija](scripts/gpu_buyer_pressure.py) käyttää [päiväkoetta](scripts/gpu_scale_turn.py)
ja tallentaa lukon vapauttamisen jälkeen yrittäjän omaan laskuriin
kontaktin yritykset, onnistumiset, vanhentumiset ja odotukset. Kukin
mahtuu 16 bittiin, koska turvaraja on 10 000. Jokainen kulutus- ja
varastovuoro täsmäytetään laitteen laskureihin. Havaintoa ei käytetä
päätöksiin. Mittaus voi silti vaikuttaa kilpailujärjestykseen.
Siksi nopeudet otetaan vain [aiemmista erillisistä kokeista](GPU_HISTORY_SCALING.md).

- [10k-pilotti](experiment_results/gpu_buyer_pressure_trial.json) ja
  [erillinen jälkitarkistus](experiment_results/gpu_buyer_audit.json):
  [lukija](scripts/gpu_buyer_audit.py) ryhmitteli toisessa suorituksessa
  kaikki 1 105 512 yritystä uudelleen tapahtumajäljestä. Kahden miljoonan
  ostaja-, vaihe- ja tuttavapaikan yritykset, kaupat ja vanhentumiset
  täsmäsivät. Lukon odotusta ei ole normaalijäljessä.
- Jokaisesta lähtötilasta itsenäisesti ratkaistut eristetyt 10k-vuorot
  sekä kilpailun toteutuneessa järjestyksessä tarkistettu kirjanpito.
  Kummassakin 10k-tarkistuksessa tutkittiin 1 822 000 000 tarjouskenttää.
  [Testit](tests/test_gpu_buyer_pressure.py) tarkistavat myös jokaisen
  20 mitatun 100k- tai 1M-verkon, ryhmittelyn ja lähdetilan tunnisteet
  suhteessa aiempiin nopeuskokeisiin. Kokonaiskauppamäärän poikkeama
  edeltävien kolmen toiston keskiarvosta oli enintään 0,010 %.
- Tulokset: [2164 / 2 000](experiment_results/gpu_buyer_pressure_quiet2164.json),
  [2165 / 500](experiment_results/gpu_buyer_pressure_busy2165.json),
  [2161 / 3 000](experiment_results/gpu_buyer_pressure_final3000.json) ja
  [2161 / 1 500](experiment_results/gpu_buyer_pressure_middle1500.json).
  Kahden ensimmäisen 10k-tarkistuksessa molemmilla ryhmärajoilla syntyi
  sama järjestys ja 33 ryhmää, suurin ryhmä 446 ja 430. Eri suoritus
  ei silti takaa samaa kauppajärjestystä.

Rajaus: miljoonan päivä on 10k-tilan suunnattu laajennus. Solmukohdat
eivät voi kasvaa kuten koko miljoonan väestön omassa historiassa.
Tarkista myös oikean pitkän ajon toteutuneet asiakassuhteet, **jos**
suuresta väestöstä saadaan erikseen turvallinen mittaus. Muistitilaa
ei ole osoitettu riittäväksi näillä kokeilla. Ei muutoksia 512:n
vertailusarjan asetuksiin, rahamittariin tai heuristiikkaan.

## Toisto

[Koejärjestely](GPU_TOWER_START.md), alkuperäiset 10k-tallenteet,
RTX 4090 Laptop, Idle, kahdeksan Rayon-työntekijää. Yksi työ kerrallaan.
Kukin komento vaatii uuden tulostiedoston. Alla $py tarkoittaa
projektin virtuaaliympäristön Pythonia.

~~~powershell
& $py -u -m scripts.gpu_buyer_pressure runs/gpu10_money_routes_2161/gpu_0003000 --copies 1 --widths 512 --out tmp/buyer_pressure_trial.json
& $py -u -m scripts.gpu_buyer_audit runs/gpu10_money_routes_2161/gpu_0003000 --out tmp/buyer_audit.json
& $py -u -m scripts.gpu_buyer_pressure runs/gpu10_money_routes_2164/gpu_0002000 --copies 1 10 100 --widths 512 4096 --out tmp/buyer_pressure_quiet2164.json
& $py -u -m scripts.gpu_buyer_pressure runs/gpu10_money_routes_2165/gpu_0000500 --copies 100 10 1 --widths 4096 512 --out tmp/buyer_pressure_busy2165.json
& $py -u -m scripts.gpu_buyer_pressure runs/gpu10_money_routes_2161/gpu_0003000 --copies 10 100 --widths 512 2048 4096 --out tmp/buyer_pressure_final3000.json
& $py -u -m scripts.gpu_buyer_pressure runs/gpu10_money_routes_2161/gpu_0001500 --copies 100 10 --widths 4096 2048 512 --out tmp/buyer_pressure_middle1500.json
~~~
