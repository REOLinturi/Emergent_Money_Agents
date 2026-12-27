# Tornikoneen GPU-koe: RTX PRO 6000 Blackwell Max-Q

Jo käynnissä oleva työ: [tilanteen ja tulosten palautus](GPU_EXCHANGE.md) erillisestä
hakemistosta. Uusi valinnainen mittaus: [maksut ja välitysreitit](GPU_MONEY.md).
Älä vaihda ajossa olevaa ohjelmistoa tai lataa ajohakemistoa GitHubiin.

Tämä on **erillinen tutkimushaara**, ei tuotannon tarkka sarjallinen
malli eikä komento `python -m emergent_money`. Yksi prosessi käyttää yhtä
GPU:ta. Varaa tornikoneelta yksi näytönohjain. Kannettavan ja tornikoneen
muistit eivät yhdisty. Kokeen vertailu ja rajaukset:
[väestöraportti](GPU_POPULATION_SCALING.md).

A:lla ja B:llä on kummallakin enintään 100 itse valittua osoitetta.
A voi asioida B:n kanssa, vaikka B ei olisi valinnut A:ta. Molemmat
päättävät vain omien tietojensa perusteella. A:n kokemaa hyötyä voi
kertyä sekä ostajana että vastaanottajana. Kaikki 100 tuotetta ja
kaikki kulloinkin tunnetut henkilöt ovat mukana. Alussa lista on tyhjä,
yksi valinta tehdään päivässä, ensimmäinen täysi päivä on 101.
Yhteinen laskentaryhmä ei tarkoita täydellistä markkinaa. Keskinäistä
kauppaa käyvät eivät ole samassa ryhmässä, mutta heillä voi olla sama
myyjä. Toteutuneet kohtaamiset sitovat molempien varastoa. Yksityisten
hintojen päivitysrajat, valikoituminen ja palvelujärjestys voivat
muuttaa yksilöiden polkuja. Vertaa myös ilmiöitä, ei vain sekunteja.

## 1. Kone ja siirtotapa

Windows x64, 64-bittinen CPython 3.11 ja `py`-käynnistin, NVIDIA-ajuri
sekä verkkoyhteys Python-pakettien hakemista varten. Käytä lyhyttä,
uutta paikallista kansiota, ei pilvisynkronoitua ajohakemistoa.
Tarkista ensin PowerShellissä:

```powershell
py -3.11-64 --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,pci.bus_id --format=csv
```

[RTX PRO 6000 Blackwell Max-Q](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-3519233.pdf#page=3)
on 96 GB:n kortti. Käytä Blackwellia ja CUDA 12.9:ää tukevaa ajuria.
Windows 576.57 on [CUDA 12.9 Update 1:n mukana toimitettu ajuri](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html),
ei kaikkien kokoonpanojen ehdoton minimivaatimus. Tarkista toiminta
kokeella. [Kohde on SM 12.0](https://developer.nvidia.com/cuda/gpus).
[CUDA 12.9 NVRTC](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html)
kääntää ytimet kohdekoneella ajon alussa. Erillistä CUDA-kehitysympäristöä,
NVCC:tä tai järjestelmänlaajuista Python-pakettien asennusta ei normaalisti
tarvita. [CuPy](https://docs.cupy.dev/en/latest/install.html) sekä
runtime ja NVRTC asentuvat omasta [versiolistasta](scripts/gpu_tower_requirements.txt).

Valitse vain yksi reitti:

- **GitHub:** tarvitset lisäksi Gitin, 64-bittisen vakaan Rust MSVC
  -työkaluketjun, Visual Studio Build Toolsin C++-työpöytätyökalut ja
  Windows SDK:n. Komennot alla. Rust-kokeilu rakennetaan erikseen
  kopiosta, ei muokkaamalla tai asentamalla tuotannon DLL:ää.
- **Paikallinen Windows-paketti:** pura koko luotetusta lähteestä saatu
  ZIP uuteen kansioon, tarkista paketin SHA-256 lähtökoneen tiedoista
  (`Get-FileHash`), siirry sen `Emergent_money`-alikansioon ja ohita
  kloonaus. Mukana on vain tässä versiossa käytetty tarkistettu
  Windows x64 -koekirjasto. GitHubissa ei ole tätä binääriä.
  ZIP-reitti ei vaadi Rustia, jos binääri latautuu. Tarkista Microsoftin
  x64 C++ -ajonaikaiset kirjastot, jos DLL ei lataudu. ZIP ei ole
  kokonaan offline-asennus.

```powershell
git clone --branch gpu-directed-scaling --single-branch https://github.com/REOLinturi/Emergent_Money_Agents.git EM-GPU
cd EM-GPU
git rev-parse HEAD
```

## 2. Asennus ja varmistus

Aja seuraavat erikseen projektikansiosta. Jatka aina vain, jos edellinen
päättyi ilman virhettä. Komennot käynnistävät oman prosessinsa, etteivät
ympäristömuuttujat jää omaan PowerShelliin. Älä pura toisen koneen
`.venv`-, `tmp`- tai CuPy-välimuistia tänne.

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Setup
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Evidence
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Check -Population 20000 -Target 210 -SaveEvery 210
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Verify
```

`Setup` luo vain projektin oman uuden `.venv`:n. Se ei muokkaa muuta
valmista virtuaaliympäristöä. Rust-puolella se käyttää lukittuja
riippuvuuksia, ajaa Rust-testit ja purkaa tuloksen hakemistoon
`tmp/tower_native`. ZIP:ssä tiedoston ja puretun DLL:n tiivisteet
tarkistetaan rakentamisen sijasta. Jos lähdekoodi muuttuu, käytä uutta
kloonia tai uutta `-NativeName`-arvoa kaikissa komennoissa. **Älä käytä
vanhan ZIP:n kirjastoa uuden haaran kanssa.** Asetukset `Prepare` ja
`-VenvPath` ovat kehittäjän kertakäyttöisen kopion testaamiseen ilman
asennusta, eivät tavallinen asennuspolku.

`Evidence` laskee julkaistun vertailun kierrosajat ja tarkistaa lähteiden
sekä koosteiden tunnisteet ilman uutta GPU-ajoa. `Check` kertoo valitun GPU:n nimen, SM-määrän, ajurin CUDA-rajapinnan,
kirjastoversiot ja muistibudjetin. Jos koneessa on useita NVIDIA-kortteja,
lisää `-Device 1` tms. **kaikkiin GPU-käskyihin** ja varmista nimi.
Laitejärjestys on PCI-väyläjärjestys. `Verify` ajaa rajatestit, laskurien
ylitystestit, pienen sarjallisen GPU/Rust-vertailun, rinnakkaisen
kuitti- ja historiatarkistuksen sekä tallennuksen, palautuksen ja
jatkopäivän. Hyväksyntä on paikallinen: `tmp/tower_verified.json`.
Koodin, ympäristön tai GPU-mallin vaihtuessa varmista uudelleen.
`Compile` on erillinen SM 12.0 -käännöskoe; se ei suorita Blackwellilla
eikä korvaa `Verify`-komentoa.

## 3. Vertailu ja pilotti

Ensimmäinen mittaus käyttää samaa 20 000 henkilön alkua ja samaa
siementä 2161 kuin kannettavan pitkä vertailu. Älä käynnistä samanaikaisesti
toista raskasta ajoa. `Run` ei palaa komentokehotteeseen ennen kuin ajo
päättyy. Vaihda tunniste uusintakokeessa.

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Run -RunId bw20 -Population 20000 -Seed 2161 -Target 210 -SaveEvery 210
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Compare -RunId bw20
```

`Compare` lukee mukaan pakatun [20 000 henkilön vertailun](experiment_results/parallel_g60main.json).
Se hyväksyy tuoreen 20 000/100/100-ajon, jossa on sama talouskonfiguraatio,
siemen, GPU-lähdekoodit, laskentatarkkuus ja ryhmäleveys.
`speedup` on lähtökoneen aika jaettuna tornin ajalla. Yli yksi on nopeampi.
Se sisältää isäntäkoneen järjestelyt, GPU-työn, mittarit ja päivittäisen
JSONL-rivin, mutta ei alustusta, erillistä verkkoanalyysia tai tarkistuspisteen
kirjoitusta. `device_stage_speedup` koskee vain GPU-vaihetta ohjauksineen.
`native_binary_matches` voi olla epätosi samalla lähdekoodilla, jos Rust on
käännetty uudelleen. Säilytä myös git-tunniste. Tarkista
`delta_accepted_fraction` ja `delta_means`: vaihtojen eri määrä muuttaa
työmäärää. Kyseessä **ei** ole pelkkien näytönohjaimien nopeuskerroin.

Seuraava erillinen pilotti tornissa:

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Check -Population 100000 -Target 225 -SaveEvery 100
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Run -RunId bw100 -Population 100000 -Seed 2161 -Target 225 -SaveEvery 100
```

Jos haluat 50 000:n välikoon, vaihda sekä tunnisteeksi `bw50` että
populaatioksi `50000`. Mikään näistä ei käynnisty automaattisesti.
Pidä sama kone vapaana muista isoista GPU-töistä. Lukko on
**projektikopiokohtainen**, ei koneiden tai eri kloonien yhteinen.
Python sekä rakentaja käyttävät Idle-prioriteettia, Rayon kahdeksaa
työntekijää. Windowsin `AwakeGuard` estää vain automaattisen lepotilan joutokäynnin vuoksi,
ei kannen sulkemista, käyttäjän pyytämää unta, virran loppumista tai
käyttöjärjestelmän uudelleenkäynnistystä.

| Kokeen koko | Ajon oma GPU-varaus | Vaadittu vapaa GPU | Vapaa RAM ja sitoumusvara | Vapaa levy |
|---|---:|---:|---:|---:|
| 20 000, 210, tallennus 210 | 2,41 GB | 3,19 GB | 3,95 GB | 7,43 GB |
| 50 000, 225, väli 100 | 5,56 GB | 6,68 GB | 5,38 GB | 28,98 GB |
| 100 000, 225, väli 100 | 10,81 GB | 12,50 GB | 7,75 GB | 55,86 GB |
| 100 000, jatko 225 → 3 000, väli 500 | 10,81 GB | 12,50 GB | 7,75 GB | 96,25 GB *lisäksi* |

Desimaaliset GB, vaatimukset pyöristetty ylöspäin. Esitarkistus tehdään
aina ajon alussa. Levyvaraus sisältää tilaa myös hallitulle pysäytykselle;
todellinen tiedosto riippuu käytetyistä historiapaikoista. Tässä käytetään
kahdeksan sivun tilavarausta per osoite keskimäärin, ei lähtökoneen
50 000:n ja 100 000:n lyhyiden kokeiden kuutta. Kyse ei ole vaihtoehtojen
karsinnasta. Ellei tila riitä, laskenta pitää hylätä, ei hukata tapahtumia.
Miljoona henkilöä on **vain arvio**, ei tällä käynnistimellä sallittu koko.

## 4. Seuranta, siirto ja jatkaminen

Toisesta PowerShell-ikkunasta samaan projektikansioon:

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Status -RunId bw100
```

Seuraa `last_completed`, `latest_saved`, UTC-päivitysaikaa ja 25 viime
päivän keskiaikaa. Tila on viimeisin tiedostoon kirjattu tieto, ei
käyttöjärjestelmän prosessitarkistus. Äkillisen sammutuksen jälkeen siinä
voi lukea `running`. Jos haluat keskeyttää turvallisesti:

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Stop -RunId bw100
```

Odota ilmoitusta `paused` tai `complete` ennen ikkunan sulkemista.
`Stop` pyytää uuden tallennuksen valmiin päivän rajalla. Koneen pysähtyessä
ilman pyyntöä viimeisimmät tallentamattomat päivät menetetään.

**Jatko käynnistetään erikseen**, vasta pilotin arvioinnin jälkeen.
`-Target` on viimeinen kierros, ei lisäkierrosten määrä. Seuraava esimerkki
jatkaa pilottia kohti päivää 3 000 uudessa hakemistossa:

```powershell
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Check -Resume bw100 -Target 3000 -SaveEvery 500
powershell -NoProfile -File .\scripts\gpu_tower.ps1 -Action Run -RunId bw100_long -Resume bw100 -Target 3000 -SaveEvery 500
```

Oletuksena käytetään viimeisintä eheää GPU-tallennusta. `-FromDay 200`
lukitsee yhden nimetyn tallennuksen eikä silloin sallita varavaihtoehtoa.
Siemen, väestö ja tuttavien määrä eivät vaihdu. Ensimmäistä tallennusta
edeltäneestä keskeytyksestä ei ole tilaa, josta jatkaa. Älä käynnistä
jatkoa vielä käynnissä olevasta toisesta kopiosta.

- **Analyysia varten:** siirrä vain `runs/bw100/result.json` tai vastaava
  kummastakin ajosta. Siinä ovat kyseisen ajon uudet päivät ja kellot,
  mittarit, suunnattujen yhteyksien tilannekuvat ja laitetiedot, eivät
  henkilötason varastot. Yhdessä jatkotiedostossa ei niputeta kahden
  koneen suorituskykylukuja. Koko mittarihistoria on `metrics.jsonl`:ssä.
- **Laskennan jatkoa varten toisella koneella:** käytä samaa lähdekoodia.
  Siirrä valmiin ajon `runs/<nimi>/metrics.jsonl` ja vähintään yksi kokonainen
  `runs/<nimi>/gpu_0000225/` (sisältää `body.bin` ja `manifest.json`)
  säilyttäen nimet. Käytä luotettua paikallista siirtotapaa. Historiasta verrataan kierrosten
  lisäksi tuotantoa, varastoja ja kauppoja valitun tallennuksen tietoihin.
  Tarkistussumma suojaa vioittumiselta mutta ei todista lähettäjän aitoutta. Tee kohteessa
  `Verify`, sitten `Check` ja `Run` valitsimella `-Resume <nimi>`.
  Toisen koneen palvelujärjestys saa poiketa, joten jatko ei takaa samaa
  polkua. Tuotannon NPZ-tallennukset ja nämä GPU-tallennukset eivät ole
  keskenään vaihdettavia. Älä vie ajo- tai tilatiedostoja GitHubiin.

Kokeen lähdekoodi: [käynnistin](scripts/gpu_tower.ps1),
[esitarkistus ja päivärajat](scripts/parallel_lab/tower.py),
[tilan tallennus](scripts/parallel_lab/resident.py),
[regressiotestit](tests/test_gpu_tower.py). Historialliset muistiot
sisältävät myös viittauksia vanhoihin paikallisiin aineistoihin. Tämä
haara sisältää valitut väestövertailut, ei koko aiempaa ajohakemistoa.

Kehittäjän [paketointikomento](scripts/package_gpu_tower.ps1) vaatii
puhtaan Git-version, luetellut koetulokset sekä juuri testatun paikallisen
Windows-wheelin. Se ei lähde etsimään muita tiedostoja eikä julkaise
pakettia verkkoon:

```powershell
powershell -NoProfile -File .\scripts\package_gpu_tower.ps1 -Wheel .\tmp\labwin50_wheel\legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl
```
