# Hintakokeen käynnistys ja jatkaminen keskeytyksen jälkeen

[Tulokset ja koetunnukset](PERSONAL_PRICE_TRIALS.md). Käytetään erilliseen
kansioon purettua laajennusta, ei korvata asennettua Rust-kirjastoa.
Yksi laskenta kerrallaan. Tarkista ennen käynnistystä:

```powershell
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Select-Object ProcessId,CommandLine
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYO3_PYTHON=$py
$env:CARGO_BUILD_JOBS='4'
(Get-Process -Id $PID).PriorityClass='Idle'
```

## Päivityksen jälkeiset tarkistukset 24.12.2026

Päivitys tehty, lupa jatkaa saatu. Aiemman tauon rivinumerot eivät
ole käynnistysohje. Sekä 2129:n että 2131:n väestöparit ja 54 ikkunan
jäljitykset ovat jo valmiit. [Päätelmät](DISTRIBUTION_CHAINS.md).
Varmista, ettei tämän kokeen aiempi prosessi ole vielä käynnissä.
Säilytä tuotantokirjasto. Käytä yllä tarkistettua erillistä
`tmp/buffer_native`-ympäristöä, myös seuraaville komennoille:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:EM_NATIVE_BASKET_SEARCH="optimized"
$env:EM_PRICE_LIVE="1"
$dll = 'tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd'
if ((Get-FileHash $dll).Hash -ne '6A52A120CF4596424F2BA0DCD7C6818033110B9E88CEE923E1E1D3F7F5CFD13F') { throw 'Wrong build' }
& $py -u -m scripts.price_matched_scale --small runs/price_validation --large runs/price_ten --out experiment_results/price_matched_scale.json
if ($LASTEXITCODE) { throw 'price_matched_scale' }
& $py -u -m scripts.price_supplier_contrasts --source experiment_results/price_suppliers.csv --out experiment_results/price_supplier_contrasts.json
if ($LASTEXITCODE) { throw 'price_supplier_contrasts' }
& $py -u -m scripts.price_collection_joint --channels experiment_results/price_channels_deep3 experiment_results/price_channels_deep10 experiment_results/price_channels_deep3b experiment_results/price_channels_deep10b --out experiment_results/price_joint
if ($LASTEXITCODE) { throw 'price_collection_joint' }
& $py -u -m scripts.price_supplier_focus --folders runs/price_validation/2129_buffer-hold runs/price_validation/2129_stocked-hold runs/price_validation/2131_buffer-hold runs/price_validation/2131_stocked-hold --start 300 --end 500 --size 50 --out experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_supplier_focus' }
& $py -u -m scripts.price_supplier_focus --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --start 450 --end 500 --size 50 --out experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_supplier_focus' }
& $py -u -m scripts.price_supplier_focus --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --start 2950 --end 3000 --size 50 --out experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_supplier_focus' }
& $py -u -m scripts.price_supplier_focus --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --start 2950 --end 3000 --size 20 --out experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_supplier_focus' }
& $py -u -m scripts.price_distribution_page --weights experiment_results/price_distribution_weights.json --source experiment_results/price_distribution.json --out experiment_results/price_distribution.html --suppliers experiment_results/price_suppliers --joint experiment_results/price_joint --focus experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_distribution_page' }
node tests/price_distribution_smoke.cjs experiment_results/price_distribution.html
if ($LASTEXITCODE) { throw 'distribution report' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_chains.py tests/test_price_network.py tests/test_price_capacity.py tests/test_price_network_stats.py tests/test_price_collection.py tests/test_price_chain_indices.py tests/test_price_collection_prediction.py tests/test_price_collection_proof.py tests/test_price_supplier_routes.py tests/test_price_collection_joint.py tests/test_price_supplier_focus.py tests/test_price_network_direction.py tests/test_price_matched_scale.py
if ($LASTEXITCODE) { throw 'observer tests' }
```

`price_collection_joint` lukee aiemman tuloksen tarkisteiden täsmätessä.
`price_supplier_focus` toistaa annetut jaksot myös uusittaessa: pelkän
raportin uusimiseen riittävät `price_distribution_page` ja näkymätesti.
Pienemmän väestön toisto alkaa 300:sta. Isommalla 450:stä alkavan
lyhyemmän toiston on täsmättävä myös toimittajavertailun päätöksiin.
Kierrokseen 3 000 päättyvistä saman siemenen 20 ja 50 kierroksen
tarkistuksista vain ensimmäinen vastaa suoraan näkymän otosta.
Seuraava erillinen tutkimus on yllä kuvattu verkoston ristiinkoe.
Jatkoa varten kussakin koehakemistossa `complete.json` ja sen
`cycles` määräävät viimeisen hyväksytyn lohkon, ei irrallisten
`rows_*.json`-tiedostojen määrä.

## Erottelukokeet: varasto, kitka ja aloituskohta

Käytä alun virtuaaliympäristöä, kahdeksaa Rayon-työntekijää,
Idle-prioriteettia ja aina yhtä mittausta kerrallaan. Säilytä
alkuperäinen vertailukirjasto. Toista aiemmilla kirjastoilla tai
vain kokonaan uusissa tuloshakemistoissa: binäärin käännöksen
tarkiste kirjautuu mittaukseen. Alkuperäisten laboratoriokopioiden
Rust-lähteiden tarkisteet ennen kutakin muutosta (LF):

- `src/lib.rs`: `1852300723625EC31E7C37B5F9EB9293FD1E2963BF4B6D2DACF063BA07C47CC7`
- `src/live_basket.rs`: `F2F268ABA096E9E9C259106A074653D9A6C67564C3D04FACD8F63C301C4B55FD`

Rakenna kukin erilliskirjasto puhtaasta työkopiosta. Esimerkki
ainoastaan uuteen hakemistoon työpuun alla, valmiita älä korvaa.
Ensimmäinen muutos on aina suhteessa alkuperäiseen lähteeseen;
kitkatesti tarvitsee ensin hyllytestin, maksujärjestyksen mittaus nämä
molemmat. Käynnissä olevat mittaukset eivät vaadi uutta käännöstä.
Valitse `name` alla olevasta taulukosta. Ei pip-asennusta.

```powershell
$name = 'clock'
$patches = @{
  mirror   = @('price_reverse_turns')
  clock    = @('price_clock_start')
  adopt2   = @('price_clock_adoption')
  shelf    = @('price_shelf_check')
  friction = @('price_shelf_check','price_shelf_friction')
  bound    = @('price_shelf_check','price_shelf_friction','price_shelf_boundaries')
  diag     = @('price_basket_work')
}
if (-not $patches.ContainsKey($name)) {throw 'unknown experiment'}
$lab = "tmp/$($name)_build"
if ((Test-Path $lab) -or (Test-Path "tmp/$($name)_native") -or
    (Test-Path "tmp/$($name)_wheel")) {throw 'existing experiment'}
New-Item -ItemType Directory -Path "$lab/src" | Out-Null
Copy-Item native/legacy_search/Cargo.toml,native/legacy_search/Cargo.lock $lab
Copy-Item native/legacy_search/src/*.rs "$lab/src"
foreach ($change in $patches[$name]) {
    git apply --unidiff-zero --check -p3 --directory=$lab scripts/$change.patch
    if ($LASTEXITCODE) {throw 'check sources before continuing'}
    git apply --unidiff-zero -p3 --directory=$lab scripts/$change.patch
    if ($LASTEXITCODE) {throw 'test patch failed'}
}
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path "$lab/Cargo.toml" --out "tmp/$($name)_wheel" -i $py
if ($LASTEXITCODE) {throw 'build failed'}
$wheel=(Get-ChildItem "tmp/$($name)_wheel" -Filter *.whl -File).FullName
& $py -m zipfile -e $wheel "tmp/$($name)_native"
if ($LASTEXITCODE) {throw 'extraction failed'}
```

Lue valmiit alkuperäiset jäljet `buffer`-kirjastolla. Ensimmäinen yritys
lukea niitä suoraan `shelf`-kirjastolla pysähtyi binääritarkistukseen.
Alkuperäinen lukija ja aikaisemmat tulostarkisteet pidetään ennallaan.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.price_supplier_demand --focus experiment_results/price_supplier_focus --reference experiment_results/price_supplier_reference --prepare-reference
if ($LASTEXITCODE) { throw 'price_supplier_demand' }
$env:PYTHONPATH="$PWD\tmp\shelf_native;$PWD\src"
& $py -u -m scripts.price_supplier_demand --focus experiment_results/price_supplier_focus --reference experiment_results/price_supplier_reference --out experiment_results/price_supplier_demand
if ($LASTEXITCODE) { throw 'price_supplier_demand' }
$env:PYTHONPATH="$PWD\tmp\friction_native;$PWD\src"
& $py -u -m scripts.price_shelf_friction --demand experiment_results/price_supplier_demand --reference experiment_results/price_supplier_reference --focus experiment_results/price_supplier_focus --out experiment_results/price_shelf_friction
if ($LASTEXITCODE) { throw 'price_shelf_friction' }
```

Ennen vuoropaikan siirtoja tarvitaan normaalijärjestyksen verkostoajot.
Ensimmäinen kuudesta polusta on identtinen kontrolli. Vain kokeellisessa
kirjastossa siirretään kierroksen alkuhetkeä. Tulossarjat ja niiden
tarkisteet ovat samassa kansiossa; käytä vain `complete.json`-merkittyä.
Puuttuva viimeistelymerkki tarkoittaa, että kyseinen siemen ja sääntö
toistetaan alusta. Jo julkaistuja tauluja verrataan eikä korvata.

```powershell
$env:PYTHONPATH="$PWD\tmp\clock_native;$PWD\src"
& $py -u -m scripts.price_clock --audit experiment_results/price_clock_audit.json --checkpoints runs/price_validation/2129_buffer-hold/state_490 runs/price_validation/2129_stocked-hold/state_490
if ($LASTEXITCODE) { throw 'price_clock' }
& $py -u -m scripts.price_clock --audit experiment_results/price_clock_audit.json --out runs/price_clock
if ($LASTEXITCODE) { throw 'price_clock' }
& $py -u -m scripts.price_clock_summary --root runs/price_clock --audit experiment_results/price_clock_audit.json --out experiment_results/price_clock.json
if ($LASTEXITCODE) { throw 'price_clock_summary' }
& $py -m pytest -q -o 'pythonpath=tmp/clock_native src' tests/test_price_clock.py tests/test_price_shelf_friction.py tests/test_price_supplier_demand.py tests/test_price_network_summary.py
if ($LASTEXITCODE) {throw 'mechanism tests'}
```

[Tulokset: valmistus ja jakelu](DISTRIBUTION_CHAINS.md) ja
[tulokset: asema ja ajankohta](NETWORK_AND_DISTRIBUTION.md).

### Tarkistukset korin alussa ja lopussa

Tutkimuskirjastot eivät muuta asennettua ohjelmaa. Kunkin alihakemiston
nimi on mukana koemenetelmän kuvauksessa yllä. Älä käynnistä uutta kopiota
ennen aiemman prosessin päättymistä. Avoin työ löytyy kansiosta, jonka
nimeä komento käyttää; uusi ajo ohjataan tyhjään hakemistoon.
`price_clock_basket` käyttää `price_clock`-tuloksia ja kolmen
parin muuttamattomat historialokit. Lukitse vain ylimääräisen
kulutuksen tavarakohtainen jakauma 401–500. Henkilön perustarve ja
toteutuva kulutus määräytyvät edelleen laskennassa.
`price_shelf_boundaries` käyttää aiempia kolmea erittelyä.
Sekä hylly- että kitkatulokset tarkistetaan uutta erittelyä vastaan.

```powershell
$env:PYTHONPATH="$PWD\tmp\clock_native;$PWD\src"
& $py -u -m scripts.price_shelf_summary --out experiment_results/price_shelf_summary.json
if ($LASTEXITCODE) { throw 'price_shelf_summary' }
& $py -u -m scripts.price_clock_basket --root runs/price_clock_basket --out experiment_results/price_clock_basket.json
if ($LASTEXITCODE) { throw 'price_clock_basket' }
$env:PYTHONPATH="$PWD\tmp\bound_native;$PWD\src"
& $py -u -m scripts.price_shelf_boundaries --out experiment_results/price_shelf_boundaries
if ($LASTEXITCODE) { throw 'price_shelf_boundaries' }
& $py -m pytest -q -o 'pythonpath=tmp/bound_native src' tests/test_price_clock.py tests/test_price_shelf_friction.py tests/test_price_supplier_demand.py tests/test_price_network_summary.py tests/test_price_clock_basket.py tests/test_price_shelf_summary.py tests/test_price_shelf_boundaries.py
if ($LASTEXITCODE) {throw 'measurement checks'}
```

### Korien ajoitus ja laajennettu maksuhistoria

Sama yllä oleva 8 työntekijän ympäristö. `adopt2` tarvitsee ainoastaan
`price_clock_adoption.patch`-tiedoston peruslähteisiin: ei lisäksi
`price_clock_start`-muutosta. Ensimmäinen käännösyritys `adopt` ei
tuottanut binääriä; sen hakemistoa ei tarvitse käyttää. Tarkista
kääntäessäsi, että haara ei mene tuotantokirjaston päälle.
Ajoituskokeessa käytetty koonti
`B799EB73D9C0E3FFFBA817A673B466D6BAE42F0BDF2FD8E1316CD265A94F2433`.
Varmistettuja haaroja ei ajeta uudelleen, mutta syötteet, tarkisteet
ja tilaston välitulokset tarkistetaan jatkettaessa.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.price_shelf_boundary_summary --out experiment_results/price_shelf_boundary_summary.json
if ($LASTEXITCODE) {throw 'price_shelf_boundary_summary'}
$env:PYTHONPATH="$PWD\tmp\adopt2_native;$PWD\src"
& $py -u -m scripts.price_clock_adoption --root runs/price_clock_adoption --out experiment_results/price_clock_adoption.json
if ($LASTEXITCODE) {throw 'price_clock_adoption'}
```

Tuotevalikoiman vertailu käyttää alkuperäistä `buffer_native`-koontia.
Aiemmasta 30 tuotteen kokeesta luetaan varsinaiset tuotekohtaiset
maksuarvot ja käyttäjät erillisellä uusinnalla. Se ei kirjoita
vanhoihin aineistoihin. Jokainen valmis 0–40, 40–150, 150–300,
300–450, 450–500 väli luetaan sen omasta tiedostosta; ensimmäinen
luku on aloitustila, ei uusi havainto. `--stop 40` on vain
välitarkistuspiste, sitä ei saa toistaa pitemmälle edistyneen
mittauksen päälle. Smoke käyttää 240 agenttia ja 100 tuttavaa,
ei päädy tuloksiin. 100 tavaran pääkoe käyttää 10 000 agenttia.
Tarkista edellisen komennon onnistuminen ennen seuraavaa.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.check_price_assortment --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --starts 40 150 300 450 --out experiment_results/price_check_assortment_base.json
if ($LASTEXITCODE) {throw 'check_price_assortment'}
& $py -u -m scripts.run_price_assortment --root runs/price_assortment_smoke --seed 2129 --end 25 --population 240 --goods 100
if ($LASTEXITCODE) {throw 'run_price_assortment'}
& $py -u -m scripts.price_assortment_supplement --out experiment_results/price_assortment_payments
if ($LASTEXITCODE) {throw 'price_assortment_supplement'}
& $py -u -m scripts.run_price_assortment --root runs/price_assortment --seed 2129 --stop 40 --population 10000 --goods 100
if ($LASTEXITCODE) {throw 'run_price_assortment'}
& $py -u -m scripts.run_price_assortment --root runs/price_assortment --seed 2129 --stop 500 --population 10000 --goods 100
if ($LASTEXITCODE) {throw 'run_price_assortment'}
& $py -u -m scripts.run_price_assortment --root runs/price_assortment --seed 2131 --stop 500 --population 10000 --goods 100
if ($LASTEXITCODE) {throw 'run_price_assortment'}
& $py -u -m scripts.check_price_assortment --folders runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold --starts 40 150 300 450 --out experiment_results/price_check_assortment_wide.json
if ($LASTEXITCODE) {throw 'check_price_assortment'}
& $py -u -m scripts.price_assortment_summary --out experiment_results/price_assortment_summary.json
if ($LASTEXITCODE) {throw 'price_assortment_summary'}
```

### 10 000/100/100 läpäisykoe

Ensimmäinen ajo sarjallisen per-agentti-korin `buffer_native`-koonnilla,
8 työntekijää, aiemmin mitattu 2039/retail. Käytä alun varmistettua
ympäristöä. **Ei uutta ajoa samaan hakemistoon.** Ensimmäinen rivi
koskee tuoretta, 250 kierrokseen rajattua ajoa. Varmistetun päätepisteen
jatkoon samalla binäärillä ja asetuksilla uusi päätepiste `--cycles` ja
lisäksi `--resume`. Jos vanhan prosessin päätyttyä on jäänyt ehjiä
lokipareja viimeisimmän vahvistetun tallennuksen jälkeen, vaihtoehtona
`--recover`. Se tarkistaa jatkon laskemalla viimeiset täydet parit
uudestaan, ei mittaa niitä kahdesti eikä hyväksy muuttuneita syötteitä.
Älä korjaa virheellistä tarkistetta käsin. Jatketun mittauksen
kooste lasketaan aina uudelleen, sillä lokin loppu muuttuu.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.measure_price_cycles --folder runs/price_target_fast --out experiment_results/price_target_fast.json --arm retail --cycles 250 --population 10000 --goods 100 --friends 100 --seed 2039 --keep 10 15 20 30 40 50 60 100 150 200 250 300 400 450 490 500 600 700 800 900 1000
if ($LASTEXITCODE) { throw 'measure_price_cycles' }
& $py -u -m scripts.price_scale_panel --current experiment_results/price_target_fast.json --previous experiment_results/price_target_retail.json --out experiment_results/price_target_fast_panel.json
if ($LASTEXITCODE) { throw 'price_scale_panel' }
& $py -u -m scripts.audit_price_search --cycles 1 --workers 8 --checkpoints runs/price_target_fast/state_100 runs/price_target_fast/state_200 --out experiment_results/price_audit_fast_hot.json
if ($LASTEXITCODE) { throw 'audit_price_search' }
$env:PYTHONPATH="$PWD\tmp\diag_native;$PWD\src"
& $py -u -m scripts.profile_price_search --workers 8 --checkpoints runs/price_target_fast/state_15 runs/price_target_fast/state_50 runs/price_target_fast/state_100 runs/price_target_fast/state_250 runs/price_validation/2129_stocked-hold/state_490 --out experiment_results/price_profile_diag_hot.json
if ($LASTEXITCODE) { throw 'profile_price_search' }
```

Vertaa `price_target_fast_panel.json` -taulun aikarajausta ja tarkisteita,
ei eri kokeiden kokonaisseinäkelloa. Varmennus ja erilliset lisätallenteet
eivät kuulu raportin läpäisyaikaan; jokaisen viidennen kierroksen tavallinen
tallennus kuuluu. Täydellisen haun jälki ja työmääräprofiili ovat
tarkistuksia, eivät nopeusmittauksia. [Tulokset](PRICE_SEARCH_PERFORMANCE.md).

## Verkoston ristiinkoe ja vastakkainen vuorojärjestys

Suunnitelma ja päätelmien rajat: [verkosto ja tulonjako](NETWORK_AND_DISTRIBUTION.md).
Pidä `tmp/buffer_native` alkuperäisellä tarkisteella. Ennen vuorojärjestyksen
vaihtoa käännä kopio alkuperäisistä lähteistä vain tätä testiä varten.
[Kokeen muutos](scripts/price_reverse_turns.patch) koskee ainoastaan
tutkimuspolun viiden vaiheen vuorojen järjestystä ja vaatii täyden
päätösjäljen. Testaa muutos vain erillisellä työkopiolla. Soveltuvuus
alkuperäisiin lähteisiin: `git apply --check --unidiff-zero scripts/price_reverse_turns.patch`.
Tee siihen muutos ja käytä alun rakentamisohjetta nimellä `mirror`
uuteen hakemistoon. Älä asenna pakettia. Sama sovellusympäristö muilta
osin. Mittausten edellytys on `EM_NATIVE_BASKET_SEARCH=optimized`,
`EM_PRICE_LIVE=1`, Idle-prioriteetti ja kahdeksan Rayon-työntekijää.
Käynnistä yksi komento kerrallaan.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.run_price_network --root runs/price_network --ref runs/price_validation
if ($LASTEXITCODE) { throw 'crossed run failed' }

$env:PYTHONPATH="$PWD\tmp\mirror_native;$PWD\src"
& $py -u -m scripts.benchmark_price_search --control tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd --repeats 2 --workers 8 --checkpoints runs/price_validation/2129_buffer-hold/state_490 runs/price_validation/2129_stocked-hold/state_490 --out experiment_results/price_bench_mirror_off.json
if ($LASTEXITCODE) { throw 'default order changed' }
& $py -u -m scripts.audit_price_mirror --checkpoints runs/price_validation/2129_buffer-hold/state_490 runs/price_validation/2129_stocked-hold/state_490 --out experiment_results/price_audit_mirror.json
if ($LASTEXITCODE) { throw 'full search and optimized search disagree' }
& $py -u -m scripts.run_price_network --root runs/price_mirrored --ref runs/price_validation --mirror
if ($LASTEXITCODE) { throw 'mirrored trials failed' }

$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
& $py -u -m scripts.analyze_price_network --root runs/price_network --mirrors runs/price_mirrored --out experiment_results/price_network.json
if ($LASTEXITCODE) { throw 'crossed analysis failed' }
& $py -u -m scripts.price_network_direction --root runs/price_network --out experiment_results/price_network_direction.json
if ($LASTEXITCODE) { throw 'directed analysis failed' }
& $py -u -m scripts.price_network_summary --main experiment_results/price_network.json --direction experiment_results/price_network_direction.json --out experiment_results/price_network_summary.json
if ($LASTEXITCODE) { throw 'crossed summary failed' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_network_summary.py
if ($LASTEXITCODE) { throw 'crossed summary tests' }
```

Vertaa ensin kahden kirjaston tavalliset tulokset samoista
kierrostiloista, sitten erikseen kummankin vuorojärjestyksen sisällä
tarjoukset, kaupat, varastot, päätöstaulut ja raportit sarjalliseen
täyteen hakuun. Järjestysten välillä taloudellinen tulos saa muuttua.
Henkilötunnisteita ei numeroida uudelleen, eikä ennakkolaskenta
päätä kenenkään ostoksia. Eri talouksia ei ajeta rinnakkain.
`--mirror`-sarja käyttää kustakin nelikosta vain ensimmäistä taloutta.
Saman talouden jatko hyväksytään vain sen omasta merkkitiedostosta.
Nämä ovat tuloksellisuuden, eivät laskentanopeuden, mittauksia.

Lisätarkistus samoihin 200 kierroksen jälkiin; pidä täydet
`state_300`-tiedostot ja molempien luentojen lähdetiedostot.
Lähetystunniste alkaa uusinnassa numerosta 1, joten lyhennetyn
ikkunan tunnistetta ei saa käyttää alkuperäistä vasten.

```powershell
& $py -u -m scripts.price_collection_joint --channels experiment_results/price_channels_deep3 experiment_results/price_channels_deep10 experiment_results/price_channels_deep3b experiment_results/price_channels_deep10b --out experiment_results/price_joint
if ($LASTEXITCODE) { throw 'price_collection_joint' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_collection_joint.py
```

Kokoa sivu uudelleen viimeisten tuottajavarmistusten jälkeen.
Kierrosten 451–500 valinta näyttää myös aiemman valmistusmäärän
mukaisen vertailun. Ilman `--suppliers`-asetusta osio ei ole käytössä.

```powershell
& $py -u -m scripts.price_distribution_page --weights experiment_results/price_distribution_weights.json --source experiment_results/price_distribution.json --out experiment_results/price_distribution.html --suppliers experiment_results/price_suppliers --joint experiment_results/price_joint --focus experiment_results/price_supplier_focus
if ($LASTEXITCODE) { throw 'price_distribution_page with suppliers' }
node tests/price_distribution_smoke.cjs experiment_results/price_distribution.html
```

## Valmistajan edeltävä koko ja toimitustapa

Käytä edellä mainittua tarkistettua `tmp/buffer_native`-ympäristöä,
kun neljä 200 kierroksen jäljitysparia ovat valmiina. Älä aja raskaita
uusintoja keskenään rinnakkain. Työkalu käyttää kierroksen 450
tallennusta, jos se on saatavilla, ja vertaa jakson 476–500 uutta
tuotantoa ja jakelua pidempään uusintaan. Muuten aloitetaan 300:sta.
Uusinnan on täsmättävä päätösten, raportin ja lopputilan kanssa.
Tarkista myös tuottajaluokkien summat. `--full` vaatii aina aloituksen
300:sta (käytä eri tuloshakemistoa).

```powershell
& $py -u -m scripts.price_supplier_routes --channels experiment_results/price_channels_deep3 experiment_results/price_channels_deep10 experiment_results/price_channels_deep3b experiment_results/price_channels_deep10b --out experiment_results/price_suppliers
if ($LASTEXITCODE) { throw 'price_supplier_routes' }
& $py -u -m scripts.price_supplier_contrasts --source experiment_results/price_suppliers.csv --out experiment_results/price_supplier_contrasts.json
if ($LASTEXITCODE) { throw 'price_supplier_contrasts' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_chains.py tests/test_price_network.py tests/test_price_capacity.py tests/test_price_network_stats.py tests/test_price_collection.py tests/test_price_chain_indices.py tests/test_price_collection_prediction.py tests/test_price_collection_proof.py tests/test_price_supplier_routes.py
if ($LASTEXITCODE) { throw 'Delivery tests' }
```

[Valmistajaluokkien määrittely ja päätelmien rajat](DISTRIBUTION_CHAINS.md).
Koneen uudelleenkäynnistyksen jälkeen varmista aina ensin, ettei aiempi
uusinta ole vielä käynnissä. Kunkin uusinnan loppuun asti tarkistettu
JSON voidaan käyttää sellaisenaan uudestaan, jos tarkisteet täsmäävät.

Uutta sarjaa varten, tyhjään hakemistoon (ei kesken olevan ajon päälle):

```powershell
$name="price_test"
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/${name}_wheel -i $py
if ($LASTEXITCODE) { throw "build failed" }
$wheel=(Get-ChildItem tmp/${name}_wheel -Filter *.whl -File).FullName
& $py -m zipfile -e $wheel tmp/${name}_native
if ($LASTEXITCODE) { throw "extraction failed" }
```

Jatkettaessa käytä alkuperäistä `$name`-, `$base`-, siemen- ja
koetunnusten valintaa ja samaa laskentaympäristöä. Tiedostot
`trial.json`, `checkpoint_latest.json`, `metrics.jsonl`, `prices.jsonl` ja
lopuksi `verified.json` löytyvät kansioista `$base/<siemen>_<tunnus>`.
Esimerkki kahden säännön vertailuun:

```powershell
$env:PYTHONPATH="$PWD\tmp\${name}_native;$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
$base="runs/price_test"
& $py -u -m scripts.run_price_trials --root $base --seeds 2039 2053 --arms personal window --recover
if ($LASTEXITCODE) { throw "run failed" }
& $py -u -m scripts.replay_personal_prices --root $base --seeds 2039 2053 --arms personal window
if ($LASTEXITCODE) { throw "replay failed" }
& $py -m scripts.analyze_price_trials --root $base --seeds 2039 2053 --arms personal window --replays --out experiment_results/price_test.json
```

Ajon voi jättää odottamaan päivitystä varmennetun tarkistuspisteen
jälkeen. Älä katkaise kirjoitusta. Jos prosessi on jo päättynyt,
`--recover` tarkistaa binäärin ja asetukset ja toistaa viimeisen
tarkistuspisteen jälkeiset ehjät lokirivit. Tulosarvojen on täsmättävä
ajoaikaa lukuun ottamatta. Ristiriitainen tai katkennut loki ei oikeuta
ylikirjoittamaan tietoja. Pidä silloin aineisto erillään ja aloita uuteen
kansioon. Tiedosto `verified.json` osoittaa sarjan päättymisen, ei vielä
riippumattomien uusintojen tulosta. Varmista myös `replay_*.json` ja
analyysikomennon onnistuminen. Vertailut eivät edellytä dashboardia.
Ajon oma AwakeGuard koskee vain käyttämättömyydestä johtuvaa lepoa.

## Päätösten ja kotitalouksien vertailu

Tätä asetusta käytetään uusissa erillisissä 500 kierroksen kokeissa.
Älä lisää lisävalitsimia kesken sarjan. Tässä esimerkissä ensimmäinen
tunnus on myyjän hintaoppimisen vertailu, toinen estää vain ostotarjouksen
pakotetun korotuksen määrätyssä ylitarjontatilanteessa.

```powershell
$env:EM_PRICE_LIVE='1'
$base="runs/price_test_households"
& $py -u -m scripts.run_price_trials --root $base --seeds 2111 2113 --arms retail hold --outcomes --verify-turns --recover
if ($LASTEXITCODE) { throw "run failed" }
& $py -u -m scripts.price_material_audit --root $base --seeds 2111 2113 --arms retail hold --out experiment_results/price_test_households_material.json
if ($LASTEXITCODE) { throw "audit failed" }
```

Sisällytä myös edellisen esimerkin uusinnat ja analyysi samalla juurella,
siemenillä ja tunnuksilla. Voit tarkistaa alkuperäisen `trial.json`-tiedoston
binääritunnisteen vertaamalla sitä `Get-FileHash`-tulokseen puretusta
`tmp/<nimi>_native/_legacy_native_search/_legacy_native_search.pyd`-tiedostosta.
Tallenna myös Python-koodi ennen toiseen ympäristöön siirtymistä: pelkkä
sama binääri ei takaa samaa raportointia. Päivitystä varten sopivin tauko
on ajojen välissä, kun seurattavan kokeen prosessi on päättynyt eikä vanha
mittaus ole enää käynnissä. Jos pelkkä käyttöliittymä käynnistyy uudelleen,
tarkista prosessit ennen saman työn avaamista.

## Päivitysraja 23.12.2026: koripuskuri

[Säännöt ja edeltävät tulokset](PRIVATE_BUDGET_CHECKS.md).
Edeltävä sarja price_proposal on valmis, 20 ajoa. Käynnissä olevan
price_buffer-sarjan alkaessa ohjelma käyttää eri kirjastoa kuin
price_proposal. Älä käännä kirjastoa uudelleen tämän sarjan alle.
Tarkista myös PowerShell-prosessi: sama komentojono voi olla
siirtynyt jo tarkistukseen, vaikka varsinaista simulaatiota ei näy.
Älä käynnistä alla olevaa toista kertaa, jos komentojono yhä etenee.
Jos päivitetään vain Codex, taustaprosessi voi jäädä käyntiin.

Toisto projektin juuresta **vasta kun alkuperäinen prosessi on poistunut**:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:EM_NATIVE_BASKET_SEARCH="optimized"
$env:EM_PRICE_LIVE="1"
$dll = 'tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd'
if ((Get-FileHash $dll).Hash -ne '6A52A120CF4596424F2BA0DCD7C6818033110B9E88CEE923E1E1D3F7F5CFD13F') { throw 'Wrong build' }
$dir = 'runs/price_buffer'
$common = @('--root',$dir,'--seeds','2111','2113','--arms') + ('retail baseline split cover buffer pause staged stocked' -split ' ')
& $py -u -m scripts.run_price_trials --outcomes --recover --verify-turns @common
if ($LASTEXITCODE) { throw 'Run/recovery failed' }
& $py -u -m scripts.price_surplus_panel @common --previous runs/price_proposal --out experiment_results/price_buffer_panel.json
if ($LASTEXITCODE) { throw 'Control mismatch' }
foreach ($job in @('household_motion motion','borders borders','material_audit material','shelf_audit shelves')) {
    $module,$suffix = $job -split ' '
    & $py -u -m "scripts.price_$module" @common --out "experiment_results/price_buffer_$suffix.json"
    if ($LASTEXITCODE) { throw $job }
}
& $py -u -m scripts.replay_personal_prices @common
if ($LASTEXITCODE) { throw 'Replay mismatch' }
& $py -u -m scripts.analyze_price_trials --replays @common --out experiment_results/price_buffer.json
if ($LASTEXITCODE) { throw 'Analysis failed' }
```

Kun uusinnat ovat valmiit, tarkista vielä price_breadth, price_matched_outcomes
(pareina baseline/split, split/cover, cover/buffer, buffer/pause,
pause/staged ja pause/stocked) ja price_private_budgets. Sitten
valitun ratkaisun rinnakkainen verrokki samoista uusista siemenistä
2129 ja 2131, yksi prosessi kerrallaan. Uudet koetunnukset vain
uuteen hakemistoon. [Nopeuskokeet](PRICE_SEARCH_PERFORMANCE.md)
erikseen. Vanhan kirjaston tai kokeen oletuksia ei vaihdeta kesken ajon.

## Varmennus ja verkosto 23.12.

Puskurisarjan 16 ajoa ja kolme erillistä uusintatarkistusta valmistuivat.
Tee jatko vain jos sitä ei vielä ole. Tarkista myös käynnissä oleva
komentojono; uusi yritys ei saa kilpailla vanhan kanssa.

Käytä edellisen lohkon ympäristöä ja tarkista **buffer**-kirjaston
tunniste. Varmennus: sama lohko, vaihda `price_buffer` tilalle
`price_validation` poluissa ja tulostiedostoissa, poista
`--previous runs/price_proposal` ja vaihda `$common` vastaavaksi:

```powershell
$dir = 'runs/price_validation'
$common = @('--root',$dir,'--seeds','2129','2131','--arms') + ('retail baseline baseline-hold buffer buffer-hold pause-hold stocked-hold' -split ' ')
```

Lisätarkistukset edellisen lohkon **kummallekin** aineistolle:

```powershell
$prefix = 'experiment_results/' + (Split-Path -Leaf $dir)
& $py -u -m scripts.price_breadth @common --out "${prefix}_breadth.json"
if ($LASTEXITCODE) { throw 'Breadth' }
& $py -u -m scripts.price_turn_position @common --out "${prefix}_positions.json"
if ($LASTEXITCODE) { throw 'Positions' }
if ($dir -eq 'runs/price_buffer') {
    $pairs = ('--pair baseline split --pair split cover --pair cover buffer --pair buffer pause --pair pause staged --pair pause stocked' -split ' ')
    $work = ('--seeds 2111 2113 --arms baseline split cover buffer pause staged stocked' -split ' ')
} elseif ($dir -eq 'runs/price_validation') {
    $pairs = ('--pair retail baseline --pair baseline baseline-hold --pair baseline buffer --pair buffer buffer-hold --pair baseline-hold buffer-hold --pair buffer-hold pause-hold --pair pause-hold stocked-hold' -split ' ')
    $work = ('--seeds 2129 2131 --arms baseline-hold buffer buffer-hold pause-hold stocked-hold' -split ' ')
} else { throw 'Unexpected root' }
& $py -u -m scripts.price_matched_outcomes --root $dir --prefix $prefix @pairs --out "${prefix}_pairs.json"
if ($LASTEXITCODE) { throw 'Pairs' }
& $py -u -m scripts.price_private_budgets --root $dir @work --out "${prefix}_work.json"
if ($LASTEXITCODE) { throw 'Private budget replay' }
```

[Verkostokokeen tausta](NETWORK_AND_DISTRIBUTION.md).
Varmennuksen jälkeen erillinen ristiinkoe samoilla ympäristömuuttujilla
ja kirjastolla:

```powershell
& $py -u -m scripts.run_price_network --root runs/price_network --ref runs/price_validation
if ($LASTEXITCODE) { throw 'Network crossing' }
```

Jatka samalla komennolla. Ajon `trial.json` sisältää siementen roolit
ja kirjaston; `complete.json` kertoo viimeisen tarkistetun kierroksen ja
valitsee kahdesta vuorottelevasta tallenteesta oikean. Viimeistä tätä
myöhempää irrallista lohkoa ei hyväksytä ilman täyttä uudelleenlaskentaa
ja vertaamista. Älä käytä tavallista `--resume-from`-komentoa tässä:
siemen vaihtuu etukäteen määrättynä ajankohtana. Peilikoe tarvitsee
nimenomaan sen tukevan erillisen kirjaston ja eri hakemiston.

### Keräily ja jakelu

[Periaate ja tulkinnan rajat](DISTRIBUTION_CHAINS.md).
Eräkirjanpito on erillinen tavallisen Rustin ohjelma, ei muutosta
simulaatiokirjastoon. Käytä edellä alustettua ympäristöä ja suoritettavaa
tiedostoa samasta lähteestä. Älä suorita useita raskaita kokeita yhtä aikaa.

```powershell
$rust = "$env:USERPROFILE\.cargo\bin\rustc.exe"
& $rust --edition=2021 --test scripts/price_chain_ledger.rs -o tmp/test_price_chain.exe
if ($LASTEXITCODE) { throw 'Build chain tests' }
& .\tmp\test_price_chain.exe
if ($LASTEXITCODE) { throw 'Parcel tests' }
& $rust --edition=2021 -O scripts/price_chain_ledger.rs -o tmp/price_chain.exe
if ($LASTEXITCODE) { throw 'Parcel build' }
& $py -u -m scripts.price_chain_phases
if ($LASTEXITCODE) { throw 'Old phase cross-check' }
& $py -u -m scripts.observe_price_chains --folders runs/price_validation/2129_buffer-hold runs/price_validation/2129_stocked-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains
if ($LASTEXITCODE) { throw 'Chains' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains --out experiment_results/price_chains.json
if ($LASTEXITCODE) { throw 'Chain report' }
```

Ohjelma lataa kunkin ilmoitetun kierroksen tilan. Esim. 40 tarkoittaa
kierroksilla 41–60 vain jäljen rakentamista, kulutusmittausta 61–80.
Se vertaa joka jakson toteutuneet kaupat, yritykset, hinnat ja mittarit
alkuperäiseen. Tiedostoihin jäävät koosteet, eivät väliaikaiset täydet
reittitiedostot. Julkaistua koostetta ei korvata toisella tuloksella;
uudelle menetelmälle oma hakemisto.

### Rajattu jatko erilliseen hakemistoon

```powershell
& $py -u -m scripts.continue_price_network --source runs/price_validation --root runs/price_long --seed 2129 --end 3000 --arms buffer-hold stocked-hold
if ($LASTEXITCODE) { throw 'Long continuation' }
& $py -u -m scripts.analyze_price_continuation --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --out experiment_results/price_long.json
if ($LASTEXITCODE) { throw 'Long report' }
```

Lähtökohtana alkuperäinen varmennettu kierros 500. Käynnistä jatko
uudelleen täsmälleen samalla komennolla. Ilman lähdehakemistoa
aloitetaan uusi ajo kierroksesta 1; älä muuta henkilömäärää jatkossa.
Käytä pitkiin jäljityksiin yllä olevaa observe_price_chains-komentoa
jatkohakemistolla ja esim. --starts 950 1450 1950 2450 2950 --warm 30
--size 20. Tällöin viimeistäkin tilaa verrataan aina, jos se on talletettu.
Aktiivinen kirjasto ja koosteiden tarkka lähdekoodi on tarkistettava
ennen jatkoa. Katkenneen lohkon jälkeen käsitellään vain täydet lohkot
tarkistussummien ja täydellisen tilan tarkistuksen kautta.

### Laajennettu keräilytarkistus

Älä korvaa vanhoja eräkirjanpitoja. Käännä edellä oleva eräkirja
päivitetystä lähteestä (lisäasetuksella 96 tavun havainto 60 tavun
sijaan). Tarkista lisäksi seuraava omaan tiedostoon käännettävä
alarajatyökalu. Käytä edelleen buffer-kirjastoa ja samaa ympäristöä.

```powershell
& $rust --edition=2021 --test scripts/price_chain_bounds.rs -o tmp/test_price_bound.exe
if ($LASTEXITCODE) { throw 'Build bounds' }
& .\tmp\test_price_bound.exe
if ($LASTEXITCODE) { throw 'Test bounds' }
& $rust --edition=2021 -O scripts/price_chain_bounds.rs -o tmp/price_bound.exe
if ($LASTEXITCODE) { throw 'Build bounds' }
& $rust --edition=2021 --test scripts/price_assembly_bounds.rs -o tmp/test_price_assembly.exe
if ($LASTEXITCODE) { throw 'Build assembly' }
& .\tmp\test_price_assembly.exe
if ($LASTEXITCODE) { throw 'Test assembly' }
& $rust --edition=2021 -O scripts/price_assembly_bounds.rs -o tmp/price_assembly.exe
if ($LASTEXITCODE) { throw 'Build assembly' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_chains.py tests/test_price_network.py tests/test_price_capacity.py tests/test_price_network_stats.py tests/test_price_collection.py tests/test_price_chain_indices.py
if ($LASTEXITCODE) { throw 'Chain tests' }
```

Historiallinen `price_chains` sisälsi kummankin puskurisäännön
siemenet 2129 ja 2131; `price_chains_baseline` peruskorin samat siemenet.
Vanhan laskennan toinen, erillinen toisto: `scripts.price_chain_channels`
samoin --folders / --starts / --warm / --size arvoin ja esim.
`--out experiment_results/price_channels --ref experiment_results/price_chains`.
Seuraava komento käyttää molempia aiempia tuloksia tarkistukseen.
Alusta asti toistettaessa ilman alkuperäisiä ikkunoita jätä
`--check` ja kaksi sitä seuraavaa hakemistoa pois ja käytä uusia
tuloshakemistoja. `--check` vertaa vanhoja mittareita, ei uusia
kenttiä eikä eri eräkirjanpito-ohjelman tunnistetta.
Uusissa ikkunoissa kummatkin kirjanpidot ja pakollisten siirtojen
alaraja tarkistetaan samasta tapahtumavirrasta. Väliaikaistiedostot
ovat suuria, tee vain yksi vertailu kerrallaan.

```powershell
& $py -u -m scripts.price_chain_combined --folders runs/price_validation/2129_buffer-hold runs/price_validation/2129_stocked-hold runs/price_validation/2131_buffer-hold runs/price_validation/2131_stocked-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_farms experiment_results/price_channels_farms --check experiment_results/price_chains experiment_results/price_channels
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_farms --out experiment_results/price_chains_farms.json
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_combined --folders runs/price_validation/2129_baseline-hold runs/price_validation/2131_baseline-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_basefarms experiment_results/price_channels_basefarms --check experiment_results/price_chains_baseline experiment_results/price_channels_baseline
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_basefarms --out experiment_results/price_chains_basefarms.json
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_combined --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --starts 950 1450 1950 2450 2950 --warm 30 --size 20 --out experiment_results/price_chains_long experiment_results/price_channels_long
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_long --out experiment_results/price_chains_long.json
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.continue_price_network --root runs/price_ten --end 500 --population 10000 --seed 2129 --arms buffer-hold stocked-hold
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.analyze_price_continuation --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold --out experiment_results/price_ten.json
if ($LASTEXITCODE) { throw 'Measurement failed' }
& $py -u -m scripts.price_chain_combined --folders runs/price_validation/2129_pause-hold runs/price_validation/2131_pause-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_pause experiment_results/price_channels_pause
if ($LASTEXITCODE) { throw 'price_chain_combined' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_pause --out experiment_results/price_chains_pause.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_trade_income --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --out experiment_results/price_long_accounts.json
if ($LASTEXITCODE) { throw 'price_trade_income' }
& $py -u -m scripts.price_consumption_history --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --out experiment_results/price_long_welfare.json
if ($LASTEXITCODE) { throw 'price_consumption_history' }
& $py -u -m scripts.price_trade_income --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold --out experiment_results/price_ten_accounts.json
if ($LASTEXITCODE) { throw 'price_trade_income' }
& $py -u -m scripts.price_consumption_history --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold --out experiment_results/price_ten_welfare.json
if ($LASTEXITCODE) { throw 'price_consumption_history' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_validation/2129_buffer-hold runs/price_validation/2129_stocked-hold runs/price_validation/2131_buffer-hold runs/price_validation/2131_stocked-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_repeat3 experiment_results/price_channels_repeat3 --check experiment_results/price_chains_farms experiment_results/price_channels_farms
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_repeat3 --out experiment_results/price_chains_repeat3.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_ten experiment_results/price_channels_ten
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_ten --out experiment_results/price_chains_ten.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_long/2129_buffer-hold runs/price_long/2129_stocked-hold --starts 950 1450 1950 2450 2950 --warm 30 --size 20 --out experiment_results/price_chains_repeatlong experiment_results/price_channels_repeatlong --check experiment_results/price_chains_long experiment_results/price_channels_long
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_repeatlong --out experiment_results/price_chains_repeatlong.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_validation/2129_pause-hold runs/price_validation/2131_pause-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_repeatpause experiment_results/price_channels_repeatpause --check experiment_results/price_chains_pause experiment_results/price_channels_pause
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_repeatpause --out experiment_results/price_chains_repeatpause.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_validation/2129_baseline-hold runs/price_validation/2131_baseline-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_repeatbase experiment_results/price_channels_repeatbase --check experiment_results/price_chains_basefarms experiment_results/price_channels_basefarms
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_repeatbase --out experiment_results/price_chains_repeatbase.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_validation/2129_buffer-hold runs/price_validation/2129_stocked-hold --starts 300 --warm 150 --size 50 --out experiment_results/price_chains_deep3 experiment_results/price_channels_deep3
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_deep3 --out experiment_results/price_chains_deep3.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold --starts 300 --warm 150 --size 50 --out experiment_results/price_chains_deep10 experiment_results/price_channels_deep10
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_deep10 --out experiment_results/price_chains_deep10.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.continue_price_network --root runs/price_ten --end 500 --population 10000 --seed 2131 --arms buffer-hold stocked-hold
if ($LASTEXITCODE) { throw 'continue_price_network' }
& $py -u -m scripts.analyze_price_continuation --folders runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --out experiment_results/price_tenB.json
if ($LASTEXITCODE) { throw 'analyze_price_continuation' }
& $py -u -m scripts.price_trade_income --folders runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --out experiment_results/price_tenB_accounts.json
if ($LASTEXITCODE) { throw 'price_trade_income' }
& $py -u -m scripts.price_consumption_history --folders runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --out experiment_results/price_tenB_welfare.json
if ($LASTEXITCODE) { throw 'price_consumption_history' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --starts 40 150 300 --warm 20 --size 20 --out experiment_results/price_chains_tenB experiment_results/price_channels_tenB
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_tenB --out experiment_results/price_chains_tenB.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_validation/2131_buffer-hold runs/price_validation/2131_stocked-hold --starts 300 --warm 150 --size 50 --out experiment_results/price_chains_deep3b experiment_results/price_channels_deep3b
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_deep3b --out experiment_results/price_chains_deep3b.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_chain_repeats --folders runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --starts 300 --warm 150 --size 50 --out experiment_results/price_chains_deep10b experiment_results/price_channels_deep10b
if ($LASTEXITCODE) { throw 'price_chain_repeats' }
& $py -u -m scripts.price_chain_summary --root experiment_results/price_chains_deep10b --out experiment_results/price_chains_deep10b.json
if ($LASTEXITCODE) { throw 'price_chain_summary' }
& $py -u -m scripts.price_capacity --folders runs/price_validation/2129_buffer-hold/state_300 runs/price_validation/2129_buffer-hold runs/price_ten/2129_buffer-hold/state_300 runs/price_ten/2129_buffer-hold/state_500 runs/price_validation/2129_stocked-hold/state_300 runs/price_validation/2129_stocked-hold runs/price_ten/2129_stocked-hold/state_300 runs/price_ten/2129_stocked-hold/state_500 runs/price_validation/2131_buffer-hold/state_300 runs/price_validation/2131_buffer-hold runs/price_ten/2131_buffer-hold/state_300 runs/price_ten/2131_buffer-hold/state_500 runs/price_validation/2131_stocked-hold/state_300 runs/price_validation/2131_stocked-hold runs/price_ten/2131_stocked-hold/state_300 runs/price_ten/2131_stocked-hold/state_500 --out experiment_results/price_measured_capacity.json
if ($LASTEXITCODE) { throw 'price_capacity' }
& $py -u -m scripts.price_distribution_report --pair experiment_results/price_chains_repeat3.json experiment_results/price_channels_repeat3 --pair experiment_results/price_chains_repeatlong.json experiment_results/price_channels_repeatlong --pair experiment_results/price_chains_repeatpause.json experiment_results/price_channels_repeatpause --pair experiment_results/price_chains_repeatbase.json experiment_results/price_channels_repeatbase --pair experiment_results/price_chains_ten.json experiment_results/price_channels_ten --pair experiment_results/price_chains_deep3.json experiment_results/price_channels_deep3 --pair experiment_results/price_chains_deep10.json experiment_results/price_channels_deep10 --pair experiment_results/price_chains_deep3b.json experiment_results/price_channels_deep3b --pair experiment_results/price_chains_deep10b.json experiment_results/price_channels_deep10b --pair experiment_results/price_chains_tenB.json experiment_results/price_channels_tenB --out experiment_results/price_distribution
if ($LASTEXITCODE) { throw 'price_distribution_report' }
& $py -u -m scripts.compare_price_chains --source experiment_results/price_distribution.json --out experiment_results/price_chain_comparisons.json
if ($LASTEXITCODE) { throw 'compare_price_chains' }
& $py -u -m scripts.price_chain_indices --source experiment_results/price_distribution.json --out experiment_results/price_distribution_weights.json
if ($LASTEXITCODE) { throw 'price_chain_indices' }
& $py -u -m scripts.price_chain_scale --source experiment_results/price_distribution.json --weights experiment_results/price_distribution_weights.json --out experiment_results/price_chain_scale
if ($LASTEXITCODE) { throw 'price_chain_scale' }
# Osaraportti ennen toimittajavertailua. Ei korvaa valmista näkymää.
& $py -u -m scripts.price_distribution_page --weights experiment_results/price_distribution_weights.json --source experiment_results/price_distribution.json --out experiment_results/price_distribution_preliminary.html
if ($LASTEXITCODE) { throw 'price_distribution_page' }
```

Kun vain osa mittauksista on valmis, anna koosteeseen vain kokonaisia
`--pair`-pareja. Kaikkien yhden ikkunan vertailuun osallistuvien ajojen
täytyy sisältää samat mittarit. Älä yhdistä päällekkäisiä havaintoja
erillisiksi siemeniksi tai sekoita vanhan ja uuden menetelmän samoja ajoja.

## Codexin päivitystauko 23.12.2026 illalla

Seuraava kuvaa 23.12. toteutunutta taukoa. Päivitys tehtiin ja työtä
jatkettiin luvalla; nykyinen toisto-ohje on tämän tiedoston alussa.
[Keskeinen havainto ja määritelmät](DISTRIBUTION_CHAINS.md):
keräily on eri asia kuin erillinen kerääjä ja eri asia kuin kuljetus.
Tee seuraavaksi varmistus samojen erien kulusta 10 000 hengen
taloudessa. Älä muuta heuristiikkaa tilastojen kaunistamiseksi.
Käytä kaikkia 30 tuotetta ja kaikkia 100 tuttavapaikkaa sekä
sarjallista korihakua, ei tuotannon oletuskirjaston vaihtoa.

- Pitkä pari `price_long/2129_{buffer,stocked}-hold` päättyi
  kierrokseen 3 000 (3 000 henkilöä); aiempi osuus 1–500 on
  `runs/price_validation`-kansiossa. [Tulokset](LONG_PRICE_AND_DELIVERY.md).
  Molemmat uudet `price_ten/2129_*` päättyivät kierrokseen 500
  (10 000 henkilöä). Kummastakin koosta tarkistettiin 23.12.
  `verified_states(deep=True)`-toiminnolla yhteensä 34 väli- tai
  lopputilaa ja 242 mittauslohkoa; aineisto ei edellytä uutta ajoa.
  [Ensimmäinen 10 000:n makrovertailu](experiment_results/price_ten.json),
  [kotitaloudet](experiment_results/price_ten_welfare.json),
  [tilit](experiment_results/price_ten_accounts.json).
- Varmista alkuasetukset ja suojaa olemassa olevat artefaktit.
  Käytä alla olevaa lyhyttä tarkistusta. Älä käännä tai asenna
  ohjelmia uudelleen; koosteiden tiedostoissa on lähteiden,
  binäärien ja lähtötilojen tarkistussummat. `PAUSE_AFTER_SUMMARY`
  kyseisessä `price_chains_*`-hakemistossa tarkoittaa pyyntöä
  tallentaa sen kooste normaalisti ja poistua koodilla 75 ennen
  jonon seuraavaa osaa. Kuittaa vain oma pyyntö. Keskeytyksen
  jälkeen saman komennon voi aina toistaa. Valmiiden ikkunaparien
  alkuperä tarkistetaan, toistoa ei tehdä uudestaan.
- Ensimmäinen sarja `price_chains_repeat3` on 12 ikkunan
  kaksoistoisto, 3 000 henkeä, 2129 ja 2131, molemmat säännöt,
  kolme ajankohtaa. Tarkista yhteenvedon pituus ennen seuraavaa
  sarjaa. [Alkuperäinen 34 ikkunan näkymä](experiment_results/price_distribution.html)
  säilytetään, kunnes kaikki 54 uutta havaintoa ovat valmiina.
  Päällekkäisiä ajanjaksoja ei tulkita itsenäisiksi kokeiksi.

```powershell
$env:PYTHONPATH="$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:EM_NATIVE_BASKET_SEARCH="optimized"
$env:EM_PRICE_LIVE="1"
$dll = 'tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd'
if ((Get-FileHash $dll).Hash -ne '6A52A120CF4596424F2BA0DCD7C6818033110B9E88CEE923E1E1D3F7F5CFD13F') { throw 'Wrong build' }
& $py -c @'
from pathlib import Path
import json
from scripts.continue_price_network import verified_states
from scripts.acceptance_history import digest
from emergent_money.agent_wave_probe import native_binary_path
dll = digest(native_binary_path())
assert dll=='6a52a120cf4596424f2ba0dcd7c6818033110b9e88cee923e1e1d3f7f5cfd13f'
for tag in ('price_long','price_ten'):
    for arm in ('buffer-hold','stocked-hold'):
        folder=Path("runs")/tag/("2129_"+arm)
        manifest=json.loads((folder/"trial.json").read_bytes())
        assert manifest["native"]==dll
        assert all(digest(Path("scripts")/k)==v for k,v in manifest["scripts"].items())
        done=verified_states(folder,manifest,deep=True)
        assert done['cycles']==manifest['end']
        print(folder,done["cycles"],len(done["archives"]),len(done["blocks"]),"OK")
'@
if ($LASTEXITCODE) { throw 'Existing archives failed' }
```

**Työjärjestys** (komennot aiemmin kohdassa Laajennettu keräilytarkistus):

1. Jos ensimmäisen sarjan kooste puuttuu, jatka ensimmäisestä toistosta
   (`price_chain_repeats`, `--out ...price_chains_repeat3`).
   Kun 12 paria ovat valmiina, seuraava mittaus on
   `price_chain_repeats --folders runs/price_ten/2129_buffer-hold ...`.
   Aja 2129:n kohdan komennot yksi kerrallaan. Varmista
   ensin 2129:n lyhyet ja pitkät jäljet. Vertaa samoja toimituksia
   molemmilla eräkirjanpidoilla, kestävyyttä ja alarajoja. Käytä
   300:sta alkavaa pidempää 451–500:n kulutusikkunaa erillään.
2. Vasta onnistuneen tarkistuksen jälkeen seuraava siemen:
   `continue_price_network`, siemen 2131, jäljitys ja koosteet.
   Älä pidä yhden siemenen kokoeroa varmistettuna. Vertaa
   3 000 ja 10 000 samassa tuotteessa ja samalla ajankohdalla.
   Erota määrien muutos ja tuotejakauman muutos. Päivitä tulokset
   [jakelukuvaukseen](DISTRIBUTION_CHAINS.md).
3. Tarkista koosteen painot sekä yhteisten toimitusten rajat.
   Jälkikäteisennuste tarvitsee molemmat siemenet. Viimeiseksi
   avaa käyttöliittymä sekä kapealla että leveällä näytöllä.

```powershell
& $py -u -m scripts.price_chain_indices --source experiment_results/price_distribution.json --verify experiment_results/price_distribution_weights.json
if ($LASTEXITCODE) { throw 'price_chain_indices' }
& $py -u -m scripts.price_collection_proof --source experiment_results/price_distribution.json --out experiment_results/price_collection_proof.csv
if ($LASTEXITCODE) { throw 'price_collection_proof' }
& $py -u -m scripts.price_collection_prediction --source experiment_results/price_distribution.json --out experiment_results/price_collection_prediction
if ($LASTEXITCODE) { throw 'price_collection_prediction' }
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_chains.py tests/test_price_network.py tests/test_price_capacity.py tests/test_price_network_stats.py tests/test_price_collection.py tests/test_price_chain_indices.py tests/test_price_collection_prediction.py tests/test_price_collection_proof.py
if ($LASTEXITCODE) { throw 'Chain checks' }
node tests/price_distribution_smoke.cjs experiment_results/price_distribution.html
if ($LASTEXITCODE) { throw 'Dashboard checks' }
```

Myöhemmin: [verkoston ja tulonjaon ristiinkoe](NETWORK_AND_DISTRIBUTION.md),
sitten [nopeuskokeet](PRICE_SEARCH_PERFORMANCE.md) erillisillä koontiversioilla.
Päivityksen yli paikallisesti säilytetyt ehdotukset ovat
`tmp/price_offline_candidates.patch.txt`. Ne ovat luonnoksia, eivät
mitattuja, testattuja tai käyttöön otettuja muutoksia. Älä sovella
tiedostoa yhtenä kokonaisuutena. Vertaa kutakin erikseen ja palauta
koetta edeltävä tila vain omien kokeilurivien osalta. Peilauksessa
vaihtuu koko vuorojen järjestys, ei tunniste eikä vaihejärjestys.
Nopeuskokeissa edes vuorojärjestys ei saa vaihtua. Vertaa kuumissa
tiloissa jokaista valintaa ja myöhemmin kokonaisten kierrosten
läpimenoa 10 000/100/100. Nykyinen 10 000/30/100 ei ole nopeustavoitteen näyttö.

### Toteutunut tauko 23.12.2026 klo 22.05 Suomen aikaa

Jono päättyi suunnitellusti heti `price_chains_repeat3`-koosteen jälkeen.
Taukomerkki kuitattiin ja jatko eteni 10 000 hengen reittitarkistukseen.
Koosteen [12 ikkunan väliraportti](experiment_results/price_repeat12.html)
ja [erätarkistus](experiment_results/price_repeat12_proof.csv) luotiin
erillisinä. 816 painoriviä toistui arkistosta ja 48 valintaa tarkistettu.
Komennot pelkän väliraportin uusimiseen:

```powershell
& $py -u -m scripts.price_distribution_report --pair experiment_results/price_chains_repeat3.json experiment_results/price_channels_repeat3 --out experiment_results/price_repeat12
if ($LASTEXITCODE) { throw 'price_distribution_report' }
& $py -u -m scripts.price_chain_indices --source experiment_results/price_repeat12.json --out experiment_results/price_repeat12_weights.json
if ($LASTEXITCODE) { throw 'price_chain_indices' }
& $py -u -m scripts.price_collection_proof --source experiment_results/price_repeat12.json --out experiment_results/price_repeat12_proof.csv
if ($LASTEXITCODE) { throw 'price_collection_proof' }
& $py -u -m scripts.price_distribution_page --weights experiment_results/price_repeat12_weights.json --source experiment_results/price_repeat12.json --out experiment_results/price_repeat12.html
if ($LASTEXITCODE) { throw 'price_distribution_page' }
& $py -u -m scripts.price_chain_indices --source experiment_results/price_repeat12.json --verify experiment_results/price_repeat12_weights.json
if ($LASTEXITCODE) { throw 'price_chain_indices' }
node tests/price_distribution_smoke.cjs experiment_results/price_repeat12.html
```

### Pythonin muistimittaus ja tavarareitit

Käytä samaa erillistä `buffer`-kirjastoa kuin hintakokeessa. Pythonin
hakemiston laiska luonti ja sovittimen viittauksen muutos tehtiin
30 tuotteen kokeiden jälkeen. [Muutos](scripts/price_trace_memory.patch)
on **jo** lähdepuussa. Aiemman muistituloksen toistoon sen voi perua
vain erillisessä mittauskopiossa (`git apply -R --unidiff-zero`).
Käytä silloin eri tiedostonimeä. Vertaile joka askeleen `control`-tietoja,
ei muistiosoitteita tai roskankeruun objektimääriä.

Eräkirjanpitoja varten tarvitaan aiemmin rakennetut
`tmp/price_chain.exe`, `tmp/price_bound.exe` ja `tmp/price_assembly.exe`.
Käynnistä yksi komento kerrallaan projektin juuresta. Varaa tilaa
väliaikaisille erätiedoille. Ensimmäinen 30 tuotteen toisto on
pakollinen: sen **täytyy** toistaa vanhojen erillisten analyysien
tavara-, keräily-, yhteisten lähetysten ja tuottajaosuuksien taulut.
Pidä sama toteutus ja binäärit koko mittaussarjalle.
Uudelleenkäynnistys käyttää vain valmiita tarkistettuja tuloksia.

```powershell
$env:PYTHONPATH="$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:EM_NATIVE_BASKET_SEARCH="optimized"
$env:EM_PRICE_LIVE="1"
$dll = 'tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd'
if ((Get-FileHash $dll).Hash -ne '6A52A120CF4596424F2BA0DCD7C6818033110B9E88CEE923E1E1D3F7F5CFD13F') { throw 'Wrong build' }
& $py -u -m scripts.price_trace_memory --folder runs/price_ten/2129_buffer-hold --out experiment_results/price_trace_memory_post.json
if ($LASTEXITCODE) {throw 'price_trace_memory'}
# Edellytys: tmp/price_precise.exe, alla kohta 'Eräsaldojen erillinen Rust-tarkistus'.
& $py -u -m scripts.price_assortment_routes --folders runs/price_ten/2129_buffer-hold --out experiment_results/price_assortment_routes
if ($LASTEXITCODE) {throw 'price_assortment_routes reference'}
# Vasta, kun molemmat 100 tuotteen parit ja price_assortment_summary ovat valmiit.
& $py -u -m scripts.price_assortment_routes --folders runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold --out experiment_results/price_assortment_routes
if ($LASTEXITCODE) {throw 'price_assortment_routes'}
& $py -u -m scripts.price_assortment_delivery --out experiment_results/price_assortment_delivery
if ($LASTEXITCODE) {throw 'price_assortment_delivery'}
# Seuraavaksi alla oleva koko raportin ohje. Älä julkaise osittaista vertailua.
```

### Hakukokeen erillinen käännös ja tarkistukset

[Seula ja koetulokset](PRICE_SEARCH_PERFORMANCE.md). Nimet ovat
kertakäyttöisiä: `build_price_variant.ps1` ei ylikirjoita vanhaa kopiota.
Komennot projektin juuresta yhdellä koneella ilman toista mittausta.
Alkuperäiseen kokeeseen käytettiin 8 työntekijää, `buffer`-kirjastoa
kontrollina ja erillistä `tmp/price_lab`-lähdekopiota. Alla sama
sisältö uudella nimellä. Aiemman `buffer`-kirjaston puuttuessa käännä
vertailuun `base` omaan tyhjään hakemistoon ja vaihda `--control`-polku;
älä korvaa jo varmennettujen talousajojen kirjastoa uudella käännöksellä.

```powershell
.\scripts\build_price_variant.ps1 -Variant combo -Name checked24
$env:PYTHONPATH="$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:PYTHONIOENCODING='utf-8'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS='1'
(Get-Process -Id $PID).PriorityClass='Idle'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:PYTHONPATH="$PWD\tmp\checked24_native;$PWD\src"
$env:EM_NATIVE_BASKET_SEARCH="optimized"
$env:EM_PRICE_LIVE="1"
& $py -u -m scripts.profile_price_search --workers 8 --checkpoints runs/price_target_fast/state_50 runs/price_target_fast/state_250 --out experiment_results/price_profile_checked24_hot.json
if ($LASTEXITCODE) {throw 'profile_price_search'}
& $py -u -m scripts.benchmark_price_search --control tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd --repeats 8 --workers 8 --checkpoints runs/price_target_fast/state_15 runs/price_target_fast/state_50 runs/price_target_fast/state_250 --out experiment_results/price_bench_checked24_hot.json
if ($LASTEXITCODE) {throw 'benchmark_price_search'}
& $py -u -m scripts.benchmark_price_search --control tmp/buffer_native/_legacy_native_search/_legacy_native_search.pyd --repeats 6 --workers 8 --checkpoints runs/price_validation/2129_stocked-hold/state_490 --out experiment_results/price_bench_checked24_small.json
if ($LASTEXITCODE) {throw 'benchmark_price_search'}
& $py -u -m scripts.audit_price_search --cycles 3 --workers 8 --checkpoints runs/price_assortment_smoke/2129_buffer-hold/resume_a runs/price_assortment_smoke/2129_stocked-hold/resume_a runs/price_validation/2129_stocked-hold/state_490 --out experiment_results/price_audit_checked24_small.json
if ($LASTEXITCODE) {throw 'audit_price_search'}
& $py -u -m scripts.audit_price_search --cycles 1 --workers 8 --checkpoints runs/price_target_fast/state_15 runs/price_target_fast/state_50 runs/price_target_fast/state_250 --out experiment_results/price_audit_checked24_hot.json
if ($LASTEXITCODE) {throw 'audit_price_search'}
& $py -u -m scripts.price_search_screen --tags checked24 --out experiment_results/price_search_checked24.json
```

Muut variantit ovat tiedostonimet ilman päätettä hakemistossa
[scripts/price_search_variants](scripts/price_search_variants). Kullakin
oma alihakemisto ja tulosnimi. Mittaus `combo` tehtiin kahdeksalla isolla
ja kuudella pienellä aikaparilla. Muille 4/6, yksi lämmittelypari erikseen.
Tarkista myös kumman suoritusjärjestyksen parit ovat nopeampia.
Varmistuksen päätöslokeja ei sisällytetä käytännön läpäisyaikaan.

### Uusittava valikoimaraportti, 10 000 henkilöä

Aja `price_assortment_report` vasta **myös** henkilötilien,
tuottajien viimeisten 50 kierroksen tarkistusten ja jäljempänä kuvatun
`price_assortment_recheck`-vertailun jälkeen. Älä käynnistä alempana
olevaa `price_assortment_view`-moduulia yksin: se on alkuperäinen
koostepohja, ei nykyinen julkaisukomento.
Koko työjärjestys: aseta yllä olevan päivitysohjeen ympäristö
(`buffer`, 8 säiettä ja Idle). Varmista 500 kierrosta molempien
kokoonpanojen molemmista siemenistä ja säännöistä, 30 tuotteen
aiemmat vertailut sekä reittien kontrolli. Samojen valmiiden
aineistojen lukemiseen ei tarvita uutta talousajoa.
Kaksi `price_assortment_focus`-komentoa ja `price_assortment_routes`
laskevat **puuttuvat** jäljitykset uudelleen; nämä eivät ole kevyitä.
Erityisesti älä käynnistä reittejä kahdesti samaan hakemistoon.
Kun kaikki aineistot ovat valmiit, pelkkä viimeinen
`price_assortment_report` ja näkymätesti riittävät HTML-raporttiin.
Säilytä `price_assortment_view.py` laajennuksen laskentapohjana:
sen sisältö kuuluu alkuperäisten 50 kierroksen tuottajatarkisteisiin.
Pelkkä sen ajo ei lisää täyden kulutuskorin eikä tuoreiden reittien
henkilövertailuja.

```powershell
& $py -u -m scripts.price_assortment_households --out experiment_results/price_assortment_households.json
if ($LASTEXITCODE) {throw 'price_assortment_households'}
& $py -u -m scripts.price_assortment_baskets --out experiment_results/price_assortment_baskets.json
if ($LASTEXITCODE) {throw 'price_assortment_baskets'}
& $py -u -m scripts.price_assortment_focus --folders runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold --out experiment_results/price_assortment_focus
if ($LASTEXITCODE) {throw 'price_assortment_focus'}
& $py -u -m scripts.price_assortment_focus --folders runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold --out experiment_results/price_assortment_focus
if ($LASTEXITCODE) {throw 'price_assortment_focus'}
& $py -u -m scripts.price_assortment_routes --folders runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold --out experiment_results/price_assortment_routes
if ($LASTEXITCODE) {throw 'price_assortment_routes'}
& $py -u -m scripts.price_assortment_delivery --out experiment_results/price_assortment_delivery
if ($LASTEXITCODE) {throw 'price_assortment_delivery'}
& $py -u -m scripts.price_assortment_depth --out experiment_results/price_assortment_depth
if ($LASTEXITCODE) {throw 'price_assortment_depth'}
& $py -u -m scripts.price_assortment_roles --out experiment_results/price_assortment_roles
if ($LASTEXITCODE) {throw 'price_assortment_roles'}
& $py -u -m scripts.price_assortment_access --out experiment_results/price_assortment_access
if ($LASTEXITCODE) {throw 'price_assortment_access'}
& $py -u -m scripts.price_assortment_report --results experiment_results
if ($LASTEXITCODE) {throw 'price_assortment_report'}
node tests/price_assortment_smoke.cjs
if ($LASTEXITCODE) {throw 'price_assortment_smoke'}
```

Henkilöryhmät, eri jaksoilla havaittu keräily ja pituuden mukainen
erittely eivät muuta varsinaista ajoa. `price_assortment_roles`
ja `price_assortment_depth` tuottavat erilliset JSON- ja CSV-tiedostot.
Sama koskee `price_assortment_access`-tulosta: pelkkiin tallenteisiin
perustuva `--snapshots-only` ei sisällä toimitusvertailua. Eri
tiedostonimi `experiment_results/price_assortment_access_states` on
varattu tälle esikatselulle.

Ensimmäinen 30 tuotteen tuottajavarmennus on säilytetty hakemistossa
`price_assortment_routes_before_sort`. JSON-tallennus lajittelee avaimet:
ensimmäisellä toistolla tasatilanteista valitut esimerkit eivät
pysyneet samoina. Järjestys on nyt sama jo ennen tallennusta. Älä
kopioi tarkistusta tämän hakemiston aineistoista uuden menetelmän
todisteeksi. Sama ohje koskee `price_assortment_focus_before_fills`
-aineistoa: lisääntyneen mittaustarkkuuden on oltava jäljitettävissä.

### Neljän hakuversion koe

Sama asennuksesta erillinen `buffer`-ympäristö. Saatavilla oltava
myös yläpuolisen ohjeen `obs`, `winner` ja `combo` sekä niiden
[seulontatiedosto](experiment_results/price_search_screen.json).
Tee uuteen hakemistoon uusi seula, jos kirjastot kääntyvät uudelleen
eri tarkisteilla. Ei kylmiä hintahistorioita. Neljä ajojärjestystä
toistuu kahdesti joka lähtötilasta. Yksi nelikko lämmitykseen.
Kukin versio jokaisessa ajokohdassa, kaikki suunnatut vierekkäiset
parit yhden neljän toiston lohkon sisällä yhtä usein. Tarkistukset
ja moottorin kopiointi ovat kellotuksen ulkopuolella.

```powershell
& $py -u -m scripts.price_search_factorial --checkpoints runs/price_target_fast/state_250 runs/price_assortment/2129_buffer-hold/state_450 runs/price_assortment/2129_stocked-hold/state_450 --repeats 8 --out experiment_results/price_search_factorial.json
if ($LASTEXITCODE) {throw 'price_search_factorial'}
```

Varmista nopeimmaksi osoittautuvan version kaikki päätökset vielä
erillisellä `audit_price_search`-ajolla sen omassa
`PYTHONPATH`-ympäristössä. Ei suoraa kirjaston vaihtoa olemassa
olevaan ajoon. Taloussääntöjä ei aseteta näillä nopeusvertailuilla.

### Tavoitetason pitomahdollisuus

Erillinen lisäkoe P, ei muuta kummankaan päähaaran todisteita tai
laskentapolkua. Varmista juuri yllä käytetty `buffer`-ympäristö ja
`runs/price_assortment`-lähteet. Kaksi ensimmäistä komentoa
suorittavat varsinaisen kokeen. Aloitustesti etenee kummankin
siemenen kanssa kierrokseen 50. Tarkista c41-täsmäys ennen jatkoa.
Jos 50 on jo ohitettu, älä yritä palata siihen: sama 500-komento
varmistaa välitulokset ja jatkaa viimeisestä ehjästä rajasta.
Aja vain puuttuvat osat, ei samanaikaisesti ajoaikamittausten kanssa.
Viimeinen komento toistaa 451–500 ja vertaa kaikkien
henkilöiden tavoitteen, oman tuotannon ja erien täytön.

```powershell
& $py -u -m scripts.run_assortment_pause --stop 50
if ($LASTEXITCODE) {throw 'run_assortment_pause'}
& $py -u -m scripts.run_assortment_pause --stop 500
if ($LASTEXITCODE) {throw 'run_assortment_pause'}
& $py -u -m scripts.check_price_assortment --folders runs/price_pause/2129_pause-hold runs/price_pause/2131_pause-hold --out experiment_results/price_check_pause.json
if ($LASTEXITCODE) {throw 'check_price_assortment'}
& $py -u -m scripts.price_pause_comparison --out experiment_results/price_pause_comparison.json
if ($LASTEXITCODE) {throw 'price_pause_comparison'}
```

`matched.json` varmistaa vertailuhaarojen lähtötaulukoiden yhtäläisyyden
uudelleenluonnissa ja sitoo täydentävän kokeen sen omiin ohjelmaversioihin.
`trial.json` ja `complete.json` säilyttävät tavallisen tilan, arkistot
ja toistoluvut. Kyse on kahdesta saman alun erottelukokeesta,
ei uusista riippumattomista siemenistä.

### Eräkirjanpidon tarkistus, 25.12.2026

Sama `buffer`-ympäristö, kahdeksan työntekijää. Käytä edellä mainittuja
alkuperäisten kokeiden tunnisteita. [Hylätty vähennyslasku](experiment_results/price_assortment_first_mismatch.json)
ei ole lupa pyöristää pientä negatiivista valmistusta nollaan.
Erillinen [toisto](scripts/price_lot_witness.py) varmistaa kaikki
päätökset 301–332. Uudessa mittauksessa varasto käydään läpi
tapahtumajärjestyksessä, myös täydennystuotanto ja hävikki ennen
myöhemmin vuorossa olevien kauppoja. Tarkistetaan tuotanto,
loppuvarasto, pilaantuminen ja työaika soluittain ilman toleranssia.
Uuden tarkistuksen historiat eivät käy entisen portin päälle
automaattisesti. Vanhan portin tarkiste on
`242fc5a057b54bdba51da4e2ca17d1b828a44bffadece82f90df4f6e0a0dbd43`
(`price_assortment_routes/30_2129_buffer-hold_prior_precision.json`).
Käytä uudessa toistossa tyhjää tuloshakemistoa tai samalla menetelmällä
tehtyjä tarkistettuja välituloksia. Älä nimeä vanhoja uusia vastaaviksi.

Suorita ensin edellisen osion `price_assortment_routes` 30 tuotteen
varmennus, neljä 100 tuotteen historiaa ja `price_assortment_delivery`.
Edellisen portin alkuperäisten erien tulos vaaditaan sellaisenaan,
mutta arvioi 30 tuotetta **myös** pelkän eteenpäinlaskennan avulla.
Alla toinen komento todentaa toistuvien toimitusten päiväykset, kolmas
tekee neljä uutta noin 200 kierroksen tapahtumatoistoa. Seuraava
komento on pelkkä tarkistus eikä muuta aineistoa. Ei kilpailevia ajoja.

```powershell
& $py -u -m scripts.price_lot_witness --out experiment_results/price_lot_witness.json
if ($LASTEXITCODE) {throw 'price_lot_witness'}
& $py -u -m scripts.price_assortment_links --out experiment_results/price_assortment_links
if ($LASTEXITCODE) {throw 'price_assortment_links'}
& $py -u -m scripts.price_assortment_recheck --out experiment_results/price_assortment_recheck.json
if ($LASTEXITCODE) {throw 'price_assortment_recheck'}
& $py -m pytest -q tests/test_price_lot_sources.py tests/test_price_assortment_recheck.py tests/test_price_assortment_links.py
```

`price_assortment_links --control` erillisellä tulosnimellä riittää
alkuperäisten lyhyiden reittien tarkistukseen. Päiväyksessä jokaisesta
toteumasta syntyy kaksi toimitusta, kumpikin omalle tuotteelleen.
Lähdettä ei merkitä myyjäksi eikä toista ostajaksi. Vuoroja ei
siirretä. Koko reitin päätelmät eivät ole agenttien näkyvissä.

### Eräsaldojen erillinen Rust-tarkistus, 25.12.

Suorita tämä käännös **ennen** yllä olevan valikoimavertailun
`price_assortment_routes`-komentoja, jos `tmp/price_precise.exe` ei jo
ole käytössä. Aiempi `tmp/price_chain.exe` jää koskematta. Tämä kääntää
ainoastaan erillisen tarkistimen eikä koske Rust-hakua tai asennusta.
Edellä alkuperäiseen erätarkistukseen vaadittavat `price_bound.exe` ja
`price_assembly.exe` pysyvät samoina. Portti 30/2129/A käyttää
alkuperäistä kirjanpitoa. Kaikki sadan tuotteen toimitukset ja
30 tuotteen lisätarkistus käyttävät uutta pyöristyksen erittelyä.
Ennen muutosta hyväksyttyjä toistoja säilytetään päätteellä
`_prior_balancing.json`. Edellinen sadan tuotteen tulos koskee vain
2129/A:ta. Nämä eivät ole ylimääräisiä riippumattomia otoksia.

```powershell
$rust="$env:USERPROFILE\.cargo\bin\rustc.exe"
$lab = 'tmp/price_lots25'
if ((Test-Path -LiteralPath $lab) -or (Test-Path -LiteralPath 'tmp/price_precise.exe')) {throw 'Use a fresh build directory or verify the existing binary'}
New-Item -ItemType Directory -Path $lab | Out-Null
Copy-Item -LiteralPath 'scripts/price_chain_ledger.rs' -Destination $lab
git apply --unidiff-zero --check -p2 --directory=$lab scripts/price_lot_rounding.patch
if ($LASTEXITCODE) {throw 'patch invalid'}
git apply --unidiff-zero -p2 --directory=$lab scripts/price_lot_rounding.patch
if ($LASTEXITCODE) {throw 'patch failed'}
& $rust --edition=2021 --test "$lab/price_chain_ledger.rs" -o "$lab/test_precise.exe"
if ($LASTEXITCODE) {throw 'compile failed'}
& "$lab/test_precise.exe"
if ($LASTEXITCODE) {throw 'test failed'}
& $rust --edition=2021 -O "$lab/price_chain_ledger.rs" -o "$lab/price_chain.exe"
if ($LASTEXITCODE) {throw 'release failed'}
Copy-Item -LiteralPath "$lab/price_chain.exe" -Destination 'tmp/price_precise.exe'
Get-FileHash -LiteralPath tmp/price_precise.exe
```

Tämän koneen kokeessa `price_precise.exe`:
`e82b11a8b5758cd43b92ba659b19c8321bde712af614aeee91de737db3010876`.
Lähdekoodin [muutos](scripts/price_lot_rounding.patch) sisältää
kolme uutta testiä. Käännöksen toistaminen ei takaa samaa binaaritarkistetta.
Uusissa käännöksissä pidä tuloshakemistot erillään.

Alkuperäinen pysähdys varastopuskurilla johtui jälkilaskennan
erärajasta. Ensimmäinen komento alla toistaa sen päivästä 301
ja edellyttää vanhaa `price_chain.exe`-ohjelmaa. Se ei ole tarpeen
jos [alkuperäisloki](experiment_results/price_parcel_first_mismatch.json)
on tallella. Toinen komento tekee yhden hyllyn toiston siitä.
Kolmas tarvitsee valmiit `price_assortment_recheck`-tulokset ja vanhan
`100_2129_buffer-hold_prior_balancing.json` -tiedoston.

```powershell
& $py -u -m scripts.price_parcel_probe --folder runs/price_assortment/2129_stocked-hold --out tmp/parcel_probe_check.json
if ($LASTEXITCODE) {throw 'parcel probe'}
& $py -u -m scripts.price_parcel_cell --out experiment_results/price_parcel_cell.json
if ($LASTEXITCODE) {throw 'parcel cell'}
& $py -u -m scripts.price_parcel_audit --out experiment_results/price_parcel_audit.json
if ($LASTEXITCODE) {throw 'parcel audit'}
```

Epäonnistunut ensimmäinen rajatesti edellytti kumulatiivista
pyöristysjäännöstä myös käänteisessä ottojärjestyksessä, jossa samat
laskutoimitukset kumoutuvat. Nyt tarkistetaan molemmissa tyhjä hylly,
mutta vain vanhimmat ensin -järjestyksessä testiaineistoon
kuuluva jäännös. Toinen testi ei päästä läpi edes yhden f64-askeleen
eroa varsinaisessa varastosaldossa. Kolmas hylkää 10⁻¹⁰ puuttuvan
erämäärän, kun sitä ei voi selittää laskutoimitusten pyöristyksillä.

### P:n jakelu ja tarkistukset

[Etukäteisraja](DISTRIBUTION_CHAINS.md#p-vertailun-jakeluehdot-ennen-kokeen-alkua-2512)
koskee tilannetta, jossa P:stä on saatu kaksi täydellistä
500 kierroksen koetta. A/V-verrokit tarkistetaan ensin erikseen.
Laskenta on jälkikäteistä; skripti ei muuta selitettävää ilmiötä.
Kaikilla tämän osion komentoriveillä sama tarkistettu erillinen
`buffer`-ympäristö, ei asennettua tuotantokirjastoa.

```powershell
& $py -m pytest -q tests/test_price_pause_routes.py
if ($LASTEXITCODE) {throw 'route decomposition'}
& $py -u -m scripts.price_pause_routes --controls-only --out experiment_results/price_pause_routes_control
if ($LASTEXITCODE) {throw 'original route controls'}
```

P:n vertailuajo, tarkistukset ja `price_pause_comparison` edellä.
Aja vasta niiden jälkeen. Seuraava lyhyt komento ei käynnistä uutta
koetta. Jos ehto ei toteudu, lopeta siihen.

```powershell
& $py -c @'
from pathlib import Path
from scripts.price_pause_routes import gate, read_study
cases, files = read_study(Path('experiment_results'))
tests = gate(cases)
print(tests)
if not any(x['check'] for x in tests.values()):
    raise SystemExit(1)
'@
if ($LASTEXITCODE) {throw 'No replay requested or inconsistent inputs'}
& $py -u -m scripts.price_assortment_routes --folders runs/price_pause/2129_pause-hold runs/price_pause/2131_pause-hold --out experiment_results/price_assortment_routes
if ($LASTEXITCODE) {throw 'P physical routes'}
& $py -u -m scripts.price_pause_routes --out experiment_results/price_pause_routes
if ($LASTEXITCODE) {throw 'P delivery summary'}
```

`price_pause_routes` käyttää samaa A/V-yhteishintaa kaikille kolmelle
haaralle. Sekä koekokonaisuuden että 451–500:n henkilötilitarkistuksen
valintojen ja kauppamäärien pitää vastata laskennallista toimitushistoriaa.
Luvut `contrasts` ovat osuuksia 0–1 tai niiden etumerkillisiä muutoksia,
eivät prosentteja. `change = within + mix`, pyöristyksiä lukuun
ottamatta. Pidä historialliset A/V-tiedostot ja niiden painot erillään.
Vertailutaulukon hinnoilla ei ole yhteyttä agenttien päätöksiin.

### Henkilöt ja kauppapäivät, kaksi erillistä raportointia

Julkaisun järjestys: uudelleenlaskettujen 30 tuotteen kokeiden
`price_assortment_recheck` (edellä) ja tarkistetut alkuperäiset
30 ja 100 tuotteen raportit. Sitten aja uusi yhteinen koostaminen.
Se ei simuloi. Se kirjoittaa `price_assortment.html`,
`price_assortment_chronology.json` sekä aineistot
`price_chronology_{delivery,panels,careers,groups,links}.csv`.
Vertailun ensimmäisen version HTML on erillisessä tiedostossa
`price_assortment_initial.html` (SHA-256
`cd6d41d3434e1b6f62ea82e9a942ee469d43e6d8d3e8e46e5e7ffbd2cd26a5a0`).
Älä korvaa alkuperäisiä taulukoita uudella versiolla. Uudesta
JSON-tiedostosta löytyvät myös alkuperäiset syötteet, tarkisteet
ja muutosrajaukset. Aja projektin juuresta käyttäen yllä olevaa
`buffer`-ympäristöä, 8 säiettä, Idle. Tarkistus ei lataa palveluita.

```powershell
& $py -u -m scripts.price_assortment_report --results experiment_results
if ($LASTEXITCODE) {throw 'chronological deliveries'}
node tests/price_assortment_smoke.cjs
if ($LASTEXITCODE) {throw 'assortment view'}
& $py -m pytest -q tests/test_price_sale_days.py tests/test_price_assortment_chronology.py tests/test_price_assortment_report.py tests/test_price_pause_routes.py
if ($LASTEXITCODE) {throw 'sale day and report tests'}
```

[Uusi rajaus](DISTRIBUTION_CHAINS.md#erien-ja-myyntipäivien-tarkistus-ennen-lisälaskentaa-2512)
on puolestaan oikea, raskas **uusinta** viimeisten 50 kierroksen
tallenteesta. Lähteenä 30:ssä vain kronologiset kirjanpidot
`price_assortment_forward`, sadassa `price_assortment_routes`.
Käytetään 450:n varastoa tuntemattomana avauseränä. Älä käytä
alun varastoa tältä pohjalta 451–475 suoritettuna tehtävänä.
Tarkista myös päätöshistoria ja 500:n tila. Samaan aikaan ei
ajeta nopeusmittauksia. Valmiit, lähteiltään täsmäävät yksittäiset
tulokset käytetään uudelleen. Uusinta ei tee uusia valintoja
raportin eräluokitusten perusteella.

```powershell
$ledgers = 'runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold'.Split(' ')
& $py -u -m scripts.price_sale_days --folders $ledgers
if ($LASTEXITCODE) {throw 'sale dates and volumes'}
& $py -u -m scripts.price_sale_day_summary --out experiment_results/price_sale_day_all --folders $ledgers
if ($LASTEXITCODE) {throw 'sale day panels'}
```

P-tulokset kelpaavat lisävertailuun vasta aiemman ehdollisen
reittitarkistuksen jälkeen. `prior_material_3` tunnistaa vähintään
kolme eri myyntipäivää, joina loppukäyttöön ylsi päivän
perustarpeen verran aiemmalla jaksolla. `both_material_3` edellyttää
samaa myös myöhemmin. Nimittäjä on koko myöhempi kyseisen tehtävän
määrä. `stable_external` suhteutetaan kaikkeen jäljitettyyn saman
jakson ulkoiseen kulutukseen. `identity=link` laskee vain saman
lähettäjän toimitukset samalle seuraavalle taholle. `equal` on
tuotekohtaisten osuuksien keskiarvo, ei suhdeluku kahdesta saman
painon saaneesta kokonaismäärästä. Tyhjä ehto ei ole nolla.

### Porraspäätös, toteutunut kulutus ja toistuva jakelu, 25.12.

P:n [ennakkoehto](DISTRIBUTION_CHAINS.md#p-vertailun-jakeluehdot-ennen-kokeen-alkua-2512)
täyttyi kummassakin parissa. Aineistona ovat tarkistetut kuusi
100 tuotteen ja neljä 30 tuotteen kokeilua. Aja tämä laajempi
sarja aiemman kahdeksan tapauksen sarjan **sijasta**, ei yhtä
aikaa. `$py`, `buffer` ja `tmp/price_precise.exe` kuten edellä.
Tuotannon hakukirjastoa ei asenneta tai korvata. Varsinaisen
uusinnan aikana myös henkilötilit lasketaan suoraan tilasta ja
virroista. Vertaa niitä täsmällisesti 451–500:n kumpaankin
25 kierroksen lohkoon. Tapahtumien, tilojen, erien ja henkilötilien
ehdot ovat erillisiä.

```powershell
& $py -m pytest -q tests/test_price_ladder.py tests/test_price_ladder_followup.py tests/test_price_sale_days.py tests/test_price_ladder_report.py
if ($LASTEXITCODE) {throw 'sales and actual targets'}
$folders = 'runs/price_ten/2129_buffer-hold runs/price_ten/2129_stocked-hold runs/price_ten/2131_buffer-hold runs/price_ten/2131_stocked-hold runs/price_assortment/2129_buffer-hold runs/price_assortment/2129_stocked-hold runs/price_assortment/2131_buffer-hold runs/price_assortment/2131_stocked-hold runs/price_pause/2129_pause-hold runs/price_pause/2131_pause-hold'.Split(' ')
& $py -u -m scripts.price_sale_days --folders $folders
if ($LASTEXITCODE) {throw 'replay / signed household history'}
& $py -u -m scripts.price_sale_day_summary --out experiment_results/price_sale_day_apv --folders $folders
if ($LASTEXITCODE) {throw 'physical flow comparisons'}
& $py -u -m scripts.price_ladder_report --out experiment_results/price_ladder
if ($LASTEXITCODE) {throw 'target comparison'}
node tests/price_ladder_smoke.cjs
if ($LASTEXITCODE) {throw 'target viewer'}
```

Keskeytyksen jälkeen sama `price_sale_days` tarkistaa jo valmistuneet
tiedostot ja jatkaa ensimmäisestä puuttuvasta tapauksesta. Pidä
havaitsijoiden skriptit ja kirjastot samoina. Eri tarkisteella
ei jatketa saman tuloksen päälle. Kymmenen tapauksen valmistuttua
kooste, raportti sekä näkymätesti eivät enää uusinna taloutta.
Suppea `price_sale_day_all` tarkoittaa vain A/V-kontrolleja,
`price_sale_day_apv` sisältää myös P:n. P:n 30 tuotteen haaraa
ei ole eikä sellaista täydennetä laskennallisesti.

`price_ladder.json` sisältää taulukot ja lähdeviitteet,
`price_ladder.csv` kaikki 3 × 3 -varjovalinnat yhdeksälle
osajoukolle ja `price_sale_day_apv.csv` jäljitettävät määräsuhteet.
Paikallisen HTML:n vientipainike käyttää näkymässä olevia
valintoja, merkitsee puuttuvat luvut tyhjiksi ja vie osuudet
0–1-asteikolla sekä kaavion kaikki pisteet. Suoraan skripteistä
syntyvät CSV:t ovat pilkkueroteltuja pisteen desimaalierottimella.
Näkymävienti käyttää puolipistettä ja desimaalipilkkua.

### Uudet jaksot 501–550, erillinen keräilyseuranta

[Otos ja pääkriteeri](DISTRIBUTION_CHAINS.md#ennakkorajaus-jatkuuko-keräilysuhde-vielä-uusissa-erissä).
Vasta kun `price_sale_day_apv` on kokonaan tarkistettu. Älä korvaa
vanhan ajon tiedostoja, sillä alkuperäisiin päätöksiin verrataan
ennen jokaista lisäjaksoa.

```powershell
& $py -m pytest -q tests/test_price_sale_days.py tests/test_price_relationships.py
if ($LASTEXITCODE) {throw 'relationship unit tests'}
& $py -u -m scripts.price_relationships --out runs/price_relationships
if ($LASTEXITCODE) {throw 'role follow-up'}
```

Henkilöiden ja tilan kello käy koko ajan normaalisti 451–550.
Jälkimmäisen puoliskon pelkkä eräkirjaus käyttää samoja suhteellisia
päiviä kuin ensimmäinen (+50 vain todelliseen päivään muunnettaessa).
Jokaisen 25 kierroksen mittari vaatii saman ikkunan tuotannon ja
kulutuksen. Vanhaa erää ei muuteta uudeksi eikä 500:n varastoa nollata.
Raportissa `joint` vaatii myös samat päivät. Sen määräksi ei lasketa
kahden päällekkäisen kirjan summia eikä niistä muodostettua tekaistua erää.
Jäljitysten volyymit ovat erilliset. Sekä 525 että 550 tallennetaan.
Jälkimmäinen jakso toistetaan lähtien 525:stä ja verrataan päätöksiä,
raporttia ja 550:n tallennetta. `results.json` tarkoittaa kokonaan
valmistunutta ja tarkistettua tapausta; keskeytyksessä viimeinen
keskeneräinen tapaus aloitetaan 450:stä uudelleen. Pääyhteenveto
on `experiment_results/price_relationships.json`.

### Väestö ja valikoima, 24 taloutta

[Etukäteisraja](PRIVATE_BUDGET_CHECKS.md#erotetaan-väestön-koko-ja-valikoima-ennen-täydennyskokeita).
Sama erillinen `buffer`-ympäristö, kahdeksan työntekijää, Idle.
Varmista ensin 16 aiempaa kokonaissarjaa ja niiden tarkisteet.
Jos jokin puuttuu, älä tulkitse osajoukkoa tasapainoiseksi kokeeksi.
Vain kahdeksasta puuttuvasta sarjasta lasketaan uusia päätöksiä.

```powershell
& $py -m pytest -q tests/test_price_grid.py
if ($LASTEXITCODE) {throw 'grid unit tests'}
& $py -u -m scripts.price_grid_analysis --out experiment_results/price_grid_controls --originals-only
if ($LASTEXITCODE) {throw 'unmatched controls'}
foreach ($m in 30,100) {
    & $py -u -m scripts.run_price_grid --goods $m --stop 50
    if ($LASTEXITCODE) {throw 'trial or checkpoint gate'}
}
foreach ($m in 30,100) {
    & $py -u -m scripts.run_price_grid --goods $m --stop 500
    if ($LASTEXITCODE) {throw 'incomplete trajectory'}
}
& $py -u -m scripts.price_grid_analysis --out experiment_results/price_grid
if ($LASTEXITCODE) {throw 'scale analysis'}
```

Jos tuloshakemisto on jo yli 50 kierroksessa, käytä kyseisen
lajimäärän osalta vain jälkimmäistä komentoa (`--stop 500`).
Se varmistaa myös aiemman 50:n hyväksynnän. `checked_50.json` ja
`checked_500.json` ovat varmennusrajoja, eivät kilpailevia ajoja.
Viimeisen 50 kierroksen päätökset rekonstruoidaan keskeytyksessä
tallenteesta 450 ja jo julkaistuista lohkoista. `price_grid.json` ja
`price_grid.csv` eivät muuta kymmenen talouden jakeluraportin
otosta. Vanhoista pienemmistä ajoista ei ole kaikkia samoja
henkilötilin lisäkenttiä. Puuttuva tieto ei merkitse nollaa.

### Täydentyikö oma varasto ja jatkuiko toimitussuhde?

V-vertailu lukee henkilötilit, 451–500:n tarkisteet ja kirjaukset
ennen havaittua korotusta. Ei rinnakkaista mittausta.
[Ennakkorajaus](PRIVATE_BUDGET_CHECKS.md#ennakkorajaus-kannattaako-muistaa-täydentyikö-varasto).

```powershell
& $py -m pytest -q tests/test_price_shelf_memory.py tests/test_price_ladder.py tests/test_price_ladder_followup.py tests/test_price_grid.py
if ($LASTEXITCODE) {throw 'private observations'}
& $py -u -m scripts.price_shelf_memory --out experiment_results/price_shelf_memory
if ($LASTEXITCODE) {throw 'stock replenishment forecast'}
```

Älä käytä koetta uuden simulaation syötteenä. Vertailu tekee neljä
tarkistettua uusintaa V:n alkuperäisistä 450-tallenteista.
Vain saman henkilön neljä vuoroväliä vanha ja nykyinen varasto;
myöhäisempiä tapahtumia tarvitaan vasta päätelmän tarkistamiseen.
CSV:n `time_drain` on kahden lisätiedon yhdessä tuoma muutos
verrattuna `time`-ennusteeseen. Muiden muutosten vertailutaso on
`work` (aiempi elintaso ja nykyisen ehdotuksen työmäärä).
Pienempi neliövirhe on parempi. Tyhjä arvo ei tarkoita nollaa.

Aiemmin kuvattu `scripts.price_relationships` lukee lisäksi
tuttavalistat hetkellä 500 ja kierrosten 501–550 jälkeen.
`network` kertoo alkuperäisen suunnatun suhteen listat molempiin
suuntiin. Ostaja ja myyjä on tässä nimetty yhden tavaran suunnan
mukaan; vaihtokaupalle kokonaisuutena ei aseteta suuntaa.
`joint` vaatii molemmilta eräkirjoilta samat päivät.
Tämän raportin 501–550 ei jatka hyllyvertailun aineistoa.

### Täysikokoisen läpäisykokeen jatkaminen

[Suunnitelma ja ajoituksen rajat](PRICE_SEARCH_PERFORMANCE.md#pitkän-nopeusvertailun-tarkistukset-ennen-jatkoa).
Käytä alun `buffer`-ympäristöä, myös jos viimeisin erillistesti
käytti muuta. Ensimmäisen 250 jakson jälkeen, esimerkkirivi
nimenomaan 250:stä 500:aan. **Älä** toista jo tehtyä jatkoa.
Valitse muutoin seuraava aloitus- ja lopetuskierros sekä uusi
ajanottotiedoston nimi. Tee `_500`-tyyppiset arkisto-otteet
mittaus- ja koontitiedostoista vasta kun molemmat vaiheet valmistuivat
ja ennen seuraavaa jatkoa. Esimerkiksi 500:n varsinainen tila
on erikseen `state_500`, lokit ovat täyden ajoaineiston alkua.
Aiemmat otteet eivät viittaa uusiin lyhennettyihin lokitiedostoihin.

```powershell
& $py -m pytest -q tests/test_price_timed_resume.py tests/test_price_scale_panel.py
if ($LASTEXITCODE) {throw 'timer or report tests'}
& $py -u -m scripts.price_timed_resume --after 250 --stop 500 --out experiment_results/price_wait_250_500.json
if ($LASTEXITCODE) {throw 'resume or timing'}
& $py -u -m scripts.price_scale_panel --current experiment_results/price_target_fast.json --previous experiment_results/price_target_retail.json --out experiment_results/price_target_fast_panel.json
if ($LASTEXITCODE) {throw 'report or shared prefix'}
```

Jos tulostiedosto on jo olemassa, jatkoa ei käynnistetä samalla
nimellä. Uudempi tila voi silti olla levyllä, jos prosessi
päättyi kesken edellisen työvaiheen. Tarkista lokit ja jatkotila
ennen jokaista käynnistystä. Keskeytyneen jatkon puuttuvaa
odotusaikaa ei voi päätellä pelkistä kierrosriveistä. Katso aiempi
`--recover`-ohje. Mittaustyökalu ei yritä ohittaa rikkoutunutta
tarkistusta.

### Mittakaava ja työnjako

Yllä tarkistettu `buffer`-ympäristö. Vasta kun kaikkien 24 talouden
kooste, neljä toimitussuhteiden jatkoa ja neljä varastomuistin
uusintaa ovat olemassa. [Paikallinen raportti](experiment_results/price_grid.html)
sisältää luvut eikä avattaessa tarvitse palvelinta. Julkaisu
tarkistaa aiempien yhteenvetojen lähtötiedot. Nykyisessä versiossa
tee myös [toimittajaseuranta](#toimittajien-ja-tehtävien-vaihtuminen) ensin.

```powershell
& $py -u -m scripts.price_grid_report --results experiment_results
if ($LASTEXITCODE) {throw 'grid and delivery report'}
node tests/price_grid_smoke.cjs
if ($LASTEXITCODE) {throw 'report controls'}
```

[Raportin tarkisteet](experiment_results/price_grid_report.json).
Vartioitava rajaus: tämä ei liitä 30 tuotteen jakelutietoja
kuvitelluksi 100 tuotteen jatkoksi. Pysyvyyden henkilöparit
ovat vain 10 000 / 30 / 100, A ja V, eivät uudet taloudet.

### Tarkennus toimitussuhteista

[Aiemman asiakaskunnan vertailu](DISTRIBUTION_CHAINS.md#vertailurajaus-ennen-aiempien-asiakkaiden-tarkistusta).
Käytä jo varmennettuja toimitussuhteita ja `price_precise.exe`:ä.
Kaikki kahdeksan 50 kierroksen jaksoa toistetaan muuttamatta
lähtöaineistoja. Älä käynnistä samanaikaisesti nopeusmittauksen kanssa.

```powershell
& $py -m pytest -q tests/test_price_customer_match.py tests/test_price_relationships.py
if ($LASTEXITCODE) {throw 'customer controls'}
& $py -u -m scripts.price_customer_match --results experiment_results
if ($LASTEXITCODE) {throw 'customer identities'}
```

`price_customer_match` tarkistaa vain tasapainoiset
mittausikkunat. Osatuloksia voi käyttää uudelleen saman
sopivan aineiston ja saman tarkistuskoodin kanssa. `expected` =
odotettu määrä merkintöjä sekoitettaessa, `control_rate` =
vertailuasiakkaiden riski samoilla painoilla kuin aiemmilla
rooliasiakkailla, `support` = aiemman tehtävän täyttäneet
suhteet niissä ryhmissä, joissa lopputulos vaihtelee.
Toistuvien päivien laskennassa käytetään varsinaisia kauppapäiviä,
ei päiviä jolloin aiemmin ostettua tavaraa on kulutettu.

### Ennusteen siirto myöhemmälle jaksolle

[Rajaus](PRIVATE_BUDGET_CHECKS.md#ennusteen-tarkistus-myöhemmässä-ajassa-rajaus-ennen-laskentaa).
Käytä alun `buffer`-ympäristöä. Edellyttää alkuperäistä
varastomuistia ja tarkistettua toimitussuhteiden seurantaa.
Tämä komento on erillinen tutkimus eikä jatka käyttöliittymän ajoa.

```powershell
& $py -m pytest -q tests/test_price_shelf_future.py tests/test_price_shelf_memory.py
if ($LASTEXITCODE) {throw 'prospective test design'}
& $py -u -m scripts.price_shelf_future --results experiment_results
if ($LASTEXITCODE) {throw 'inventory forecast replay or test'}
```

Kummassakin valikoimassa 451–500 on uusinta, jonka pitää palauttaa
aiemmat varoitusluvut, henkilötilit, yritykset, kaupat ja tila.
30 lajin 501–550 on jo tehty toimitusseurannassa, joten lokit ja
molemmat tilat tarkistetaan, ei kirjoiteta. 100 lajilla vastaava
50 kierroksen jatko kirjoitetaan omaan `runs/price_shelf_future`
-kansioon. Kierrokset 526–550 tarkistetaan myös 525:n tallenteesta.
Jos jatko on jo olemassa, myös päivittäisiä päätöstarkisteita ja
mittareita verrataan aiempaan samaan jatkoon. Erillistä uusintaa
ei lasketa lisähavainnoksi.

Tuloksissa `training=other` tarkoittaa opetusta toisen siemenen
ennen kierrosta 500 tapahtuneilla korotuksilla saman tuotevalikoiman
sisällä. `same` on rinnakkaistarkistus samalla siemenellä.
`sample=first,event=lost,flag=drain_10` on päävertailu.
`delta` on ennusteen neliövirheen muutos, ei osuuden muutos.
`time_drain`-vertailu käyttää aikaehtoa vertailutasonaan;
muiden varoitusten vertailutaso on lähtötaso ja työn tarve.

### Vanhojen toimitussuhteiden varastotase

Sama ympäristö ja alkuperäiset lokit kuin ostajavertailussa.
Käynnistä vasta sen jälkeen, ei samaan aikaan nopeusmittauksen kanssa.
[Ennakkorajaus](DISTRIBUTION_CHAINS.md#ennen-jatkoerittelyä-purkaako-välittäjä-varastoaan).

```powershell
& $py -m pytest -q tests/test_price_drawdown.py tests/test_price_customer_match.py tests/test_price_relationships.py
if ($LASTEXITCODE) {throw 'physical accounts'}
& $py -u -m scripts.price_drawdown --results experiment_results
if ($LASTEXITCODE) {throw 'previous buyer inventory'}
```

`price_drawdown` viittaa tässä **varaston** käyttöön, ei markkinan
laskusuhdanteeseen. `reason` laskee suhdekohtaisia havaintoja,
`buyers` eri vastaanottajia saman tuotteen sisällä. `above` =
avausvarasto yli kirjattuna olevan perusrajan; likviditeettitavoite
voi nostaa erillistä ostorajaa. `outgoing` sisältää
`friction`-erän. Taseessa sitä ei vähennetä toista kertaa.

### Pitkän nopeusvertailun erillinen tavaratarkistus

Sama alun `buffer`-käynnistysympäristö. Käytä 250:n jälkeen
alla näkyvää ensimmäistä komentoa, myöhemmin vastaavalla tavalla
säilytettyjä alkutiloja ja yksilöllisiä tulosnimiä. Tee vertailut
silloin kun alkuperäinen mittaus ei kirjoita tiedostoihin.

```powershell
& $py -m pytest -q tests/test_price_target_material.py
if ($LASTEXITCODE) {throw 'material accounting'}
& $py -u -m scripts.price_target_material --starts 100 200 250 --out experiment_results/price_target_material_250.json
if ($LASTEXITCODE) {throw 'branch or consumption mismatch'}
```

Kun pisin etappi on myös viimeinen säilytetty **lähtötila**,
sitä seuraava yksittäinen kierros on erillinen tarkistus, ei enää
osa ajastettua historiaa. Myöhemmin mahdollisesti syntyvää
ajastettua mittaririviä verrataan tähän. 101:n ja 201:n aiemmin
tarkistettuja hakuja ei lasketa mukaan toiseen kertaan. Tarkistuksen
pienet jäännökset koskevat vanhaa suhteellista kulutusta, eivät
erikseen mitattuja A-, P- ja V-vaihtoehtoja.

### Tarkistettu aikajana ja pitkä jatko

[Koonti](scripts/price_verified.py). Älä käynnistä uutta ajoa
pelkän vanhan ohjeen perusteella. Lue ensin `price_target_fast.json`,
siihen liitetty kansio ja kokeen tilanne. Järjestys jokaisella rajalla:

1. Tarkista mittaus, aikaloki ja koonti alkuperäiseen 50 kierrokseen
   asti. Viimeisen 100 keskimäärin enintään 10 sekuntia, 100 paikkaa
   täynnä kierroksesta 101, ei muutoksia asetuksissa eikä tuotantokirjastoon.
2. Ota kokeen ja sen koonnin JSON-otteet **ennen** jatkoa.
   Esimerkiksi kierroksella 500 `price_target_fast_500.json` ja
   `price_target_fast_500_panel.json`. Nimissä ei ole pyöristysvaraa.
   Vertaile SHA256-tiivisteet alkuperäisiin tiedostoihin.
   `keep` kattaa vain 1 000:een saakka. 2 000:n ja 3 000:n kohdalla
   tallenna nykyinen päätepiste kerran `--archive-terminal`-toiminnolla
   (vain silloin, jos vastaava tila ei ole jo tallessa).
3. Tarkista täysi haku ja tavaratase käyttämällä `--starts 500`,
   tulos `experiment_results/price_target_material_500.json`, ja
   vastaavasti 1 000, 2 000 ja 3 000. 250:n kohdalla ensimmäinen
   aineisto sisältää myös 100 ja 200 kuten yllä. Tapahtumat 501 jne.
   ovat erillisiä tarkistuksia, kunnes kyseisen vaiheen alkuperäinen
   loki kattaa ne.
4. Yhdistä aineisto. Varmista, että viimeisin tarkistus toteutuu
   eikä päivämäärissä tai jatkolokeissa ole ristiriitaa.

```powershell
& $py -m pytest -q tests/test_price_verified.py tests/test_price_timed_resume.py tests/test_price_scale_panel.py
if ($LASTEXITCODE) {throw 'timeline tests'}
# Only for an unarchived, unscheduled endpoint, before the final material check:
# & $py -u -m scripts.price_verified --archive-terminal
& $py -u -m scripts.price_verified --results experiment_results
if ($LASTEXITCODE) {throw 'timeline or prefix consistency'}
```

Aikasarjan lasku tarkoittaa tässä kymmenen kierroksen erillisten
jaksojen huippua seuraavaa pohjaa ennen paluuta huippuun; jos ei
palattu, havainto jää avoimeksi. Ei sisäkkäisiä laskuja eikä
ensimmäisiä sataa kierrosta. Myös viiden ja 20 kierroksen kaikki
mahdolliset alkusiirrot. Päivämediaaneista laskettu jaksokeskiarvo
ei ole sama asia kuin henkilötason jaksokeskiarvojen mediaani.

### Keräilijä, valmistaja ja asiakas 451–550

Käytä alun **buffer**-ympäristöä, kahdeksaa työntekijää ja
Idle-prioriteettia. Sama binääri kaikille neljälle V-taloudelle.
Vaatimukset: 451–500:n myyntipäivät, 30 lajin toimitusjatko,
asiakastarkistus, varastotase ja molemmilla lajimäärillä
[ennusteen siirto](#ennusteen-siirto-myöhemmälle-jaksolle).
Skripti **ei** pidennä taloushistoriaa. Uusinnat vievät aikaa,
koska tallennettu tunniste ei yksin kerro, minkä tuottajan
tavara kulki kenen kautta. Ei muita mittauksia samaan aikaan.

```powershell
& $py -m pytest -q tests/test_price_sourcing.py tests/test_price_grid_report.py tests/test_price_shelf_future.py tests/test_price_drawdown.py tests/test_price_customer_match.py tests/test_price_shelf_memory.py tests/test_price_relationships.py
if ($LASTEXITCODE) {throw 'timeline, stock or relationship tests'}
& $py -u -m scripts.price_sourcing --results experiment_results
if ($LASTEXITCODE) {throw 'history, timestamps, product days or continuity'}
# Continue with price_supplier_days and price_supplier_switch before publication.
```

[Uusi koonti](experiment_results/price_grid.html) korvaa saman
nimisen aiemman HTML-koonnin. Avautuu paikallisesti, ei erillistä
palvelinta. Viimeiset osiot koskevat **osa-aineistoa**, eivät 24
uutta lisäajoa. Aiempi raporttiohje yksin ei enää riitä. Erilliset
tarkisteet [price_grid_report.json](experiment_results/price_grid_report.json)
ja [price_sourcing.json](experiment_results/price_sourcing.json).
Jälkimmäisen rinnalla CSV:tä varten kentät:

- `origin`, `future`, `continued`, `entrants`: sama toimija ja tavara;
  vähintään valittu määrä merkittäviä saanto- ja luovutuspäiviä.
- `same_supplier`, `same_customer`, `both`, `route`: jatkajien sisäkkäiset
  tai leikkaavat alajoukot. `both` ei vielä edellytä samaa reittiä.
  `neither` tarkoittaa, ettei kummallakaan puolella ole yksittäistä
  kaikkiin jaksoihin riittävää suhdetta. Yksittäisiä siirtoja
  vanhojen kumppanien kanssa voi silti olla.
- `sources`, `buyers`, `paths` laskevat **yhteyksiä tai kolmikoita**,
  eivät toimijoita. `*_left` = näistä jokaisessa osajaksossa jatkaneet,
  `*_later` = kahdessa viimeisessä osajaksossa täyttyneet.
  `shared` tarkoittaa g0–g29, ei samojen henkilöiden seurantaa
  eri talouksien välillä. `all` ja `shared` ovat 30 lajilla samat.
- Ryhmätiedot CSV:ssä, yksittäiset lajit JSON:ssa. Myös maksuina
  annetut erät ovat mukana. Raportti ei tunnista vaihdolle yhtä
  yhteistä myynnin suuntaa eikä väitä tunnistavansa kaikkia aikomuksia.

Valmiin talouden välitiedosto on `experiment_results/price_sourcing/`
-kansiossa. Yksittäinen ajo keskeytyessään uusitaan alusta. Vanhoja
tuloksia ei saa korvata ristiriitaisen aineiston perusteella.
Väliaikaiset tavarakirjat ja tuotekohtaiset aikataulut puretaan
uuden prosessin omaan tilapäiskansioon, ei aiempien ajojen päälle.

### Tarkistetun nopeusajon aikajana

Aja heti `price_verified`-tarkistuksen jälkeen, ennen seuraavaa
jatkoa. Ei simulaation uudelleenlaskentaa. Tiedosto syntyy vain
viimeisimmän valmiin, arkistoidun etapin nimellä. Vanhempien
raporttien selaaminen ei edellytä vanhojen lokien palautusta.

```powershell
& $py -m pytest -q tests/test_price_timeline.py tests/test_price_verified.py tests/test_price_timed_resume.py tests/test_price_scale_panel.py
if ($LASTEXITCODE) {throw 'timeline tests'}
& $py -u -m scripts.price_timeline --results experiment_results
if ($LASTEXITCODE) {throw 'missing, old or inconsistent sources'}
$n = (Get-Content -Raw experiment_results/price_target_fast.json | ConvertFrom-Json).periods
node tests/price_timeline_smoke.cjs $n
if ($LASTEXITCODE) {throw 'timeline display or evidence'}
```

[Esimerkki 250 kierroksesta](experiment_results/price_timeline_250.html).
HTML on itsenäinen. CSV:ssä on yksi rivi kutakin ajastettua
kierrosta kohti. JSON tallentaa taulukon, raportin ja niiden
lähteiden tarkisteet. Nimessä `price_timeline_N` on mitatun
osuuden todellinen pituus, ei yksittäisen tarkistusajon numero.
Kaikki jatkot mitataan alkuperäisellä binäärillä, ei eristetyllä
neljän vaihtoehdon nopeuskokeen ehdokkaalla. Nopeusraporttia ei
pidä tulkita koko suhdannehistorian oikeellisuustodistukseksi.

### Neljän hakuversion vahvistus ja kuuden tilan koonti

Samassa ympäristössä kuin [ensimmäisessä sarjassa](#neljän-hakuversion-koe).
Sarja on valmis, komennot ovat toistoa varten. Älä korvaa alkuperäisiä
tuloksia uusilla mittauksilla. Tarvitaan myös päävertailun tallenteet
250 ja 500, ensimmäinen neljän hakuversion sarja sekä
`price_target_material_250.json`, `price_target_material_500.json`
ja `price_audit_combo_hot.json`. Komennot olettavat arkistoidut
nimet vastaavassa erillisessä mittauskopiossa. Ei kahta samanaikaisesti.

```powershell
& $py -u -m scripts.price_search_factorial --checkpoints runs/price_target_fast/state_500 runs/price_assortment/2131_buffer-hold/state_450 runs/price_assortment/2131_stocked-hold/state_450 --repeats 8 --out experiment_results/price_search_factorial_b.json
if ($LASTEXITCODE) {throw 'price_search_factorial_b'}
$before=$env:PYTHONPATH
try {
    $env:PYTHONPATH="$PWD\tmp\combo_native;$PWD\src"
    $combo="tmp/combo_native/_legacy_native_search/_legacy_native_search.pyd"
    $sha=(Get-Content -Raw experiment_results/price_search_screen.json | ConvertFrom-Json).tests.combo.binary
    if ((Get-FileHash $combo).Hash -ne $sha) {throw 'Wrong combination binary'}
    & $py -u -m scripts.audit_price_search --cycles 1 --workers 8 --checkpoints runs/price_assortment/2129_buffer-hold/state_450 runs/price_assortment/2129_stocked-hold/state_450 --out experiment_results/price_audit_combo_100_2129.json
    if ($LASTEXITCODE) {throw 'first seed audit'}
    & $py -u -m scripts.audit_price_search --cycles 1 --workers 8 --checkpoints runs/price_assortment/2131_buffer-hold/state_450 runs/price_assortment/2131_stocked-hold/state_450 runs/price_target_fast/state_500 --out experiment_results/price_audit_combo_100_2131.json
    if ($LASTEXITCODE) {throw 'second seed audit'}
} finally {
    $env:PYTHONPATH=$before
}
& $py -m pytest -q tests/test_price_search_factorial.py tests/test_price_search_checks.py
if ($LASTEXITCODE) {throw 'search tests'}
& $py -u -m scripts.price_search_checks --results experiment_results
if ($LASTEXITCODE) {throw 'configuration, identity, timing or trace mismatch'}
```

[Raportti](PRICE_SEARCH_PERFORMANCE.md#neljä-hakua-kuudessa-lähtötilassa-26122026)
koskee askeleen laskentaa, ei erillistä raportointia ja tiedostojen
kirjoitusta. Koonti tarkistaa mittausympäristön, lähtötilojen
tunnisteet, järjestyksen, asetukset ja erilliset jälkitarkistukset,
eikä lisää samoja kierroksia useana tilastohavaintona.

### Hankintasuhteet ja tarjonta

Lähtökohtana [tavarapäivien tunnistus](#keräilijä-valmistaja-ja-asiakas-451550),
30 ja 100 tuotteen 500 kierroksen historiat sekä
[verkostotilannekuvat](experiment_results/price_assortment_access_states.json).
Ei uutta simulaatiota. Aloita alkuperäisillä tiedostoilla
työpuun juuressa:

```powershell
& $py -m pytest -q tests/test_price_sourcing_scale.py tests/test_price_sourcing.py
if ($LASTEXITCODE) {throw 'demand, contact or destination checks'}
& $py -m scripts.price_sourcing_scale --results experiment_results
if ($LASTEXITCODE) {throw 'scale or history mismatch'}
```

[CSV](experiment_results/price_sourcing_scale.csv): yksi tuote,
siemen ja valikoima, viisi kirjanpito- ja päivärajayhdistelmää.
[Siementen välinen testi](experiment_results/price_sourcing_scale.json):
testisiemen on avaimena. `paired` on laaja miinus suppea, vain
yhteiset tuotteet joilla kummassakin havainto. `small` ja `large`
ovat talouden sisäisiä tasoja. Tasosarjan `higher` tarkoittaa
nollaa suurempaa havaintoa, ei tuotekohtaista muutosta.
`less_available` on suunnan apulaskuri vain muutoksille
`effective`, `offers`, `contacts` ja `random`. `advantage`-sarjassa
positiivinen muutos tarkoittaa suurempaa suhteellista yliedustusta.

## Toimittajien ja tehtävien vaihtuminen

Sama `buffer_native`-ympäristö ja `tmp/price_precise.exe` kuin
keräilyssä. Edellyttää alkuperäisiä jatkotiloja, tapahtumien
tunnisteita ja `price_sourcing.json`-aineistoa. Kaikki vaiheet
peräkkäin. Julkaise yhteinen HTML vasta lopuksi, ei heti keräilyn
jälkeen. Vanhat raporttiversiot eivät vaadi muuttamaan alkuperäisiä
tapahtumia. Käytä työtilan juuressa yllä kuvattua ympäristöä.

```powershell
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_supplier_days.py tests/test_price_supplier_switch.py tests/test_price_grid_report.py
if ($LASTEXITCODE) {throw 'date, contact or denominator failure'}
foreach ($m in 30,100) {
    foreach ($s in 2129,2131) {
        & $py -u -m scripts.price_supplier_days --goods $m --seed $s --results experiment_results
        if ($LASTEXITCODE) {throw "upstream trace: $m $s"}
    }
}
& $py -u -m scripts.price_supplier_switch --results experiment_results
if ($LASTEXITCODE) {throw 'unverified original days or altered relationships'}
& $py -u -m scripts.price_grid_report --results experiment_results
if ($LASTEXITCODE) {throw 'unreconciled chapters'}
node tests/price_grid_smoke.cjs
if ($LASTEXITCODE) {throw 'report totals or navigation'}
```

- Ensimmäinen vaihe uusii 451–500 ja 501–550, tarkistaa kummankin
  aiempaa historiaa vasten ja säilyttää päivät sekä
  tarkisteet `runs/price_supplier_days/<m>_<s>/`-kansiossa.
  Valmis sama arkisto käytetään uudelleen. Säilytä myös `complete.json`.
  Puuttuva tai väärällä versiolla tehty aineisto ei kelpaa seurantaan.
- [Tuotteet CSV](experiment_results/price_supplier_switch.csv):
  `joint_3` on pääraja. `people` vaatii myös riittävän monta päivää
  seuraavalle välittäjälle. `links` lasketaan tuottajan toimitusten
  perusteella. `lost` on tästä jälkimmäisestä joukosta. Eri
  luokituksia (kumppanien muut suhteet, kontakti ja lyhyt reitti)
  ei lasketa toisiinsa.
- [Koonti JSON](experiment_results/price_supplier_switch.json):
  ryhmät ja tuoterivit siemenittäin. [Lukunäkymä](experiment_results/price_grid.html#upstream)
  ei tarvitse palvelinta tai työtilan natiivikirjastoa.
  Avattaessa verkon kautta tiedostolinkit vaativat saman hakemiston.

## Kahden itsenäisen hakutoteutuksen jatkotesti

Vain alkuperäiset erilliskoosteet. Edellyttää `price_search_checks.json`,
alkuperäisten palojen tarkisteita, 450:n ja 500:n tiloja ja
`price_target_fast_500.json`-tilannekuvaa (ei ylikirjoitusta).
Molemmat käynnistyvät omasta kopiostaan. Ohjelma tarkistaa polut ja
tunnisteet eikä asenna kirjastoa. `trace` aina ennen `timed`-vaihetta.

```powershell
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_PRICE_LIVE='1'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_search_continuity.py tests/test_price_search_checks.py tests/test_price_search_factorial.py
if ($LASTEXITCODE) {throw 'paired comparison tests'}
& $py -u -m scripts.price_search_continuity --mode trace --results experiment_results
if ($LASTEXITCODE) {throw 'first different basket or invalid trace'}
& $py -u -m scripts.price_search_continuity --mode timed --results experiment_results
if ($LASTEXITCODE) {throw 'serial replay or timing'}
```

Valmiit parit tarkistetaan, ei ajeta salaa uudelleen. Ohjelman
onnistunut loppuminen tarkoittaa aineiston tarkistusta, ei vielä
nopeutuskriteerin täyttymistä. `all` sisältää kaikki 50 paria,
`saved` vain 10 tallentavaa ja `usual` muut 40. `ratio` on
kontrollin ajan suhde ehdokkaan aikaan parien mediaanina, `ratio_total`
sama summista. `passed` vaatii voittamisen vähintään kolmessa parissa
neljästä, suhteen mediaanin hyödyn yli 2 % ja yli mediaanipoikkeaman
sekä hyötyä molempien suoritusjärjestysten mediaaneissa. Ei muita
CPU- tai GPU-mittauksia yhtä aikaa.

## Todelliset toimitukset, kulutus ja suhdanteet

Aja työtilan juuressa. Tarvitaan yllä kuvatut `buffer_native`- ja
`combo_native`-koosteet sekä aineiston alkuperäiset lokit.
Älä asenna kumpaakaan järjestelmään. `buffer_native` viittaa
kirjastoon, ei taloussääntöön. Koskee tässä olevaa tutkimuskopiota.
Mitään seuraavista ei tarvita valmiin HTML-tiedoston katsomiseen.

```powershell
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH="$PWD\tmp\buffer_native;$PWD\src"
$env:RAYON_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='1'
$env:EM_PRICE_LIVE='1'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
(Get-Process -Id $PID).PriorityClass='Idle'
& $py -m pytest -q -o 'pythonpath=tmp/buffer_native src' tests/test_price_household_accounts.py tests/test_price_supplier_activity.py tests/test_price_local_cycles.py tests/test_price_local_receipts.py tests/test_price_local_money.py tests/test_price_local_view.py tests/test_price_search_workers.py
if ($LASTEXITCODE) {throw 'accounting or measurement regression'}
node tests/price_local_view_smoke.cjs --fixture
if ($LASTEXITCODE) {throw 'view controls'}
```

**Riippumattomat tarkistukset.** Ei uusia talouspolkuja. Eri
tuotemäärän ja säännön aineistoja ei yhdistetä. Suorita vain
haluamasi vaiheet ja aina peräkkäin.

```powershell
& $py -u -m scripts.price_supplier_activity --results experiment_results
if ($LASTEXITCODE) {throw 'unverified supplier contacts or deliveries'}
& $py -u -m scripts.price_household_accounts --results experiment_results
if ($LASTEXITCODE) {throw 'unverified household accounts'}
```

Ensimmäinen vaatii toimittajakokeen, siemenet 2129 ja 2131, V,
sekä jatkot 501–550. Neljä tarkistettua erää säilytetään hakemistossa
`experiment_results/price_supplier_activity`. Toinen vaatii
`price_verified_3000.json` ja `price_target_material_*.json`
alkuperäisine tiloineen. Seitsemällä päivällä verrataan kiinteitä
vaihtoja sekä yhden päivän uusintaa kolmella kulutussäännöllä.

**Käänteet.** Vaatii tarkisteilla varmennetun aikajanan ja pitkän R-ajon
alkuperäiset päätepisteet. Älä korvaa vanhaa tilaa uudemmalla
taloussäännöllä. Avaa valmis [tutkimus](LOCAL_CYCLES_AND_DELIVERY.md)
ennen uusintaa.

```powershell
& $py -u -m scripts.price_local_cycles --results experiment_results
if ($LASTEXITCODE) {throw 'unverified turning points'}
& $py -u -m scripts.price_local_receipts --smoke 5
if ($LASTEXITCODE) {throw 'first five days'}
& $py -u -m scripts.price_local_receipts --results experiment_results
if ($LASTEXITCODE) {throw 'do not publish incomplete observations'}
& $py -u -m scripts.price_local_money --results experiment_results
if ($LASTEXITCODE) {throw 'unreconciled score or payment'}
& $py -u -m scripts.price_payment_factors --results experiment_results
if ($LASTEXITCODE) {throw 'unreconciled quantity or private valuation'}
& $py -u -m scripts.price_local_view --results experiment_results
if ($LASTEXITCODE) {throw 'inconsistent view'}
node tests/price_local_view_smoke.cjs
if ($LASTEXITCODE) {throw 'unverified dates, charts or controls'}
```

- `price_local_receipts` on raskas vain jos havaintoja puuttuu.
  Enintään 2 900 askeleen **uusinta**, ei jatko tai taloussääntökoe.
  `--smoke 5` ei kirjoita havaintoja. `--stop 250` tarkistaa vain
  ensimmäiset osat. Aja sama komento uudelleen ilman pysäytysrajaa,
  jolloin ehjät erät tarkistetaan ja ohitetaan. Ei muuttuneen
  koodin, lähteiden tai keskeneräisen tiedostoparin hiljaista uusintaa.
- Hakemisto `experiment_results/price_local_receipts`: oma
  `.npz` ja tarkisteineen `.json` kullekin kahden tallenteen
  välille, `complete.json` vasta kaikista. Kukin päätetila tarkistetaan
  ennen julkaisua. Henkilökohtaisia tapahtumia ei varastoida kokonaisina.
  Uusinta ei talleta takaisin alkuperäisen simulaation hakemistoon.
- `price_local_money` käyttää jo tallennettuja toimituksia, ei
  simuloi. Avaa lopuksi [paikallinen näkymä](experiment_results/price_local_view.html).
  Alkuperäisen 3 000 kierroksen tilan jatkamista ei tähän tarvita.

## CPU-työntekijöiden erottelu

Yllä olevan 150 päivän jatkotestin täytyy olla valmis. Sama
`buffer_native` ensisijaisena Pythonin tuontipolulla kuin edellä,
toinen kirjasto ladataan osoitteesta `tmp/combo_native` vain
yhdistelmän mittauksissa. Sulje muut kuormitustestit ennen mittausta.

```powershell
& $py -u -m scripts.price_search_workers --results experiment_results
if ($LASTEXITCODE) {throw 'changed history or unverified Rayon worker count'}
```

Kaksi erillistä mittausprosessia (1 ja 8), joista vain yhdelle
annetaan työtä kerrallaan. Prosessien määrä ei ole yhtä kuin
aktiivisten talouksien määrä. Ne pyytävät käyttöjärjestelmältä
Idle-prioriteetin. Pääprosessi käyttää rajattua AwakeGuardia.
Kukin täsmäävä valmis lähdetila käytetään uudelleen. Tulokset
`experiment_results/price_search_workers/` ja koonti
`experiment_results/price_search_workers.json`. Työntekijämäärä
tarkistetaan natiivikirjaston vastauksesta jokaisella kierroksella.
GPU:ta ei käytetä.

Kun erillisten askelten mittaus on valmis, saman 10 000 / 100 / 100
R-aineiston yhtenäinen työntekijävertailu (451–500). Jokainen
versio kirjoittaa erilliseen tilapäiskansioon. Samanaikaisesti siellä
on neljä noin 1,43 gigatavun tarkistuspistettä ja tallennuksen aikana
tilapäistiedosto. Tarkista ennen ajoa, että muistissa ja levyllä on tilaa.

```powershell
& $py -u -m scripts.price_worker_cycles --results experiment_results
if ($LASTEXITCODE) {throw 'inconsistent CPU replay'}
```

[Työkalu](scripts/price_worker_cycles.py) tarkistaa
[askelkokeen](experiment_results/price_search_workers.json), alkuperäiset
rivit ja valitut kirjastot ennen käynnistystä. Laskenta sekä raportin
ja tallennusten ajat erikseen
[kokonaistuloksessa](experiment_results/price_worker_cycles.json).
Jo valmista koetiedostoa ei korvata.
