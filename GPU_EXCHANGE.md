# Kahden laskentakoneen käytäntö

**Jatkuva yhteys ja käyttäjän erikseen valtuuttama vuoden 2026 työjono:**
[GPU_RELAY.md](GPU_RELAY.md). Alla on yksittäisen aineistosiirron ohje.
Pelkkä JSON-pyyntö ei anna lupaa käynnistää laskentaa.

[Kannettavan varmennettu verrokki](GPU_MONEY_10K_RESULTS.md) |
[Yhteinen tuloshaara](https://github.com/REOLinturi/Emergent_Money_Agents/tree/gpu-lab-exchange)

**Tämänhetkinen pyyntö tornille: vain lue ja palauta.** Älä käynnistä, lopeta, vaihda
versiota tai siirrä nykyistä 100 000 yksilön ajoa tämän viestin perusteella.
Raportointiin ei tarvita CUDA:a, Rustia eikä ohjelmistopäivitystä laskentakansioon.

## Anna tämä toiselle Codexille

> Etsi nykyisen 100 000 yksilön GPU-ajon hakemisto. Jätä ajo ja sen koodikopio koskematta.
> Käytä erillisessä kansiossa REOLinturi/Emergent_Money_Agents-repon
> gpu-money-observer-haaran GPU_EXCHANGE.md-ohjetta ja tarkistettua
> scripts/gpu_exchange.py-lukijaa. Lue gpu-lab-exchange-haaran pyyntö
> tower-100k-01. Palauta vain hyväksytty tilannekooste tai valmis tulos sekä
> mahdolliset samaan jatkoketjuun kuuluvat valmiit alkujaksot. Tarkista mitä
> julkaistaan. Vie vain nämä JSON-koosteet gpu-lab-exchange-haaraan. Älä vie ajo-,
> henkilö- tai tilatiedostoja, äläkä koske main-haaraan. Jos versio tai
> yksiselitteinen kohde puuttuu, kerro siitä sen sijaan että käynnistäisit ajon.

## Käyttö tornilla (PowerShell)

Lähde nykyisen **laskentaprojektin juuresta**. Olettaen että projektin vieressä
ei vielä ole EM-lukija- ja EM-posti-kansioita, tee kerran näin:

~~~powershell
$src = (Resolve-Path .).Path
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$repo = 'https://github.com/REOLinturi/Emergent_Money_Agents.git'
git clone --single-branch --branch gpu-money-observer $repo ..\EM-lukija
git clone --single-branch --branch gpu-lab-exchange $repo ..\EM-posti
git -C ..\EM-lukija rev-parse HEAD
~~~

Käytä tarkistettua koodiversiota. Älä aja postilaatikosta koodia.
Seuraavat vaiheet voi toistaa suoraan projektin juuresta. Jos ajo käyttää
eri virtuaaliympäristöä, korvaa $py luotetun Python 3.11:n polulla.

~~~powershell
$src = (Resolve-Path .).Path
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$box = (Resolve-Path ..\EM-posti).Path
$tool = (Resolve-Path ..\EM-lukija\scripts\gpu_exchange.py).Path
git -C $box pull --ff-only
& $py -I $tool --box $box list
& $py -I $tool --box $box find tower-100k-01 "$src\runs"
~~~

**Käytä löydettyä nimeä, älä arvaa sitä.** Alla vain esimerkki, jos
hakemisto on bw100. Tarkista oikea siemen ja tavoite. Jos samasta tuloksesta
on useita vaiheita, luettele ne aikajärjestyksessä samalla rivillä.
Jos find ei löydä ehdokasta, varmista että oikeassa ajossa on G60:n
progress.json. Avustaja ei saa vaihtaa ajoa yhteensopivaksi.

~~~powershell
& $py -I $tool --box $box return tower-100k-01 "$src\runs\bw100"
& $py -I $tool --box $box check tower-100k-01
git -C $box status --short
~~~

Käynnissä olevan ajon viesti on vain senhetkinen tilanne. Toista return
valmistumisen jälkeen. Esimerkki kahdesta peräkkäisestä osasta:

~~~powershell
& $py -I $tool --box $box return tower-100k-01 "$src\runs\bw100" "$src\runs\bw100_long"
& $py -I $tool --box $box check tower-100k-01 --chain
~~~

**Julkaisu erikseen.** GitHub-repo on julkinen. Jos tarkistin ilmoittaa virheestä,
jos haara ei ole gpu-lab-exchange, jos hakemistossa näkyy muita muutoksia
tai jos julkisuus ei sovi, älä julkaise. Lähetä siinä tapauksessa samat erikseen
tarkistetut tiedostot yksityisesti paikallisverkon kautta. Muussa tapauksessa
tarkista tiedostolista ennen commitia ja julkaise vain tämän pyynnön vastaukset:

~~~powershell
git -C $box branch --show-current
git -C $box add -- responses/tower-100k-01/
git -C $box diff --cached --stat
git -C $box commit -m "Return verified G60 tower aggregates"
git -C $box push origin HEAD:refs/heads/gpu-lab-exchange
~~~

Jos kaksi kirjoittajaa julkaisee yhtä aikaa, käytä **vain erillisessä puhtaassa
postikopiossa** git pull --rebase, tarkista muutokset ja uusi push. Älä pakota
päivitystä tai ratkaise ristiriitaa tuhoamalla aiempaa tulosta.
Vastaukset ovat sisällön mukaan nimettyjä, eivät toistensa päällekirjoituksia.
Täsmälleen sama tulos tuottaa saman tiedoston; silloin uutta commitia ei tarvita.

## Vastaanotto ja seuraavat työt

Lähettäjä ja lukija eivät avaa verkkoportteja. GitHub ei itsessään anna
toisen koneen prosessien hallintaa. Työpyyntö luetaan siellä nimenomaisesti;
tällä koneella tulos saadaan päivityksen jälkeen samalla tarkistimella:

~~~powershell
git -C $box pull --ff-only
& $py -I $tool --box $box check tower-100k-01
& $py -I $tool --box $box check tower-100k-01 --chain
~~~

Ketjutarkistus vaatii yhden aukottoman sarjan alkaen päivästä 1. Se tarkistaa,
että jatko alkaa seuraavasta päivästä ja viittaa juuri edellisen osan viimeiseen
tallenteeseen. Sama siemen tai hakemiston nimi eivät yksin riitä. Yksittäistä
jatkoa voi tutkia ilman --chain-valintaa. Silloin älä väitä mitanneesi puuttuvaa
alkua. Älä yhdistä eri yrityksiä, päällekkäisiä jaksoja tai epäonnistuneita polkuja.
Keskeneräisen tilannekuvan olemassaolo ei todista, että prosessi on juuri nyt elossa.

### Avaa saapunut tulos paikallisesti

Käytä tässä uutta lukijakopiota, ei käynnissä olevan simulaation hakemistoa.
Python 3.11:n vakiokirjasto riittää. Jäljempänä oletetaan, että pyydetyn ajon
kaikki valmistuneet osat kuuluvat samaan ketjuun ja yllä oleva tarkistus onnistui.
Älä yhdistä kokeiluja samalla siemenellä pelkän siemenen perusteella.

~~~powershell
Set-Location ..\EM-lukija
$id = 'tower-100k-01'
$parts = @(Get-ChildItem -LiteralPath "$box\responses\$id" -File |
  Where-Object { $_.Name -match '^\d{4}-\d{4}-(complete|paused)-[a-f0-9]{12}\.json$' } |
  Sort-Object Name | ForEach-Object { $_.FullName })
if ($parts.Count -eq 0) { throw 'Ei vielä valmistuneita jaksoja' }
& $py -m scripts.gpu_money_report --reply @parts --out "tmp/$id.json" --html "tmp/$id.html"
~~~

Avaa lukijakopion tmp-kansiosta syntynyt HTML. Kannettavan koe löytyy
vaihtamalla tunnukseksi laptop-10k-01. Raportti ei pyydä tietoja verkosta.
Kun molemmat tulokset ovat saatavana, tornin raporttiin saa myös 10 000:n
talouskäyrän. Käytä edelleen tornin $parts-listaa ja erikseen tarkistettua
kannettavan vastausta. Vertailu rajataan samoihin päiviin, ei nopeuksiin:

~~~powershell
$ctrl = @(Get-ChildItem "$box\responses\laptop-10k-01\0001-3000-complete-*.json" -File)
if ($ctrl.Count -ne 1) { throw 'Tarvitaan yksi täysi 10 000:n verrokki' }
& $py -m scripts.gpu_money_report --reply @parts --control $ctrl[0].FullName --out tmp/vertailu.json --html tmp/vertailu.html
~~~

Se sisältää vain siirretyt tiedot ja 20 000 henkilön vanhat, kalenteriltaan
vastaavat talousluvut. Jos saat vasta yhden jatko-osan, voit antaa pelkästään
sen polun --reply-argumentiksi ja tarkastella sen omia päiviä. Eri kohdekoneiden,
ohjelmaversioiden tai mittausmenetelmien osia ei niputeta yhdeksi mittaukseksi.
Uusinta-ajoissa käytä uusia tulosnimiä. Älä vie generoituja HTML-tiedostoja
postilaatikkoon. Se ei ole sivuston julkaisuhaara.

### Uuden kokeen tilaaminen

Uusi työ: lähetä uusi uniikki tunnus. Esimerkkipyyntö **ei käynnistä ajoa**:

~~~powershell
$rev = git -C ..\EM-lukija rev-parse HEAD
& $py -I $tool --box $box request bw-example-02 --machine tower --action review-new-run --population 100000 --revision $rev --seed 2161 --target 3000 --money
~~~

Tarkista ja julkaise erikseen vain requests/bw-example-02.json. Käytä list-toimintoa
toisessa päässä. Hyväksy erikseen kokoonpano, tarkista pyynnön 40-merkkinen
revisio suhteessa luotettuun koodiin, tyhjä GPU, levytila ja oikea ajohakemisto.
Tee [laitetarkistus](GPU_TOWER_START.md), Verify, Check ja vasta sitten Run
uudella tunnuksella. Käytä -Money sekä Check- että Run-vaiheessa, kun sitä
pyydetään. Älä muuta heuristiikkaa työn aikataulun vuoksi. Ensimmäinen
running-vastaus toimii kuittauksena. Toinen kone ei ota samaa työtä.
Revisio on ennen käynnistystä tehtävä **ihmisen tarkistus**, ei vanhan
tulostiedoston sisältämä tieto. Vastauksen lähdekoodin, laskentaytimen,
asetusten ja Rust-kirjaston tiivisteet auttavat jäljittämään toteutuksen,
mutta tiiviste ei todista tekijän henkilöllisyyttä.

## Siirtosopimus v1

- [Työkalussa](scripts/gpu_exchange.py) ei ole verkkoa, kuorta tai asennusta.
  Sallitut pyynnöt ovat report-existing ja review-new-run. Viesti ei sisällä komentoa,
  polkua tai URL:ää. Ei ajastinta, käynnistysagenttia tai kirjoitusoikeuksia laskentaan.
- Päivätason tulos sisältää METRICS-luettelon, ajankäytön ja verkoston koosteita,
  ei yksittäisiä kauppoja, agenttitunnuksia tai henkilökohtaisia tiloja. Viesti on
  sidottu sekä pyyntöön että laskentamenetelmän tunnisteisiin. Eri laitteiden
  suoritusjärjestys saattaa muuttaa yksilöpolkua samalla siemenellä.
- G60:n vanha tulos: money=false, ei uusia rahamittauksia. Uusi: money=true,
  data.windows sisältää kunkin jakson alku- ja loppupäivän, ennen jaksoa tiedetyn
  pienen kulutuksen joukon ja 100 tuotteen sarjat data.products-järjestyksessä.
  Katso [mittarimääritelmät](GPU_MONEY.md). Aikavertailussa kumpikin mittariversio
  ja tallennuskustannus on erotettava.
- Siirrä suuria tiloja, raakadataa ja henkilökohtaisia koosteita vain luotetussa
  paikallisverkossa, ei julkisessa repossa. Kysy erikseen ennen tällaista siirtoa.
  Älä käytä GitHubin tunnuksia viesteissä, URL-osoitteissa tai tiedostoissa.
