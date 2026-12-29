# Varastovuoron yritysraja ja erilliset mittaukset

28.12.2026 · [Välitysohje](GPU_RELAY.md) · [Alkuperäinen tutkimussuunnitelma](GPU_YEAR_END.md)

Käyttäjä tilasi tornilta kaksi uutta mittausta korjatulla yrityslaskurilla.
Käytä kummassakin siementä 2161, G60 Both, 100 tuotetta ja 100 aktiivista
tuttavapaikkaa, 8 sivua, leveyttä 512, maksuhavainnoijaa ja 3 000 kierrosta
alusta. Tallenna joka 500. kierros. Ensin 50 000 ja sen jälkeen 100 000.
Yksi varaus ja yksi laskenta kerrallaan.

| Uusi tunnus | Vertailun keskeytynyt alkuperäistunnus |
|---|---|
| tower-050k-p2161 | tower-050k-m2161 |
| tower-100k-p2161 | tower-100k-m2161 |

Pidä vanhat keskeytykset näkyvissä. Niiden kuittauksia tai aiempia päiviä ei
käytetä uuden sarjan osina. Uusilla kokeilla on oma ohjelmatunniste ja
oma vastausmuoto. Vanha parivertailu käyttää edelleen vain aiempia kutsuja.

## Muutos

[Rustin laskuri](scripts/parallel_lab/counter_cycle.rs#L240) sallii
100 × 100 varsinaista yritystä yhtä aloittajaa ja vaihetta kohden.
Aito hylkäys kuluttaa yhden yrityksen. Vanhentuneen saatavuustiedon
päivitys kirjautuu omaksi tarkistuksekseen. Kun yritykset on käytetty,
vuoro päättyy normaalisti. Silloinkin kaikki toteutuneet kaupat kirjataan.
Tavoitteiden, tarjousten, hintojen, määrien, järjestyksen, haun ja
hyväksymisen säännöt säilyvät.

Molemmilla laskureilla on oma 10 000 tapahtuman rajansa. Maksuhavainnoijan
puskuriin mahtuvat molemmat, ja jokaisella tarkistuksella on oma paikka.
Tämä lisää tilavarausta leveydellä 512 yhteensä 552 960 000 tavua.
Vuorokausikohtainen järjestysnumero on etumerkitön 32-bittinen luku.
Kahden vaiheen yläraja on 4 000 000 000 tarkistusta. Jos vanhentumisten
turvaraja tulee vastaan ja haku vielä jatkuu, keskeytä koodilla −4.
Liian lyhyt jäljityspuskuri, kirjausvirhe, lukon aikakatkaisu, tilan loppuminen
tai tasevirhe hylkäävät edelleen laskennan.

Päiväkirjan `peak` tarkoittaa kaikkia tarkistuksia. `peak_proposals`
tarkoittaa varsinaisten yritysten huippua. `capped_inventory` ja
`capped_consumption` laskevat vuorot, joilla olisi ollut vielä ehdokas.
`natural_at_limit` laskee vuorot, joilla viimeinen sallittu yritys käytti
ehdokkaat loppuun. Julkisen vastauksen `endings` sisältää näiden
vuorojen summat, molemmat huiput ja ehdotusrajan. Ehdokas ei takaa
uutta kauppaa.

## Toteutus ja tarkistus

Laskentalähde on erillinen työkopio versiosta
`10984d04bef7d3613122e2499c0722c4e4d52758`.
Käytä tähän versioon sisältyvää [korjausta](scripts/gpu_proposal_limit.patch)
kerran tyhjästä aloitetussa erillisessä laskentakopiossa. Olevaan
laskentaan tai lukijan kopioon sitä ei sovelleta. Tarkista tiivisteet.
Lukija käyttää päivitettyä gpu-money-observer-haaraa, jonka
`gpu_exchange.py` tarkistaa molemmat versiot erikseen.

~~~powershell
git apply --check scripts/gpu_proposal_limit.patch
git apply scripts/gpu_proposal_limit.patch
git diff --check
~~~

Käytä aiemmin tarkistettua Rust-kirjastoa ja ympäristöä. Suorita
[Verify](GPU_TOWER_START.md) ja [rajatesti](scripts/gpu_proposal_check.py)
tornin Pythonilla ennen varaamista. Nämä eivät käynnistä väestökoetta.
Tarkista myös molempien kokeiden resurssit erikseen. Rajatesti vertaa
varastoja, siirtohävikkejä ja tapahtumia Rustiin sekä tarkistaa
vanhentumiset, toteutuneet määrät, lyhyen puskurin,
lukitus- ja kirjausvirheet sekä havainnoijan.

| Kohde | SHA-256 |
|---|---|
| Korjaus | `c95f4685f6b4630d2450a4473acee51be2e7fc4b6e86b736a210e269f232112b` |
| Päiväydin | `6fd3ad357ca24749e2c2bb42b8f5e3c63bbd744cc90bb2940630fd6c72014893` |
| Ohjelmalähteet | `384765243f585d27315beaa7ffbc0b9539387fea93ca1f95931b823bb14e453d` |
| Mittausydin | `294b11278f48bb99adb4cc42650367d33f824ca183c5221d5f97d3cb421b5330` |

## Viestit

Tornin `requested`-merkintä kertoo paikallisesta suorasta toimeksiannosta.
Se on sallittu vain yllä oleville kahdelle tunnukselle. Se ei ole kannettavan
lähettämä kutsu eikä itsessään valtuuta ajoon. Tarkista käyttäjän antama
lupa, vanhan työn keskeytys ja aiempi käsittely. Merkitse sitten `seen`,
tarkista resurssit ja julkaise `reserved` ennen käynnistystä. Säilytä
[muut varausehdot](GPU_RELAY.md). Kukin tunnus voidaan varata vain kerran.

Kannettavan päivitetty lukija näkee molemmat tunnukset tavallisella
`inbox`-komennolla. Tarkista `gpu_exchange.py check` valinnalla `--chain`
ja tee talousraportti varmennetusta vastauksesta. Vahvista toimitus vasta
täydellisen ja tarkistetun `sent`-viestin jälkeen kuten ennenkin.
Pidä historiallinen G60-sarja erillään vertailussa.

## Kahden kokeen erilliskoonti

[Molemmat 3 000 kierroksen tulokset, 29.12.2026](GPU_PROPOSAL_RESULTS.md)

Lukijan [koonti](scripts/gpu_proposal_pair.py) käyttää tarkistettua
paikallista viestihaaran kopiota, ei käynnistä laskentaa eikä muuta kuittauksia.
Valitse uudet tulosnimet postilaatikon ulkopuolelta.

~~~powershell
python -m scripts.gpu_proposal_pair --box ../gpu_exchange_box --out output/proposals.json --html output/proposals.html
~~~

Tilanneviestien laskureista saa välin muutoksen, ei yksittäistä rajalle osumisen
päivää eikä mahdollisesti menetettyjen kauppojen määrää. Vain toimitetun kokonaisen
tuloksen päivät 101–3 000 pääsevät [talous- ja maksureittivertailuun](GPU_MONEY.md).
Ajat sisältävät myös päivät 1–100, ellei toisin mainita. Suhteet lasketaan
vasta kun saman version molemmat ajot on tarkistettu. Yksi siemen ei riitä
erottamaan väestövaikutusta satunnaisesta polkuriippuvuudesta.
