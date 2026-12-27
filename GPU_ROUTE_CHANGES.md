# Kasvoiko maksureitti vai pienenikö vertailupohja?

27.12.2026. **Täydentävä tarkistus, ei alkuperäinen päävertailu.** Kysymys
nousi [vuodenvaihteen ohjelman](GPU_YEAR_END.md) ensimmäisestä 10k/20k-parista
(2161). Tämä pari oli tiedossa ennen tarkistuksen määrittelyä. Seuraavat
siemenet 2162–2165 tarkistetaan erikseen samalla asetuksella, myös silloin
kun merkki vaihtuu. Ei uutta agenttisääntöä eikä jälkikäteen päätettyä
muutosta päämittariin. Vertailu käyttää kierroksia 101–3 000.

## Ensimmäinen pari

| Tunnusluku | 10 000 | 20 000 |
|---|---:|---:|
| Mediaanielintaso, kierrosten keskiarvo | 27,242 | 27,214 |
| Keskielintaso | 32,383 | 32,193 |
| Kiinteän korin mediaanien keskiarvo | 2,532 | 2,572 |
| Elintason Gini | 0,3265 | 0,3245 |
| Lasku ja sitä seuraava palautuminen | 23 | 22 |
| Pääerikoistuminen fyysisestä tuotannosta | 79,82 % | 79,83 % |
| Suurimman valmistajan osuus, keskiarvo tuotteista | 3,35 % | 1,89 % |
| Tunnistettu maksureitti kaikista luovutuksista | 4,987 % | 5,015 % |
| Kitkan vähentämisen jälkeen | 2,941 % | 2,969 % |
| Tunnistettu jakelureitti kaikista luovutuksista | 0,189 % | 0,197 % |
| g0–g24 osuutena välittömien ostojen maksukerroista | 13,82 % | 13,15 % |
| g0–g24 osuutena tunnistetusta maksureitistä | 0,00645 % | 0,00582 % |
| Uusi ryhmä kirjatuista kulutusyksiköistä | 2,64 % | 2,70 % |
| Uusi ryhmä tunnistetusta maksureitistä | 74,78 % | 74,38 % |
| Uuden ryhmän maksureitti kaikista luovutuksista | 3,7293 % | 3,7299 % |
| Ykkönen uudessa ryhmässä (290 kymmenen päivän jaksoa) | 274 | 275 |

Uusi ryhmä tarkoittaa edeltävänä päivänä vähiten kulutetun 25 tuotteen
joukkoon kuuluvia alun perin suurempia tuotteita g25–g99. Ryhmän keskimääräinen
koko on 7,21 ja 7,32 tuotetta. Maksureitin ja jakelun alarajat painotetaan
jakson avaavalla aikahinnalla, ei luovutusten lukumäärällä.
[Nimittäjät ja alarajojen määritelmät](GPU_MONEY.md). Johtaja on koko
jaksoa yhteen laskettaessa molemmissa g99. Erikoistuminen voi säilyä vaikka
tuottajan markkinaosuus pienenee markkinan kasvaessa.

## Samojen tuotteiden siirtymät

Käytetään samaa tapahtumavalintaa kuin [ajoitustarkistuksessa](scripts/gpu_money_within.py):
vähintään 15 havaintoikkunaa ryhmän sisällä ja 15 ulkopuolella, vain g25–g99.
Pääasetuksessa vähintään kaksi peräkkäistä kymmenen päivän ikkunaa kummassakin
tilassa siirtymän kohdalla. Lisäksi tarkistetaan yhden ja kolmen ikkunan ehdot.
Otetaan molemmin puolin viisi ikkunaa saatavilla olevaa historiaa/kehitystä.
Tämä on **jälkikäteen** havaittujen tapahtumien kuvaus, ei agentin ennuste.

Luokittelupäivä on ikkunan t−1 viimeinen päivä. Verrataan saman tuotteen
t−4:ää ja t−2:ta, joiden loput ovat 30 ja 10 päivää ennen luokittelupäivää.
Muuttujat M ja D ovat tuotteen maksureitin alaraja ja kaikki luovutukset
fyysisinä yksiköinä. Jakson sisäinen saman tuotteen aikahinta supistuu
suhteesta. Jos D puuttuu tai on nolla, tapausta ei tulkita nollaksi.
Erilajisten tuotteiden fyysisiä yksiköitä ei lasketa yhteen tätä varten.

~~~
M1 / D1 − M0 / D0
= (M1 − M0) × (1/D0 + 1/D1) / 2
+ (M1 + M0) × (1/D1 − 1/D0) / 2
~~~

Jako on täsmällinen, symmetrinen laskuidentiteetti, ei kahden riippumattoman
syyn estimointi. M itse sisältyy D:hen. Numeerisesti tarkistetaan, että osat
summautuvat muutokseen. Lisävertailu on saman tuotteen tapahtumaton jakso:
sama edeltävä ryhmätila ja sen säilyminen myös siirtymäkohdan jälkeen.
Ensin keskiarvot tuotteittain ja sitten yksi ääni tuotetta kohti.
Vertailu ei vakioi suhdannetilannetta.

| Siirtymän edellä | 10 000 | 20 000 |
|---|---:|---:|
| Siirtymisiä ryhmään | 141 | 135 |
| M/D nousi | 115 | 118 |
| Näistä myös M kasvoi | 114 | 117 |
| D kasvoi ennen ryhmään siirtymistä | 125 | 117 |
| Eri maksuyhteyksiä päivittäin enemmän (päiväsummat) | 107 | 102 |
| M/D:n muutos keskimäärin | +3,23 pp | +4,00 pp |
| M:n muutoksen osuus | +5,86 pp | +7,31 pp |
| D:n muutoksen osuus | −2,63 pp | −3,31 pp |
| Ero samaan tuotteeseen ryhmän ulkopuolella, tasapainotus tuotteittain | +3,78 pp | +4,24 pp |
| Joilla ero positiivinen | 15/15 | 16/16 |
| Poistumisia ryhmästä | 137 | 130 |
| M/D:n muutos ennen poistumista | −3,40 pp | −3,05 pp |
| Joilla ero negatiivinen pysymiseen verrattuna | 15/15 | 16/16 |

Luvut perustuvat alkuperäisiin paikallisiin npz-tauluihin. Kummassakaan
parin osassa ei ollut puuttuvaa nimittäjää näissä tapahtumissa.
Kasvua ei voi näissä ajoissa yleensä selittää pienenevällä D:llä.
Suurempi alaraja voi silti heijastaa myös alkuvaraston, oman tuotannon tai
paluureittien muutosta. Yhteinen paikallinen kysyntä-, hinta- tai
tuotantohäiriö voi edeltää molempia muutoksia. Tulos ei osoita tietoista
rahakysyntää eikä sitä, että käytön kasvu olisi aiheuttanut kulutuksen
pienenemisen. Jaksot menevät osin päällekkäin. Ne eivät ole riippumattomia
toistoja. Yksi siemenpari ei todista väestövaikutuksen puuttumista.

## Miten ensimmäisen parin havainto toistui?

Sama kahden ikkunan pysyvyysehto jokaisella kannettavan 10k-siemenellä.
Kolmas sarake kertoo, monenko siirtymän edellä M/D kasvoi. Neljäs kertoo,
monessako näistä myös fyysinen M kasvoi. Kahdessa viimeisessä sarakkeessa
on vertailu saman tuotteen pysymisjaksoihin, tasapainotus tuotteittain.

| Siemen | Tuloja | M/D kasvoi | Myös M kasvoi | Tulo, ero | Poistuminen, ero |
|---|---:|---:|---:|---:|---:|
| 2161 | 141 | 115 | 114 | +3,78 pp | −4,36 pp |
| 2162 | 125 | 96 | 92 | +3,11 pp | −4,23 pp |
| 2163 | 138 | 115 | 115 | +4,17 pp | −3,83 pp |
| 2164 | 142 | 114 | 114 | +3,27 pp | −3,47 pp |
| 2165 | 124 | 97 | 97 | +3,97 pp | −3,40 pp |

Ensimmäisen ajon lisäksi neljässä uudessa 10k-ajossa M/D kasvoi 422:ssa
529 tulosta ja niistä 418:ssa myös fyysinen M kasvoi. Pelkkä nimittäjän
pieneneminen ei siis riitä selittämään havaintoa. Pysymisvertailun
suunta toistui siemenittäin, ei aivan jokaisella tuotteella. Ryhmän
vaihtuminen ei silti ole satunnainen koe. Tämä lisätarkistus tarvitsee
paikalliset tuotetaulukot; toisen koneen pelkästä aikahinnoitellusta
koosteesta ei saa takaisin fyysistä muutosta.

## Toisto

Aja vain valmiille paikalliselle rahamittaukselle. Varmista ensin
scripts.gpu_money_audit. Yksiköiden lähde on paikallinen tarkistettu
money/<päivä>.npz. Lukija ei oleta niiden olevan GitHubissa; koosteista
näkee painotetun osuuden, ei fyysisen määrän muutosta erikseen.

~~~powershell
python -m scripts.gpu_route_changes --run runs/gpu20_money_routes_2161 --out tmp/muutos20.json
~~~

Tuloksessa entry ja exit sisältävät erikseen pysyvyysehdot 1, 2 ja 3.
M/D:n suuntien lukumäärät tarkistetaan myös julkisen vastauksen
scripts.gpu_money_within-sarjaa vasten. Julkisten 10k- ja 20k-aineistojen
koonti [postilaatikossa](https://github.com/REOLinturi/Emergent_Money_Agents/tree/959b039/responses).
Tekninen rajaus: tämä tarkistus ei tee uutta GPU-ajoa eikä julkaise
taulukoita, lokeja tai yksilötietoja.
