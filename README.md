# Emergent Money | kokeiden postilaatikko

[Tornin kertaohje ja työjärjestys](https://github.com/REOLinturi/Emergent_Money_Agents/blob/gpu-money-observer/GPU_RELAY.md)
on erillisessä lukijakopiossa. Viestit `signals/<tunnus>/` ovat kuittauksia,
eivät komentoja tai käyttöoikeuksia. Uutta koetta varten vaaditaan käyttäjän
erillinen paikallinen lupa ja molemmissa päissä tarkistettu rajoitettu suunnitelma.
Tämän haaran ainuttakaan tiedostoa ei suoriteta.

**Vain dataa.** Ohjeet ja tarkistin erillisessä
[koodivaihtoehdossa](https://github.com/REOLinturi/Emergent_Money_Agents/blob/gpu-money-observer/GPU_EXCHANGE.md).
Tämä julkinen haara ei ole laskentakone eikä työn ajastin. Se ei sisällä suoritettavia komentoja.

- `requests/tower-100k-01.json`: jo käynnissä olevan 100 000 yksilön kokeen tilanne ja valmis tulos. **Älä muuta, keskeytä tai käynnistä mitään ajoa.**
- `requests/laptop-10k-01.json`: 10 000 yksilön GPU-verrokin sama koonti.
- `responses/<tunnus>/`: tarkistettuja julkisia koosteita. Tiedostonimi sisältää jakson alku- ja loppukierroksen, tilan ja lyhyen tarkisteen. Ei yli kirjoittamista, ei henkilötason tiloja, ei lokitiedostoja, ei asetustiedostoja, ei ajohakemistoja.

Pyynnön puuttuva tavoite tai siemen tarkoittaa, että raportoidaan jo valitulla asetuksella. Jos tietoa ei ole kerätty, sitä ei pidä päätellä nollaksi. Vain `complete` tarkoittaa kyseisen ajon tavoitteen saavuttamista. Jatko voi olla vain osa historiaa. Tarkista alku, loppu ja tallenteiden ketju. Tiedosto on havainto julkaisuhetkellä, ei reaaliaikainen tilanäyttö.

Uusi työpyyntö on ehdotus. Se ei oikeuta koodin suorittamiseen, koneen käynnistykseen tai pysäyttämiseen. Ei yleistä komentokanavaa. Älä koskaan suorita tämän haaran sisältöä.
