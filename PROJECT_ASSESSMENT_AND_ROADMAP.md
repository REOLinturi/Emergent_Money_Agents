# Project Assessment And Roadmap

## Tilanne 26.12.2026

**Nopeutus ei vaatinut markkinoiden synkronointia.** Yksi paikallinen
CPU, Rust, yksi agentti kerrallaan, sitova vaihto ja uusi koripäätös.
[10 000 toimijaa, 100 tuotetta, 100 tuttavapaikkaa](experiment_results/price_timeline_3000.html)
eteni 3 000 kierrosta keskimäärin 5,158 s/kierros (R, siemen 2039).
Mukana raportti ja joka viides tallennus, ei koko varmennusprosessia.
Tämä on eri talous kuin alempana mainitut A ja V.

- [Työntekijävertailu](PRICE_SEARCH_PERFORMANCE.md): uusimmalla
  hakuyhdistelmällä 1 ja 8 CPU-työntekijää 4,50 ja 4,56 s/kierros
  R:n samalla 50 kierroksella. Ero ei ylittänyt vaihtelua. Haun
  muutos sen sijaan säästi aikaa molemmilla, samoin erillisessä
  kahdeksan alkutilan vertailussa. Tulos ei ole CUDA-vertailu
  eikä asennettuun kirjastoon tehty päivitys.
- [Suhdanteet ja maksuvirrat](LOCAL_CYCLES_AND_DELIVERY.md):
  16 paikallista vähintään viidenneksen laskua ja vahvistettua
  nousua. Elintasoerojen Gini nousi yhdeksässä ja laski
  seitsemässä. Varaston arvon erot supistuivat 12:ssa.
  Arvioi myös, keneltä varasto hupeni ja miksi, ei vain suuntaa.
- [Kiertopisteet eivät mittaa maksamista](experiment_results/price_local_view.html).
  Harvinaisten pisteosuus kasvoi 13 laskussa. Kaikissa näissä
  sekä niiden maksukerrat että osuus kulutusmaksuista vähenivät.
  Suuri osa maksuista edellytti aiempaa varastoa. Ennakoivan
  maksuvälinehankinnan yleisyys ei silti ole tunnistettavissa
  pelkästä tavaravirrasta. Ei peruste antaa harvinaisuudelle bonusta.
- [Keräily, tukku ja jakelu](DISTRIBUTION_CHAINS.md): erillisessä
  V-kokeessa seurattiin suhteita myös otosikkunan ulkopuolella.
  Sadalla tuotteella g0–3:n valikoiduista 311 välittäjäpositiosta
  78 tarvitsi vähintään kaksi vastaanottajaa mutta yhdenkään
  tavaravirta ei pakottanut päättelemään kahta eri toimittajaa.
  Keräilyvaatimus on paljon yleisempi suuren kysynnän tuotteissa.
  Tätä ei ole laskettu koko R:n kolmelta tuhannelta kierrokselta.

**Jatko:** varmista maksujen ja jakelun erottelu eri siemenillä
ja budjettisäännöillä. Pidä uuden taloussäännön testi erillään
hakunopeuden testistä. Nopeuden osalta tutkitaan ensin päätöstä
edeltävän työn määrää ja riippumattomien toistojen läpäisyä.
Älä päättele nykyisen GPU-toteutuksen valmiutta lokakuun aineistosta.

## Tilanne 24.12.2026

**Tutkimuksessa on syytä erottaa kolme mekanismia:** verkoston
tuottama mahdollisuus, yhteisen kulutuskorin muutoksen ajankohta sekä
välittäjän oma ennakointi. Pelkkä varaston kasvu ei erota näitä.

- [Työnjako ja jakelu](DISTRIBUTION_CHAINS.md): 10 000 toimijaa,
  30 tuotetta, 100 tuttavapaikkaa. Suurin g0-valmistaja käyttää
  siihen vain 5,2–6,8 % ajastaan, g29-valmistaja yli 99 %.
  Löytyi sekä tukun omaa keräilyä että erillisen kerääjän toimituksia
  tukulle. Jälkimmäinen oli useimmiten tilapäistä. Kyse on tavaran ja
  omistuksen kulusta, ei mallinnetusta kuljetuspalvelusta.
- [Verkostoasema ja jakauman molemmat ääripäät](NETWORK_AND_DISTRIBUTION.md):
  alkuverkosto muuttaa samankin henkilön sijoitusta. Yhteisen lisäkorin
  päivitys ennen kaikkia vuoroja voi tuottaa etua jonon alkupäähän.
  Uuden korin omaksuminen vasta omalla vuorolla poisti lähes koko
  eron aloitettujen kauppojen määrässä, ei automaattisesti eriarvoisuutta.
- [Pitkät ajot](LONG_PRICE_AND_DELIVERY.md): 3 000/30/100,
  3 000 kierrosta. Suurempi elintason keskiarvo saattoi yhdistyä
  alempaan mediaaniin ja heikompaan alimpaan kymmenykseen. Elintaso,
  tulovastine, tuotanto ja varasto eivät ole sama suure.
- [Suorituskyky ja oikeellisuus](PRICE_SEARCH_PERFORMANCE.md):
  tuotemäärän ja tuttavien rajaamista ei käytetä nopeutukseen.
  Päätökset tehdään edelleen yksi toimija kerrallaan ja vaihdot
  kirjataan heti. Talousvaihtoehdot ja nopeusvertailu raportoidaan erikseen.

### Hintahavaintojen lähtökohta (23.12.)

**Tärkein tulos:** ajan kuluminen mitataan kullekin toimijalle kahden oman
vuoron päätöksen väliltä. Jos kaveri osti häneltä oman vuoron päätyttyä,
kaupan pitää vaikuttaa hänen seuraavaan hintapäätökseensä. Muutoin
hyvin menneen jakson voi tulkita huonoksi, ja päinvastoin.
Sama aikaraja ei tarkoita, että kaikki tekisivät päätöksen samanaikaisesti.

| Kysymys | Näyttö | Mitä sillä ei ole vielä osoitettu |
|---|---|---|
| Oliko havaintovirhe olennainen? | [Kuusi siemenparia](PERSONAL_PRICE_TRIALS.md#riippumaton-hintavarmennus), 3 000/30/100, 500 kierrosta. Jakson 101–500 joustavan korin mediaani 10,70 → 11,87 ja p10 3,51 → 4,11. | Gini nousi 0,407 → 0,436 ja vanha kiinteän korin mediaani laski 1,550 → 1,484. Eri korit eivät mittaa samaa asiaa. |
| Miten varovainen välittäjän pitäisi olla? | Neljän oman jakson tasoitus pienensi vähintään 20 %:n opittujen nostojen osuuden 35,6 → 20,3 prosenttiin. Erillinen hankintahinnan alaraja aiheutti uusia hyppäyksiä. | Tasoitus ei parantanut mediaania kuin 3/6 parissa. Kaupantekohetken molemminpuolinen hyöty ei takaa myöhempää menekkiä. |
| Onko mallissa rahaa? | [Maksut](PERSONAL_PRICE_TRIALS.md#riippumaton-hintavarmennus): toimitusmääräkokeessa harvinaiset 24,29 % kulutusostojen maksuista, 16,86 % ostajan omasta maksuarvosta. Tapahtumaotoksessa yhden maksutuotteen puuttuminen sulkisi saman ostoksen 37,8 %:ssa harvinaisilla ja 30,0 %:ssa muilla. | Korvaamattomuus tietyssä kaupassa ei takaa myöhempää hyötyä varastoinnista. Tavaran kierto tai välitys ei yksin ole rahallistumista. |
| Mikä rajoittaa elintasoa? | [Budjettikokeet](PRIVATE_BUDGET_CHECKS.md): sama aikapanos, mutta varmistuminen seuraavan korin saatavuudesta muuttaa työnjakoa ja siten tulevaa oppimista. | Suuri keskiarvo voi syntyä hyvin pienen ryhmän erikoistumisesta. Myös alhaalla pysyvä tavoite voi täyttyä usein. |
| Voiko laskentaa lyhentää? | [Rust-kori](PRICE_SEARCH_PERFORMANCE.md): tarkistetaan, mitkä aiemmat tarjoukset ovat yhä mahdollisia. Lisävarasto avaa vaihtoehdon uudestaan. Vertailukohde on saman mallin täysi haku. | Yksittäisen askeleen nopeutuminen ei osoita tuhansien kierrosten aikaa. Kaikki 100 kaveripaikkaa ovat käytössä, mutta alkukierroksilla verkosto on vielä vajaa. |

**Päätösjärjestys:**

1. Pidä yhteiset aineelliset rajat: tarkat varastot, molemmin puolin
   hyväksyttävä vaihto, ei kirjanpidossa syntyvää kulutusta. Turvaa
   peruskori omalla jäljellä olevalla työajalla ennen lisäosia, vasta
   tämän agentin kauppojen jälkeen. Ei yhteistä tarvekierrosta.
2. Erottele kaksi kysymystä: voinko säilyttää nykyisen korin ja voinko
   siirtyä kalliimpaan? Vertaa ensin yhden ehdon muutoksia tutuilla
   siemenillä, sitten ennalta valitut vaihtoehdot uusilla. Seuraa
   samoja ihmisiä, ei vain vaihtuvia kymmenyksiä. Hylkää sääntö,
   jos se kirjaa myymättömän ylijäämän velaksi tai takuuvarmaksi tuloksi.
3. Mittaa valitun talouden nopeus samalla päätösjärjestyksellä.
   Tarkista myös hylätyt tarjoukset, tilataulukot ja jatkaminen
   tallenteesta. Älä korvaa päätösten tarkistusta samankaltaisilla
   keskiarvoilla. Älä vaihda vanhojen ajojen oletuksia koetuloksella.
4. Vasta tämän jälkeen tutki, muodostuuko väliaikaisesta
   korvaamattomuudesta ennakolta tunnistettava etu. Vertaa samanarvoisia
   ostoja, joista samalla henkilöllä oli todella mahdollisuus valita.
   Ryhmittele mukaan myös myöhemmin epäonnistunut käyttö ja
   varastoinnin, hinnanmuutoksen ja kitkan kustannukset. Luokittele
   tavarat harvinaisuuden mukaan vasta analyysissä.

[Keskeytys ja jatkaminen](PRICE_TRIAL_HANDOFF.md).
Alla oleva lokakuun arvio ja aiemmat virstanpylväät ovat lähtökohtia.
Uudet kokeet ovat erillisillä asetuksilla, eivät lupaus kaikkien
vanhojen tulosten toistumisesta.

## Historical Assessment

Assessment date: 2026-10-03. Scope: simulation code, Rust extension, tests,
research documentation, and stored May 2026 runs. The unrelated untracked
`datakeskus-suomi` directory is outside this assessment.

This is the current entry point for priorities. Earlier plans remain useful as
engineering history; their old CUDA timings and overnight recommendations are
not current acceptance evidence.

The follow-up `SCALING_AND_ACCELERATION_PLAN.md` adds fresh 2026-10-03 mature
profiles (about 11.8 s at 3k/100/30 and 39.8 s at 10k/100/30 with 8 workers),
source-level reserve consistency findings, and the detailed dependency-preserving
CPU/GPU route. Resolve behavioral discrepancies as separately versioned changes;
do not fold them into performance parity claims.

## Overall Assessment

The project is a substantial exploratory research simulator. Its strongest
asset is the combination of local barter, private valuations, learning,
inventory decisions, elastic discretionary demand, and changing networks.
Stored runs show growth, downturns, recovery, inequality, and changing
money-like roles in one economy.

The accepted execution model is sequential across active agents, with a
Rust-accelerated local basket search that replans after accepted trades.
The exact path remains a comparison instrument. Both paths include deliberate
heuristic corrections relative to historical C: exact means fidelity to the
current sequential reference, not a guarantee of reproducing the old C binary.

The next milestone is a reproducible research instrument with explicit model
assumptions, reliable experiments, and measured performance. Publication-quality
causal claims require controls and replication. Historical resemblance alone
is insufficient validation.

## Evidence Checked

### Code And Tests

- Checked-out commit: `46f3f50`, `Add endogenous money emergence diagnostics`.
- Existing local changes: diagnostic-plan additions and a continuation helper.
- Command: `.venv/Scripts/python.exe -m pytest -q`.
- Result: **168 passed, 1 failed**, approximately 8.6 seconds.
- Failure: `tests/test_drift_compare.py::test_hybrid_consumption_frontier_sweep_nontrivial_recommendation_prioritizes_volume_stability`.
  Expected frontier `2`, observed `3` in an old hybrid experiment. This does not
  establish a regression in the accepted basket path. Diagnose the selection
  rule and test assumptions before changing the expected number.
  **Resolved 2026-12-26:** on the five original seeds and the 12th
  cycle the absolute mean volume differences were 14.684, 5.324 and
  8.940 for sizes 2, 3 and 4 respectively, both with the installed
  module and the research build. Absolute peak differences were
  14.684, 9.037 and 11.267. The smaller *count* difference at 4
  does not take precedence. The [test](tests/test_drift_compare.py)
  now independently checks the volume criterion from the raw pairs
  and verifies the tie order on a constructed example rather than
  replacing a hardcoded 2 with 3. No change to the archived algorithm
  or reactivation of this experiment as a simulation policy.
- Tests used the native extension installed in `.venv`. It was not rebuilt,
  and a source-to-binary fingerprint was not verified in this assessment.
- No new GPU parity or performance claim was verified.

A separate small continuation check used the accepted basket profile with
recent-count transparency and endogenous strength `0.5` at `16/8/4`. Six
uninterrupted cycles matched three cycles plus checkpoint/load plus three
cycles: all **70 state arrays**, state scalars, and metric history were identical.
This verifies ordinary resume for that fixture, not interruption between the
two checkpoint file replacements.

The Python and Rust cores are large: `legacy_cycle.py` has over 2,800 physical
lines and Rust `lib.rs` has over 10,000. Rejected execution experiments remain
reachable through flags, increasing the risk of accidental path selection and
inconsistent updates between implementations.

### Stored Runs

The latest large-population run ends at cycle `2000`:

`runs/agentbasket_endog_std_s05_10000_100_30_100_seed2021_pilot_20260517`

Its stored configuration differs from the strength-0.5, `3000/100/30` runs
only in population and seed. The comparison uses seeds `2009`, `2013`, `2017`;
seed-2009 cycle-2000 data are in its `resume1500_to3000` directory.

| Metric at cycle 2000 | 10k, seed 2021 | Mean of three 3k runs |
|---|---:|---:|
| Achieved living standard | 26.92 | 22.00 |
| Fixed-basket living standard | 4.13 | 3.95 |
| Living-standard median | 24.30 | 19.65 |
| Living-standard Gini | 0.280 | 0.305 |
| Physical production per agent | 11.247 M | 9.643 M |
| Rare exchange-media score share | 45.0% | 50.4% |
| Rare value-weighted merchant-money score share | 7.1% | 9.3% |

Endpoint differences must be compared with common observation windows:

| Mean over sampled cycles 1500-2000 | 10k | Mean across three 3k runs |
|---|---:|---:|
| Achieved living standard | 22.38 | 21.47 |
| Fixed-basket living standard | 3.69 | 3.55 |
| Physical production per agent | 9.544 M | 9.216 M |
| Living-standard Gini | 0.295 | 0.306 |
| TCE/output valuation | 20.50% | 20.51% |
| Spoilage/output valuation | 4.79% | 5.18% |
| Rare exchange-media score share | 42.7% | 49.1% |
| Rare value-weighted merchant-money score share | 7.1% | 10.1% |

The endpoint living-standard premium is about 22%, but the window premium is
only about 4.2%. Population and seed are confounded, and cycle phase matters.
This supports a functioning 10k model and possible small scale benefits, not a
measured causal population effect.

The final 10k checkpoint has finite stock, needs, prices, efficiency, and time
arrays, no negative stock, and no retailer purchase-price-above-sale-price
violations at a `1e-6` threshold. This is a useful anomaly screen, not proof of
every economic constraint throughout the run.

Runtime evidence:

- 10k, cycle `700 -> 2000`: `45,580.94 s`, about `35.06 s/cycle`.
- 3k, seed 2017, cycle `3000 -> 5000`: about `11.2 s/cycle`.
- Different maturity windows make these imperfect performance comparisons.
  Their roughly proportional population scaling does not demonstrate a major
  GPU acceleration of the accepted path.

## Main Gaps

### Information Boundary

`LegacyCycleRunner._evaluate_market_prices` builds market-wide production-cost
prices and updates one shared `market.elastic_need` vector. The
`_effective_need_vector` and `_effective_need_value` methods use it in agents'
consumption requirements, inventory decisions, and exchanges.

Source clarification after the user's cultural-demand observation:
`EmergentMoney.pdf` section 3.3 (printed page 16 / PDF page 18) explicitly bases
culturally modified additional demand on average production costs rather than
private values. Printed page 12 / PDF page 14 restricts direct imitation to
consumption patterns. The original C likewise maintains a shared elastic
vector. The initial assessment treated this assumption too strictly as an
unresolved information violation. It is an intentional cultural environment,
not automatically a private-market-information bug.

See `CULTURAL_DEMAND_AND_PRIVATE_VALUES.md` for source details, the baseline-floor
difference from C, and the distinction between cultural demand and private
valuation. Aggregate information still influences needs indirectly: culture is
population-wide and gradually updated, not explicitly diffused through local
contacts. Document that limitation without claiming fully local cultural
causation or requiring a private-price basket as a correction.

- Retain the shared basket as the report-consistent reference assumption.
- Verify its baseline floor, normalization, and separation from private prices.
- Test isolated-agent private decisions with the cultural environment fixed;
  separately test the allowed environmental update.
- Define what seller-reputation messages disclose, when they are observed,
  how they decay, and whether conveying them costs anything. Reading a direct
  acquaintance's aggregated reputation array is the current communication
  assumption, not a measured information channel.

Local cultural diffusion is an optional future model revision, not a necessary
repair. Replacing cultural cost-driven demand with private-price elasticity
would change the report's intended mechanism and requires a controlled study.

### Demand-Scaled Standardization

The reputation signal depends on observations, but its learning scale also uses:

```text
scale = max(history * (base_need / mean_base_need) ** need_power, 1)
```

With 100 goods, history `4`, and need power `0.5`, the scale is approximately
`1.00` for g0, `1.72` for g24, and `6.88` for g99. Identical observed experience
therefore creates a stronger reputation signal for low-demand goods.
`test_endogenous_standardization_uses_direct_friend_reputation_and_need_scale`
explicitly checks this asymmetry.

Current runs have no exogenous durability advantage. Their learning rule is
nevertheless not neutral across demand ranks. Distinguish the observation-driven
signal from this extra modeling assumption.

Primary ablation: compare need power `0.5` with `0.0`, paired by seed, holding
all other settings fixed. At `0.0`, count scales are equal across goods. A loss
of rare-money dominance is a result to explain, not a failed experiment.

### Money And Welfare Measurements

Exchange-media and merchant-money shares are shares of diagnostic scores. They
are not automatically fractions of traded units or monetary transaction value.
Inventory circulation also includes supply-chain intermediation.

Achieved living standard sums fulfilled quantities and divides by summed
baseline quantities. Shared initial production-time calibration makes this
useful internally. It remains a basket-dependent consumption index rather than
a general estimate of subjective welfare, GDP, real income, or purchasing power.
Report it alongside fixed-basket coverage, distributions, and unmet aspirations.

Needed additions:

- A dictionary specifying each metric's numerator, denominator, window, units,
  and interpretation.
- Sampled transaction/lot records for acquisition into inventory, later barter
  disposal, terminal consumption, and transaction loss. Reuse supports a
  circulation interpretation but alone does not prove monetary intention.
- Sampled path diagnostics separating terminal delivery from repeated
  circulation, symmetric in both sides of barter.
- Production-time records captured at production events; historical output
  divided by later efficiency cannot reconstruct past labor exactly.
- Per-good flow reconciliation: opening stock plus production equals closing
  stock plus consumption plus transaction loss plus spoilage, within explicit
  numerical tolerances.

Keep all these diagnostics outside agent decisions.

### Cycle Detection

`analytics._dominant_autocorrelation` selects a lag in differences of trade
volume. `analyze_history` labels a cycle detected above a strength threshold.
The lag counts observations without using their cycle coordinates. Sampling
every five cycles therefore changes a displayed period's meaning. Short-lag
correlation alone does not establish macroeconomic recession cycles.

Use cycle coordinates, consistent sampling, maturity windows, detrending, and
drawdown/recovery events across production, consumption, trade, and inventories.
Test monotone growth, noise, periodic signals, irregular observations, and a
one-off crisis. Report recurrence and uncertainty rather than one definitive
period.

### Run Reliability And Provenance

Each checkpoint file is atomically replaced, but NPZ and JSON are replaced
separately. An interruption between them can leave arrays and metadata from
different cycles. There is no paired generation identity/checksum. Missing
arrays are silently left at defaults, although some reputation arrays affect
behavior.

Sampled metrics are written before their checkpoint. A crash may leave rows
ahead of the resumable state; appending on resume may duplicate cycles.
`summary.json` is overwritten on each continuation and records segment runtime.

Required improvements:

- One writer per directory, using an OS-owned lock and clear PID ownership.
- Generation-labelled checkpoint pairs, an atomic pointer, and a retained
  previous complete generation.
- Explicit schema migrations separating observational fields from decision
  state; reject unknown missing decision state.
- Resume reconciliation of metric rows to the committed checkpoint.
- A manifest with source revision/dirty-state identity, configuration hash,
  native binary hash, environment versions, timing settings, and parent state.
- Per-cycle/phase timing and a lightweight heartbeat independent of checkpoints.
- Graceful stop requests and a wall-clock run limit at safe boundaries. An
  estimated target cycle is not a 12-hour stop condition.
- One launcher/status/resume interface with worker/priority controls and clear
  dashboard run identity.

## Project Goals

| Goal | Testable outcome | Evidence required |
|---|---|---|
| Explain money emergence | Conditions for acceptance of goods for later exchange | Mechanism ablations, circulation diagnostics, multiple seeds |
| Explain endogenous crises | Inventory, valuation, learning, and distribution mechanisms behind downturns | Time-resolved accounting and interventions |
| Explain welfare and inequality | Who benefits from specialization and intermediation | Consumption distributions, persistent shortfall, mobility and time cost |
| Test network spillovers | Brokerage benefits distinct from degree, talent, and prior success | Lagged exposure, degree-preserving rewiring, controlled interventions |
| Build an efficient research instrument | Reproducible mature 10k/100/30 runs | Fixed-state benchmarks, checkpoint validation, portable builds |
| Explore institutions later | Effects of taxation, transfers, standards, or changed heuristics | Versioned treatment comparisons against a characterized baseline |

First deliverable: a mechanism paper and reproducible experiment package
explaining regimes of commodity-money emergence. A robust result that common
goods suffice in some conditions is as useful as rare-good monetary dominance.

Network-spillover and crisis papers can follow as focused studies. Earlier
rich-neighbor evidence partly uses older heuristics and must be replicated on
the accepted model. Increasing population at fixed degree changes the wider
reachable network; geographic commuting areas additionally require explicit
geography, access costs, or community structure.

Policy experiments initially establish mechanisms within this model. Real-world
prescriptions require external validation/calibration. Complete a systematic
literature review before making novelty claims; the existing source plan does
not prove uniqueness.

## Staged Plan

### Stage 1: Reproducible Reference

- [ ] Export compact May-run benchmark/result summaries; preserve full
  checkpoints outside Git in at least two locations.
- [ ] Add manifests and native-build fingerprints.
- [ ] Provide named `exact` and `agent-basket` profiles with resolved parameters;
  make abandoned wave/session variants explicit archived diagnostics.
- [ ] Diagnose the failing hybrid test or deliberately archive its path/tests.
- [ ] Consolidate launch/resume/status and checkpoint generations.
- [ ] Add CPU CI and a source-built Rust validation job.

Gate: a clean checkout builds the chosen native version, supported tests pass,
interruption/resume matches uninterrupted execution on small fixtures, and a
second writer cannot overwrite a run.

### Stage 2: Information And Measurement Audit

- [ ] Map every decision input to an allowed observation or explicit environment
  assumption, including elastic baskets and reputation.
- [ ] Add the metric dictionary and per-good flow balances.
- [ ] Use cycle coordinates for reported periods and test sampling invariance.
- [ ] Add sampled circulation and actual production-time accounting.
- [ ] Document the report-consistent cultural environment and test private
  information isolation conditional on that environment. Keep local cultural
  diffusion as an optional versioned experiment, not a required correction.

Gate: information counterexamples have known explanations, monetary/welfare
indices have stable definitions, and sampling does not change reported meaning.

### Stage 3: Stronger Tests And Modularization

- [ ] Test stock/time constraints, two-sided TCE accounting, retailer margins,
  contact replacement, and cache invalidation on exhaustion and replenishment.
- [ ] Verify that all requested acquaintances and goods remain evaluated.
- [ ] Compare short decision traces on fixed checkpoints between Python/Rust
  and between cached/uncached basket implementations.
- [ ] Test reputation isolation and the specified expiration of observations.
- [ ] Split Rust into search, basket/cache, commit/accounting, behavioral
  updates, and bindings, one trace-checked extraction at a time.
- [ ] Clarify build/backend selection and isolate deprecated paths from profiles.

Gate: refactoring preserves the chosen reference at accepted precision. Record
near-tie alternatives. Differences materially below TCE may be acceptable;
conservation and forbidden-information violations are not numerical tolerances.
Check directional effects across seeds when small decisions diverge.

### Stage 4: Mature-State Profiling And Acceleration

- [ ] Benchmark fixed growth, crisis, and mature snapshots, including 10k c2000.
- [ ] Measure scoring, list maintenance, revalidation, commit, period updates,
  diagnostics, serialization, and scheduling separately.
- [ ] Optimize buffers, dependency-aware invalidation, and read-only scoring.
- [ ] Benchmark CPU worker counts with stable tie order and sequential commits.
- [ ] Prototype a bounded, tiled GPU scorer for the active agent; include data
  movement and synchronization in timings.
- [ ] Adopt it only after mature-state performance and trace/phenomenon gates.

Initial target: at least `2x` measured improvement over the roughly 35 s/cycle
10k anchor on comparable hardware. This is a target, not a forecast. Independent
run throughput is a separate opportunity for multiple machines.

Search cost depends on `N * F * G * G` and repeated replans. Parallelism does
not make additional goods/friends free. A full 10k/100/30 float32 candidate
score tensor alone is about 12 GB, before masks and intermediates. Stream and
reduce it instead. Per-agent tiles are smaller, but repeated small sequential
GPU calls can have poor throughput.

### Stage 5: Focused Research Experiments

First matrix, 100 goods and 30 acquaintances throughout:

| Cells | Purpose |
|---|---|
| Strength 0.5, need power 0.5 versus 0.0 | Isolate demand-scaled reputation learning |
| Strength 0.0, recent-count transparency | Control for the added reputation mechanism |
| Seeds 2009, 2013, 2017 across these cells | Reduce seed confounding and inspect phase variation |

Start with a short operational pilot, then `3000` cycles for this initial
matrix. Use the historical 5000-cycle rebound to justify extending a
pre-specified subset when recurrence/persistence is the question. Compare common
windows, not just endpoints. A later cultural-demand sensitivity study may
compare frozen/slower culture or local consumption-pattern diffusion after its
observation inputs are defined; the shared basket remains the reference.

Next compare 3000 and 10000 agents with matched seed panels at degree 30.
Separately vary degree, for example 20/30/60/100, at fixed population. Keep
demand, production-time budgets, and learning calibration fixed within each
comparison. A seed shared across population sizes is a replication aid, not a
one-to-one matched-agent causal design.

Later vary durability independently of demand rank, reputation memory, reserves,
and information costs one mechanism at a time. Add institutions after the
untreated economy is characterized.

Pre-specify observation windows, circulation/persistence measures, welfare and
shortfall outcomes, crisis drawdown/recovery criteria, and anomaly termination
rules. Report variation across runs: repeated cycles are not independent
replications.

## Immediate Recommendation

Start with Stage 1 and the Stage 2 information/measurement checks. Preserve
accepted per-agent basket ordering and the report-consistent shared cultural
basket. Prepare the demand-neutral reputation ablation while profiling mature
checkpoints. This makes later speedups and monetary findings interpretable
before scheduling another exploratory overnight run.

Related documents: `PHENOMENON_BASELINE.md`, `MODEL_INFORMATION_BOUNDARY.md`,
`CULTURAL_DEMAND_AND_PRIVATE_VALUES.md`,
`MONEY_EMERGENCE_DIAGNOSTIC_PLAN.md`, `RESEARCH_MECHANISM_AND_HYPOTHESES.md`,
`EXACT_OPTIMIZATION_PLAN.md`, and `DEVELOPMENT_ENVIRONMENT.md`.

## 2026-10-04 Acceleration Follow-Up

The isolated packed-input/target-cache/full-key-radix experiment has reached
Stage 4's initial 2x target in three matched mature fixtures, including 10k.
It preserves the existing per-agent economic publication order and all
configured opportunities. Do not infer that Stage 2's heuristic audits or
report-level money emergence are resolved by that computational parity.
The protected production DLL is unchanged; qualification and integration
remain explicit. Approximate priorities, lazy ranking and staggered economic
timing add no measured benefit over the exact packed candidate so far.

See [BASKET_ACCELERATION_EXPERIMENTS.md](BASKET_ACCELERATION_EXPERIMENTS.md)
for the repeated timings, native hashes, trace screen and separate GPU-local
versus asynchronous-dyadic next gates. Preserve the historical rejected GPU
full-list round trip and complete-agent shadow results when planning either.

## Realismi ja rinnakkaisuus

**Suositus.** Jäädytä nykyinen Rust-versio tekniseksi vertailukohdaksi. Tutki
ensin saman parin edestakainen vaihto ja jaksolaskurien aikaraja. Kumpikin
voi muuttaa agentin kysyntää, oppimista ja verkostoa. Nopeutuskokeet voi
tehdä erikseen samalla lähtötilalla. Paras kohde on yksittäisen vuoron
sisäinen laskenta sekä lähivuorojen hintavertailun ennakointi. Kauppa on
edelleen sitova ennen seuraavaa valintaa.

### Aineisto ja rajaus

Lähteenä on Risto Linturin [TKK-ICS-R40 (2010)](EmergentMoney.pdf),
erityisesti luvut 3–5. Alla käytän raportin **painettuja sivuja**,
PDF-lukijan sivu on kaksi suurempi. [C-viitteen](Working_Legacy_Code_Reference.pdf)
osalta vertasin suoritettavia lauseita. Selityskommentit eivät ratkaise
tulkintaa. Tiedostossa on mm. POPULATION 300, MAXGROUP 10 ja SKILLS 31.
Se ei ole näyttö raportin 3 000/30/100 ajon täsmällisestä ohjelmaversiosta.

| Tunnus | Tallennettu tila | Siemen | Tulkinta |
|---|---|---:|---|
| A | 3 000/100/100, kierros 500 | 2009 | kypsä, legacy-volume |
| B | 10 000/100/30, kierros 2 000 | 2021 | kypsä, recent-count, maine- ja reservipaino 0,5 |
| C | 10 000/100/100, kierros 13 | 2009 | nuori, legacy-volume, verkosto muodostuu |

Kaikki määritellyt kaveripaikat ja tuotteet ovat käytössä. A ja B eivät ole
kontrollipari, koska muutakin kuin väkiluku vaihtuu. C ei kuvaa kypsää
100 kaverin verkostoa. Ensimmäisillä 512 vuorolla C:ssä oli keskimäärin
23,54 tunnettua kaveria. Tyhjää paikkaa ei voi käyttää vastapuolena.

1. Tallennushetkellä koko väestöstä tarkistettiin toteutuneen kulutuksen
   laskentaperuste ja oman vuoron jälkeinen vaihto.
2. Seuraavan kierroksen kaikilla 23 000 vuorolla laskettiin tavoitetaso
   itsenäisesti ennen agentin toimintaa. Kaikki vastasivat Rustia. Myös
   vaihtoehdot laskettiin aina **samasta yksittäisestä päätöstilasta**.
   Niitä ei syötetty talouteen. Tämä eristää välittömän päätösvaikutuksen.
3. Ensimmäiset 512 vuoroa per tila jäljitettiin tarkasti. Varastot
   täsmäytettiin kummankin vaihtoistunnon jälkeen. Jäljitettävän ja
   optimoidun Rustin lopputaulukot, yritykset ja hyväksymiset täsmäsivät.
   Erillinen GPU-tarkistus täsmäsi Rustiin myös laskureissa ja metatiedoissa.
4. Erillisessä toistossa käytiin läpi **kaikki** näiden kolmen seuraavan
   agenttikierroksen varastovaihdot. Tarkistettiin aloittajan varasto jokaisen
   istunnon päätyttyä. Ei markkinapäätöstä, pitkiä ajoja eikä kellotettua
   nopeusvertailua näissä uusissa tarkistuksissa.

### 1. Vaihto voi jatkua ilman tavaran siirtymistä

**Jatkotulos:** [Varastotarkkuuden ja vastakauppojen nelikenttäkoe](#varastotarkkuuden-ja-vastakauppojen-nelikenttäkoe)
erottaa fyysisen kirjausvirheen ja toimintasäännön. Alla olevat alkuperäiset
luvut koskevat muuttamatonta vertailuversiota.

**Todettu numeerinen virhe ja erillinen kannustinongelma.** A:ssa agentti
190 ja kaveri 2983 vaihtavat tuotteita g40 ja g73. Varastovaiheen viimeiset
9 990 yritystä vaihtavat suuntaa joka kerta. Yhteensä hyväksytään 9 999
kauppaa 10 000 yrityksestä. Kun vain tämän istunnon rajaa nostettiin sadalla,
kaikki seuraavatkin sata hyväksyttiin. Tämä ei todista ääretöntä silmukkaa.

| Viimeiset 100 ennen rajaa | g40 | g73 |
|---|---:|---:|
| 190:n muutos kauppojen määristä ennen varastopyöristystä | −37,330 | −2,956 |
| 2983:n vastaava muutos | +36,471 | +2,154 |
| Kirjattu varastomuutos kummallakin | 0 | 0 |
| 190:n kahden vierekkäisen float32-luvun etäisyys | 16 | 4 |

Yksittäinen 1–3 yksikön siirto voi kadota suureen varastoon. Molempien
varastot palaavat lähtöarvoihinsa 9 922 peräkkäisessä, osin päällekkäisessä
kahden kaupan ikkunassa. Tapahtumalaskurit silti kasvavat. Kitka lasketaan
aiotuista virroista. Kokemusta, tuttavuutta ja tulevia hintoja voi syntyä
ilman vastaavaa nettomuutosta. Paikallinen virhe voi olla suurempi kuin
kaupan koko, joten TCE/10 ei oikeuta sen sivuuttamista.

Miksi molemmat suunnat ovat houkuttelevia? Agentti 190 on g40-tuottaja.
Sen yksityinen ostoraja on 0,04270 ja myyntiraja 0,02036. Tuottajalla
ostoraja saa ylittää myyntirajan. Jälleenmyyjällä erillinen suoja estää sen.
Molempien tuotteiden ja molempien osapuolten ostoraja/myyntiraja-suhteiden
tulo kerrottuna neljällä suuntakohtaisella läpinäkyvyydellä on tässä yli
yhden. Se on kahden positiivisen vaihtosuunnan välttämätön ehto tavallisilla
positiivisilla hinnoilla. Molemmat havaitut pisteet ovat positiivisia.
Samanaikainen kalliilla hankkiminen ja halvalla luovuttaminen täysin
vaihdettavalle samalle varastolle ansaitsee erillisen testin. Pelkkä
tarkkuuden lisääminen ei poista tätä kannustinta.

| Varastovaiheet koko väestöstä | A | B | C |
|---|---:|---:|---:|
| Hyväksyttyjä vaihtoja | 166 162 | 771 776 | 1 451 565 |
| Välitön saman vastapuolen käänteisvaihto | 20 902 | 14 703 | 10 242 |
| Aloittajan kumpikaan varasto ei muutu yksittäisessä vaihdossa | 9 959 | 44 | 0 |
| Yritysrajaan päätyneitä istuntoja | 2 | 4 | 0 |
| Niiden yhtäjaksoiset käänteissarjat, kauppoja | 9 990 ja 9 982 | 2 863–2 956 | ei yhtään |

Jokainen vastakauppa ei ole virhe. A:n kaksi pitkää sarjaa kattavat noin
12 % hyväksytyistä varastokaupoista. B osoittaa, että pitkä sarja syntyy
myös silloin kun aloittajan varasto yleensä muuttuu. C:ssä ilmiö ei selitä
nykyistä hitautta. Tapahtumaosuus ei ole nopeutuskerroin.

**Seuraava koe.** Pidä ensin varastot ja niiden vähennykset oikeasti
float64-tarkkuudella kummallakin osapuolella tai kanna pyöristysjäännös
mukana. Vertaa samasta lähtötilasta agentin 190 istuntoa. Kirjaa jokaiselle
tuotteelle alkuvarasto + tuotanto − kulutus − pilaantuminen − TCE −
loppuvarasto. Vaadi kaupasta kirjattavat suureet yhteensopiviksi ennen
oppimista. Erottele jäljelle jäävä vastakauppa tarkkuusvirheestä. Testaa
erillisenä heuristiikkana, edellyttääkö saman kumppanin välitön peruutus
uutta tietoa, muuttunutta hintaa tai ulkopuolista tarvetta. Älä estä
välitystä kolmannelle osapuolelle tai myöhempää aitoa täydennystä.

Lähteet: [Rust, hinnoittelu](native/legacy_search/src/lib.rs#L3275),
[kaupan kirjaus](native/legacy_search/src/lib.rs#L9252),
[CUDA](src/emergent_money/backend/basket_session_kernel.cu#L137),
[yksittäinen toisto](experiment_results/basket_realism_roundtrip.json),
[kaikki varastovaiheet](experiment_results/basket_realism_roundtrip_scan.json).

### 2. Elintasotavoite reagoi jakson katkaisuun

**Vahva virhe-epäily.** Olkoon d agentin nykyinen tarve, x varasto − 1,5d,
s tähän mennessä kirjattu myynti ja p edellisen oman vuoron lopussa
kirjattu myynti. Kun x on vähintään nolla ja viimeaikainen myynti ylittää x:n,
varallisuuteen lisätään

    min(x, 2 × (s − p + d)) × oma myyntihinta

Kun p > s + d, ylijäämästä tulee velan kaltainen vähennys. Esimerkiksi
tarpeella 2, varastolla 6, myynnillä 0 ja edellisellä myynnillä 12 saadaan
kolmen yksikön ylijäämästä −20 hinnalla yksi. Tämä ei ole pilaantuminen,
yksityisen hinnan alennus eikä malliin kirjattu hävittämismaksu. Sääntö
löytyy myös C:n evaluatestock-funktiosta. Raportin §3.3–3.4 ei esitä sitä.

C:n endmyperiod tallentaa omalla vuorolla kertyneen myynnin. evolution
vähentää tallennetun summan vasta seuraavan oman vuoron alussa.
Oman vuoron jälkeen syntynyt myynti siirtyy siis seuraavaan päätökseen.
Evaluatestock vähentää edellisen myynnin vielä arvostuskaavassa. Nykyinen
yhteinen reset nollaa määrät kaikilta jo ennen ensimmäistä agenttia.
Myöhäiset kaupat vaikuttavat edelleen varastoon, tapahtumamääriin ja
diskontattuun historiaan. Jakson myynti- ja ostomääristä ne kuitenkin
puuttuvat seuraavalla omalla vuorolla. Tästä voi syntyä järjestysharha.

| Yhden vuoron vastakoe, koko väestö | A | B | C |
|---|---:|---:|---:|
| Negatiivista arvostuskattoa käytettiin vähintään kerran | 2 973 | 9 712 | 7 640 |
| Tavoite korkeampi, jos vain negatiivinen katto rajataan nollaan | 2 404 | 6 225 | 2 789 |
| Näistä lasku vaihtuu nousuksi edellisestä tavoitteesta | 1 422 | 4 283 | 2 104 |
| Tavoite korkeampi, jos vain myöhäinen myynti lisätään s:ään | 716 | 2 755 | 813 |
| Näistä lasku vaihtuu nousuksi | 342 | 1 220 | 570 |
| Myöhäisen myynnin lisäys nostaa tavoitetta, ensimmäiset / viimeiset 512 | 170 / 36 | 219 / 72 | 48 / 7 |
| Oman vuoron jälkeen kertynyt osuus myynnistä / ostoista tallennushetkellä | 32,9 / 23,1 % | 33,3 / 24,3 % | 46,7 / 39,0 % |

Nämä ovat **tavoitteita**, eivät toteutunutta kulutusta. Nollalattia voi
johtaa myös liialliseen optimismiin. Lukuja ei voi laskea yhteen, eikä
myyntilisäys ole kokonainen C-toisto. Järjestysriippuvuuden tutkimiseksi
erota oma päätösjakso ja kalenterikierros. Pidä raportointilaskurit erillään.
Kokeile 2 × 2 -asetelmaa, jossa aikaraja ja arvostuksen nollalattia muuttuvat
toisistaan riippumatta. Sama lähtötila ja sama vuorojärjestys joka haarassa.
Mittaa myös alitusten osuus, kesto ja syvyys sekä asema vuorojonossa.

Lähteet: [reset](src/emergent_money/legacy_cycle.py#L130),
[oma päätös](native/legacy_search/src/lib.rs#L3548),
[oman vuoron päättäminen](native/legacy_search/src/lib.rs#L3416),
[CUDA](src/emergent_money/backend/basket_population_stages.cu#L41),
[kaikki päätösvertailut](experiment_results/basket_realism_parallel_audit.json).

### 3. Muut erot alkuperäiseen

**Tuttavuuden suunta, vahvistettu toteutusero.** Raportin §3.2 s. 15
erottaa oman satunnaisen uudistamisen ja saapuvasta kaupasta seuraavan
arvioinnin. C:n makenewfriends(me, FALSE) kirjoittaa oman listan.
[Python](src/emergent_money/legacy_cycle.py#L2786) tekee samoin.
[Rust](native/legacy_search/src/lib.rs#L2900) käyttää
[vastalinkin muodostajaa](native/legacy_search/src/lib.rs#L6743), samoin
[CUDA](src/emergent_money/backend/basket_population_stages.cu#L131).
Pienessä kokeessa 0 arpoi 3:n. Python lisäsi 3:n nollan listalle,
Rust 0:n kolmosen listalle. Ensimmäisistä 512 vuorosta 510 / 512 / 511
muutti arvotun agentin listaa A/B/C:ssä. Omaan ylijäämävaiheeseen ei
siten saada aiottua uutta kontaktia, ja toinen voi menettää kontaktinsa
ilman kohtaamista. Korjaa kokeessa vain satunnaisaloite. Kaupan yhteydessä
syntyvä vastalinkki on eri asia. Testaa tyhjä, täysi ja epäsymmetrinen
verkosto, valittu poistuva paikka, muistien nollaus ja tarjousvälimuisti.

**Yhden kaverin hylkäys sulkee muita vaihtoehtoja.** Raportin §3.5 s. 17
tarkastelee kaikkia paikallisia vaihtoehtoja. C:n fexchangeindex poistaa
kaveri–lahja-parin, kaikkien kaverien poisto liittyy oman tavaran loppumiseen.
[Rust](native/legacy_search/src/lib.rs#L9126) ja
[CUDA](src/emergent_money/backend/basket_session_kernel.cu#L500)
merkitsevät epäonnistumisen avaimella (tarve, tarjottu tuote) koko istunnolle.
Myös pairwise-asetuksella. Neljän agentin kokeessa ensimmäisen kaverin
erä jää puskurin jälkeen 0,49167:ään, alle minimin 0,5. Kumpikaan ei käy
kauppaa. Kun ensimmäinen poistetaan, toinen toimittaa 9,66667.

| Ensimmäiset 512 vuoroa | A | B | C |
|---|---:|---:|---:|
| Kulutushylkäys, muu paikallisesti mahdollinen kaveri / kaikki hylkäykset | 16/131 | 213/687 | 46/178 |
| Sama varastovaihdoissa | 1 501/4 624 | 5 731/14 958 | 741/4 115 |

Vaihtoehtoarvio käyttää samaa tarvetta ja lahjaa, pisteiden etumerkkiä,
paikallisia varastoja, vastaanottokykyä ja pyöristystä. Laskenta käyttää
istunnon jälkeistä linkkitaulua ja jäljitettyä varastoa. Se ei rekonstruoi
kaikkia hakukursoreita tai seuraavia valintoja. Luvut ovat seulonta,
eivät menetettyjen kauppojen lukumääriä. Käytä vastapuolittain rajattua
hylkäystä ja kelpoisuuden palautusta relevantin tilan muuttuessa. Pidä
todellinen oman tarjonnan loppuminen edelleen tehokkaana yhteisenä ehtona.

**Kirjanpito ja raharooli.**

- TCE on molempien suuntien bruttolähetyksen ja nettosaannin erotus.
  Pilaantuminen on erillinen varastotapahtuma (§3.7 s. 18–19).
  Pienessä kokeessa aloittaja luovuttaa 13,963 mutta sen myynniksi kirjataan
  10,472. Vastapuolen 12,889 kirjataan bruttona. Sama epäsymmetria näkyy
  C:ssä. [Myynti](native/legacy_search/src/lib.rs#L9270) vaikuttaa
  [roolivalintaan](native/legacy_search/src/lib.rs#L3152) ja varastorajaan.
  Erittele kummallakin puolella lähtenyt, vastaanotettu ja hävinnyt määrä.
- Alle 0,5:n jäämä nollataan myös C:ssä. Esimerkin 10 yksikön tarve näyttää
  täytetyltä. A/B/C-otoksissa näin poistui 185 / 592 / 3 611 yksikköä,
  noin 0,0017 / 0,0018 / 0,122 % välittömään kulutukseen vaihdetusta määrästä.
  Vaikutus voi painottua g0:aan. Yhden yksikön turvamarginaali estää myös
  perustasolla g0:n vastaanoton vastalahjana ei-kauppiaalle, koska silloin
  vaaditaan varasto < 1 − 1. Tämä ei estä kaikkia g0-kauppoja.
- [Reservi](native/legacy_search/src/lib.rs#L4762) yhdistää tapahtumakertoja
  ja määriä sekä summaa ostot ja niiden osajoukon, varastoon tulleet ostot.
  Varastosisäänvirta on A/B/C:ssä 99,95 / 99,73 / 99,64 % viimeaikaisista
  ostoista. Summa on siis lähes kaksinkertainen ostoihin nähden, vaikka
  minimit, painot ja rajat vaimentavat vaikutusta. Erillinen reservipaino
  on nolla A:ssa ja C:ssä. Paikallinen likviditeettipaino on kaikissa yksi.
  Mittaa tapahtumia aikayksikössä, määriä kulutuspäivissä ja ostojen
  sisäänvirta kerran. Jos halutaan lisäpaino, määrittele se avoimesti.
- [Läpinäkyvyys](native/legacy_search/src/lib.rs#L3425) on suunnattu.
  Legacy-volume käyttää myös ostokertojen lukua jaettuna alkuperäisellä
  tarpeella ja simulaation iällä. Se suosii pienitarpeista tuotetta samalla
  tapahtumamäärällä ja rasittaa myöhään syntyneitä linkkejä. Recent-count
  painottaa viimeaikaisia tapahtumia. B:n lisäsignaali lukee kaverin muihin
  suhteisiin perustuvaa mainetta. Tiukalla havaintorajalla tämä vaatii
  erikseen näkyvän tiedonvälityksen tai painon nollaamisen vertailuajossa.
- [Exchange-media](src/emergent_money/analytics.py#L242) saa nollan, jos
  kitkahävikkiä ei ole, vaikka tavara kiertäisi laajasti. Säilytä tämä
  kiinnostavana kitkan mittarina. Raportin s. 19–22 kuviin 2–5 vertailussa
  näytä erikseen g0–g2:n suurimman tuottajan osuus, tuotanto per asukas,
  kierron suhde kulutukseen, omien ostorajojen jakauma suhteessa kustannukseen
  sekä varastoon hankitun tavaran edelleenluovutus eri kumppanille. Laske
  molemmat vaihtosuunnat ja raportoi nopeat palautukset erikseen.

**Tietoiset mallivalinnat ja epäselvät kohdat.**

| Raportti | Nykyinen käytäntö ja vaikutus |
|---|---|
| §3 s. 14, §3.5 s. 17, kukin agentti kokonaan, tarpeet erikseen | Järjestys säilyy, mutta korissa kilpailevat eri tarpeiden tarjoukset ja jokainen sitova kauppa käynnistää uuden valinnan. Tämä on hyväksytty malliero. |
| §3.3 s. 15–16, lisäkysyntä joustaa yhteisen tuotantokustannuksen mukaan | Perustarve + (tavoite − 1) × elastinen lisäkori on perusteltu. Yhteinen kulttuuripaino ei edellytä muiden yksityisten hintojen tuntemista. C skaalaa koko elastista koria. [Nykyinen kustannus](src/emergent_money/legacy_cycle.py#L2741) käyttää tuotantoa ja oppimisen jälkeistä tehokkuutta, joten toteutunut ajankäyttö kannattaa kerätä erillisenä. |
| §3 ja §3.3, käyttämättä jäänyt aika kasvattaa kulutusta, osavaiheita toistetaan | Tavoitetta ohjaavat nyt varallisuus, epäonnistuminen ja aikavelka. [Leisure-tuotanto](native/legacy_search/src/lib.rs#L2989) täyttää varastoa taidottomissa tuotteissa, vaikka §3.4 rajaa varastotuotannon lahjakkuuksiin. C-viitteen aktiivinen polku erosi jo raportista. |
| §3.1 ja §3.4, sama aika kaikille | [Oma tuotanto](native/legacy_search/src/lib.rs#L3641) skaalaa puuttuvat määrät ajan loppuessa. C:n produceneed täytti puuttuvat tarpeet myös velaksi. Nykyinen aikaraja on perusteltu. Tarkista erikseen, voiko lisätavoite syrjäyttää perustarpeen suhteellisessa skaalauksessa. |
| §3.1 ja §3.4, lahjakkuus +50 %, osuus ristiriitaisesti 50 % tai 20 % | [Alustus](src/emergent_money/initialization.py#L28) alkaa tehokkuudella 2,0 ja yhden peruskorin varastolla. Lattia 1,5, osuus 20 %. Raportin §4 alkaa omalla tuotannolla. |
| §3.4, kokemus suhteessa saman ajan tarpeisiin | [Oppiminen](native/legacy_search/src/lib.rs#L3134) käyttää perustarvetta, historiaa 4 ja lisäystä 1. Diskontolla 0,8 vakion virran painosumma ennen diskonttausta on 5. Kertoimet, lahjakkuusraja ja muutosrajat vaikuttavat. Erota perus- ja toteutuneen tarpeen nimittäjät kokeessa. |
| §3.7, ylimääräinen varasto pilaantuu osittain | [Oletus](native/legacy_search/src/lib.rs#L3392) aktivoi pilaantumisen vasta yli kaksinkertaisen rajan ja oman varastotavoitteen jälkeen. Raja vaikuttaa pitkien ketjujen kustannuksiin. |

**Mittausvirhe.** [Elintasolaskenta](src/emergent_money/analytics.py#L1063)
käyttää päätöksen jälkeen päivitettyä elastista koria, vaikka jakson tarpeet
syntyivät edellisillä painoilla ja aktivoituivat vasta tasolla 1,05.
Kokonaisvolyymin keskiarvon ero on alle 0,000011 kaikissa kolmessa tilassa.
Kiinteän korin keskiarvo on A:ssa 2,300 vs. 2,282, B:ssä 4,133 vs. 4,099
ja C:ssä 1,335 vs. 1,343. B:n suurin henkilökohtainen ero oli 1,314.
Rekonstruktio käyttää edellisiä painoja ja lopun puuttuvia määriä. Se ei
palauta jo nollattuja jäämiä. Tallenna toteutuneet saannit ja kulutus
suoraan ennen markkinapäätöstä. Volyymikerroin ja heikoimmin täytetty
tuotelaji vastaavat eri kysymyksiin.

### 4. Mitä voi laskea rinnakkain?

**Työnjako.** Python ohjaa asetuksia, simulaation vaiheita, mittareita
ja tallennusta. [Rustin koripolku](native/legacy_search/src/lib.rs#L10732)
tekee jokaiselle agentille valmistelun, kulutusvaihdot, tuotannon ja uuden
kontaktin, varastovaihdot sekä päätöspäivitykset. Tila on CUDA-kokeissa jo
laitteella. Aiempi rinnakkainen perustarpeiden tyydytys ennen kaikkien
kauppoja muuttaisi sitä, kenellä on yhä tarve ostaa. Sitä ei pidä palauttaa.

**Uusi mittaus, 512 ensimmäistä vuoroa per tila.** Luettavia rivejä ovat
oma, kaikki nykyiset kaverit ja satunnaisaloitteen kohde. Kirjoitettavia
ovat oma, toteutuneiden kauppojen vastapuolet ja muuttunut satunnaislinkki.
Kahden peräkkäisen vuoron välillä luku–luku sallitaan. Aiemman kirjoitus
ja myöhempi luku tai päinvastoin määräävät järjestyksen. Kirjoitus–kirjoitus
sisältyy tähän. Yhteiset summat on toistettava alkuperäisessä järjestyksessä.

| Mittari | A | B | C |
|---|---:|---:|---:|
| Luettuja / muuttuvia agenttirivejä keskimäärin | 102 / 31,73 | 32 / 27,59 | 25,54 / 24,26 |
| Peräkkäisiä täysin erillisiä vuoroja ryhmässä keskimäärin | 1,03 | 3,58 | 5,22 |
| 16 vuoron ryhmissä aiempi kirjoitus ei koske vuoron lukemia rivejä | 46/512 | 258/512 | 345/512 |
| 16 vuoron ryhmissä laskennallisia suorituskerroksia 512 vuorolle | 444 | 128 | 95 |
| Vastaava tasatyöoletuksen rinnakkaisuus | 1,15 | 4,00 | 5,39 |
| Staattinen vertailu täysin ennallaan, 16 vuoron ryhmät | 330/512 | 445/512 | 501/512 |
| Muuttuneet kaveripaikat / vähintään kerran käytössä olevat paikat | 233/51 200 | 68/15 360 | 11/12 053 |

Kerrosten määrä perustuu jälkikäteen tunnettuihin kirjoituksiin. Ryhmän
ensimmäinen vuoro on aina mukana muuttumattomissa. Arvio olettaa yhtä
pitkät vuorot ja ilmaisen ajoituksen. Koko rivi on karkea tietoyksikkö.
Nämä eivät ole nopeuskertoimia. Esimerkiksi A:n agentti 190 yksin teki
lähes neljänneksen otoksen yrityksistä. Tiedot osoittavat, miksi eri
verkostoihin ei pidä valita samaa ryhmäkokoa.

Staattinen vertailu tarkistaa [Rustin pisteytyssyötteet](native/legacy_search/src/lib.rs#L5680)
ryhmän alussa ja juuri ennen kutakin vuoroa: identiteetti, roolit, hinnat ja
molempien suuntien läpinäkyvyys. Muuttuneiden paikkojen osuus oli vain
0,46 / 0,44 / 0,09 %. Tämä ei ole osuus poistettavasta laskennasta.
Muuttumaton hinta ei vahvista kaupan määrää, järjestystä tai toteutumista.
Uusien kontaktien suuntakorjauksen jälkeen mittaus on uusittava.

**GPU-profiilit.** Näissä erillisissä ajastetuissa, mittauskoodia sisältävissä
512 vuoron otoksissa käytettiin combined-versiota ja neljän agentin
CUDA-graafia. Kaikki kahdenväliset sitoumukset tapahtuvat sarjassa.

| Osaväli sekunteina | [A](experiment_results/basket_realism_gpu_check.json) | [B](experiment_results/basket_realism_gpu_check_10k_mature.json) | [C](experiment_results/basket_realism_gpu_check_10k_early.json) |
|---|---:|---:|---:|
| Yritykset / hyväksytyt | 41 843 / 37 088 | 75 173 / 59 528 | 199 428 / 195 135 |
| Koko mitattu otos | 0,958 | 1,376 | 3,615 |
| Rivihaku ja odotus | 0,314 | 0,498 | 1,233 |
| Voittajan valinta | 0,019 | 0,035 | 0,089 |
| Määrän suunnittelu | 0,198 | 0,331 | 0,954 |
| Kirjaus | 0,085 | 0,135 | 0,435 |
| Yritysrajaan päättyneitä / istuntoja | 1/1 024 | 0/1 024 | 0/1 024 |

Ajastimet sisältävät odotusta ja mittauskuluja. Sisäkkäisiä aikoja ei saa
laskea yhteen tai tulkita kokonaan poistettavaksi työksi. Korjattu
[diagnostiikka](src/emergent_money/basket_gpu_transaction_profile.py#L46)
laskee myös heti viimeisen yrityksen jälkeen tapahtuvan poistumisen.
Vanha nolla ei sulkenut pois rajaan päätymistä. Tavallinen ydin ei muuttunut.
C:ssä tilataulukot vievät 1 356 584 800 tavua ja vaihtovaiheen tilasiirtoja
isännän ja GPU:n välillä oli nolla tavua kumpaankin suuntaan. Ohjaus ja
lopputilan vienti ovat erillisiä. Suurempi näyttömuisti auttaa erityisesti
useita riippumattomia ajoja, yksittäisen kauppaketjun viive jää ratkaistavaksi.

**Koko kierroksen mittakaava.** [Aiempi vertailu](SCALING_AND_ACCELERATION_PLAN.md#L1785)
sisälsi markkinapäätöksen, raportoinnin ja tallennuksen. Kolmen kierroksen
yhdessä vertailuparissa havainnon muutospäivitys vei C:ssä 31,844 → 30,478 s
ja A:ssa 5,622 → 5,286 s kierrosta kohti. Se ei ole oletusasetus.
10 s vaatii vielä 3,05-kertaisen nopeuden eli 67,2 % pois koko ajasta.
Jos nopeutettava osa nopeutuisi nelinkertaiseksi, sen pitäisi kattaa noin
89,6 % alkuperäisestä ajasta. Pelkkä pisteytys ei näytä riittävän.
Vakionopeudella 2 000 kierrosta kestäisi 30,478 sekunnilla 16,9 tuntia
ja 10 sekunnilla 5,6 tuntia. 3 000 kierrosta neljässä tunnissa vaatisi
4,8 s/kierros. Kypsän 10 000/100/100 talouden pitkäkestoista nopeutta
ei vielä tiedetä. Tässä ei mitattu RTX 6000 Pro -konetta.

**Mittakaava muuttaa itse taloutta.** Mahdollisia suuntautuneita kolmikoita
on kahdessa istunnossa enintään 2 × N × F × G × (G−1) ennen uusintahakuja,
täydessä tavoiteverkostossa 19,8 miljardia. Siirtymä 30 tuotteesta 100:aan
kasvattaa tätä työtä 11,38-kertaiseksi samoilla N ja F. Tarve (g+1)² nostaa
jaksobudjetin 9 455:stä 338 350:een, joten yhden yksikön marginaalit, g0:n
osuus ja varastojen numeerinen erotuskyky muuttuvat. Jos ainoa erikoistunut
tuottaja sijoittuu satunnaisesti, sadan kontaktin suora tavoittavuus on
100/(N−1), noin 3,33 % tai 1,00 %. Todellinen verkosto valikoituu.
Harvinaisen tuotteen kulkema pitkä reitti voi olla jakelua tai rahankiertoa.
Erota väestö-, kontaktimäärä-, tuotejakauma- ja ikävaikutukset.

### 5. Kokeiden järjestys

1. **Tekninen kontrolli.** Säilytä suojattu Rust-binaari ja lähtötilat.
   Lisää normaalista laskennasta erilliset mittarit varastovirheen,
   yritysrajan, edestakaisten kauppojen ja ajoitusvinouman seurantaan.
   Palaa agentteihin 190 ja 2494. Vertaa varastotarkkuutta ensin ilman
   hinnanmuodostuksen muutosta. Testaa erikseen myyntijakso, arvostus,
   linkkisuunta ja hylkäys. Vasta sitten yhdistä toimivat korjaukset.
2. **Yhden vuoron rinnakkaisuus.** Jaa tarpeet ja kaverit GPU:n ryhmille.
   Mittaa ensin, kuinka monelta muuttuneelta riviltä voidaan osoittaa
   puuttuvan kaikki mahdolliset vastapuolet ennen kallista reservilaskentaa.
   Erota nopea varastosaldo ja hitaammin muuttuva absoluuttinen tavoite.
   Säilytä tyhjän mutta positiivisen rivin hakukohta sekä nollatarpeen eri
   käsittely, palautuvat tarjoukset ja täsmälleen sama tasatilanteiden ratkaisu.
   Mittaa todistuksen oma kustannus. Voittajan kysyntämaksimin välimuistihuteja
   oli kaikissa otoksissa nolla. Sitä ei kannata välimuistittaa uudelleen.
3. **Ennakoi vain hintavertailut.** Kokeile laitteen sisäistä 2/4/8/16
   agentin liukuvaa valmistelua rinnakkain nykyisen vuoron kanssa. Rustissa
   on jo syötevertailu ja osittainen korjaus. GPU-kokeen uutuuden pitää
   olla työn todellinen limitys, ei saman agentin välimuistin uusi versio.
   Lue muuttumattomasta kopiosta, tarkista hinnat ja linkit uudelleen ennen
   käyttöä, laske muuttuneet osat uudelleen. Korjaa järjestetyn haun yhdistys
   ja riippuvuudet. Hae varastot, rajat ja hyväksyntä aina tuoreesta tilasta.
   Hylkää koe, jos rinnakkainen esilaskenta hidastaa sitovaa vaihetta.
4. **Rinnakkaiset kokonaiset vuorot vain aidosti erillisinä.** Ensimmäinen
   koe täydellä konservatiivisella erillisyydellä ja erillisillä työtiloilla.
   A:ssa potentiaali on pieni. Jos yhteiset lukijat sallitaan,
   [nykyinen scatter](src/emergent_money/backend/basket_population_kernel.cu#L99)
   kirjoittaa myös muuttumattomia kaveririvejä. Korvaa ensin kirjoitus
   muuttuneiden kenttien julkaisemisella, erottele vastalinkit ja pidä
   TCE- ja muut summat alkuperäisessä tapahtumajärjestyksessä. Pelkkä kahden
   agentin lukitus ei takaa, ettei jokin muu jo vertailtu tarjous muuttunut.
5. **Tutkimuskapasiteetti.** Aja eri siemenet riippumattomasti eri
   laitteilla. Samalle GPU:lle useita ajoja vain mitaten kokonaisläpäisyä,
   muistihuippua ja viivettä. Näin saa useampia toistoja ilman taloudellista
   oletusta. Yksittäistä pitkää aikasarjaa se ei lyhennä.

Älä toista [aiempaa kokovuorojen kopiointia](AGENT_WAVE_EXPERIMENTS.md#L118)
(kaksi kierrosta 57,19 s vs. 23,07 s), koko ehdokaslistan CPU-siirtoa,
pelkkää lohkokoon pienentämistä tai valikoimatonta kysyntäkaton poistoa.
[Aiempi seulonta](SCALING_AND_ACCELERATION_PLAN.md#L1942) osoittaa
kysyntäkaton sitovan noin 35–36 % kypsien tilojen valituista
varastoyrityksistä, nuoressa vain 4,71 %. Yhden alkuvaiheen perusteella
tehty oikaisu voi juuri kypsässä taloudessa muuttaa ilmiöitä.

**Hyväksyminen.** Tekniselle nopeutukselle vertaa yrityskohtaisesti
valinta, hylkäyssyy, määrä, tasatilanne ja varaston palautuminen. Vertaa
kaikki taulukot ja laskurit, markkinapäätös, raportti sekä tallennuksesta
jatkaminen. Mittaa vähintään viisi vuorottelevaa paria lämmityksen jälkeen
kasvu-, kriisi- ja tasannetiloissa. Hyväksy vasta toistuva kokonaisajan
parannus. Talousmuutoksille oma tutkimushaara, aluksi raportin 3 000/30/100
sekä samaa siementä käyttävä kontrolli. Vertaa usealla siemenellä tuotannon
ja elintason huippuja, pudotuksia, palautumista, Giniä, tavoitealituksia,
TCE:tä, pilaantumista ja rahatuotteiden pysyvyyttä. Vertaa myös sekaisin
arvottua mutta saman parin kesken identtistä vuorojärjestystä
järjestysvinouman testaamiseksi. Älä vaadi kriisiä tiettynä kierroksena
äläkä valitse sääntöä vain siksi, että g0 päätyy kärkeen.

### Toistaminen

Käytetyn Rust-laajennuksen SHA256 on
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.
JSON-tiedostoissa on lähdepolut, tunnisteet ja tulokset. Toistaminen vaatii
samat paikalliset tallennukset, myös tilapäishakemistossa olevan C:n.
Tarkista kierros ja asetukset ennen vertailua. Aja mittaukset peräkkäin.

```powershell
$env:PYTHONPATH='src'
$env:RAYON_NUM_THREADS='8'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:CUPY_CACHE_DIR="$PWD\tmp\wave_gpu_cache"
$py='.\.venv\Scripts\python.exe'
$a='runs/agentbasket_replan_pairwise_b1_ast2_3000_100_100_500_seed2009_20260507_night'
$b='runs/agentbasket_endog_std_s05_10000_100_30_100_seed2021_pilot_20260517'
$c='tmp/gpu_natural_target_c13_20261005/gpu_direct_0'
& $py scripts/audit_basket_realism.py --checkpoint $a --checkpoint $b --checkpoint $c --actors 512 --full-valuation --output tmp/realism.json
& $py scripts/audit_basket_roundtrip.py --checkpoint $a --checkpoint $b --checkpoint $c --output tmp/scan.json
& $py scripts/audit_basket_roundtrip.py --checkpoint $a --actor 190 --output tmp/loop.json
foreach ($path in @($a,$b,$c)) {
    $name=Split-Path $path -Leaf
    & $py scripts/profile_basket_gpu_inner.py --checkpoint $path --actors 512 --actor-graph-batch 4 --observation-mode combined --transaction-detail --output "tmp/profile_$name.json"
}
$env:EM_NATIVE_BASKET_SEARCH='auto'
& $py -m pytest -q tests/test_basket_realism_audit.py tests/test_basket_gpu_transaction_profile.py tests/test_analytics.py tests/test_legacy_cycle_native.py
```

[Kohdennettu tarkistus](experiment_results/basket_realism_default_tests.xml)
läpäisi 75 testiä. [Ensimmäinen rajatumpi tarkistus](experiment_results/basket_realism_tests.xml)
pakotti optimized-asetuksen myös muille kuin tuetuille korikonfiguraatioille.
Siinä 44 läpäisi ja neljä yhteensopivuustestiä epäonnistui.
Käytä yleisiin testeihin auto-valintaa. Analyysiohjelma pyytää optimoidun
vertailun eksplisiittisesti. Mitään tuotantopolun valintaa ei muutettu.

## Varastotarkkuuden ja vastakauppojen nelikenttäkoe

**Rajaus:** Rustin sarjallinen agenttikohtainen kori, uusi suunnittelu joka
kaupan jälkeen. Ei muutoksia hinnanmuodostukseen, kysyntään, tuttavuuksiin,
tuotevalikoimaan, agenttijärjestykseen eikä tiedon näkyvyyteen. Ei muutoksia
tuotantokirjastoon. Molemmat asetukset ovat oletuksena pois. Vanhat
tallennukset toimivat kuten ennen. Kokeissa käytettiin erillistä kirjastoa.

* **wide** (`--experimental-stock-f64`): kummankin osapuolen fyysiset saldot,
  lisäykset ja vähennykset ovat float64 myös kierrosten välillä. Ennen
  hyväksyntää tarkistetaan, että jokainen kirjattava varastosiirto muuttaa
  saldoa oikeaan suuntaan eikä tee siitä negatiivista tai ääretöntä.
  Muuten ehdotus hylätään (jäljen syy 6) ennen suhteen, oppimisen tai
  myyntien kirjausta. Hylkäys koskee tätä vastapuolta ja vaihtosuuntaa;
  muuttunut saldo voi avata sen uudestaan. Hinnoittelu, pisteet, kaupan
  määrän alkuperäinen pyöristys ja historiataulukot eivät vaihdu float64:ään.
  10 000 × 100 varastosaldoa vaatii noin 3,8 MiB lisää muistia.
* **guard** (`--experimental-no-roundtrip`): kun saadaan X ja maksetaan Y,
  ei saman varastoistunnon aikana anneta X:ää heti takaisin samalle
  kumppanille Y:tä vastaan. **Nykyinen sääntö (v2)** muistaa suunnan
  erikseen kullekin kumppanille, kunnes X tai Y vaihtuu johonkin kolmanteen
  tuotteeseen. Toteutunut kolmannen tuotteen kauppa avaa aiemmin ohitetut
  vaihtoehdot uudelleen. Hylkäys tai kahden täysin muun tuotteen vaihto ei
  riitä. Muille voi myydä heti.
  Seuraava istunto alkaa ilman lukituksia. Tämä on uusi paikallinen
  päätössääntö, ei pelkkä laskentatarkkuuden korjaus.
* **both** ottaa käyttöön molemmat; **control** ei kumpaakaan.
  Kokeet vaativat yhden välimuistia käyttävän depth-1 Rust-kori-istunnon.
  CUDA-kokeet eivät toteuta näitä sääntöjä. Uuden mallin jatkoajo lukee
  valinnat tallenteesta. Älä anna niitä uudestaan `--resume-from`-komennossa.

### Ensimmäinen koe (v1), A: kypsä 3 000 / 100 / 100

Ensimmäinen suoja vapautti paluukaupan jo silloin, jos jompikumpi
tuotteista vaihtoi omistajaa toisen kumppanin kanssa. **Ei valittu:**
se salli saman parin edestakaisen vaihdon kumppaneita vuorotellen.
Alla olevat v1-tulokset ovat tämän välivaiheen mittauksia, eivät
nykyisen säännön tuloksia. Ohjelmaan ei jäänyt v1-valitsinta.

Sama tallennus kierroksen 500 lopusta, siemen 2009. [Tulokset A](experiment_results/basket_stock_a.json).
Kierroksen 501 **kaikki varastokaupat** jäljitettiin. Kaikki aloittaja-
ja kumppanisaldot toistettiin kaupasta toiseen. Jäljestä syntyi kaikissa
neljässä kokeessa sama varastotaulukko kuin tavallisesta täydestä
Rust-kierroksesta. [Asennetun vertailukirjaston](experiment_results/basket_stock_protected.json)
ja uuden koonnin kontrollin tilataulukoiden tarkistussummat ja raportoidut
mittarit täsmäsivät kierroksilla 501, 502 ja 503.

| Kierros 501, varastoistunnot | control | wide | guard | both |
|---|---:|---:|---:|---:|
| Yritykset | 193 625 | 177 641 | 172 563 | 176 462 |
| Hyväksytyt | 166 162 | 146 555 | 145 222 | 145 398 |
| Välitön vastakauppa samalle | 20 902 | 1 134 | 0 | 0 |
| Aloittajan molemmat saldot ennallaan | 9 959 | 0 | 33 | 0 |
| Yritysrajaan osuneet istunnot | 2 | 0 | 0 | 0 |
| Pisin saman tuoteparin sarja, myös eri kumppanit | 9 990 | 173 | 96 | 45 |
| Suurin omistaja- ja tuotekohtainen virhe istunnossa | 69 806,2 | 1,99 × 10⁻⁷ | 290,6 | 1,55 × 10⁻⁷ |
| Itseisarvovirheiden summa | 223 376,4 | 0,000250 | 136 685,8 | 0,000250 |

Virhe = kirjattu varastomuutos miinus hyväksytyistä määristä,
vaihtosuhteista ja läpinäkyvyyksistä laskettu nettovirta samalle omistajalle
ja tuotteelle. Summataan itseisarvot vasta istunnon lopussa. Kyse on
teknisestä yksikkömäärästä, ei arvosta eikä koko talouden nettotappiosta.
Molempien osapuolten kaikki neljä saldoa eivät jääneet yhdessäkään
yksittäisessä kaupassa ennalleen edes kontrollissa. Ongelma näkyi yhden
osapuolen saldoissa ja usean kaupan muodostamassa ketjussa.
Uusi kirjauskelpoisuustarkistus ei joutunut torjumaan A:n varastokauppoja.
Agentin 190 yritykset: 10 000 / 79 / 11 / 11. Jälkimmäisissä kokeissa
myös aiemmat agentit noudattavat vastaavaa sääntöä, joten istuntojen
alkutilat eivät välttämättä vastaa toisiaan.

| Koko kierros, control / both | 501 | 502 | 503 |
|---|---:|---:|---:|
| Elintason keskiarvo | 44,69 / 44,66 | 45,71 / 45,59 | 39,77 / 39,91 |
| Tuotanto, miljardia | 49,18 / 49,16 | 42,28 / 42,15 | 49,12 / 48,93 |
| TCE/tuotannon arvo, % | 12,77 / 12,70 | 34,46 / 34,40 | 21,19 / 21,08 |
| Elintason Gini | 0,314 / 0,314 | 0,308 / 0,309 | 0,316 / 0,319 |
| Tuotetaseiden itseisarvojäännös | 85 431 / 2 690 | 13 782 / 10 036 | 8 509 / 7 221 |
| Tavallinen step, s | 14,98 / 13,91 | 23,93 / 25,40 | 16,16 / 16,93 |

Tuotetase lasketaan tuotteittain: alkuvarasto + tuotanto − toteutunut
kulutus − pilaantuminen − TCE − loppuvarasto. Kulutus rekonstruoidaan
kierroksen käyttämästä tavoitekorista vähentämällä jäljelle jäänyt tarve.
Tähän sisältyy alle minimikaupan jäävän tarpeen nollaus, ja virtojen
laskurit käyttävät edelleen float32:ta. Tase ei siis ole tarkka
vaihtokirjanpito. JSON sisältää kaikki kuusi erää ja jäännöksen kullekin
tuotteelle. Kierroksen 501 jäännöksen pieneneminen ei tarkoita, että
koko talouden tase olisi ratkaistu. Yhden jatkon ajat ilman tallennusta
tai tarkistuslaskentaa eivät osoita nopeutusta.

### Pieni siemenvertailu (v1)

[96 / 30 / 30, 200 kierrosta](experiment_results/basket_stock_paired.json).
Kaikki vaihtoehdot aloittivat alusta. Läpinäkyvyys perustui viimeaikaisiin
kauppamääriin, endogeeninen standardointi 0,5. Alla on kierrosten 101–200
keskimääräinen elintaso. Pieni tiheä verkko ei vastaa A:n markkinaa.

| Siemen | control | wide | guard | both |
|---|---:|---:|---:|---:|
| 2009 | 7,60 | 7,94 | 6,10 | 7,01 |
| 2011 | 6,15 | 7,09 | 6,70 | 7,97 |
| 2021 | 7,08 | 7,14 | 7,76 | 7,24 |

Yhdistelmällä muutos oli −7,8 %, +29,5 % ja +2,2 %. Elintason Gini oli
0,283–0,311 kontrollin 0,299–0,305 sijaan. Harvinaisten osuus
vaihdonvälinemittarissa vaihteli yhdistelmällä 27,5–44,5 % ja
kontrollissa 30,0–40,7 %. Kolme siementä ei erota systemaattista vaikutusta
polkuriippuvuudesta. Ei näyttöä, että korjaukset välttämättä nostaisivat
elintasoa, palauttaisivat harvinaisen rahan tai säilyttäisivät suhdanteet.

### Miksi kumppanikohtainen suunta tarvitaan

* [A:n v1-jälki](experiment_results/basket_stock_flows_a.json): agentin 2356
  pitkässä sarjassa suunta vaihtui 44 kertaa 45 kaupasta. Hän sai
  kumppanilta 934 aina g78:aa ja kumppanilta 2425 aina g97:ää.
  Tuotteiden vuorottelun kieltäminen katkaisisi myös tällaisen välityksen.
* [B:n v1-jälki](experiment_results/basket_stock_flows_b.json): 10 000 / 100 / 30,
  siemen 2021, kierros 2 001. Agentti 9510 vaihtoi g74:ää ja g96:ta
  106 kertaa kymmenen kumppanin kanssa. Neljän kanssa suunta vaihtui,
  ja agentin saldo **pieneni kummassakin**: g74 noin 9,31 miljoonaa ja
  g96 noin 9,22 miljoonaa yksikköä. Nämä eivät ole arvoyksiköitä.
  Pelkkä kahden peräkkäisen kaupan vertailu ei tunnistanut tätä.
  [Ensimmäinen B-koe](experiment_results/basket_stock_b.json) poisti
  yritysrajan ylilyönnit muttei ongelman kaikkia syitä.
* Siksi v2 sallii saman tuoteparin välittämisen mutta muistaa suunnan
  vastapuolittain. Kyseessä ei ole kielto käyttää kahta hyödykettä tai
  tehdä samansuuntaisia lisäkauppoja. Kolmen tai useamman tuotteen
  haitallisia kiertoja ei vielä suljeta pois. Myöskään yhden suunnan
  säilyminen ei yksin todista välitystä kannattavaksi.

### Nykyinen suoja (v2), B: kypsä 10 000 / 100 / 30

[Vanha varastokauppojen vertailu](experiment_results/basket_realism_roundtrip_scan.json),
[suojattu täysi kierros](experiment_results/basket_stock_b_protected.json),
[yhdistetty korjaus](experiment_results/basket_stock_final_b.json) ja
[tarkistus kaupasta toiseen](experiment_results/basket_stock_flows_final_b.json).
Käytettiin tallenteen kaikkia 30 kaveripaikkaa, ei 100 kaverin nopeustestiä.

| Kierros 2 001 | Kontrolli | Molemmat korjaukset |
|---|---:|---:|
| Varastoyritykset | 1 019 414 | 1 030 463 |
| Hyväksytyt varastokaupat | 771 776 | 756 362 |
| Välittömät vastakaupat samalle | 14 703 | 0 |
| Aloittajan molemmat saldot ennallaan | 44 | 0 |
| Yritysrajaan osuneet istunnot | 4 | 0 |
| Elintaso keskimäärin | 26,915 | 26,871 |
| Tuotanto, miljardia | 113,965 | 114,011 |
| TCE/tuotannon arvo, % | 20,317 | 20,186 |
| Tavoitteen alittaneita, % | 2,18 | 2,16 |
| Yksi kokonainen step, s | 25,98 | 18,63 |

Agentin 9510 pisin saman parin sarja oli nyt 17. Koko väestön pisin
sarja oli 41 vaihtoa (agentti 496, g94/g98, kuusi kumppania, ei suunnan
muutosta saman kumppanin kanssa). Koko talous muuttui ennen 9510:n
vuoroa, joten tämä ei ole juuri kyseisen agentin vakioitu vastakoe.
Varastovaihtojen suurin omistaja- ja tuotekohtainen saldovirhe istunnossa
oli 1,96 × 10⁻⁷. Tulos ei osoita nopeutusta: yritykset lisääntyivät,
mittauksissa ei vuoroteltu ja ajankäyttö vaihtelee.

**Erillinen raportointihavainto.** Kaikkien 806 898 kaupan (myös kulutus)
määristä ja läpinäkyvyyksistä laskettu float64-kitka toisti tarkistuksessa
saman kauppamäärän ja varastotaulukon. Kun taseessa korvattiin vain
raportoitu float32-kitkakertymä, tuotekohtaisten jäännösten itseisarvojen
summa laski 369 671:stä 11 371:een. Tämä on raportoinnin summausvirhe,
ei peruste muuttaa transaktiohävikkiä. Tarkista seuraavaksi kitkan
kertymä ja kynnystä pienemmän tyydyttymättömän tarpeen kirjaus erillään.

### Nykyinen suoja (v2), A ja siemenvertailu

[A:n nelikenttä](experiment_results/basket_stock_final_a.json),
[A:n tarkistus](experiment_results/basket_stock_flows_final_a.json).
Kierroksen 501 kontrolleissa ja pelkässä wide-kokeessa tulokset ovat
ennallaan. Uuden koonnin kontrollin kaikki tilataulukot ja mittarit
vastasivat suojattua kirjastoa kolmella täydellä kierroksella.

| Kierros 501 | control | wide | guard v2 | both v2 |
|---|---:|---:|---:|---:|
| Varastoyritykset | 193 625 | 177 641 | 172 504 | 176 524 |
| Hyväksytyt varastokaupat | 166 162 | 146 555 | 145 116 | 145 385 |
| Välitön vastakauppa samalle | 20 902 | 1 134 | 0 | 0 |
| Aloittajan molemmat saldot ennallaan | 9 959 | 0 | 33 | 0 |
| Yritysrajaan osuneet istunnot | 2 | 0 | 0 | 0 |
| Pisin saman tuoteparin sarja | 9 990 | 173 | 45 | 45 |
| Istuntojen saldovirheiden itseisarvosumma | 223 376 | 0,000250 | 136 623 | 0,000250 |

Yhdistelmällä suurin havaittu saldovirhe oli 1,55 × 10⁻⁷. Agentin 190
yritykset vähenivät 10 000:sta 11:een ja agentin 2494 10 000:sta 26:een.
Agentin 2356 edellä kuvattu 45 kaupan yksisuuntainen välitys säilyi.
Koko kierroksen 150 640 kaupan tarkistus toisti loppuvaraston, ja
kitkakertymän laskeminen tarkemmin pienensi tasejäännösten itseisarvosumman
2 408:sta 994:ään. Hyväksyttyjen varastokauppojen määrä pieneni 12,5 %,
mutta varastokaupan volyymimittari vain 0,69 %; nämä eivät ole sama asia.

| Koko kierros, control / both v2 | 501 | 502 | 503 |
|---|---:|---:|---:|
| Elintaso keskimäärin | 44,69 / 44,65 | 45,71 / 45,64 | 39,77 / 40,00 |
| Tuotanto, miljardia | 49,18 / 49,16 | 42,28 / 42,21 | 49,12 / 48,88 |
| TCE/tuotannon arvo, % | 12,77 / 12,69 | 34,46 / 34,37 | 21,19 / 20,98 |
| Elintason Gini | 0,314 / 0,314 | 0,308 / 0,309 | 0,316 / 0,319 |
| Tavallinen step, s | 11,90 / 14,59 | 20,70 / 27,50 | 14,00 / 17,37 |

A:ssa kokonaisaika kasvoi noin 28 %, B:ssä se lyheni noin 28 %.
Eri ajankohtien yksittäisistä mittauksista ei voi erottaa koneen
kuormitusta ja koodin vaikutusta. Nämä ovat oikeellisuuskokeita.

[Samojen pienkokeiden uusinta, v2](experiment_results/basket_stock_final_paired.json).
96 agenttia, 30 tuotetta ja 30 kaveripaikkaa, 200 kierrosta alusta.
Kierrosten 101–200 keskiarvot, jokaisen siemenen kaikki neljä koetta.

| Siemen | LS control | LS wide | LS guard v2 | LS both v2 | LS-muutos | Elintason Gini control / both v2 |
|---|---:|---:|---:|---:|---:|---:|
| 2009 | 7,60 | 7,94 | 7,26 | 7,99 | +5,1 % | 0,299 / 0,318 |
| 2011 | 6,15 | 7,09 | 7,01 | 7,30 | +18,5 % | 0,300 / 0,318 |
| 2021 | 7,08 | 7,14 | 6,90 | 7,45 | +5,3 % | 0,305 / 0,329 |

Elintaso ja elintasoerot kasvoivat näissä kolmessa parissa, mutta pelkkä
suoja laski elintasoa kahdessa. Harvinaisten vaihdonvälineiden osuus
laski kahdessa ja nousi yhdessä. Tämä ei ole peruste päätellä, että
kumpikaan korjaus nostaa yleisesti elintasoa. Suurten ajojen välitön
vertailu ei testaa niiden kehitystä alusta lähtien. Seuraava talouskoe:
raportin 3 000 / 30 / 100, sama siemen ja kaikki kaverit aktiivisina,
vertaa erikseen control, wide ja both v2. Älä valitse sääntöä pelkän
elintasotason tai harvinaisten tuotteiden aseman mukaan.

### Toistaminen erillisellä Rust-kirjastolla

Lähteet: [Rust-suoja](native/legacy_search/src/lib.rs#L6378),
[saldot ja suunnat](scripts/audit_basket_stock.py),
[kitka ja välitys](scripts/check_basket_stock_flows.py),
[siemenparit](scripts/compare_basket_stock.py) ja
[regressiotestit](tests/test_basket_stock.py).
[V2:n 135 kohdennettua testiä](experiment_results/basket_stock_final_tests.xml)
läpäistiin, mukaan lukien 18 varastotestiä. Erikseen ajettu komentorivin
64 / 30 / 30 -koe jatkui kierrokselta 10 kierrokselle 20: tarkkuus ja
molemmat valinnat säilyivät. Ei CUDA-vastaavuuden tai pitkäaikaisen
ilmiövastaavuuden hyväksyntää.

V2-koonnin SHA256:
`7c539656e7d91648e26c253577b90015e70a76db00bfae7ec86704e305be7bba`.
V1 oli erillinen välivaihe: `tmp/stock_gate_native`, SHA256
`20ed6c06ace2ca7398932e218bf1f34f07173d90865b5aaedd03408e48aa5d31`.
Älä vaihda v1:n tallennusta suoraan v2:een kesken vertailun. Kontrollin
voi ajaa alkuperäisellä kirjastolla valitsemalla `PYTHONPATH=src` ja
`--arms control --no-scan`. Käytä koneen omia alkuperäisiä tallennuksia.
Alla olevat komennot tuottavat uudet raportit tmp-hakemistoon.

```powershell
$py='.\.venv\Scripts\python.exe'
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON="$PWD\.venv\Scripts\python.exe"
$env:RAYON_NUM_THREADS='8'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/stock_pair_wheel -i $py
& $py -m zipfile -e tmp/stock_pair_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/stock_pair_native
$env:PYTHONPATH='tmp/stock_pair_native;src'
$env:EM_NATIVE_BASKET_SEARCH='auto'
$a='runs/agentbasket_replan_pairwise_b1_ast2_3000_100_100_500_seed2009_20260507_night'
$b='runs/agentbasket_endog_std_s05_10000_100_30_100_seed2021_pilot_20260517'
& $py -m pytest -o 'pythonpath=tmp/stock_pair_native src' -q tests/test_basket_stock.py tests/test_basket_production.py
& $py scripts/audit_basket_stock.py --checkpoint $a --output tmp/stock_a.json --cycles 3 --watch 190 2494 2356
& $py scripts/audit_basket_stock.py --checkpoint $b --output tmp/stock_b.json --arms both --watch 4130 4246 8713 8780 9510
& $py scripts/check_basket_stock_flows.py --source tmp/stock_a.json --output tmp/flows_a.json
& $py scripts/check_basket_stock_flows.py --source tmp/stock_b.json --output tmp/flows_b.json
& $py scripts/compare_basket_stock.py --output tmp/stock_paired.json
```

### TCE-kirjanpidon tarkistus ja raporttikoon vertailu

[Valmistunut 3 000 / 30 / 100 -vertailu ja vastakaupan paikallinen peruste](STOCK_TCE_COMPARISON.md):
500 kierrosta kaikissa kolmessa haarassa, lisäksi saman lähtötilan
vastakokeet. Tarkka saldo ja vahingollisen paluukaupan esto ratkaisevat
eri ongelmia. Pelkät silmukat eivät selitä harvinaisten alkuvaiheen kiertoa.

Rustin agenttikohtaisen korin `--tce-f64` kerää jokaisessa hyväksytyssä
vaihdossa kummankin tuotteen lähetetyn ja vastaanotetun määrän erotuksen
64-bittiseen tuotekohtaiseen summaan. Myös muunnos ajaksi käyttää
64-bittistä taulukkoa ja entistä keskihintaa. Tämä koskee sekä erillistä
vaihetta että koko kierrosta. Pilaantuminen on eri tili. Kauppaehtoja,
kitkan suuruutta tai varaston tarkkuutta ei muuteta tällä valinnalla.
Vanha oletus ja vanhojen tallennusten tarkkuus säilyvät. Uusi valinta
edellyttää yhteensopivaa Rust-koontia, ei hiljaista siirtymistä muulle
laskentapolulle. Ei CUDA-toteutusta.

[Tarkistus](scripts/verify_basket_tce.py) vertasi kahta kypsää kierrosta
aiemmin erikseen summattuihin toteutuneisiin siirtoihin.
[Tulokset](experiment_results/basket_tce_verification.json):

| Asetus ja kierros | Kaupat | TCE / tuotannon arvo ennen ja nyt | Tuotetaseiden itseisarvovirheiden summa ennen ja nyt |
|---|---:|---:|---:|
| 3 000 / 100 / 100, 501 | 150 640 | 12,691332 % -> 12,691336 % | 2 407,79 -> 993,92 |
| 10 000 / 100 / 30, 2001 | 806 898 | 20,186217 % -> 20,186697 % | 369 670,91 -> 11 370,78 |

TCE-ero siirtokirjanpitoon oli kummassakin 0 jokaisella tuotteella.
Varastojen tarkistussumma, kauppamäärä ja -volyymi, tuotanto, pilaantuminen,
elintason keskiarvo ja Gini eivät muuttuneet. Jäljelle jäävä tuotetaseen
ero ei ole TCE-virhe: muita eriä, kuten tuotantoa ja pilaantumista,
kirjataan edelleen pienemmällä tarkkuudella. [143 kohdennettua testiä](experiment_results/basket_tce_tests.xml)
läpäistiin. Tämä ei vielä testaa pitkän ajan talousvaikutuksia.

[Vertailuajuri](scripts/run_stock_comparison.py) käynnistettiin hakemistoon
`runs/stock_tce_3000_30_100_seed2009_20261219_0958`. Tavoite on 500 kierrosta
alusta jokaiselle vaihtoehdolle, siemen 2009, 3 000 agenttia, kaikki 30
tuotetta kummallakin puolella ja kaikki 100 kaveria aktiivisina. Yhteiset
asetukset: optimoitu Rust-kori ja uudelleensuunnittelu kaupan jälkeen,
`recent-count`, endogeeninen standardointi 0,5, paikallisen likviditeetin
varastopaino 1, tavoite 2 ja kaikille sama tarkennettu TCE-kirjanpito.

| Haara | Varastot | Edestakaisen vaihdon esto v2 | Paikallinen seurantaportti |
|---|---|---|---:|
| control | f32 | ei | 8070 |
| wide | f64 | ei | 8071 |
| both | f64 | kyllä | 8072 |

Vertaa samoja kierroksia: wide vs. control mittaa varastotarkkuuden
vaikutusta, both vs. wide eston lisävaikutusta tarkemmilla varastoilla.
Yksi siemen ei riitä osoittamaan yleistä vaikutussuuntaa. Yksi laskentaprosessi
vuorottelee 10 kierroksen jaksoissa. Mittarit tallennetaan joka kierros,
jatkotila viiden kierroksen välein ja jakson lopussa. Tyhjä tiedosto
`pause` vertailuhakemistossa pysäyttää ajurin jakson päätyttyä.
Jatka vasta prosessin päätyttyä ilman merkkitiedostoa antamalla sama
hakemisto ja `--resume`. Kierrosluku on kokonaistavoite. Ajuri tarkistaa
koonnin ja asetukset tiedostosta `comparison.json`.

Erillisen koonnin SHA256:
`11c0a83ca2fde5d2ccf42adad41305c69343e24ecb16e077e10eb8eab8fd86d8`.
Toisto uuteen hakemistoon edellä määritellyillä PowerShell-muuttujilla
ja alkuperäisillä tarkistustallennuksilla:

```powershell
.\.venv\Scripts\maturin.exe build --release --offline --manifest-path native/legacy_search/Cargo.toml --out tmp/tce_wheel -i $py
& $py -m zipfile -e tmp/tce_wheel/legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl tmp/tce_native
$env:PYTHONPATH='tmp/tce_native;src'
$env:EM_NATIVE_BASKET_SEARCH='optimized'
& $py scripts/verify_basket_tce.py experiment_results/basket_stock_flows_final_a.json experiment_results/basket_stock_flows_final_b.json --output tmp/verify_tce.json
& $py scripts/run_stock_comparison.py --root runs/stock_tce_repeat --cycles 500 --chunk 10 --seed 2009
```

### Kauppamuisti ja yksityiset hintarajat

[500 kierroksen vertailu ja samojen lähtötilojen vastakokeet](TRADE_MEMORY_COMPARISON.md).
Kauppamuisti estää välittömät paluut mutta ei kolmen tavaran tappiollisia
kiertoja. Säilytä tarkat varastot ja neuvotteluvaran puolitus. Testaa
seuraavaksi vuorossa olevan toimijan vapaan varastoerän ostorajaa enintään
oman myyntirajan tasolla roolista riippumatta. Ei muutosta välittömän
kulutuksen arvostukseen. Vastakoe ei vielä ole pitkän ajon hyväksyntä.

### Varasto-oston raja

[Kokeellinen toteutus ja 500 kierroksen vertailu](INVENTORY_BID_COMPARISON.md)
valmistuivat. Seitsemässä tarkistuskierroksessa molempien hyöty pysyi
positiivisena eikä aloittajan koko varastovuoron arvo laskenut. Yhdellä
siemenellä elintaso nousi ja syvin lasku pieneni, mutta kiinteä kori jäi
v2:sta ja harvinaisten kiertosignaali heikkeni. Seuraavaksi vertaa tätä
haaraa v2:een usealla samalla siemenellä, 500 kierrosta/haara. Tarkista
erityisesti laskujen syvyys ja palautuminen, odotusvaje, kiinteä kori ja
välityksen säilyminen ennen tuotantoreferenssin vaihtoa.

[Kaksi uutta siemenparia 2039 ja 2053](INVENTORY_BID_REPLICATION.md)
valmistuivat. Hintarajalla elintaso nousi molemmissa eikä tarkistetuissa
varastovuoroissa esiintynyt tappiollisia kolmen kaupan jaksoja. Välitys
säilyi. Alun suurin pudotus vaimeni, mutta myöhemmät laskut, odotusvaje
ja loppujakson Gini kasvoivat molemmissa pareissa. Kiinteän korin
heikkeneminen ei toistunut. Käytä hintarajaa tutkimusvertailuna, v2:ta
kontrollina; tuotannon oletuksia ei vaihdettu. Kierroksen 40 tiloista
tehdyssä vastakokeessa säännön välitön vaikutus harvinaisten osuuteen
vaihtoi merkkiä lähtötilan mukaan. Tunnistettujen kolmioiden kitkan
poisto pelkästä mittarista ei selittänyt eroa. Tuoteotoksissa virrat
erkanivat selvästi jo kierrosten 20 ja 30 välillä. Rajaa seuraava
mekanismikoe kierroksiin 20–50: erottele saman toimijan toistuvat
kierrot, välitys eri toimijoille ja kulutustarpeen muutos.

[Kierrokset 20–50: 15,6 miljoonan kaupan jäljitys](INVENTORY_CIRCULATION_20_50.md)
valmistui. Tutkimusreferenssi on nyt `scripts.run_inventory_pairs.research_config`
(oma varasto-oston hintaraja, tarkat varastot ja TCE). V2 on kontrolli.
Rajalla 45–47 % harvinaisten toimitusmäärästä oli kolmannelle välitettyä,
eikä tappiollisia 2–12 kaupan jaksoja löytynyt. V2:ssa noin 22 % oli
tällaisissa jaksoissa. Yleisetkin tuotteet välittyivät usein. Seuraava
kysymys on välityksen laaja hyväksyttävyys suhteessa kulutukseen
johtavaan jakeluun, ei kierrosten tai pistemäärän maksimointi.

[Välityksen monimuotoisuus](INVENTORY_DIVERSITY.md) tutkittiin samoista
hintaraja-ajoista. Harvinaisten etu jatkovälityksessä hävisi, kun eräkoko
suhteutettiin vastaanottajan kulloiseenkin tarpeeseen. Kumppanien
kirjo ja verkostosillat olivat samankaltaisia. Tutki seuraavaksi, onko
oman tarpeen ylittävän erän hyväksyntä ennakoitua maksukäyttöä:
tallenna myös valitsematta jäävät käyttökelpoiset vaihtoehdot ja
paikalliset tiedot ennen valintaa. Älä muuta päätössääntöjä.

[Maksukokemus ja toteutumatta jääneet vaihtoehdot](INVENTORY_PAYMENT_CHOICES.md)
tutkittiin kahdella siemenellä. Maksukokemus vaikuttaa menekkimuistin
kautta varastokaupan kokoon useammin harvinaisilla tuotteilla.
Vaikutus on pieni, eikä erillistä maksuvaraston kysyntää vielä
tunnistettu. [Maksuvalmiuden hyöty](PAYMENT_ACCESS.md) kasvoi
harvinaisen lisävaraston hallussapitoa kohden kummassakin ajossa,
mutta ei johdonmukaisesti laskuissa. [Kierroksilla 380–450](MATURE_PAYMENT_LEARNING.md)
oma maksukokemus ennusti maksukäyttöä, mutta korvaamattoman maksun jälkeen
varastoa ei täydennetty useammin. Tiukan rajauksen 669 hankinnasta vain
kaksi ratkaisi myöhemmän maksun kokonaan, molemmat tutuissa vaihtosuhteissa.
[Koko lähtövaraston vertailussa](PAYMENT_POSITIONS.md) useampi aiempi
hyväksyjä ennusti enemmän ratkaisevia maksuja uusissa kauppasuhteissa,
mutta ero lähes katosi saman agentin saman tuotteen vertailussa.
[Pysyvyyden ja monipuolisuuden tutkimus](ACCEPTANCE_PERSISTENCE.md) ei
osoittanut luotettavaa yhteisvaikutusta uusissa suhteissa. Vilkkaiden
tuotteiden vastikevalikoima ennusti yleistä maksuhyötyä.
[Saman panoksen kokeessa](EQUAL_COST_LIQUIDITY.md) oman varaston
niukkuus ennusti lisäerän tarvetta, mutta suurempaa nettosäästöä ei
voitu varmentaa. [Erillisissä läpinäkyvyyskokeissa](TRANSPARENCY_TRIAL.md)
vahvempi maine nosti elintasoa, vastaanottajan oma tuotetuntemus lisäsi
uusien parien kauppaa kypsässä taloudessa. Kumpikaan ei nostanut
harvinaisten maksujen osuutta johdonmukaisesti. Varmista maineen vaikutus
pidemmällä parikokeella, älä vielä muuta varastointisääntöä.
Säilytä agentin paikallinen tietoraja ja erota päätöshetken
varjolaskenta koko talouden koeajosta.
