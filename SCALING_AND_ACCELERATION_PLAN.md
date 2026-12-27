# Scaling And Acceleration Plan

**2026-12-26 update:** The 10,000/100/100 R run (seed 2039)
[completed 3,000 cycles](experiment_results/price_timeline_3000.html)
at 5.158 seconds per cycle including the reporting journal and one
uncompressed checkpoint per five cycles, excluding validation. This is a
**CPU** result with sequential binding decisions, not a CUDA result.
A later [one vs eight Rayon worker comparison](experiment_results/price_worker_cycles.json)
on cycles 451–500 found a benefit from the search changes with both pool
sizes, not a clear end-to-end benefit from more workers. The October
GPU baselines below predate the current pricing policy. For current
acceptance, see the [measurement notes](PRICE_SEARCH_PERFORMANCE.md).

Assessment date: 2026-10-03. Preserve local private valuations, exhaustive local
opportunity evaluation, sequential agent turns, immediately binding barter,
and after-trade replanning. Accelerate the accepted per-agent basket path;
retain the current sequential exact path for selected cross-checks. Do not
reactivate synchronized wave/session clearing or prune friends/goods silently.

## Target-Scale Acceptance Budget (2026-10-04)

The user's intermediate target is **10 seconds per complete 10000/100/100
cycle**, with all 100 acquaintances and all 100 goods active. The longer-term
target is 3000 cycles within 3-4 hours (3.6-4.8 seconds per cycle). Ten seconds
would mean about 5.6 / 8.3 / 13.9 hours for 2000 / 3000 / 5000 cycles.

Acceptance uses inclusive multi-cycle wall time, with normal metrics and
checkpoint I/O, warmed kernels, growth/crisis/mature states, and declared
hardware/priority. Exchange-only timings, small actor prefixes, early cycles,
and factors versus the unoptimized session oracle cannot qualify this target.
Keep the optimized Rust path as a protected comparator and rollback. State
residency alone is not evidence of an end-to-end speedup; device control and
binding/replan synchronization must also be profiled and optimized.

The main opportunity is not another wholesale Python-to-Rust port. Mature
profiles show repeated target calculations, sorted-list construction, and
validity scans inside Rust. GPU scoring alone cannot remove those costs.
Separate behavioral corrections from execution optimizations and preserve a
versioned reference before either.

## Measurements

Fresh in-memory one-cycle probes used completed May checkpoints, without
saving or modifying those artifacts. Native profiling was enabled with
`EM_PROFILE_BASKET=1`. The 8-worker probes also used Python cProfile. These are
single observations, not repeated throughput or thermal-stability benchmarks.

| Phase, seconds | 3000/100/30 c5000, 8 workers | 10000/100/30 c2000, 8 workers |
|---|---:|---:|
| Entire `engine.step` | 11.786 | 39.808 |
| Static list build, including sorting | 3.880 | 13.418 |
| Static dependency index | 0.438 | 1.472 |
| First valid candidate searches | 2.348 | 7.951 |
| Initial/full plans | 1.098 | 3.886 |
| Need/stock target calculations | 2.570 | 8.140 |
| Specific proposal planning | 0.038 | 0.125 |
| Execution timing counter | 0.162 | 0.561 |
| Python snapshot metrics | 0.210 | 0.804 |

Unlisted work includes agent preparation/post-period updates and loop overhead.
Do not treat phase sums as a complete exclusive profiler. Need targets were
evaluated 9,943,487 times at 3k and 30,561,852 times at 10k. First-valid searches
were called 4,287,521 and 13,773,385 times respectively. The probes accepted
266,389 and 822,720 barter decisions.

A separate 16-worker 3k probe took 11.161 s and accepted the same 266,389
decisions. Static building fell to 2.735 s, but total time improved only about
5.6%. This is not a full-state parity check or a reliable worker-count optimum.
Rayon parallelism already exists; adding threads alone is not the main remedy.

Checkpoint sources:

- `runs/agentbasket_endog_std_s05_3000_100_30_3000_seed2017_replicaB_20260516`, c5000.
- `runs/agentbasket_endog_std_s05_10000_100_30_100_seed2021_pilot_20260517`, c2000.

Native binary actually imported:
`src/_legacy_native_search/_legacy_native_search.pyd`, SHA256
`3787eb43921009bff9af5ac798b82786ad435a5f519edb991f5420e7ac9d761a`.
Source-to-binary identity was not rebuilt/verified in this assessment.

Hardware reports 32 logical CPUs and an RTX 4090 Laptop GPU with 16,376 MiB
VRAM. CuPy 14.0.1 sees one device and runtime 12.9; a CUDA arithmetic smoke test
passed after setting `CUPY_CACHE_DIR` to the workspace `.cupy_cache` directory.
Missing `CUDA_PATH` produced a warning, not a kernel failure. `nvcc`, `nsys`,
`ncu`, and `cargo` were not resolved on this shell's PATH; that does not prove
the tools are absent. See `DEVELOPMENT_ENVIRONMENT.md` for setup.

The accepted path currently uses NumPy arrays and native CPU code. Requesting
`--backend cuda` while `use_exact_legacy_mechanics` is true selects NumPy in
`SimulationEngine.create`; the historical CUDA scaffold is not this model.

## Report And Implementation Differences

The original report is primary; the annotated C PDF is an executable-reference
source, not proof that every annotation or heuristic is correct. PDF page
numbers below refer to viewer pages.

| Mechanism | Report/reference evidence | Current interpretation and test |
|---|---|---|
| Agent turns | Report PDF p16 evaluates a whole agent before the next | Retained; do not move all production or private updates into a global phase |
| Opportunity selection | Report pp16,19 selects per need; C evaluates local goods/friends | Basket path ranks across the active agent's basket and replans; deliberate change, not exact C sequencing |
| Basic and additional demand | Report pp11,18 separates a minimum from additional elastic needs | Current additive baseline floor follows the prose; C p61 scales the whole elastic basket |
| Culture versus private prices | Report pp14,18 explicitly permits shared cultural consumption and private values | Shared cost-driven basket remains the reference, not an information-boundary bug |
| Initial talents | Report pp17-18 describes +50%; C p2 defines gifted initial efficiency 2.0 | Current default starts at 2.0 and retains a 1.5 floor; matches this C parameter but not the paper's stated starting advantage |
| Leisure and promotion | Report p16 describes a temporary extra-demand repeat | Accepted default uses leisure production after surplus exchange; explicit extra-demand repeat is off. Compare demand/promotion timing separately |
| Prices | Report p20 allows inventory discounts below production cost | Margin corrections and a use-value floor are deliberate additions; audit discount behavior rather than assuming historical numerical identity |
| Transparency | Report p21 uses recent dyadic/product experience and talent | Recent-count decay and direct-friend reputation extend the old mechanism; ablate these without changing trade order |
| Inventory motives | Report p13 supports consumption buffers and observed exchange usefulness | Aspirational buffer, liquidity stock bias, and exchange-media reserve are explicit extra rules; test individually |
| Arithmetic | C uses integer quantity accounting with floating price/efficiency calculations | Current float32 arrays and selected float64 calculations need trace/tolerance gates, not impossible bitwise equivalence to C |

### Specific Consistency Findings

The reserve signal currently divides `friend_sold` event counts by a
quantity-valued consumption window. The source trade updates increment this
array by one per accepted trade; recent-count mode discounts it. Thus
`observed_acceptance / (need * known_friends * history)` is not a dimensionless
comparison of physical circulation to consumption. The stock-scale calculation
also mixes these counts with physical turnover.

At the stored 3k c5000 checkpoint, none of 300,000 agent-good cells passed the
configured reserve threshold 2.0, using either Python or Rust need scaling.
This establishes inactivity at that checkpoint, not throughout the entire run.
It does not mean ordinary retailer intermediation or monetary circulation is
absent. Separate count-based acceptance confidence from quantity/value-based
working-capital sizing; do not merely lower the threshold until money appears.

A second source inconsistency: Python reserve score/scale use effective need
`baseline + (level - 1) * elastic_need`; Rust reserve score/scale use
`baseline * level`. At that checkpoint, median Rust/Python need ratios were
about 2.52 for g24 and 5.64 for g99. Since the threshold was inactive in both,
these ratios do not prove an effect on that checkpoint's decisions. Add a
fixed-input activating fixture with a non-baseline cultural basket before
claiming parity or fixing the intended formula.

The price-floor plan describes focused-production cost, but the current Python
and Rust price adjustment supply `1 / current_efficiency` as the anchor.
This is an intent/implementation discrepancy to resolve explicitly. A price
floor changes behavior; it is not just a floating-point safeguard.

Keep these corrections in separately versioned model changes. Do not combine
them with a caching or CUDA speed comparison and attribute all differences to
parallelism.

## Execution Optimizations

### 1 Dependency Exact Target Caches

`basket_stage_max_need` repeatedly scans friends for liquidity/reserve evidence
and can sum the full purchase basket for its exchange budget. Cache effective
requirements, known/accepting counts, acceptance sums, transparency sums,
own turnover, exchange budget, and derived targets within the active session.

Update only affected goods after barter; an exchange-budget change may affect
every reserve target. Refresh contact-derived state when a relationship changes.
Maintain arithmetic order or periodically rebuild exact sums: subtract/add
updates can accumulate different roundoff from fresh summation. The function
must still return the same target whenever its dependencies have changed.

This stage targets roughly 20% of the measured cycle. Eliminating that phase
alone would only yield about 1.26x, not an order of magnitude.

### 2 Exact Eligibility And Ranking Structures

Retain static score reuse where prices, roles, and effective transparency really
are constant within the session. Dynamic eligibility must be reevaluated after
stock/need changes. Reuse buffers and replace millions of linear first-valid
scans with indexed availability masks, block maxima, or a rank tree that returns
the same best feasible candidate and tie order.

Disabling a row is safe only while its exact constraint is false; replenish
events must reactivate it. Avoid the rejected permanent global-offer ban.
Consider blockwise/lazy sorting of all candidates rather than materializing and
sorting every positive candidate immediately. Exhaust every relevant block or
use a proven upper bound before deciding no better candidate exists: fixed
top-k truncation is not an equivalent algorithm.

For goods above 128, current dependency masks fall back to marking all needs
dirty. Replace this conservative fallback with multiple machine-word masks
before interpreting 200+ good performance. It is safe but loses selectivity.

### 3 Tiled GPU Search Prototype

For the active agent only, score all known friends and all relevant good pairs
in parallel. Its friend-specific score is approximately two separable outer
products, adjusted by roles, transparency, and feasibility masks. Preserve the
existing denominator clamps and operation ordering in the first kernel; simple
outer-product algebra can change near-tie roundoff. This is not a society-wide
optimization or a natural large GEMM/Tensor-Core workload.

Use deterministic reduction by score plus the existing candidate-order key.
Handle nonfinite inputs and near ties explicitly. Transfer compact winners,
not full sorted candidate lists, and revalidate quantities before every commit.
Measure uploads, synchronization, allocation, and sorting as well as kernels.

Static construction plus full planning account for about 43.5% of the measured
10k step. Even making those phases infinitely fast leaves about 22.5 s/cycle,
a ceiling around 1.77x if everything else is unchanged. This is an Amdahl
illustration, not a speed forecast; GPU scoring by itself cannot promise 10x.

### 4 Device Resident Agent Sessions

If stage 3 wins end-to-end, keep working state, eligibility, ranking, target
updates, proposal validation, and commits on the GPU for a bounded sequence of
agent sessions. One accepted barter becomes visible before the next decision,
and the next agent observes all earlier completed sessions.

The GPU can parallelize one decision's evaluation while the economic commits
remain ordered. Fuse small operations; prototype CUDA Graph loops or bounded
cooperative persistent kernels to avoid a CPU round trip for each of hundreds
of thousands of trades. Kernel duration must remain compatible with Windows
display/watchdog behavior and UI responsiveness. Snapshot at safe boundaries.
Benchmark cooperative-grid limits and fallback paths rather than assuming a
large spinning grid is safe.

[NVIDIA CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
documents reusable dependent workflows and conditional loops; it reduces
submission overhead, not economic data dependencies.

### 5 Optional Ordered Speculation

Compute ahead only with versioned read sets and fixed reference commit order.
If an earlier write affects any input to a later ranking, recompute the affected
work before accepting it. Validating the two final counterparties alone is
insufficient: a changed alternative friend might now offer the best trade.

Prove commutativity for independent work; graph scheduling based only on agents
chosen in the stale snapshot is not that proof. Unordered dyadic GPU locks
prevent some overselling but do not preserve which agent wins or its opportunity
set. Arbitrary spinning locks also require correct memory visibility and
progress. Keep this optional after the simpler stages, not another production
market microstructure.

#### Wave Computation Without Wave Consumption

The user emphasizes the timing constraint: do not satisfy or prepare every
agent's baseline needs before agents pursuing higher consumption act. The
reference processes one agent's entire period before advancing the next.
Its `_prepare_agent_for_consumption` updates living-standard expectations,
sets current needs, and consumes own inventory; this is a model transition,
not an innocuous allocation/setup step. A prospective scheduling optimization
must not publish that transition early for later agents.

This is an observed failure mode, not a new suggestion to try the retired wave
branch again. `EXACT_OPTIMIZATION_PLAN.md` records that preparing all agents
first collapsed trade counts to zero. Fixed frontiers and a rolling frontier
were also tested; rolling did not resolve drift, and small fixed frontiers
still showed substantial longer-horizon differences. Some trials had very few
scheduler conflicts, so avoiding double allocation alone was insufficient.
These findings support caution, but do not prove every asynchronous scheduler
must fail or that one timing mechanism explains every unsuccessful run.

Distinguish two designs:

- Computational waves: evaluate several future sessions in private shadow
  states, including their own consumption preparation, without exposing any
  speculative stock/need/price/history changes. Publish complete sessions in
  reference order after validating every dependency against preceding commits.
  Recompute invalidated work. Later real partners still have exactly their
  reference state at each published decision. This can be execution-equivalent
  if validation, randomness, arithmetic, and publication are complete.
- Economic waves: advance several real agents concurrently through their
  periods. Keeping their phases staggered and publishing trades immediately
  may be a plausible alternative institution, but it changes event order.
  Phase heterogeneity is necessary to test, not sufficient evidence of parity.
  Do not introduce it as another production path without separate authorization
  and a phenomenon gate against the retained baseline.

For computational waves, simultaneous complete-session execution is safe only
where actual dependency sets permit it. For sessions i and j, require no
`W_i` intersection with `R_j` or `W_j`, and no `W_j` intersection with `R_i`;
otherwise preserve the dependency order or validate speculative execution.
Read/read overlap is harmless. Include stock, needs, private values, history,
relationship/reputation updates, preparation, production, and period-end
changes. Include all candidate inputs, not just the winning dyad. Dynamically
created contacts and RNG state also need tracking. Keep metric accumulation in
reference order when asserting strict numerical parity.

Next diagnostic, before implementing another wave scheduler:

1. Trace complete-session read/write footprints on the retained sequential
   path and estimate validated reuse for lookahead widths 1, 2, 4, 8, and 16.
   Record recomputation, tracing/copy overhead, and the serial publication tail.
2. Add a fixture where early baseline preparation removes a needed barter
   opportunity. Confirm that shadow preparation does not change the visible
   partner state, and that invalidation restores the reference decision.
3. Measure phase-conditioned opportunity sets in reference growth and mature
   states: partner unmet needs, available offers, private-price margins, and
   failed/no-offer decisions. These are external diagnostics, not new signals
   available to agents. Do not call synchronization the established cause of
   merchant-margin loss without this comparison.
4. Reject speculative batching if end-to-end time does not beat the current
   per-agent GPU/Rust route. More concurrent sessions do not guarantee a gain
   if one agent's search already saturates the GPU or most work is invalidated.

[NVIDIA CUDA memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)
requires synchronization with appropriate scope; atomic access alone does not
validate a multi-array negotiation.

Independent seeds/parameter experiments can always run concurrently without
changing within-run economics. That improves research throughput, not one
trajectory's latency. Separate output directories, RNG streams, and resource
budgets; measure contention and use multiple machines only when worthwhile.

## Memory And Work Scaling

### A/B Experimental Update

The user authorized testing both ordered lookahead and genuine staggered
economic waves, aiming for the faster phenomenon-preserving option rather
than assuming the conservative choice wins. Implementation, measurements,
test commands and acceptance gates are recorded in
[AGENT_WAVE_EXPERIMENTS.md](AGENT_WAVE_EXPERIMENTS.md).
Complete-turn CPU shadows were slower than the retained reference; narrowing
the computation to validated read-only score inputs removes most copying.
B's serial event oracle enables
cheap economic screening and must not be described as parallel throughput.
No production path has been promoted, and the earlier synchronized-baseline
failure remains a rejection rule.
The bounded CUDA ranking follow-up preserved tested decisions but was slower:
the simple mature panel measured reference 11.38 s/cycle, A-GPU 14.32 s and
B-GPU 13.09 s. B returned about 2.45 GB of ranked keys per cycle; sorting and
CPU-side serial validity work outweighed fast scoring. More complicated sort
and eager offer-index experiments were rejected. Live availability guards also
failed to improve the paired default and were removed. Exact-value dependency
checks and an active-agent ranking cache brought B CPU to 9.81 s against an
11.27 s control (about 1.15x, width 16); B GPU remained slower at 12.40 s.
Friend-tile repair then made A/B width-16 medians 9.53/9.33 s against 11.47 s.
A matched width panel favored narrow A: about 9.0-9.2 s against 11.25 s,
with B at 9.47 s. At a separate 10k/100/30 checkpoint, control/A-width-1/B-width-16
medians were 36.94/29.81/28.93 s. A achieves about 1.24x without a model-order
change; B's roughly 3% advantage over A at 10k does not yet justify altering the
scheduler. Select narrow A as the next engineering base, not a production
promotion of B. These are matched single-cycle tests, not new long trajectories
or causal population comparisons; the 2x engineering target remains unmet.
Next integrate validated local reuse with an uncached rollback gate, then
target on-demand/device-resident eligibility and basket execution. Every alternative
must remain reachable; no top-k pruning or permanent exhausted flags.

One initial local scan costs approximately `N * F * G^2`; retries, positive
candidate sorting, and eligibility scans add state-dependent work. Doubling
goods can quadruple score work even on a GPU. Larger population at fixed degree
does not enlarge one agent's tile, but adds sequential sessions.

| N/G/F | Full-population float32 scores | Active-agent scores |
|---|---:|---:|
| 10000/100/30 | 11.18 GiB | 1.14 MiB |
| 10000/100/100 | 37.25 GiB | 3.81 MiB |
| 10000/200/100 | 149.01 GiB | 15.26 MiB |

The actual 10k/100/30 checkpoint contains 70 arrays totalling about 0.471 GiB.
Three dyadic arrays account for 360 MB. At 10k/100/100 those three alone require
1.2 GB, plus agent arrays and scratch. State plus bounded tiles can therefore
fit this 16 GiB card at the discussed scale; a full candidate tensor cannot.
Allow copies, allocator pools, temporary rankings, and display use in the real
memory budget. A 96 GB GPU gives headroom, not a guaranteed speedup for the
remaining serial/dependency-bound workload.

### Available Workstation GPU

The user also reports access to an RTX PRO 6000 Blackwell Max-Q Workstation
Edition with 96 GB VRAM. This second machine has not been inspected or
benchmarked here. NVIDIA lists 96 GB GDDR7 ECC, 1792 GB/s memory bandwidth,
110 TFLOPS peak single-precision performance, and a 300 W board power limit.
These are vendor specifications, not simulation throughput predictions.

[NVIDIA Max-Q product specifications](https://www.nvidia.com/en-eu/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/)
and [datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-3519233.pdf).

Use the laptop for CPU equivalence work and the first tiled GPU prototype;
use this workstation as the large device-resident experiment target. Benchmark
the same source version, checkpoints, precision, and complete decision rules
on both machines. Record kernel time separately from total cycle time: a
slower workstation CPU can offset faster kernels while commits remain on CPU.
Verify its driver/runtime and run the same CUDA smoke/parity gates before
launching long experiments. Do not infer acceleration from AI TOPS.

The extra VRAM permits larger resident states, more concurrent independent
seeds, and larger validated work batches. It does not justify a globally
synchronized market or change the reference commit order. Keep bounded tiles
even if a 37.25 GiB score tensor fits: auxiliary rankings may multiply memory,
and stale whole-population scores are not equivalent to sequential decisions.

## Dynamical Effects Of Expansion

The default needs are `b_g=(g+1)^2`, with time budget `T=sum(b_g)`. At 30 goods
T=9455, at 100 T=338350, and at 200 T=2686700. Thus 30 -> 100 increases the
numerical time budget by 35.8x, not merely the number of goods by 3.3x. This is
not necessarily a longer real-world working day: the mapping from simulation
time units to a day changes. But g0's baseline share falls by 35.8x, while the
largest good's share falls from about 9.52% to 2.96%. Specialization opportunity
and the commodity mix change, not just execution size.

For a rare good with k concentrated producers, a random direct network sees
about F*k/N of them. With one producer and F=30, direct exposure is about 1%
at N=3000 versus 0.3% at N=10000. This can make distribution/intermediation more
important, but does not guarantee money emergence. With a constant producer
fraction, exposure is instead approximately unchanged at fixed F.

More goods than friends can reduce direct access to fully focused producers,
but friends can produce several goods and inventories can bridge paths. F/G
is a useful descriptive ratio, not a complete coverage or optimality theorem.
Changing F changes information access, repeated meetings, and network overlap;
it is never a neutral speed setting. Retain every explicitly requested friend.

Absolute thresholds (`min_trade_quantity`, `switch_time`, fixed count scales)
also matter when changing units. For a matched-demand comparison, specify
whether goods extend the range or subdivide the same range, how baseline shares
and time units are held comparable, and how learning/floors/thresholds transform.
Do not silently normalize only the time budget or only the learning curve.

## Gates And Next Experiment

1. Preserve existing artifacts; fingerprint/build the chosen native reference
   and record the complete effective profile, including culture and reputation.
2. Add activating reserve fixtures for count-versus-quantity and Python/Rust
   effective needs. Keep any behavioral correction separate from speed work.
3. Benchmark growth, crisis, and mature checkpoints with warm-up and repeated
   medians; include 100/200 goods and F=30/100. Time CPU/GPU phases and IO apart.
4. Implement stages 1-2 one at a time. Compare cached/uncached decision traces,
   quantities, accounting, and state at trade boundaries on small fixtures.
   Test exhaustion, replenishment, new contacts, near ties, and >128 goods.
5. Proceed to GPU stages only when the current bottleneck remains measurable.
   Use a stage-3 standalone scorer gate before migrating mutable sessions.
6. For accepted small numerical divergences, compare multiple seeds and common
   maturity windows for welfare, distribution, specialization, retailer margins,
   money circulation, friction, crisis drawdowns and recovery. Numerical errors
   below one tenth of contemporaneous TCE in comparable units may be negligible;
   that does not waive conservation, information boundaries, or repeated bias.
7. Separate scale experiments: paired seed panels for N=3000/10000 at G=100,
   F=30; then vary F=30/100 at fixed N/G; then compare G=30/100/200 under explicit
   demand calibration. Do not infer causality from one endpoint or exact crisis
   timing across nonlinear trajectories.

Initial engineering target: at least 2x reduction in comparable mature cycle
time without reducing the opportunity set. At the historical 35 s/cycle 10k
anchor, that would bring 2000 cycles to roughly 9.7 hours. The fresh profiled
39.8 s probe would instead imply about 11.1 hours after 2x. An eventual 5-10x
is a device-resident research target, not a measured or assured outcome.

## 2026-10-04 Measured Basket Acceleration

The next isolated experiment achieved the initial 2x engineering target:
packed local-observation scoring, exact target reuse and stable full-f32-key
radix ranking measured 2.12x (3000/100/30), 2.02x (10000/100/30) and 2.09x
(3000/100/100) against their matched retained Rust controls. Full arrays and
cycle counters matched. These are warmed in-memory cycles at particular
saved states, not complete-run guarantees or a controlled estimate of F/N.
All requested goods/friends remain active; no economic phase order changed.

Reject lazy prefix ranking and coarser priority buckets for speed: neither
improved on packed exact ranking. Staggered-packed B also had no extra speed
at the tested 10k state. The three-seed 500-cycle trace screen now matches all
78 common fields at every cycle of the frozen reference. Integrate A next
with its reference/rollback gate. Production remains unchanged, and heuristic
audits and large-scale monetary qualification remain separate work.

Device-resident eligibility and compact per-agent decisions are the next
substantial route; merely increasing GPU score throughput has already failed
to beat host sorting/transfer costs. Do not claim 5-10x or target-scale
phenomenon equivalence before measurement. Details and reproductions:
[BASKET_ACCELERATION_EXPERIMENTS.md](BASKET_ACCELERATION_EXPERIMENTS.md).

### Normal-Cycle Promotion And Next Device Boundary

The subsequent ordinary-cycle gate is complete. Native ABI 1 now selects
computation-only packed/radix/target caching for the qualified accepted basket
path (`auto`), with `reference` rollback and actual execution metadata on
checkpoint resumes. A newly exposed first-attempt dependency-index activation
difference was fixed before deployment. Complete states/counters/snapshots
match in the three-seed 500-cycle bridge test and all matched mature trials.
The installed DLL is backed up; no long economy was started for this promotion.

Normal-cycle medians measured 2.06x (3000/100/30), 2.16x (3000/100/100) and
2.14x (10000/100/30) against the same build's retained Rust reference. This
is not new Python-exact or Legacy-C equivalence, nor a complete-run forecast.
See the detailed evidence/priority caveat in the basket experiment document.

The exhaustive resident-GPU necessary-eligibility seam passed its key/mask
oracle checks and reduces G=100 output to 800 bytes. It is not a production
planner. Measured host/device query latency (roughly 83-99 us) makes a query
per trade an unsuitable next integration: serial query costs alone exceed
the optimized CPU cycle in the tested panels. Retain this negative result.

Next device milestone: move enough of a single actor's live local session
onto the device to execute multiple sequential quantity checks/replans without
CPU round trips, then publish compact dyadic deltas. First gate a single
session's trace and quantities against Rust, including reserves, replenishment,
minimum quantities and new reciprocal contacts. Only after session parity and
inclusive throughput improve should a whole-cycle/phenotype experiment run.
Keep economic wave/locking changes separate; no global-baseline barrier,
candidate pruning or rare-good preference is justified by this speed result.

### Resident Local Session Gate

The next milestone is implemented in isolation: CUDA runs live quantity checks,
local stock/need/accounting commits and after-trade replanning for a single
active actor. Parallel eligibility is followed by one serial binding choice;
there is no population-wide baseline barrier or new information available to
agents. Device state remains live across multiple decisions, with bounded
cooperative launches rather than a host round trip per trade.

Completed tests cover per-attempt decisions/quantities, f32 local accounting,
active reserves, exhausted and replenished offers, new reciprocal-contact
fixtures, attempt bounds, exact ties and >128 goods. The CUDA result is owned
diagnostic state, not a commit to the engine. Actual dyadic registration,
reciprocal metadata publication and authoritative population state are not
implemented by this prototype. No full-cycle acceleration is claimed.

The remaining work, in order:

1. Retain the measured CPU dependency-index reuse improvement and rollback.
   Drop offer-block masks: they slow the tested 100-friend cycle despite parity.
2. Completed in the isolated population owner: authoritative state and work
   buffers persist on-device across actors, with GPU-only gather/publication
   and no per-actor state capture/upload/download. Actor order is unchanged.
3. Dyadic registration/reciprocal histories, consumption preparation and
   remaining-need production are ported and gated. All actor phases (surplus/
   leisure, renewal, debt/failure, learning, private prices, spoilage and
   transparency/reputation) are now gated too. Common market/cultural demand
   closing and cycle reset are also ported. `step()` exports explicitly for
   CPU metrics/diagnostic tie ordering, not for any later economic decision.
4. Complete normal-cycle tests now pass on multiple seeds and mature checkpoints,
   including every array/counter/market scalar/snapshot and checkpoint resume.
   Extend to longer growth/crisis gates after computational changes.
5. Measure inclusive warmed throughput, VRAM and responsiveness on both GPUs.
   Promote only if it beats the optimized CPU path without opportunity pruning.
   Otherwise retain CPU execution and the negative evidence.

Earlier CUDA-session caching and packed input transfers reduced component
overhead, but their per-actor initialization/transfer costs gave mixed results.
The preceding local-only experiment reused fixed-size device workspaces with complete
dynamic-cache reset and quote rescoring; owned local state downloads are
coalesced. This improves local boundaries but is not authoritative residency.
Single-block/warp-row scheduling and GPU pre-sorted keys were slower in the
tested mature fixture; keep them diagnostic only, not new economic paths.
Sources, repeatable commands and timings are in the basket experiment document.

The authoritative population milestone is now implemented separately from
production dispatch. All state arrays remain device-owned; only compact
integer launch/error control returns between actors. One actor's changes and
reciprocal observations are committed before the next actor gathers quotes.
Preparation is a single-actor operation, not a global baseline barrier. CPU
export is an explicit diagnostic/snapshot boundary; a partially executed stage
must not be saved as a completed-cycle resume checkpoint.

The mature 30-friend gate exposed a subnormal observation-count issue in the
earlier CUDA local kernel. Preserve positive decayed f32 histories explicitly
when widening to f64, including their accepting-partner breadth. Do not accept
this as harmless scheduling drift. Aggregate stage totals must also be added
trade-by-trade rather than regrouped by actor. Both fixes have regression tests.
Keep full-stage performance evidence separate from optimized normal-cycle
measurements, especially where many small trades make CUDA barriers expensive.

The all-actor phase port is still an isolated diagnostic owner, not a CLI
production backend. Its normal-reset benchmark includes phases 0..4 in the
same actor order, with optimized Rust event search as the comparator, but
excludes common market close, snapshots/checkpoints and import/export. Full
population actor timings cannot qualify the 10-second whole-cycle target.

The final normal-reset full-population actor gate does not convincingly beat optimized
Rust: 3000/100/100 takes 12.598 s on GPU versus 12.647 s in Rust (3-repeat
medians); 10000/100/30 takes 44.569 s versus 18.951 s (one trial). Every state
array and counter matches. These are not complete cycles or measurements of
10000/100/100. Earlier independently prepared exchange timings executed fewer
trades and must not be summed into a cycle forecast. A minimum-key shuffle
reduction produced no convincing gain and was reverted.

The sampled 10k phase timeline attributes about 86% to surplus exchange,
including host gaps/launch waits. Prioritize bounded device-side orchestration
and serial replan/control overhead after the full-cycle correctness boundary;
optimizing actor period-close arithmetic alone cannot bridge this gap. Keep
Rust production until inclusive matched complete-cycle measurements improve.

### Complete-Cycle Update, 2026-10-04

The isolated GPU owner now runs entire ordered economic cycles. Three mature
3000/100/100 cycles match Rust exactly, including metrics/history; GPU takes
13.18, 20.28 and 15.68 s versus Rust 13.67, 23.15 and 14.71 s. A mature
10000/100/30 cycle also matches exactly but takes 43.63 s versus Rust 18.17 s.
Normal reporting is included; the final cycle includes an uncompressed checkpoint.
These small panels do not establish acceleration or qualify 10000/100/100.

The full-cycle boundary is no longer the missing correctness milestone. Next
measure/optimize local exchange orchestration, compact control returns and the
serial dirty-row replan loop. Keep computational experiments separate from
economic scheduling. Retain only repeatable gains with exact regression gates;
do not start another long GPU economy merely because the full port is complete.
See the basket experiment log for dated artifacts and negative launch trials.

The fresh, fully active 10000/100/100 panel matches Rust on cycles 1-3, but
GPU time grows from 9.53 s (no trades) to 17.58 and 21.12 s. Rust takes 4.29,
5.21 and 6.34 s. This excludes checkpoint I/O and is not a mature target gate.
Device state occupies 1.357 GB before scratch/pool/context. The next measured
bottleneck is local search/replan (about 93% of sampled exchange timeline),
not VRAM capacity. Deferred error control removes one small host wait per
session without allowing any invalid-score commits; its gain is only 1-2%.

The overnight independent-accounting trial retains one serial chosen trade and
parallelizes only its disjoint field writes, before live replan invalidation.
Five-repeat paired actor prefixes improve by 2.3%/5.7% (3k/100/100 and 10k/100/30);
complete mature cycles remain exactly equal to Rust. GPU still takes about
39 s versus Rust 19 s in the latter panel. This is a modest computational gain,
not GPU production acceptance. Continue with an exact candidate traversal/layout
trial, then device-side orchestration if profiling still justifies it. Keep all
goods/contacts and immediate ordered trades; measure mature 10k/100/100 before
claiming the 10-second target. Details/rollback and JSON artifacts are logged in
the basket experiment document.

Parallel per-good post-commit cache invalidation gives a further repeatable
17.9%/23.8% prefix-time reduction without changing any predicate or trade.
Complete 3k/100/100 cycles now take 9.85/15.29/12.75 s versus Rust
12.42/20.26/14.87 s; two 10k/100/30 cycles take 29.18/30.69 s versus
17.80/18.43 s, with exact state/metrics/history. Normal reporting and final
checkpoint I/O are included. These are small panels, not mature 10k/100/100
qualification. Offer-major full-row traversal was slower by 13-22% and reverted.
Keep the retained Rust production reference and continue profiling/cache reuse
before attempting economic scheduling changes.

Broad and incremental exact peer-minimum caching also preserve parity, but do
not produce convincing benefit across both panels; removed their allocations/
helpers rather than keeping additional computational variants. Next separate
kernel-dispatch intervals from control readback/host gaps in sampled profiling.
The optional timing must be observational and its enqueue-gap limitations stated.
Use that evidence to size a bounded device-side orchestration experiment, keeping
the current exact ordered CUDA kernel and protected Rust as controls.

Inner-kernel observational timing now separates row search/waits, quantity
planning, accounting and invalidation. On a normal 512-actor 10k/100/30 prefix,
row search is 61% and quantity planning 19% of the measured critical path;
overlapping block-row sums are not whole-cycle timings. Rejected three noisy
trials (row shuffle, empty-row bypass, quote preparation), preserving exact
parity but only 0.3-2.3% gains with slower pairs. See dated JSON/rollback records.

Retained a small compiler-only improvement: specialize actual unchanged G/F
strides, preserving arithmetic, every option and the runtime ABI. Paired
prefix medians improve 3.0%/4.5%. Complete mature 3k/100/100 cycles are
9.45/14.46/12.28 s versus Rust 12.76/20.17/14.38; two 10k/100/30 cycles are
28.99/29.13 s versus 17.76/18.78, including normal reporting/final checkpoint.
All state/metrics/history comparisons pass; these small panels neither promote
GPU to production nor qualify mature 10k/100/100. Compiled-source hashes now
include G/F constants, separately from the unchanged raw CUDA source hash.
Continue with exact traversal arithmetic and shared ordered budget reduction,
then a separately labeled target-scale gate. No economic schedule changes.

Incremental exact common-pair membership gives a more substantial retained
gain: own-offer AND peer-acceptance candidates are stored in a full list with
inverse positions, updated immediately when either traded good's masks change.
This is a representation of existing necessary conditions, not top-k selection;
replenished offers are reinstated and the full canonical key preserves ties.
All five paired prefixes improve, with median time reductions of 19.8%/12.3%.
Complete 3k/100/100 cycles take 7.84/11.43/9.36 s versus Rust
11.83/19.27/13.65; mature 10k/100/30 takes 24.28/24.67 s versus
17.30/18.43, including reporting/final checkpoint, with exact state/history.
These small panels do not qualify mature 10k/100/100 or promote GPU to production.
Index progression, shared serial budgets and full bitmap/list rebuilds were
rejected for insufficient or negative paired gains. Next refresh the inner
profile and broader exact gates before choosing another computational trial.

Unsigned native warp reductions preserve the 64-bit score/slot minimum and
give a further modest paired gain: 3.3%/6.6% prefix-time reduction, with exact
state/counters. A shuffle-only recheck still fails and is not kept separately.
Full 3k/100/100 cycles are 7.59/11.18/9.44 s versus Rust
13.13/20.25/14.62; mature 10k/100/30 is 24.02/23.80 versus
17.46/18.16. Normal reporting/final checkpoint are included. No mature
10k/100/100 gate or 10-second qualification is implied by either small panel.
Check a short fresh target-scale panel separately, then prioritize remaining
row/quantity costs and exhaustive scoring layout/compiler specialization.
Keep the protected Rust DLL and ordered production dispatcher unchanged.

Cycle reporting no longer computes unused local-liquidity/purity table fields.
All six monetary aggregates remain exactly equal to the full-table oracle;
dashboard good tables retain their complete diagnostics. Five paired CPU
reporting trials reduce median component time 0.87->0.23 s and 1.17->0.28 s
in mature 3k/100/100 and 10k/100/30 states. Complete-cycle follow-ups remain
exact: GPU 7.15/10.53/8.77 s and 22.92/23.85 s, including normal reporting/
final checkpoint. These are not 10k/100/100 qualification or causal speedup
estimates. The protected Rust DLL is unchanged; its normal report also benefits.
Smaller 64/128-thread defaults are rejected after a matched sparse-launch
sweep. Next test parallel computation of independent selected-price quotients
without changing f64 order, eligibility or serial commit/actor scheduling.

The two-lane quotient trial is rejected for slower/noisy timings. Retained
parallel independent observation widening is more useful: five paired prefix
trials improve in both panels (14.8%/9.5%), while the friend-order f64 sums,
subnormal positivity and all economic predicates stay exact. Complete cycles
are 5.97/8.90/7.52 s at 3k/100/100 and 21.45/22.06 s at 10k/100/30,
including normal reporting/final checkpoint, with exact state and history.
405 targeted tests and the three mature-checkpoint stage gates pass. These
are not the mature 10k/100/100 target or thousands-of-cycles qualification.
Refresh the inner profile after this change; consider on-demand exact reserve-
budget reuse rather than the rejected unconditional serial budget refresh.
Any such cache must preserve ascending sums and invalidate before the next
ordered decision. Test incremental invalidation/replenishment and mixed
magnitudes, then require matched paired benefit before retention. Keep
device-side orchestration as a separate computational experiment if profiling
still shows material host/launch cost; no global economic clearing.

The fresh all-active 10k/100/100 follow-up is exact on cycles 1-3 but still
takes 6.87/10.79/13.93 s (normal reporting/final checkpoint included), versus
Rust 2.41/3.42/5.74. Cycle 1 has no trades; this is not a mature target gate.
After observation widening, row/search remains the main critical interval
(0.540 s in a 512-actor instrumented prefix), followed by quantity planning
(0.280 s). First measure the actual reserve-budget call frequency before
adding an on-demand cache: the 3k panel's reserve bias is zero, the 10k panel's
0.5. Cross-panel timings are not controlled population/contact scaling tests.
No 10-second mature 10k/100/100 or thousands-of-cycles claim is yet supported.

The measured prefixes never execute a reserve budget sum, despite 158k norm
checks in the reserve-enabled 10k panel. Do not add a budget cache for this
workload. A computational CUDA Graph prolog instead gives 4.6%/6.7% paired
prefix reductions while preserving exact gathering/scoring and live dyadic
state. Complete mature cycles and fresh 10k/100/100 cycles remain exact; the
fresh target panel still takes 6.73/10.53/13.61 s, not a mature-speed gate.
10,000 cached graphs fit the local GPU, but add about 1.28 GB driver allocation
outside CuPy's pool. Alternating complete-cycle trials subsequently reject
the graph prolog: no median gain at 3k, only 1.2% at 10k, with two slower
pairs in both panels. Removed it from the current owner; saved explicit
negative-control replay remains diagnostic only. No production or economic-
order change is authorized by a small prefix gain alone.

Next computational milestone: a **bounded device actor driver**, initially
one actor per launch, progressing through that actor's existing phases 0..4.
This is not a cohort baseline/clearing wave: actor A's preparation, need
exchange, production/renewal, inventory exchange and close all finish before
actor B starts. Reuse the proven source bodies rather than rewriting economic
formulas. Preserve each stage's original serial reductions, exhaustive scorer,
canonical winner and live after-trade invalidation; retain all contacts/goods.
Publish the completed local session before the next phase/actor observes it.

Use grid-stride work only for independent gathering/quotes/scoring/scatter,
not reordered f32/f64 reductions. Cooperative grid barriers separate dependent
stages. Keep a compact error/progress return at bounded launch boundaries;
invalid scores must prohibit commits/publication and invalidate the owner.
Start with small geometry, both transparency modes, odd/wide shapes, unknown/
nonreciprocal links and replenishment/NaN gates, then the three mature states.
Test a small actor batch only after measuring worst dispatch duration on this
Windows display GPU; do not put an unbounded whole cycle under the watchdog.
Compare exactly with the direct GPU owner and protected optimized Rust.
Only after exact multi-cycle parity and useful alternating paired benefit
consider making this the GPU diagnostic default. Report full target-scale
cycles separately from partial stages; do not infer mature 10k/100/100 or
thousands-of-cycles throughput from fresh no-trade initialization.

The bounded device driver now passes initial small full-cycle and mature prefix
gates. A whole actor can still take about 250 ms in the measured prefix, so the
driver also yields after four existing replan chunks without regathering,
rescoring, publishing early or letting another actor start. Resume uses the
same private local session. A single 40-byte progress/timing readback and
device `globaltimer` distinguish execution/preemption intervals from host
enqueue gaps. The economic attempt/choice budgets are not shortened.

Five paired prefixes suggest roughly 11-14% reductions with batch2, but the
inclusive 3k/100/100 paired full-cycle test instead finds a 2.5% slowdown.
Keep the direct resident owner as default; do not promote based on prefixes.
Three complete 3k cycles and two mature 10k/100/30 cycles retain exact state,
counters, reports and history, including final checkpoint I/O. The latter
still takes 20.77/21.40 s versus Rust 16.57/17.91 s and is not target-scale
qualification. Finish the inclusive 10k paired gate, then use the result to
choose a geometry-specific computational trial or reject fusion. All-active
10k/100/100 and thousands-of-cycles throughput remain unqualified.

The inclusive mature 10k/100/30 driver comparison gives a small reproducible
3.3% reduction (21.384080->20.679267 s, all five pairs improve), unlike the
3k/100/100 loss. Keep it as an explicit diagnostic probe, not a default or
geometry-independent acceleration. Next complete the broader regression and
fresh full-target paired gates. A useful follow-up workload is a short natural
10k/100/100 warmup checkpoint, not a tiled sparse-contact mature state; only
after exact multi-cycle checks and an explicitly bounded runtime should such
a timing/profiling panel be started. No thousands-cycle economy is justified
by these gains. If fusion is still weak, move to the profiled row/quantity
critical path rather than changing economic heuristics or restoring waves.

Independent observer candidate: avoid widening the two full friend-volume
arrays merely to evaluate circulation booleans in the compact monetary
aggregate path. Use an explicit strong float64 threshold so float32 values at
epsilon/subnormal boundaries retain the original predicate; preserve full
diagnostic table precision. Benchmark against the saved previous compact path
as well as the full-table oracle, require exact six aggregates and unchanged
state, and measure complete reporting benefit separately. This does not change
agent information, prices, trade decisions or reported metric definitions.

Fresh all-active target paired cycles are exact, but reject general driver
promotion: direct/device medians c1 6.390/5.933 s, c2 10.680/10.955 s,
c3 12.569/13.093 s. Only the zero-trade initialization improves; trading cycles
lose in all three pairs. Next profile pre-trade scoring and consider **exact
lazy key materialization** under the same necessary eligibility masks, using
the frozen session quotes. Temporarily unavailable offers must be recomputed
when replenished; all feasible options and canonical tie order remain present.
This is computational representation, not economic option pruning.

Because full scoring currently validates even unused keys, first establish a
conservative packed-input proof of finite f32 intermediates and fall back to
the original full scorer on all unsafe inputs. Reuse its body, never replace
the pricing formula. Check NaN/Inf and finite extreme ranges, threshold and
subnormal cases, common-list updates, unknown contacts, replenishment and mature
multi-cycle arrays/counters/reports. If useful, compare inclusive trading-cycle
panels before retention; zero-trade speed alone is insufficient. The bounded
driver stays explicit diagnostic-only and ordinary production Rust/direct GPU
references are unchanged. The 10-second mature 10k/100/100 milestone remains
unachieved. Do not start a long economy or promote fusion from these results.

### 2026-10-05 01:11 UTC: Exact Lazy-Key Trial

The explicit `LazyBasketPopulation` probe now preserves the direct ordered
actor schedule. Keys use the original scorer's separate f32 instructions and
frozen local quotes. They are materialized on first necessary eligibility or
dependency use, not discarded when stock is temporarily absent. Dependency
tests compute their exact original answer, including unseen keys; no wider
heuristic invalidation or candidate truncation is introduced.

A device proof gate permits lazy computation only for finite nonnegative
packed prices <= 1e20, roles in {0,10,11,12}, and TCE in [0,1]. The existing
1e-6 f32 denominator floors bound all score intermediates below 3e28, far below
FLT_MAX. This is not a price cap: all other input ranges run the unchanged full
scorer, including its validation of unused NaN-score cells before publication.
The positive canonical-key range cannot collide with the uncomputed sentinel.

32 focused tests and three mature 128-actor/all-phase Rust comparisons pass
exactly. Inclusive paired full-cycle timing is in progress. Keep this probe
separate from the bounded device driver and the protected default until measured
trading-cycle benefit, complete multi-cycle parity and further boundary tests
justify any promotion. No long-run or 10-second target claim follows yet.

Completed c501 full-cycle pairs reject this route: five direct/lazy medians
6.080/8.672 s, and three direct/initially-eligible-eager medians 6.250/8.946 s.
All array/counter/scalar/report/history gates are exact, but every pair loses.
Keep exhaustive parallel scoring; the lazy probes are documented negative
controls only. Next continue independent exact observer-memory work, and
profile/measure launch parameters without altering economic state or options.

The native-history observer predicate is retained after 17 tests and five
exact/read-only pairs in each mature panel: compact reporting is 39-51% faster,
without widening two full tensors. A one-element f64 threshold array preserves
the former input precision. This observer-only gain is not a cycle-wide factor.

The current optimized cooperative block sweep rejects a smaller grid: 48/32
blocks lose at 3k/100/100, and the ~0.4% 48-block result at 10k/100/30 loses three
of five pairs. Keep the original device-sized grid. An exact selected-price-root
identity is now under full-cycle timing; every positive f32 input >= EPS has
been exhaustively checked against a noinline f64-root oracle, with zero root
cast / unrounded >1 predicate differences. Leave it diagnostic until inclusive
trading-cycle pairs and all mature/multi-cycle state/report gates pass.

Root-only 3k full-cycle pairs are exact but inconclusive (~0.3% median gain,
two of five losses). Do not promote. Compact warp-row 1/4/8-block probes are
exact but substantially slower in both mature panels, so reject this route.
Keep normal block-row/cooperative-grid scheduling. The proven nonbinding-cap
division shortcut is now checked on fresh full target c1-c3, paired normal
reporting plus final checkpoint I/O. Do not extrapolate early cycles to mature
thousands-of-cycle throughput. Further work should target profiled binding
planning/control overhead without altering choices or private information.

### 2026-10-05 02:10 UTC: Completed Gates and Control Profile

The nonbinding-cap shortcut does not justify promotion: three paired fresh
10k/100/100 complete c1-c3 runs are exact through reports and final checkpoint
I/O, but trading-cycle medians are 10.177/10.154 s and 12.909/12.871 s
(direct/trial). Gains are mixed and below variability. Initialization has no
trades and cannot qualify throughput. The 10-second mature target is unmet.

572 targeted regression tests pass, including all new lazy, root/cap, warp and
observer boundary cases. No production Rust DLL or economic dispatch changes.

512-actor contiguous-prefix cProfile panels show control readback waiting
accounts for 1.039/1.239 s out of 1.236/1.419 s (3k/100/100 and 10k/100/30).
This includes GPU execution, not just CPU/copy cost. Remaining instrumented host
time is only about 0.18-0.20 s; native host control alone cannot promise a 10x
gain. Nested cumulative times and sampled CUDA-event timelines are not additive
hardware-exclusive times. Next measure an explicit reusable 20-byte pinned
control-buffer trial with identical blocking completion/error flags. Keep it
diagnostic until alternating inclusive cycles, exact state/report boundaries and
owned-return/stream/error tests establish a useful gain.

Pinned transport's five complete c501 pairs are exact but inconclusive (1.2%
median, two losses). Quantity-only speculative per-row planning is also exact
in three five-pair mature prefixes but offers no stable gain. Next test the
unchanged final price/commit arithmetic in that per-row computational probe.
Scratch speculation must never publish nonwinner cache flags, alter canonical
choice/rejection order or consume attempt budget. No global agent optimization
or synchronous economic wave is allowed. Retain only inclusive stable benefit.

Full speculative price/commit rows are exact but slower as well (about 1-5%
in mature prefixes). Reject them. Next audit frozen winning-key reuse before
considering an exact ratio/price cache, and create a bounded natural all-active
10k/100/100 c4-c13 parity/profiling checkpoint. Existing fresh c3 passed every
state/report/history/I/O gate; further cycles must pass individually too.
This is a short target-workload warmup, not thousands-cycle or mature acceptance.

Read-only frozen-key audit finds about 29-30% ratio/accepted-price reuse at
mature 3k/100/100, but only about 5% at mature 10k/100/30 and 3% at fresh target
c3. Test exact last-key memoization independently, with original miss arithmetic,
per-session resets and an invariant guard on nonmutating BUY/SELL accounting.
No changed prices, live quantity/cap choices, ranking or agent observations.
Promote only a stable inclusive benefit; a high cache-hit count is not a speedup.

The natural target c4-c13 warmup is complete and exact through every whole cycle
and final checkpoint. GPU grows from roughly 14 s to 38 s/cycle as accepted
trades reach 1.6 million; c13 Rust is 59 s. Reporting/final I/O are included.
No mature/long-run or 10-second acceptance. The checkpoint supplies a real
all-active target workload for bounded optimization panels without tiling.
Next finish frozen-quote pairs and test row grids using actual CUDA occupancy
(G100/F100 has four 256-thread blocks/SM) rather than assuming one block/SM.
More independent rows may run concurrently, never more economic actor turns.

Frozen-quote caching is exact but rejected as a default: ~0.7/2.3% prefix gains
with mixed pairs in mature panels, ~1.1% loss at the natural target. Occupancy
has passed 20 focused cases and is now in five-pair 76/100-row-grid comparisons.
Keep the direct owner/Rust reference until inclusive useful benefit is proven.

Completed 76/100-block pairs reject the occupancy trial: all five pairs in all
three panels lose (8-11% slower), although state parity and resident capacity
gates pass. Keep 76 blocks and the direct owner. Next finish the combined focused
regression, then inspect rejection densities and exact key-first row gating
before attempting more complex common-list tile caches. Exhaustive options,
canonical ties, NaN failure order and replenishment remain mandatory. Do not
recreate rejected peer caches or economic waves. This overnight window remains
active until 06:00 UTC only; close its helper/pause automation at that deadline.

02:50 UTC: the combined 692-case focused regression passes with no skips;
JSON/JUnit results are saved. All measurement/test jobs in this chunk finished.
Continue the remaining overnight window with the next independent row-search
trial. Only the bounded Idle helper remains; protected Rust/default geometry
are preserved. The natural c13 target checkpoint is ready for short parity and
inclusive timing panels, not a mature or thousands-cycle throughput assertion.

The live row-scan audit is exact and finds 64-88% of repeated common-candidate
visits have frozen invalid scores, rather than frontier rejection. Key-first
predicate ordering is exact but has no repeatable useful target benefit; do
not promote it. Per-need positive common index/inverse lists are also exact,
including replenishment, but every paired panel loses 4-9%; reject them.
Test the independent much smaller frozen/live bit-mask intersection only after
its invariant/trace gates (57 cases pass). Never confuse eliminating repeated
known-invalid computational work with pruning goods/friends or altering choices.
After those pairs, profile the natural c13 target's inner critical path before
the next search/controller experiment. Keep the normal direct owner meanwhile.

The bit-mask trial also loses at the target (all five pairs, ~4%) and is not
promoted. The exact natural-target inner profile shows row/grid waiting
1.73 s, selected quantity 0.81 s and accounting 0.44 s in a 4.19 s instrumented
512-actor prefix. Overlapping row observation/target totals are NOT additive.
Next test exact ordered observation-prefix checkpoints: only the suffix from
the earliest changed friend is recomputed in original ascending f64 order.
Never replace it by a non-equivalent delta sum. Fixed-capacity scratch tails,
subnormal histories, multiple dirty friends, smaller reset limits, all attempt
traces and complete cycles must pass before any promotion. Keep timing gates
separate from semantic tests; retain only consistent inclusive benefit.

Exact observation prefixes also fail the target usefulness gate (all five
pairs slower, ~12.4%). Keep them diagnostic only. The next independent design
is at most 64 monotone integer bins of ALL frozen canonical keys, prepared once
per need/session. Search complete bins in rank order with live masks/frontier,
and stop only when later bins are mathematically unable to beat the complete
winning bin. This is exact indexing, not top-k or a changed heuristic. Gate
bin completeness/monotonicity/ties/refill/lowered frontier/NaN order and include
preparation cost before any inclusive promotion. Do not restore full GPU sorts
or rejected peer caches. Four new diagnostic files' 178 tests pass; the wider
combined focused regression is running. Default sources/reference are intact.

03:36 UTC: the combined **870-case** regression passed with no failures/skips;
JSON/JUnit and explicit compile-only checks are saved. All test/measurement
workers finished, the bounded Idle helper remains and the overnight automation
is NOT paused. Continue the rank-bin experiment in the remaining authorized
window, following the design/invariants in BASKET_ACCELERATION_EXPERIMENTS.md.
At 06:00 UTC close this ONE night's helper/automation. No target-speed success
or mature macro-phenomenon claim follows from these exact negative controls.

03:50 UTC: all 72 exact rank-bin tests pass, including every static key and
live native attempt. All five paired timings on each of three panels lose
25-36%; the index is rejected. Do not promote it or restore full GPU sorts.
Next gate the distinct 512/1024-thread compact warp geometry with actual
compiled occupancy and explicit launch bounds. Initial unbounded 1024-thread
compilations correctly fail the pre-launch resource gate; that evidence is
retained, not hidden or bypassed. Normal direct 256-thread/76-block execution
and the protected Rust DLL are unchanged. Timing/whole-cycle gates remain
mandatory before any geometry promotion; there is still no 10 s target result.

04:06 UTC: both resource-bounded wide geometries are exact but ALL paired
geometries lose (best target ~23-26% slower). Thin trace retains all reciprocal
publication/totals inputs; removing the entire trace was rejected by source
inspection, since it is NOT write-only diagnostics. Omitting only unused
5/8/9 fields is exact but its ~0.4% target difference is below variation and
mixed in direction. Keep all these trials explicit/non-default. Next gate
parallel widening inside wide warps, retaining serial ascending f64 sums;
this is an independent computational control, not a changed economic path.

04:12 UTC: parallel observation widening helps the rejected wide layout but
still loses versus the normal block-row kernel; no promotion. Finish the last
1024 control and combined regression, then investigate the next independent
publication-epoch design described in BASKET_ACCELERATION_EXPERIMENTS.md.
It retains the first row-completion barrier and all row parallelism, replacing
only the redundant second all-block arrival with a proven device-scope commit
release/acquire dependency. It remains a DESIGN, not tested code or a claimed
speedup. Tiny repeated-epoch visibility/continuation/reset gates precede native
trace and paired-timing gates; never weaken memory order to obtain timing gains.

04:19 UTC: all timing controls are complete and the combined **1,099-test**
regression passes with zero failures/skips (343.06 s); compile-only/whitespace
checks pass. The protected Rust/raw normal CUDA hashes remain unchanged.
Only the bounded awake helper remains, not a long economy or a competing test.
Continue THIS authorized window with the isolated publication-epoch litmus/design
above. It is NOT implemented or measured yet. At 06:00 UTC stop only this helper
and pause this night's automation; no continuation into another night. The
10 s complete 10k/100/100 target and mature thousands-cycle acceptance remain
unachieved. Latest complete natural c13 is still 38.139 s vs Rust 59.024 s.

04:42 UTC: the publication-epoch implementation passes 59 focused gates,
including repeated release/acquire visibility and whole small cycles, but its
~0.4% target difference is below variation. Frozen-input non-aliasing passes
47 tests and is similarly inconclusive (~0.1% target). Neither is promoted.
Session-invariant effective-need memoization passes 47 tests; all five target
prefix pairs win but ~0.9% requires confirmation/whole-cycle gates. Other
panels remain noisy; do not promote yet. Next independent control folds the
final leader-only row reduction into its existing publication barrier; no
grid barrier, choice, arithmetic, tie or serial agent order is removed.
Full details/JSON/JUnit are in BASKET_ACCELERATION_EXPERIMENTS.md. Default
CUDA/Rust are unchanged; 10 s whole-target acceptance remains unachieved.

04:55 UTC: row-publication folding passes 47 gates and all five target prefix
pairs win (~0.8%), but full mature 3k timings win only 2/5 pairs with much larger
variation. It is exact but unpromoted. Dynamic within-actor row assignment also
passes 47 gates, yet EVERY paired prefix loses on all panels; reject it. This
does not alter agent turns or return to economic waves. Effective-cache target
confirmation and combined regression follow; only short justified complete
target gates, never a long economic run on an inconclusive micro-optimization.

05:13 UTC: 85 shared native tie/rounding/refill boundary gates pass for every
new probe. Cache confirmation is exact but wins only 5/7 pairs (~1.3%, overlapping
variation); no promotion. Full natural 10k/100/100 c14..16 is exact, including
normal reporting and final independent GPU/Rust checkpoints, but row folding
loses ALL three cycle timings. Keep normal CUDA and protected Rust unchanged.
Normal whole cycles are **40.606/40.059/41.180 s** vs Rust **83.567/70.314/73.373 s**;
these early states do NOT establish maturity/thousands-cycle phenomena or 10 s.
The combined regression is running alone. Next independent design is ONE
reusable, bounded, host-submitted conditional graph with a device actor index,
not the rejected O(N) per-actor captures or fused driver. SDK/API inventory and
explicit ABI/link/visibility/failure/timing gates are documented in
BASKET_ACCELERATION_EXPERIMENTS.md. This is unimplemented/unmeasured and must
not be assumed to meet the target or justified by `.get()` wait time alone.

05:34 UTC: the combined targeted regression is complete: **1,431 passed**,
zero failures/skips, 486.10 s. Its JSON/JUnit manifest explicitly limits this
to targeted regression, not the full historical suite or long macro acceptance.
The new driver-API conditional capability gate passes **120 bounded cases**:
host-compiled SDK ABI, actual cooperative occupancy, all-writer visibility,
zero/128/capped loops, repeated reset, pre-requested stop, injected failure and
resource destruction. No CUfunction is passed to cudart as a registered symbol.

A separate bounded SESSION-loop prerequisite then passes **61 native gates**,
including all attempt fields/caches, three small complete cycles, ties, refill,
smaller reset limits and fail-closed NaN publication. It executes the SAME normal
kernel at most four times before the original host check; it does NOT implement
the proposed device-indexed complete actor graph. Its five-pair prefix timing
is running alone; preparation is included and recorded, not hidden. Default
GPU/Rust remain unchanged. Stop this authorized window at 06:00 UTC.

05:46 UTC: the conditional SESSION timing control is exact but unpromoted:
both mature panels are slightly slower, target confirmation wins 5/7 with
only ~0.8% overlapping variation. Halved compact control traffic is not itself
a meaningful cycle-speed gain. Nested conditional cooperative counters pass
120 additional cases and 15 ABI/resource/lifecycle gates pass. The final combined
focused regression is running alone; no competing economy or measurement.
The complete device-indexed five-stage actor graph remains unimplemented.
Its next safe one-actor/stage-by-stage/interruption/inclusive-timing gates are
now recorded in BASKET_ACCELERATION_EXPERIMENTS.md. Do not promote these partial
controls or confuse early c14..16 exact whole cycles with mature macro acceptance.

05:57 UTC final validation: **1,507 focused tests pass**, no failures/errors/
skips, 483.63 s. `gpu_targeted_regression_20261005_final.{json,xml}` includes
the exact file manifest and current source/reference hashes. Repeated single
and nested bounded counter gates each pass 120 cases after the final edits;
their `*_litmus_final_20261005.json` artifacts are saved. All 45 explicitly
selected Python files compile, new graph files have no trailing whitespace,
and `git diff --check` passes (existing LF/CRLF notices only). Native/raw normal
CUDA hashes are still protected/unchanged. Every heavy job has exited; only
this night's bounded Idle helper remains until the final deadline cleanup.

No new computational control is promoted. Whole early natural 10k/100/100
remains **40-41 s**, not 10 s. A completed GPU economic period plus normal
reporting/final checkpoint parity is established on short/mature panels,
but mature 10k/100/100 thousands-cycle throughput/phenomena are NOT established.
The next architecture gate is the complete single-actor conditional body,
followed by bounded serial actor batches and inclusive paired cycles; its
potential host saving must not be extrapolated to a 4x device-compute gain.

06:00 UTC closure: the bounded helper reports inactive at 06:00:02 UTC and
has exited; no Python test/measurement/helper worker remains. The existing
overnight automation was updated through the native tool and its saved
status is verified **PAUSED**, with the original fields preserved. This
authorized night is closed; no automatic continuation into another night.

### 2026-10-05: Newly Authorized Complete-Actor Graph Trial

After the overnight closure, the human authorized the proposed complete-actor
experiment. One reusable HOST-submitted conditional graph now runs the existing
five actor phases, two unchanged full-choice replan sessions and immediate
reciprocal publication. Dynamic actor/cycle index loading does not change
arithmetic, observations, actor/trade order or shared-culture period boundaries.
At most eight actors execute serially before returning compact status to host.
This is NOT the rejected fused driver or synchronous wave/session clearing.
Production Rust/DLL and normal GPU dispatch remain the protected controls.

Five matched 512-actor prefix pairs per panel are exact against Rust. Graph-8
reduces median prefix time by 14.91% in mature 3k/100/100, 15.86% in mature
10k/100/30, and 6.74% in early natural 10k/100/100; it wins all 15 panel/pairs.
See `basket_gpu_actor_graph_paired_prefixes_20261005.json` and the detailed
scope/latency/diagnostic notes in BASKET_ACCELERATION_EXPERIMENTS.md. Complete
three-cycle report/checkpoint gates are running alone. Do not extrapolate
prefix timings to whole-cycle throughput, mature target economics or 10 s.
The old overnight automation stays PAUSED; only scoped test/measurement guards
are used. No installation, power-plan change, DLL replacement or Git push.

Complete paired gate now passes three successive periods in BOTH early
10k/100/100 and mature 3k/100/100, with exact Rust arrays/counters/scalars/
reports/history and independent final checkpoints. Target GPU is 35.80-36.92 s
against matched normal GPU 38.16-40.09 s (median time reduction 6.53%); mature
GPU is 5.48-8.08 s against 6.63-8.67 s (11.27%). These are one restart pair
per panel, not independent repeated full-run acceptance. Checkpoints and exact
timing scopes are in `basket_gpu_actor_graph_whole_cycles_20261005.json`.
Final lifecycle hardening passes 270 focused regressions, then nine strengthened
direct Rust trace cases. Three final-source target prefix pairs retain 5.95%
gain, all exact. See the manifest/JUnit and final prefix confirmation artifacts
listed in BASKET_ACCELERATION_EXPERIMENTS.md. Normal GPU and protected Rust are
NOT replaced; this architecture is retained as an isolated promising candidate.

Next: audit and test exact device-side reuse of unchanged quote/score inputs
between an actor's two sessions, resetting dynamic feasibility and observing
live state as before. Cache misses must fully rebuild, with exact tie order.
Do not apply the rejected global offer-disable shortcut or resurrect waves.
10 s for a complete mature 10k/100/100 period is still unmet. A full multi-seed,
thousands-cycle macro qualification is still missing. All new jobs are scoped,
not an automatic continuation of the closed overnight window.

### 2026-10-05: Frozen Score Reuse Gate Completed, Not Promoted

Both same-actor quote memoization implementations preserve the full choice set,
current inventories/needs/contact IDs, and normal per-session dynamic-cache
reset. All packed f32 quote inputs are compared as BITS, including signed zero
and subnormals. Changed inputs/invalid actor metadata rebuild ALL scores; NaN
failure stops before scatter/publication/another actor. No heuristic changes.

Five alternating 512-actor pairs per panel reject promotion. Final conditional
and guarded-scorer target improvements are only 0.078% / 0.068%, with 4/5 wins,
not a material gain beyond variation. Mature-panel changes are also below 1%
or mixed. All score pairs have 512 first scores and 512 cache hits, so a high
hit rate is NOT evidence of a useful whole-cycle speedup. The initial and final
conditional source versions have separate JSON artifacts; no timing is reused
as evidence for a different source. Tests/measurement manifest and detailed
negative-control results are in BASKET_ACCELERATION_EXPERIMENTS.md.

A separate EXACT source-budget cache also passes every gate, but loses all
five target pairs (0.195% median) and all mature 10k/30 pairs (1.403%). Its
range guard permits delta updates only when ALL relevant sums are exactly
representable in f64, otherwise the original ascending sum is used. A read-only
audit then finds ZERO actual budget queries in all three tested prefixes:
the current target c13 has media-reserve bias 0, while the mature 10k/30 panel
has 0.5 but never enters this budget branch here. Do NOT optimize an expensive
looking branch without first measuring its actual use. No production promotion
or long economy is justified by these negative results.

The refreshed retained actor-graph profile still spends about 3.619 s of an
instrumented 3.960 s target PREFIX in its exchange/replan critical intervals.
Row search/grid wait is 1.726 s, quantity planning 0.811 s and accounting 0.436 s.
These include instrumentation/waits, and overlapping block totals are NOT
additive. All 512 actors/199428 attempts/195135 accepted trades match Rust.
This is not a whole-cycle or mature-target speed estimate.

Next bounded candidate, NOT yet implemented:

1. Count actual target-branch and breadth/sqrt calls before changing another
   cache. Keep the already rejected rank bins, predicate masks, inverse lists,
   speculative row quantities and last-key caches as negative controls.
2. If frequent, test an exact O(F) per-session table of k/K and sqrt(k/K), with
   K the actor's currently known direct contacts and k in 0..K. Use the SAME f64
   division/sqrt, not reciprocal multiplication, float quantization or a model
   parameter change. Rebuild for each new local session/contact set; unusual
   inputs fall back to the existing expression. No global contact information.
3. Gate every integer k/K, missing contacts, tiny observations, target-budget
   invalidation, refill, tie and native trace before paired graph-8 timings.
   Proceed to inclusive multi-cycle/report/checkpoint gates only if a useful
   repeatable target AND mature benefit exceeds variation.

Last verified COMPLETE target cycle remains 35.80-36.92 s from the prior actor
graph gate, not a new timing here. 10 s and long multi-seed macro qualification
remain unmet. Rust DLL and normal CUDA sources/defaults remain protected.
All jobs this round are scoped and have ended; overnight automation stays paused.

### 2026-10-05: Exact Acceptance Table Tested, Not Promoted

The planned read-only audit confirms actual use: the three 512-actor prefixes
compute 123314 / 161202 / 387968 acceptance fractions and 123023 / 107441 /
332163 local-liquidity square roots. Reserve square-root calls are zero here.
All instrumented states/counters/scalars/history match Rust. Observer overhead
is NOT used as a speed measurement. Full configurations and count histograms
are in `basket_gpu_breadth_query_audit_20261005.json`.

An isolated O(F) session table now computes every integer k/K and sqrt(k/K)
with the original f64 division/sqrt. K comes from the current local IDs, not
the population. Existing barriers publish the table; it is rebuilt for each
session and skipped for consumption/disabled parameters. Inconsistent counts
fall back to the original expression. No quantity arithmetic, target/budget
invalidation, score order, friend/good pruning or heuristic changes.

All 33153 valid integer count pairs through K=256 and six fallback queries
pass bitwise fraction/root checks. The focused 32-case gate includes native
two-session traces, missing contacts, tiny histories, repeated actors and
three small complete periods. Full regression and closing manifest are recorded
separately in BASKET_ACCELERATION_EXPERIMENTS.md.

Five alternating prefix pairs give control/table medians 1.101733/1.081878 s
(3k/100/100, 4/5 wins), 1.303446/1.288373 s (10k/100/30, 5/5), and
3.843541/3.823137 s (early natural 10k/100/100, 5/5). These are small gains,
not an inclusive-cycle claim. Three complete periods per control/candidate
then remain exact against Rust, including reports/history and independent final
checkpoints. Target median improves only 0.356% (35.859793/35.732299 s);
mature 3k median is WORSE by 1.691% (6.745977/6.860082 s), with mixed periods.
These whole-period samples are ONE restart pair, not independent repeats.
Do not infer a general regression from checkpoint-inclusive noise, but do not
promote on the better prefix either. This candidate remains a documented
computational experiment ONLY. Protected Rust, normal CUDA and default actor
graph are unchanged. The 10-second target and mature long target gate remain
unmet; the new early target control is 35.85-37.17 seconds inclusive.

Next bounded direction: audit the exponent ranges of the ACTUALLY summed
nonnegative f32 sold/TCE observations in normal row work. If all terms span
at most 53-24-ceil(log2(F)) exponents, every partial sum is exactly representable
in f64, allowing an exact parallel tree instead of serial ascending additions.
Require a mathematical guard, property tests at its boundaries/subnormals and
the original ascending fallback for negative/nonfinite/wide-range terms.
Count enabled cases BEFORE implementing/timing the reduction. Preserve integer
known/accepting counts, positive subnormal acceptance, IDs and all original
terms. Do not restore the rejected prefix caches or two-lane price trials.
This guarded observation reduction is NOT yet implemented or measured.

### 2026-10-05: Guarded Parallel Observation Sums Pass The Inclusive Gate

The planned read-only audit and mathematical guard are now implemented. All
actually summed observations in the early natural 10k/100/100 and mature
3k/100/100 prefixes satisfy the exact tree-sum range. In mature 10k/100/30,
only 15.5% of surplus volume sums do; TCE sums remain eligible in every panel.
The original ascending fallback is therefore essential, not a rare-input luxury.
Observer timing is NOT performance evidence. Counts/configurations/histograms
are in `basket_gpu_observation_sum_query_audit_20261005.json`.

`basket_gpu_observation_sum_probe.py` tests three independent modes: guarded
exact tree sums; removing consumption observation warming that its need function
never reads; and their combination. For exactly widened nonnegative f32 terms,
span <=53-24-ceil(log2(F)) guarantees that EVERY partial sum is representable
in f64. Invalid or wider terms keep the original ascending additions, separately
for volume and TCE. IDs/positive subnormal acceptance and integer counts remain
unchanged. No delta cache, quote/quantity approximation, extra social information,
choice pruning, trade/actor reorder or permanent eligibility flag is introduced.

Five independent alternating 512-actor pairs per panel pass the independent
optimized Rust oracle. Guarded-only time reductions are 19.95% / 3.24% / 11.88%
for mature 3k/100/100, mature 10k/100/30, early natural 10k/100/100; skipping
unused consumption work alone gives 1.37% / 0.97% / 2.30%. The combination
gives 20.48% / 3.68% / 12.49%, winning all five pairs in every panel. These
are prefix measurements, not period or thousands-cycle forecasts.

The combined candidate then passes THREE COMPLETE periods per variant in
all three panels, including normal reports/history/snapshots and independent
final Rust/GPU checkpoints. Inclusive control/candidate median seconds:

| Panel | Control | Combined | Time Reduction |
| --- | ---: | ---: | ---: |
| early natural 10k/100/100 c14-c16 | 35.983400 | 31.595734 | 12.19% |
| mature 3k/100/100 c501-c503 | 6.730106 | 5.585805 | 17.00% |
| mature 10k/100/30 c2001-c2003 | 19.283235 | 18.632598 | 3.37% |

All nine matched periods improve; this is ONE independent restart pair per
panel, not three repeated restarts. The early target takes 31.43-32.70 s,
not 10 s. Mature 10k/100/30 Rust still wins at about 16-18 s; do not advertise
a universal GPU advantage. The target activates all configured 100 slots,
but its contact network is still developing. No mature long 10k/100/100 or
multi-seed macro qualification follows from this bounded exactness gate.

Retain the combined implementation as the next isolated GPU optimization
reference, with the closing regression/manifest recorded below in
BASKET_ACCELERATION_EXPERIMENTS.md. Protected Rust, normal CUDA and default
actor graph remain unchanged; no production CLI dispatch or long economy is
started. Do not stack the previously rejected acceptance/quote/budget caches.

Next: profile THIS combined kernel and its synchronization intervals, then
consider fusing observation widening with the guarded reduction. The temporary
shared observation write/read and its extra barrier may be removable when
each lane reads its own f32 terms directly. The wide-range fallback must reread
the SAME terms in ascending order with the original subnormal widening; first
prove traces/refill/failure/period parity, then measure independent paired gains.
This fusion is NOT yet implemented or benchmarked. Keep the 10-second full
target and long mature target as unmet goals, rather than scaling a prefix.

Closing regression: **413 pass**, 239.423 s, zero failures/errors/skips.
This includes the earlier 81 cases. Bitwise sum properties cover 10752 rows,
including a forced pre-Ampere integer-shuffle implementation, non-power-of-two
F, guard boundaries, subnormals, negative/nonfinite fallbacks and unknown IDs.
The only warning is a denied existing pytest cache write, not a test failure.
Six changed Python files compile; protected hashes and whitespace checks pass.
The refreshed combined profile preserves all Rust states/counters/scalars:
row search/grid wait 1.234 s, quantity planning 0.806 s and accounting 0.435 s
in an instrumented 3.459 s prefix. Counts are identical to control; overlapping
block totals are NOT additive. This diagnosis supports the fusion candidate,
not a new whole-period speed claim. Manifest:
`experiment_results/basket_gpu_observation_sum_summary_20261005.json`.
All scoped jobs ended; no background helper or overnight continuation started.

### 2026-10-05: Observation Fusion And Common-Update Gating Rejected

The planned staging/sum fusion is complete as an isolated computational probe.
Each lane reads the same strided raw f32 observations directly; the original
exact-range guard, manual sold-subnormal widening and separate ascending
fallbacks remain. One shared staging write/read and ONE barrier are removed.
No choice, actor/trade order, invalidation, contact or economic rule changes.

The initial property gate exposed an EXISTING control conversion detail: the
bare GPU f32-to-f64 TCE cast flushes some f32 subnormals even with ftz=false.
The failing staged control preceded execution of the candidate. The test now
compares against that same retained device cast, with normal values preserved
and subnormals constrained to their original value or signed zero. Sold-count
manual widening remains exact and preserves positive acceptance. No arithmetic
fix was silently stacked into this performance experiment. These TCE terms
are below 1e-38, far below the model's EPS=1e-6 decision scale; record this
separately from an economic or model-drift claim. The original failed JUnit
artifact is retained. The corrected 70-case focused gate passes.

Five alternating independent 512-actor pairs per panel preserve all Rust
arrays/counters/scalars/cycle/history. Control is the RETAINED combined sum
owner, not the older normal graph. Fusion median time reductions are only
0.327% (mature 3k/100/100, 3/5 wins), -7.827% (mature 10k/100/30, 0/5),
and 0.795% (early 10k/100/100, 5/5). Reject fusion: target improvement is
small and the mature control regresses. No large inclusive-period or long
economy is justified by this prefix result.

The next independent trial gates only common-list maintenance, not candidate
eligibility: invalidate_after_trade changes the two traded own-offer bits and
the selected peer's two acceptance bits. If ALL four mask bits stay identical,
every membership product own[g] && accept[f*G+g] stays identical. Supply,
target/cache invalidation, failed-pair flags and frontier/dependency updates
still execute normally. Every changed bit, including replenishment, immediately
enables the original updater; there is no permanent exhausted-offer flag.

The first implementation failed a G100/F100/missing-contact test because a
leader read old mask bits concurrently with their writers. It was corrected
before timing: each unique mask-owning lane compares its old bits before
writing, atomicOr publishes changes to a shared flag, and the EXISTING
accounting/invalidation barriers protect reset and publication. No new barrier
or Local ABI field is needed. The 37-case corrected gate passes, including
512 threshold/role/refill predicate cases and native attempt traces. The old
failed gate and racy observer are preserved as invalid diagnostic artifacts,
NOT as correctness, branch-frequency or performance evidence.

The corrected read-only audit ALWAYS executes the original updater and matches
Rust in three prefixes. Unchanged mask counts are 10553/37088 (28.454%),
19210/59528 (32.271%) and 27984/195135 (14.341%) in mature 3k, mature 10k/30,
early 10k/100 respectively. The 39.198% middle-panel value in the first racy
audit is superseded; observer timing is never speed evidence.

Five alternating corrected gate/control pairs remain exact, but median time
reductions are -0.039% / 0.572% / -0.671% (2/5, 5/5, 0/5 wins). Reject the
gate as well. Preserve both rejected modules only as explicit negative-control
diagnostics, not production/realism modes or a candidate stack. See the new
closing manifest in BASKET_ACCELERATION_EXPERIMENTS.md. Protected Rust,
normal CUDA/default graph and the retained combined owner remain unchanged.
The last verified WHOLE early target is still 31.43-32.70 s, not a new timing
or mature thousands-cycle forecast. The 10-second target remains unmet.

Next bounded direction: split the combined kernel's winning-transaction timing
into target access, ratio, live capacity checks, trace/rejection publication and
ACCEPTED price/gain preparation, including invocation/acceptance counts. This
is a read-only diagnosis, not another heuristic or speed claim. The current
0.806 s quantity and 0.435 s accounting intervals are significant but include
waiting/instrumentation. Inspect compiled register/local-memory footprints
before attributing the failed fusion or gate to occupancy. Do not simply retry
the rejected pre-quantity two-lane ratio, speculative all-row prices, quote
caches or smaller-grid default. Any later latency-hiding of independent
ACCEPTED commit terms must start only after the same winner/live quantity is
fixed, preserve exact operations and publish before the existing binding
accounting boundary. Test then pair against combined; retain only a useful
inclusive target AND mature benefit. No performance estimate follows yet.

Closing regression: **516 pass**, 289.032 s, zero failures/errors/skips and
no cache warning. This INCLUDES the 70/37 focused gates; do not sum duplicates.
Nine changed Python files compile to writable tmp; default py_compile first
met a preexisting __pycache__ permission denial, which was not bypassed by
editing that directory. Protected hashes and whitespace checks pass.
Compiled footprints show zero static local-memory bytes in all four owners.
G100/F100 combined/fusion/gate each use 70 registers; G100/F30 use 78/68/78.
Fusion reduces static shared memory 8712->4616 bytes, gate adds four bytes,
but all three have the same measured 228-block cooperative limit at the actual
256-thread launch, versus 76 blocks used. These are NOT occupancy/spill evidence
for the measured regressions. Footprints/provenance are in
`experiment_results/basket_gpu_fusion_common_gate_summary_20261005.json`.
All scoped jobs finished; no helper, production dispatch, installation, Git push,
long economy or resumed overnight automation.

### 2026-10-05: Winning-Transaction Diagnosis And Accepted-Only Arithmetic

The planned transaction split now exists as a READ-ONLY profiler. Seven nested
leader timers distinguish target access, ratio/quote reads, live capacity
checks, trace/rejection publication, accepted flow terms, accepted gain/price
terms and commit publication. Sixteen counters check target misses, acceptance,
rejection reasons, cap roles and terminal conditions. Removing the explicitly
marked diagnostic fragments reconstructs the ORIGINAL source byte for byte;
no operation, branch, barrier or economic write is changed. The profile arena
follows allocated trace capacity, not a later smaller max_attempts setting.

All three 512-actor profiles preserve optimized Rust state/counters/scalars/
cycle/history. Target cache misses are ZERO in every panel: another target
cache is not a supported optimization. Live capacity work is the largest of
the new arithmetic intervals; flow and gain/price preparation is frequent:

| Panel | Proposals / Accepted | Live Caps | Accepted Flow | Gain / Prices |
| --- | --- | ---: | ---: | ---: |
| mature 3k/100/100 c500 | 41843 / 37088 | 0.065540 s | 0.017782 s | 0.031563 s |
| mature 10k/100/30 c2000 | 75173 / 59528 | 0.108083 s | 0.027571 s | 0.049616 s |
| early natural 10k/100/100 c13 | 199428 / 195135 | 0.313355 s | 0.091246 s | 0.160860 s |

These are INSTRUMENTED leader wall times including stalls/timer overhead, not
hardware-exclusive costs, additive critical-path components or speed bounds.
Correction from the [realism audit](PROJECT_ASSESSMENT_AND_ROADMAP.md#realismi-ja-rinnakkaisuus):
the old counter missed the exit immediately after the final allowed proposal.
The corrected detail probe sees one capped session at 3k c500 and zero in
the other two prefixes. The session itself has not changed. The early
target has 4883 retailer / 194545 consumer cap visits; its contact network is
still developing despite all 100 configured slots being active. Artifacts:
`basket_gpu_transaction_detail_{mature3k,mature10k30,target}_20261005.json`.

The resulting isolated candidate prepares independent flow and gain/price
fields in FOUR lanes only AFTER the original winner, live rounded quantity,
rejection/trace publication and acceptance are fixed. Original f64 divides,
f32 intrinsics and f64 square roots remain unchanged. One warp barrier
publishes the leader's inputs; the EXISTING block barrier publishes fields
before binding accounting. No new grid/block barrier, speculative nonwinning
prices, stale cache, actor/trade reorder, choice/contact pruning or extra
information. This is not the previously rejected pre-quantity ratio trial.

Arithmetic properties compare all seven non-NaN fields as uint64 bits and
gain flags across 6144 cases, including EPS, root=1 and adjacent f32 values,
tiny/max prices and broad exponents. Small native/normal attempt traces,
refill, failure, warp, complete-period/history and checkpoint continuation
gates pass. The initial failure was a TEST fixture expecting both-party gain
when only one party profited; reference and candidate arithmetic already
matched. Correct the input, retain the failed artifact, never label it a
model bug or drop the assertion. The corrected 26-case gate passes.

Five alternating independent 512-actor pairs per panel remain exact against
Rust. Median time reductions versus retained combined are 0.689% / 0.723% /
0.750%, with 3/5, 5/5, 5/5 wins (mature 3k, mature 10k/30, early target).
These are small PREFIX gains only. The inclusive whole-period gate and final
retention decision are recorded next; no production reference/default dispatch
change or new full-target speed qualification follows from these prefixes.

The inclusive gate is now complete: THREE periods per variant/panel, normal
reports/snapshots/history and independent final Rust/GPU checkpoints all match.
One restart pair per panel, NOT three independent restarts. Median seconds:

| Panel | Combined | Accepted Arithmetic | Median Time Reduction |
| --- | ---: | ---: | ---: |
| early natural 10k/100/100 c14-c16 | 31.806246 | 31.896761 | -0.285% |
| mature 3k/100/100 c501-c503 | 5.933358 | 5.925290 | 0.136% |
| mature 10k/100/30 c2001-c2003 | 19.092095 | 18.877966 | 1.122% |

REJECT promotion: the target's total three-period time improves only 0.097%,
its median worsens slightly, and the per-period wins are mixed. This does NOT
prove a true regression, but does not demonstrate a useful gain over variation.
Keep the isolated module as a negative-control diagnostic, not another economic
path or a candidate stack. CombinedObservationSumPopulation stays the retained
GPU optimization reference; protected Rust/default CUDA remain unchanged.
The new early whole-target control takes 31.70-33.53 s, not 10 s and not a
mature thousands-cycle forecast. Rust oracle timings are recorded raw; current
CPU timings differ substantially from the previous round in the mature 10k/30
panel. Do not replace earlier controlled results with a universal GPU/CPU ratio
or attribute this difference to a cause not audited here. Artifact:
`experiment_results/basket_gpu_accepted_commit_whole_cycles_20261005.json`.

Next bounded candidate: overlap read-only LIVE BOUND operands of the SAME
selected dyad with the leader's original ratio calculation. Own offer surplus,
peer need surplus and role-dependent receiving capacity are independent until
binding accounting; preserve the original f32 effective-need/subtraction
instructions and exact f64 expressions. Only compute for valid selected IDs,
publish before the ORIGINAL quantity/reason branch sequence, and keep that
sequence (including EPS/min-trade thresholds, fmin order and final f32 rounding)
unchanged. No cache survives a trade, no other dyad is prefetched, and no
purchase/price/gain speculation is stacked. This is NOT splitting ratio itself
across lanes or reintroducing the rejected all-row price trial. Extra warp
publication cost may cancel all benefit: prove every trace/reason/refill/failure
case, then alternate independent target/mature pairs before any inclusive gate.
If it fails, stop micro-arithmetic trials and audit compiled instruction and
grid-wait costs rather than guessing another cache or restoring old geometries.
This next candidate is NOT implemented, measured or estimated to meet 10 s.

Closing targeted regression: **568 pass**, 424.398 s, zero failures/errors/
skips/warnings. This INCLUDES the earlier 25/26 focused gates, not 619 unique
tests. Six new diagnostic attempt-trace cases cover both normal/combined
owners, G3/F4, G24/F8, G100/F100, threads64/128/256 and chunk1/3/128; all ten
normal trace fields match, with the unchanged native diagnostic tolerance.
Eight changed Python files compile to writable tmp, whitespace checks pass,
and protected DLL/normal CUDA/default graph/retained combined hashes remain
unchanged. Closing provenance and scope:
`experiment_results/basket_gpu_transaction_commit_summary_20261005.json`.
All six final GPU/Rust checkpoint pairs also pass a separate disk readback of
serialized config/arrays/scalars/cycle/history; ephemeral counters were checked
before serialization, not asserted to persist. The first CPU-only readback
warned about an unset CUDA_PATH via an unused CuPy import; the correctly
configured rerun also passes all six pairs without warnings. Both artifacts
are retained; neither readback is performance evidence.
All scoped jobs ended; no Python worker remains in the process snapshot.
No helper, long economy, installation, power-plan change, production dispatch,
Git push or resumed overnight automation.

### 2026-10-05: Live Bounds Rejected; Synchronization And Codegen Audited

The selected-dyad live-bound candidate is now implemented and tested, rather
than pending. Only three independent bound operands are prepared in lanes1..3;
lane0 retains the original ratio, ordered quantity/reason/fmin/rounding chain,
accepted arithmetic and binding commit. No speculative nonwinning rows or
across-trade cache. Two warp publications, no added block/grid synchronization.
The 26-case initial gate passes, including 6144 arithmetic inputs, every attempt
trace, refill, failures, small complete cycles and checkpoint continuation.

Five alternating independent 512-actor restart pairs in each panel match Rust:

| Panel | Combined / Live Bounds Median Seconds | Time Reduction | Wins |
| --- | --- | ---: | --- |
| mature 3k/100/100 c500 | 0.882379 / 0.887415 | -0.571% | 1/5 |
| mature 10k/100/30 c2000 | 1.250254 / 1.267912 | -1.412% | 1/5 |
| early natural 10k/100/100 c13 | 3.363832 / 3.400923 | -1.103% | 0/5 |

REJECT promotion; no large inclusive gate is justified by these losses. Keep
the module as a diagnostic negative control, not another economic path. All
30 trials preserve arrays/counters/scalars/cycle/history; these are prefixes,
not normal reports/checkpoint timing, mature target or macro acceptance.
Combined and protected native/default CUDA remain the references.

Two READ-ONLY audits follow, without attempting another micro-optimization:

1. Block-leader timers bracket ONLY the two existing loop grid barriers.
   Marked fragments strip back to the original instrumented source exactly;
   no original arithmetic, write or barrier changes. The 26-case gate includes
   every normal/native attempted trade, small complete periods, missing contacts,
   subnormal observations, refill and smaller limits with fixed trace capacity.
   Three 512-actor panels match Rust. The target has 200452 iterations and
   4225375 dirty-row scans: mean 21.079 of 100 rows per iteration. Mature 3k
   averages 48.285, mature 10k/30 22.169. Counts describe computational dirty
   rows, not agents excluded from economic alternatives.
2. Capture actual NVRTC options and PTX during fresh RawKernel compilations;
   delegate unchanged, restore callbacks and run NO economic kernel. Four
   combined/trial G100/F100/F30 sources match the benchmark source hashes.
   Each module still contains 37 explicit f64 divides and 8 f64 square roots;
   the trial adds two warp barriers and branches, not fewer divides. PTX is
   virtual code with helpers, NOT final SASS, dynamic frequencies or stall time.
   Nsight Compute/cuobjdump/nvdisasm were not found on PATH or the inspected
   default toolkit paths; that is not an exhaustive machine inventory.

Target block0 search-barrier wall time is 1.006891 s within its 1.243474 s
row-search/wait interval. Commit-barrier wall time is 0.133042 s; other blocks
accumulate up to 1.808182 s waiting there while block0 plans/commits. These
OVERLAPPING instrumented intervals include barrier instructions, waiting,
preemption and timer overhead. They are NOT removable exclusive fractions or
Amdahl inputs. The extra instrumentation raises registers; never compare its
3.486201 s prefix with the uninstrumented trials as speed evidence.

Compiler audit also catches an important qualification: installed CuPy14.0.1
appends `-ftz=true` AFTER requested `--ftz=false`; the actual PTX contains FTZ
f32 operations/conversions. Requested flags alone therefore do not prove
subnormal preservation. Existing bit-preserving observation_count gates still
pass; no compiler/default/source flag is changed here. Before ANY numeric fast
path or denormal correction, inventory sensitive positivity/count uses versus
EPS-clamped arithmetic, compare actual emitted code and native boundary outputs,
and treat a correction as a separate numerical change with full gates. This
finding does not explain the live-bound timing loss or prove a macro anomaly.

Artifacts, exact scope and failed initial compile-observer recovery are in
BASKET_ACCELERATION_EXPERIMENTS.md. The protected whole early target remains
the PREVIOUS inclusive 31.70-33.53 s measurement; no new whole-cycle speed is
claimed from these prefixes or static code.

#### Next Architecture, Rather Than More Lane/Cache Guesses

The next priority is a dependency-selective readiness DESIGN and litmus, not
another atomic row queue or commit-epoch swap. Both of those were already exact
but unhelpful (see the 04:42/04:55 results). The distinction must be explicit:
retain fixed row ownership and unchanged valid minima, publish versioned
completion for dirty rows, and let the controller require ALL changed results
before selecting the identical canonical integer winner. Inactive workers need
not join every all-grid arrival, but no logically relevant alternative may be
omitted. Unchanged row minima are reusable only with a proven complete read/write
dependency set, including budget/target/eligibility and observation invalidation.

Required sequence before building a full replacement:

1. Read-only per-iteration dirty-worker/completion histogram; establish how much
   sparse readiness remains in mature states, not just early mean dirty rows.
   Audit final SASS/dynamic stalls when suitable tooling is available; PTX
   counts and globaltimer intervals cannot establish that cost by themselves.
2. Specify publication/ownership invariants, monotone session epochs, canonical
   tie rules, reset/continuation, stop/failure, resident-grid capacity and exit
   acknowledgement. Prototype a bounded writer/reader litmus with no economics.
   Use device-scope release/acquire, not unproven volatile flags or unsafe
   spinlocks in a potentially nonresident ordinary grid. Every dirty result
   must be published before its winner is consumed; binding accounting remains
   serial and visible before the next live query.
3. Isolated single-session traces against combined AND Rust, including tiny
   threshold/tie/refill/failure states. Then five alternating prefix pairs on
   all three panels. Only a gain larger than variation earns an inclusive
   three-period/checkpoint gate and eventual multi-seed macro qualification.
4. If selective readiness also loses, examine certified score bounds or truly
   independent WARPS for read-only preparation, based on dynamic bottlenecks.
   Branching lanes within one warp do not supply independent CPU-like cores.
   Additional block publication may still cost more than it saves; no 4x claim.

These are scheduling/computation designs within ONE actor, not economic waves,
simultaneous subsistence satisfaction, top-k pruning or restored clearing.
CUDA synchronization carries both completion and memory visibility guarantees;
removing a barrier requires replacing BOTH, not merely deleting its call.
[NVIDIA Cooperative Groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html).
Separate warps can execute different instruction paths, whereas divergent
lanes issue masked branch paths. This is a plausible contributor, not a measured
cause of the rejected trial.
[NVIDIA Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html).

#### Theoretical Headroom And Larger Hardware

For an illustrative 32 s baseline, 10 s needs 68.75% less total time. If a
fraction p can be sped up by k, T_new/T_old=(1-p)+p/k. A 2x speedup of even ALL
work is insufficient; a 4x optimization must cover at least 91.67% of time;
an infinitely fast component must cover at least 68.75%. These are algebraic
conditions, NOT estimates of our actual p or a proof that 10 s is impossible.
Optimize the serial work itself as well as parallel work; current overlapping
timers do not measure the exclusive serial fraction.
[NVIDIA Amdahl discussion](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#strong-scaling-and-amdahls-law).

The previous inclusive target c14-c16 actually attempted 1,731,731 / 1,732,485 /
1,726,665 trades, accepting 1,711,092 / 1,711,506 / 1,706,595. Total cycle time
normalized by proposals is 18.37 / 18.29 / 19.42 us; a 10 s cycle with those
SAME counts allows only about 5.77-5.79 us per proposal, including ALL other
phases/reporting. These are whole-time workload ratios, not a measured isolated
transaction latency. There is no license to reduce attempts/change heuristics
to satisfy the budget. They further explain why the next candidate needs a
broader critical-path redesign than moving three arithmetic expressions.

At a CONSTANT 10 s/cycle, 2000 periods take 5.56 h and 3000 take 8.33 h; 32 s
would mean 17.78/26.67 h. Four hours for 2000/3000 needs 7.2/4.8 s respectively.
These are conditional planning arithmetic, not mature-throughput forecasts.
Full choices scale roughly with N*F*G^2 before predicates/cache reuse; GPU
parallelism can reduce elapsed cost but does not make extra goods/friends free.
None of the branching, live quantities, private budgets and exact dyadic order
has been reduced here to a tensor-core matrix multiplication.

An optional second research track is ERROR-BOUNDED arithmetic with exact fallback
at threshold/tie crossings, keeping it separate from the strict reference.
Sub-TCE/10 errors are an economic criterion, not an automatic decision-error
bound; repeated path dependence still requires matched multi-seed phenomena
tests. Static counts of f64 divides alone do not justify this implementation.
Ordered optimistic actor speculation is only a later read/write-conflict audit:
publish in original actor order, replay a whole invalid speculative turn before
ANY write is visible, and never release a partial subsistence barrier. Reading
100 friends can cause many invalidations; mere dyad stock locks are insufficient.

The measured resident target state is about 1.36 GB, so 96 GB VRAM alone does not
solve this configuration's serial path. Benchmark the actual RTX6000 machine
with the SAME checkpoints/options/correctness gates before estimating a factor.
Block clusters/DSM need compute capability >=9.0, unavailable on this local
sm89 device; future support and occupancy must be queried, not inferred from
VRAM. Clusters are an optional within-actor architectural trial, not a promise
of faster scalar division or permission to change agent order.
[NVIDIA Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html).
Different seeds on multiple machines can accelerate an experiment ensemble,
not a single trajectory. Keep one retained exact/Rust and one qualified realism
path; negative computational controls must not become permanent model variants.

Closing gate: **624 targeted tests pass**, 367.229 s, zero failures/errors/skips/
warnings. This INCLUDES the focused 26/26/4 gates, not additional unique tests.
Afterwards only the old bare-TCE-cast explanatory comment and a stronger
marked-program failure-restoration assertion changed; all four compiler-audit
tests reran successfully. Eleven changed Python files compile to writable tmp.
Protected hashes/whitespace checks pass; no Python worker or helper remains.
Closing scope/provenance: `experiment_results/basket_gpu_live_bounds_grid_wait_summary_20261005.json`.
No installation, long economy, power-plan/default/DLL change, push or resumed
overnight automation. No further computational candidate was promoted.

### 2026-10-05 Justified Omission Before Approximation

Latest authorization allows a nearly-reference result with justified skipped
work. Four EXACT controls were tested first: inclusive frontier certificates,
fulfilled consumer NEED rows with separate/fused numeric guards, and initially
unavailable consumer offer columns. These are invariant-based omissions, NOT
economic heuristics/top-k or reduced configured G/F. Every potentially viable
choice is retained; surplus replenishment remains unrestricted. Reference and
fallbacks are unchanged. Detailed proof, counters and paired timings are in
`BASKET_ACCELERATION_EXPERIMENTS.md` under Certified Computational Omission.

120 timed 512-actor prefixes match Rust exactly in exported state and counters.
Row certificates omit 22-32% of original unsorted enumeration slots. Consumer
screening omits 95.97-96.71% of dense consumer key positions, not of all cycle
operations. Neither gives a repeatable general gain: target best apparent
change is only 0.026%, 1/5 winning pairs. **Do not promote any of these four.**
Their omission proofs are useful design knowledge, not a 10-second result.
No full-size economy continuation for negative timing controls.

#### Next Experiment Order

1. Audit repeated LIVE target/observation/eligibility calculations on the
   retained combined path. Count actual recomputations, input changes, and
   whether the target/quantity cap is binding. Reuse prior budget audit: zero
   actual queries means a new approximate budget sum cannot help these panels.
   Keep counters separate from timing; barrier intervals still overlap.
2. Design an actor-scoped target/quantity INTERVAL certificate. A cached read
   set must cover stock, sales/production/purchase/inflow, observed sold counts,
   accepting breadth/TCE, budget and target validity. Only defer exact refresh
   if a cheap conservative bound proves positive demand, unchanged canonical
   winner and unchanged rounded binding amount. When the interval crosses a
   gate/cap/tie or cannot bound an input, recompute normally. Do not confuse
   an unchanged frozen quote with unchanged live demand or turnover.
3. If exact certificates cost more than they omit, try a SEPARATE bounded
   approximation, based on accumulated local input/valuation changes relative
   to local transaction friction, with reset/maximum-age and exact fallback.
   State the bound, units and normalization before implementation. TCE/10 is
   not a raw-quantity cutoff: that would systematically exclude rare goods.
   Refresh both upward and downward changes; no fixed stale list, global
   market knowledge, agent synchronization or priority for chosen goods.
4. Gate first differing native attempt, near-tie/cap/rounding/refill/NaN cases,
   then alternating pairs on the same three panels. Only a gain exceeding
   variability earns whole periods including reports/checkpoints. Approximate
   acceptance must additionally compare matched multi-seed growth/crises,
   living-standard distribution, inequality, specialization, inventory,
   friction/spoilage and monetary roles. Phase/individual path changes may be
   allowed; persistent directional deterioration must not be called robustness.

An interval certificate or bounded refresh route is currently a DESIGN, not an
implemented speedup or validated approximation. The old wave/session-clearing,
rank-bin, pair-minimum and no-query budget-cache failures are not revived.
Continue targeting work on the binding critical path, not merely the largest
enumeration count. Preserve original serial actors and immediate dyadic writes.

Further guardrails from the existing transaction profile: the SELECTED leader
maximum_need call had zero cache misses on the natural target panel. Caching
that call again is not a useful omitted-work hypothesis. The last-key frozen
ratio/price cache and two-lane ratio trials also already exist as negative
controls. Inspect DIRTY-row refreshes separately from selected-leader hits.

One concrete scheduling candidate, before a lossy model change, is a single
resident CTA with per-warp guarded EXACT observation reductions and dirty-row
workers. This would avoid participation by idle grid blocks, not omit viable
choices. It is NOT the previously rejected wide-warp path, whose observations
were only widened in parallel and then summed serially. Every guarded term
and partial sum must fit the same f64 exact representability proof; preserve
ordered fallback for wide/negative/nonfinite values and subnormal event counts.
Validate actual registers/spills, <=32 warp reduction slots, publication and
partial dimensions. Single-CTA performance is unknown and may lose again;
first gate tiny native traces, then the same alternating prefixes. Do not
implement a large controller before this bounded computation/resource gate.

Closing verification: 729 targeted tests pass, 466.225 s JUnit, no failures/
errors/skips/warnings. A mismatched diagnostic attempt cap was corrected in
the TEST oracle, not by changing model arithmetic. Subsequent overflow-proof
inputs pass all 18 rechecked existing cases; final hardened omission counters
again match Rust. Scope/provenance and initial failed gate are preserved in
`experiment_results/basket_gpu_certified_omission_summary_20261005.json`.
None of the four candidates is promoted; protected reference hashes remain
unchanged. The 10-second whole-cycle goal is still unmet.

### 2026-10-05 Live Dependencies And Exact Delta Candidate

Executed the live-refresh audit before approximating demand. On the natural
10k/100/100 512-actor panel, 288,549 of 336,768 surplus recomputations CHANGE
their result; no repeated complete read set is unchanged. Every repeated
observation sum also changes. Target positivity flips both ways thousands of
times. A low final-quantity-cap rate (8,128/172,499 plans) does not certify an
unchanged viable row/canonical winner. Mature panels have higher binding rates.
Do not proceed with frozen demand, unconditioned age-based refresh or another
selected-leader cache. Zero selected misses is panel-specific, not universal.

Instead implemented an exact single-contact observation delta certificate with
full fallback. Its old/new exponent-range proof preserves the original f64
ordered sum, not only a TCE tolerance. Only local observed events are used;
every live target is still invalidated/recomputed on the original schedule.
Full alternatives, actor order and immediate dyadic writes stay unchanged.
Proof, negative-test repairs, audit scope and artifacts are in the experiment
document's Live Refresh Audit And Guarded Single-Contact Delta section.

Five alternating prefix pairs/panel match Rust (30 trials). Repeatable benefit
is 3.91% on mature 3k/100/100 and 3.83% on early 10k/100/100, 5/5 winning pairs;
the mature 10k/100/30 0.49% change is not a useful robust speed claim. Therefore
this candidate qualifies for a short inclusive full-period/checkpoint gate,
not default replacement, mature-target/multiseed acceptance or the 10 s goal.

Next priority after that gate is the retained critical-path scheduling design:
single resident CTA with independent per-warp exact reductions and dirty rows,
or dependency-selective fixed-row completion with proven publication. The new
delta candidate removes many observation scans yet only saves about 4% prefix
time: increasingly aggressive observational omission alone cannot justify a
3x speed forecast. Do not revive the rejected eager breadth table, last-key
ratio cache, row queue, or accepted-warp arithmetic without a NEW cost/read-set
argument. If attempting bounded arithmetic/refresh instead, state economic
units, error/age limits, both-direction refresh and exact gate fallback first;
multi-seed macro qualification remains mandatory. Full gate outcome follows.

Inclusive gate passes all six trial periods and their controls against Rust,
including normal reports/history and final checkpoint I/O. Early target
10k/100/100 c14-c16 averages 31.843884 -> 30.477586 s (4.291% time reduction).
Mature 3k c501-c503 averages 5.621891 -> 5.286390 s (5.968%). This is ONE
three-period pair/panel, not repeated full-size statistical or long-run macro
acceptance. Every saved checkpoint reloads identically; 128-actor fresh resume
prefixes also match. Retain the delta candidate as an exact computational
building block, WITHOUT changing protected/default dispatch. The 10 s goal is
still unmet and about 3x additional gain is required on the measured early state.

For the next single-CTA litmus, use independent warps, not divergent controller
lanes in one warp. A bounded 512-thread/16-worker design is a starting geometry,
not a promised optimum. All dirty rows must complete before the canonical
winner is consumed; inactive rows retain their valid minima. Per-warp guarded
sum/fallback must preserve the same raw f32/subnormal terms and ascending
fallback. Count/resource/partial-dimension/publication gates precede the full
controller; actual compiled block limit and spills must be checked. Keep the
new delta certificate optional in that first trial so scheduling and delta
effects can be separated. No actor waves, simultaneous baseline consumption,
out-of-order commits, top-k omission or polling a nonresident ordinary grid.

Closing gate: 782 targeted tests pass, JUnit 472.444 s, no failures/errors/skips/
warnings, including the 53 focused additions. Protected native/normal GPU hashes
remain unchanged; saved artifacts retain both initial failed TEST assumptions
and the final passing gates. Full scope/source provenance:
`experiment_results/basket_gpu_live_refresh_delta_summary_20261005.json`.
No background job/helper, installation, power-plan change, long economy,
default/DLL replacement, push or overnight automation is left running.

### 2026-10-05 Row Scheduling And Positivity Gate Results

Completed the independent-warp single-CTA litmus and exact trace/resource gates.
Timed 512-thread/one-CTA and 64-thread/64-CTA layouts independently against the
retained combined-sum actor graph (five alternating 512-actor pairs on each of
the same three panels). Every export matches Rust; all measured layouts lose.
On early 10k/100/100: single CTA 3.363050 -> 3.877661 s (+15.30%); small CTA
grid 3.360446 -> 3.995372 s (+18.89%). Mature panel losses are larger. Reject
these layouts; fewer barriers do not compensate automatically for lost parallel
row capacity. The 256-thread single-CTA layout is correctness-tested, not timed.
No experimental launch width changes ordinary validation/default dispatch.

Also tested EXACT row positivity, not stale reserve demand. A sufficient local
base-stock/legacy-or-aspiration bound avoids numerical maximum evaluation while
ranking a provably positive row. The selected dyad still evaluates the complete
original maximum and quantity, and every attempt trace remains unchanged. The
audit certifies 72.95% of early target surplus ROW QUERIES, but introduces many
cold selected-leader computations. This query fraction is not a full-computation
or wall-time saving. Replicated/warp guards, scalar observation memoization and
parallel selected-warp sums all match Rust but lose in matched timings. The
best refinement is still 10.55% slower on target (3.361396 -> 3.716050 s), about
11% slower on both mature panels. None is promoted or sent to a long economy.

Full proof, geometries, scope, reproducible flags and rejected variants are in
the Independent Warp Rows And Certified Positive Demand section of the
experiment document. Across six configurations all 156 timed exports match
Rust, with zero winning pairs. Protected Rust/normal GPU/default actor graph
and the useful observation-delta candidate remain unchanged. Latest qualified
INCLUSIVE target speed is still the previous 30.477586 s/period, not a new
prefix extrapolation; the 10-second whole-period goal remains unmet.

Next experiment must begin with a proof-read-set/reuse audit, not another broad
grid reshape. A memoized POSITIVITY PROOF BIT could avoid repeated guard work
without storing approximate/stale reserve targets. Track only own stock, sales,
production, current need, base limit and aspiration inputs. Reset at every new
session and invalidate both need/offer after successful trades, including refills.
Keep actual selected quantity exact and existing all-row readiness/canonical
winner publication. Cache no negative eligibility without its own proven upper
bound and observer dependencies. Validate finite thresholds, f32 neighbors,
subnormals, partial dimensions, missing contacts, refills, bounded attempts and
failure/resume first. Reject if exact audit finds too little reuse or matched
measurements do not beat the existing delta path. Delta stacking is a separate
later paired experiment, never an unmeasured speed claim.

Do not revive row-queue/commit-epoch/wave/clearing failures merely under a new
name. If exact certificates remain unprofitable, bounded numerical or refresh
approximations need explicit economic-unit/TCE error limits, both-direction
eligibility refresh and exact fallback BEFORE seed/phenomenon tests. No whole
model, memory-capacity or larger-machine speed claim follows from these prefixes.

Closing gate: 939 targeted tests pass, JUnit 651.060 s, zero failures/errors/
skips/warnings (157 new cases plus the prior 782). Eight changed Python files
compile, protected hashes and whitespace checks pass, no worker/helper remains.
Provenance: `experiment_results/basket_gpu_row_scheduling_summary_20261005.json`.
No new layout/positivity variant is promoted; the previously qualified exact
delta candidate remains the useful GPU building block. No large economy,
installation, push, power-plan/default/DLL change or overnight automation.

### 2026-10-05 Positive Proof Reuse: Correct But Not A Speed Upgrade

Completed the required read-set audit before implementing the cache. The audit
always evaluates the fresh proof and only SIMULATES reuse, never changing a
decision. Consecutive read-set identity covers own stock/sales/production,
effective need, limit, raw base/level/elastic inputs and the aspiration parameter.
On the three normal-reset 512-actor panels, 87.13% / 87.44% / 92.44% of positive
proof queries can reuse a session-local positive bit. No simulated reuse has
changed inputs or a false fresh proof. Need/offer invalidations cover every
successful commit, including refills; false-to-positive AND positive-to-false
transitions are observed. This is repeat-query reuse, not globally unique
snapshot counts or a whole-period saving estimate.

Implemented that sufficient positive bit in an ISOLATED probe. Clear every new
session, invalidate both trade goods, and publish with one row owner only AFTER
all warps consumed the predicate at existing row-reduction barriers. Never cache
negative eligibility, approximate numerical targets or an exhaustion veto. The
selected maximum, quantities, canonical order, accounting and attempt trace stay
exact. Extra scratch uses ALLOCATED trace capacity, not a lowered runtime budget.

Five alternating pairs/panel against the retained observation-delta path all
match Rust, but the cache loses every pair. Median target prefix is 3.234232 ->
3.717523 s (+14.94%); mature 3k +15.71%, mature 10k/30 +10.64%. A separate
five-pair isolation against the previous uncached positivity probe shows only
1.61% lower time in mature 3k and 0.034% / 0.018% in the larger panels, below
useful target-scale measurement separation. Across both comparisons all 60
timed exports match Rust. Reject promotion, delta stacking and a large economy.
The cache mostly removes cheap checks introduced by the positivity experiment,
not the serial commit/controller work; large reuse percentages are NOT evidence
of a large speed opportunity. Protected Rust/default GPU and the useful delta
candidate remain unchanged. Latest qualified inclusive target speed is still
30.477586 s/period; the 10-second whole-period goal is unmet.

Next: stop this positive-guard family. Audit the remaining selected quantity
headroom on the DELTA control before implementing an interval/refresh candidate.
Distinguish demand eligibility from the numerical quantity cap: a cap that is
usually nonbinding still cannot be ignored when it admits/removes a row or when
`maximum - quantity >= 1` affects invalidation. Measure margins to all these
thresholds, both transition directions and exact-fallback frequency, not just
mean cap use. An exact interval route must prove those predicates AND the
binding quantity unchanged. A bounded approximate alternative needs per-dyad
private-value/time units: propagate quantity uncertainty through both frozen
exchange ratios/TCE legs, then bound the combined value error below TCE/10.
Zero/negligible TCE, nonfinite inputs, threshold crossings and undecidable
intervals require exact fallback. This economic error bound is not proof of
macro equivalence or unaltered agent outcomes; multiseed growth/crisis/inequality
and near-reference qualification remain required AFTER a repeatable speed win.
No frozen negative rows, global observations, contact/product pruning, waves,
clearing, changed consumption barriers or asynchronous binding commits.

Details, counts, controls and source/resource provenance:
`experiment_results/basket_gpu_positive_proof_summary_20261005.json` and the
Positive Proof Read-Set Audit And Cache section of the experiment document.
Closing gate: 981 targeted tests pass, JUnit 662.718 s, zero failures/errors/
skips/warnings (42 new cases plus prior 939; earlier gates overlap). All six
changed Python files compile; protected/retained-delta hashes and whitespace
checks pass. No worker/helper remains, default/DLL change, install, power-plan
edit, push, overnight automation or large economic run was performed.

### 2026-10-06 Demand Headroom: Diagnostic, Not A Speed Upgrade

Completed the planned read-only demand/quantity audit on the RETAINED DELTA
source. Stripping marked instrumentation restores every executable token and
barrier; scratch uses allocated, not mutable, attempt capacity. Three normal-
reset 512-actor panels match independent Rust arrays, counters, market scalars
and history. All configured goods/contacts remain active. No approximation or
decision-order change was enabled. Source and counts:
`experiment_results/basket_gpu_demand_headroom_audit_20261006.json`.

Distinguish the three measured conditions:

| Surplus Measure | Mature 3k/100/100 | Mature 10k/100/30 | Early 10k/100/100 |
| --- | ---: | ---: | ---: |
| Actual numerical maximum computations | 123314 | 161202 | 387968 |
| Selected numerical cache misses | 0 | 0 | 0 |
| Selected quantity cap binding | 36.37% | 34.69% | 4.71% |
| Accepted quantity/eligibility/invalidation interval proof | 50.98% | 42.34% | 79.95% |
| Counterfactual cap omission outside diagnostic TCE/10 | 41.02% | 44.11% | 4.80% |

The last row is a CONTINUOUS transported-leg private-value/time diagnostic,
not a full-state numerical error bound or permission to approximate. It omits
f32 accounting roundoff and later eligibility, learning and path feedback.
Many qualifying cases have literally unchanged quantity. No negligible-TCE
cases occurred in these natural panels; they remain exact-fallback cases.
Consumption quantity caps bind in 47.80% / 34.04% / 40.19% of selected attempts;
their numerical maximum is a cheap existing NEED lookup, not the expensive
surplus reserve computation. Do not remove the consumption cap.

Cheap outward intervals cover every observed actual maximum, but classify only
82.0% / 50.0% / 60.6% of fresh surplus queries as certainly positive or zero;
the rest straddle eligibility. Positive-to-zero AND zero-to-positive changes
occur thousands of times. The postcommit `maximum - quantity >= 1` predicate
has zero active occurrences in these panels, NOT a universal irrelevance proof.
Dedicated device tests exercise both outcomes, f64 neighbors, ambiguous bounds
and branch suppression. Preserve that gate in any implementation.

Decision: reject wholesale cap removal and a new SELECTED-maximum cache. The
selected value is already cached, and maturity materially changes binding
frequency. A sufficient local interval is mathematically useful, but this
observer evaluates it AFTER the normal row computation. Its counts are not
timings, removable cost percentages or proof of a profitable controller.
No interval/refresh optimization, inclusive performance trial, default change
or long economic run is justified by this diagnostic alone. Latest qualified
early target remains 30.477586 s/whole period; the 10-second goal is unmet.

Next bounded step: target actual DIRTY-row misses, not selected-leader hits.
First measure which expensive misses occur in rows with no possible live dyad
and which can be cheaply certified zero BEFORE observation/reserve work. Separate
consumption and surplus and account for the cost of finding an empty row; blindly
searching fulfilled consumption rows would undo prior useful screening. For
reserve bounds, test the second reserve's necessary local volume/norm/price
gates before considering a full source-budget scan. Do not revive the rejected
cached-positive bit or row-queue architecture under another name.

Also separate the FAST stock/headroom update from the learned ABSOLUTE reserve
target. Most remaining-max bits change, but this audit does not establish how
much is simply `target - live_stock` rather than a changed reserve target. Log
actual target changes, its clamp/turnover/flow regimes and both eligibility gates
before proposing target-component reuse. Always apply fresh stock/NEED and live
eligibility; never freeze the remaining maximum. Exact component reuse needs a
complete dependency/rounding proof. Bounded slow-target refresh instead needs
an accumulated local target uncertainty and exact gate fallback, not just an
age timer or the apparent stability of a plotted average. First show actual
omittable heavy work; a no-query budget cache was already rejected.

Only implement omission if an exact certificate preserves eligibility, canonical
winner, rounded quantity, `maximum - quantity` decisions, future invalidation
and refills. An empty-row optimization must also preserve frontier semantics:
the original positive-but-empty row advances its frontier to INVALID_KEY, while
a zero-demand row does not. Leaving a stale frontier or inventing a numerical
cached maximum can alter later trades. Unknown bounds require normal computation;
changing diagnostic trace column 5 is not full attempt-trace parity.

If exact omissions remain unprofitable, a SEPARATE bounded refresh experiment
needs a full input-change/roundoff bound in private-value/time units, exact
near-threshold and zero-TCE fallback, both-direction refresh and a maximum age.
The TCE/10 diagnostic here does not supply that bound. Any repeatable speed win
must precede whole-period/report/checkpoint and matched multiseed phenomena
qualification. Serial complete agents, immediate dyadic commits and local-only
observations stay protected. No pruning of configured products/contacts, waves,
session clearing or global subsistence barrier.

Closing gate: 1016 targeted tests pass, JUnit 826.061 s, zero failures/errors/
skips/warnings (35 new cases plus the prior 981; focused gates overlap). The
three changed Python files compile, protected/retained-delta hashes and
whitespace checks pass, and no Python worker/helper remains. Reproducible scope,
initial failed gate, counter-derived fractions and final provenance:
`experiment_results/basket_gpu_demand_headroom_summary_20261006.json`.
No performance claim comes from this observer. No approximation, DLL/default
change, install, power-plan edit, push, automation or large economy was enabled.

## Directed population and multi-device research (separate lab)

See [ordered CPU/GPU trials](PARALLEL_MARKET_EXPERIMENTS.md) and
[directed population and capacity study](GPU_POPULATION_SCALING.md).
No change to the protected serial driver. The experimental Both rule
allows a recipient to value a customer using their own realised gain;
an incoming call itself never inserts an address. Separate the 1M
inventory pass, full 100k trial and conditional 3,000-day forecasts.
Do not use the former as an acceptance clock for the latter.
