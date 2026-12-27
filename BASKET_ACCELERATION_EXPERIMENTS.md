# Basket Acceleration Experiments

Later CPU work: [live feasible search, price-trial parity and end-to-end timings](PRICE_SEARCH_PERFORMANCE.md).

Date: 2026-10-04. Follow-up to `AGENT_WAVE_EXPERIMENTS.md` and
`SCALING_AND_ACCELERATION_PLAN.md`. The user accepts different stochastic
paths, individual outcomes and economic timing, but not loss of growth,
specialization, intermediation, crises/recovery or inequality dynamics.
This permission is not evidence that any approximation passes those gates.

## Constraints

- Retain the protected production DLL and matched-checkpoint reference.
- Use every configured friend and good. No silent top-k or active-friend cap.
- Complete one agent's economic turn before the next in computation-only A.
  Parallelize read-only opportunity construction, not global baseline
  consumption, market clearing or private-price publication. B is explicitly
  a separate scheduling hypothesis, never an unnoticed A optimization.
- Agents use only their own observations and dyadic encounters. Offline
  diagnostics must not become information available to agents.
- Revalidate physical amounts and capacities at each binding trade. A stock
  replenishment must reactivate eligible opportunities.
- Keep behavioral fixes separate from computational changes. There is no
  rare-good advantage, new price floor or transparency rule in this panel.

## Initial Isolated Candidates

At this initial stage, diagnostic entrypoint only: `run_basket_agent_events`. Defaults and ordinary
`run_exact_cycle` retain the reference behavior. Load an isolated native build
for experiments; do not replace `src/_legacy_native_search/*.pyd`.

| Probe mode | Target caching | Score ordering |
|---|---|---|
| ordered-scores | no | Existing comparison sort, quote reuse |
| ordered-targets | yes | Existing comparison sort |
| ordered-radix | no | Stable 32-bit radix sort |
| ordered-fast | yes | Stable 32-bit radix sort |
| ordered-fine | yes | Stable high-24-bit score ordering |
| ordered-coarse | yes | Stable high-16-bit score ordering |
| ordered-lazy | yes | Exact lazy ranking, initial block 32 |
| ordered-lazy128 | yes | Exact lazy ranking, initial block 128 |
| ordered-packed | yes | Exact radix sort using packed observed quote inputs |
| ordered-packed-coarse | yes | Packed scorer with high-16-bit priority ordering |
| staggered-packed | yes | Same computation, separately changed event scheduler |

Target caching is session-local. Current need, own inventory, recent turnover,
dyadic observations and active reserve-budget dependencies determine its
validity. Receiving and offering goods invalidate their cached values.
Other goods with active budget-sensitive reserves are invalidated after
every accepted trade. Consumption and surplus sessions have separate caches;
no other agent executes concurrently inside a session. Rejected proposals do
not publish state changes and therefore do not require cache invalidation.

Positive float32 scores sort by their unsigned bit order. Stable byte passes
preserve original candidate order for exact ties. Score generation still
evaluates all configured friend/good pairs in Rayon. Exceptional NaN rows use
the original comparator rather than inventing a new nonfinite policy.

Lazy ranking partitions all candidates by the same score/tie key, sorts only
the current best block and doubles its materialized prefix when necessary.
Replenishment resets the search cursor but retains the valid ranked prefix.
Every tail remains reachable; exhausting a prefix never means exhausting the
row. Quote/contact repairs complete affected cached rankings before merging.
The cache lends owned rows to a session and takes them back without cloning
the entire ranking at each consumption/surplus boundary.

Packed scoring reads the already captured exact private-quote/effective-TCE
bits instead of repeatedly indexing population-wide ndarray views. Need-side
constants are loaded once per friend/need row. The floating-point expression,
denominator clamps, role weights, producer factor and candidate tie key are
unchanged. There is no reciprocal-division algebra rewrite or fast-math switch.

`staggered-packed` reuses B's staggered economic event schedule from the wave
experiment. It is exact to that schedule's serial oracle, not to the original
whole-agent order. Timing tests must include `staggered-events` as its parity
oracle. A small multi-seed B screen at width 8 already found growth, sustained
drawdown/recovery and more inequality; changing speed code does not qualify
other widths or target-scale behavior. No synchronized society-wide baseline
barrier or new market-clearing rule is introduced.

The two approximations drop only low ordering bits, not candidates, private
quotes, quantities, TCE or stock constraints. High-16-bit ordering can group
normal positive scores within less than 0.78125% of each other; high-24-bit
ordering within less than 0.003052%. Subnormal scores have an absolute, not
the same relative, bound. These are bounds on the ranking key, **not** on
economic loss or long-run welfare, and are not a proof of the user's
one-tenth-TCE tolerance. Strong path amplification remains possible.

## Test And Decision Protocol

1. Check exact sorter keys/ties and cache replenishment/budget invalidation.
2. Compare all state arrays and cycle counters for 35 cycles, three seeds,
   lookahead widths 1/8 and ordinary/activated reserve thresholds. Exercise
   more than 128 goods and invalid-option failures before state publication.
3. Run warmed repeated matched-checkpoint timings with eight Rayon workers
   and Idle priority. No compilation or other benchmark runs simultaneously.
   Compare the retained event reference and prior 1.24x quote-cache seam,
   as well as individual/combined new optimizations. Test 3k/100/30 first,
   then 10k/100/30 and an accepted 3k/100/100 checkpoint where useful.
4. Screen approximations from initialization over multiple seeds. Retain raw
   per-cycle welfare means/medians/Gini, production, trade, inventories,
   friction/spoilage, roles/focus and money measures; check endpoint health
   and physical-accounting residuals. Old sub-minimum need clipping is a
   reporting limitation, not permission for new losses or double spending.
5. Compare sustained declines and recoveries, not cycle dates or agent
   identities. Descriptive drawdown counts alone do not establish report-level
   business cycles. Dense small populations cannot qualify target-scale
   dynamics; they can cheaply reject broken alternatives.
6. Prefer the exact version if approximation offers no material extra speed.
   A sub-2x improvement remains useful engineering, not the requested
   order-of-magnitude solution. Never promote an unqualified mode silently.

The existing completed N=120/G=100/F=30, width-8, three-seed 500-cycle raw
reference can be reused for a new screening panel only after verifying exact
configuration equality and aligned cycle ranges. Compare *every common metric*
in the complete traces for the new exact optimizations, not just endpoints.
New structural metrics absent from old rows are explicitly unpaired. Old
reference wrapper hashes are not upgraded into verified DLL hashes by inference.
Approximate priorities compare phenotype summaries rather than requiring trace
identity. Within-bucket original tie order may add slot/good-index bias, so
near-score bounds alone do not certify an unbiased approximation.

## Next Parallelism Options

Full sorted-list GPU round trips already lost to CPU: roughly gigabytes of
keys per cycle, sorting/compaction and host validity work dominated. Repeating
that design is not a new optimization. A GPU successor should retain ranking
and dynamic eligibility on-device and return compact decisions, eventually
running a complete local basket session without a host round trip per trade.
Economic commits can initially remain serial while candidate evaluation is
parallel. Benchmark transfers, launch/validation costs and display watchdog
limits, not just the score kernel.

Trade-level asynchronous speculation is a separate hypothesis: stale local
opportunity priorities with live dyadic stock/price checks may preserve
potential differences without a synchronized consumption barrier. It needs
an explicit event trace and phenotype gate. The failed complete-turn shadow
scheme copied too much state and recomputed most work; do not revive it under
a new name. True agent/dyad concurrency is not implemented by this panel.

### Two Separate Follow-Up Gates

1. **Computation-only A:** integrate the measured exact packed option behind
   an explicit native reference/rollback gate after the trace screen. Then
   prototype a bounded per-agent GPU basket workspace: keep keys and live
   stock eligibility resident, reactivate offers after replenishment, and
   return compact accepted decisions rather than every positive score. Start
   with serial economic publication and compare quantities/counters/state at
   trade boundaries. Include update traffic, launch/validation overhead and
   complete cycle time; kernel-only acceleration is insufficient.
2. **Asynchronous economic B:** only if A's remaining serial work limits
   throughput, test a ready-event scheduler with private per-agent phase order
   and bounded dyadic try-locks/revalidation. Do not spin indefinitely while
   holding one participant or require every agent to consume the baseline
   before any agent trades. Retry conflicting work without publishing partial
   transfers. Stale priorities may be allowed, but no stale stock, duplicate
   spending, global information or invisible candidate removal. Measure
   conflict/retry overhead and multi-seed phenomena, not bitwise trajectories.

The existing staggered-packed scheduler is a serial oracle for one particular
B timing rule, not a completed GPU/dyadic scheduler. Its lack of extra speed
does not disprove every asynchronous design, but supplies no reason to change
economic timing for the current CPU acceleration.

## Results

Three complete matched-checkpoint timing panels have finished. Eight Rayon
workers, Idle priority, one warm-up per mode excluded, three timed repeats;
median full in-memory cycle time including finalization/snapshot, excluding
checkpoint loading/cloning/common reset, detailed artifact IO and diagnostics.
The controls use the retained isolated event DLL, not Python-exact timings.

| State | Reference | Ordered packed exact | Speedup |
|---|---:|---:|---:|
| 3000/100/30, c5000 seed2017 | 11.392 s | 5.375 s | 2.12x |
| 10000/100/30, c2000 seed2021 | 38.401 s | 19.012 s | 2.02x |
| 3000/100/100, c500 seed2009 | 28.079 s | 13.445 s | 2.09x |

All exact modes in these panels matched their proper oracle's entire state
arrays and cycle counters, with no nonfinite/negative-stock/negative-need or
retailer-margin failure. F=100 and N=10000 use different ages/seeds/model
configurations: compare implementations *within* a panel, not population or
degree effects across rows. Every configured friend/good remains active.

At 10k/100/30, width 8, staggered-packed took 19.486 s versus ordered-packed
19.012 s. It matched the staggered event oracle, but offers no additional speed
in this panel. This is computational concurrency with serial economic
publication, not proof of concurrent dyadic GPU execution.

Lazy ranking lost: 3k/100/30 control 12.180 s, lazy-32 8.454 s, lazy-128
8.059 s versus eager exact radix+targets 7.127 s in that paired panel. At
3k/100/100, lazy-128 took 20.799 s versus packed exact 13.445 s. Retain it as
a rejected diagnostic, not the production acceleration choice.

Target caching avoided about 9.40 million of 10.53 million target evaluations
in the 3k/100/30 fixture. Active reserve budgets correctly invalidate dependent
targets; a model with more such activations can get a smaller cache benefit.
Activated-reserve parity was tested; these timings do not certify a uniform
gain under every reserve configuration.

### CPU Worker Saturation

Separate fresh 3k/100/30, c5000 checkpoint panels used the same v3 binary,
one excluded warm-up and three reversed-order timed repeats per worker count:

| Rayon workers | Retained control | Packed exact |
|---|---:|---:|
| 1 | 26.322 s | 7.893 s |
| 8 | 10.738 s | 5.339 s |
| 16 | 10.161 s | 5.441 s |

All arrays/counters matched at every tested count. Packed computation gains
about 1.48x from one to eight workers; sixteen adds no benefit in this fixture.
Eight remains a reasonable responsive-laptop default. This is not a universal
optimum or proof that all remaining work is serial; thermal/frequency and
worker overhead can affect these separate panels. Cross-count comparisons
are distinct from the code-only, equal-worker speedups above.

Do not promise a large additional gain merely by adding workers or moving
the score kernel to CUDA. The next GPU experiment must also address live
eligibility, list maintenance and complete local basket execution. Record
their costs before choosing the device-resident boundary.

The v1 raw timing panel overlapped a brief `cargo check` and is exploratory.
The v2/v3 panels above did not overlap compilation or other timed runs.
Absolute rates vary with maturity/thermal load and omit artifact IO; do not
multiply them into a guaranteed full-run duration.

Latest isolated build: `tmp/search_acceleration_native_v3`, DLL SHA256
`47ef970bad89a344e91d6a0eccf8548802f9db519d69404c6703fc3570892449`.
Rust source SHA256:
`f554cdf55f283dc2e04736c4c7b274f0ece3f3056a968236e66acdd617852c8e`.
Earlier v2 DLL SHA256:
`571dcfa4ed9db627204c4f6d8bfcdc38e20842c566f6f03df567f4d085066225`;
v2 source SHA256:
`6b9efc7f6919c01ad5434435795a93cb242a17bbf2c992081cf2f9deca63d5d8`.

An additional matched packed-priority panel found no benefit from coarser
ranking: exact packed 5.283 s versus 16-bit-priority packed 5.378 s, about 1.8%
slower. Do not trade exact priorities for this measured non-improvement.
The finer 24-bit option remains a diagnostic, not a promoted implementation.

Compact benchmark evidence is retained in
[basket_acceleration_benchmarks_20261004.json](experiment_results/basket_acceleration_benchmarks_20261004.json).
It includes exact state/counter checks, all measured repetitions, active
configuration, native hashes, target-cache counts and the approximation panel.

### Completed Economic Trace Screen

N=120/G=100/F=30, width 8, 500 cycles from initialization, seeds 2009/2011/2013:
`ordered-packed` matched **all 78 common metric fields at every cycle** of the
frozen sequential reference, with identical effective configurations and
cycle ranges. `staggered-packed` likewise matched every common field of its
own previously completed staggered event oracle. This is full common-metric
trace parity, not archived full per-agent-array parity; the latter is checked
separately in the short tests and mature fixtures. New structural diagnostics
were absent from the older reference and are not falsely called paired.

The reference's growth, large sustained welfare/production declines, recovery
and inequality dynamics are therefore preserved in this screen. Welfare's
smoothed maximum drawdown after cycle 50 is 70%/63%/57% across the three exact
runs. These descriptive excursion diagnostics are not a separate proof of
report-level business cycles, persistent monetary emergence or target-scale
dynamics. Existing rare-money/heuristic research questions remain unresolved.

The coarse-priority screen still grows and exhibits large declines/recovery,
but substantially changes timing and welfare levels:

| Seed | Exact late mean LS | Coarse late mean LS | Exact Gini | Coarse Gini | Exact/coarse max welfare drawdown |
|---|---:|---:|---:|---:|---:|
| 2009 | 9.55 | 13.23 | 0.258 | 0.275 | 70% / 51% |
| 2011 | 13.97 | 15.56 | 0.292 | 0.304 | 63% / 53% |
| 2013 | 14.79 | 15.26 | 0.309 | 0.299 | 57% / 67% |

Late values are temporal medians over the last 100 cycles, not independent
replications. Higher means in these three paths neither establish unbiased
approximation nor improved heuristics. Endpoint health passed for all nine
new trajectories, but old fulfilled-need clipping prevents treating the
balance residual as a strict conservation audit. Dense F/N=25% cannot qualify
the much sparser large-population model.

The B comparison retains the previously reported higher Gini in all three
seeds (approximately 0.371/0.395/0.369 versus A's 0.258/0.292/0.309); median
individual welfare is lower than A in two seeds despite higher means. A
different nonlinear path need not be an error, but with no extra speed there
is no performance argument for selecting B now.

Retained evidence:
[basket_acceleration_screen_20261004.json](experiment_results/basket_acceleration_screen_20261004.json).
It records full raw SHA256s, matching configurations, every common-field
comparison, late windows, structural diagnostics and drawdown/recovery counts.

**Decision:** proceed with computation-only `ordered-packed`; keep the protected
reference and integrate with an explicit parity/rollback gate. Do not promote
coarse priorities, lazy ranking or changed economic scheduling. The completed
tests preserve the current reference's phenomena, not certify every original
Legacy-C result. Subsequent GPU or asynchronous economic changes still need
their own scale/phenotype gates.

### Verification

Final isolated-build verification: **174 targeted Python tests passed**, no
skips, and **three Rust unit tests passed**. Coverage includes the native cycle,
checkpoint/resume, GPU ranking seam, event semantics, exact cache/ranking parity,
activated reserves, invalid-option atomicity and reporting guards. The Python
run emitted only the existing CuPy CUDA-path discovery warning. Rust emitted
five existing unused-function warnings. `cargo fmt --check` and
`git diff --check` passed.

The complete repository suite was not rerun; no claim is made that the
previously documented retired-hybrid failure has been fixed. All experiment
processes are finished. The production DLL hash remains unchanged.

## Reproduction

Build the current native source as an isolated release wheel using the Windows
toolchain described in `DEVELOPMENT_ENVIRONMENT.md`. Unpack it under
`tmp/search_acceleration_native_v3`; do not overwrite the protected DLL.
The path below assumes that build and the local saved checkpoint are available.

```powershell
$env:PYTHONPATH="$PWD\tmp\search_acceleration_native_v3;$PWD\src"
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe -m emergent_money.agent_wave_benchmark `
  --resume-from runs\agentbasket_endog_std_s05_3000_100_30_3000_seed2017_replicaB_20260516 `
  --width 1 --repeats 3 --modes ordered-packed `
  --output tmp\basket_acceleration_20261004\reproduced_3000_100_30.json
```

This command compares the current build's uncached sequential oracle and packed
candidate. The archived timing panels additionally used `--control-native`
with the earlier repaired-event DLL whose hash is recorded in each report.
That local binary is not supplied by a fresh checkout. Do not silently label
a newly rebuilt control as the previously hashed one.

```powershell
.venv\Scripts\python.exe -m emergent_money.agent_wave_probe `
  --population 120 --goods 100 --acquaintances 30 --cycles 500 `
  --seeds 2009,2011,2013 --width 8 --workers 0 --worker-threads 8 `
  --modes sequential,ordered-packed,ordered-packed-coarse,staggered-events,staggered-packed `
  --output tmp\basket_acceleration_20261004\reproduced_screen.json
.venv\Scripts\python.exe -m pytest tests\test_basket_acceleration.py `
  tests\test_basket_acceleration_report.py -q `
  -o pythonpath=tmp/search_acceleration_native_v3 -p no:cacheprovider
```

The probe enforces Idle priority and uses only eight Rayon workers. Trials run
serially; do not compile, run another benchmark or start a large economy beside
timed trials. Initial-state phenotype screens are not mature speed forecasts.

## Production Integration And Resident GPU Gate

Subsequent 2026-10-04 work supersedes the earlier "production unchanged"
status, not the historical measurements. Native ABI 1 is installed locally.
Python normal-cycle `auto` now selects the exact packed/target/radix computation
in qualified depth-1 native after-trade basket sessions. No economic scenario,
opportunity set, turn order, price/need rule or numerical precision changed.
Direct native callers still default to `reference` for compatibility.
The CLI computation selector applies to resumes too; checkpoint/summary
`native_basket_execution` records the actual selection and worker count.

### Integration Regression Found And Fixed

A stronger ordinary-bridge test found a difference missed by earlier fixtures:
N=48/G=24/F=12, seeds 2009/2011 diverged at cycles 80/70. Target caching alone
matched. Preparing score lists early also activated dependency indexes before
the first attempt, whereas reference activates them after that attempt. That
changed the first trade's dirty-row invalidation and subsequent decisions.
This was a scheduling-of-cache-invalidation defect, not a harmless precision
tie, and was fixed before promotion. Keep the activation boundary even when
all score inputs match; immutable scores do not establish identical replan
behavior. Tests now compare every state array, counter and full snapshot for
500 cycles on seeds 2009/2011/2013, including activating reserves, plus
checkpoint switching between implementations and >128 goods.

### Normal-Cycle Measurements

Eight Rayon workers, one process, three warmed matched-state trials per panel:

| Checkpoint | Reference median | Optimized median | Ratio |
|---|---:|---:|---:|
| 3000/100/30, c5000 seed2017 | 11.423 s | 5.541 s | 2.06x |
| 3000/100/100, c500 seed2009 | 28.548 s | 13.200 s | 2.16x |
| 10000/100/30, c2000 seed2021 | 37.377 s | 17.449 s | 2.14x |

All arrays, counters and snapshots match in all nine paired trials. These
measure actual `engine.step()` with finalization and snapshot, excluding
checkpoint loading/cloning, detailed sample metrics and artifact I/O. They
are not 2000-cycle forecasts or speedups against Python-exact. The distinct
checkpoints/scenarios do not establish the causal effects of N or F.

Profiling now includes prepared scoring and score-input validation/repair,
which earlier instrumentation omitted. At 3000/100/30, `first_valid` costs
2.323 s and score preparation 1.195 s in a separately profiled cycle;
3000/100/100 costs 4.276 s and 3.650 s respectively. Index construction is
also visible (0.376/1.926 s). Profile instrumentation is not the unprofiled
speed benchmark, and some counters encompass nested work.

The intended Idle priority was not applied by the old diagnostic startup:
an untyped Windows pseudo-handle was truncated, returning error 6, so these
paired timing panels actually ran at Normal priority. Their relative
comparison is valid, but do not describe them as verified Idle trials. The
startup now types/checks the Win32 call; a regression test verifies Idle and
restores the prior class. Future benchmark JSON records the actual priority.

Installed-path post-fix Idle checks also pass. A single paired c5000 sanity
trial measured 10.581/5.268 s against the installed reference; another loaded
the protected pre-promotion DLL directly and measured 11.031/5.563 s, with
complete array/counter/snapshot parity. Both record Windows priority class 64.
These one-pair smoke results are not replacements for repeated medians.
See [Idle smoke](experiment_results/basket_production_idle_smoke_20261004.json)
and [protected-DLL smoke](experiment_results/basket_production_protected_smoke_20261004.json).

Evidence and full hashes:
[basket_production_acceptance_20261004.json](experiment_results/basket_production_acceptance_20261004.json),
[3000/100/30](experiment_results/basket_production_3000_100_30_20261004.json),
[3000/100/100](experiment_results/basket_production_3000_100_100_20261004.json),
[10000/100/30](experiment_results/basket_production_10000_100_30_20261004.json).

### Bounded GPU Result

`basket_gpu_resident` is an isolated necessary-eligibility prototype, not a
cycle backend. The owned read-only Rust workspace exposes one actor's own
and direct-contact quote/TCE/role fields and live availability masks.
CUDA retains all exhaustive unsorted score keys and reduces each need row
to its first eligible key, preserving score and local-index tie order.
Final f64 quantity, capacity, minimum-trade/rounding and commit checks are
NOT implemented by this prototype. It is not wired into `auto`.

At G=100 it returns 800 bytes per query instead of complete sorted lists;
resident keys require 2.4 MB at F=30 or 8 MB at F=100, independent of N for
one actor. Tests cover missing contacts, exact ties, rejection frontiers,
stock exhaustion/replenishment, malformed masks and G=129. Eight sampled
actors per mature 3k checkpoint each matched 100 repeated oracle queries.

After warm-up, measured median initialization/query costs were 1.19 ms /
82.9 us at F=30, and 0.91 ms / 98.9 us at F=100. Query measurements include
mask transfers, synchronization, compact output and the parity comparison;
they are not just kernel durations. CPU export plus complete ranking cost
0.62/2.67 ms in these separate component measurements. No full-cycle GPU
speedup can be inferred from them.

**Decision:** do not insert one host/device round trip per accepted/rejected
trade. The 3000/100/30 profile has 347461 attempts, so even one 82.9-us query
per attempt implies about 28.8 s of serial query latency before CPU quantity
planning, already much more than the 5.54-s CPU cycle. This is an extrapolation
of component costs, not a measured integrated GPU runtime.
The next device experiment must retain live local planning, frontier/need
updates and multiple sequential replan decisions on-device, publishing compact
dyadic results at a coarser boundary. Preserve active-agent turn order and
local information; do not reintroduce global baseline synchronization.

### Rollback And Reproduction

First-promotion DLL SHA256 (superseded by the cache follow-up below):
`7a7d94b34695f6125d1443cf78e4c4d66d262ba8213fc067482351c1103c9855`.
The protected old DLL remains at
`tmp/native_reference_backup_20261004/_legacy_native_search.pyd`, SHA256
`3787eb43921009bff9af5ac798b82786ad435a5f519edb991f5420e7ac9d761a`.
These binaries are local build artifacts, not Git-tracked distribution files.
Rebuild from source on another machine.

Prefer calculation rollback with `--native-basket-search reference` on the
same run/resume command; no checkpoint conversion is needed. The old DLL can
also be restored while relevant Python processes are stopped, with explicit
`reference` selection (ABI 0 deliberately fails closed for qualified `auto`).

```powershell
$env:PYTHONPATH='src'
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe scripts\benchmark_basket_production.py `
  --checkpoint runs\agentbasket_endog_std_s05_3000_100_30_3000_seed2017_replicaB_20260516 `
  --workers 8 --repeats 3 --profile --gpu `
  --output tmp\basket_production_reproduced.json
.venv\Scripts\python.exe -m pytest tests\test_basket_production.py `
  tests\test_basket_gpu_resident.py -q -p no:cacheprovider
```

The full repository suite has not been rerun; previously documented retired
hybrid problems are not claimed fixed. No long simulation or dashboard was
started as part of this computational promotion.

Final verification: 193 targeted Python tests pass with no skips both against
the isolated v5 wheel and the installed `src` module; three Rust unit tests,
`cargo fmt --check` and `git diff --check` pass. The real CLI also completes a
small optimized checkpoint run and resumes it under `reference`, preserving
its population/goods/friend configuration and recording the correct selection.

## 2026-10-04 Local Session On CUDA

### CPU Cache Follow-Up

Reuse the offer-to-need and offer/friend-to-need dependency indexes when the
prepared score inputs remain unchanged between an actor's two sessions. Keep
their activation after the first attempt, invalidate them on changed friend
tiles, and always evaluate stock/needs/capacity live. This saves index rebuilding
without pruning candidates, freezing exhaustion or changing trade order.

Three warmed alternating trials against the protected **previous optimized**
DLL measured 12.956 -> 12.328 s at 3000/100/100, c500 (1.051x additional speed).
A first independent panel measured 1.050x. At 3000/100/30, c5000, panels measured
1.023x and 1.085x; timing variation is substantial, so do not advertise a stable
8.5% gain for that fixture. All paired state arrays, counters and full snapshots
match. These gains are incremental to the already approximately 2x Rust
optimization, not speedups over Python-exact. No economic heuristic changed.
At 10000/100/30, c2000, the median was 17.799 -> 17.495 s (1.017x), a small
increment rather than a new scaling breakthrough. Changed friend-tile repairs
explicitly test index invalidation versus preservation for unchanged inputs.

Measured normal-cycle evidence:
[3000/100/100](experiment_results/basket_index_reuse_3000_100_100_20261004.json),
[3000/100/30](experiment_results/basket_index_reuse_3000_100_30_20261004.json),
[10000/100/30](experiment_results/basket_index_reuse_10000_100_30_20261004.json).
The new panels use verified Windows Idle priority (64), eight Rayon workers,
one benchmark at a time and no concurrent compilation. Loading/cloning and
detailed sample/checkpoint I/O are outside the timed `engine.step()`.

Rejected and removed: 32-candidate offer-block masks. They skipped only provably
unavailable offers and preserved complete state equality, but the 100-friend
median slowed from 12.294 to 13.313 s (0.923x). The 30-friend panel was near
neutral (1.021x versus the old optimized build). Extra masks/branches did not
justify another production variation. Preserve the
[100-friend](experiment_results/basket_block_masks_rejected_3000_100_100_20261004.json)
and [30-friend](experiment_results/basket_block_masks_rejected_3000_100_30_20261004.json)
negative records. Those older reports recorded the checkout source at report
time, not a verified compiled-source fingerprint; the isolated v2 wheel under
`tmp/gpu_session_native_v2` is the tested implementation.

### Implemented Device Boundary

`basket_gpu_session` captures one actor and its direct partners, retaining every
configured goods pair and friend. The cooperative kernel performs parallel
eligibility reduction, serial best-choice/f64 quantity planning, f32 local
stock/need/turnover/value/count/TCE updates, target invalidation and replanning.
Only one binding trade is committed to the owned local workspace at a time.
No GPU-to-CPU round trip is needed for each trade. Bounded launch chunks allow
interruptions and avoid an unbounded Windows-watchdog-sensitive kernel.

Cached local observations preserve ascending friend summation order. Input
arrays are packed into one aligned transfer arena. Neither cache changes the
economic evidence available to an agent. The current session still initializes
from host-owned state for each actor; it is not population-state residency.

The Rust session API optionally records all attempts to a caller-owned list
after native execution. Normal calls do not allocate the trace or call Python
per trade. Invalid destinations are rejected before economic mutation.

Tests compare every selected need/friend/offer, rejection reason, score, maximum
need and quantity exactly; ratio/TCE f64 intermediates allow 2e-14 relative
arithmetic tolerance. All 17 local f32 fields, own link counts, integer trading
counts, TCE costs and total volumes match exactly. Tests include multiple seeds,
both deal types, 100 goods/30 and 100 friends, 129 goods, active reserves,
replenishment, missing/new contacts and chunk/thread boundaries. Captures do
not change the source engine. Unsupported duplicate/self aliases fail closed.

**Not yet implemented:** authoritative publication, actual dyadic link
registration and reciprocal metadata/history updates, full per-agent cycle
preparation/production/finalization, and complete normal-cycle CUDA comparison.
Owned local state equality must not be presented as whole-engine parity. The
frozen receiving-TCE quote seam is checked against native local results, but
does not replace registration of new reciprocal contacts.

### Measured GPU Components And Decision

Four actors from the mature 3000/100/100 c500 checkpoint, both sessions and three
warm repetitions each, provide local-session evidence, not a population sample
or throughput forecast. In the 50-trade surplus fixture, cached targets,
shared-order local observations and early necessary gates reduced GPU execution
plus diagnostic download from 6.61 to 3.46 ms. Host capture/initialization brought
that last version to 6.24 ms, versus 5.49 ms for the traced native reference
session. Other panels improved or lost; an empty session cost about 3.77 ms on
GPU versus 0.27 ms for the CPU oracle. Neither CPU oracle is the optimized
normal-cycle cost. The fully inclusive measurement is what decides promotion.

GPU pre-sorted keys and one/four-block warp-row layouts were slower in the
heavy fixture (roughly 6.05/9.41/12.40/13.10 ms versus 3.46 ms default). These
are explicitly diagnostic hardware layouts, not additional retained economic
paths. Defaults remain exhaustive unsorted multi-SM search.

**Decision:** keep CPU `auto` in production. The local GPU implementation passes
its correctness seam, but no complete-cycle CUDA speedup is established.
Next remove per-actor host setup by retaining authoritative state/workspaces on
device, port/gate reciprocal registration and the other serial per-agent stages,
then compare complete cycles and inclusive throughput before any large run.
Do not revive global baseline clearing, prune alternatives or add rare-good
preference to obtain a speed result. GPU serial control is useful for residency,
not intrinsically faster than CPU serial control.

### Reusable Device Workspace Follow-Up

A fixed-size local session can now be reset for another actor without
reallocating score keys, the aligned input arena or work arrays. It fully
rescans new quote inputs and resets all dynamic target/observation/forbidden/
frontier/dependency caches on-device. Tests alternate seeds, deal types and
empty/nonempty sessions, check allocation identity, and gate failure before
dimension/attempt growth. A failed device rescore disables execution until a
successful reset. Prior actors' histories cannot leak into a new session.

Diagnostic field downloads now use one contiguous input/output arena rather
than a driver call per accounting array. This lowers transfer count, not the
amount of authoritative population state maintained on-device. The host still
captures each actor and downloads full local diagnostic results.

In back-to-back three-repeat panels with the same kernel, the heavy 50-trade
fixture measured 6.460 ms including capture/fresh initialization versus
5.304 ms with reused buffers (an earlier pair measured 6.313/5.083 ms).
Kernel execution/download itself stayed around 3.6 ms.
The empty fixture still took 2.349 ms with reuse versus 0.296 ms for
the traced CPU oracle. Thus reuse improves this boundary, but does not resolve
every low-work penalty or establish full-cycle acceleration. Coalescing alone
showed mixed timings and is not advertised as a standalone speed factor.

Evidence:
[fresh local buffers](experiment_results/basket_gpu_sessions_coalesced_fresh_20261004.json),
[reused local buffers](experiment_results/basket_gpu_sessions_coalesced_reused_20261004.json).
Run the same benchmark with `--reuse-workspace` to reproduce the latter.
The diagnostic sorted/warp layout flags must not alter production dispatch.

### Deployment And Final Gate

The CPU dependency-index reuse build is installed in both `src` and the virtual
environment. DLL SHA256:
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.

The preceding optimized DLL is protected at
`tmp/native_optimized_backup_20261004/_legacy_native_search.pyd`, SHA256
`7a7d94b34695f6125d1443cf78e4c4d66d262ba8213fc067482351c1103c9855`.
The older reference backup is also unchanged. Rebuild from source on another
machine; ignored binary backups are not a Git-based distribution strategy.

Final installed-path gate: 244 targeted Python tests pass, with no skips;
three Rust unit tests and `cargo fmt --check` pass. This includes three seeds
of 500-cycle full-array/counter/snapshot parity and the live CUDA local-session
checks. `pip check` reports no broken dependencies. The entire historical
repository suite and new target-scale full economic runs were not executed.
The real installed CLI also completed a three-cycle optimized checkpoint run
and a one-cycle resume under `reference`, exercising scoped Windows sleep
inhibition without changing the 24/12/8 scenario. Artifact JSON parses and
`git diff --check` passes. Development-helper power requirements are released
when this work ends; no persistent helper or long economy is left running.
The real installed CLI also completed a three-cycle optimized checkpoint run
and a one-cycle resume under `reference`, exercising scoped Windows sleep
inhibition without changing the 24/12/8 scenario. Artifact JSON parses and
`git diff --check` passes. Development-helper power requirements are released
when this work ends; no persistent helper or long economy is left running.

NVIDIA's [data-residency guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)
supports keeping intermediate state on-device even for some low-parallelism
work. This is an architectural motivation, not a measured speedup for this model.

### Reproduction And Power Safety

Use the matching native build, not an older installed DLL without the optional
trace argument. Cooperative Windows compilation requires the runtime path in
[DEVELOPMENT_ENVIRONMENT.md](DEVELOPMENT_ENVIRONMENT.md#cooperative-session-experiment).
Pytest's configured `pythonpath=src` overrides an isolated build unless explicitly
overridden with `-o 'pythonpath=tmp/gpu_session_native_v3 src'`.

```powershell
$env:PYTHONPATH='src'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_session.py `
  --checkpoint runs\agentbasket_replan_pairwise_b1_ast2_3000_100_100_500_seed2009_20260507_night `
  --actors 4 --repeats 3 --output tmp\resident_session_reproduced.json
.venv\Scripts\python.exe -m pytest tests\test_basket_gpu_session.py `
  tests\test_basket_production.py tests\test_power_guard.py -q -p no:cacheprovider
```

Sleep inhibition is scoped, typed and checked. Development measurements held
a bounded helper request; the laptop reported AC power connected. Future
`run_long_simulation` calls automatically hold and release the same request.
No permanent power-plan change, restart suppression or shutdown guarantee is
claimed. No long simulation/dashboard was started for this development gate.

## 2026-10-04 Authoritative Population Residency

`basket_gpu_population.ResidentBasketPopulation` is the next isolated gate.
It owns every simulation-state array on-device, with the 17 local accounting
fields sharing a packed population allocation. It imports once and reuses the
same local keys, arena and caches across actors. It does not retain a CPU state
mirror or use `capture_session`/the native oracle in its execution path.

The actor reads only its own state and direct acquaintances. GPU gather packs
the current private quotes and reciprocal transparency; all F*G*G opportunities
are scored. Cooperative search still commits one binding trade at a time.
GPU scatter publishes the changed actor/peer rows, and an ordered device replay
registers missing reciprocal links, replaces the least-active slot with the
same first-tie rule, resets that slot and adds accepted-trade observations.
The next actor sees these live changes, not the previous host checkpoint.

Consumption preparation and remaining-need production are also on-device,
including Rust's f32 reduction order and f64 engine counters. Preparation is
explicitly per actor, never a synchronized population-wide baseline phase.
No extra market visibility, candidate cap, rare-product preference or economic
scheduling variant was introduced. The retained exact and per-agent Rust
production paths and installed native binary are unchanged by this milestone.

Between actors only a 4-byte error flag and 20-byte launch-control vector
return per bounded launch. Population/local state upload and download are
zero at this boundary; a transfer-auditing test enforces it. Metrics/oracle
exports are explicit. Exported arrays are independent of both GPU storage and
the original engine. A failed device operation invalidates the owner rather
than falling back to a stale CPU mirror. A partial stage snapshot is **not** a
completed-cycle resume checkpoint; no ordinary CLI option selects this owner.

### Mature-State Correction

The 3000/100/30 checkpoint at cycle 5000 exposed an older local-kernel defect
that the smaller fixtures had missed. At actor 0, attempt 43, the CUDA maximum
need was 571077.980159679 versus Rust's 574021.284912706. A decayed observation
of approximately 2.80259693e-45 remained positive in Rust but was lost when
CUDA classified accepting contacts: breadth counted 24 instead of 25.
The standalone local kernel reproduced the difference, ruling out population
gather/publication. This was not accepted as benign path-dependent drift.

`observation_count` now explicitly widens f32 subnormal histories from their
bits. Both row/warp layouts and sorted/unsorted search have regression coverage.
After correction, all 3000 ordered sessions in that mature checkpoint match
the Rust trace's decisions/max-needs/quantities and every population array.
`diagnose_basket_gpu_population.py` reproduces this first-attempt diagnostic.

Separate model follow-up: f32 decay can leave a persistent positive subnormal
tail. Whether accepting-partner breadth should forget evidence below a
meaningful threshold is a heuristic/research question, not a CUDA optimization.
Do not change that threshold in only one backend or silently reinterpret the
current positive-count rule. This milestone preserves the CPU rule exactly.

Stage value totals also retain per-trade addition order. Grouping by actor had
introduced a roughly 5.9e-14 relative f64 aggregate difference in the 100-friend
gate despite array parity; it was removed rather than relaxing that gate.

### Measurements And Decision

Full-population **exchange stages**, not complete economic cycles, were tested
on the RTX 4090 Laptop GPU. CPU is the untraced native session-stage reference,
not the faster optimized normal-cycle implementation. Every state array must
be exactly equal; all five stage totals are checked to 2e-14 relative tolerance.
Import/export and warm device execution are recorded separately. Compilation,
loading and preparation of the matched consumption fixture are not in the
exchange timings. CPU/GPU trials run serially at Idle priority, eight Rayon
workers; no competing economy job was run.

| State | Surplus CPU / GPU | Consumption CPU / GPU | Evidence |
| --- | --- | --- | --- |
| 3000/100/100, cycle 500, 3 repeats | 13.233 / 2.668 s | 11.202 / 2.389 s | [100-friend gate](experiment_results/basket_gpu_population_full_stage_3000_100_100_20261004.json) |
| 3000/100/30, cycle 5000, 3 repeats | 4.398 / 3.741 s | 3.456 / 4.015 s | [mature 30-friend gate](experiment_results/basket_gpu_population_full_stage_3000_100_30_20261004.json) |
| 10000/100/30, cycle 2000, 1 repeat | 13.355 / 10.840 s | 11.609 / 12.911 s | [10k scaling gate](experiment_results/basket_gpu_population_full_stage_10000_100_30_20261004.json) |

The 30-friend states execute many more accepted trades (about 71k/94k at 3k,
208k/309k at 10k) than the 100-friend fixture (about 31k/38k). Their frequent
serial binding/replan barriers cost more, while each score matrix is smaller.
Changing to 16 cooperative blocks did not fix this: GPU times were about
3.94/4.42 s, slower than the default at 3k/100/30, with parity preserved.
Keep this [negative result](experiment_results/basket_gpu_population_blocks16_3000_100_30_20261004.json),
not an automatic dispatch rule or another economic path.

The current 100-friend medians are 4.96x and 4.69x for the resident exchange
components. Including a full population import and export per trial gives
2.942 s and 2.750 s, respectively. The warmed GPU times repeated closely;
reference CPU timings varied between panels, so do not promote a more precise
or model-wide factor from these component results.

An additional [ordered stage-prefix gate](experiment_results/basket_gpu_population_ordered_prefixes_20261004.json)
interleaves prepare, consumption exchange and remaining-need production for
128 actors at each of the three mature checkpoints. Every state array, engine
counter and unchanged cycle/history metadata matches Rust exactly. This gate
also found two tiny decayed production histories (about 4.6e-42 and 9.3e-42)
erased by zero-output identity updates; skip those updates to preserve the
existing bits. A separate regression covers zero time with subnormal history.
None of these partial stage sequences is represented as a complete cycle.

State-array storage is 406978800 bytes at 3000/100/100 and 505384800 bytes at
10000/100/30. These tested populations fit easily in the laptop's 16 GiB VRAM.
The exhaustive score workspace is allocated for one active actor, not the
population times all G*G*F cells. These memory figures exclude work buffers,
CUDA context and the allocator pool; no RTX 6000 measurement was performed.

Next port surplus/leisure production, contact renewal, learning, period close
and report/checkpoint boundaries. Gate whole cycles and then multi-cycle
phenomena before selecting a production CUDA backend. Optimize the many-small-
trade case separately without changing turn order or removing opportunities.
The present measurements do not establish a whole-cycle speedup or a long-run
forecast. No long economy or dashboard was started for this development gate.

Verification: 238 targeted Python tests pass with no skips, including the live
CUDA gates and retained CPU basket/production checks. The complete historical
repository suite was not run. Full-state stage gates cover all 3000 actors at
100 and 30 friends and all 10000 actors at 30 friends; the additional ordered
prepare/exchange/produce prefix covers 128 actors at each checkpoint. The
installed Rust DLL SHA256 remains
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.

## 2026-10-04 All Actor Phases On The GPU

The intermediate acceptance target is **10 seconds per complete 10000/100/100
cycle**, with all 100 contacts and all goods active. At that speed, 3000 cycles
still take about 8.3 hours; the longer-term 3-4 hour objective requires roughly
3.6-4.8 seconds per cycle. Component or partial-stage timings do not qualify
either target.

The isolated resident population owner now executes native actor phases 0..4
in caller order: consumption preparation and exchange, remaining-need
production, contact renewal/debt/surplus production, surplus exchange, and
leisure/period close. Closing includes learning, stock limits, roles, private
prices and use-value floors, spoilage, observation decay, transparency and
local reputation. Only the current actor is prepared and closed; there is no
population-wide needs-clearing barrier. All quote options remain eligible.
No production dispatch or installed Rust binary was changed.

Remaining full-cycle work is common market/cultural-demand closing, device
cycle reset and reporting/checkpoint boundaries. `run_actor_events` deliberately
does not advance cycle/history or produce a completed-cycle checkpoint.
Imports/exports are explicit diagnostic boundaries, not per-actor transfers.

### Parity Corrections And Coverage

The port preserves the native contact-renewal direction: a sampled unknown
candidate receives a reciprocal link to the active actor. Empty slots, the
first least-active tie and the existing splitmix draw sequence are retained.
No contact is installed globally or from another agent's private observations.

Implementation errors found during validation were corrected rather
than accepted as harmless drift:

- Apply the private sales-price floor before the next price rule, as in Rust;
  delaying it had produced a spurious consumer price increase.
- Explicitly preserve subnormal decayed f32 memories and zero-update identities
  in CUDA. Losing positive observations changes accepting-partner breadth.
- Preserve negative subnormal time debt when deciding whether to halve it and
  when closing the period. CUDA's native comparison had classified it as zero.
- Preserve subnormal activity in the least-active contact comparison, both for
  random renewal and reciprocal links created by a trade. A failing first-tie
  fixture demonstrated replacement of slot 0 instead of the native slot 1.

Regression fixtures cover both transparency modes, endogenous standardization,
mod3 storage classes, seed/contact sampling, exhausted full contact networks,
empty contact rows, debt/memory tails, >128 goods, invalid events and sampled
profiling, including first-minimum contact ties at subnormal activity.
Transfer auditing rejects population/local array downloads between
actor phases. The [three final mature checkpoint gates](experiment_results/basket_gpu_population_all_actor_final_prefixes_20261004.json)
additionally compare every array, engine counter and unchanged cycle/history
metadata for 128 ordered actors at each checkpoint. All match exactly.

### Full-Population Actor Measurements

These are **normal-reset actor phases**, not complete economic cycles. The CPU
comparator is optimized Rust event execution with target caching, packed
scoring and full-f32 keys, not the slower unoptimized session oracle. Warmup,
checkpoint loading, clones, imports, exports, shared market close, snapshots
and checkpoint I/O are outside the actor timing. Trials ran serially at Windows
Idle priority with eight Rayon workers and scoped idle-sleep inhibition.

| State | GPU actor time | Optimized Rust actor time | Evidence |
| --- | --- | --- | --- |
| 3000/100/100, cycle 500, 3 repeats | 12.598 s median | 12.647 s median | [final all 3000 actors](experiment_results/basket_gpu_all_actor_final_3000_100_100_20261004.json) |
| 10000/100/30, cycle 2000, 1 repeat | 44.569 s | 18.951 s | [final all 10000 actors](experiment_results/basket_gpu_all_actor_final_10000_100_30_20261004.json) |

Every state array and counter matches exactly in both panels. The 3k panel
executes 171459 accepted trades, and the 10k panel 822720. The earlier separately
prepared exchange panels executed fewer trades; adding their component times
is not a valid full-cycle forecast. Initial import/export cost about 0.1-0.3 s
each and is recorded separately. State transfer is zero between actors, but
bounded launches still return compact control flags.

At 10k, CUDA events around the five phases of 32 sampled actors attribute about
86.3% of their elapsed timeline to surplus exchange and 95.9% to both exchange
phases together. This includes host gaps/launch waits, not exclusive GPU busy
time. It supports targeting the serial search/replan/control boundary; it does
not show that the economic period-close rules are the throughput bottleneck.
The 30-contact checkpoint is not a measurement of the 100-contact target.

An exact warp-shuffle minimum-key reduction passed the live GPU parity tests
but measured 12.633 s at 3k/100/100, versus 12.736 s before it (about 0.8%).
Profiling settings differed and CPU trial variation was larger than this
change. It was reverted: fewer block barriers alone do not establish a useful
gain. Retain the [negative trial](experiment_results/basket_gpu_warp_min_actor_stages_3000_100_100_20261004.json),
not a new dispatch variant.

### Decision

Keep the optimized Rust path as production. GPU residency/actor parity is an
engineering milestone, **not a demonstrated whole-cycle speedup**. Next finish
the complete-cycle correctness boundary, then measure bounded device-side
actor/session orchestration and the many-small-trade replan bottleneck against
this optimized Rust control. Preserve actor order, live dyadic commits and
replenishment semantics; do not buy throughput with candidate caps or global
baseline clearing. Measure warmed complete 10000/100/100 multi-cycle throughput
before claiming the 10-second gate. No long economy or dashboard was started.

Final regression gate: 269 targeted Python tests pass without skips, including
live CUDA tests and retained Rust production/acceleration controls. The entire
historical repository suite was not run. The installed Rust DLL remains
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.

## 2026-10-04 Complete Resident Cycles

`ResidentBasketPopulation.step()` now runs reset, all five phases for each
ascending actor, common market/cultural-demand close, and normal snapshot/history.
Economic state remains authoritative on-device. The one explicit CPU reporting
export also preserves NumPy's diagnostic top-k tie order; only these diagnostic
contact arrays and the snapshot stock total return, never economic population
state. All F contacts remain active. No CLI production dispatch was changed.

The common demand reduction deliberately follows NumPy 2.4.3's float32
pairwise/sequential summation order, including unrounded intermediate market
prices. An initial recursive CUDA reduction failed at large N; a bounded
explicit DFS stack fixed it without increasing the GPU runtime stack limit.
The reference order is documented in [NumPy's primary source](https://github.com/numpy/numpy/blob/v2.4.3/numpy/_core/src/umath/loops_utils.h.src).

The new 48-test complete-cycle gate covers multiple seeds, 3/24/100 goods,
both transparency modes, mod3 storage, endogenous standardization, market
reductions up to 10000/100, zero production/subnormal memory, failure poisoning,
and GPU checkpoint resume on protected Rust. Every array/counter/market scalar,
snapshot and history must be exactly equal, not merely exhibit similar phenomena.

| Mature source | Complete GPU seconds | Complete optimized Rust seconds | Evidence |
| --- | --- | --- | --- |
| 3000/100/100, c500; cycles 501-503 | 13.182 / 20.285 / 15.679 | 13.675 / 23.147 / 14.709 | [3-cycle gate](experiment_results/basket_gpu_complete_cycles_3000_100_100_20261004.json) |
| 10000/100/30, c2000; cycle 2001 | 43.629 | 18.173 | [10k gate](experiment_results/basket_gpu_complete_cycles_10000_100_30_20261004.json) |

Both panels include normal reporting; the last cycle includes an uncompressed
checkpoint. Load/import/warmup and parity-only exports are outside timing.
Every state/metric/history comparison passes. The second panel executes 822720
accepted trades and is **not** the 10000/100/100 target. Rust remains production.

### Negative Dependency/Launch Experiment

Replacing repeated `atomicOr` dependency writes with one exact friend-existence
scan per (offer, need) passed six new static-index tests. However, controlled
128-actor prefixes with three repeats gave just 0.603 vs 0.599 s at 3k/100/100
and 0.866 vs 0.862 s at 10k/100/30. Roughly 0.6% is not a convincing gain.
The change was reverted; the exact index tests are retained. Grids of
32/16/8/4 blocks were slower than 76 in both panels. Keep the
[negative sweep](experiment_results/basket_gpu_dependency_launch_sweep_20261004.json)
instead of a new backend variation.

The first sweep exhausted runtime-free memory because repeated private-stream
owners retained unused CuPy pool caches. The repaired helper records zero live
bytes after each trial, releases cached blocks outside timings, and saves results
incrementally. The repeated sweep completes with stable runtime-free memory.
This is allocator-cache management, not a simulation-state leak or justification
for reducing N/G/F. [CuPy documents this caching behavior](https://docs.cupy.dev/en/stable/user_guide/memory.html).

### Overnight Work Queue

The user's overnight continuation is scheduled in this conversation every
30 minutes, ending 2026-10-05 09:00 Europe/Helsinki. A bounded hidden idle-sleep
guard lasts to the same deadline (`tmp/gpu_overnight_awake_20261004.json` and
stop file of the same stem); no permanent power settings are changed. Run only
one heavy job, at Idle priority with eight workers. Announce meaningful findings,
not unchanged polling. Stop/pause the heartbeat at the deadline.

1. Deferred score-error control is gated and retained in the prototype: NaN
   stops before any commit via the existing control return. Five-repeat paired
   512-actor prefixes show 2.759 vs 2.726 s (3k/100/100) and 3.038 vs 2.982 s
   (10k/100/30): about 1-2%, not a substantial cycle-speed improvement.
2. Local component profiling is now available with `--profile-actors`. About
   93% of sampled exchange time is search/replan, not packing/scoring. A parallel
   global winner reduction preserves ascending-need ties and gives 6.3%/10.5%
   reductions in paired prefixes. Six explicit equal-score/129-good fixtures
   cover first-row ties at 64/128/256 threads and sorted/unsorted keys.
   Complete mature 3k cycles 501-503 remain exact: GPU 12.212 / 18.610 / 14.692 s,
   Rust 12.187 / 20.066 / 14.486 s, with the same final checkpoint boundary.
   Retain the computational reduction, not a new economic path or a GPU
   production promotion. Timing variance forbids treating the earlier unpaired
   whole-cycle difference as its causal speedup.
3. Fresh 10000/100/100 complete cycles 1-3 match Rust exactly. GPU takes
   9.525 / 17.577 / 21.120 s versus Rust 4.291 / 5.210 / 6.345 s, without
   checkpoint I/O. Cycle 1 has zero proposed trades: **not target acceptance**.
   Authoritative state is 1.357 GB before local scratch/pool/context, so this
   laptop's 16 GB VRAM is not the measured bottleneck. Do not reinterpret the
   mature 30-contact checkpoint or early-cycle speed as mature target throughput.
4. Run complete-cycle mature parity and the targeted regression suite after
   every retained optimization. Record failed/no-gain ideas and source hashes.
5. Keep Rust production until complete GPU cycles demonstrate a substantial,
   repeatable improvement. No long economy/dashboard needs starting tonight.
6. Next substantive experiment: parallelize independent accounting writes of
   **one already chosen trade** inside CUDA block 0. Quantity selection remains
   serial; keep identical per-field float32 operations, per-trade scalar-total
   addition order, and a barrier before eligibility/target invalidation/replan.
   Own/peer rows and need/offer goods are disjoint under the import contract.
   Do not run several trades simultaneously or reorder bindings. Gate full
   traces, rejected quantities, replenish cases and complete-cycle snapshots
   before any speed claim. If no convincing gain, restore only that experiment
   and preserve its evidence, as with the dependency/warp-min trials.

Evidence for the current queue:
[score-control paired sweep](experiment_results/basket_gpu_score_control_sweep_20261004.json),
[local component timeline](experiment_results/basket_gpu_session_components_10000_100_30_20261004.json),
[fresh target panel](experiment_results/basket_gpu_complete_fresh_10000_100_100_20261004.json),
[parallel global winner sweep](experiment_results/basket_gpu_global_winner_sweep_20261004.json).

The completed 3k post-reduction cycle gate is
[here](experiment_results/basket_gpu_complete_winner_3000_100_100_20261004.json).
The matching 10k/30-contact complete-cycle gate also passes every comparison:
GPU 39.502 s versus optimized Rust 17.776 s, including the final uncompressed
checkpoint, with 822720 accepted trades. It is
[recorded separately](experiment_results/basket_gpu_complete_winner_10000_100_30_20261004.json).
Neither panel qualifies mature 10000/100/100 or the 10-second acceptance budget.

Final gate for this overnight starting turn: **333 targeted tests pass, no
skips**, including live CUDA and retained Rust acceleration/production controls.
The full historical repository suite was not run. `git diff --check` passes and
the installed Rust DLL SHA256 is still
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.
All bounded measurement/test processes have exited. Only the verified hidden
power guard (actual PID 35740, venv launcher 27708), at Idle priority, is retained
until the overnight deadline. The next heartbeat should begin with queue item 6,
not repeat the now-completed market port or the negative dependency/grid sweep.

## 2026-10-04 Overnight: Independent Trade Accounting

Queue item 6 is implemented in the isolated CUDA session. One already selected
trade still has a serial quantity/ratio decision. Block 0 then updates disjoint
own/peer fields in parallel, retaining each float32 cast/add/subtract and the
serial per-trade float64 total-addition order. A block barrier precedes target,
observation and live-eligibility invalidation; the next cooperative grid barrier
still separates binding trades. This is not simultaneous economic clearing.

Five-repeat, matched 512-actor prefixes compare against the previous kernel
(SHA256 `bd0a75c98636f8b6a35835498b5cc76e9fbe813e48a85774414e8d897531f83c`):

| Mature source | Reference median seconds | Parallel accounting seconds | Reduction |
| --- | --- | --- | --- |
| 3000/100/100, c500 | 2.539305 | 2.480665 | 2.3% |
| 10000/100/30, c2000 | 2.675721 | 2.521922 | 5.7% |

Every paired trial is faster and every state/counter comparison is exact.
These modest local gains do not establish a whole-cycle advantage over Rust.
The reference ran first within each repeat; future sweeps now reverse variant
order on alternate repeats to reduce load/clock bias. The pre-accounting source
is preserved in `tmp/basket_session_before_parallel_commit_20261004.cu` for local
rollback/remeasurement. The [JSON sweep](experiment_results/basket_gpu_parallel_commit_sweep_20261004.json)
records source hashes, timings, counters and allocator cleanup.

Complete-cycle gates also pass every array, scalar, counter, snapshot and history:

| Source | GPU seconds | Optimized Rust seconds |
| --- | --- | --- |
| 3k/100/100, cycles 501-503 | 11.613 / 18.029 / 15.220 | 11.985 / 21.021 / 15.374 |
| 10k/100/30, cycle 2001 | 39.040 | 18.750 |

Normal reporting and a final uncompressed checkpoint are included, as in earlier
complete panels. Load/import/compile and parity-only exports are excluded.
Results: [3k gate](experiment_results/basket_gpu_complete_parallel_commit_3000_100_100_20261004.json)
and [10k/30 gate](experiment_results/basket_gpu_complete_parallel_commit_10000_100_30_20261004.json).
Unpaired whole-cycle changes are not a causal timing comparison, and the 10k
panel has only 30 contacts. Neither qualifies mature 10000/100/100 or 10 s/cycle.

Next independent trial: exact offer-major traversal of unsorted row candidates.
It can hoist own-stock and pair-forbidden checks outside the friend loop and
remove repeated integer division. The same total-order uint64 minimum must
cover every eligible candidate, with unchanged score/frontier/tie semantics.
Reduced active-lane occupancy may outweigh this benefit: use matched alternating
repeats and reject it if the gain is not convincing. Do not alter economic
heuristics or add a permanent variant to compensate.

Parallel-accounting final regression: **339 targeted tests pass, no skips**
(117.45 s). This adds six explicit float32 accounting-rounding fixtures with
zero, minimum-normal and large pre-existing totals, both deal types and bounded
64-thread launches. The complete historical suite was not run. The source after
indentation-only cleanup is SHA256
`4177f1d738786ccbb8fc890843bcdb8fe581e5bc98c168ba10d1b0ac4aa8588c`,
preserved as `tmp/basket_session_before_offer_major_20261004.cu` before the next
independent traversal experiment.

### Rejected Offer-Major Traversal

The unsorted offer-major loop preserves all candidate minima and passes 174
local/population/cycle tests. Nevertheless, five paired 512-actor repetitions
with reversed variant order on alternate repeats are consistently slower:
3k/100/100 medians 2.502450 s reference vs 3.052290 s trial (22.0% slower), and
10k/100/30 medians 2.556136 vs 2.876680 s (12.5% slower). Hoisting offer checks
does not compensate for distributing fewer active threads over a longer friend
loop. Restored the previous traversal exactly; no new economic/backend variant.
Keep the [negative JSON](experiment_results/basket_gpu_offer_major_sweep_20261004.json).

Next trial: parallelize only disjoint post-commit target/eligibility/frontier
invalidation across goods in block 0. Preserve exhaustion/replenishment and
first-trade dependency semantics with a block-wide changed-flag reduction and
one writer per good. Do not shorten a friend/product list or blacklist an
offer merely because a trade was rejected. Exact attempt traces and mature
whole-cycle parity remain mandatory before retaining it.

### Parallel Post-Commit Cache Trial

The new `invalidate_after_trade` assigns one lane per good's cache entries in
block 0. It refreshes only the selected dyad's two eligibility columns,
invalidates the same targets/observations, and uses a block-wide changed-flag
reduction for actual offer exhaustion. First-trade full resets, later static
dependencies, frontier resets, forbidden pairs and replenishment retain their
original predicates. A grid barrier still precedes the next chosen trade.

Five alternating-order 512-actor repetitions match every state/counter exactly:
3k/100/100 medians **2.523368 vs 2.071090 s** (17.9% reduction), 10k/100/30
**2.598899 vs 1.980208 s** (23.8%). The reference is the retained parallel-
accounting kernel, not the initial overnight version. Every paired trial is
faster. Evidence: [paired cache sweep](experiment_results/basket_gpu_parallel_invalidation_sweep_20261004.json).

174 local/population/cycle tests pass before additional directed cache tests.
Eight new fixtures trigger own-offer exhaustion, own-need replenishment, peer
acceptance reopening and peer-offer supply reopening together, with first/second
trades, 24/129 goods, both exhaustion modes and 64 threads. All 70 session tests
then pass. The first directed fixture accidentally used the default unknown-peer
TCE and 1/3 rounding buffer, so its assumed threshold crossings did not occur;
native/GPU outputs still matched. Explicit unit-test quotes/buffer now create
the intended crossings without changing any production parameter.

Complete mature cycles and the final regression suite are the remaining gate
before retaining this trial. Do not claim a cycle speedup from actor prefixes.

The cache trial also passes complete mature cycles, with every array, scalar,
counter, snapshot and history exactly equal to optimized Rust:

| Source | GPU seconds | Rust seconds |
| --- | --- | --- |
| 3k/100/100, cycles 501-503 | 9.846 / 15.286 / 12.754 | 12.418 / 20.259 / 14.871 |
| 10k/100/30, cycles 2001-2002 | 29.177 / 30.687 | 17.796 / 18.426 |

Normal reporting is included and only the last cycle includes an uncompressed
checkpoint. Import/compilation and parity-only export are excluded. Artifacts:
[3k complete cache gate](experiment_results/basket_gpu_complete_parallel_invalidation_3000_100_100_20261004.json),
[two-cycle 10k/30 gate](experiment_results/basket_gpu_complete_parallel_invalidation_10000_100_30_20261004.json).
This makes GPU somewhat faster in this small 3k panel, but it remains clearly
slower in the 10k/30 panel. Mature 10k/100/100 throughput is still unmeasured.
Do not extrapolate the first 3k cycle below 10 s into target acceptance.

The retained pre-next-experiment source is SHA256
`6dc027dfcf631b2c847bbb81c7f4291c2bc2573c3a6d0ddce0d6e965fc247184`,
backed up in `tmp/basket_session_after_parallel_invalidation_20261004.cu`.

Parallel invalidation final regression: **347 targeted tests pass, no skips**
(113.17 s). Retain it in the isolated prototype, not the installed Rust DLL.

### Exact Peer-Minimum Cache Trial

The next trial caches the exact eligible friend minimum for each (need, offer),
not a top-k subset. Scores remain frozen as in the protected session. Own-stock
and forbidden-pair predicates stay outside the peer-only cache. Changed peer
supply rows and acceptance columns invalidate the affected entries; row/column
intersections have one writer. Frontier decreases force rescans; increases can
reuse a minimum already above the frontier (or an empty result established at
a lower frontier). No eligible opportunity is discarded.

Initial cached scans still evaluate every friend. Entries are reused only
while their score, peer eligibility and frontier-range invariant remain valid.
Row/pair cache storage shares contiguous allocations while preserving the old
kernel pointer ABI, enabling controlled old/new kernel measurements on identical
inputs. The extra scratch at G=100 is 170000 bytes; no population/friend/goods
parameter changes. All caches reset on each new actor/session.

The first 182 session/population/cycle tests pass (25.52 s), including explicit
exhaustion/replenishment and reset tests. Paired-prefix and complete mature-cycle
gates remain necessary before retaining the trial. Restore just its kernel
changes plus cache-tail allocations if it is slower or cannot preserve parity.

The first broad pair-cache invalidation gives no convincing gain at 100 friends:
3k medians 2.032193 vs 2.023373 s, with two of five pairs slower. At 10k/30,
medians are 1.936034 vs 1.863792 s, a modest 3.7% reduction with variable pairs.
All parity comparisons pass. [Broad-cache sweep](experiment_results/basket_gpu_pair_cache_sweep_20261004.json).
Do not retain that broad invalidation alone on this evidence.

The follow-up uses the fact that exactly one peer's eligibility changed:
an added candidate updates a clean peer minimum directly; removing a candidate
only dirties the cache when that peer held the minimum. Other cached friends
stay valid. All candidate scores/frontier ranges remain unchanged; a genuinely
removed winner or lowered frontier still forces an exhaustive friend rescan.
Four new tests compare every clean pair minimum with a complete live G/F scan
after execution at 24/8, 100/30, 100/100 and 129/12. All 186 targeted local/
population/cycle tests pass (27.65 s). Further paired measurements and mature
whole-cycle gates are pending, not a production promotion.

The incremental follow-up still fails the repeatability/usefulness gate:
3k/100/100 medians **2.025899 vs 2.164982 s** (6.9% slower; every pair slower).
10k/100/30 medians are **1.967076 vs 1.924467 s**, only 2.2% faster with two
of five pairs slower. All state/counter comparisons remain exact. Saved the
[incremental-cache JSON](experiment_results/basket_gpu_incremental_pair_cache_sweep_20261004.json),
then removed the pair-cache tails/helpers and their four cache-only invariant
tests. Rejected source/wrapper are preserved locally as
`tmp/basket_session_rejected_incremental_pair_cache_20261004.cu` and
`tmp/basket_gpu_session_rejected_pair_cache_20261004.py`. Do not restore either
as a permanent variant. Retained exhaustion/replenishment and rounding tests.

Restored kernel SHA256 is exactly
`6dc027dfcf631b2c847bbb81c7f4291c2bc2573c3a6d0ddce0d6e965fc247184`.
The installed Rust binary is still
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.
Next measure kernel-dispatch time separately from compact readback/host gaps,
then prioritize bounded device-side orchestration if that evidence supports it.
All explicit population/goods/friends parameters and economic ordering remain
unchanged. No long economy, dashboard, installation or GitHub push was started.

### Kernel Dispatch Versus Host Boundary Profile

Optional CUDA events now bracket individual search-kernel dispatches before
the compact control readback. Normal execution does not allocate these events.
183 local/population/cycle tests pass; the timing test is observational, and
profiled population output matches every native state/counter as before.

The normal-reset all-actor 10k/100/30 panel with 64 sampled actors/128 sampled
sessions remains exact. Actor phases take 29.096 s on GPU versus optimized
Rust events 17.471 s. This is **not** a complete cycle: market close, reporting,
checkpoints and import/export are excluded. Its [profile JSON](experiment_results/basket_gpu_kernel_dispatch_profile_10000_100_30_20261004.json)
records 822720 accepted trades and the retained kernel hash.

Sampled exchange timeline: packing 0.008502 s, scoring 0.009588 s, search
0.149400 s, publication 0.014934 s. The 142 bounded search launches account
for 0.133293 s in the tighter CUDA-event dispatch intervals, about 89% of
the search interval. Those intervals exclude control readback/host post-return,
but still include enqueue gaps and are **not pure GPU busy time**. The broader
sample includes profiling overhead and is not a causal speedup measurement.

Most remaining exchange cost is still inside/around the ordered search kernel;
removing compact host returns alone cannot reasonably supply the missing 2-3x.
Next heartbeat: profile/optimize the inner-loop row selection, cooperative
barriers and serial quantity planning independently, then consider bounded
device-side actor orchestration. Do not blindly repeat the rejected full-row
offer traversal, peer caches, old warp-row/minimum or old launch-grid sweeps.
A changed bottleneck can justify a new measured experiment, not an assumption.

Final gate for this heartbeat: **348 targeted tests pass, no skips** (113.17 s).
The full historical suite was not run. The retained kernel remains
`6dc027dfcf631b2c847bbb81c7f4291c2bc2573c3a6d0ddce0d6e965fc247184`;
installed Rust DLL remains the protected `5a285179...28669ec`. `git diff --check`
passes. All heavy test/measurement jobs exited; only the verified bounded hidden
awake helper (actual PID 35740, launcher 27708, both Idle) remains active.
As of 2026-10-04 20:57 UTC, continue this one overnight window, ending at
2026-10-05 06:00 UTC. Do not stop the helper or pause early merely because this
heartbeat's bounded work finished; do both at the specified morning deadline.

### Inner Search Critical Path, 2026-10-04 Overnight

`scripts/profile_basket_gpu_inner.py` compiles a separate instrumented source,
leaving the normal kernel/ABI untouched. It places `globaltimer` counters after
the bounded trace prefix. Timer reads observe block-leader wall time, including
preemption/waits and instrumentation overhead, not hardware-exclusive busy time.
NVIDIA describes this as a target-specific diagnostic register, not a portable
simulation clock: [PTX special-register documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-globaltimer-globaltimer-lo-globaltimer-hi).

The exact, normal-reset ascending 512-actor 10k/100/30 prefix records 75173
attempts, 59528 accepted trades and 76197 search iterations. In the
[row profile](experiment_results/basket_gpu_inner_row_profile_10000_100_30_20261004.json),
the instrumented actor prefix takes 1.830 s. Critical-path timers total 1.520 s:
row search/grid wait 0.926 s (61%); quantity planning 0.283 s (19%);
accounting 0.142 s; cache invalidation 0.065 s; commit-grid wait 0.055 s;
global winner 0.040 s; initialization 0.009 s. Overlapping per-block row sums
are deliberately reported separately: observation 0.970 s, targets 1.130 s,
candidate scan/reduction 5.156 s across 1689220 dirty-row visits. These sums
cannot be added to the critical path or extrapolated as whole-cycle time.
All arrays/counters/cycle/history match Rust. The earlier simpler
[critical-path profile](experiment_results/basket_gpu_inner_profile_10000_100_30_20261004.json)
agrees on the dominant stages. No market close/reporting/checkpoint is included.

The newly measured row bottleneck justified rechecking two small exact trials,
but neither clears the usefulness/repeatability gate:

- Warp-shuffle row reduction: 183 targeted session/population/cycle tests pass.
  Five alternating-order pairs give medians 2.025836 vs 2.000483 s for
  3k/100/100 and 1.929058 vs 1.888798 s for 10k/100/30, with a slower pair in
  each panel and only 1.3%/2.1% median gains. Reverted, rather than retaining
  another low-signal variant. [JSON](experiment_results/basket_gpu_row_reduce_sweep_20261004.json).
- Uniform zero-maximum row bypass: same 183 tests pass. Medians are
  2.087814 vs 2.040425 s and 1.962476 vs 1.925588 s, with two slower pairs in
  the former and one in the latter. Reverted as another 1.9-2.3% noisy trial.
  [JSON](experiment_results/basket_gpu_empty_row_sweep_20261004.json).

Neither trial changes economic ordering, removes an available alternative or
qualifies the mature 10k/100/100 target. Rejected local source backups use
`tmp/basket_session_rejected_row_reduce_20261004.cu` and
`tmp/basket_session_rejected_empty_row_20261004.cu`.

Next independent experiment prepares each need row's unchanged winning quote
in parallel with other rows. It caches only immutable private-price/TCE-derived
ratio and accounting values by the full candidate key. Live quantities,
eligibility, maximum need, rounding, and binding trade order remain unchanged;
the existing warp-row diagnostic keeps its original direct calculation.
The quote tail is 56 bytes per good and reset at each session. Initial 183
targeted tests pass; paired benefit and mature whole-cycle gates are pending.

The quote preparation trial also failed the benefit gate: five alternating
pairs give medians 2.012476 vs 2.007322 s (3k) and 1.954084 vs 1.929100 s
(10k), with two slower pairs in each panel. All state comparisons pass, but
0.3%/1.3% is not useful enough to keep its extra barriers/cache. Removed the
56-byte-per-good tail/helper. [Quote sweep JSON](experiment_results/basket_gpu_quote_preparation_sweep_20261004.json).
Local rejected backups are `tmp/basket_session_rejected_quote_preparation_20261004.cu`
and `tmp/basket_gpu_session_rejected_quote_preparation_20261004.py`.
The raw CUDA file is restored exactly to `6dc027df...fc247184`.

An independent compiler-only trial specializes unchanged G/F array dimensions,
allowing constant-stride/index arithmetic without changing floating point rules
or any choice set. Five alternating pairs give medians 2.028781 vs 1.968277 s
(3k, 3.0%) and 1.981965 vs 1.891843 s (10k, 4.5%); every 3k pair and four of
five 10k pairs improve, with the remaining difference only 0.6% slower.
All exact comparisons pass. [Dimension sweep JSON](experiment_results/basket_gpu_constant_dimensions_sweep_20261004.json).
The session constructor now compiles its own actual dimensions, keeping the
same runtime ABI and reset dimension validation. No dimension is inferred or
reduced. Hashes cover the expanded compilation source (so G/F-specific hashes
differ); `file_source_hash` separately covers the raw CUDA file. 184 targeted
tests pass (37.22 s), including generic 24/8, 100/30, 100/100, 129/12 and
sorted/warp/rounding/subnormal/empty/reuse gates. Mature complete-cycle benefit
and the broader regression suite are the next acceptance checks.

The mature complete-cycle gate remains exact after specialization, including
all arrays/counters/market scalars/snapshots/history and final uncompressed
checkpoint I/O:

- [3k/100/100, cycles 501-503](experiment_results/basket_gpu_complete_specialized_3000_100_100_20261004.json):
  GPU 9.452904 / 14.463217 / 12.277028 s; Rust
  12.756163 / 20.167064 / 14.384562 s. Compiled session hash
  `78299410b236db255399331213d3388b68da0bf9405c6c2caa044e04f575a967`.
- [10k/100/30, cycles 2001-2002](experiment_results/basket_gpu_complete_specialized_10000_100_30_20261004.json):
  GPU 28.990742 / 29.125037 s; Rust 17.757266 / 18.778088 s.
  Compiled session hash
  `f9d262c8f63d4aae48d7e5c8b070cc453118deb5dbdfaf44a77d7e7efcdd59b5`.

These are small complete-cycle panels, not paired causal estimates for the
compiler change and not the mature 10k/100/100 target. Keep the modest,
low-complexity specialization based on its paired prefix signal and exact
gates; Rust remains production because GPU still loses at 10k/100/30.
Compilation/load/import/parity-only exports remain outside these timings.
The installed DLL remains `5a285179...28669ec`; no production dispatch,
heuristic, goods/friend count, installation, long run or GitHub operation changed.

Next safe independent trials: avoid repeated runtime quotient/remainder work
without changing the coalesced candidate traversal; share the actor's exact
ascending-order purchase/inflow budget reduction across need rows if the
per-row target profile justifies its update cost. Live budget updates must be
visible before the next search, with no incremental rounding approximation.
Consider exact hierarchical bounds only with a new measured bottleneck and
exhaustive candidate oracle; do not restore rejected peer caches by default.
Host-only orchestration cannot plausibly supply the remaining 2-3x alone.

End-of-heartbeat gate: **349 targeted tests pass, no skips** (110.62 s);
the full historical suite was not run. `git diff --check` passes. The specialized
[inner profile](experiment_results/basket_gpu_inner_specialized_profile_10000_100_30_20261004.json)
also matches every Rust array/counter and preserves 75173/59528 attempts/trades.
Its critical path still favors row-search work, with 0.903 s search/wait versus
0.278 s quantity planning. Profiling remains diagnostic, not a speed claim.
All heavy test/measurement jobs exited. Only this overnight window's bounded
Idle awake helper remains active (actual 35740, launcher 27708), with expiry
2026-10-05 06:00 UTC. At 2026-10-04 21:32 UTC, continue the next heartbeat with
the independent exact indexing/shared-budget trials; do not pause the overnight
automation or stop the helper before the requested morning deadline.

### Exact Indexing And Necessary Pair Sparsity Trials

The next overnight heartbeat checks unchanged coalesced index progression.
193 local/population/cycle tests pass (38.72 s), including nine added small/
non-power dimensions (3/17/257 goods, 64/128/256 threads). Five alternating
[paired sweeps](experiment_results/basket_gpu_index_increment_sweep_20261004.json)
give medians 2.018971 vs 2.011656 s (3k) and 1.891632 vs 1.895901 s (10k),
with slower pairs. Reverted the carry-based quotient/remainder progression;
the compiler specialization remains. Kept the generic dimension regression
tests, not a second computational variant.

Sharing the exact ascending f64 purchase/inflow budget sum across all need
rows also matches Rust. 197 targeted tests pass (41.46 s), including four
live-budget/cache-boundary tests with mixed f32 magnitudes/subnormals. However,
its serial post-commit update loses to parallel per-row work: medians
2.005743 vs 2.043190 s (3k) and 1.907437 vs 2.045464 s (10k), slower in four/
five pairs. Removed the scalar arena/helper and its four cache-only tests.
[Shared-budget JSON](experiment_results/basket_gpu_shared_budget_sweep_20261004.json).
Local rejected source/wrapper backups end in `rejected_shared_budget_20261004`.
The raw CUDA source was again restored exactly to `6dc027df...fc247184`.

Offline, read-only [necessary-mask density](experiment_results/basket_necessary_masks_20261004.json)
reveals a more useful representation opportunity. Completed checkpoint stocks
give own/supply densities about 90%/85%, so compacting those alone is unlikely
to help. In contrast, common own-offer AND peer-acceptance pairs occupy only
**6.10%** of the 3k/100/100 rectangle and **10.38%** of 10k/100/30. This is an
observer's checkpoint diagnostic, not new information supplied to agents and
not a speed forecast. Other need-specific/score/frontier/forbidden filters are
still required. `scripts/diagnose_basket_candidate_masks.py` reproduces it.

Two full-rebuild representations preserve exact parity but do not pass the
benefit gate:

- [Bitmap sweep](experiment_results/basket_gpu_common_bitmap_sweep_20261004.json):
  medians 2.010176 vs 1.946753 s (3k), but 1.878009 vs 1.930856 s (10k).
  Rebuilding FG bits and sparse bit-walk overhead erase the cross-panel gain.
- [Flat-list rebuild sweep](experiment_results/basket_gpu_common_list_sweep_20261004.json):
  1.989019 vs 2.075791 s (3k) and 1.902086 vs 1.978992 s (10k). Rebuilding
  the entire list after every accepted trade is slower; five of five 3k pairs
  lose. 203 targeted tests pass (41.32 s), including membership/partial-word/
  dense/sparse and explicit exhaustion/replenishment crossings.

The incremental follow-up stores the full currently eligible common pair list
and its inverse positions (about 80 KB at G=F=100). Every accepted trade can
change only the need/offer columns of own and peer acceptance masks. All 2F
entries in those columns are checked in parallel; only actual membership
changes are applied by one lane with swap-last removals or appends. Replenished
offers/acceptance are reinstated immediately. The exact integer score/slot
minimum is independent of list order, so integer compaction atomics do not
change tie handling or floating-point accounting. Initial 203 targeted tests
pass (41.37 s), including exact inverse-position invariants after live commits.
This is not top-k pruning: no eligible
alternative, good, friend, quantity calculation, actor ordering or observation
scope is removed or changed.

The [five-pair incremental-list sweep](experiment_results/basket_gpu_incremental_common_list_sweep_20261004.json)
passes the usefulness gate: all five alternating-order pairs improve in both
panels, with exact state/counter/history comparisons. Prefix medians fall from
2.046636 to 1.641139 s (3k/100/100, 19.8%) and 1.945658 to 1.706588 s
(10k/100/30, 12.3%). These are 512-actor, normal-reset, all-phase prefixes,
not full-cycle timings; both reference and candidate use actual-dimension
compiler specialization. Retain the incremental representation, not the slower
full-rebuild variants. Raw CUDA SHA256 is
`ed03b54395da4dc499e19c19489fdeb1cd3d2f79b99e3b5f08490e1263f61db9`.

The corresponding complete-cycle gates include normal reporting and a final
uncompressed checkpoint, excluding compilation/load and parity-only exports:

- [3k/100/100, cycles 501-503](experiment_results/basket_gpu_complete_incremental_common_3000_100_100_20261004.json):
  GPU 7.843892 / 11.427530 / 9.356817 s versus Rust
  11.832980 / 19.265258 / 13.648232 s.
- [10k/100/30, cycles 2001-2002](experiment_results/basket_gpu_complete_incremental_common_10000_100_30_20261004.json):
  GPU 24.278764 / 24.669424 s versus Rust 17.298496 / 18.433412 s.

All arrays, counters, common-market scalars, metrics and history match exactly.
The complete-cycle panels are small and are not paired causal estimates for
the representation change. GPU still loses to Rust in the mature 10k/100/30
panel, and no mature 10k/100/100 qualification or long-run phenomenon claim is
made. Broader tests and a new observational bottleneck profile follow.

The incremental-list regression gate completes with **368 targeted tests,
no skips** (110.00 s); the full historical suite is not run. The refreshed
[10k inner profile](experiment_results/basket_gpu_inner_incremental_common_profile_10000_100_30_20261004.json)
matches every Rust array/counter and the same 75173/59528 attempts/trades.
Critical row search/wait falls from 0.903 to 0.677 s, and overlapping
candidate-scan/reduction totals fall from 4.917 to 1.808 s. These separate runs
are bottleneck observations, not paired timing estimates. Quantity planning
still takes 0.280 s; common-list maintenance is 0.047 s. Overlapping sums
are not additive with the critical path, and no market/report/checkpoint work
is included. The changed scan/reduction balance justifies one new paired check
of integer warp minima (previously rejected before the sparse representation),
without altering floating-point reductions, score ties or economic scheduling.
The sweep tool now exposes a recorded 64/128/256-thread launch parameter;
that is a computational launch diagnostic, not a change to active friends.

The [sparse-row shuffle recheck](experiment_results/basket_gpu_sparse_row_reduce_sweep_20261004.json)
still fails the usefulness gate despite exact parity and 203 targeted tests
(43.00 s): median 3k time is 1.641502 vs 1.654530 s, and 10k is
1.726113 vs 1.704175 s. Several pairs lose and a 1.3% gain in only one
panel is insufficient. Saved the negative source as
`tmp/basket_session_rejected_sparse_row_reduce_20261004.cu`.

A separate integer-only trial uses native unsigned warp min instructions
(SM80+) for the high score word, then the low canonical slot among matching
scores. Older architectures retain the shuffle implementation. Both row and
global winner reductions remain exact lexicographic 64-bit minima. 212
targeted tests pass (25.05 s), including nine direct integer-key tests for
random/equal-score/all-invalid sets and warp boundaries at 64/128/256 threads.
The direct tests initially tried the inaccessible default CuPy user cache;
their fixture now uses the same writable workspace cache as the GPU owner.
That was test setup, not an economic/state mismatch. Paired benefit is pending.

The [native integer-min sweep](experiment_results/basket_gpu_native_integer_min_sweep_20261004.json)
gives median prefix times 1.649749 vs 1.594735 s (3k, 3.3%) and
1.765627 vs 1.649123 s (10k, 6.6%). Four/five 3k pairs and all five 10k
pairs improve, with every state/counter comparison exact. This differs from
the unconvincing shuffle-only recheck: unsigned hardware reductions also
shorten the canonical global-winner operation. Raw CUDA hash is
`34a8c2c2d7c63e4ebbe74f8bde26a89a7f195ea9c321aad1b416fdc74ac87899`.
Direct minimum tests additionally force the older-architecture fallback so
both implementations are exercised on the available device.

The [mature 10k/100/30 whole-cycle gate](experiment_results/basket_gpu_complete_native_integer_min_10000_100_30_20261004.json)
preserves exact arrays/counters/scalars/snapshots/history at cycles 2001-2002:
GPU 24.019067 / 23.795678 s, Rust 17.457165 / 18.161755 s, including
normal reporting and final checkpoint. These are small panels, not causal
speed estimates or the 100-friend target. Rust remains production.

The [3k/100/100 complete-cycle follow-up](experiment_results/basket_gpu_complete_native_integer_min_3000_100_100_20261004.json)
is also exact at cycles 501-503: GPU 7.594584 / 11.179423 / 9.440128 s
versus Rust 13.131200 / 20.253366 / 14.615058 s, including normal reports
and final checkpoint. Retain the native integer minimum based on paired
evidence, not a causal claim from these separate complete-cycle trials.
Compiled session hashes are `a48c6de1...d78f8b66` (G100/F100) and
`dbf71f4b...47ace259` (G100/F30); the artifacts contain full hashes.

The separately labeled [fresh 10000/100/100 gate](experiment_results/basket_gpu_complete_native_integer_min_fresh_10000_100_100_20261004.json)
also matches all arrays/counters/scalars/metrics/history exactly. Cycles 1-3
take GPU 9.414182 / 12.109747 / 13.710887 s versus Rust
4.475420 / 5.109162 / 6.234644 s, with all 100 goods/friends active and
normal reporting, but no checkpoint I/O. Cycle 1 has **zero trades**; the
following cycles are still early development, not a mature target gate.
The 10-second whole-cycle goal is not met. State remains 1.357 GB before
scratch/pool/context; VRAM capacity is not the measured limiting factor.
Do not turn these short panels into a thousands-of-cycles duration forecast.

Final native-min regression gate: **386 targeted tests pass, no skips**
(112.82 s), including forced shuffle fallback, common-list inverses,
replenishment/exhaustion, sorted/warp diagnostics, subnormal history, NaN
failure control and complete-cycle resume. The full historical suite is not
run. The protected production DLL remains `5a285179...28669ec`.
Next independent experiment should specialize the exhaustive scorer's actual
G/F strides, with a matched generic-score control and unchanged f32 operation
order/error guard. This can remove runtime division/index work without
discarding any option, and needs paired benefit before retention. If it does
not help, reject it and return to selected-trade quantity/row synchronization
profiling or a bounded launch-geometry experiment, not economic clearing.

The final [128-actor all-phase gate in three mature checkpoints](experiment_results/basket_gpu_native_integer_min_mature_prefixes_20261004.json)
also matches every array/counter/cycle/history (3k/100/100 cycle 500,
3k/100/30 cycle 5000 and 10k/100/30 cycle 2000). This is a sampled ordered
stage gate, not a full-cycle or long-run claim. `git diff --check` passes.
All heavy jobs exited at 2026-10-04 22:35 UTC; only the bounded overnight Idle
awake helper remains (actual 35740, launcher 27708), with morning expiry
06:00 UTC. Continue the next heartbeat with independent computational trials;
do not stop the helper or pause the automation before the overnight deadline.

### Exhaustive Scorer Geometry And Reporting Boundary

The next heartbeat compiles the exhaustive scorer with its actual validated
G/F strides as constants. The runtime ABI, every score/error check and separate
f32 operations are unchanged. The generic multi-actor scorer is not changed.
Raw and compiled combined scorer/filter hashes are recorded separately; the
expanded hash includes the actual dimensions. 231 targeted resident/session/
population/cycle tests pass (24.10 s), including source-anchor/ABI validation.
The sweep has a `--reference-score-source` option and per-variant score hashes
so it compares generic and specialized scoring with identical session kernels,
ordered actors and full options. Paired usefulness is pending.

Code inspection also found an independent reporting cost: every cycle's six
monetary aggregates currently construct the full good-table diagnostics,
including local-liquidity/reserve/seller-reputation arrays they do not consume.
Several of those intermediates cover all N*F*G histories in f64. Separately
profile and compare an aggregate-only reporting calculation against the full
table oracle; keep table diagnostics available on demand. This is observer
work, not an agent heuristic or relaxation of private-information boundaries.
Do not remove a metric actually used in the six aggregates, change its sum
order/dtype, or label actor-only improvements as whole-cycle gains.

The [constant scorer-dimension sweep](experiment_results/basket_gpu_constant_score_dimensions_sweep_20261004.json)
does not justify retaining that compiler trial. Five alternating prefixes give
medians 1.599699 vs 1.573644 s (3k) and 1.695370 vs 1.658103 s (10k), only
1.6%/2.2%, with two slower pairs in each panel. Exact parity is insufficient
without useful repeatable benefit. Removed the helper/constructor option and
its source-only test, retaining the negative source in
`tmp/basket_gpu_resident_rejected_constant_score_dims_20261004.py` and the generic
score-source control in the sweep tool. The exhaustive scorer is unchanged.

The [read-only aggregate reporting sweep](experiment_results/monetary_aggregate_reporting_sweep_20261004.json)
is more convincing: every paired trial improves in both mature panels. Median
six-aggregate time is 0.866709 vs 0.226673 s (3k/100/100) and
1.165322 vs 0.278869 s (10k/100/30), with exact six floats and unchanged state
array hashes. These are CPU reporting-component timings, not GPU/cycle gains.
`compute_monetary_aggregates` now skips only unused local table diagnostics and
the purity field that depends on them. Default good snapshots retain the full
table. Circulation histories, score formulas, reduction dtypes/order and all
six outputs are unchanged. Six randomized/empty/EPS/subnormal oracle tests
compare every shared array and aggregate to the full-table calculation, and
forbid calling the unused local diagnostic routine from cycle reporting.
63 analytics/complete-GPU-cycle tests pass (6.94 s); complete mature cycle
follow-ups and the broader targeted suite remain to be run before closing
this reporting change. This observational optimization also benefits Rust's
normal Python reporting boundary, without replacing the production DLL.

Complete-cycle follow-ups preserve exact arrays/counters/market scalars/
snapshots/history with the compact reporting calculation:

- [3k/100/100 cycles 501-503](experiment_results/basket_gpu_complete_reporting_fastpath_3000_100_100_20261004.json):
  GPU 7.154561 / 10.534476 / 8.768300 s, Rust
  11.649398 / 19.117631 / 14.560083 s.
- [10k/100/30 cycles 2001-2002](experiment_results/basket_gpu_complete_reporting_fastpath_10000_100_30_20261004.json):
  GPU 22.918207 / 23.849011 s, Rust 18.313868 / 17.949771 s.

Normal reporting and the final uncompressed checkpoint are included. These
small separate panels are parity gates, not causal estimates of reporting
speedup or mature 10k/100/100 qualification. Future cycle artifacts also record
the reporting Python source hashes, separately from CUDA/native hashes.

The [sparse-representation thread-size sweep](experiment_results/basket_gpu_sparse_threads_sweep_20261004.json)
rejects smaller default launch sizes. Five alternating paired prefixes match
Rust for 64/128/256 threads, but 3k medians are 1.665080 / 1.702830 /
1.890170 s (256/128/64), and 10k medians 1.723036 / 1.751695 /
1.797811 s. Keep 256. The sweep can now compare sizes within one run using
`--thread-choices`; this does not reduce active friends or options.

A [refreshed inner profile](experiment_results/basket_gpu_inner_native_min_profile_10000_100_30_20261004.json)
matches Rust on 512 ordered actors: 1.574149 s, 75173 attempts/59528 trades.
Critical block-0 row/search waits are 0.644913 s, selected-trade quantity
planning 0.281209 s, accounting 0.135754 s, invalidation 0.060925 s and
incremental common-list refresh 0.046747 s. Overlapping row-block timings
remain non-additive. This motivates a bounded trial computing just the two
independent f64 ratio quotients together, preserving peer-then-own addition,
all quantity conditions and one serial chosen commit. The preceding raw source
is `tmp/basket_session_before_parallel_ratio_20261004.cu`; usefulness is pending.

The [two-lane ratio trial](experiment_results/basket_gpu_parallel_ratio_sweep_20261004.json)
matches Rust and passes 221 targeted tests (40.75 s), but is rejected: medians
1.635234 vs 1.644848 s (3k) and 1.701250 vs 1.722544 s (10k) are slower
and several pairs lose. The negative raw source is
`tmp/basket_session_rejected_parallel_ratio_20261004.cu`; serial quote arithmetic
is restored. Do not retain additional economic or arithmetic variants.

The next independent trial moves only per-friend observation widening into the
existing parallel shared-memory preload. The ascending f64 sum, known-contact
predicate and subnormal-positive widening formula are unchanged. Double shared
arrays replace floats so the serial lane no longer performs each conversion/
bit check. This is not a parallel floating-point reduction or approximation.

The [parallel observation-widening sweep](experiment_results/basket_gpu_parallel_observation_widening_sweep_20261004.json)
improves every paired trial in both panels: prefix medians 1.644753 vs
1.401289 s (3k, 14.8% reduction), and 1.697889 vs 1.535771 s
(10k, 9.5%). Every array/counter/cycle/history remains exact; 221 targeted
session/population/cycle tests pass (41.29 s) before adding direct ordered-cache
regressions. Retain this trial provisionally pending complete mature cycles,
three-checkpoint stage gates and broader targeted tests. It changes conversion
placement, not the economic choice set, f64 summation order or local visibility.

The complete-cycle checks with observation widening preserve every array,
counter, market scalar, snapshot and history entry:

- [3k/100/100 cycles 501-503](experiment_results/basket_gpu_complete_observation_widening_3000_100_100_20261004.json):
  GPU 5.968285 / 8.899659 / 7.519794 s, Rust
  11.823337 / 19.698819 / 13.893004 s.
- [10k/100/30 cycles 2001-2002](experiment_results/basket_gpu_complete_observation_widening_10000_100_30_20261004.json):
  GPU 21.448304 / 22.063138 s, Rust 17.392728 / 18.059836 s.

Normal reporting and final uncompressed checkpoint I/O are included. They are
small parity panels, not a thousands-of-cycles estimate or mature 10k/100/100
qualification. The protected Rust DLL is unchanged. Six additional direct
cache tests cover 17/100 friends, unknown contacts, 64/128/256 threads, f32
subnormals and large magnitude differences whose exact ascending f64 order
matters. Raw source SHA256 is
`59b94821bfcac3192d936f038f822249bced9621157ac53d2fb953ccfaa5d7ca`.

Broader acceptance: **405 targeted tests pass, no skips** (123.92 s), including
the six new direct observation-cache regressions, all previous integer-min/
common-list/NaN/subnormal gates and the full-table reporting oracle. The full
historical suite is not run. The [128-actor all-phase check in three mature states](experiment_results/basket_gpu_observation_widening_mature_prefixes_20261004.json)
also matches all arrays/counters/cycle/history (3k/100/100 c500,
3k/100/30 c5000, 10k/100/30 c2000). These stage samples are not complete cycles.
Compiled session hashes are `6d1987a9...8f00c2a` (G100/F100) and
`b5fd41a0...593a7767` (G100/F30); full hashes are in the artifacts.
Retain parallel observation widening and compact reporting, leaving Rust's
protected production binary/dispatcher and the economic schedule unchanged.
A short fresh target-size gate remains separate from any mature-speed claim.

The [fresh all-active 10000/100/100 follow-up](experiment_results/basket_gpu_complete_observation_widening_fresh_10000_100_100_20261004.json)
matches all arrays/counters/scalars/snapshots/history on cycles 1-3:
GPU 6.872534 / 10.790968 / 13.927059 s, Rust
2.408902 / 3.421150 / 5.736164 s. Normal reporting and **final checkpoint I/O**
are included, unlike the previous native-min fresh panel that excluded I/O.
Cycle 1 has zero trades; cycles 2/3 accept 272746/340599 trades. This is still
early development, not mature 10k/100/100 qualification or a long-run forecast.
The 10-second whole-cycle target is not met. Do not use these early cycles as
evidence for mature-run welfare/monetary phenomena.

The [post-widening inner profile](experiment_results/basket_gpu_inner_observation_widening_profile_10000_100_30_20261004.json)
is exact on the same 512-actor prefix (1.498161 s): critical row/search wait
0.539631 s, quantity planning 0.280415 s, accounting 0.135376 s.
Overlapping observation/target/scan row totals are 0.680441 / 1.133088 /
1.212972 s and are not additive with the critical path. These individual
instrumented profiles explain placement, not the paired speedup estimate.

The two mature panels have different reserve profiles: 3k/100/100 has reserve
bias 0, whereas 10k/100/30 (and the fresh 10k/100/100 profile) has bias 0.5.
CUDA/Rust are matched within each panel, but cross-panel timings cannot isolate
population/contact scaling. Before another budget-cache trial, determine how
often the ordered budget sum actually runs. The rejected unconditional refresh
wasted work even when reserves were disabled. On-demand reuse is only justified
if that work is significant and exact invalidation/publication can be proven;
otherwise return to bounded device orchestration or remaining candidate-row
costs, without reviving economic clearing or cutting the choice set.

All heavy jobs completed by 2026-10-04 23:15 UTC. `git diff --check` passes;
the protected DLL hash is still `5a285179...28669ec`. Only this night's Idle
awake helper remains (35740, launcher 27708), expiring at 06:00 UTC. The next
heartbeat should inspect the latest tree/processes, instrument actual reserve-
budget frequency and select the next bounded exact computational trial. Keep
the automation active until the requested morning deadline, then stop only
this helper and pause the automation as instructed.

### Reserve Frequency And Graph Prolog Trial

The [target/budget frequency diagnostic](experiment_results/basket_gpu_target_budget_counts_20261004.json)
preserves exact state/counters in both normal-reset 512-actor panels. There are
2,111,636 / 1,764,393 target requests, but only 176,574 / 221,456 computations
after the existing exact cache. **Neither panel executes an ordered reserve
budget sum.** The 10k panel does perform 158,256 reserve norm checks. An
on-demand budget cache therefore cannot accelerate these prefixes; do not
add it or alter reserve eligibility to manufacture a performance benefit.
These sampled counters do not establish that reserves never operate later.
Instrumentation is a separate compilation, not normal economic inputs.

The [CUDA Graph prolog sweep](experiment_results/basket_gpu_graph_prolog_sweep_20261004.json)
captures only the unchanged gathering, quotes, exhaustive scoring and device
error-control initialization. One cached graph per actor re-reads live device
arrays at every session; both consumption and inventory sessions share it.
The cooperative trade/replan loop, immediate publication, private information
and actor order are unchanged. Profiling uses direct launches to preserve
the original pack/score boundaries. Host score validation remains an explicit
direct-launch control; graph mode requires device validation.

Five alternating paired 512-actor trials are exact. Median times are
1.380773 -> 1.316851 s (3k/100/100, 4.6% reduction, all five improve) and
1.605550 -> 1.498114 s (10k/100/30, 6.7%, four of five improve). Cold graph
capture is excluded and recorded separately. These are prefix gains, not
whole-cycle acceleration. At this stage graph replay was opt-in pending an
inclusive paired complete-cycle test. It was subsequently rejected below.

Complete-cycle correctness and memory checks with graph replay also pass:

- [3k/100/100 c501-503](experiment_results/basket_gpu_complete_graph_prolog_3000_100_100_20261004.json):
  GPU 5.957067 / 8.798621 / 7.524603 s; Rust
  10.734609 / 19.038966 / 13.066969 s.
- [10k/100/30 c2001-2002](experiment_results/basket_gpu_complete_graph_prolog_10000_100_30_20261004.json):
  GPU 21.654987 / 22.315220 s; Rust 17.010020 / 18.078830 s.
- [Fresh all-active 10k/100/100 c1-3](experiment_results/basket_gpu_complete_graph_prolog_fresh_10000_100_100_20261004.json):
  GPU 6.729278 / 10.530235 / 13.605282 s; Rust
  2.526664 / 3.497213 / 5.431352 s. The first cycle has no trades.

Every array/counter/scalar/snapshot/history entry is exact. Normal reporting
and final uncompressed checkpoint I/O are included; cold graph capture is
reported separately (0.15 s for 3k, 0.55-0.57 s for 10k). Capturing 10,000
graphs is associated with about 1.28 GB less driver-reported free memory,
outside the unchanged CuPy live pool. In fresh 10k/100/100, about 13.11 GB of
the 17.17 GB driver total remains free after the cycle. These observations
include context/driver allocations and are not an isolated graph-byte account.
No memory leak/growth appears across these short sequences; this is not a
long-run memory gate or mature 10k/100/100 performance qualification.

121 population/cycle tests pass (22.22 s), including graph live-price/history
refresh, unknown/direct reciprocal links, both deal types, narrow/wide
geometries, capture without economic mutation, invalid actor/host-control
rejection, score-failure-before-commit and multi-cycle/reporting parity.
The expanded no-state-transfer graph test and broader targeted gate remain
to be run. Separate complete-cycle timings above cannot estimate the graph
gain causally; run alternating direct/graph trials before deciding retention.

The inclusive five-pair, alternating-order comparisons reject graph prologs:

- [3k/100/100 c501](experiment_results/basket_gpu_complete_graph_prolog_paired_3000_100_100_20261004.json):
  direct median 6.042037 s, graph 6.043264 s (no benefit, two slower pairs).
- [10k/100/30 c2001](experiment_results/basket_gpu_complete_graph_prolog_paired_10000_100_30_20261004.json):
  direct median 21.441507 s, graph 21.182748 s (only 1.2%, two slower pairs).

These paired cycles include normal metrics/history but exclude checkpoint
I/O, matching both variants. Neither gain exceeds variation sufficiently to
justify per-actor graphs. Removed graph allocations/capture/launch selection
from the current owner and removed graph-only regression tests. The negative
control and test snapshots are saved in `tmp/*graph_prolog_20261004.py`.
`tmp/basket_gpu_population_rejected_graph_prolog_20261004.py` can be explicitly
loaded with `--reference-owner` by the two benchmark scripts; their default
direct path does not load it. An [eight-actor replay smoke](experiment_results/basket_gpu_graph_control_replay_smoke_20261004.json)
matches Rust in both modes after removal. This preserves reproducibility
without keeping another automatically selectable simulation variant.

The [extended target/ratio diagnostic](experiment_results/basket_gpu_target_ratio_counts_20261004.json)
also remains exact. A previous selected key repeats within the same need row
12,008 / 41,843 times (28.7%) in the 3k prefix, but only 4,164 / 75,173
(5.5%) in 10k. Quote ratios are session-constant, so a last-key cache could be
correct, but its target-panel opportunity is small relative to the remaining
critical path. Prioritize bounded device-side ordered actor orchestration
instead of introducing a weak speculative cache. No reserve/stock/price
heuristic has been changed by these measurements.

After removing graph selection, **405 targeted tests pass without skips**
(105.99 s). The [three mature-checkpoint 128-actor all-phase gate](experiment_results/basket_gpu_post_graph_rejection_mature_prefixes_20261004.json)
also passes all arrays/counters/cycle/history exactly (3k/100/100 c500,
3k/100/30 c5000 and 10k/100/30 c2000). The full historical suite is not run.
`git diff --check` passes; the protected Rust DLL remains
`5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.

Handoff for the next overnight chunk: the graph-only trial and budget/ratio
frequency diagnostics are concluded, with no new economic variant retained.
Implement the bounded ordered device actor driver described in the scaling
plan, rather than another small prolog graph or speculative reserve cache.
Start at one complete actor per cooperative launch; measure block residency,
dispatch duration, compiler spills and full-cycle overhead before increasing
the bounded actor batch. Source reuse must preserve original math and virtual
thread/slot ownership, not move agent preparation ahead of its turn. The
general scorer's original large grid may have better latency hiding than a
cooperative resident grid; treat fusion benefit as an experiment, not a promise.
At 2026-10-04 23:55 UTC only the bounded Idle awake helper remains after gates
(35740, launcher 27708); it expires at 06:00 UTC. Keep the automation/helper
until the requested morning deadline. No push, installation, production-DLL
replacement or long economy was started in this chunk.

### Bounded Ordered Device Driver: First Gates (2026-10-05)

The isolated `DeviceActorBasketPopulation` diagnostic now reuses the existing
CUDA source bodies for phases 0..4. Only kernel orchestration and independent
virtual work indices change. One normal actor's complete turn finishes before
the next actor begins, with local session scatter/publication before any
dependent phase. All goods/contact alternatives remain active. The production
dispatcher and protected Rust DLL are unchanged. There is no population-wide
baseline preparation, global clearing, new information or economic heuristic.

The source assembler validates function/index/slot anchors and records all six
input hashes and the resulting shader hash. Ordered f32/f64 reductions and the
canonical exhaustive score winner are unchanged. A compact five-int progress
return replaces individual host phase scheduling. Only `(actor,phase)` metadata
is uploaded between import/export; this is not a state synchronization. Every
launch remains bounded (initially one actor), with dispatch timing markers.
Invalid score control prevents that session's scatter/publication and invalidates
the owner. Full cycles inherit the existing reset/common-market/report boundary.

The first 15 tests pass, including arbitrary/repeated and partial phase schedules,
odd/wide shapes, both transparency modes, three complete small-engine cycles
with exact arrays/counters/scalars/reports/history, and score-failure handling.
Expanded batch/thread/subnormal/unknown-contact and transfer-audit gates are next.

The [three-pair, 128-actor pilot](experiment_results/basket_gpu_device_actor_pilot_20261005.json)
is exact against Rust on both mature checkpoints. Median direct/device-batch1
times are 0.291278/0.275181 s (3k/100/100, 5.5% reduction) and
0.442318/0.401088 s (10k/100/30, 9.3%). All three pairs improve. Observed
launch intervals are below 7 ms in these prefixes. The combined driver uses
143 registers/thread, 8,328 bytes static shared memory and no reported local
spill allocation. These observations do not bound worst future dispatches or
qualify larger batches under the Windows display-driver watchdog.

Pilot times include dispatch timing markers, but exclude import, compilation,
export, common market close, normal reports and checkpoint I/O. They are not
whole-cycle gains, mature 10k/100/100 qualification or long-run forecasts.
The driver is explicitly selected only by diagnostic scripts, not promoted to
the default owner. Next qualify batches 2/4, then alternating inclusive complete
cycles and all three mature stage gates before deciding retention.

The [first 512-actor expansion](experiment_results/basket_gpu_device_actor_batch_sweep_20261005.json)
stopped at the declared conservative 250 ms CUDA-event interval limit before
trying batches 2/4. Its first direct/device pair is exact but slightly slower
(1.222710/1.237815 s); no gain is inferred. CUDA events surrounding a host
launch include CPU enqueue gaps, so that interval alone cannot establish a
250 ms running kernel. Added separate entry/exit device `globaltimer` readings
to distinguish this, with a single aligned 40-byte control/timing readback.
The new observation includes device preemption but not host enqueue gaps; it
does not enter economic calculations. Keep both timing maxima in artifacts,
and apply the dispatch safety margin to the device interval before expanding
the batch. This is a safety diagnostic refinement, not permission to ignore
long device execution or to run an unbounded whole-cycle kernel.

The [device-timed expansion](experiment_results/basket_gpu_device_actor_timed_batch_sweep_20261005.json)
also stops at the margin: 0.251036 s measured inside the driver, versus
0.251056 s by CUDA events. Host enqueue gaps therefore do not explain this
sample, although device preemption remains included. The first paired prefix
is again exact but slower (1.209564/1.234749 s). This does not qualify larger
uninterrupted actor batches. Saved the pre-yield sources as explicit diagnostic
controls in `tmp/*actor_driver_unyielded_20261005.*`.

The next driver revision bounds the number of existing session chunks per
kernel as well as the number of ordered events. A session exceeding the chunk
budget yields without scattering, publishing or advancing to another actor.
The next kernel resumes its unchanged score keys, trace, masks and local state;
it does not regather, rescore or restart replan. Only after that session ends
does publication and the next phase/actor occur. This is an execution boundary,
not a cap on alternatives, attempts or economic work. Initial chunk budget is
four, with the existing default 128 attempts per chunk. Runtime timing is
observational only, and the duration gate remains required. Full parity and
paired complete-cycle speed remain unqualified at this point.

The [yielded five-pair 512-actor sweep](experiment_results/basket_gpu_device_actor_yielded_batch_sweep_20261005.json)
is exact in both panels. Median direct/batch1/batch2/batch4 times are
1.392646/1.276035/1.237773/1.236930 s at 3k/100/100 and
1.641230/1.426785/1.412466/1.413259 s at 10k/100/30. The first direct
pair in each panel is materially faster than subsequent direct repeats; do not
treat the median prefix reduction as a stable whole-cycle estimate. Batch2 and
batch4 are effectively tied, so use the smaller batch2 for complete-cycle gates.
Observed batch2 device intervals remain about 10-20 ms. Yielding restores the
resource footprint to 145 registers/thread with no reported local spill area.

The [three complete 3k/100/100 cycles](experiment_results/basket_gpu_complete_device_actor_3000_100_100_20261005.json)
are exact in arrays/counters/scalars/snapshots/history: GPU 6.242846/9.368600/
8.039531 s versus Rust 12.316021/21.324846/14.734598 s. Final uncompressed
checkpoint I/O is included. Driver memory is stable over this short sequence;
the maximum observed device interval is 67 ms, not a worst-state guarantee.
However, the [inclusive alternating five-pair c501 comparison](experiment_results/basket_gpu_complete_device_actor_paired_3000_100_100_20261005.json)
rejects promotion at this geometry: direct median 6.071260 s, device batch2
6.225692 s, **2.5% slower**, with four slower pairs. Normal reporting/history is
included and checkpoint I/O excluded in both variants. Prefix gains alone are
insufficient. The default resident owner remains unchanged.

The [two complete mature 10k/100/30 cycles](experiment_results/basket_gpu_complete_device_actor_10000_100_30_20261005.json)
also remain exact: GPU 20.773715/21.398363 s versus Rust 16.574427/17.914384 s,
including final uncompressed checkpoint I/O. This remains slower than Rust and
is not the all-active 10k/100/100 target. Its inclusive paired driver comparison
is completed below; no geometry-independent driver gain is established.

The [five-pair mature 10k/100/30 c2001 comparison](experiment_results/basket_gpu_complete_device_actor_paired_10000_100_30_20261005.json)
finds a small consistent inclusive benefit: direct median 21.384080 s versus
device batch2 20.679267 s, **3.3% reduction**, all five pairs improve. Normal
metrics/history are included and checkpoint I/O excluded in both variants.
This supports retaining the bounded driver only as an explicit computational
probe while improving it; it does not justify default selection at 3k/100/100,
where it loses, or extrapolation to mature 10k/100/100. It remains slower than
the protected Rust cycle in the 10k/100/30 panel and far from the 10-second
full-target milestone. No production dispatcher/DLL change or economy-wide
wave has been introduced. Expanded regression gates and fresh full-target
multi-cycle paired verification are next before further device changes.

After the yielded-driver changes, **438 targeted tests pass without skips**
(227.84 s), including the six wide 129-good/100-contact batch/thread/subnormal
gates and explicit chunk-budget resume tests. The [three mature 128-actor all-phase gate](experiment_results/basket_gpu_device_actor_mature_prefixes_20261005.json)
also matches all arrays/counters/cycle/history exactly with device batch2.
These selected actor prefixes are not whole cycles or mature full-target
qualification. Protected Rust DLL SHA256 remains unchanged. Fresh all-active
10k/100/100 paired complete cycles are in progress; default owner stays direct.

The [fresh all-active target paired gate](experiment_results/basket_gpu_complete_device_actor_paired_fresh_10000_100_100_20261005.json)
passes every array/counter/scalar/snapshot/history entry across cycles 1-3 in
all three alternating pairs. Per-cycle direct/device medians are
6.390228/5.933380 s, 10.679806/10.955469 s and 12.569086/13.092873 s.
The first cycle has no trades and improves; both trading cycles are slower in
every pair (median increases 2.6% and 4.2%). These warmed complete timings
include normal reporting/history, exclude checkpoint I/O, and do not qualify
mature target-scale or thousands-of-cycles speed. Keep direct GPU as default
and the bounded driver as an explicit source-preserving computational probe;
its small mature 10k/100/30 gain does not generalize to the target geometry.

Next priority is exact lazy score materialization, not another whole-actor
fusion or an economic wave. The fresh zero-trade cycle still spends over six
seconds, suggesting substantial work before trades/replan actually exist.
Measure the scoring/initialization interval and necessary-mask densities first.
Scores use a frozen session quote array, so an unmaterialized key can be
computed when its exact stock/supply/acceptance conditions first become true,
including replenishment. This must consider every feasible alternative, retain
the full canonical key, and never treat a temporarily unavailable offer as
permanently invalid. No approximate quotient, shortlist or heuristic is allowed.

The earlier zero-row bypass failed/was rejected; do not restore it blindly.
Current full scoring also detects NaN in unused candidates. Before any lazy
fast path, prove and test a conservative quote/role/transparency range that
guarantees finite intermediate f32 scores. Outside that range, execute the
unchanged exhaustive scorer and original failure-before-publication behavior.
For example, finite nonnegative prices below a conservative 1e20 bound, roles
0/10/11/12 and transparency in [0,1] have ample overflow margin with the
existing 1e-6 denominator floor; confirm each packed channel and every multiply
before accepting this proof. Use the unchanged scorer body for materialization.
Test unsafe finite extremes, Inf/NaN injection, float/subnormal boundaries,
replenishment, canonical ties and all mature/multi-cycle gates. Retain only a
paired inclusive benefit, not a cold zero-trade or actor-prefix improvement.

The previous compact observer source is saved as
`tmp/analytics_before_native_circulation_predicate_20261005.py`; the monetary
benchmark now accepts explicit `--reference-source` for matched old/new compact
timing. No observer arithmetic/dtype behavior has yet changed in this chunk.
That independent memory-copy trial remains available after the scoring test.

The [previous-compact replay smoke](experiment_results/monetary_previous_compact_replay_smoke_20261005.json)
matches all six floats and leaves state hashes unchanged. It validates the
explicit source-loading benchmark plumbing only: current and saved compact
functions are still identical, and one timing sample cannot establish a gain.

Handoff at approximately 2026-10-05 01:00 UTC: all measurements in this chunk
have completed. Only the bounded Idle awake helper remains (35740, launcher
27708), expiring at 06:00 UTC. Keep the requested automation/helper active until
that deadline. No production DLL/dispatcher replacement, push, installation,
power-plan modification or long economy was performed. Read the lazy-scoring
proof/gate plan above before another computational trial; do not extrapolate
the bounded driver's sparse-contact gain to the full target.

### 2026-10-05 01:11 UTC: Lazy Frozen Score Keys, Initial Gates

Added an explicit computational owner in `basket_gpu_lazy_scores.py`. Neither
the protected Rust DLL nor the ordinary direct GPU/default dispatch is changed.
The original scorer body is composed into the lazy helper; keys are immutable
within one session, and all currently eligible candidates are still examined.
Unknown keys in cache dependency checks are materialized before answering, so
the original dirty/frontier rules are preserved exactly rather than using a
conservative superset. Replenishment never leaves an unavailable-product flag
behind. Unsorted canonical reduction is required; sorted mode is explicitly
rejected before allocating anything.

The finite-intermediate proof gate checks the whole local packed array before
any binding work. Prices <= 1e20, roles {0,10,11,12}, TCE [0,1] imply both ratios
are <= about 1e26 and role-weighted intermediates < 3e28. Inputs outside this
proof range fall back to the original exhaustive scorer, not a clamp or a new
economic choice. Tests include unsafe finite extremes and inf-inf NaN in an
otherwise unused candidate; failure leaves the local economic state unchanged.
32 tests pass, including original-key materialization at zero/subnormal/1e20
bounds, unsafe fallback keys, per-attempt trace/commits, chunk=1, warp rows,
G129 and all F100 options. Three mature 128-actor gates pass all arrays,
counters and metadata, recorded in
`experiment_results/basket_gpu_lazy_score_mature_prefixes_20261005.json`.
These are partial actor panels, not complete cycles. Full-cycle alternating
paired measurement is now running, with normal metrics/history included.

#### Completed Lazy-Key Negative Results

`basket_gpu_complete_lazy_paired_3000_100_100_20261005.json`: five alternating
complete c501 pairs (normal reports/history, no checkpoint I/O) preserve every
array, counter, market scalar, snapshot and history. Median direct 6.080426 s,
lazy 8.671609 s: lazy is 42.6% slower and loses all five pairs. Do not promote it.
This shows that avoiding eager score arithmetic is not enough; doing division
and exact previously-unknown dependency checks in the cooperative session is
more expensive than the original massive parallel scoring kernel here.

The follow-up initially-eligible eager mask variant also preserves canonical
keys, future replenishment and exact dependency tests. 66 combined tests pass.
`basket_gpu_complete_masked_paired_3000_100_100_20261005.json` has three complete
c501 pairs: medians direct 6.250346 s / masked 8.945546 s, 43.1% slower, all
three pairs lose. Both trials remain explicit computational negative controls
only, never a default, production dispatcher or new economic mode. There is no
reason to spend a large target/multi-thousand-cycle run on either at present.
The protected generic exhaustive scorer/session are untouched.

#### Retained Compact Observer Memory Reduction

Cycle circulation only needs the >EPS predicate. Keep the two native history
tensors un-widened there, and compare to a one-element f64 array so input
promotion does not depend on NumPy's scalar rules. Full diagnostic tables retain
their existing float64 histories and arithmetic. 17 analytics tests pass,
including f32 rounding boundaries, subnormals and f64 thresholds just above or
below a representable f32 boundary. The exact metric definitions are unchanged.

`monetary_native_array_predicate_sweep_20261005.json`: five alternating pairs per
mature panel all preserve six aggregates and state hashes. Previous/current
compact medians: 3k/100/100 0.212927/0.105068 s; 3k/100/30 0.087132/0.053581 s;
10k/100/30 0.274106/0.159029 s. Every pair improves. This removes two full f64
allocations (480 MB total at 3k/100/100; 1.6 GB at 10k/100/100), but does not mean
the entire simulation doubles in speed. The earlier scalar-only sweep is also
recorded; prefer the array operand for portability. Protected Rust binary stays
unchanged and benefits from the same exact CPU observer path.

#### Cooperative Block Sweep: No New Default

`basket_gpu_optimized_block_sweep_20261005.json`: 512 ascending actor prefixes,
five paired repetitions with 76/48/32 blocks, all arrays/counters/metadata exact.
At 3k/100/100 medians are 1.364984/1.430721/1.487036 s. At 10k/100/30 they are
1.631437/1.625098/1.723352 s: the ~0.4% apparent 48-block gain loses three of
five pairs and is below variability. Keep 76 blocks on this device, not a new
automatic contact-count rule. Prefixes exclude reports, market close and I/O.

#### Exact Final-Price Root Trial, In Progress

The chosen-trade gain inputs me/them are exact widened f32 division results.
Their f64 square roots are used only via f32 casts in prices and via the >1
gain predicate. Direct correctly rounded f32 roots preserve those price casts:
the square of a f32 midpoint has <=50 significant bits, so a positive f32 input
cannot cause f64-to-f32 sqrt double rounding. Preserve the predicate on the
original input (>1), not the rounded f32 root: sqrtf(nextafter(1,+inf)) is 1.
The ratio, quantities, all other f64 roots and economic choice logic are intact.

`basket_gpu_gain_sqrt_exhaustive_noinline_20261005.json` checks all 1,241,106,500
positive f32 patterns from the original EPS through +infinity, counted also on
device, with a noinline f64-root oracle: zero cast or predicate mismatches.
Inputs below EPS clamp identically; separate unit cases cover negatives,
subnormals, infinities, NaN and the nextafter(1) gain boundary. 25 new quantity
tests and 17 analytics tests pass. Complete alternating-cycle timing is next;
this arithmetic identity is not by itself a performance/target acceptance.

Completed 3k c501 root-only pairs remain inconclusive:
`basket_gpu_complete_quantity_sqrt_paired_3000_100_100_20261005.json`, five pairs,
every full state/counter/scalar/report/history exact. Medians 5.944469 / 5.926506 s
(~0.3%), two pairs lose. Do not promote a general speed claim or new default.
The identity remains available for a heavier selected-quantity panel, not
already accepted as a useful speedup. The observer memory optimization is
identical in both controls.

The companion capacity shortcut skips cap/denominator only when available and
denominator are finite and cap>=available. Correctly rounded division by the
same positive denominator is monotone; preceding fmin caps only reduce quantity,
so the omitted cap cannot bind. Nonfinite inputs and potentially binding caps
keep the original operations and rejection order. A standalone extreme-double
and per-attempt/cycle gate passes; fresh complete 10k/100/100 paired c1-c3 timing,
reports and final checkpoint I/O are now in progress. This does not yet establish
target speed or maturity.

#### Compact Warp Rows: Negative Control

`basket_gpu_compact_warp_sweep_20261005.json` applies the complete common-pair
list to warp rows, caches exact friend-ordered observations, and preserves the
full integer canonical reduction. All 512-actor state/counter/metadata gates
are exact. Five matched trials reject reducing this to 1/4/8 blocks: at
3k/100/100 medians are about 1.373 s baseline vs 4.171/2.977/2.754 s; at
10k/100/30 about 1.660 s vs 2.726/2.363/2.255 s. All trial pairs lose. This
computational warp schedule is not promoted; no parallel economic agent turns,
global baseline barrier or old wave clearing were introduced. It reduces
useful row-parallel capacity more than it saves synchronization. Keep the
normal one-block-per-row/grid-sized kernel and use profiles for the next trial.

#### Completed Fresh Target Capacity Trial

`basket_gpu_complete_quantity_cap_paired_fresh_10000_100_100_20261005.json`:
three alternating repeats, three complete fresh cycles each, normal reports and
final uncompressed checkpoint I/O. All arrays, counters, market scalars,
snapshots and histories are exact. Direct/cap medians c1 6.382/6.080 s (zero
trades), c2 10.177/10.154 s, c3 12.909/12.871 s. Trading gains are only about
0.2-0.3%, with mixed pair results; do not promote. Accepted c2/c3 counts are
273394/319738. This config uses the 3k seed2009/reserve0 template, unlike the
older driver fresh panel's seed2021/reserve0.5 template. Their counts/timings
are not a controlled version comparison. Fresh c1-c3 cannot establish mature
or thousands-of-cycle throughput. The all-active 10-second target remains unmet.

#### Dispatch Profile and Narrow Transport Trial

`basket_gpu_host_dispatch_profile_3000_100_100_20261005.json` and
`basket_gpu_host_dispatch_profile_10000_100_30_20261005.json`: 512 contiguous
ascending actors/all phases, one observational repeat and 32 sampled actors.
All state/counter/metadata gates match. Total 1.236/1.419 s; ndarray.get own
time 1.039/1.239 s over 1142/1315 calls includes blocking GPU waits, not pure
CPU copy time. The remaining cProfile own-time envelope is roughly 0.18-0.20 s
(13-16%). Instrumentation distorts timings; do not add nested cumulative times
or infer an order-of-magnitude host-controller gain from these panels.

Sampled 64-session timeline packing/scoring/search/publication is
0.002189/0.002072/0.050680/0.005407 s at 3k, and
0.002784/0.001418/0.084979/0.006764 s at 10k. Tighter kernel-dispatch intervals
are 0.046093/0.078426 s but still include enqueue gaps. Most remaining exchange
cost is inside/around the session kernel. Prefixes exclude market closing,
reporting, checkpoint I/O and imports/exports.

The complete focused regression has 572 passing tests (244.66 s), no skips.
The next isolated `PinnedControlBasketPopulation` uses one 20-byte pinned host
buffer for blocking current-stream completion/error reads. Kernel arithmetic,
arguments and economic order remain identical; returned controls are copied
into independently owned snapshots. 16 new tests cover every attempt/commit,
reset/return aliasing, private streams, error invalidation and three complete
small cycles. Inclusive alternating complete-cycle benefit is not established
yet. The protected Rust binary and ordinary direct GPU default are unchanged.

#### Pinned Control: Inconclusive Complete-Cycle Result

`basket_gpu_complete_pinned_control_paired_3000_100_100_20261005.json`:
five alternating complete c501 pairs retain exact arrays/counters/scalars,
reports and history. Medians direct 5.958697 / pinned 5.885122 s (1.2%), but
two pairs lose, including a large outlier. This is below a convincing paired
benefit gate; no promotion and no 10-second target claim. The hook/factory only
enables an explicit transport diagnostic, not a new economic algorithm.

#### Speculative Row-Local Quantity Planning

The original grid barrier precedes a single winning quantity/price computation.
An isolated row-plan probe computes the SAME quantity operations concurrently
for every canonical row winner under unchanged local state/frozen quotes.
Only the original score/need-row winner binds; no agent, price or stock update
is parallelized across economic turns. Speculative target calculations write
private scratch budget flags. The authoritative target/budget caches change
only if/when the original selected row would have computed them. Rejected rows
never affect later eligibility or cache validity. Trace/counter/commit semantics
remain intact, including maximum<=0 stopping and exact rounding/rejection order.

`basket_gpu_row_plan_paired_prefixes_20261005.json`: five alternating 512-actor
prefixes in three mature panels are exact but do not justify quantity-only
promotion. Direct/trial medians are 1.377107/1.389561 s at 3k/100/100,
1.591898/1.621666 s at 3k/100/30, and 1.656375/1.659533 s at 10k/100/30.
Mixed pair results/slowdowns, no convincing benefit. The next bounded extension
also speculates the unchanged final price/commit arithmetic, still publishing
only the original winner. Test/measure it independently before rejecting or
retaining. No long economy is justified by a prefix. Extra trace-tail scratch
must not allow configured attempt capacity to grow on reset; this independent
buffer-capacity guard is now explicit in the base session.

The full price/commit extension also passes 51 focused cases, preserving every
native attempt, commit, tiny/subnormal history and three-cycle budget-sensitive
state. `basket_gpu_full_row_plan_paired_prefixes_20261005.json` nonetheless
rejects it: direct/full-row medians about 1.378/1.391 s (3k/100/100),
1.598/1.647 s (3k/100/30), 1.659/1.747 s (10k/100/30). Several pairs lose;
10k is 5.3% slower. Both forms remain computational negative controls only.
Do not turn this into a new agent wave or economic simultaneous optimization.

Next read-only audit counts how often the same frozen (need, friend, offer)
quote is selected again within one session. BUY/SELL and quote transparency
are not changed by commit accounting; a ratio/final-price cache is potentially
exact, but is worth attempting only if repeated winning keys are common enough.
Counts must reset per session and distinguish all ratio attempts from accepted
price computations. No state, quote or rank changes are part of the audit.
In parallel with this plan (not overlapping a measurement), prepare a bounded
natural all-active 10k/100/100 c4-c13 continuation, checking each whole cycle
against Rust. Use the proven fresh c3 checkpoint, not a tiled mature state.
This short correctness/profiling warmup is not a long economy or mature target
qualification; record normal reporting and final I/O separately/explicitly.

`basket_gpu_frozen_quote_reuse_audit_20261005.json` passes exact read-only state,
counter and metadata gates. In 512 normal-reset ascending actors, the mature
3k/100/100 panel has 12008 last-ratio hits / 41843 attempts (28.7%), and 11131
last-accepted-price hits / 37088 accepted (30.0%). The mature 10k/100/30 panel
has 4164/75173 (5.5%) and 2828/59528 (4.8%). Fresh target c3 has 793/28008
(2.8%) and 786/26908 (2.9%). Two audit tests independently count synthetic
rejection/interleaving events and preserve three complete small cycles. These
are reuse opportunities, not measured speedups or agent/global information.

An explicit frozen-quote cache trial now memoizes one last ratio key and one
last accepted final-price key per need. Arithmetic on a miss is the ORIGINAL
separate-f32/f64 sequence. Ratio remains f64; mp/ms/fp/fs are already exact
widened f32 intrinsic outputs, and gain flags preserve the unrounded roots.
Only immutable BUY/SELL and frozen dyadic quote transparency enter these values.
Stock, quantity caps, targets, rejection flags and ranking remain live. Reset
keys on every new session; never share across actors/stages. The assembler
verifies the unchanged binding-accounting body by hash, refusing future price
mutation until its invariance is reviewed. No default or speed claim yet;
focused and paired inclusive tests are required after the target warmup exits.

#### Natural All-Active Target Warmup, Completed

`basket_gpu_natural_target_cycles4_13_20261005.json`: the direct unchanged GPU
owner continues the proven 10k/100/100 fresh c3 state through ten MORE complete
cycles. Every cycle matches Rust in all arrays, counters, market scalars,
reports and history; final GPU/Rust uncompressed checkpoints match as well.
All 100 goods/100 friend slots remain active. GPU c4-c13 seconds are
13.750,14.334,10.150,12.598,20.405,26.311,27.420,31.672,33.986,38.139;
Rust is 5.374,6.749,7.040,9.968,14.695,22.401,32.759,41.137,48.994,59.024.
Normal reporting is included throughout; final I/O is included in c13 only.
Imports/compilation/parity-only exports are excluded. Accepted trades grow to
1603970 at c13; this is natural early development, NOT mature/macrodynamic
qualification or a forecast for thousands of cycles. The final state is at
`tmp/gpu_natural_target_c13_20261005/gpu_direct_0` and its matched Rust path.
The 10-second goal is unmet; c13's ~1.55x vs Rust is not a 4x target success.

Frozen-quote memoization now passes 31 focused tests, including extreme finite
price scales, changed-session quotes, sorted/warp diagnostics, NaN score
failure-before-publication, every attempt/commit and three complete small
cycles. Alternating prefix gates on two mature and the natural target panel
are running. Do not promote it from the reuse counts alone.

Another bounded computational follow-up is row-worker occupancy: the present
G100/F100 kernel has 64 registers/thread, 8328 static shared bytes and zero
local bytes. CUDA driver occupancy reports four resident 256-thread blocks/SM,
so the current conservative 76-block grid assigns two need rows
serially to 24 blocks. An explicit `OccupancyGridBasketPopulation` can try 100
row blocks after checking actual compiled-kernel occupancy at the requested
thread size. This is still ONE economic actor and ONE binding winning commit.
Reject oversubscribed launches before enqueue; revalidate if the kernel changes.
It is a pending test/measurement, not a new default or predicted gain.

Frozen-quote paired prefixes are exact but not useful enough to promote:
`basket_gpu_frozen_quotes_paired_prefixes_20261005.json`, five alternating pairs
each. Medians direct/cache 1.387746/1.377583 s (3k/100/100, 0.7%),
1.652935/1.615114 s (10k/100/30, 2.3%), 4.195610/4.243067 s (natural target,
1.1% slower). Pairs are mixed in every panel. Cache metadata/extra loads offset
the arithmetic reuse. Reject as a default; no larger economy or inclusive
speed claim is justified by this result.

Occupancy-grid preliminary tests pass all 20 cases: every native attempt at
G100/F30, G100/F100, G129/F8 and 64/128/256 threads, both deals, an explicit
oversubscription rejection and three complete small cycles. Actual compiled
kernel occupancy is checked for every allowed thread size before launch, and
recomputed after any kernel replacement. Source arithmetic and row/canonical
order are untouched. Five paired 512-actor 76/100-block prefixes are now in
progress across two mature and the natural target checkpoint. Still no default.

#### Occupancy Grid: Completed Negative Control

`basket_gpu_occupancy_grid100_paired_prefixes_20261005.json` is complete: all
state/counter/metadata gates match in every pair, but 100 blocks lose ALL five
pairs in each panel. Direct76/grid100 medians are 1.393470/1.517412 s
(3k/100/100), 1.643867/1.781534 s (10k/100/30), 4.209086/4.681427 s
(natural 10k/100/100 c13). About 8-11% slower despite legal occupancy.
Reject this geometry; theoretical resident capacity is not useful throughput.
Keep 76 blocks. Do not extrapolate/retry still larger idle row grids blindly.

At 02:45 UTC a 692-case combined focused regression (including every new
transport, speculative-row, quote-audit/cache and occupancy case) is running
alone. The protected Rust SHA is still `5a285179...28669ec`. Default GPU kernel
arithmetic/geometry are untouched; only the exact CPU compact observer reduction
and explicit session attempt-capacity protection are retained. Diagnostic hooks
do not select a new production mode. No install/push/power-plan/long economy.

Next safe investigation should target the measured row-search cost, not repeat
the negative fusion, lazy score, row speculation, quote cache or grid trials.
One simple computational test is loading the frozen canonical key/frontier
gate before live supply/forbidden masks in the complete common-pair scan.
Every valid option remains examined; integer minima/ties and the exhaustive
NaN validation remain unchanged. First measure key/mask rejection densities in
real session states and check whether this order was already tested. If useful,
compare exact traces and alternating mature/target prefixes before full cycles.
Larger tile-minimum caches require a new coalesced/common-list design and formal
invalidation/frontier-lowering/replenishment gates; do NOT restore the rejected
offer/peer cache by another name. Retain only stable inclusive measured benefit.

The bounded Idle awake helper remains active (35740, launcher 27708), expiring
06:00 UTC. Continue this ONE overnight window until the stated deadline; do
not pause/stop it early merely because this bounded chunk ends. Stop only this
helper and pause the automation at the morning deadline. Read current regression
status/artifacts before another heavy job; never overlap CPU/GPU measurements.

02:50 UTC completion: all **692 targeted tests pass, no skips** (264.17 s).
Saved JUnit XML and JSON manifest as `gpu_targeted_regression_20261005_0245.*`
in experiment_results. Explicit workspace-cache `py_compile` also passes for
all five new probes and changed benchmark/audit scripts. `git diff --check`
passes; the protected DLL hash is unchanged. All this chunk's heavy jobs have
exited. The bounded helper/automation remain active for the rest of THIS night.
Continue the next independent row-search investigation; do not reinterpret
negative controls, fresh early cycles or these unit tests as target completion.

### Live Predicate Density And Exact Index Trials (05 Oct, After 02:52 UTC)

Read-only per-thread counters in the normal unsorted block-row scan count BOTH
the live supply/forbidden test and the frozen key/frontier test for every common
candidate visited. They flush only at dispatch end, outside economic state.
The two deal types are separate; category totals partition visited candidates.
Every array/counter/cycle/history in three 512-actor prefixes still matches Rust.
This diagnostic has overhead and is NOT a speed benchmark or whole-cycle gate.
The source and all raw counts are saved in
[live predicate audit](experiment_results/basket_gpu_live_predicate_score_frontier_audit_20261005.json).
Combining both session types, frozen invalid scores account for **86.045%** of
visits in mature 3k/100/100, **88.040%** in mature 10k/100/30 and **63.948%** in
the natural all-active target c13. Below-frontier positive keys add only
0.717%, 1.099% and 3.833%. These are fractions of repeated live visits, NOT
fractions of goods/partners or permanently removable economic opportunities.

Testing the key/frontier before live supply/forbidden leaves every attempted
trade and commit exact in 20 dimension/deal/chunk cases. Five alternating
512-actor pairs yield normal/key-first medians **1.375579/1.363377 s**,
**1.651768/1.631321 s**, **4.221207/4.221113 s**. All panels have mixed pair
directions. Reject promotion: at the target the median difference is effectively
zero, and the other gains do not reliably exceed variation. The raw normal
CUDA source remains untouched. Here `reference_blocks76` in the
[key-first JSON](experiment_results/basket_gpu_key_first_predicates_paired_prefixes_20261005.json)
is the explicitly supplied key-first source; `current_blocks76_device` is normal.

The next exact trial maintains per-need common index/inverse lists containing
ALL frozen-positive keys whose own-offer/peer-acceptance gate is currently true.
It still computes all scores. Actual common-membership deltas insert/remove
entries immediately, including replenished offers; supply, forbidden pairs,
frontiers, targets and binding quantity checks remain live and unchanged.
No minimum/quote memoization, top-k cap, changed agent order or additional agent
information is introduced. 51 focused cases pass, including full per-row list
and inverse invariants, dense states, partial words, reset, exhaustion and
replenishment, three complete small cycles, subnormals and NaN failure order.

Nevertheless ALL five pairs in ALL three panels are slower: normal/trial
**1.388009/1.466917 s**, **1.648313/1.712286 s**, **4.216572/4.588660 s**.
The extra tail is 8,000,400 bytes at G100/F100, and maintaining the indices costs
more than rescanning the normal common list. Reject this computational probe
as a default; retain its tests/JSON only as a negative control.
[Positive common pairs](experiment_results/basket_gpu_positive_common_paired_prefixes_20261005.json).

An independent lower-storage follow-up uses coalesced frozen-positive bit masks
intersected with one live common-membership bit mask. All set bits are scanned;
the original canonical key chooses the winner. The live mask updates in the
existing serial common-list delta loop, including replenishment, without G
inverse lists or new economic heuristics. Extra scratch is 126,452 bytes at
G100/F100. 57 focused cases pass, including EVERY frozen/live bit and the old
common inverse list, all attempts/commits and three complete small cycles.
Its paired mature/target measurements are pending at this entry. Neither index
trial is a production CLI path or permission for a long economy. Installed Rust
and normal CUDA SHA remain the protected values stated above.

The [bitset pairs](experiment_results/basket_gpu_predicate_bitsets_paired_prefixes_20261005.json)
are complete and exact: normal/trial medians **1.375927/1.389584 s** (3k),
**1.660663/1.649590 s** (10k/30), **4.224756/4.394547 s** (target). Mature
pairs are mixed; ALL target pairs lose (about 4% median). Reject this too.
Indexing overhead, divergent bit traversal and maintaining representations must
be measured rather than assuming fewer raw candidates means a faster cycle.

The [natural target inner profile](experiment_results/basket_gpu_inner_natural_target_c13_profile_20261005.json)
is exact against Rust for all 512 ascending actors, 199428 attempts/195135
accepted, instrumented total 4.194311 s. Block-0 critical-path timers (include
waits/preemption, not exclusive busy time) are: initialization 0.024371 s,
row search/grid wait 1.730308, winner 0.089509, quantity 0.813249, accounting
0.436348, invalidation 0.180489, common refresh 0.198587, commit/grid wait
0.154214. Overlapping block totals (NEVER sum with those critical intervals)
are observation 1.799945, target 2.666825, scan/reduce 4.336578 seconds for
4225375 dirty rows. This is a real natural target prefix, not a completed cycle.
Row waiting and ordered observation/target work remain credible directions;
quantity planning is also substantial, but the already rejected two-lane
ratio/root/speculative-price trials must not be mistaken for untested solutions.

Next computational trial: observation prefixes checkpoint the original
ascending f64 sums every eight friend slots. A trade changes only sold[f,offer]
in the input observation; the earliest changed block for that good invalidates
the suffix. Previously unchanged prefixes are reused, then EXACTLY the same
ascending additions resume. Multiple changes before a reread take the minimum
dirty position. IDs/raw transparency are frozen for the local session. Initial
queries start from zero, and every reset reinitializes all prefix validity.
This is NOT a parallel/reassociated floating-point sum or subtract/add delta
estimate, and cannot change the local observations or agent's information.
An extra aligned trace tail holds the prefixes; default owner remains unchanged
until exact traces and alternating inclusive measurements establish usefulness.

New trace-tail probe bindings also use the ALLOCATED attempt capacity, not the
current reset's smaller attempt limit. Lowering the limit must not move scratch
over reserved trace storage or leave diagnostic views bound to the wrong tail.
Added lower-limit/native/invariant tests; growth remains rejected. The timing
artifacts above retain their original source hashes (same limits in those
panels); this technical binding repair does not retrospectively change them.

Ordered-prefix results are exact but reject promotion: five-pair normal/trial
medians **1.395110/1.360666 s** (3k), **1.640905/1.650378 s** (10k/30),
**4.234447/4.759110 s** (natural target). ALL target pairs lose (~12.4% median),
despite the apparent 3k improvement (one pair loses). Prefix stores/reuse and
actual changed-friend positions do not produce a general useful benefit.
[Observation-prefix pairs](experiment_results/basket_gpu_observation_prefixes_paired_prefixes_20261005.json).
36 focused prefix cases and the combined four new probe/audit files (**178
tests**, 92.01 s, no skips) pass before the wider combined regression. All raw
normal CUDA and the production Rust DLL remain unchanged; no rejected probe
is chosen by normal execution. Do not run additional inclusive economy cycles
with these negative controls merely because they preserve local semantics.

### Next Independent Search Experiment: Exact Coarse Rank Bins

The remaining row/search cost motivates a static monotone rank index, not the
rejected dynamic peer/minimum/inverse caches. This is still only a design:

1. Exhaustively compute the SAME frozen f32 score/slot keys and NaN failure
   flag first. For each need, integer min/max of valid key high words defines
   a shift and at most 64 monotone bins. No float quantization/comparison changes.
2. Count/compact ALL valid keys into those bins once per session. Within-bin
   order is irrelevant: the full original uint64 key chooses the minimum.
   A per-row occupied-bin mask can skip empty bins, not viable alternatives.
3. For each dirty row, start at the inclusive frontier's bin. Inspect complete
   bins in ascending order, checking live own/supply/accept/forbidden conditions
   and the full frontier/key. Stop only after a complete bin has a winner;
   every later bin has a strictly larger key high word and cannot beat it.
   If earlier bins have no eligible winner, fall through to all remaining bins.
4. Keep original target caches, dependency/frontier-lowering rules, selected
   quantity/commit, immediate publication and serial actor order untouched.
   Because membership tests remain live and bins cover every frozen valid key,
   exhaustion/replenishment does not require an additional mutable rank cache.
5. Gate all compacted keys/offsets/bin monotonicity and compare EVERY attempt,
   tie, rejection, empty row, lowered frontier, refill, partial dimension,
   extreme/subnormal input, reset and NaN failure against Rust before timing.
   Count index preparation/allocator/control costs in paired prefixes; advance
   to whole cycles only for a repeatable useful mature AND target gain.

This is not top-k/beam pruning or a new economic path. Earlier full GPU sorts
were slow; do NOT simply restore them. Reject coarse-bin preparation as well
if overhead exceeds the avoided rescans. A compact one-block wide-thread
controller is another unproven direction, but needs explicit compiled occupancy,
safe 512/1024-thread reductions and parity gates; the already rejected small
warp grids must not be advertised as an untapped measured speedup. Prefer the
rank-bin experiment first because it directly addresses the measured repeated
row-search work without changing runtime economic scheduling.

03:36 UTC handoff: the combined focused regression is complete, **870 passed,
zero failures/skips**, 294.12 s pytest elapsed. JSON/JUnit are
`experiment_results/gpu_targeted_regression_20261005_0331.*`; JSON uses JUnit's
294.11 s suite time. Workspace-cache compile-only checks and `git diff --check`
pass. Raw default CUDA SHA is still
`59b94821bfcac3192d936f038f822249bced9621157ac53d2fb953ccfaa5d7ca` and production
Rust is still `5a285179ad4976d01c8516d4b481ffcec5a5c3de8f21c29dfdadbd16228669ec`.
All this chunk's measurement/test jobs have exited; only the bounded Idle awake
helper (35740, launcher 27708) remains. There is NO long economic run underway.
The four trials are not promoted and need no further whole-cycle timing.
Continue THIS overnight window with the exact coarse-rank-bin design above;
the natural target c13 checkpoint and source gates remain ready. Do not pause
the automation or stop the helper before the 06:00 UTC overnight deadline just
because this bounded chunk ended. At the deadline summarize limitations,
stop only this helper and pause the automation as instructed.

### 2026-10-05 Exact Rank Bins: Rejected

The 64-bin index was implemented as a separate source-composed diagnostic.
Integer min/max high words determine a right shift; ALL valid frozen keys are
compacted, including keys currently ineligible. Full canonical uint64 minima,
live masks, inclusive frontiers and original dependency lowering remain exact.
Search can stop only after a complete eligible bin, since later bins have
strictly larger high words. This changes no candidate set, observations or
economic ordering. Fixed-capacity trace scratch is 8,027,200 bytes at 100/100.

All **72** focused tests pass (37.80 s): all native attempts/commits, every
compacted key/offset/monotone bin, wide/equal/adjacent/subnormal integer ranges,
empty bins, ties, refill, smaller attempt resets, partial dimensions and NaN
failure-before-publication. Three small complete cycles also match Rust.
`experiment_results/gpu_rank_bins_unit_20261005.xml` records the gate.

Five alternating 512-actor prefix pairs, INCLUDING index preparation, are
exact in all arrays/counters/metadata but ALL pairs on ALL panels lose.
Normal/bin medians are **1.382723/1.876449 s** (3k/100/100),
**1.658430/2.112056 s** (10k/100/30), **4.224592/5.303871 s**
(natural 10k/100/100 c13). About 25-36% slower, not an optimization.
[Rank-bin pairs](experiment_results/basket_gpu_rank_bins_paired_prefixes_20261005.json).
Do not promote the index or spend full economic cycles confirming this negative
timing result. The original normal CUDA and protected Rust binary are untouched.

The next independent geometry trial uses 512/1024-thread warp-row blocks with
far fewer cooperative blocks. Original per-warp ordered observations and full
common candidate list are retained. All reductions use at most 32 warp slots;
friend observation arrays are bounded at 256. Actual compiled occupancy MUST
gate every launch. The first unconstrained compilation rejected many 1024-thread
layouts BEFORE launch (34 occupancy-gate failures, 23 passed cases); the failed
JUnit is retained as `gpu_wide_warp_unbounded_occupancy_rejection_20261005.xml`.
This is not an economic mismatch. Explicit `__launch_bounds__(width)` now lets
the compiler reduce registers/spill, followed by the same actual occupancy gate.
Retest all attempts and three-cycle parity before timing. Wide launch metadata
records actual width separately from the reused bounded controller's logical
256 argument. No normal source or production dispatch is modified.

### Wide Warp Geometry and Thin Trace Controls

Explicit launch bounds pass the resource gate and preserve native decisions.
58 basic wide cases pass after also rejecting integral-valued float widths.
The 512-thread prefix sweep uses 2/4/8 blocks; 1024 uses 1/2/4. ALL three paired
repeats of ALL geometries on ALL three panels lose. Best wide/normal medians:

- 512: 2.646990/1.407812 s (3k), 2.247909/1.674310 s (10k/30),
  5.375881/4.252606 s (natural target).
- 1024: 2.720944/1.393827 s, 2.309838/1.658839 s,
  5.170068/4.196186 s respectively.

Compiled 100/100 attributes: 512 uses 120 registers, no local spills, 8,328
shared bytes; 1024 uses 64 registers, 16 local bytes, the same shared bytes.
Actual occupancy allows one such block per SM (76 total). This is not a resource
overflow or an arithmetic drift: lower inter-block waiting does not overcome
the smaller candidate-row throughput and serial warp observation work.
[512-thread sweep](experiment_results/basket_gpu_wide_warp512_paired_prefixes_20261005.json),
[1024-thread sweep](experiment_results/basket_gpu_wide_warp1024_paired_prefixes_20261005.json).
Reject these base geometries; do not run inclusive economies with them.
The 512 owner construction was subsequently simplified to instantiate its
requested width directly (instead of compiling 1024 first); that cold-only
cleanup is not a new measured speedup. Kernel hashes/timings above are intact.

Before timing trace removal, source inspection found `population_publish_links`
reads attempt records to replay reciprocal contacts, link histories, final
proposal metadata and ordered totals. Removing the entire trace would therefore
be WRONG, even if isolated local-session fields matched. That design was
discarded before execution. The separate thin-trace trial removes only unused
fields 5/8/9 (maximum/incoming/outgoing), retaining 0..4/6/7 in the same layout.
It refuses the complete diagnostic `.run()` API, rather than expose unwritten
fields as valid output. Tests compare all retained records, final native local
fields/caches/counters, and three whole cycles including reciprocal histories.
Combined thin/base-wide gate: **105 passed**, 39.35 s, no failures/skips.

Five-pair normal/thin medians: **1.374006/1.379293**,
**1.622894/1.624293**, **4.240908/4.224994 s**, same panels.
Pair directions are mixed and the target difference is only ~0.4%; do NOT
promote. [Thin-trace pairs](experiment_results/basket_gpu_thin_trace_paired_prefixes_20261005.json).
Normal diagnostic traces and population publication remain unchanged.

Next bounded control within this night: widen sold/TCE observations in parallel
inside each wide warp, then perform EXACT ascending f64 additions in lane 0.
Only changed/invalid observation rows are rebuilt. A fixed-capacity trace tail
holds independent per-need/per-friend widened values; warp barriers protect the
row, and no reassociation/delta approximation is introduced. This addresses a
specific disadvantage of the base warp layout, not a restoration of the rejected
economic wave paths. Retest every native attempt, lower-capacity reset, tie,
empty/refill case and three-cycle subnormal parity before inclusive timing.

Parallel widening's **110** focused wide cases pass (57.87 s), including both
widths with/without widening. 512-thread 4/8-block paired prefixes are still
exact but ALL trials lose. Best trial/normal medians **1.852520/1.406704**,
**1.784353/1.684171**, **4.999039/4.199516 s**. Widening helps this rejected warp
layout relative to its serial-observation form, but does NOT beat the normal
block-row layout. Do not promote that relative improvement as a useful speedup.
[512-wide parallel observations](experiment_results/basket_gpu_wide512_parallel_observations_prefixes_20261005.json).
The analogous 1024-thread 1/4-block control is running sequentially, not alongside
other timing workers. A combined regression follows; normal sources stay intact.

### Next Independent Synchronization Design (Not Yet Implemented)

The wide-grid controls show that removing row parallelism to reduce barriers
does not pay. A narrower control can preserve the 76-block row layout and the
first cooperative row-completion barrier, while replacing ONLY the second
all-block arrival barrier after block-0 commit with a publication epoch.

1. Keep exhaustive scoring, observation sums, targets, canonical selection,
   all quantity/accounting/cache/common-list code and the first grid barrier.
2. An explicit fixed-capacity scratch word holds a session-local uint32 epoch,
   initialized once per session. Every bounded continuation reads the current
   epoch; smaller attempt reset cannot move the word. No cross-session reuse.
3. After the block-0 commit, ALL block-0 writers finish a block barrier before
   its leader performs a device-scope release store of the next epoch. Other
   block leaders perform acquire loads until that epoch arrives, followed by
   their block barrier. No row starts the next search before commit publication.
4. This removes second-arrival atomic traffic, NOT the completion/publication
   dependency. Keep cooperative residency limits; reject unsupported <SM70.
   Compiler memory clobbers, block-writer ordering and acquire visibility of
   dirty/frontier/control/stock changes must be explicit. Ordinary volatile
   polling or relaxed atomic flags are NOT a substitute for a memory-order proof.
5. First gate a tiny bounded publication litmus with all writer/readers and
   repeated epochs, 1/2/many resident blocks, launch continuation, resets and
   empty/failure paths. Only then compare every native trace/commit, all masks,
   reciprocal histories, three whole cycles and repeated mature/target prefixes.
   A stall, visibility mismatch or noisy/no benefit rejects the probe. Keep
   normal execution and protected Rust untouched; no large economy before gates.

Primary implementation context inspected locally: NVIDIA runtime's
`include/cooperative_groups/details/sync.h`, `sync_grids_arrive/wait` at lines
68/96. On SM70+ it combines a block barrier with device release arrival and
device acquire polling, then a block barrier. Installed header SHA256:
`79c962c6005385a6566edbbce65d1fd1e033cf10a9abf20f68d117cd4c821148`.
This supports investigation of the release/acquire pattern but does NOT prove
the new two-stage protocol, its performance, or acceptance. Do not copy private
SDK APIs into production; keep the proposed control isolated and tested.

The 1024-wide parallel observation sweep also finishes exact but negative: best
trial/normal medians **1.920975/1.332543**, **1.850145/1.661262**,
**5.017474/4.238830 s**. All three pairs of both 1/4-block geometries on all
panels lose. [1024-wide parallel observations](experiment_results/basket_gpu_wide1024_parallel_observations_prefixes_20261005.json).
Both wider-layout controls are rejected despite their within-layout improvement.
No complete-economy timing is justified by these results. All this chunk's
timing workers are now finished; the combined 1,099-case regression is running
alone under the same eight-worker Idle/scoped-AwakeGuard setup. This remains
partial-cycle timing and short parity evidence, not a mature 10k/100/100
thousands-cycle or macro-phenomenon acceptance. Last measured complete natural
target c13 remains 38.139 s GPU vs 59.024 s Rust with normal reporting/final I/O.

04:19 UTC handoff: combined focused regression **1,099 passed**, no failures or
skips, 343.06 s. JSON/JUnit: `experiment_results/gpu_targeted_regression_20261005_0413.*`.
Explicit workspace-cache compile-only checks of the three new probes, their
tests and sweep pass. `git diff --check` passes (preexisting LF/CRLF notices).
Protected Rust and raw normal CUDA hashes are unchanged and recorded in JSON.
All timing/regression workers have exited; only this night's bounded Idle awake
helper 35740 (launcher 27708) remains. No long economy is running. All the new
rank/wide/thin controls are unpromoted; no full-cycle timing with them is justified.
Continue the remaining authorized overnight window with the publication-epoch
design above, beginning with its isolated memory-visibility litmus, NOT a large
economy or weaker floating-point heuristic. It is unimplemented and unmeasured.
Keep release/acquire correctness explicit; refuse a resource/visibility/stall
failure rather than bypass it. Do NOT pause automation or stop the helper yet;
the hard limit remains 06:00 UTC/09:00 Helsinki. At that boundary finish only
this night's helper/automation and report actual complete-cycle evidence and
remaining limitations. No Github push or production-DLL replacement occurred.

### 2026-10-05 04:42 UTC: publication and compiler aliasing controls

The publication design above is now an isolated implementation, not a default.
`basket_gpu_publication_probe.py` retains every row-completion grid barrier,
full row parallelism, exact winner/quantity arithmetic, immediate serial
commits and the complete economic replay trace. Only the second all-block
arrival is replaced by block-writer completion, a block-0 leader's device-scope
release epoch, other leaders' acquire polling, and a final block barrier.
SM70+ and actual compiled cooperative occupancy are mandatory. The epoch is
in a fixed-capacity trace tail (4 useful bytes, 80 allocated); lower-limit resets
cannot overlap it with attempts. Continuation retains its epoch; new sessions
reset it. This is not a wave, deferred trade, weaker memory order or agent change.

The repeated writer/reader litmus passes for 1/2/17/76 blocks at 64/128/256
threads, including continuation/reset. The full **59-test** gate passes in
25.66 s, including every attempt/field against the normal/native path, empty
sessions, smaller reset limits, failed score publication, and three whole small
cycles with reciprocal histories/reports/subnormal observations. These finite
tests are evidence, not a formal proof or a guarantee against driver stalls.
JUnit: `experiment_results/gpu_publication_litmus_20261005.xml` and
`experiment_results/gpu_publication_focused_20261005.xml`.

Five alternating 512-actor pairs retain exact complete prefix state/counters
on all three panels. Normal/trial medians (s) and paired wins:

| Panel | Normal | Publication | Wins |
| --- | ---: | ---: | ---: |
| Mature 3000/100/100 c500 | 1.389426 | 1.384389 | 2/5 |
| Mature 10000/100/30 c2000 | 1.648617 | 1.650951 | 3/5 |
| Natural 10000/100/100 c13 | 4.242393 | 4.225268 | 4/5 |

The ~0.4% target difference is below measurement variation. **Do not promote**
or claim a whole-cycle improvement.
[Publication paired prefixes](experiment_results/basket_gpu_publication_epoch_paired_prefixes_20261005.json).

An independent `basket_gpu_readonly_probe.py` adds `__restrict__` only to eight
session-frozen input arguments. Read-only keys may alias each other; the probe
checks their/input ranges do not overlap any writable array/arena. No math,
choice set, cache invalidation or barriers change. **47 tests** pass (26.76 s).
Five alternating exact prefix pairs give normal/trial medians **1.407302/1.391314**,
**1.663736/1.665492**, **4.228099/4.224220 s**, with **3/5** wins on each panel.
Target benefit is ~0.1%, mixed and inconclusive. **Do not promote**.
[Read-only paired prefixes](experiment_results/basket_gpu_readonly_inputs_paired_prefixes_20261005.json).
JUnit: `experiment_results/gpu_readonly_focused_20261005.xml`.

The next independent effective-need cache is exact in **47 tests** (26.29 s):
base needs, levels and elastic needs never change during one local session, so
the same rounded f32 effective needs can be computed once, then reused. Cache
publication uses the existing first initialization barrier, without adding a
grid arrival; initial own masks use direct computation until that barrier.
ALL later sessions recompute it, including lowered attempt limits and changed
levels/elastic needs. G100/F100 uses 40,400 additional bytes in a fixed trace
tail. All five natural-target prefix pairs win, but the target difference is
only ~0.9% and the other panels are noisy. Confirmation and complete-cycle
gates are required; it is **not promoted**.
[Effective-cache paired prefixes](experiment_results/basket_gpu_effective_cache_paired_prefixes_20261005.json).
JUnit: `experiment_results/gpu_effective_cache_focused_20261005.xml`.

Next safe probe: fold the final normal row minimum into its leader-only
publication. The other lanes do not consume this final minimum; the existing
row publication barrier can replace the helper's otherwise redundant broadcast
barrier. Keep all tile broadcasts, grid dependencies, integer minima and ties.
This is an isolated `basket_gpu_row_publish_probe.py` control, not a changed
search/heuristic. Tests and timing gates are pending at this timestamp.

All timings above are ordered actor PREFIXES, not full cycles. Normal CUDA and
the protected Rust DLL are untouched. No competing benchmark/long economy is
running. The latest complete natural target remains c13 **38.139 s GPU vs
59.024 s Rust**; 10 s complete 10000/100/100 and mature thousands-cycle
acceptance remain unachieved. Continue only this authorized window.

04:55 UTC: the leader-only row publication probe passes **47 tests** (25.21 s),
all attempt fields/caches, exact ties, lowered/empty sessions, failed publication
and three whole small cycles. The final minimum uses the identical two-level
integer warp minimum, but is consumed directly by thread 0; its existing final
row barrier publishes the result instead of first broadcasting it to all lanes.
Sorted-tile broadcasts and BOTH grid dependencies remain unchanged. Five
alternating 512-actor pairs are exact on every panel; normal/trial medians are
**1.217219/1.184724**, **1.398867/1.397625**, **4.083437/4.049033 s**.
Target pairs all win, but the difference is only ~0.8%.
[Row publication prefixes](experiment_results/basket_gpu_row_publish_paired_prefixes_20261005.json).
JUnit: `experiment_results/gpu_row_publish_focused_20261005.xml`.

A complete warmed mature 3000/100/100 c501 control includes normal reporting
(no checkpoint I/O); every array/counter/scalar/snapshot/history matches Rust.
Five alternating normal/trial pairs give median **6.782798/6.645656 s**, but the
trial wins only **2/5** pairs and individual times vary far more than the small
difference. Do NOT infer a ~2% whole-cycle speedup from medians alone; this gate
is exact but **inconclusive**, so no promotion. Reconfirm the natural target
before spending a long run on it.
[Complete 3k row control](experiment_results/basket_gpu_row_publish_whole_cycles_3k_20261005.json).

An independent dynamic row work queue in `basket_gpu_row_queue_probe.py` keeps
the SAME single-actor state between the SAME two grid dependencies. Atomic row
claims assign each 0..G-1 row once; clean rows still require no score work. Only
row worker assignment varies, never an actor turn or economic choice. Reset
occurs after all row workers finish and is published by the existing commit
barrier. A separate block barrier ensures every lane copies its shared claim
before a clean-row continue can overwrite it. This was found/fixed by source
review BEFORE any test/benchmark; it is not an observed economic divergence.
The 4-byte counter binds after allocated trace capacity (80 allocated bytes).
**47 tests** pass (38.55 s), including native complete traces/states, continuation,
smaller resets, empty/error paths, histories and three whole small cycles.
JUnit: `experiment_results/gpu_row_queue_focused_20261005.xml`.

Three alternating exact 512-actor pairs give normal/trial medians
**1.322657/1.330079**, **1.539620/1.551908**, **4.196049/4.291579 s**.
Every pair on every panel loses. Atomic dispatch/barrier cost defeats the
possible row balancing at these dimensions. **Reject; no full-cycle timing**.
[Row work-queue prefixes](experiment_results/basket_gpu_row_queue_paired_prefixes_20261005.json).

Current work: an independent seven-pair target confirmation of the effective
cache, then combined regression and any justified short whole-target gate.
Normal CUDA/protected Rust remain unchanged; no large economy or concurrent
measurement is running. Do not stop/pause before the 06:00 UTC boundary unless
the user asks. All results remain computational controls, not new model paths.

05:13 UTC: all five new controls also pass the SAME **85 native boundary gates**:
equal-score first-need/slot ties across warp sizes, zero/tiny/2^24 accounting,
pairwise and legacy exhaustion masks, initial full invalidation and own/partner
refill crossings. JUnit: `experiment_results/gpu_new_probe_boundaries_20261005.xml`
(58.87 s). This closes the explicit tie/boundary gap in the individual matrices.
The combined historical focused manifest plus these controls is now running
alone; its result is not yet claimed at this timestamp.

Effective-cache target confirmation uses seven independently alternating
512-actor pairs. Every prefix remains exact; normal/trial medians are
**4.193421/4.137996 s**, but wins are only **5/7**, with overlapping variation
and two losses. The ~1.3% median difference is NOT a stable accepted speedup.
No promotion; do not combine it with other controls to manufacture a claim.
[Independent cache confirmation](experiment_results/basket_gpu_effective_cache_target_confirmation_20261005.json).

The complete natural target row-publication control is now finished. All
**10000 agents, 100 goods and 100 active friend slots**, normal report/history
generation and final independent GPU/Rust checkpoints are included. Every
array/counter/market scalar/snapshot/history agrees at c14, c15 and c16 for BOTH
variants. Final checkpoint I/O is included at c16 only; load/clone/import/compile
and parity-only export are excluded, as recorded by the script.

| Cycle | Normal GPU (s) | Row trial (s) | Normal Rust (s) | Trial Rust (s) |
| --- | ---: | ---: | ---: | ---: |
| 14 | 40.606277 | 40.657678 | 83.566603 | 89.779908 |
| 15 | 40.059405 | 40.326580 | 70.313734 | 88.874070 |
| 16 | 41.180190 | 42.373290 | 73.372945 | 82.952021 |

All three whole-target timings lose. This is one matched restart pair with
three successive cycles, NOT three independent restart repetitions. Together
with the inconclusive mature 3k panel it rejects promotion of row folding.
[Complete natural-target control](experiment_results/basket_gpu_row_publish_whole_target_cycles3_20261005.json).
Checkpoints: `tmp/gpu_row_publish_target_cycles3_20261005/{gpu,rust}_{direct,row_publish}_0`.
Do not compare c16 to c13 as an implementation speedup: the economy is different.
No new control has changed the normal CUDA file or protected Rust DLL.
Natural c14..16 is still early development, not mature thousands-cycle/macro
acceptance. **10 s whole 10000/100/100 remains unachieved.**

### Next Independent Design: One Reusable Conditional Graph

This is a DESIGN/API inventory only, not implemented or measured. It differs
from both rejected per-actor graph capture (O(N) graph storage/preparation) and
the fused actor driver (changed resource pressure). A host-submitted graph could
reuse ONE workspace and a device actor index. Its bounded serial body would
execute the SAME five stages, two local replan sessions and immediate scatter/
reciprocal publication; only then increment the actor index. A nested session
loop would repeat the normal bounded kernel until its existing done flag. No
population baseline barrier, simultaneous economic clearing or future-agent
information is added. Keep the original kernels separate, rather than fusing
their register/shared lifetimes again.

CUDA 12.9 documents conditional GPU-evaluated loops and cooperative kernels
when MPS is absent. Conditional bodies prohibit dynamic parallelism/device
graph launch; this proposal is therefore HOST-submitted, not nested device
launch. [NVIDIA CUDA 12.9 conditional graph documentation](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#conditional-graph-nodes).
Local runtime exports/header declarations exist, but CuPy 14.0.1 exposes no
conditional creation/add-node wrapper in this installation. Symbol presence
does NOT establish runtime/device support. Host-only inventory, actual DLL/
header hashes and inspected wrapper names are saved in
`experiment_results/cuda_conditional_graph_api_inventory_20261005.json`.
No device operation, graph creation, compilation or installation was performed
for that inventory. Only `cuda.pathfinder`, not `cuda.bindings`, is installed.

Required gates before a simulation prototype: verify a typed driver/runtime
bridge ABI (never reinterpret a CUfunction as a registered runtime symbol),
compile/link the device condition setter, then tiny counter-loop and cooperative
visibility/occupancy tests with explicit reset/failure/stop/resource cleanup.
Refuse unsupported interfaces rather than silently replacing cooperative launch
or installing tools during this window. Only after these gates attempt one
actor and full native traces, then bounded actor prefixes and complete cycles.
All interruption/reporting and NaN fail-closed boundaries must remain available.

This design does NOT address the dominant row/quantity device computation.
The earlier cProfile `.get()` time includes GPU waits; the ~13-16% host-exclusive
prefix envelope is not a promise of that whole-cycle saving, still less 10x.
Use inclusive warmed timings (plus graph preparation/memory separately) to
decide whether the control has value. Keep exact/prototype paths separate and
do not revive waves, perfect local clearing, option pruning or altered heuristics.

### Conditional Graph Capability And Bounded Session Gate (05:34 UTC)

The **1,431-case** combined targeted regression passes (486.10 s, no failures
or skips): `gpu_targeted_regression_20261005_0512.{json,xml}`. This is not the
full historical suite, a long economy or mature target-throughput acceptance.

`scripts/cuda_conditional_graph_abi.c` compiles with the existing MSVC x64 SDK.
Its emitted sizes/offsets/enums MUST match the typed bridge before graph
creation. `cuda_conditional_graph_probe.py` uses DRIVER `cuGraphAddNode` with
the real CUfunction; it does NOT reinterpret that handle as a cudart symbol.
NVRTC plus the installed device runtime successfully compiles/links the condition
setter and cooperative body. The unchanged CUDA 12.9 ABI is an explicit gate;
this narrow Windows prototype deliberately refuses other layouts/versions.

The tiny reusable graph passes **120 cases** at 1/2/17/76 blocks and
64/128/256 threads: all-thread writes read after cooperative grid synchronization,
zero and 128 loops, a hard 128 cap on a request for 129, repeated launches/reset,
pre-requested stop, injected failure at step 3 and subsequent recovery, and
explicit graph/exec destruction. These finite tests establish capability, not
a formal memory-order proof or a simulation speedup. JSON:
`experiment_results/cuda_conditional_graph_litmus_20261005.json`.

The first invocation failed BEFORE graph creation because the default CuPy
cache was outside the writable workspace. Setting `CUPY_CACHE_DIR=tmp/...`
resolves it without elevation or installation. That failed boundary is retained
in `cuda_conditional_graph_litmus_cache_boundary_20261005.json`.

`basket_gpu_conditional_probe.py` is only the bounded SESSION-loop prerequisite,
NOT the proposed complete device-indexed actor graph. It repeats the EXACT
unmodified normal cooperative session kernel, checking done/error after every
body launch and returning to the host after at most four launches (one for
original chunks larger than 128). The original trace, arithmetic, caches,
economic order, reciprocal publication and phase boundaries remain untouched.
At most two graphs are cached by complete argument/kernel/geometry identity;
changed limits, reset pointers and source cannot silently reuse old parameters.
Graph build time is included/separately recorded in prefix measurement.
Four launches is a WORK bound, NOT a proven wall-clock/UI-latency guarantee.

**61 focused tests pass** (26.88 s): all native attempts/fields/caches, three
small complete cycles at each reserve value, equal-score ties, initial
invalidation, refill/exhaustion crossings, smaller limits, empty sessions and
NaN fail-closed publication. JUnit: `gpu_conditional_focused_20261005.xml`.
The initial test adapter had three incorrect reused function names; all 34
failures were AttributeError BEFORE those tests executed. That diagnostic is
retained in `gpu_conditional_test_adapter_failure_20261005.xml`, then the names
were corrected and the full gate rerun. No economic mismatch was observed.

Five alternating prefix pairs on all three panels are running at this timestamp.
Do not infer benefit yet or promote this explicit `--conditional-session` flag.
The actual complete actor graph, its actor-index wrappers and whole-cycle
performance/resource/interruption qualification remain unimplemented.

05:46 UTC: the bounded-session five-pair prefix measurements are complete and
exact on all panels. Normal/trial medians are **1.321884/1.331085** (mature
3k/100/100), **1.531036/1.539972** (mature 10k/100/30), and
**4.220072/4.170401 s** (early natural 10k/100/100). Wins are respectively
**2/5, 2/5, 4/5**. Two reusable graphs cost ~4-6 ms to prepare, INCLUDED in
these measurements. Target control readback decreases from **43,700 to 22,460
bytes** per 512-actor prefix, but that alone does not establish useful speed.
`basket_gpu_conditional_session_paired_prefixes_20261005.json` records all
paired times, preparation, memory release and exact array/counter/metadata gates.

An independent seven-pair target confirmation remains exact but wins only
**5/7**: normal/trial medians **4.147594/4.114620 s**, ~0.8% and overlapping
variation. **Do not promote**, and do not spend a complete-cycle/long economy
on this inconclusive standalone session control. The proposed COMPLETE actor
graph still requires distinct testing; this negative control does not implement
or invalidate that design.
`basket_gpu_conditional_session_target_confirmation_20261005.json`.

Nested host-submitted conditional graphs also pass **120 tiny bounded cases**
in `cuda_nested_conditional_graph_litmus_20261005.json`: outer/inner zero paths,
4-by-128 bounded work, independently capped outer/inner requests, injected
inner failure followed by reset/recovery, pre-requested stop, cooperative
all-writer visibility and resource destruction across the same 12 geometries.
These are scalar counters, NEVER future actor data or a population clearing
phase. This closes a nested-API prerequisite, not economic or speed acceptance.

**15 resource gates** pass (1.92 s), including invalid geometry and occupancy
BEFORE graph API allocation, forced instantiation failure destroying its parent
graph, subsequent healthy launch, bounded two-entry session cache, parameter
change eviction, explicit/idempotent close and the original large-chunk limit.
JUnit: `gpu_conditional_resource_gates_20261005.xml`. The final combined focused
regression including the two new test files is running alone at this timestamp.
The normal GPU source and protected DLL remain unchanged.

Next IMPLEMENTATION gate, only in a later authorized window: a single actor
with the SAME five stage kernels, both bounded session bodies, immediate
scatter and reciprocal publication. Use a device actor-index parameter wrapper
around the original kernels, not a fused rewrite. Bind only the live actor's
observed local workspace at its turn. Each dependency must precede the next
stage; any NaN/error must stop the graph BEFORE scatter/publication and invalidate
the owner. Validate stage-by-stage full native traces, including random-link
refresh, then repeated 1..8 serial actors. Treat a work bound as insufficient
for UI latency: measure maximum batch duration and retain a host stop/reporting
boundary before considering population cycles. GPU reset/common culture close
and normal metrics/checkpoints keep their existing period boundary. Only then
inclusive paired full target cycles and mature checkpoints may justify promotion.

05:57 UTC final regression is complete: **1,507 passed**, zero failures/errors/
skips, **483.63 s**, saved manifest/JUnit:
`gpu_targeted_regression_20261005_final.{json,xml}`. This includes the historical
focused matrix plus conditional ABI/native/resource tests, NOT all historical
project tests or mature thousands-cycle economic qualification. Explicit
compile-only validation covers **45 Python files** with source hashes in
`gpu_compile_check_20261005_final.json`; protected normal CUDA/Rust hashes match.
Whitespace checks pass. The final single/nested litmus reruns each pass **120
cases** in `cuda_{nested_,}conditional_graph_litmus_final_20261005.json`.
All heavy measurement/test workers have exited; only the bounded own Idle
sleep helper remains for the final deadline cleanup. No production DLL/source
replacement, installation, power-plan change, Git push or long economy occurred.

Decision: normal GPU stays default for experiments; no new control is promoted.
The complete target c14..16 results above (**40-41 s vs Rust 70-84 s**) remain
the latest full normal measurement, with the precise reporting/I/O and early
state qualifications already stated. The reusable complete actor graph remains
a distinct future gate, not implemented success. **10 s target remains unmet.**

06:00 UTC administrative closure: own bounded helper is inactive/exited
(status timestamp 06:00:02 UTC); all Python workers are gone. Existing nightly
heartbeat status is verified PAUSED after the native automation update,
preserving its original prompt/schedule/target. No next-night work is scheduled.

### 2026-10-05 Daytime: Complete Device-Indexed Actor Graph

The human explicitly authorized the next experiment after the overnight window
closed. The old automation remains paused. New measurements use scoped
AwakeGuard, Idle priority and eight Rayon workers; no competing heavy job.

`basket_gpu_actor_graph_probe.py` records the SAME preparation, consumption
exchange, production/surplus, surplus exchange and period closing kernels as
separate graph nodes. Source wrappers only load actor/cycle indices from device
control and guard publication after failure. Each session gathers live direct
contacts, scores the entire choice set, runs the unchanged specialized normal
session kernel to completion and immediately scatters/replays reciprocal links.
Neither future actors nor a common subsistence-clearing phase are prepared.
One reusable nested conditional graph supports 1..8 consecutive SERIAL actors;
nonconsecutive/repeated actor requests keep their original order. Graph storage
is O(1) per owner, not one captured population per actor. The driver SDK ABI and
actual compiled cooperative occupancy gates remain mandatory.

`benchmark_basket_gpu_actor_graph.py` is a new isolated reproducible driver;
production CLI, Rust DLL and normal GPU dispatch are not changed. Graph
preparation is INCLUDED in elapsed time and separately recorded. Warm-up source
compilation, checkpoint load, owner import and parity-only export are excluded.
Both sessions retain every normal native trace field. Explicit trace-copy test
nodes (tests only, not the timing variant) check each attempt of both sessions
against the native-verified normal GPU trace. NaN, nonterminating-body work cap,
pre-requested stop, failed instantiation, occupancy, graph reuse/destruction,
live cycle RNG, configuration/capacity rejection and compact transfers are gates.
Pre-requested stop does NOT claim concurrent cross-stream cancellation.

Five alternating matched 512-actor prefixes per panel, with every state array,
counter, scalar and unchanged metadata exact against independent Rust:

| Source | Normal Median | Graph-1 | Graph-4 | Graph-8 | Graph-8 Time Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mature 3k/100/100 c500 | 1.285922 s | 1.174276 s | 1.106177 s | 1.094167 s | 14.91% |
| Mature 10k/100/30 c2000 | 1.558861 s | 1.398478 s | 1.324547 s | 1.311613 s | 15.86% |
| Natural 10k/100/100 c13 | 4.124416 s | 3.967959 s | 3.872374 s | 3.846541 s | 6.74% |

Graph-8 wins all five pairs in EVERY panel. Compact return traffic is 1,536
bytes per 512-actor prefix (24 bytes per eight-turn batch). The measured maximum
batch wall durations across these prefixes are 0.241 s / 0.028 s / 0.083 s,
respectively, including host launch/control wait, not pure device busy time.
The 0.241 s outlier is important: an eight-turn WORK bound is not a guaranteed
UI/wall-time bound. Smaller batches remain available without economic changes.
Artifact: `basket_gpu_actor_graph_paired_prefixes_20261005.json` (60 trials).
These are NOT full cycles or evidence that the 10-second target is achieved.

Initial development gates exposed test-fixture errors (a NaN hidden by the
original fmax and an expected preparation made from different input prices),
not a native/economic divergence. The injected nonterminating-body test exposed
loss of the failure chunk diagnostic on entering the skipped second session;
the helper now retains that diagnostic. The lifecycle/trace subset passes 24
tests after repair. The final complete matrix and paired three whole cycles
with normal reporting and final independent checkpoints are the next gates.

Completed whole-cycle gate: ONE matched restart pair per panel, THREE successive
cycles per variant, not three independent repetitions. All state arrays,
counters, market scalars, snapshots and histories are exact Rust each cycle.
Both independent GPU/Rust final checkpoints are included in each variant's
third timing; metrics/history are included every cycle. No load/import/compile
or parity-only export is timed. First graph preparation is included (5.6 ms
target / 5.8 ms mature). `basket_gpu_actor_graph_whole_cycles_20261005.json`:

| Source / Cycle | Normal GPU | Actor Graph-8 | Rust Control (Normal / Graph Trial) |
| --- | ---: | ---: | ---: |
| 10k/100/100 c14 | 38.372215 s | 35.865651 s | 64.316134 / 61.422098 s |
| 10k/100/100 c15 | 38.161603 s | 35.799043 s | 64.929087 / 61.434759 s |
| 10k/100/100 c16, checkpoint | 40.090755 s | 36.918172 s | 61.119218 / 60.407169 s |
| 3k/100/100 c501 | 6.633498 s | 5.484422 s | 11.936466 / 11.358856 s |
| 3k/100/100 c502 | 8.668411 s | 8.077997 s | 19.457095 / 18.983592 s |
| 3k/100/100 c503, checkpoint | 7.626772 s | 6.767591 s | 13.144607 / 13.353780 s |

Graph wins every paired cycle. Median reductions are 6.53% target and 11.27%
mature; these period pairs are dependent, not new independent speed samples.
Target accepted counts remain 1,711,092 / 1,711,506 / 1,706,595. Actual maximum
eight-turn wall intervals are 0.102 s target / 0.242 s mature, not a guarantee
for later harder states. Compact three-cycle returns fall from 1,622,280 to
90,000 bytes target and 391,720 to 27,000 bytes mature. Checkpoints are under
`tmp/gpu_actor_graph_whole_cycles_20261005/panel{0,1}_{gpu,rust}_{0,8}_0`.

Final lifecycle hardening additionally rejects host-score validation before
import, binds request transfers to the owning stream, and rebuilds instead of
replaying stale graphs after a kernel/grid/key-buffer identity change. These
do not change the arithmetic or actor scheduling. **270 focused regression
tests pass**, no failures/errors/skips, 167.14 s; exact manifest/source hashes:
`basket_gpu_actor_graph_regression_20261005.{json,xml}`. The strengthened nine
two-session trace cases additionally compare DIRECT Rust traces: decision/
accepted quantity fields 0..6 exact, double diagnostic fields 7..9 within the
existing 2e-14 relative gate, and all fields bit-exact to normal GPU. JUnit:
`basket_gpu_actor_graph_direct_native_traces_20261005.xml` (9 passed). These
strengthen existing cases rather than inflating the unique-case count to 279.

Three final-source alternating target prefix pairs confirm the gain after
hardening: normal median 4.069816 s, graph-8 3.827493 s, 5.95% time saved,
3/3 wins, all fields/counters/scalars/metadata exact. Preparation remains
included. `basket_gpu_actor_graph_final_prefix_confirmation_20261005.json`.
This also records the final owner source hash; earlier timings retain their
actual pre-hardening source hashes for reproducibility.

Decision: retain this isolated computational candidate and the protected
controls. Do NOT silently replace production/normal GPU dispatch, infer mature
10k macro behavior from early cycles, or call the 10-second target achieved.
The result is about 36 s per tested target period, not a 4x device-compute gain.
Next worthwhile gate is exact reuse of the frozen quote/score matrix between
ONE actor's consumption and surplus sessions (as the Rust dependency-index
reuse already exploits). Audit all price/role/effective-transparency inputs
and compare them bitwise on-device before reusing keys; rebuild if any changes.
Continue gathering live inventories/needs/contacts and resetting all dynamic
eligibility, frontier and target caches. This is memoization of an identical
full choice set, NOT pruning options or sharing future actor information.
Measure it as a separate paired graph-8 control before retaining it; its gain
is not yet established. The inner row/quantity/replan cost still dominates.

### 2026-10-05: Exact Same-Actor Memoization, Negative Controls

Implemented isolated `basket_gpu_score_reuse_probe.py`, using the retained
ordered complete-actor graph. It compares EVERY packed quote input by f32 bits
before reusing the immutable raw score matrix between consumption and surplus.
Live inventory/needs/contact observations are gathered again. The unchanged
score-control reset initializes quantity, rejection, frontier, observation,
dependency and target caches anew. There is no cross-actor reuse, hash collision,
tolerance, pruning, changing trade order or future-agent information.
Changed price/role/effective transparency or cache identity forces exhaustive
rescoring. A newly substituted peer with identical quotes may correctly reuse
scores, but its live quantities and actual ID are still gathered afresh.

Two launch forms are tested: an extra nested one-shot conditional graph and a
guarded exhaustive scorer that exits immediately on a cache hit. The guarded
scorer's body is source-checked against the literal original arithmetic. The
final conditional form fuses invalid-flag reset into comparison preparation.
The INITIAL separate-reset form is retained in
`basket_gpu_score_reuse_paired_prefixes_20261005.json`; it must not be confused
with the later final-source pairs below.

Five alternating, independently restarted 512-actor pairs per panel; first
graph preparation INCLUDED, compile/load/import/parity-only export excluded.
Normal cycle reset, all configured goods/friends, no reports/market close or
checkpoint I/O. Controls are graph-8, NOT older normal-host GPU dispatch.
Every array/counter/scalar/cycle/history matches an independent Rust prefix.

| Panel | Graph-8 / Conditional Seconds | Wins | Graph-8 / Guarded Seconds | Wins |
| --- | --- | --- | --- | --- |
| mature 3k/100/100 c500 | 1.100406 / 1.093945 | 4/5 | 1.099548 / 1.095317 | 4/5 |
| mature 10k/100/30 c2000 | 1.298093 / 1.298788 | 4/5 | 1.297670 / 1.296261 | 4/5 |
| early natural 10k/100/100 c13 | 3.839064 / 3.836062 | 4/5 | 3.819109 / 3.816500 | 4/5 |

Artifacts: `basket_gpu_score_reuse_conditional_final_paired_prefixes_20261005.json`
and `basket_gpu_score_reuse_guarded_paired_prefixes_20261005.json`. Every reuse
trial has counts [512 first scores, 0 second rescoring, 512 hits]. Despite 100%
hits, target median reductions are only 0.078% / 0.068%; mature reductions are
below 1% or negative, with mixed pair directions. REJECT as default optimizations.
Do not spend inclusive economy cycles confirming these negligible timings.

Correctness: the combined regression passed **405 cases** (433.023 s), then
the final reuse-specific file passed **129 cases** (253.074 s), including later
added peer replacement, invalid metadata, first-session NaN and both exhaustion
policies. These suites OVERLAP; do not sum them as 534 unique cases. Existing
common controller cases remain unchanged. Direct traces of both sessions match
normal GPU in ALL fields; direct Rust fields 0..6 are exact, double diagnostics
7..9 use the existing 2e-14 relative gate. JUnit files:
`basket_gpu_score_reuse_regression_20261005.xml` and
`basket_gpu_score_reuse_final_cases_20261005.xml` (zero failures/errors/skips).

#### Guarded Exact Source-Budget Cache

The refreshed row/target profile suggested repeated summation of the actor's
source budget. Implemented `basket_gpu_exact_budget_probe.py` as an INDEPENDENT
candidate, not stacked with score reuse. For nonnegative f32 source values with
exponent span <= 53-24-ceil(log2(G)), every ascending partial sum AND each
monotone source delta are exactly representable in f64. Within that conservative
range, update only the changed own-need source after accounting's barrier.
Out-of-range/nonfinite/negative/decreasing values permanently disable this
session's cache and keep the original ascending sum for queries. Reset on every
session. Skip preparation entirely when the reserve parameter cannot use it.
No gain is inferred from algebraic equivalence of rounded sums.

Standalone properties check **49920 sum snapshots**, including a 2^53 rounding
counterexample that MUST fall back, empty budgets, subnormals, invalid values,
span boundaries and changing sources. The initial property harness's direct
CUDA subnormal conversion failed before economic trials; preserve its JUnit
as `basket_gpu_exact_budget_initial_20261005.xml`. The harness now widens those
inputs by raw bits; the guard reads the exponent from f64 bits, avoiding a
round-trip conversion. Normal `Local.source` arithmetic is NOT changed.
Final **31 targeted cases pass** (57.190 s), including nine two-session DIRECT
Rust trace cases, repeated/nonconsecutive actors, every native array/counter,
three complete small cycles/history/reports at both reserve/exhaustion settings,
and bounded smaller-attempt tail allocation. Final JUnit:
`basket_gpu_exact_budget_final_gate_20261005.xml` (zero failures/errors/skips).

`basket_gpu_exact_budget_paired_prefixes_20261005.json`, same five-pair scope:

| Panel | Graph-8 / Exact Budget Seconds | Wins |
| --- | --- | --- |
| mature 3k/100/100 | 1.104233 / 1.106491 | 1/5 |
| mature 10k/100/30 | 1.301289 / 1.319545 | 0/5 |
| early natural 10k/100/100 | 3.838730 / 3.846213 | 0/5 |

All state/counter/scalar/metadata fields remain exact, but all target pairs and
all 10k/30 pairs lose. REJECT promotion. Source inspection/profiling alone did
not establish that this particular loop was frequent in the chosen inputs.

Read-only atomic audit `basket_gpu_exact_budget_query_audit_20261005.json`
then confirms **ZERO actual cached OR original budget queries in ALL three
prefixes**. Enabled/disabled initializations are 0/1024 (3k), 450/574 (10k/30),
0/1024 (target). The target's ACTUAL media-reserve bias is 0, NOT 0.5; 10k/30
uses 0.5 with acceptance threshold 2 but never enters this branch in this
prefix. Effective configs are recorded, not changed to favor the experiment.
Do not generalize the zero-query observation to all seeds/periods/settings.
An initial audit source-anchor mismatch failed BEFORE launch; the explicit
rejection artifact is kept as `basket_gpu_exact_budget_query_audit_anchor_rejection_20261005.json`.
The corrected observer matches Rust in all three panels. Instrumented seconds
are NOT speed benchmarks. Source guard failures are not economic mismatches.

#### Refreshed Retained Actor-Graph Profile And Next Candidate

`basket_gpu_actor_graph_inner_natural_target_profile_20261005.json` preserves
all 512 actors, 199428 proposals/195135 accepts and native fields/counters/
metadata. Instrumented prefix 3.959692 s; critical intervals total 3.618815 s:
row search/grid wait 1.726473, quantity planning 0.811435, accounting 0.435874,
invalidation 0.179930, common refresh 0.197814, commit/grid wait 0.153358,
winner 0.089285, initialization 0.024646. Includes instrumentation/preemption;
NOT exclusive GPU busy time, a whole cycle, or a long mature target run.
Block observation/target/scan totals OVERLAP and must NOT be added to those.

Next proposal, NOT IMPLEMENTED: first audit the actually used local-liquidity
target branches. If breadth division/sqrt is frequent, test a tiny exact
per-session table of k/K and sqrt(k/K) for all integer accepting counts 0..K,
where K is this actor's known DIRECT contacts. Rebuild from this session's IDs,
compute the SAME f64 operations, and fall back for inconsistent counts. This
does not discretize real-valued input or add social/global information. Gate
all counts/missing contacts, tiny histories, full traces and three-cycle parity;
measure against graph-8. Do not resurrect rejected row speculation, rank bins,
bitsets, inverse lists or offer-disable heuristics under a different name.

Decision: normal GPU and production Rust are unchanged. Retain these memoization
sources/tests/JSON as explicit negative controls ONLY; protected actor-graph
dispatch stays the same. No new whole-cycle claim, deployment, install, DLL
replacement, Git push or long economy. Last complete target gate is still the
prior 35.80-36.92 s, not 10 s. Current verification/measurement manifest:
`experiment_results/basket_gpu_memoization_summary_20261005.json`.

### Exact Session Acceptance Fractions And Roots (05 Oct, Next Bounded Gate)

Read-only `scripts/audit_basket_gpu_breadth.py` observes ACTUAL target use with
atomic counters, not estimated source complexity. All three normal-reset
512-actor prefixes match independent optimized Rust arrays/counters/market
scalars/cycle/history. No top-k, extra social information or heuristic changes.

| Checkpoint | Breadth Divisions | Liquidity Sqrts | Reserve Sqrts |
| --- | ---: | ---: | ---: |
| mature 3k/100/100 c500 | 123314 | 123023 | 0 |
| mature 10k/100/30 c2000 | 161202 | 107441 | 0 |
| early natural 10k/100/100 c13 | 387968 | 332163 | 0 |

`basket_gpu_breadth_query_audit_20261005.json` includes effective configs and
both known/accepting-count histograms. Its times include observer atomics and
are NOT speed measurements. The target activates all configured 100 slots;
its early contact network is still developing, not artificially filled/capped.
The initial strict source-anchor rejection happened before kernel launch; retain
`basket_gpu_breadth_query_audit_anchor_rejection_20261005.json` separately.

`basket_gpu_breadth_probe.py` derives only mathematical k/K and sqrt(k/K),
using the SAME f64 division/sqrt for every k=0..K. K is counted from this
session's current direct IDs. Rebuild once per session in existing barriers;
no new synchronization, cached market signal or permanent eligibility flag.
Skip preparation for consumption and when both relevant parameters are off.
Bounds/K mismatches fall back to the original expression. Store only 2F+3
doubles in a trace TAIL; configured attempt capacity/publication fields are
unchanged, also after reducing a later attempt limit. Neither rejected score
reuse nor the source-budget cache is stacked onto this candidate.

Focused gate: 32 tests pass, 38.50 s, zero failures/errors/skips, recorded in
`basket_gpu_breadth_final_gate_20261005.xml`. All 33153 integer k/K cases
through K=256 and six guard fallbacks match the CPU fractions/roots as uint64
bits. Native turn cases cover G3/24/100/129, F4/8/30/100, chunks1/3/128,
threads64/128/256, missing contacts, repeated/nonconsecutive actors and tiny
positive histories. Six three-period cases cover enabled/disabled stock biases,
both exhaustion policies, no initial contacts, recent-count/mod3 storage,
reports/history and subsequently smaller trace capacity. Nine direct trace
cases preserve EVERY normal GPU attempt field; native fields 0..6 are exact,
diagnostics 7..9 use the existing 2e-14 relative gate. Initial JUnit rejection
`basket_gpu_breadth_initial_20261005.xml` was a test's unsupported native
max_attempts keyword AFTER successful full-cycle parity, not an economic
divergence. The bounded subtest now uses normal GPU with the same attempt cap.

`basket_gpu_breadth_paired_prefixes_20261005.json`: five independent alternating
restart pairs per panel, same graph-8 control, first graph preparation INCLUDED,
load/import/compile/parity-only exports excluded; no reports/checkpoints here.

| Panel | Graph-8 / Table Median Seconds | Time Reduction | Pair Wins |
| --- | --- | --- | --- |
| mature 3k/100/100 | 1.101733 / 1.081878 | 1.802% | 4/5 |
| mature 10k/100/30 | 1.303446 / 1.288373 | 1.156% | 5/5 |
| early natural 10k/100/100 | 3.843541 / 3.823137 | 0.531% | 5/5 |

Then `basket_gpu_breadth_whole_cycles_20261005.json` gates three successive
COMPLETE periods per variant/panel. Reports/history/snapshots are included;
the third period independently saves normal GPU, candidate GPU and both
matched Rust checkpoints in `tmp/gpu_breadth_whole_cycles_20261005`.
All fields, counters, scalar metadata and reports remain EXACT against Rust.
This is ONE restart pair/panel, not three independent repeated benchmarks.

| Period | Graph-8 Seconds | Table Seconds | Rust Control / Trial Seconds |
| --- | ---: | ---: | --- |
| target c14 | 35.859793 | 35.732299 | 62.450436 / 61.339470 |
| target c15 | 35.847086 | 35.729137 | 60.447690 / 62.712384 |
| target c16 + checkpoint | 37.173966 | 37.171798 | 58.787914 / 61.770930 |
| mature 3k c501 | 5.506128 | 5.468540 | 12.276306 / 12.285703 |
| mature 3k c502 | 8.048974 | 8.055630 | 20.172629 / 21.019634 |
| mature 3k c503 + checkpoint | 6.745977 | 6.860082 | 14.378311 / 15.244463 |

Decision: NOT promoted. Target median reduction is only 0.356%; mature median
is 1.691% slower with mixed directions, including checkpoint noise. No claim
that this proves a general slowdown, but no useful inclusive benefit gate
either. Retain source/tests/JSON as an isolated measured candidate; default
actor graph, protected native DLL and normal CUDA source hashes stay unchanged.
All jobs use Idle/eight Rayon workers/scoped AwakeGuard, never competing
CPU/GPU measurements. No production CLI, installation, power-plan change,
Git push, long economy or overnight automation continuation.

Next: audit actual nonnegative f32 observation exponent spans to assess a
guarded EXACT parallel sum. If range <=53-24-ceil(log2(F)), all possible f64
partial sums are exact; otherwise keep ascending addition. Prove guard and
every ordered/reference sum including boundary/subnormal/negative/nonfinite
inputs, then test full traces/periods before paired measurements. This is NOT
the rejected subtract/add or observation-prefix cache, nor unconditional
reassociation. It is NOT yet implemented/benchmarked. Ten seconds and long
multi-seed mature 10k/100/100 macro qualification remain unmet.

Final controller/table regression: **136 pass**, 208.638 s, zero failures,
errors or skips (`basket_gpu_breadth_regression_20261005.xml`). This INCLUDES
the earlier 32 cases; do not add the counts as 168 unique tests. Five changed
Python files pass `py_compile`, and `git diff --check` reports no errors.
The normal and candidate cooperative occupancy limits are 304 and 228 blocks;
both safely cover the measured 76-block grid. This metadata does not establish
an occupancy cause for the mixed whole-cycle result. Closing hashes, exact
gates, measurement scopes and the no-promotion decision are recorded in
`experiment_results/basket_gpu_breadth_summary_20261005.json`. All jobs ended.

### Guarded Exact Parallel Observation Sums (05 Oct, Inclusive Gain)

First audit the ACTUAL terms in normal ordered row work, with all arithmetic
unchanged: `scripts/audit_basket_gpu_observation_sum.py`. Three normal-reset
512-actor prefixes match independent optimized Rust arrays/counters/scalars/
cycle/history. Atomic counts and exponent histograms are diagnostic only;
the instrumented seconds are NOT speed measurements. Artifact:
`basket_gpu_observation_sum_query_audit_20261005.json`.

| Panel | Consumption Rows / Both Eligible | Surplus Rows / Volume Eligible / TCE Eligible |
| --- | --- | --- |
| mature 3k/100/100 c500 | 52230 / 52230 | 87257 / 87257 / 87257 |
| mature 10k/100/30 c2000 | 55727 / 4633 | 106201 / 16458 / 106201 |
| early natural 10k/100/100 c13 | 77951 / 77951 | 219584 / 219584 / 219584 |

No negative/nonfinite summed term is observed here. Wide ranges DO occur:
89743 of 106201 mature 10k/30 surplus volume rows require ordered fallback.
Never infer that unconditional f64 reassociation is safe from the target alone.

Proof: let each nonzero term be an exactly widened nonnegative f32 value,
with floor exponents emin..emax and at most 24 significant bits. Every term
is an integer multiple of 2**(emin-23), with coefficient <2**(emax-emin+24).
At most F terms sum to a coefficient <F*2**(span+24). If
span <=53-24-ceil(log2(F)), every subset coefficient is <2**53, so every
f64 partial sum, ascending OR tree, is exact. Zeros do not widen the range;
subnormal f32 terms have fewer significant bits and obey the same proof.
The f32 exponent range cannot overflow/underflow f64 here. This guard is NOT
a license for arbitrary f64 inputs. Negative/nonfinite/wide terms use the
original ascending loop, independently for volume and accepted-contact TCE.

`basket_gpu_observation_sum_probe.py` isolates three literal-source candidates:

1. `guarded`: parallel f64 sums plus exact warp/block integer count/range
   reductions; original IDs, positive acceptance mask and ordered fallbacks.
2. `skip-consumption`: omit row observation warming ONLY for deal=2, whose
   maximum-need branch returns without reading any observation. No removal of
   consumption alternatives/needs; surplus sessions still rebuild observations.
3. `combined`: both changes, without previously rejected caches or arithmetic
   approximations. Warp-row mode retains its original ordered Local.observation.

The guard keeps the original subnormal-preserving observation_count widening.
The candidate adds one block barrier for warp partials, retains outside
publication barriers, and never modifies trace capacity/publication fields,
quantity/price arithmetic, actor/trade ordering, invalidation or local knowledge.
Default actor graph, normal CUDA and protected Rust DLL remain unchanged.

Initial gate `basket_gpu_observation_sum_initial_20261005.xml`: **81 pass**,
95.630 s, 113 deselected, zero failures/errors/skips. This includes 54 new
tests and 27 direct trace cases, not 81 plus those same tests again. Later
regression extends range boundaries, pre-Ampere shuffle fallback, max-attempt
shrinking, warp rows, failure ordering and checkpoint resume; see closing gate.

Each following JSON contains FIVE alternating independent 512-actor restart
pairs per panel. First graph preparation included; load/clone/import/compile/
parity-only exports excluded. No normal reports or checkpoint I/O in prefixes.
All arrays/counters/scalars/cycle/history match Rust in EVERY pair. State
equality uses array_equal, not a claim of bitwise equality for signed zeros.

| Mode / Panel | Graph-8 / Candidate Median Seconds | Time Reduction | Pair Wins |
| --- | --- | ---: | --- |
| guarded / mature 3k/100/100 | 1.099435 / 0.880106 | 19.949% | 5/5 |
| guarded / mature 10k/100/30 | 1.304835 / 1.262521 | 3.243% | 5/5 |
| guarded / early 10k/100/100 | 3.841687 / 3.385241 | 11.881% | 5/5 |
| skip / mature 3k/100/100 | 1.107501 / 1.092307 | 1.372% | 5/5 |
| skip / mature 10k/100/30 | 1.308153 / 1.295466 | 0.970% | 5/5 |
| skip / early 10k/100/100 | 3.841109 / 3.752607 | 2.304% | 5/5 |
| combined / mature 3k/100/100 | 1.101611 / 0.875989 | 20.481% | 5/5 |
| combined / mature 10k/100/30 | 1.299002 / 1.251165 | 3.683% | 5/5 |
| combined / early 10k/100/100 | 3.842244 / 3.362515 | 12.486% | 5/5 |

Artifacts: `basket_gpu_observation_guarded_paired_prefixes_20261005.json`,
`basket_gpu_observation_skip_consumption_paired_prefixes_20261005.json`,
`basket_gpu_observation_combined_paired_prefixes_20261005.json`. Explicit
`--observation-mode guarded|skip-consumption|combined` in
`scripts/benchmark_basket_gpu_actor_graph.py` prevents accidental stacking
with score reuse, exact budget or the acceptance table. Actual configurations
and kernel/source hashes are recorded, rather than inferred from folder names.

The combined gate then advances each variant through THREE successive COMPLETE
periods: `basket_gpu_observation_whole_cycles_20261005.json`. Normal metrics/
reports/history/snapshots are included. Third-period I/O saves independent
control/candidate GPU AND their Rust checkpoints under
`tmp/gpu_observation_whole_cycles_20261005`. First preparation included;
load/import/compile/parity-only exports excluded. This is ONE restart pair
per panel, NOT three repeated restarts. All 18 GPU periods match their Rust
oracle, with identical attempted/accepted counts in paired periods.

| Period | Graph-8 Seconds | Combined Seconds | Rust Control / Trial Seconds |
| --- | ---: | ---: | --- |
| target c14 | 35.928473 | 31.595734 | 64.287145 / 62.490955 |
| target c15 | 35.983400 | 31.431974 | 65.436258 / 64.526514 |
| target c16 + checkpoint | 37.186645 | 32.704867 | 66.375624 / 60.132416 |
| mature 3k c501 | 5.472876 | 4.455716 | 11.752042 / 11.791132 |
| mature 3k c502 | 8.071118 | 6.635109 | 19.104960 / 19.763346 |
| mature 3k c503 + checkpoint | 6.730106 | 5.585805 | 13.565707 / 14.176702 |
| mature 10k/30 c2001 | 19.283235 | 18.604514 | 16.169175 / 15.956156 |
| mature 10k/30 c2002 | 19.211470 | 18.632598 | 16.148916 / 16.461777 |
| mature 10k/30 c2003 + checkpoint | 19.967842 | 19.436288 | 17.915069 / 18.272849 |

Inclusive median time reductions are **12.194% / 17.003% / 3.374%** for
target / mature 3k / mature 10k/30, with nine of nine matched periods faster.
Retain the combined candidate as the next isolated GPU optimization reference;
this is a useful inclusive gain, unlike the earlier acceptance table. Do not
promote either independent-only mode as another permanent economic path.
The protected production reference and normal GPU control stay available.
Mature 10k/30 still runs faster in Rust: no universal GPU win is claimed.

The target activates all 100 configured friend slots and goods, but is an
EARLY natural c13-c16 state, not a mature full contact network. The 31.43-32.70
second complete periods are NOT the 10-second goal, a thousands-cycle forecast
or multi-seed macro qualification. No long economy, production dispatch,
installation, power-plan change, Git push or resumed overnight automation.

Next bounded direction: refresh profiling for this combined source; then test
fusing widening into the guarded tree to remove temporary shared observation
write/read plus a barrier. Keep the original widening and ascending fallback
for the same known/accepting terms, with traces/refill/failure/period gates
before paired timing. Fusion is NOT yet implemented or measured. Do not
reintroduce speculative quantities, prefix sums or discarded global clearing.

Closing regression `basket_gpu_observation_sum_regression_20261005.xml`:
**413 pass**, 239.423 s, zero failures/errors/skips. This INCLUDES the initial
81 cases; do not report 494 unique tests. The 42 sum-property cases check
**10752 rows**, with volume/TCE sums and known/accepting counts, using BOTH
native integer reducers and a test-forced pre-Ampere shuffle fallback.
F=1/3/17/30/100/129/256, threads64/128/256, zeros/signed zeros, subnormals,
near-53-bit coefficients, guard-boundary/above-boundary inputs, large/tiny
f32 values, negative/Inf/NaN fallbacks and unknown IDs are covered.
Non-NaN outputs match ascending CPU sums as uint64 bits; NaNs match category.
Other tests cover every normal GPU trace field, direct native fields0..6 exact
and diagnostics7..9 at the existing 2e-14 relative gate, native complete-turn
order/refill, reports/history, smaller later attempt capacity, warp-row path,
fail-closed publication, graph resource cleanup and checkpoint continuation on
Rust followed by candidate reimport. Broader normal session/market/reset tests
remain passing. The sole PytestCacheWarning is an existing cache-path permission
denial, not a correctness failure; no protected cache or unrelated file is edited.

Refresh the SAME-source controller/candidate profiles via explicit
`--actor-graph-batch 8 [--observation-mode combined]` in
`scripts/profile_basket_gpu_inner.py`. Source-composition anchor tests pass.
Both 512-actor profiles preserve Rust arrays/counters/scalars/cycle/history,
with 199428 proposals, 195135 accepts and 200452 search iterations each:

| Diagnostic Interval | Control Seconds | Combined Seconds |
| --- | ---: | ---: |
| row search and grid wait | 1.724131 | 1.233796 |
| quantity planning | 0.810638 | 0.806216 |
| accounting | 0.435017 | 0.434632 |
| total instrumented prefix | 3.950256 | 3.458838 |

Artifacts: `basket_gpu_observation_control_inner_profile_20261005.json` and
`basket_gpu_observation_combined_inner_profile_20261005.json`. Timers include
waits/preemption/instrumentation. Summed per-block observation/target/search
times OVERLAP and must not be added to critical intervals. These are diagnostic
samples, not another independent speed benchmark. The exchange/replan remains
the main critical path; removing the extra shared observation staging/barrier
is the next bounded experiment, not an implemented speed gain.

Control/combined cooperative occupancy limits are 304/228 blocks for G100/F100
and 228/228 for G100/F30, all safely above the actual 76-block grid. No occupancy
cause is inferred merely from these limits. Six changed Python files pass
py_compile; git diff --check has no errors (existing CRLF notices only), and
new Python sources have no trailing whitespace. Protected normal sources/DLL
are hash-verified unchanged. Closing hashes, artifact provenance, exact gates,
scope limits and retention decision:
`experiment_results/basket_gpu_observation_sum_summary_20261005.json`.
Idle/eight Rayon workers/scoped AwakeGuard throughout; all jobs ended. No
install, production dispatch, Git push, long economy or resumed automation.

## 2026-10-05: Direct Observation Fusion And Unchanged-Mask Gate (Negative)

`basket_gpu_observation_fused_probe.py` composes only on the retained combined
observation source. It removes shared row staging and one barrier; all guard,
integer known/accepting masks, raw indexing, manual sold-subnormal widening and
original ascending fallback terms remain. The normal CUDA source is untouched.
`--observation-mode fused` explicitly selects CombinedObservationSumPopulation
as the paired control. The profiler supports composition after the fused source.

Initial JUnit `basket_gpu_observation_fused_initial_20261005.xml`: 1 pass,
1 failure, 224 deselected. The STAGED CONTROL failed its CPU TCE oracle before
running the candidate: the existing bare GPU cast flushes some f32 subnormal
TCE values even with ftz=false. Fix only the property oracle to use that same
device conversion, asserting all normal values and permitted subnormal value/
signed-zero results. Do not alter the model or normal conversion in this trial.
Manual sold widening still preserves accepting-contact positivity. No economic
effect is inferred from TCE below 1e-38 versus EPS=1e-6. Keep the failed artifact.

Corrected JUnit `basket_gpu_observation_fused_final_gate_20261005.xml`: **70
pass**, 35.482 s, 224 deselected, zero failures/errors/skips/warnings. This
includes 42 bitwise property cases / 10752 raw strided rows across F1/3/17/30/
100/129/256 and threads64/128/256, native and forced pre-Ampere integer reducers,
NaN sentinels in nonselected goods, exponent guard boundaries, nonfinite/wide/
negative fallbacks and subnormals. Both staged and fused results match original
ascending widened terms; non-NaN outputs compare as uint64 bits. Small native
turn/trace/refill, three-period report/history, checkpoint continuation,
warp-row fallback and fail-closed cases also pass.

`basket_gpu_common_update_gate_probe.py` is a SEPARATE candidate composed on
combined, never fused. A common list contains own[g] && accept[f*G+g]. The
invalidation writes only own[need/offer] and selected-peer accept[need/offer];
if those four bits are identical, no common membership can change. The final
implementation compares before writing in each bit's unique lane, uses a
shared atomicOr flag reset before the accounting barrier, and publishes at
the original invalidation barrier. Every supply/target/frontier/dependency/
forbidden update is unchanged. Refills immediately trigger the original list
updater. No candidate pruning, stale exhausted flag, extra observation or order
change. No new barrier, Local field or scratch tail in the performance trial.

The first leader-check version had a read/write race against invalidation.
`basket_gpu_common_update_gate_initial_20261005.xml`: 8 pass, 1 FAIL,
251 deselected, 21.398 s. The repeated G100/F100 missing-contact/refill case
detected divergent state. It was repaired BEFORE measuring the candidate.
`basket_gpu_common_update_gate_final_20261005.xml`: **37 pass**, 58.374 s,
251 deselected, zero failures/errors/skips. This includes 512 rounded f32
threshold/equality/role/depletion/refill mask cases, nine exact native/normal
attempt traces, both gate and observer complete turns, small complete periods,
fail-closed/warp paths and checkpoint continuation.

The FIRST observer `basket_gpu_common_update_audit_20261005.json` used the
same racy leader check. Its total/update execution was unchanged and final
state matched Rust, but branch counts are NOT trustworthy. Preserve it as a
superseded diagnostic, not evidence. Corrected observer:
`basket_gpu_common_update_corrected_audit_20261005.json`; every original list
update executes unconditionally, and all states/counters/scalars/history match
Rust. Unchanged/total: 10553/37088 (mature 3k), 19210/59528 (mature 10k/30),
27984/195135 (early target). The old middle-panel 23334/59528 is superseded.
Observer time includes instrumentation/compile and is NOT speed evidence.

Two new JSON benchmarks each contain FIVE alternating independent 512-actor
restart pairs per panel. All 100 goods and configured 100/30/100 direct-contact
slots are active; first graph preparation included, load/clone/import/compile/
parity-only exports excluded. Prefixes have NO normal reports/checkpoint I/O.
All arrays/counters/scalars/cycle/history match optimized Rust in every trial.

| Candidate / Panel | Combined / Trial Median Seconds | Time Reduction | Wins |
| --- | --- | ---: | --- |
| fusion / mature 3k/100/100 | 0.881910 / 0.879030 | 0.327% | 3/5 |
| fusion / mature 10k/100/30 | 1.253414 / 1.351518 | -7.827% | 0/5 |
| fusion / early 10k/100/100 | 3.367301 / 3.340540 | 0.795% | 5/5 |
| common gate / mature 3k/100/100 | 0.885643 / 0.885991 | -0.039% | 2/5 |
| common gate / mature 10k/100/30 | 1.257907 / 1.250711 | 0.572% | 5/5 |
| common gate / early 10k/100/100 | 3.361795 / 3.384344 | -0.671% | 0/5 |

Artifacts: `basket_gpu_observation_fused_paired_prefixes_20261005.json` and
`basket_gpu_common_update_gate_paired_prefixes_20261005.json`. Benchmark flags
are mutually exclusive to avoid stacking unqualified trials. Explicit combined
control labels and both specialized kernel hashes distinguish these from the
previous graph-to-combined gain. REJECT both new candidates: neither offers
useful target AND mature improvement. No large inclusive-period or economic
run is justified. Keep CombinedObservationSumPopulation as the sole next
isolated GPU optimization reference; do not expose the negative controls as
another permanent economic path. Existing protected Rust/default CUDA stay.

The last WHOLE early 10k/100/100 result remains 31.43-32.70 s from the previous
combined gate, not either prefix scaled by population. No new inclusive-cycle
gain, mature-target thousand-cycle forecast or 10-second qualification. Next
split actual winning-transaction arithmetic in read-only profiling and inspect
compiled footprints before another candidate. Accepted-commit latency hiding,
if supported by that diagnosis, is distinct from the rejected pre-quantity
two-lane ratio and all-row speculative prices. Preserve each original operation,
winner, rounded live quantity and binding accounting boundary. Tests, paired
prefixes then inclusive periods remain required before retention.

Closing regression `basket_gpu_fusion_common_gate_regression_20261005.xml`:
**516 pass**, 289.032 s, zero failures/errors/skips/warnings. This includes
the earlier 70 and 37 cases; they are not extra unique tests. Normal session,
actor graph, whole-cycle market/reset/reporting and conditional-graph ownership/
resource/power guards stay passing. The corrected raw property gate preserves
the normal TCE conversion rather than silently redefining numerical behavior.

Compiled-kernel footprint check uses the SAME specialized hashes and NVRTC
flags as paired timings. Static local memory is zero for normal, combined,
fusion and gate. Registers at G100/F100: 64/70/70/70; G100/F30: 68/78/68/78.
Static shared bytes: 8328/8712/4616/8716 respectively. All combined/fusion/gate
cooperative limits are 228 blocks at threads256, above the actual 76-block
grid. Lower shared/register use is not itself a speedup; no spilling or occupancy
cause is established for either regression. Measurements, source/kernel hashes,
artifacts, superseded failures/counts and scope limits are in
`experiment_results/basket_gpu_fusion_common_gate_summary_20261005.json`.

Nine changed Python files pass py_compile to writable tmp. The first default
compile met a preexisting __pycache__ permission denial; it was left untouched.
git diff --check has no errors (existing CRLF notices only), and all nine Python
files plus both updated plans have zero trailing whitespace matches. The normal
CUDA/scorer/default graph, protected Rust DLL and retained combined owner hashes
are unchanged. Eight Rayon workers/Idle/scoped AwakeGuard; every job this round
ended. No persistent helper, installation, long economy, Git push, production
dispatch or resumed overnight automation.

## 2026-10-05: Transaction Detail And Accepted-Only Warp Arithmetic

Implement `basket_gpu_transaction_profile.py` and the explicit
`profile_basket_gpu_inner.py --actor-graph-batch 8 --observation-mode combined
--transaction-detail` option. The composition only inserts marked clocks and
counters; stripping them must recreate the pre-diagnostic source exactly.
No extra barrier or original-operation change is permitted. Bind diagnostics
after ALLOCATED trace capacity to avoid overlap if max_attempts later shrinks.
The 25-case profile/source/native-period gate passes in 36.297 s, zero failures/
errors/skips; its five existing source-composition cases are not new tests.

Three separately executed 512-actor profiles use normal reset, all configured
goods/contacts and independent optimized Rust parity. These are NOT complete
periods, uninstrumented timings or speed forecasts:

| Panel | Proposals | Accepted | Target Misses | Retailer / Consumer Cap Visits |
| --- | ---: | ---: | ---: | --- |
| mature 3k/100/100 c500 | 41843 | 37088 | 0 | 31705 / 8947 |
| mature 10k/100/30 c2000 | 75173 | 59528 | 0 | 39007 / 33959 |
| early natural 10k/100/100 c13 | 199428 | 195135 | 0 | 4883 / 194545 |

Profile artifacts `basket_gpu_transaction_detail_mature3k_20261005.json`,
`basket_gpu_transaction_detail_mature10k30_20261005.json`, and
`basket_gpu_transaction_detail_target_20261005.json` include effective config,
active contacts, all six reason counts, timer units/source hashes/footprints
and count invariants. Instrumented elapsed times are 0.960961 / 1.366813 /
3.589196 s. The early-target detail intervals are 0.007296 s target access,
0.156610 s ratio/quotes, 0.313355 s live caps, 0.054786 s trace/rejection,
0.091246 s accepted flows, 0.160860 s accepted gains/prices and 0.016174 s
commit publication. These nested leader intervals include overhead/stalls and
OVERLAP the outer quantity/accounting intervals; never add them to those totals.
No new target cache is justified by zero misses. Cap checks, then accepted
flow/gain arithmetic, merit separate latency experiments, not a heuristic fix.

`basket_gpu_accepted_commit_probe.py` composes on RETAINED combined only. The
original winner/ratio/live caps/rounded quantity/reason/trace/count sequence is
untouched. After acceptance, the leader publishes ratio/transparency/quantity;
lanes 0/1 prepare original f64 out/peer_out, lanes 2/3 prepare the two original
f32 gain expressions, f64 roots and f32 purchase/sales prices. The both-party
gain flag combines only false contributions with atomicAnd. One first-warp
barrier orders publication and the ORIGINAL block barrier orders accounting;
no grid/block barrier added. Rejected or nonwinning rows do not compute prices.

Initial `basket_gpu_accepted_commit_initial_20261005.xml`: 1 pass / 1 failure,
1.297 s. All seven arithmetic outputs and flags matched BEFORE a mistaken
extra fixture assertion: only one party's root exceeded one. Change only the
fixture input so the intended both-profitable boundary actually holds; preserve
the failed XML. Corrected `basket_gpu_accepted_commit_final_gate_20261005.xml`:
26 pass, 32.777 s, zero failures/errors/skips. Arithmetic property cases cover
6144 inputs at threads64/128/256, EPS, exact/adjacent gain boundaries, tiny/max
f32 prices and broad f64 quantity/ratio/transparency exponents. Non-NaNs compare
as uint64 bits; NaNs match category. The normal/native trace/order/refill,
reports/history, warp/fail-closed and checkpoint continuation gates also pass.
Native diagnostic trace fields7..9 retain their existing rtol2e-14 gate; state
array equality is not a signed-zero bit-equality claim.

`basket_gpu_accepted_commit_paired_prefixes_20261005.json` contains FIVE
alternating independent restarts per panel, with 512 ordered actors and full
configured contacts/goods. First graph preparation included; load/import/clone/
compile/parity-only exports excluded. NO normal reports/checkpoint I/O.

| Panel | Combined / Candidate Median Seconds | Time Reduction | Wins |
| --- | --- | ---: | --- |
| mature 3k/100/100 | 0.881467 / 0.875396 | 0.689% | 3/5 |
| mature 10k/100/30 | 1.262343 / 1.253213 | 0.723% | 5/5 |
| early natural 10k/100/100 | 3.370382 / 3.345119 | 0.750% | 5/5 |

All 30 prefix trials match optimized Rust arrays/counters/scalars/cycle/history.
Candidate static shared memory adds 24 bytes (8712->8736), static local bytes
remain zero. G100/F100 registers stay 70; F30 uses 78->76. Cooperative limits
remain 228 blocks versus 76 used. No occupancy cause or significant whole-cycle
gain is inferred from these footprints or sub-percent prefix improvements.
Inclusive period results and closing decision follow below.

`basket_gpu_accepted_commit_whole_cycles_20261005.json` now contains THREE
complete periods per variant in every panel. Normal snapshots/reports/history,
all states/counters/market scalars and independent final GPU/Rust checkpoints
match the optimized Rust oracle in all 18 GPU periods. Clone/import/compile and
parity-only exports excluded; first graph preparation INCLUDED, final checkpoint
export/write INCLUDED in the last period. This is ONE independent restart pair
per panel, not three repeated restarts or macro qualification.

| Panel / Periods | Combined Seconds | Candidate Seconds |
| --- | --- | --- |
| early 10k/100/100 c14-c16 | 31.806246 / 31.695722 / 33.526562 | 31.896761 / 31.567425 / 33.470555 |
| mature 3k/100/100 c501-c503 | 4.576134 / 6.909216 / 5.933358 | 4.698437 / 6.624714 / 5.925290 |
| mature 10k/100/30 c2001-c2003 | 19.092095 / 19.033381 / 20.224973 | 18.877966 / 18.823931 / 20.174563 |

Median time reductions are -0.285% / 0.136% / 1.122% respectively; total
three-period reductions are 0.097% / 0.977% / 0.812%. Wins are 2/3, 2/3, 3/3
matched periods, not independent statistical replicates. REJECT promotion:
target gain is negligible/mixed despite five prefix wins. Do not call the small
median loss a proven regression; it is insufficient evidence of useful benefit.
Keep accepted-only arithmetic as an explicit negative-control diagnostic, not
production dispatch or a permanent realism variant. Do not stack it with
fusion/common gating/other unqualified caches. Retain combined and protected
Rust. Final separate checkpoints are under `tmp/gpu_accepted_commit_whole_cycles_20261005`.

Rust oracle times are included in JSON as raw validation costs, not used for a
new advertised GPU/CPU ratio. Mature 10k/30 CPU times here are 30.73-34.35 s,
substantially above the earlier 16-18 s; no controlled cause audit was done, so
neither replace the prior findings nor infer hardware or algorithm changes.
The whole early target remains about 32 s (combined 31.70-33.53 s in this round),
not 10 s, mature 10k/100/100 or thousands-cycle/multi-seed phenomenon validation.

Next: selected-dyad ONLY live-bound operand staging alongside the unchanged
leader ratio, before its original quantity checks. Preserve all original f32
effective-needs/subtraction, f64 expressions, branch-specific rejection reasons,
ordered fmin chain and final f32 rounded quantity. Own offer surplus, peer need
surplus and role-specific receiving capacity are read-only until the binding
commit; no across-trade memoization, nonselected-row speculation or additional
information is necessary. Avoid invalid-ID reads and add exact threshold/NaN/
refill/trace/failure gates before pairing against combined. Added warp barriers
may erase benefit; this is an unimplemented hypothesis, not a speed forecast.
Do not return to the previously rejected pre-quantity two-lane ratio or smaller
grid sweeps. If this independent trial also fails, inspect compiled arithmetic
and grid-wait costs before proposing more micro-optimizations.

Closing `basket_gpu_transaction_commit_regression_20261005.xml`: **568 pass**,
424.398 s, zero failures/errors/skips/warnings. This includes the prior 25/26
focused gates, not 619 unique tests; it is a targeted GPU/native/graph/resource/
power regression, not the full historical suite or long macro acceptance.
Six new diagnostic trace cases compare BOTH complete sessions to every normal
trace field and the native oracle (fields0..6 exact, fields7..9 existing
rtol2e-14), for normal/combined at G3/F4, G24/F8, G100/F100 and threads64/128/
256, chunk1/3/128. The extra instrumentation therefore preserves attempted
orders/reasons/quantities as well as final arrays. Source reversibility, arena
capacity shrink, missing contacts, refill, three small complete periods,
accepted-field properties, fail-closed behavior and checkpoint continuation
remain passing. Initial fixture failure is retained and explained, not hidden.

Eight changed Python files pass py_compile using explicit writable tmp outputs;
protected __pycache__ is not edited. git diff --check and changed-file trailing
whitespace checks pass. Protected native DLL, normal CUDA/scorer/default actor
graph and retained combined source hashes are unchanged. The manifest separates
actual experimental specialized-source hashes from inherited normal session
hashes and records both performance panels/compiled footprints:
`experiment_results/basket_gpu_transaction_commit_summary_20261005.json`.
Separate disk reload of all six final pairs passes config/arrays/scalars/cycle/
history parity: `basket_gpu_transaction_commit_checkpoint_readback_final_20261005.json`.
Ephemeral counters are not checkpoint fields; their equality was verified in
the pre-serialization benchmark. The first CPU-only readback also passed but
its unused CuPy import warned about unset CUDA_PATH. Keep its earlier artifact;
rerun with the standard CUDA_PATH/CUPY_CACHE_DIR setup passes without warnings.
These are checkpoint integrity checks, not extra unique pytest cases or timing
evidence. No checkpoint is altered or resumed in either readback.
Eight Rayon workers/Idle/scoped AwakeGuard throughout. All jobs exited, and
the final process snapshot finds no Python worker. No persistent helper,
installation, power-plan change, long economic run, production dispatch, Git
push or resumed overnight automation. Retained target is still about 32 s,
not 10 s; the next selected-dyad bound-staging hypothesis remains unimplemented.

### 2026-10-05: Selected Live Bounds, Grid-Wait And Actual Compiler Audit

`basket_gpu_live_bounds_probe.py` implements the planned isolated candidate on
retained combined. Lanes1..3 prepare ONLY own offer surplus, selected partner
need surplus and role-dependent receiving capacity. Original f32 effective
needs/subtraction, f64 operations, leader ratio and quantity branch/reason/fmin/
rounding order stay intact. No cross-trade cache, extra information or selected
choice/agent reorder. Two warp publications are added; block/grid barriers and
all accounting/invalidation after planning remain byte-identical.

`basket_gpu_live_bounds_initial_gate_20261005.xml`: **26 pass**, 35.631 s.
Includes 6144 property inputs at threads64/128/256 with exact uint64 non-NaN
operands/quantity and exact flags/reasons, NaN category, accepted and every
rejection reason, adjacent f32/threshold/EPS/subnormal/extreme values. Small
normal/native traces, refill, failures, warp fallback, three complete small
cycles/history and checkpoint continuation pass. Native diagnostic fields7..9
keep their existing rtol2e-14 tolerance, not a universal arithmetic-bit claim.

Paired benchmark is explicit `--live-bounds --batches 8 --actors 512 --repeats 5`,
mutually exclusive with other candidates, retaining combined as control.
`basket_gpu_live_bounds_paired_prefixes_20261005.json` contains 30 exact Rust
comparisons (five independent alternating restart pairs per panel):

| Panel | Combined / Candidate Median Seconds | Time Reduction | Wins |
| --- | --- | ---: | --- |
| mature 3k/100/100 c500 | 0.882379 / 0.887415 | -0.571% | 1/5 |
| mature 10k/100/30 c2000 | 1.250254 / 1.267912 | -1.412% | 1/5 |
| early natural 10k/100/100 c13 | 3.363832 / 3.400923 | -1.103% | 0/5 |

REJECT promotion; do not spend a whole-target gate on a consistently losing
prefix. This is not evidence of worse economic heuristics: final states and
attempt gates match. Keep as a named negative-control diagnostic, not another
economic path or stack. Requested G/F are all active; the early target's known
contact network still develops. First graph preparation included, load/clone/
import/compile/parity exports excluded. No normal reports/checkpoint I/O, whole
cycles, mature-target forecast or macro acceptance in these prefix timings.

Compiled trial uses 8740 vs 8712 shared bytes, zero static local bytes, 66 vs70
registers (F100), 76 vs78 (F30). Actual cooperative capacity remains 228 blocks
at 256 threads, vs76 used. Fewer registers did not yield a net timing benefit;
do not assert spilling/occupancy as the cause without dynamic ISA evidence.
Specialized trial hashes:
G100/F100 `1a97886246f0f90c3a43fff796a0bc82792e58aa5a112a26c96349aace1857b4`;
G100/F30 `f0a474d475ac5c90d94b5f9091f8309797d768ac58938f0a270e1892be414272`.
Inherited session_sha256 is still the normal source; use the experimental hash.

`basket_gpu_grid_wait_profile.py` is read-only, not a candidate dispatch. It
brackets the two EXISTING per-iteration barriers with block-leader clocks and
sum/max/call counters in a fixed-capacity trace tail. Stripping marked fragments
restores the original instrumented source; there is no added synchronization.
Transaction-detail and grid-detail arenas cannot be stacked. Initial gate:
`basket_gpu_grid_wait_initial_gate_20261005.xml`, **26 pass**, 42.884 s. Includes
source reversibility, count invariants, missing contacts/refill/subnormals,
allocated capacity with smaller attempt limits, every normal/native attempt
field and three complete small periods/reports/history.

All three diagnostic 512-actor profiles match Rust arrays/counters/scalars/
cycle/history. Run with `scripts/profile_basket_gpu_inner.py --checkpoint <path>
--actors 512 --actor-graph-batch 8 --observation-mode combined --grid-wait-detail
--output <json>`, standard .venv/CUDA_PATH/cache, eight Rayon workers/Idle/Awake.
Artifacts: `basket_gpu_grid_wait_{mature3k,mature10k30,target}_20261005.json`.

| Panel | Iterations | Mean Dirty Rows | Block0 Search Barrier | Block0 Commit Barrier |
| --- | ---: | ---: | ---: | ---: |
| mature 3k/100/100 | 42866 | 48.285 | 0.231954 s | 0.029068 s |
| mature 10k/100/30 | 76197 | 22.169 | 0.410279 s | 0.050937 s |
| early target | 200452 | 21.079 | 1.006891 s | 0.133042 s |

Instrumented wall times are 0.930759/1.328324/3.486201 s. Target block search
barrier sums range 0.968447..1.123661 s; commit sums 0.133042..1.808182 s.
Other blocks wait while block0 commits; these intervals OVERLAP, include waits,
barrier execution/timers/preemption, and are NOT additive exclusive costs or
speed bounds. Added registers (75/83 vs70/78) are recorded. Never compare these
instrumented wall times to ordinary trials to claim a gain. Sparse dirty rows
support a dependency-readiness DESIGN, not automatically profitable scheduling:
the earlier atomic row queue and single commit-epoch change both failed.

`scripts/audit_basket_gpu_codegen.py` observes actual NVRTC options/getPTX for
fresh RawKernel compilations, delegates unchanged and restores callbacks even
on failure. A unique inert comment defeats cache reuse without changing any
executable token. NO kernel executes; device/module compilation/resource queries
are not economic validation or a performance run. Static arithmetic-oriented
PTX module counts include helper code and exclude no-operand instructions;
they are not dynamic instruction frequencies or final SASS/stall diagnostics.

The first observer also counted CuPy preprocessing programs, so rejected its
own exactly-one-session assertion. Initial JSON is preserved as failed:
`basket_gpu_codegen_20261005.json`. Filter by the unique source marker rather
than counting every compiler invocation; preserve all preprocessing and restore
BOTH observed APIs. Initial 3 unit tests passed; the corrected 4-case observer/
parser gate also passes. These overlap, not seven unique tests.
Final `basket_gpu_codegen_final_20261005.json` and four PTX artifacts record
all source/options/compiler-module/PTX hashes and attributes. Each source hash
equals its paired-benchmark specialization. All modules have 37 `div.rn.f64`
and 8 `sqrt.rn.f64` sites. F100 combined/trial have 27 block barrier sites,
0/2 warp sites and 621/634 branch sites. Static sites may execute many times;
these counts do NOT show that lane scheduling overlaps latency or its runtime
cause. Nsight Compute/cuobjdump/nvdisasm were not available in inspected locations;
none was installed, and PTX does not replace a hardware-profiler measurement.

Actual CuPy14.0.1 appends `-ftz=true` after the requested `--ftz=false`; emitted
f32 FTZ conversions/arithmetic confirm this is not merely an option spelling.
No compiler flag/default is changed. The prior bit-preserving observation_count
workaround remains tested, but requested flags alone are not a proof of general
subnormal preservation. Audit other positivity-sensitive uses before a numeric
fast path; EPS-clamped negligible tails and sign-sensitive event counts require
different treatment. Do not label this an observed macro anomaly or explain
the losing candidate by a flag both control/trial already share.

SCALING_AND_ACCELERATION_PLAN.md now distinguishes the next selective-readiness
design from the rejected row queue/commit epoch, and records Amdahl planning,
guarded approximation, preserved-order speculation risks and larger-hardware
limits with primary CUDA references. No 10 s claim: latest retained inclusive
early target is still the PRIOR 31.70-33.53 s c14-c16 control. This turn has not
rerun full target periods, long macro trajectories or a mature 10k/100/100 state.

Closing targeted regression: `basket_gpu_live_bounds_grid_wait_regression_20261005.xml`,
**624 pass**, 367.229 s, zero failures/errors/skips/warnings. Includes focused
26/26/4 gates; do not add overlapping test counts. Not the full historical suite
or macro acceptance. Afterwards only the bare-TCE-cast explanatory comment was
corrected and fake-API marked-program failure restoration strengthened; all
four codegen tests pass again (`basket_gpu_codegen_closing_gate_20261005.xml`,
0.296 s). Eleven changed Python files compile to writable tmp, protected hashes
and whitespace checks pass. Exact source/compiled/profiling/test scopes:
`experiment_results/basket_gpu_live_bounds_grid_wait_summary_20261005.json`.
All jobs ended, no Python worker remains. No helper, installation, power-plan
change, long economy, production/default/DLL replacement, push or resumed
overnight automation. Combined remains retained; live bounds not promoted.

### 2026-10-05 Certified Computational Omission: Negative Controls

User authorized a nearly-reference route which omits computation for a justified
reason. First tested EXACT certificates rather than economic option truncation.
Four isolated controls change neither normal dispatch, actor order, contact
count, private information, immediate commits nor the protected Rust DLL.

**Inclusive frontier witness.** A dirty row minimizes eligible frozen uint64
keys >= its inclusive frontier. If the frontier's raw slot still contains the
identical key AND every live predicate passes, that key is the minimum: no
smaller permitted key exists. Reuse it, otherwise do the original full search.
Maximum_need/observations, original invalidation/lowering and inter-commit
publication stay unchanged. No exhausted flag, mutable pair table or top-k.
Sorted/warp modes also fall back safely. Timing builds have no audit counters.
The hardened audit tail uses ALLOCATED capacity, not a lowered attempt limit.

Independent 512-actor audits all match Rust:

| Panel | Dirty / Positive Rows | Certified Rows | Original / Skipped Enumeration Slots |
| --- | --- | --- | --- |
| 3k/100/100 c500 | 2,069,793 / 553,972 | 115,896 | 277,293,492 / 60,975,431 |
| 10k/100/30 c2000 | 1,689,220 / 839,575 | 241,574 | 168,802,314 / 54,008,206 |
| Natural 10k/100/100 c13 | 4,225,375 / 3,759,783 | 981,915 | 834,063,113 / 197,329,159 |

About 22.0 / 32.0 / 23.7% of original unsorted loop slots are certified
unnecessary. Slots are NOT arithmetic counts or exclusive elapsed fractions;
the certificate/reduction changes still cost work.

**Empty consumption rows.** NEED only decreases within this session. Initial
NEED <1 cannot pass the original maximum_need gate. Omit those score operations
but still write INVALID_KEY into dense storage. Two numeric guards were tested:
separate finite/range-check kernels, then observing EXISTING gather/quote stores
without new launches. Surplus scoring stays COMPLETE: its targets can grow.

**Unreplenishable consumer offers.** Own STOCK only decreases during consumption:
incoming trades subtract NEED, not add STOCK. Levels/elastic needs stay frozen.
An initially unavailable surplus above effective_need+1 cannot become available.
Compute that exact f32 predicate once in the existing gather and omit those
consumer columns too. Never extend this to surplus sessions, where stock DOES
replenish. Reinitialize on every actor/session, not across turns.

Omission requires ALL quote operands finite and magnitude <=2**32. Existing
EPS >2**-20 bounds quotients below 2**52, the incoming-weighted first term below
2**84, subtraction below 2**85 and the FIRST role product below 2**117 before
rounding. Those stages stay finite; the LAST role product can overflow to Inf
but cannot produce NaN. Zero peer roles return before arithmetic; the only
subsequent operation is optional division by two. The certificate preserves
the NaN failure flag, NOT finiteness of every score. Tests explicitly cover
this safe final-stage overflow and zero own-role corner. Unsafe quotes use
the COMPLETE original scorer, including inactive rows. No price cap or global
information is added. Test own/peer/TCE NaN/infinity/max-f32, exact/nextafter
bound, missing contacts, all retained score bits, threshold ties and refills.

Screened consumer audit: all three exact against Rust; no unsafe fallbacks:

| Panel | Empty NEED Rows / All Rows | Omitted Consumer Key Slots / All Slots |
| --- | --- | --- |
| 3k/100/100 c500 | 48,791 / 51,200 | 495,176,400 / 512,000,000 (96.71%) |
| 10k/100/30 c2000 | 47,592 / 51,200 | 147,404,040 / 153,600,000 (95.97%) |
| Natural 10k/100/100 c13 | 16,288 / 51,200 | 493,172,300 / 512,000,000 (96.32%) |

These original dense positions include self-good/preexisting-invalid slots:
NOT a 96% cut of all arithmetic or whole-cycle cost. ALL surplus keys remain
computed, and dense consumer key initialization/writes still occur.

#### Uninstrumented Pairs: No Useful Gain

Five alternating 512-actor prefix pairs per control/panel, graph8, Rayon8,
Idle, scoped AwakeGuard. All **120 timed trials** match Rust in all exported
arrays/counters/market scalars/cycle/history. First graph preparation included;
load/import/compile/parity export excluded. These are normal-reset prefixes,
NOT complete large periods, multi-seed phenomena or a 10-second acceptance.

| Control | 3k/100/100 Control / Trial s (Wins) | 10k/100/30 (Wins) | Natural 10k/100/100 (Wins) |
| --- | --- | --- | --- |
| Frontier witness | 0.873575 / 0.881795 (1/5) | 1.258201 / 1.267481 (1/5) | 3.365220 / 3.382107 (0/5) |
| Empty rows, separate guard | 0.871871 / 0.880808 (1/5) | 1.258482 / 1.251902 (4/5) | 3.363356 / 3.364363 (1/5) |
| Empty rows, fused guard | 0.883530 / 0.878182 (2/5) | 1.252147 / 1.250075 (4/5) | 3.360320 / 3.362626 (1/5) |
| Rows + offers, fused | 0.876853 / 0.882605 (1/5) | 1.250961 / 1.252052 (2/5) | 3.362897 / 3.362013 (1/5) |

Frontier loses 0.50-0.94%; other apparent improvements max 0.61%, with losing
pairs/no general gain. A 0.026% target change with ONE winning pair is noise,
not a speedup. Reject all four for promotion. No expensive full-size economic
continuation is justified for these negative controls. Combined stays retained.

Artifacts in `experiment_results/`:

- `basket_gpu_frontier_certificate_paired_prefixes_20261005.json`
- `basket_gpu_frontier_certificate_audit_20261005.json` (original fixed-budget build)
- `basket_gpu_empty_consumption_paired_prefixes_20261005.json`
- `basket_gpu_empty_consumption_fused_paired_prefixes_20261005.json`
- `basket_gpu_screened_consumption_paired_prefixes_20261005.json`
- `basket_gpu_screened_consumption_audit_20261005.json`

Reproduce using `scripts/benchmark_basket_gpu_actor_graph.py`, previous controls'
same three checkpoint paths, `--actors 512 --batches 8 --repeats 5`, and ONE
candidate flag: `--frontier-certificate`, or `--empty-consumption` (optionally
`--consumption-guard fused`; add `--consumption-scope rows-and-offers` for the
fourth control). Audit separately with `scripts/audit_basket_gpu_frontier_certificate.py`
and matching scope flags. Instrumented times never establish speed gains.

Learning: many alternatives can be certified irrelevant WITHOUT weakening the
model. But consumer score/search omission does not supply the missing overall
speedup. Next target repeated LIVE reserve/target/replan work or synchronization,
not a higher omitted fraction of dense score positions. Prior budget audits
found ZERO actual budget-sum queries on these panels: do not revive that cache.

Closing gate: **729 tests pass**, JUnit 466.225 s, no failures/errors/skips or
warnings (`basket_gpu_certified_omission_final_regression_20261005.xml`). The
initial run retained 728 passes/one failure: the new smaller-budget test changed
the graph owner's limit but not the ungraphed oracle's capture limit. With both
actually limited to two attempts, states/counters match. Corrected the same
scope mismatch in the preexisting observation test, then reran the entire gate.
No reference/model correction was made to obtain parity. Prefer configuring an
ungraphed owner at construction; changing owner.max_attempts alone does not
change that diagnostic capture. Original failed JUnit is preserved.

After this full run, clarified the numeric proof to distinguish final Inf from
NaN and added safe final-stage overflow/zero-role inputs. All **18 existing
parameter cases** rerun successfully (`basket_gpu_empty_consumption_overflow_proof_gate_20261005.xml`,
0.825 s); do not add them as unique tests to 729. No runtime arithmetic changed.
The hardened frontier audit (`basket_gpu_frontier_certificate_hardened_audit_20261005.json`)
repeats all three panels with allocated-capacity scratch and reproduces every
counter in the table, matching Rust again. Eight Python files compile to tmp;
protected hashes and whitespace checks pass. Final manifest:
`experiment_results/basket_gpu_certified_omission_summary_20261005.json`.
No full-size continuation, default/kernel/DLL change, installation, power-plan
change, Git push, automation resumption or running helper is left behind.

### 2026-10-05 Live Refresh Audit And Guarded Single-Contact Delta

The next experiment audits actual LIVE dependencies before considering stale
targets. `basket_gpu_live_refresh_audit.py` composes the retained combined source
with reversible diagnostic fragments: stripping them restores EVERY original
executable token and barrier. Snapshots include own stock/need/flows, all four
local observation fields, effective need, limits/prices/base/level/elastic need
and the ordered global-own-source budget WHEN that branch actually reads it.
Fixed configuration/history/contacts/quotes do not change within a session.
Arena offsets use allocated capacity, not a lowered diagnostic attempt limit.
Counters have one owner per block; warp-row dispatch is rejected, including a
changed session property. Instrumentation is not a performance candidate.

All three 512-actor panels match Rust arrays/counters/scalars/history:

| Panel | Surplus Queries / Computations | Recomputations / Changed Result | Unchanged Read Set | Final Target Cap / Plans |
| --- | ---: | ---: | ---: | ---: |
| mature 3k/100/100 | 2,054,195 / 123,314 | 72,114 / 60,692 | 11 | 14,796 / 40,682 |
| mature 10k/100/30 | 1,687,302 / 161,202 | 110,002 / 94,706 | 10 | 24,271 / 69,959 |
| early 10k/100/100 | 3,980,471 / 387,968 | 336,768 / 288,549 | 0 | 8,128 / 172,499 |

Every repeated observation refresh changed its result (36,057 / 55,001 /
168,384); it was not a redundant call. The target panel has 18,277 positive-to-
zero and 17,730 zero-to-positive surplus target recomputations. Thus neither a
frozen target nor blindly skipping nonbinding quantities preserves eligibility.
Final target binding is uncommon in the early panel but substantially more
common in mature panels. The selected leader cache misses are zero in THESE
panels, not a universal invariant: a synthetic missing-contact/refill test has
two. The initial diagnostic gate failed only that unjustified test assertion;
state/counters already matched. Corrected the assertion without model changes.
The final audit gate passes 11 tests, and includes the observed budget branch
as a dependency even though these panels never change a consumed budget input.

#### Exact Incremental Observation Certificate

`basket_gpu_observation_delta_probe.py` is an isolated candidate. One binding
trade increments exactly one friend_sold entry for the offered good. Capture
the actual old f32 counter before accounting; read its new f32 value afterwards.
Keep the exponent-range certificate from the existing guarded observation sum.
When the OLD and conservatively widened NEW ranges both satisfy
`emax-emin <= 53-24-ceil(log2(F))`, all widened nonnegative f32 terms, their
subset with the old term removed, and the replacement F-term sum are exactly
representable in f64. Therefore `(sum-old)+new` is exactly the SAME volume as
the original ascending additions. This is not unguarded subtract/add caching.

Known-contact count stays fixed. If positive acceptance does not change, the
ordered TCE sum has identical inputs and is retained as-is, even if its original
range was wide. A new accepting contact requires the same exact-range proof
for adding its frozen transparency and updates acceptance count. Negative,
nonfinite or wide-volume terms, invalid cache, or uncertain acceptance use the
COMPLETE existing scan. Failure publishes no partial aggregate. Conservative
ranges reset on that scan and every session; later valid data may recertify.
Warp-row mode has a null metadata pointer and uses its ORIGINAL ordered
fallback, never uninitialized metadata. Consumer observations remain unused.

ALL target invalidation/recomputation, quantities, score keys, canonical ties,
full viable choices, serial actors and dyadic accounting remain unchanged.
No new kernels or barriers, reduced G/F, price cap, global market information,
permanent exhaustion veto or stale live target. The fixed-capacity scratch is
only 24 bytes/good (plus separate audit counters when requested).

Independent delta audit matches Rust in all three panels:

| Panel | Surplus Commits | Certified Delta Updates | Full Scans, Control / Trial |
| --- | ---: | ---: | ---: |
| mature 3k/100/100 | 36,058 | 36,058 | 87,257 / 51,200 |
| mature 10k/100/30 | 55,001 | 13,025 | 106,201 / 93,176 |
| early 10k/100/100 | 168,384 | 168,384 | 219,584 / 51,200 |

Initial all-row scans are retained. Counts are omitted observation scans, NOT
all computation/time fractions. The one-extra-commit count in 3k follows a
last accepted attempt whose invalidated cache was not queried before session
termination; do not subtract commits from queried scans blindly.

#### Uninstrumented Prefix Pairs

Five alternating 512-actor pairs/panel, graph8/Rayon8/Idle/scoped AwakeGuard.
ALL 30 trials match Rust exported arrays/counters/scalars/history. Compilation,
imports/loads/parity exports excluded; first graph preparation included.

| Panel | Combined / Delta Median s | Time Reduction | Winning Pairs |
| --- | ---: | ---: | ---: |
| mature 3k/100/100 | 0.873344 / 0.839162 | 3.914% | 5/5 |
| mature 10k/100/30 | 1.258873 / 1.252760 | 0.486% | 4/5 |
| early 10k/100/100 | 3.362951 / 3.234133 | 3.831% | 5/5 |

Repeatable 100-contact prefix benefit earns a bounded full-cycle gate. The
30-contact difference is small/noisy; do not claim a general speedup there.
Actual delta registers are 70 for F100, 76 for F30, with reported
local_size_bytes=0. These prefixes are not a 10-second or mature full-target acceptance.
The first prefix artifact labels control/trial as `normal`/`graph8`; the saved
observation_delta flag, batch and compiled hashes disambiguate them. Subsequent
benchmark labels explicitly say combined/delta; timing code is unchanged.

Property harness covers 160 input sets x 64 sequential actual-CUDA updates in
18 F/thread configurations, including subnormals, exponent-boundary spans,
counter saturation, acceptance from zero, missing peers, negative/NaN/Inf and
unchanged-TCE invalid ranges. Every certified aggregate matches ordered f64
bits, every failed update leaves the prior aggregate unchanged. Initial gate
had 44 passes/9 failed TEST assertions: a negative counter can become zero and
then positive after fallback, so rejecting it forever was an incorrect oracle
expectation. No economic/certificate arithmetic changed. The corrected 18
property cases pass. Native every-attempt traces, smaller capacity, reports,
three small periods, checkpoint/Rust continuation and failure-before-publication
also match, including the audit build and warp fallback.

Artifacts: `basket_gpu_live_refresh_audit_20261005.json`,
`basket_gpu_observation_delta_audit_20261005.json`,
`basket_gpu_observation_delta_paired_prefixes_20261005.json` and focused JUnits.
Reproduce via `scripts/audit_basket_gpu_live_refresh.py` with the same three
checkpoint paths, `--actors 512`, optionally `--observation-delta`. Benchmark
with `scripts/benchmark_basket_gpu_actor_graph.py --batches 8 --repeats 5
--actors 512 --observation-delta` and those paths. Timing builds never contain
audit counters. Full-cycle gate and closing regression are recorded below.

#### Inclusive Three-Period Gate

`basket_gpu_observation_delta_whole_cycles_20261005.json` runs one three-period
control/trial pair per panel. Normal reset, market/cultural close, all agent
stages, metrics/history and final checkpoint I/O are included. Every period's
snapshot and exported state/counters/scalars/history match independent Rust;
no proposed/accepted trade changes. Loads/imports/compilation/parity-only exports
are excluded as before. This is NOT five full-size repetitions or a long-run
macro/multiseed/mature-10k/100/100 qualification.

| Panel | Cycles | Combined s | Delta s | Mean Time Reduction |
| --- | --- | --- | --- | ---: |
| 10k/100/100 | 14..16 | 31.569279, 31.334519, 32.627856 | 30.468281, 29.971748, 30.992729 | 4.291% |
| mature 3k/100/100 | 501..503 | 4.555357, 6.611524, 5.698791 | 4.314694, 6.203617, 5.340860 | 5.968% |

Means are 31.843884 -> 30.477586 s and 5.621891 -> 5.286390 s. Delta wins all
six matched periods. Rust oracle times are recorded separately; do not compare
their host pipeline with an agent-only prefix or infer a larger-machine factor.
The target is still roughly THREE TIMES the 10 s intermediate objective.

All four GPU/Rust saved checkpoints per panel reload and match exactly. Fresh
128-actor normal-reset resume prefixes also match Rust (target c16: 67,854
proposals / 65,382 accepted; 3k c503: 23,191 / 20,263). Artifact:
`basket_gpu_observation_delta_checkpoint_resume_20261005.json`. Reproduce with
`scripts/verify_basket_gpu_observation_delta_checkpoints.py --checkpoint-dir
tmp/gpu_observation_delta_whole_20261005 --panels 2 --actors 128 --output <json>`.
These are checkpoint readback/resume prefixes, not another complete period.

Keep delta as a USEFUL EXACT GPU computational candidate for subsequent
critical-path experiments. Do not modify the protected Rust/native/default GPU
sources or replace the two economic paths. No long economic run or artificial
phenomena change is justified by this modest benefit. Negative refresh/interval
hypotheses remain documented; no approximate demand rule was introduced.

Closing regression: **782 targeted tests pass**, JUnit 472.444 s, zero failures/
errors/skips/warnings (`basket_gpu_observation_delta_final_regression_20261005.xml`).
This includes the 53 new focused cases, not 782 plus overlapping earlier gates.
Normal and candidate source/resource/arena/failure gates all pass. Seven changed
Python files compile into writable tmp; protected hashes and whitespace checks
pass. No Python worker/helper remains. Final provenance/scope:
`experiment_results/basket_gpu_live_refresh_delta_summary_20261005.json`.
No installation, Git push, power-plan change, default/DLL replacement, resumed
overnight automation or long economic run. Delta is retained only as the
qualified computational candidate described above.

### 2026-10-05 Independent Warp Rows And Certified Positive Demand

Executed the proposed single-CTA resource/publication litmus before the timing
trial. Warps independently reduce their own f32 contact observations; exact
exponent-range guards and the original ascending fallback preserve f64 bits.
Only after ALL dirty rows finish does the original canonical-key winner and
binding dyad execute. All configured products/contacts and original actor order
remain active. No actor wave, global subsistence barrier or clearing was added.

The single-CTA wrapper uses explicit 512 real threads (16 warps); ordinary
validation and non-session graph kernels still use their existing geometries.
The bounded 256-thread layout is also trace/property tested, but not timed here.
Actual 512-thread compiled resources are 121 registers (F100), 123 (F30), 8,328
shared bytes, reported local bytes zero, one resident CTA per SM. Resource
queries are not a hardware spill/stall profile. The next isolated layout uses
64 cooperative CTAs with 64 real threads each, checked against actual compiled
occupancy. It trades more active SMs against fewer barrier participants. There
is no ordinary nonresident grid spin or lock.

Both layouts lose against retained combined-observation actor graph batch 8.
Each panel runs five alternating control/trial 512-actor prefixes. Loads,
compilation/import and parity-only exports are excluded; first graph preparation
is INCLUDED. These times are NOT complete periods or long-run macro validation.

| Layout | Panel | Control Median s | Trial Median s | Trial Slower |
| --- | --- | ---: | ---: | ---: |
| one CTA, 512 threads | mature 3k/100/100 c500 | 0.883657 | 1.707484 | 93.23% |
| one CTA, 512 threads | mature 10k/100/30 c2000 | 1.259488 | 1.616003 | 28.31% |
| one CTA, 512 threads | early 10k/100/100 c13 | 3.363050 | 3.877661 | 15.30% |
| 64 CTAs, 64 threads | mature 3k/100/100 c500 | 0.882105 | 1.311975 | 48.73% |
| 64 CTAs, 64 threads | mature 10k/100/30 c2000 | 1.257644 | 1.523461 | 21.14% |
| 64 CTAs, 64 threads | early 10k/100/100 c13 | 3.360446 | 3.995372 | 18.89% |

All 60 trials match independent Rust arrays/counters/scalars/history. Neither
layout wins a matched pair. Reject these measured layouts; don't infer a gain
from removing grid barriers. Artifacts are `basket_gpu_single_cta512_paired_prefixes_20261005.json`
and `basket_gpu_warp_team64x64_paired_prefixes_20261005.json`. Tiny native
every-attempt, missing-contact/subnormal/refill, partial-size, capacity, failure,
reports/history and checkpoint/Rust continuation gates also pass. Wrappers never
change normal dispatch. The graph's inherited occupancy metadata uses logical
256 threads; actual wide/team occupancy is explicitly recorded in trial stats.

#### Exact Positivity Certificate

Tested a different omitted-work proof, NOT frozen demand or a proxy quantity.
Row ranking consumes only `maximum_need > 0`. For finite, nonnegative current
need, stock and base limit, `stock < base - current` plus the ORIGINAL legacy or
aspiration eligibility backstop proves this predicate: reserve extensions never
lower the full target below base. Cached actual targets and all uncertain cases
use the original computation. A certified row uses a positive sentinel ONLY
while ranking; the selected binding controller ALWAYS computes its actual
maximum, all original quantity caps, invalidations and ten-column attempt trace.
No approximate maximum is stored as valid, and no alternative is discarded.

Audit fraction of surplus row QUERIES certified positive: 24.23% mature 3k,
39.57% mature 10k/30, 72.95% early target. These include repeated queries, NOT
unique heavy computations or a percentage of removable whole-period time.
Deferral creates selected-leader misses (32,877 / 47,482 / 141,353), instead of
the zero observed in those ORIGINAL natural panels. This is a concrete cost
shift onto the binding path, not evidence that old leader misses were frequent.
The audit is untimed and independently matches Rust. Artifact:
`basket_gpu_need_positivity_audit_20261005.json`.

Tried replicated predicates, one predicate per warp, and one CTA leader with
ordered observation memoization. The final refinement warms a deferred selected
observation with the winner warp's exact guarded reduction, without another
grid barrier. Explicit winner broadcast and warp synchronization cover publication
and the non-native integer reduction fallback. No scalar demand/choice arithmetic
is altered. Cold observation caching uses the original offer invalidation.

| Positivity Variant | Repeats/Panel | 3k Trial Slower | 10k/30 Trial Slower | Target Trial Slower |
| --- | ---: | ---: | ---: | ---: |
| replicated guard, scalar selected observation | 5 | 114.44% | 38.53% | 50.52% |
| warp guard, scalar selected observation | 3 | 113.29% | 38.64% | 50.15% |
| leader guard, ordered observation cache | 3 | 94.65% | 24.40% | 18.80% |
| warp guard, parallel selected observation | 5 | 11.51% | 10.95% | 10.55% |

For the best refinement the target prefix is 3.361396 -> 3.716050 s; mature
3k is 0.885275 -> 0.987142 s and 10k/30 1.255860 -> 1.393437 s. None of
these variants wins a pair. Across all six timing configurations, all 156
control/trial exports match Rust. The mathematical certificate is useful as a
building block, but NONE of these measured implementations is a speed upgrade.
No large economy, full-size whole-period or multiseed gate is justified by a loss.

Reproduce with `scripts/benchmark_basket_gpu_actor_graph.py`, the same three
checkpoint paths listed in Live Refresh Audit above, `--actors 512 --batches 8`,
and an independent `--single-cta --single-cta-threads 512`,
`--warp-team --warp-team-blocks 64 --warp-team-threads 64`, or
`--need-positivity --need-positivity-mode <replicated|warp|leader>` trial.
For the cached leader add `--need-positivity-cache-observations`; for the
parallel-selected warp add `--need-positivity-parallel-selected`. Do not stack
the delta or other candidates in these controls. Parser tests enforce isolation.
The initial unqualified positivity variant label means replicated mode, verified
by its compiled hash; later reports have explicit mode metadata/labels.

Additional artifacts: `basket_gpu_need_positivity_paired_prefixes_20261005.json`,
`basket_gpu_need_positivity_warp_prefixes_20261005.json`,
`basket_gpu_need_positivity_leader_cached_prefixes_20261005.json`,
`basket_gpu_need_positivity_parallel_selected_prefixes_20261005.json` and focused
JUnit gates. Timing builds have no audit atomics. All jobs use eight Rayon workers,
Idle priority and scoped AwakeGuard, sequentially. Production DLL, normal GPU
sources, actor graph default and retained delta candidate are unchanged.

Next bounded hypothesis: cache the SUFFICIENT POSITIVITY PROOF BIT using only its
own-stock/sales/production/current/base/aspiration read set, not the numerical
reserve target or a permanent offer-exhaustion veto. First audit unique proof
read sets and reuse opportunities. Successful commits must invalidate need AND
offer proofs, including refills; a new session must clear all proof bits. Observe
original publication barriers, trace capacity and re-import boundaries. A cached
positive proof cannot justify an approximate selected quantity, a stale negative
row, or ignoring a newly replenished offer. Do not implement/promote a larger
controller or revive row queues without a new measured critical-path argument.
Any candidate must beat the already useful delta path, not merely this slower
experiment, before an inclusive whole-period/checkpoint gate.

Closing verification: **939 targeted tests pass**, JUnit 651.060 s, zero
failures/errors/skips/warnings, including 157 new cases plus the prior 782-case
regression. Earlier focused gates overlap, so do not add their counts again.
All eight changed Python files compile into writable tmp; whitespace/protected
hash checks pass. No Python worker/helper remains. Final timing, resource,
source/artifact provenance and next bounded step:
`experiment_results/basket_gpu_row_scheduling_summary_20261005.json`.
The new variants stay isolated negative controls, not production replacements.
Latest qualified inclusive early-target speed remains **30.477586 s/period**
from the observation-delta gate; no 10-second goal or mature/long-run acceptance
is claimed. No install, push, power-plan change, default/DLL replacement,
overnight automation or large economic run was performed.

### 2026-10-05 Positive Proof Read-Set Audit And Cache

Executed the planned diagnostic BEFORE enabling proof reuse. New observer:
`basket_gpu_positivity_reuse_audit.py`, CLI
`scripts/audit_basket_gpu_positivity_reuse.py`. Every row still evaluates the
original fresh certificate; simulated bits and nine-value read-set snapshots
live only in diagnostic trace-tail memory. Stripping marked instrumentation
restores the prior warp-positivity/parallel-selected source exactly, including
every executable token and barrier. Counter atomics are audit-only and are not
timed. Allocated attempt capacity determines the scratch offset even with a
smaller runtime max_attempts. The nine inputs are own stock/sales/production,
effective need, base limit, raw base need, own level, elastic need and aspiration
parameter. These measure consecutive read-set stability, NOT a count of all
globally unique snapshots.

| Audit Count | Mature 3k/100/100 | Mature 10k/100/30 | Early 10k/100/100 |
| --- | ---: | ---: | ---: |
| Uncached proof queries | 548340 | 720721 | 2955705 |
| Positive proofs | 487803 | 639910 | 2777792 |
| Reusable positive queries | 425026 | 559519 | 2567737 |
| Positive-query reuse | 87.13% | 87.44% | 92.44% |
| Positive to false | 14915 | 24111 | 14503 |
| False to positive | 1761 | 2772 | 8835 |
| Need invalidations | 37088 | 59528 | 195135 |
| Offer invalidations | 37088 | 59528 | 195135 |
| Peer offer refills across supply threshold | 871 | 683 | 570 |
| Reuse with changed inputs / false fresh proof | 0 / 0 | 0 / 0 | 0 / 0 |

Each audit prefix matches independent Rust arrays/counters/market scalars/history.
The recorded positive invalidations and stock/sales changes explain why a
permanent positive/negative/exhaustion flag would be wrong. Other proof inputs
remain frozen within these sessions. Actual selected computations remain
32,877 / 47,482 / 141,353 cold misses, as in the original positivity experiment.
Large query reuse does not eliminate that cost or prove any removable whole
period time. Artifact: `basket_gpu_positivity_reuse_audit_20261005.json`.

Implemented `PositiveProofBasketPopulation` in the isolated
`basket_gpu_positive_proof_probe.py`, derived from warp guards and exact winner-
warp observation sums. It stores ONLY a sufficient positive bit. Actual cached
numerical targets retain precedence. Session initialization clears all bits;
successful commits clear need AND offer. One row owner publishes after the
existing row_minimum barriers, so late warps cannot see a newly published bit
and diverge around collectives. No new barriers, economics, data visibility,
ranking, original validity flags, selected quantity arithmetic or trace changes.
The warp-row fallback retains original target computation. Scratch is bounded
by configured goods and sits after allocated, not mutable, trace capacity.

First timing control is the ALREADY USEFUL delta path, not only the slower
positivity probe. Same three checkpoints, all goods/friends active, actor batch
8, 512 actors, five alternating control/trial pairs each. A second independent
five-pair comparison isolates caching against the same uncached positivity
source. No stacking and no competing measurements. First graph preparation is
included; load/compilation/clone/import/parity exports are excluded. These are
normal-reset prefixes, NOT whole periods, reports/checkpoints or macro tests.

| Control | Panel | Control Median s | Cache Median s | Cache Time Change | Winning Pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| delta | mature 3k/100/100 | 0.839366 | 0.971265 | +15.71% | 0/5 |
| delta | mature 10k/100/30 | 1.254875 | 1.388432 | +10.64% | 0/5 |
| delta | early 10k/100/100 | 3.234232 | 3.717523 | +14.94% | 0/5 |
| uncached positivity | mature 3k/100/100 | 0.984534 | 0.968672 | -1.61% | 5/5 |
| uncached positivity | mature 10k/100/30 | 1.388642 | 1.388170 | -0.034% | 4/5 |
| uncached positivity | early 10k/100/100 | 3.718062 | 3.717399 | -0.018% | 2/5 |

All 60 timed exports match independent Rust. The small target-scale isolation
differences are not a useful speed upgrade; reject this implementation. No
inclusive whole-period, delta-stacking or long economy gate is justified.
Reported session resources: 70 registers (100 friends), 78 (30 friends), 8712
shared bytes and driver-reported local bytes 0; this is not a SASS spill/stall
profile. Additional artifacts:
`basket_gpu_positive_proof_vs_delta_prefixes_20261005.json` and
`basket_gpu_positive_proof_isolation_prefixes_20261005.json`.

Reproduce the audit with the three checkpoint paths above and `--actors 512`.
Reproduce timings with `scripts/benchmark_basket_gpu_actor_graph.py`,
`--actors 512 --batches 8 --repeats 5 --positive-proof`; delta is the explicit
default proof control. Add `--positive-proof-control positivity` to isolate
caching, or `combined` for that separate control (NOT measured this turn).
Parser tests reject independently stacked candidates and orphan options.
Small trace gates cover 64/128/256 threads, 1/3/128-attempt chunks, missing
contacts, subnormals, refills, repeated actors, partial goods/contact sizes,
bounded attempts, three-cycle reports, fail-closed NaN and checkpoint/Rust
continuation. The first audit gate has 11 passing tests; the initial cache/audit
gate has 38. These overlap the closing suite, so do not add their counts.

Next investigation is selected demand-cap/eligibility HEADROOM, not another
layout or cache of cheap guards. Use the retained delta control and measure
whether a cheap local interval can prove both eligibility and nonbinding
quantity/invalidation caps. Quantity cap frequency alone (previously ~4.7% in
one target audit) does not justify stale eligibility or cached quantities. The
full selected demand also affects `maximum - quantity >= 1`; audit this margin.
Keep exact uncertain cases and both-direction refresh, including refills. A
separate bounded approximation must propagate quantity error through both
parties' frozen ratio/TCE legs into private-value/time units, enforce a TCE/10
economic error limit and fall back for negligible TCE/nonfinite inputs/crossed
thresholds. This is a proposed gate, NOT a proven bound, implemented optimization,
speed forecast, or substitute for multiseed phenomena qualification. Do not
revive waves/clearing, use global agent knowledge or prune active alternatives.

Protected native/default GPU/actor graph, combined observation module and the
qualified delta candidate are unchanged. Latest qualified inclusive target
remains 30.477586 s/period, not a prefix extrapolation; 10 seconds is unmet.
Final regression/provenance is recorded in
`experiment_results/basket_gpu_positive_proof_summary_20261005.json`.

Closing verification: **981 targeted tests pass**, JUnit 662.718 s, zero
failures/errors/skips/warnings. This includes 42 new cases plus the prior 939;
the initial 11/38 gates overlap and are not added again. All six changed Python
files compile and whitespace/protected/retained-delta hash checks pass. Final
suite: `basket_gpu_positive_proof_final_regression_20261005.xml`. No worker or
power helper remains. No default/DLL change, installation, power-plan edit,
GitHub push, automation resumption or large economic run was performed.

### 2026-10-06 Selected Demand, Eligibility And Quantity Headroom Audit

New read-only observer `basket_gpu_demand_headroom_audit.py` and CLI
`scripts/audit_basket_gpu_demand_headroom.py` instrument the retained exact
observation-delta source. Removing marked regions recovers its original
executable source exactly, including all barriers. Counters and interval scratch
are separate from trace events and offset by ALLOCATED attempt capacity. Session
initialization resets interval validity/prior maxima, not accumulated audit
totals. No numeric cache flag, accounting, ranking or economic rule is changed.
This is not a timed candidate; audit atomics must never enter speed comparisons.

Two independent questions are recorded: (1) can a local interval classify a fresh
row's demand as positive/zero, (2) can interval endpoints prove the SELECTED
attempt's rounded quantity AND rejection reason unchanged? Selected intervals
belong to the actual cached computation, not a different later snapshot.
Consumption envelopes equal the existing NEED result. Surplus uses the base
limit/stock/aspiration/legacy backstop and an outward bound on the first reserve
whose score is clamped to [0,1]. Cached local observations may tighten this
bound. A potentially active second reserve keeps the upper bound infinite;
the observer deliberately does not add a whole source-budget scan to tighten it.
Nonfinite/invalid input assumptions give an unknown interval and exact fallback.
No observed interval violation occurred.

Quantity endpoint proof includes positivity and the original ordered minimum,
early rejection reasons and final f32 rounding. A later hook tests whether
`maximum - quantity >= 1` could change after a binding commit. Only prove a
stable gate when an outward interval stays wholly on one side, or when the
original postcommit branch is inactive. This diagnostic never substitutes a
fake maximum for the actual cached value.

All three usual normal-reset prefixes use 512 actors, actor batch 8, every
configured contact/product active, then match independent Rust state arrays,
counters, five market scalars and history. These are prefixes, not whole periods
or macro-equivalence trials. Complete counts/histograms/configs/compiled hashes:
`basket_gpu_demand_headroom_audit_20261006.json`.

| Surplus Count | Mature 3k/100/100 c500 | Mature 10k/100/30 c2000 | Early 10k/100/100 c13 |
| --- | ---: | ---: | ---: |
| Maximum queries | 2054195 | 1687302 | 3980471 |
| Cache hits | 1930881 | 1526100 | 3592503 |
| Actual computations | 123314 | 161202 | 387968 |
| Certainly positive / zero / ambiguous interval | 62777 / 38318 / 22219 | 80391 / 229 / 80582 | 210055 / 24885 / 153028 |
| Positive-to-zero / zero-to-positive | 16602 / 1889 | 27284 / 3535 | 18277 / 17730 |
| Selected attempts / selected cache misses | 40682 / 0 | 69959 / 0 | 172499 / 0 |
| Strict final quantity cap / ties | 14796 / 0 | 24271 / 0 | 8128 / 0 |
| Quantity and reason identical without cap | 25886 | 45688 | 164371 |
| Accepted / failed | 36058 / 4624 | 55001 / 14958 | 168384 / 4115 |
| Accepted interval proof incl. invalidation | 18382 | 23286 | 134630 |
| Active postcommit maximum-quantity gate | 0 | 0 | 0 |
| Cap omission inside / outside diagnostic TCE/10 | 21268 / 14790 | 30740 / 24261 | 160298 / 8086 |

The 4.71% early surplus cap frequency grows to 36.37% / 34.69% in mature panels.
The conservative endpoint proof covers 50.98% / 42.34% / 79.95% of ACCEPTED
surplus trades. These are not removable-cost fractions: the selected value has
zero misses because a row already computed it. Fresh maximum bits change in
84.16% / 86.09% / 85.68% of repeated surplus computations; both eligibility
transition directions rule out an unconditional stale positive/negative flag.
The intervals are counted after normal computation with cached observations,
not demonstrated cheap before the row's work. No profitability follows yet.

Consumer caps bind in 555/1161, 1775/5214 and 10824/26929 selected attempts
(47.80%, 34.04%, 40.19%). Their envelope is exact because consumption maximum
is just NEED with its original stock/threshold checks. Do not mistake that
100% interval proof for a removable expensive numerical routine. All natural
postcommit margin histograms are empty because that branch is inactive here;
the new standalone device test explicitly covers true/false/ambiguous cases,
adjacent f64 values and pairwise/exhaustion suppression. A zero panel count is
not permission to remove the predicate globally.

Private-value diagnostic uses the larger of the two frozen private quotes for
each exchanged good. For an uncapped quantity difference dQ, it estimates all
four transported legs using
`dQ * [p_need*(1+1/T_in) + p_offer*(ratio+ratio/T_out)]`, with directed upper
arithmetic, versus a directed lower estimate of that actual dyad's friction/10.
This is NOT GDP, realized production labor, a full f32-accounting roundoff bound,
or a bound on later price learning/eligibility/path feedback. Counterfactual
rejected attempts are not silently compared as accepted trades. Nonfinite or
negligible-TCE cases are not certified. No negligible-TCE example occurred in
these natural panels. Removing the surplus cap exceeds even this diagnostic in
41.02% / 44.11% / 4.80% of evaluable accepted trades. Most qualifying cases have
exactly unchanged quantity; the diagnostic is not an approximation gate.

Initial 34-case gate was stopped by an undefined CUDA `INFINITY` macro and a
negative TEST using a non-required source anchor. Both were audit/test errors,
not divergent model decisions. The failed JUnit is retained as
`basket_gpu_demand_headroom_initial_tests_20261005.xml`. Replace the macro by
the device IEEE bit representation and target an actual required anchor.
Repaired gate: 34 passed, 55.72 s. Hardened postcommit coverage: 35 passed,
29.95 s. These overlap the closing regression, not additional unique tests.

Reproduce with the three checkpoint paths listed in Live Refresh Audit, using
`scripts/audit_basket_gpu_demand_headroom.py --checkpoint <path>` once for each,
`--actors 512 --output <JSON>`, .venv Python, PYTHONPATH=src and the documented
CUDA/CuPy cache settings. Jobs are sequential, eight Rayon workers, Idle priority
and scoped AwakeGuard. No competing timing trial or persistent power helper.

Decision: no cap omission, interval controller, promotion or long economy yet.
Next audit the ACTUAL dirty-row misses: how many expensive fresh computations
belong to rows with no viable live dyad, and how many have a cheap certain-zero
bound before observation/reserve work? Preserve positive-empty vs zero-demand
frontier behavior, both-direction refill/invalidation, cache dependencies and
exact trace maxima. Searching all zero-demand consumer rows first would undo
the existing screening and may cost more than it saves. Test second-reserve
necessary volume/norm/price gates before a budget scan, without reviving the
failed cached-positive bit, row queue or waves. Unknown certificates fall back.
Separately log ABSOLUTE reserve-target changes versus the fast live-stock
headroom subtraction, along with clamp/flow/turnover regimes. The observed
remaining-maximum bit-change fraction does not yet reveal this decomposition.
Any reuse must preserve fresh stock, original eligibility and every dependency;
do not freeze remaining demand or infer stability from a macro average. Exact
component certificates or a separately bounded slow-target refresh need their
own cost/error gate. Reuse the earlier actual-budget query audit: another
no-query budget cache cannot help these panels.
Only a measured advantage over delta earns whole-period/checkpoint and, for
any bounded approximation, matched multi-seed phenomena gates. The current
continuous TCE/10 diagnostic does not bound f32 state updates or later feedback.
Protected/default/Rust/delta sources stay unchanged. Latest qualified inclusive
early-target result remains 30.477586 s/period; the 10-second goal is unmet.

Closing verification: **1016 targeted tests pass**, JUnit 826.061 s, zero
failures/errors/skips/warnings. This is 35 new cases plus the previous 981,
not the sum of overlapping focused gates. Suite:
`basket_gpu_demand_headroom_final_regression_20261006.xml`. Three changed
Python files compile; whitespace/protected/retained-delta hash checks pass.
Final counter-derived ratios and source/document/artifact provenance:
`basket_gpu_demand_headroom_summary_20261006.json`. No Python worker/helper
remains. No approximation, production/default replacement, installation,
power-plan edit, GitHub push, automation or large economic run was performed.
