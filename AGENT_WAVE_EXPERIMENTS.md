# Ordered Lookahead And Staggered Economic Waves

Date: 2026-10-03; GPU/profiling follow-up 2026-10-04. Experimental diagnostics,
not accepted execution paths.

## Objective

Compare A (ordered, dependency-validated computational lookahead) and B
(staggered economic phases). Select on **end-to-end speed and economic
phenomena**, not parallel task count or a favorable welfare endpoint. B is the
user's intuitively preferred, bolder candidate; this is not permission to waive
validation. The retained sequential Rust per-agent basket model remains the
fallback. All requested goods and friends remain active.

Earlier synchronized waves are still rejected. Neither experiment consumes
everyone's basic needs before anybody exchanges. An agent completes its local
phases in order: preparation, consumption exchange, need/surplus production
and contact exploration, surplus exchange, leisure and period-end learning.

## Implemented Probes

The isolated `emergent_money.agent_wave_probe` harness has diagnostic modes,
not additional production models:

- `sequential`: the native reference's ordered phase stream.
- `ordered-shadow`: A, complete agent turns computed on private states;
  publication in original order after dependency validation; stale turns are
  recomputed against the live state.
- `staggered`: B, a bounded pipeline of real agents in different local phases;
  exchange phases computed privately and validated before publication.
- `staggered-events`: B's serial semantic oracle. The same publication order
  is sent to Rust in one event stream, without process/copy overhead. Its speed
  is **not evidence of concurrent-agent acceleration**.
- `ordered-scores`: A's narrower prototype. Pure exhaustive score rankings
  are prepared in parallel ahead of turns. Exact score-input values are
  checked before use; stock, needs and feasibility stay live.
- `staggered-scores`: B's narrower prototype. Score preparation is parallel
  within contiguous exchange-event batches after intervening production and
  period-end events. Exchanges still publish serially with live feasibility.
- `ordered-gpu` / `staggered-gpu`: the same validated score seam on CUDA,
  explicitly selected for experiments only. No agent commits occur on CUDA.

The native `run_basket_agent_events` entrypoint executes existing economic
functions. Default `run_exact_cycle` retains its original ordering and does
not enable either scheduler or score lookahead. The production extension in
`src/_legacy_native_search` was not replaced during these experiments.

### A: What Dependency Validation Must Include

The full-shadow prototype conservatively versions whole agent rows: actor,
all visible alternatives, actual writes, and newly introduced contacts. It
does not validate only the winning dyad. It includes preparation, production,
period-end role/price/reputation learning and stock changes. Random contacts
use the native stateless draw; no shared RNG stream is advanced speculatively.

An important probe bug was found and corrected before the qualified runs:
contact registration also writes the newly contacted agent's row, which may
be outside the actor's old/final friend list. That row must be invalidated and
resynchronized. This was a scheduling-probe dependency omission, not a change
to the economic contact heuristic.

Float32 aggregate cost summation in private-state publication can round
differently. Tested agent arrays and decisions/counts agree in A; do not call
all of A's aggregate arrays bitwise identical. The native score-only A avoids
that aggregation issue and matched all tested arrays and accounting counters.

### B: Staggering Rather Than A Baseline Barrier

Admit `max(1, width // 5)` agents per tick, up to `width` active agents. Each
advances only one phase per tick. Non-exchange phases publish before that
tick's exchange batch; exchanges publish in admission order. Older agents can
produce, retail and finish while younger agents are still preparing or seeking
consumption goods. Width 1 reduces to the reference event order.

Width is a capacity, not a promise that all slots or GPU units are occupied:
width 8 admits one agent per tick and has at most five phase-active agents;
width 16 admits three and has at most fifteen. No market-wide optimum, public
private-price bulletin or added nonlocal agent knowledge is introduced.

The society still has a cycle boundary for cultural-demand updates. This is
not a fully continuous-time simulation. Choosing another admission/event order
is a model-institution change, not a transparent implementation optimization.

### Narrower Score Waves

Rankings depend on private buy/sell prices, roles, effective dyadic transparency,
and friend IDs, plus fixed per-call configuration. A reciprocal slot address is
not itself a score input: compare its effective transparency value. They do not
depend on current stock, outstanding needs or trade history. Compare actual
input bit patterns, not a collision-prone checksum. Recompute after a changed
input. All candidates are retained; no top-k or friend cap is introduced.

The need/surplus production phase does not directly change private quotes or
roles. Period-end learning does. Contact exploration writes the contacted peer's
row and can alter reciprocal lookup. A cached ranking can therefore survive
production, but only after checking actual input values, not merely phase names.
Dynamic feasibility and execution remain live for
every published decision. Prepared rankings can also serve the first search,
using the same score arithmetic, feasibility thresholds and stable tie order.

This field-level seam now has both Rayon and bounded CUDA scorers. The CUDA
prototype preserves exhaustive scores and ranking but has not delivered an
end-to-end speedup. It is not a production backend or a completed GPU port.

## Measurements

All native probe builds are isolated under `tmp/agent_wave_native*`, with
release wheels under `tmp/agent_wave_wheels*`. Output files contain complete
effective configuration, source/binary hashes when available, per-cycle
metrics, timings and health checks. Some screens overlap other test work:
their timings are preliminary, not isolated median benchmarks.

### Complete-Turn Shadowing: Reject As A Speed Implementation

Same checkpoint at cycle 5000, `3000/100/30`, seed 2017; two cycles,
width 16, four workers with two Rayon threads each; parent eight threads:

| Implementation | Two Cycles | Seconds/Cycle | Agent Arrays Vs Reference |
|---|---:|---:|---|
| Sequential | 23.07 s | 11.54 | reference |
| A complete-turn shadows | 57.19 s | 28.60 | exact in this test |
| B staggered shadows | 79.06 s | 39.53 | different event order |

Whole-row invalidation and transporting changed rows dominate. B's first
cycle recomputed 4297 of 6000 shadow exchange tasks (71.6%) and returned about
2.39 GB of row data. Copy-on-write snapshots eliminated full input copying per
worker, but not validation/recomputation/output costs. Do not launch a long
production run with this implementation. This rejects the coarse mechanism,
not the possibility of economic waves or GPU score preparation.

The corrected smaller screen (`64/30/16`, warmup 100, next 40 cycles, seeds
2009/2011/2013, width 8) also matched A's agent arrays for all three seeds.
B had no nonfinite arrays, negative stock/need, or retailer buy-above-sell
margin violations. It changed welfare endpoints substantially. That dense,
short screen is not evidence of large-population phenomenon equivalence.

### Narrow Score Preparation: No Material Speedup Yet

Same mature checkpoint; two cycles; width 16; eight threads; final arithmetic
prototype before formatting-only rebuild:

| Implementation | Two Cycles | Seconds/Cycle |
|---|---:|---:|
| Sequential | 23.92 s | 11.96 |
| A ordered score lookahead | 25.68 s | 12.84 |
| B serial event oracle | 23.73 s | 11.87 |
| B parallel score batches | 23.69 s | 11.84 |

A matched all agent/market arrays and accounting counters. B's score batches
matched B's own event oracle, not the sequential economy. A 1% timing difference
is not a qualified speed benefit, especially with overlapping screen work.
In these full-cycle probes physical quantity accounting residuals were small.
However, fulfilled need includes residual-need clipping below the minimum
trade quantity. This diagnostic is not a strict physical-conservation audit;
see the follow-up below.

A further matched-state benchmark used one untimed warmup per mode and three
timed repetitions, reversing mode order every other pass. Median cycle times
were 11.018 s for reference, 11.825 s for A score lookahead, 11.076 s for B's
event oracle and 10.744 s for B's score batches. A was about 7.3% slower; B's
nominal 1.025x speedup is not a material or qualified gain. Short QA work
overlapped part of this benchmark, so do not overinterpret the 2.5% difference.
Checkpoint loading/initial cloning and artifact/report IO are excluded;
agent-loop copying/recomputation and cycle finalization are included.
The retained structured result is
[agent_wave_mature_benchmark_20261003.json](experiment_results/agent_wave_mature_benchmark_20261003.json).

### Economic Screen

`120/100/30`, from initialization, width 8, 500 cycles for each of seeds
2009, 2011 and 2013, reference versus B's serial semantic oracle. This is a
deliberately small mechanism screen: F/N=25%, much denser than the target
populations. All six trajectories are complete. Entries below are temporal
medians over the last 100 cycles; LS is the population-mean living standard.

| Seed | Reference LS | B LS | Reference LS Gini | B LS Gini | Reference Friction/Output | B Friction/Output |
|---|---:|---:|---:|---:|---:|---:|
| 2009 | 9.55 | 15.56 | 0.258 | 0.371 | 22.5% | 26.0% |
| 2011 | 13.97 | 15.97 | 0.292 | 0.395 | 25.0% | 24.7% |
| 2013 | 14.79 | 15.20 | 0.309 | 0.369 | 24.8% | 25.9% |

Both paths show growth and sustained welfare/production drawdowns followed by
recovery. An 11-point rolling-median diagnostic after cycle 50 gives maximum
welfare drawdowns of approximately 70/63/57% for reference and 56/23/38% for B.
These are descriptive excursions, not a validated claim of identical business
cycles. B is generally more unequal and its downturns are less severe in this
screen. B's late-window median individual welfare is lower than reference for
seeds 2011 and 2013 despite higher population means. There is no consistent
improvement in rare-good monetary shares. Higher mean welfare alone would
therefore be an inadequate acceptance criterion.

No screen ended with nonfinite arrays, negative inventory/needs or retailer
purchase prices above sale prices. This is a limited health check, not an
exhaustive realism audit. Future panels must explicitly record retailer entry
and specialization, which were added to the probe payload after this screen
started. The versioned summary, effective configuration and raw-source hash
are preserved in
[agent_wave_screen_20261003.json](experiment_results/agent_wave_screen_20261003.json).

This is a reason to investigate phase-conditioned profit opportunities and
distribution, not to equate higher mean welfare with correctness.

### CUDA And Rejected Micro-Optimizations

Matched mature `3000/100/30`, cycle 5000, width 16, eight Rayon threads,
RTX 4090 Laptop; one untimed full-cycle warmup per mode, three timed repetitions,
alternating mode order. No other test/build jobs ran during these panels.
Loading, initial state cloning and report IO are excluded; agent-loop work,
all transfers, ranking validation and cycle finalization are included.

| Ranking Implementation | Reference | A CPU | B CPU | A GPU | B GPU |
|---|---:|---:|---:|---:|---:|
| Full segmented GPU sort | 11.380 s | 11.951 s | 11.097 s | 14.321 s | 13.086 s |
| Global packed row/score/local sort | 11.594 s | 12.922 s | 11.758 s | 16.925 s | 14.866 s |
| Shared row chunks and parallel merge | 12.221 s | 13.075 s | 10.876 s | 14.466 s | 13.524 s |

Do not compare isolated best timings across these panels as a speed claim:
laptop thermal/power variation is visible. None of the CUDA implementations
beats its paired reference. The more complicated global/chunk sorts were
removed; the simple segmented implementation remains a diagnostic oracle.

The simple scorer needs about 0.16 s for B's actual score kernel, but about
3.5 s for sorting. B makes 1002 provider calls and returns about 2.45 GB of
positive score keys per cycle. A makes 188 calls and returns about 1.23 GB.
CPU decoding, validity/index construction, transfers and serial eligibility
still cost time. Fast matrix arithmetic alone is not the bottleneck solution.
The tile budget bounds score cells, not all allocation/sort workspace or the
CuPy memory pool; do not label it a measured peak VRAM budget.

Only owned local buy/sell quotes, roles and effective dyadic transparencies
are passed to CUDA. Stocks, needs, histories and society-wide statistics are
not exposed to the provider. Missing links have zero channels. All positive
candidates are returned, including stable ties; no top-k cutoff exists.
Separate rounded float32 operations are used without FMA or subnormal flushing.
NaN-producing score inputs fail explicitly instead of claiming parity with
Rust's undefined partial-order ranking in that case.

Large ranking tests include 100 goods/100 friends, 129 goods, missing links,
equal scores and extreme finite inputs. A-GPU matches the sequential oracle;
B-GPU matches B's own event oracle, including full state/counter tests over
three seeds. Mature GPU panels also match the appropriate state arrays and
accepted trade counts. Their older artifacts did not log every counter, so
the summaries explicitly report those counter checks as unrecorded.

Two CPU micro-optimizations were also rejected and removed:

- Eight-byte score/local-index records instead of the original sixteen-byte
  records: paired reference 11.495 s, compact representation 12.085 s. Saving
  storage did not offset reconstruction/query cost in this test.
- Eager per-offer CSR ranking indexes: paired reference 11.102 s, indexed
  B score batches 14.742 s (A 13.366 s). Arrays/counters match, but querying
  every offer and building indexes is worse than the existing short-circuit
  scan. Do not restore this implementation merely because it is exact.

Structured summaries, raw-artifact hashes, binary hashes, configuration where
recorded, timings and parity scope are archived in
[agent_wave_gpu_and_layout_benchmarks_20261004.json](experiment_results/agent_wave_gpu_and_layout_benchmarks_20261004.json).

### Serial Work Profile And Conservation Caveat

One profiled reference cycle at the same mature checkpoint:

| Work | Wall Time Within Calls |
|---|---:|
| Static score/ranking builds | 3.897 s |
| Initial live full searches | 1.104 s |
| First-valid candidate scans | 2.220 s |
| Target/maximum-need evaluation | 2.279 s |
| Reverse dependency indexes | 0.436 s |
| Accepted-trade execution | 0.169 s |

Profiling itself adds overhead, and parallel sub-call times are not a general
additive CPU-work measure. This reference made 4.29 million first-valid calls,
9.94 million maximum-need calls and 266389 accepted trades. B makes more accepted
trades here, so an apparent gain must include that changed amount of work.

Necessary live availability guards were tested and removed: they remained exact
but did not accelerate the paired default (11.056 vs 11.121 s at F=30;
27.490 vs 27.648 s at F=100). A width-64 B score run was nominally faster
(10.194 s) but changes B's scheduling capacity; no matching economic screen
qualifies that width. Do not confuse it with the validated width-8 trajectory.

### Semantic Dependencies And Active-Agent Cache

Missing receiving links use initial transparency. Registering a link with the
same effective value does not invalidate scores. Tests distinguish that case
from genuine quote/role/transparency changes. B now retains each active agent's
ranking across need and surplus sessions, validates before every use and evicts
it at period end. The cache is bounded by wave width, never society size.

At the same mature F=30 checkpoint, width 16, eight threads, uncontended
warmup plus three paired repeats:

| Implementation | Median Seconds/Cycle |
|---|---:|
| Earlier event DLL control | 11.274 |
| Current default event stream | 11.382 |
| A CPU score lookahead | 11.602 |
| B serial event oracle | 11.146 |
| B CPU active-agent cache | 9.813 |
| A GPU active-agent cache | 14.110 |
| B GPU active-agent cache | 12.404 |

B's CPU result is about 1.15x the paired control, not an order-of-magnitude
advance. It prepares 4943 whole plans rather than 6000; its cache peaks at nine
agents here. Arrays and recorded accounting counters match the respective A/B
oracles. CUDA still returns about 2.02 GB/cycle and loses end to end.

Implemented isolated optimization: when own quotes/roles remain unchanged, rebuild
all goods pairs only for changed friends and merge them into the complete
stable ranking. Contact replacement/removal must delete every old-contact
entry; new contacts must add every positive candidate. Own-input changes and
unordered NaN scores still fall back to a full rebuild. This is not economic
candidate pruning.

With friend-tile repair, the matched F=30 medians are control 11.467 s,
current default 11.485 s, A CPU 9.534 s, B event oracle 11.535 s and B CPU
9.328 s. Thus A gains 1.20x while retaining all tested reference state/counters;
B gains 1.23x, matching its own event oracle. A repairs 1951 plans/3439 friend
tiles; B repairs 1964/2945, with 3000 full plans and 6000 validated sessions
each. CUDA remains slower: A 12.213 s, B 13.314 s. Repairing GPU-prepared plans
on CPU is exact here but does not solve transfer/sorting/serial-publication cost.

A separate older `3000/100/100` checkpoint at cycle 500, seed 2009, uses its own
complete effective configuration. Matched medians: earlier event control
28.217 s, current default 29.099 s, A 26.607 s and B 25.390 s. A/B gains relative
to control shrink to 1.06x/1.11x. All tested arrays and recorded counters match
the respective oracles, with no endpoint health failures. This is not a causal
F=30-versus-100 experiment: checkpoint age, seed and heuristic configuration
differ. It does show that the proposed seam is not independent of friend count.

The next completed paired test includes A lookahead widths 1, 8 and 16 in the same panel.
Width 1 still parallelizes one agent's independent goods rows using Rayon;
it does not overlap economic phases of different agents. It may avoid most
repair work while retaining the need-to-surplus ranking reuse. Compare it
directly to B rather than assuming wider speculation is faster.

| Checkpoint | Earlier Control | Current Default | A Width 1 | A Width 8 | A Width 16 | B Width 16 |
|---|---:|---:|---:|---:|---:|---:|
| N=3000/G=100/F=30, cycle 5000, seed 2017 | 11.246 | 11.507 | 9.106 | 9.035 | 9.183 | 9.473 |
| N=10000/G=100/F=30, cycle 2000, seed 2021 | 36.943 | 37.919 | 29.812 | not tested | not tested | 28.926 |

Seconds/cycle are medians of three matched repeats after one untimed warmup per
mode, reversed order on alternate passes, eight Rayon threads and Idle priority.
No other heavy agent/build/test work overlapped these panels. A's agent/market
arrays and recorded accounting counters match the earlier control; B's optimized
arrays/counters match its own event oracle. Endpoint health checks pass.
Checkpoint age, seed and effective configuration differ between rows: these
are separate paired speed tests, not a causal population-size experiment.

Narrow A achieves about 1.24x the paired control in both population sizes.
Width-1 reuse needs zero friend repairs and a one-agent cache. The small timing
differences among A widths do not justify declaring a universal optimal width.
B achieves 1.19x at N=3000 and 1.28x at N=10000, only about 3% faster than A in
the latter panel. The 10k test is four single-cycle passes per mode (one warmup,
three timed), not a new long economic trajectory.

**Selection for the next engineering stage: narrow A.** Its computational reuse
is qualified at these tested states without changing economic decision order.
B's marginal and configuration-dependent speed advantage does not yet justify
changing the economic scheduler for acceleration. The earlier small B screen
preserves growth/crisis/recovery, but its systematic inequality increase and
width-8 versus width-16 distinction still need investigation before promotion.
This is not evidence that B is economically wrong; it is a reason to retain it
as a research experiment rather than declare it a transparent speed optimization.

Neither result reaches the project's 2x engineering target, much less 5-10x.
The current production DLL remains untouched. Next integrate validated A reuse
into the ordinary per-agent path with an explicit uncached comparison/rollback
gate; then target the serial live eligibility and basket-execution bottleneck.
A useful CUDA successor must keep search state/eligibility on device, avoiding
full ranking round trips, while initially retaining serial agent publication.
Do not restart complete-turn shadows, global synchronization, eager offer indexes
or full-key GPU sorting just because they expose more nominal parallelism.

An existing reporting limitation was isolated during GPU validation:
consumption exchange clips a remaining need below `min_trade_quantity` to zero.
`fulfilled_need_total` consequently includes a small amount not physically
transferred. Small fixtures with the default threshold have balance residuals
larger than roundoff even in the reference. Reducing the threshold reduces this
residual. Acceleration tests must compare residuals to the oracle and account
for clipping, not silently treat the metric as exact conservation. A separate
physical-transfer audit is still pending; no economic rule was changed here.

## Reproduce

Use the development environment in `DEVELOPMENT_ENVIRONMENT.md`. Build a
separate release wheel and unpack it into a dedicated probe directory. On
this host, local Rust/Cargo homes and a **new target directory under `tmp`**
avoided the denied existing target-lock path; invoke the MSVC x64 environment
before maturin. Never replace an extension loaded by another process.

```powershell
$env:PYTHONPATH = "$PWD\tmp\wave_repaired_native_v1;$PWD\src"
$env:RAYON_NUM_THREADS = '8'
.venv\Scripts\python.exe -m pytest tests/test_agent_wave_gpu.py tests/test_agent_wave_probe.py tests/test_agent_wave_report.py tests/test_legacy_cycle_native.py tests/test_native_behavior_compare.py tests/test_long_run.py -q -o pythonpath=tmp/wave_repaired_native_v1 -p no:cacheprovider
.venv\Scripts\python.exe -m emergent_money.agent_wave_probe --population 120 --goods 100 --acquaintances 30 --cycles 500 --seeds 2009,2011,2013 --width 8 --workers 0 --modes sequential,staggered-events --output tmp/wave_probe_20261003/semantics_120_100_30_w8_500.json
.venv\Scripts\python.exe -m emergent_money.agent_wave_report tmp/wave_probe_20261003/semantics_120_100_30_w8_500.json
.venv\Scripts\python.exe -m emergent_money.agent_wave_benchmark --resume-from runs/agentbasket_endog_std_s05_3000_100_30_3000_seed2017_replicaB_20260516 --width 16 --ordered-widths 1,8 --repeats 3 --output tmp/wave_probe_20261004/repaired_width_panel.json
```

Project pytest `pythonpath=src` otherwise preferentially imports the retained
binary. Use the explicit override for probe-native tests; do not treat skipped
event-entrypoint tests as validation. Worker priority is Idle and thread budgets
must include parent and child pools. No full production run is started here.

Earlier `initial_64_30_16_w8.json` and `cow_64_30_16_w8.json` outputs predate the
new-contact dependency correction and are **obsolete**, not qualified results.
`corrected_64_30_16_w8.json` is the corrected short screen. Mature results are
`mature_3000_100_30_w16.json`, `mature_scores_3000_100_30_w8.json` (intermediate)
and `mature_scores_v4_3000_100_30_w16.json`. Preserve these provenance distinctions.

The original emitter accidentally hashed the maturin Python wrapper as
`native_sha256`; this was fixed and tested. The archived summaries retain that
original metadata and explicitly supplement it with the actual DLL hash.
Production DLL SHA256 remains
`3787eb43921009bff9af5ac798b82786ad435a5f519edb991f5420e7ac9d761a`.
The screen's isolated v1 DLL is
`f1e62bd67fc4756f1fc6a768eaef05657e9af3c5d72dc7ccb83134702d02a1ca`.
The earlier formatted event-build DLL is
`b470a71b9d25c56cd5adb3b46861986ada322cdc94d38c1583c5acdf13761024`.
The current friend-tile repair DLL is
`eb04b368ae903a996bdfb3c7309dce622b8e9c35c577630f8c19513ab426bf56`.
See [experiment evidence notes](experiment_results/README.md) for timing scope
and panel-specific qualification caveats.
Initial event-build validation: **71 passed**; follow-up repaired-score and GPU
targeted validation: **115 passed**, plus one Rust ranking-repair test covering
one, six and 129 goods, quote/role/transparency changes, contacts and ties.
The complete repository suite
was not rerun here; the previously documented retired-hybrid test failure is
outside this change. `git diff --check` passed.

## Acceptance And Next Work

- [x] Preserve and cross-check the production native binary.
- [x] Execute identical native economic phases in an isolated event API.
- [x] Test A publication order, alternative-partner dependencies and contact writes.
- [x] Test B local phase order, width-1 parity and absence of global preparation.
- [x] Match B's cheap event oracle to validated shadow publication.
- [x] Match score-wave arithmetic/state to the appropriate A/B oracle, including >128 goods.
- [x] Complete the three-seed 500-cycle economic screen and archive its summary.
- [ ] Measure phase-conditioned local price margins, partner need/opportunity
  and retailer entry; investigate B's larger inequality before promotion.
- [x] Compare A widths 1/8/16 and B width 16 on a matched mature state; verify
  narrow A and B at 10k, with warmed repeats and complete goods/friend sets.
- [ ] Extend timing to matched growth/crisis states and other widths only when
  useful; do not claim the tested widths determine a universal optimum.
- [x] Implement a bounded GPU score/ranking prototype at this read-only seam;
  measure transfers, sorting, eligibility and serial publication separately.
- [x] Reject/remove slower global/chunk sorting, compact records and eager
  offer-index experiments; preserve their measurements and provenance.
- [x] Complete live necessary-condition and wider-wave timing/parity panels;
  reject the slower live guards.
- [x] Validate semantic dependencies and bounded active-agent cache reuse.
- [x] Time friend-tile ranking repair against full rebuild, with all state
  arrays and accounting counters compared to the proper event oracle.
- [ ] Before a larger GPU rewrite, prototype on-demand ranked rows or device-
  resident eligibility/publication. Returning all ranked keys to the CPU is
  expensive; every deferred alternative must remain available, including after
  refills. Do not replace this with a permanent shortlist.
- [ ] Compare larger, sparser networks and multiple seeds after a genuine speed
  gain; preserve growth, specialization, intermediation, monetary circulation,
  friction, drawdown/recovery and welfare-distribution dynamics.

**Decision:** use narrow A for the next implementation step: qualified local
speed gain, unchanged tested decisions/state, no economic scheduling change.
B remains a plausible bolder research candidate, not the default. Do not revive
the old globally synchronized market and do not compensate for bad dynamics
with arbitrary rare-good bonuses or reduced opportunity sets.

## Follow-Up: Basket Computation, Not A New Economic Wave

The 2026-10-04 follow-up combines narrower A reuse with exact session-local
target caching, stable radix ranking and packed observed-input scoring.
It measured about 2.0-2.1x across matched 3k/100/30, 10k/100/30 and 3k/100/100
states without changing economic order. This supersedes the earlier 1.24x
performance result, not its historical provenance or B's behavioral caveats.
Staggered-packed B had no further speed advantage at 10k. Lazy prefix ranking
and coarse priorities also lost to the exact packed candidate.

Production remains unchanged. The follow-up's completed three-seed 500-cycle
screen reuses the completed reference traces after exact configuration/cycle
checks: all 78 common metrics match at every cycle for exact A and for B
against its own event oracle. This is not a new qualification of B's larger
inequality or target-scale behavior. See
[BASKET_ACCELERATION_EXPERIMENTS.md](BASKET_ACCELERATION_EXPERIMENTS.md).
