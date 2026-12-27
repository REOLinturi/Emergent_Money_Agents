# legacy_search Rust backend

This crate implements the optional `_legacy_native_search` module used by `emergent_money.legacy_search_backend`.

Goal:

- keep Python exact legacy mechanics as the semantic reference
- port only the exchange-search hot loop first
- compare native results against the Python backend before any wider port
- support opt-in phenomenon-screening paths that parallelize read-only candidate scoring without replacing the exact reference

Typical build from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e .[dev,native]
maturin develop --manifest-path native\legacy_search\Cargo.toml
```

For a full machine-transfer setup, including the Windows C++ build tools, Rust `PATH`, wheel installation, and validation commands, see `DEVELOPMENT_ENVIRONMENT.md` in the repository root.

The `plan_parallel_phenomenon_candidates` export is used by the deprecated `--experimental-parallel-phenomenon-exchange` wave path. It scores active agents' locally visible exchange candidates in parallel and returns execution-ready plans to the conflict scheduler. It does not perform event-exact sequential commit and should be validated at phenomenon level against selected exact checkpoints.

The accepted phenomenon path uses `--experimental-agent-basket-planning` with `--experimental-session-replan-after-trade`. One active agent searches its locally visible basket choices and replans after accepted trades before the next agent acts. Session-clearing and wave paths are historical diagnostics. See `PHENOMENON_BASELINE.md` for accepted execution semantics and `PROJECT_ASSESSMENT_AND_ROADMAP.md` for the current information-boundary audit and improvement plan.

The isolated `run_basket_agent_events` probe also accepts `target_cache`,
`score_precision`, `rank_block_size` and `packed_scores` diagnostic options.
Probe defaults preserve the reference. The normal cycle entry point now
advertises `BASKET_SEARCH_ABI=1` and accepts `basket_search`.
`ordered-packed` combines exact target reuse, full-key stable radix ranking
and unchanged-arithmetic local-input packing. It is not another permanent
economic model. Lazy-prefix and approximate-priority variants are retained
only as measured diagnostics. See `BASKET_ACCELERATION_EXPERIMENTS.md` for
parity, speed, dependency invalidation, isolated builds and promotion gates.

Direct native calls default to `basket_search="reference"` for compatibility.
The Python bridge explicitly passes `auto`, `reference` or `optimized`; `auto`
uses optimized computation only in the qualified depth-1 native after-trade
basket configuration. All scoring values and economic turn order are retained.
The first-attempt dependency-index activation boundary also matches reference.
The CLI selector is `--native-basket-search`; environment callers can use
`EM_NATIVE_BASKET_SEARCH`. After successful basket cycles, the implementation
is recorded in checkpoint metadata, not model decision state.

`probe_basket_workspace` exports an owned read-only workspace for one actor's
observed local quote fields and necessary live availability masks. It can
optionally include complete ranked keys for an offline oracle. It does not
execute trades. `basket_gpu_resident` keeps exhaustive unsorted keys on CUDA
and returns one first-eligible key per need; final quantity checks and commit
are deliberately outside that experiment. No top-k alternatives are dropped.

Prepared basket dependency indexes are reused between unchanged local sessions,
with activation still **after the first attempt**. Changed quote/contact tiles
invalidate the indexes. This is a computation cache, never an exhaustion flag.

`run_phenomenon_session_stage(..., trace=list)` optionally exports a diagnostic
per-attempt trace after native execution; normal calls allocate no trace and
never call Python per trade. Invalid trace destinations fail before mutation.
The separate `basket_gpu_session` prototype compares local CUDA quantity,
accounting and replan steps to this oracle. It does not register/publish dyadic
changes to the authoritative engine and cannot replace a complete cycle yet.
