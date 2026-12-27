# Development Environment And Machine Transfer

For the directed GPU population experiments use the separate
[Windows tower checklist](GPU_TOWER_START.md) and its pinned
[Python requirements](scripts/gpu_tower_requirements.txt). The experimental
Rust build is extracted to a private directory; do not install it as the
production extension. The rest of this page describes earlier configurations.

This document lists the tools needed to move Emergent Money development and computation to another Windows machine. It separates the required CPU/Rust exact-path toolchain from the optional CUDA/GPU toolchain.

## Recommended Baseline

Use a project-local Python virtual environment for all development, benchmarks, dashboards, and long runs. Do not rely on globally installed Python packages when comparing native Rust builds, because the global interpreter may load an older `_legacy_native_search` module.

Required baseline tools:

- Git
- 64-bit Python `3.11`
- PowerShell
- Visual Studio Build Tools `2019` or newer, with the C++ build tools and a Windows SDK
- Rust stable toolchain through `rustup`
- Rust `rustfmt` component for formatting native code
- Project Python dependencies from `pyproject.toml`
- `maturin`, installed through the `native` optional dependency

Optional GPU tools:

- Recent NVIDIA driver visible through `nvidia-smi`
- CUDA-compatible CuPy package matching the target CUDA stack
- Sufficient GPU memory for the chosen scenario

The current laptop baseline is enough for CPU/Rust optimization work. Large GPU experiments should preferably run on the tower machine with the larger VRAM budget.

## Fresh Windows Setup

Install Python `3.11` and Git normally. Then install Visual Studio Build Tools with the C++ workload. On this project, the verified build environment used:

```text
C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat
```

Install Rust with `rustup` and make sure Cargo is on `PATH`:

```powershell
rustup default stable
rustup component add rustfmt
rustc --version
cargo --version
cargo fmt --version
```

If `rustc` and `cargo` are installed but not visible in a new PowerShell window, add this directory to the user `PATH`:

```text
%USERPROFILE%\.cargo\bin
```

## Project Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .[dev,native]
```

Use the virtual environment interpreter explicitly in scripts and benchmarks when there is any doubt:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m emergent_money --help
```

Set `PYTHONPATH` for direct module execution from a checkout:

```powershell
$env:PYTHONPATH = "src"
```

## Rust Native Extension

The optional Rust/PyO3 extension lives in `native/legacy_search` and provides the `_legacy_native_search` module. It is part of the current exact-path acceleration work.

Build the wheel from the repository root:

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cmd.exe /c '"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && .venv\Scripts\python.exe -m maturin build --release -m native\legacy_search\Cargo.toml'
```

Install the freshly built wheel into the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall native\legacy_search\target\wheels\legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl
```

If a running dashboard or long-run process locks the installed native module,
do not overwrite `site-packages` mid-run. Build to a temporary wheel directory
and put the package on the project `src` path for the next run:

```powershell
$env:CARGO_TARGET_DIR = "C:\tmp\em_legacy_search_target"
cmd.exe /c '"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && .venv\Scripts\python.exe -m maturin build --release -m native\legacy_search\Cargo.toml --out C:\tmp\em_legacy_search_wheels'
New-Item -ItemType Directory -Force -Path src\_legacy_native_search
tar -xf C:\tmp\em_legacy_search_wheels\legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl -C src _legacy_native_search/__init__.py _legacy_native_search/_legacy_native_search.pyd
```

The local `src\_legacy_native_search` directory is ignored by Git. With
`PYTHONPATH=src`, the run uses that freshly built extension before any older
global install.

Check that the virtual environment loads the native module:

```powershell
.\.venv\Scripts\python.exe -c "import _legacy_native_search; print(_legacy_native_search.__file__)"
```

Run the native-path regression gate:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\test_legacy_cycle_native.py tests\test_native_cycle_compare.py tests\test_native_behavior_compare.py tests\test_long_run.py -q
```

For a broader local check:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\test_long_run.py tests\test_artifact_analysis.py tests\test_native_cycle_compare.py tests\test_native_behavior_compare.py tests\test_dashboard.py tests\test_service.py tests\test_legacy_cycle_native.py -q
```

## CUDA / CuPy Setup

CUDA is optional for current exact CPU/Rust work, but needed for GPU backend experiments. First verify the driver:

```powershell
nvidia-smi
```

Install a CuPy package that matches the target CUDA stack. The current project has used CUDA 12-series wheels:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install cupy-cuda12x nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12
```

Use a workspace-local CuPy kernel cache:

```powershell
New-Item -ItemType Directory -Force -Path .cupy_cache
$env:CUPY_CACHE_DIR = "$PWD\.cupy_cache"
```

Run a small CUDA smoke test before any long GPU experiment:

```powershell
$env:PYTHONPATH = "src"
python -m emergent_money --backend cuda --cycles 2 --population 64 --goods 8 --acquaintances 12 --active-acquaintances 4
```

If CuPy reports that `CUDA_PATH` cannot be detected, first run the smoke test. The pip-provided runtime packages may still be sufficient. Set `CUDA_PATH` only if CuPy actually fails to compile or launch kernels on the target machine.

### Cooperative Session Experiment

The isolated resident-session kernel needs cooperative-group headers and the
device runtime library in addition to NVRTC. On this Windows pip installation,
ordinary score kernels worked but cooperative compilation failed with
`CUDA is not found` until this process-local path was set:

```powershell
$env:CUDA_PATH = "$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
Test-Path "$env:CUDA_PATH\include\cooperative_groups.h"
Test-Path "$env:CUDA_PATH\lib\x64\cudadevrt.lib"
```

Both checks must succeed; otherwise use the matching installed CUDA Toolkit.
No additional installation was needed on the current laptop. Cooperative
launch support is checked at runtime. Kernels use bounded attempt chunks
because Windows display-driver watchdogs make unbounded persistent launches
unsuitable. This is an experiment, not `--backend cuda` production integration.
See [BASKET_ACCELERATION_EXPERIMENTS.md](BASKET_ACCELERATION_EXPERIMENTS.md).

## Hardware Notes

CPU/Rust exact-path work benefits from high single-thread speed and fast memory. The exact trade-commit core is intentionally sequential until a Rust sequential reference is complete and validated, so simply adding many CPU threads does not automatically speed up the accepted exact path.

GPU memory matters for large parallel experiments. Avoid materializing dense arrays of shape `population * acquaintances * goods * goods` at report scale. For example, `10000 * 150 * 100 * 100` float32 scores would be about `60 GB` for one score tensor before auxiliary buffers. The laptop RTX 4090 with 16 GB VRAM is useful for development and tiled kernels; the 96 GB tower GPU is the better target for large GPU validation runs.

## Operational Commands

### Keep Long Computations Awake

`run_long_simulation` now holds a Windows `AwakeGuard` automatically. It uses
typed, checked `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`
and restores the entering thread's previous request on success or exception.
A refused request aborts before simulation starts. The display may sleep;
the power plan is not changed. Non-Windows runs are unchanged.

For development/build work outside that runner, a bounded helper can hold the
same request and write a status heartbeat. Choose a fresh stop-file name:

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m emergent_money.power_guard `
  --seconds 14400 --stop-file tmp\development_awake.stop `
  --status-file tmp\development_awake.json
```

End it by creating its stop file or interrupting the helper. Scheduled long
runs do not need this extra process: their scoped request is automatic.
Run background helpers with `Start-Process -WindowStyle Hidden`, explicit
working directory and separate output/error logs, as with simulation wrappers.

Keep AC power connected and the lid open. This request prevents automatic
**idle sleep**, not deliberate user sleep, lid closure, power loss or a forced
Windows update/restart. It cannot guarantee that a machine will never shut
down. Continue checkpointing. Microsoft documents these limits in
[SetThreadExecutionState](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate).

Read-only dashboard attached to a run directory:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m emergent_money --dashboard --dashboard-run-dir runs\some_run_dir
```

Long exact/native run with uncompressed checkpoints:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m emergent_money --backend numpy --experimental-native-stage-math --experimental-native-exchange-stage --cycles 2000 --population 3000 --goods 30 --acquaintances 100 --active-acquaintances 100 --checkpoint-dir runs\run_name --checkpoint-every 5 --sample-every 5 --uncompressed-checkpoint
```

`--uncompressed-checkpoint` is recommended for long local runs when disk space is sufficient. It changes artifact size, not model behavior, and avoids the large CPU cost of compressing `.npz` checkpoints.

## Reliable Long-Run Launch From Codex

Preferred helper for the current per-agent basket phenomenon path:

```powershell
.\scripts\start_agentbasket_overnight.ps1 -Cycles 1500 -Port 8057
```

The helper:

- creates a timestamped `runs\...` artifact directory unless `-RunName` is given
- writes `run.ps1` and `dashboard.ps1` into that run directory for repeatability
- starts both the long run and read-only dashboard in hidden PowerShell windows
- uses the accepted per-agent basket path with Rust stage math, after-trade replan, full `3000 / 100 / 100` local opportunity evaluation, and exchange-media reserve diagnostics
- sets `$ErrorActionPreference = "Continue"` only around the Python command so CuPy `CUDA_PATH` warnings written to stderr are logged but do not abort the wrapper
- prints the dashboard URL and a checkpoint-cycle check command

Example with an explicit run name:

```powershell
.\scripts\start_agentbasket_overnight.ps1 -RunName agentbasket_reserve_b05_welfare_3000_100_100_1500_seed2009_night -Cycles 1500 -Port 8057
```

When launching overnight runs from the Codex desktop sandbox, a plain PowerShell background launch can fail in recurring ways:

- inherited sandbox permissions may prevent writing logs or checkpoints
- child processes can disappear if the launch was not actually outside the sandbox
- PowerShell can treat native-process stderr as an error when `$ErrorActionPreference = "Stop"`, so harmless CuPy warnings can stop the wrapper
- an already-used dashboard port can leave the browser attached to an old run

If the helper returns but no checkpoint appears within about a minute, relaunch it out-of-sandbox/elevated through Codex. If a port is busy, choose a new `-Port`.

Canonical wrapper rule for future run scripts:

```powershell
$ErrorActionPreference = "Stop"
"run started $(Get-Date -Format o)" | Out-File -FilePath $WrapperLog -Encoding utf8

# Native Python stderr is not authoritative on this project: CPU-only CuPy
# imports can emit a CUDA_PATH warning even when the simulation is healthy.
$PreviousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& ".\.venv\Scripts\python.exe" @Args 2>&1 | Tee-Object -FilePath $TerminalLog
$ExitCode = $LASTEXITCODE
$ErrorActionPreference = $PreviousErrorActionPreference

"run ended $(Get-Date -Format o) exit=$ExitCode" | Out-File -FilePath $WrapperLog -Append -Encoding utf8
exit $ExitCode
```

Do not put the Python command under `$ErrorActionPreference = "Stop"` while redirecting `2>&1`. PowerShell can convert harmless native stderr, especially the CuPy `CUDA_PATH` warning, into `NativeCommandError` and stop the wrapper before it records the true Python exit code. Also prefer launching the generated run/dashboard scripts outside the Codex sandbox when they must write under `runs\...`; otherwise the symptom can be an empty run directory, a wrapper log with only `run started`, or no fresh checkpoint.

Older `.cmd`-based launch scripts remain useful for fixed historical experiments. The older reliable pattern was to put the run and dashboard commands in `.cmd` files and launch those files with Windows `cmd start` outside the sandbox. Example:

```powershell
C:\Windows\System32\cmd.exe /c "start ""Emergent Rulesfix Run"" /min ""C:\Codex_Demot\Emergent_money\run_rulesfix_3000_30_100_2000.cmd"" & start ""Emergent Rulesfix Dashboard"" /min ""C:\Codex_Demot\Emergent_money\dashboard_rulesfix_3000_30_100_2000.cmd"""
```

Verification commands:

```powershell
netstat -ano | Select-String -Pattern ':8057'
Invoke-WebRequest -Uri 'http://127.0.0.1:8057/' -UseBasicParsing -TimeoutSec 10
.\.venv\Scripts\python.exe -c "import json; print(json.load(open(r'C:\Codex_Demot\Emergent_money\runs\RUN_NAME\checkpoint_latest.json', encoding='utf-8'))['cycle'])"
```

## Migration Checklist

### Basket Computation Selector

Rebuild the Rust extension from current source; do not copy an old ABI-0
binary from another checkout and assume the optimized path is active.
Verify with:

```powershell
$env:PYTHONPATH='src'
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe -c "import _legacy_native_search as n; print(n.__file__, n.BASKET_SEARCH_ABI)"
```

The expected capability is `BASKET_SEARCH_ABI=1`. For the accepted basket
configuration, normal `auto` selects optimized computation. Add
`--native-basket-search reference` to the original run or resume command to
restore the previous calculation without changing its economic parameters.
For direct Python engine calls use `$env:EM_NATIVE_BASKET_SEARCH='reference'`;
remove that variable to return to `auto`. Rayon reads its thread setting when
its pool is first created, so change the count before starting Python.

Before replacing a locally deployed binary, preserve its file/hash, stop
only relevant users of that DLL, install the newly tested wheel and rerun
the regression gate. Check `native_basket_execution` in checkpoint/summary
JSON to verify the actual selected implementation, not merely the requested
CLI flags. Bounded CUDA eligibility tests require the existing CuPy/CUDA
toolchain; they are not an alternative production backend.

### Transfer Checks

Before moving serious runs to another machine:

- Confirm `python --version` is `3.11.x`.
- Create and use `.venv`; do not depend on global site-packages.
- Confirm `rustc --version`, `cargo --version`, and `python -m maturin --version`.
- Confirm Visual Studio `vcvars64.bat` exists and the Rust wheel builds.
- Install the Rust wheel into `.venv` and confirm `_legacy_native_search` imports from `.venv`.
- Run the native regression gate before trusting accelerated exact runs.
- For GPU work, confirm `nvidia-smi`, CuPy import, and a small `--backend cuda` smoke test.
- Use the same scenario parameters, seed, checkpoint interval, and acceleration flags when comparing machines.

### Resident Population Experiment

This is not selected by `--backend cuda` or `--native-basket-search`. Use the
isolated API/benchmark; the complete-cycle prototype is not production dispatch.
The same cooperative-launch CuPy/runtime setup is sufficient; no additional
tool installation was needed for the authoritative population milestone.

```powershell
$env:PYTHONPATH='src'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe -m pytest tests\test_basket_gpu_population.py `
  tests\test_basket_gpu_session.py -q -p no:cacheprovider
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_population.py `
  --checkpoint runs\MATCHED_CHECKPOINT --actors 3000 --repeats 3 `
  --output tmp\resident_population_benchmark.json
```

The benchmark inhibits idle sleep, runs CPU/GPU trials serially at Idle priority
with eight Rayon workers, compares every state array exactly and records
imports/exports separately. It uses the untraced native session-stage oracle,
not optimized whole-cycle time. Do not run competing economy jobs during it.
`scripts/diagnose_basket_gpu_population.py` stops at the first attempt mismatch
and saves a trace/cache diagnostic if a parity gate fails.

The actor-stage port also covers surplus/leisure production, contact renewal,
debt/failure, learning, prices/roles, spoilage and transparency/reputation.
Verify those phases with the existing stage verifier's `--all-actor-phases`
option. The normal-reset actor benchmark uses optimized Rust event search:

```powershell
.venv\Scripts\python.exe scripts\verify_basket_gpu_population_stages.py `
  --checkpoint runs\MATCHED_CHECKPOINT --all-actor-phases --actors 128 `
  --output tmp\gpu_all_actor_parity.json
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_actor_stages.py `
  --checkpoint runs\MATCHED_CHECKPOINT --repeats 3 `
  --output tmp\gpu_all_actor_benchmark.json
```

Omitting `--actors` in the benchmark runs every actor; it never silently caps
the population/friends/goods. Both scripts inhibit idle sleep and use Idle
priority. Do not infer complete-cycle throughput: shared market closing,
metrics/checkpoints and imports/exports are outside the actor timing.

Complete-cycle correctness and timings have a separate command:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_basket_gpu_cycle.py -q -p no:cacheprovider
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_cycles.py `
  --checkpoint runs\MATCHED_CHECKPOINT --cycles 3 --repeats 1 `
  --checkpoint-dir tmp\complete_cycle_gate --checkpoint-every 5 `
  --output tmp\gpu_complete_cycles.json
```

This includes normal CPU snapshots/history and declared checkpoint I/O, but
excludes initial load/import/compilation and parity-only exports. All arrays,
counters, market scalars, snapshots and history must match optimized Rust.
Omit `--checkpoint-dir` only when explicitly measuring without checkpoint I/O.
Check effective population/goods/friends in the result, not the folder name.

For a new target-scale initialization using only a checkpoint's model profile,
pass all three explicit flags: `--fresh-population 10000 --fresh-goods 100
--fresh-friends 100`. All 100 friends/goods are active. The artifact labels this
as fresh, stores the full effective configuration and starts at cycle 0; it
does not reuse a smaller-degree checkpoint's economy. Early no-trade cycles
cannot qualify mature-run speed. `--host-score-validation` is a computational
control for the device error-flag optimization, not an economic model variant.

The launch-sweep helper releases unused CuPy memory pools **between trials**
and records live/cached bytes. Each new owner uses a private stream, so repeated
owners can retain allocation caches despite zero live allocations. This is
benchmark housekeeping, outside timed execution; do not flush a running owner's
pool each actor/cycle. Sweep results are saved incrementally to survive failure.

For observational search/dispatch profiling, retain every actor and sample only
the timing markers:

```powershell
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_actor_stages.py `
  --checkpoint runs\MATCHED_CHECKPOINT --workers 8 --repeats 1 --profile-actors 64 `
  --output tmp\gpu_kernel_dispatch_profile.json
```

`--profile-actors` does not restrict actor execution. The JSON separates sampled
packing/scoring/search/publication and per-kernel CUDA-event intervals from
control readback/host post-return. Enqueue gaps and profiling overhead remain;
do not call these pure GPU busy times or whole-cycle throughput. Computational
launch sweeps now reverse variant order on alternate repetitions to reduce
clock/load bias. Keep ordinary unprofiled paired timings for speed claims.

For an isolated inner search profile:

```powershell
.venv\Scripts\python.exe scripts\profile_basket_gpu_inner.py `
  --checkpoint runs\MATCHED_CHECKPOINT --actors 512 `
  --output tmp\gpu_inner_profile.json
```

This instruments a separate compilation with NVIDIA's target-specific
`globaltimer`, not the normal simulation clock. It reports block-0 critical
path intervals separately from overlapping per-block row totals; these must
not be added together. Instrumentation/preemption/waits are included, and this
is an ascending actor prefix, not a complete cycle or population forecast.
Every state/counter is still compared with optimized Rust. The normal session
compiler specializes only the actual unchanged array dimensions. Its source
hash includes those constants; raw `.cu` hashes alone no longer identify the
compiled session. No approximate math, agent/choice cap or economic scheduling
change is part of this compiler optimization.

The inner profile also separates incremental common-pair maintenance; it is
an exact necessary-mask representation, not a product/contact shortlist. For
a read-only density check at a completed checkpoint:

```powershell
.venv\Scripts\python.exe scripts\diagnose_basket_candidate_masks.py `
  --checkpoint runs\MATCHED_CHECKPOINT --output tmp\candidate_mask_density.json
```

Use ordinary alternating-order sweeps to decide whether a representation or
launch change is useful. `sweep_basket_gpu_launch.py --threads` accepts
64/128/256 threads and records the choice. When comparing an older raw session
source against current dimension-specialized compilation, include
`--reference-specialize-dimensions`; otherwise more than one computational
change is being measured. Generic shuffle-only row reductions and full common
bitmap/list rebuilds are rejected; see the experiment log for their artifacts.

`--thread-choices 256,128,64 --blocks 76 --actors 512 --repeats 5` compares
the cooperative session launch sizes in the same alternating-order sweep.
The thread count is recorded per variant; scoring still evaluates all options.
This is not a change to economic order or active contact/product counts.
`--reference-score-source` compares a saved generic scorer without changing the
current session kernel. Scorer dimension specialization was rejected for noisy
1-2% gains; do not confuse it with retained session dimension specialization.

For the read-only reporting-component benchmark:

```powershell
.venv\Scripts\python.exe scripts\benchmark_monetary_aggregates.py `
  --checkpoint runs\MATCHED_CHECKPOINT --repeats 5 `
  --output tmp\monetary_reporting_comparison.json
```

It compares cycle aggregates with the full good-table oracle, checks all six
floats and unchanged state hashes, and excludes load/warmup/hash work from
timings. Normal dashboard good tables retain all local diagnostics. This
benchmark is CPU observer work, not a whole-cycle/GPU speed measurement.

The gathering/scoring CUDA Graph trial is rejected for insufficient complete-
cycle benefit. To replay its saved negative control, append `--graph-prolog both`
and `--reference-owner tmp\basket_gpu_population_rejected_graph_prolog_20261004.py`
to `sweep_basket_gpu_launch.py` with device score validation. Actor order,
cooperative trades and the full scorer are unchanged. Cold per-actor capture
is excluded from prefix timing and reported separately. Marked profiles use
direct launches to retain original phase boundaries, not graph phase timings.

For an inclusive alternating complete-cycle comparison:

```powershell
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_cycles.py `
  --checkpoint runs\MATCHED_CHECKPOINT --cycles 1 --repeats 5 `
  --graph-prolog --compare-direct `
  --reference-owner tmp\basket_gpu_population_rejected_graph_prolog_20261004.py `
  --output tmp\graph_cycle_comparison.json
```

Use `--checkpoint-dir tmp\MATCHED_IO_PANEL` when I/O is part of the measurement.
Each variant/repeat writes its own path. The artifact records memory before/
after capture and each cycle, per-variant medians and cold preparation time.
CUDA driver memory includes graph/context allocations outside the CuPy pool;
the pool alone is not a complete graph-memory budget. Current ordinary owner/
three-checkpoint gates do not load this negative control. These are explicit
saved computational controls, not new economic scheduling paths.

Bounded ordered device orchestration is an explicit diagnostic trial:

```powershell
.venv\Scripts\python.exe scripts\sweep_basket_gpu_actor_driver.py `
  --checkpoint runs\MATCHED_CHECKPOINT --actors 512 --batches 1,2,4 `
  --repeats 5 --output tmp\device_actor_prefix_comparison.json
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_cycles.py `
  --checkpoint runs\MATCHED_CHECKPOINT --device-actor-batch 2 `
  --compare-direct --cycles 1 --repeats 5 `
  --output tmp\device_actor_complete_comparison.json
```

Use `--cycles 3 --checkpoint-dir tmp\MATCHED_IO_PANEL` separately for multi-cycle
state/history/checkpoint gates. `verify_basket_gpu_population_stages.py` accepts
`--device-actor-batch 2 --all-actor-phases` for the three mature checkpoints.
The production/default owner is unchanged. A batch bounds ordered event work,
not simultaneous preparation/clearing. A four-session-chunk kernel budget also
yields long replan sessions without regathering/rescoring or advancing actors;
the next launch resumes the same local session before publication. All options
and economic attempt budgets remain unchanged. Artifacts record yields, exact
state gates, input/combined hashes, compiler resources and both timing maxima.

CUDA events around host launches include CPU enqueue gaps. Separate device
`globaltimer` readings exclude those gaps but include device preemption; neither
is pure hardware busy time. The single 40-byte readback contains five progress
ints, padding and two timers, not agent data. The observed device duration gate
is 250 ms; this is a conservative test margin, not proof of watchdog safety in
unseen states. Do not increase batches or run unbounded whole-cycle kernels on
the display GPU based only on short prefixes. Never interpret a prefix gain
as complete 10k/100/100 or thousands-of-cycles qualification.

Additional exact computational probes (ordinary production dispatch unchanged):

```powershell
.venv\Scripts\python.exe scripts\verify_basket_gpu_gain_sqrt.py `
  --output tmp\gain_root_numeric_equivalence.json
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_cycles.py `
  --checkpoint runs\MATCHED_CHECKPOINT --quantity-cap-shortcut `
  --compare-direct --cycles 3 --repeats 3 `
  --checkpoint-dir tmp\MATCHED_IO_PANEL --checkpoint-every 3 `
  --output tmp\quantity_cap_complete_comparison.json
```

Use the same `.venv`, `PYTHONPATH`, `CUDA_PATH`, Idle/8-worker and scoped-awake
setup above. The standalone numerical verifier sets its CuPy cache inside
`tmp/wave_gpu_cache`, not the restricted user-home `.cupy` directory. It checks
every positive f32 root input >= EPS, including the unrounded gain predicate,
but does not measure an economic-cycle speedup. `--quantity-gain-sqrt` selects
that explicit whole-cycle trial; its 3k median gain is presently inconclusive.

`--fresh-population 10000 --fresh-goods 100 --fresh-friends 100` uses a checkpoint
only as a config template and initializes a new state with ALL contacts active.
Record that early-cycle scope; it is not a mature throughput or phenomenon gate.
Source loading/import/compile and parity-only exports are excluded, normal
metrics/history and declared checkpoint I/O are included. Do not mix these
numbers with actor-only probes or another config's reserve/standardization rules.

The `--lazy-scores` (including `--initial-eligible-scores`) and compact warp-row
probes are documented negative controls only. They preserve economic choices
but measured substantially slower; do not use them for overnight economies or
promote them automatically. The exact CPU observer predicate reduction IS
retained after old/full table parity, boundary tests and matched read-only
timings; it avoids full f64 history copies without changing metric definitions.

Host transport and speculative row arithmetic are explicit diagnostic controls:

```powershell
.venv\Scripts\python.exe scripts\benchmark_basket_gpu_cycles.py `
  --checkpoint runs\MATCHED_CHECKPOINT --pinned-control --compare-direct `
  --cycles 1 --repeats 5 --output tmp\pinned_control_cycle_pairs.json
.venv\Scripts\python.exe scripts\sweep_basket_gpu_launch.py `
  --checkpoint runs\MATCHED_CHECKPOINT --row-plan --row-plan-full-trade `
  --reference-session src\emergent_money\backend\basket_session_kernel.cu `
  --reference-specialize-dimensions --blocks 76 --actors 512 --repeats 5 `
  --output tmp\row_plan_prefix_pairs.json
```

The pinned probe reuses only 20 bytes and copies the public result so later
launches cannot mutate old returned controls. Blocking current-stream/error
semantics are unchanged. Its initial complete-cycle gain is inconclusive.
Row planning speculates under immutable session state, not parallel agent
clearing. Only the original winning row commits/cache-publishes; all candidates
remain active. Quantity-only prefixes offered no stable gain. Neither probe is
a production mode or a basis for overnight economies without inclusive gates.

For the exact frozen-quote last-key trial, replace the row flags above with
`--frozen-quote-cache`; complete-cycle pairs accept that flag with
`--compare-direct`. Quote/price arithmetic is unchanged on every cache miss;
all quantity/stock/cap decisions remain live. Diagnostic trace-tail storage
cannot increase the configured attempt capacity during reset.

If the local sandbox refuses `.pyc` creation, tests/imports can use `python -B`.
For an explicit compile-only check set `PYTHONPYCACHEPREFIX` to a workspace `tmp`
directory rather than escalating access to generated files. This does not
change the simulation or its native binary. CuPy's kernel cache remains the
existing workspace `tmp/wave_gpu_cache` path.

The explicit cooperative-occupancy diagnostic uses `--occupancy-grid` on the
paired sweep, `--blocks 100 --reference-blocks 76` with the unchanged reference
session/specialization flags. Complete-cycle pairs use `--occupancy-grid
--grid-blocks 100 --compare-direct`. Actual CUDA driver compiled-function
occupancy, not just SM count, limits every launch/thread size. Arithmetic,
actor ordering and immediate dyadic publication remain unchanged. Record the
kernel attributes and occupancy limits; never blindly oversubscribe a
cooperative grid or infer a cycle-wide gain from a row-prefix result.

Live rejection-density diagnostics and exact frozen/live index probes:

```powershell
.venv\Scripts\python.exe -B scripts\audit_basket_gpu_predicates.py `
  --checkpoint runs\MATCHED_CHECKPOINT --actors 512 `
  --output tmp\live_predicate_audit.json
.venv\Scripts\python.exe -B scripts\sweep_basket_gpu_launch.py `
  --checkpoint runs\MATCHED_CHECKPOINT --predicate-bitsets `
  --reference-session src\emergent_money\backend\basket_session_kernel.cu `
  --reference-specialize-dimensions --blocks 76 --actors 512 --repeats 5 `
  --output tmp\predicate_bitset_pairs.json
```

`--positive-common` selects the separate rejected positive index/inverse-list
control; do not promote it or use it for overnight economies. Both flags are
mutually exclusive with other trials. Complete-cycle pairs accept either with
`--compare-direct`, but only run those if prefix gains justify the cost. All
scores/options remain exhaustive; only their computational indexing changes.
Both rebuild every session and update membership on exhaustion/replenishment.
The predicate audit separately counts invalid score, below-frontier, live mask
and overlap rejection. It changes no economic state, but has instrumentation
overhead and must never be treated as a throughput measurement.

`--observation-prefixes` selects the isolated exact ordered-prefix experiment
in the same prefix/complete-cycle pair drivers. Prefixes resume unchanged
ascending f64 sums; no parallel reassociation or subtract/add delta is used.
Every actor/session resets them, and the earliest changed friend invalidates
the suffix. It is not a production CLI mode. These new trace-tail diagnostics
bind storage after ALLOCATED capacity, even if `reset()` lowers the configured
attempt limit; no diagnostic extra storage permits limit growth.

`--rank-bins` in the prefix sweep selects the rejected exact frozen-key index,
not a new economic path. Do not use it for long runs. Its all-key compaction is
included in measured time. `--wide-warp-threads 512` or `1024` selects an explicit
wide cooperative geometry trial; use logical `--threads 256`, explicit small
`--blocks 1,2,4`, and `--reference-blocks 76` with the unchanged reference source
and specialization flags above. Actual launch width, compiled register/shared
memory attributes and cooperative occupancy limits are saved in the JSON.
Launch bounds may cause spills but cannot change arithmetic. The compiled
occupancy gate is never bypassed. Both flags exclude other experimental modes;
the normal owner stays unchanged until repeatable inclusive gains and parity.

`--wide-parallel-observations` requires `--wide-warp-threads` and adds independent
widening into a fixed-capacity scratch tail, followed by the original ascending
sum. `--thin-attempt-trace` is a separate diagnostic trial, omitting only fields
5/8/9; ALL fields consumed by reciprocal contact replay and totals remain.
Never remove the complete trace as "write-only": `population_publish_links`
uses it. Thin sessions reject the full diagnostic `.run()` API; population
execution/export still exposes complete economic state. These are not defaults
or production CLI modes, and negative/noisy timings are not promoted.

The prefix sweep also supports mutually exclusive diagnostic flags
`--publication-epoch`, `--readonly-inputs`, `--effective-cache`, `--row-publish`.
Use the unchanged `--reference-session` plus `--reference-specialize-dimensions`
for alternating controls. All keep serial actors, full options and exact
integer minima. Publication epochs require SM70+ and actual compiled occupancy;
do not weaken release/acquire ordering. Effective caches reset each session and
bind their trace tail after allocated capacity, not a smaller reset limit.
These flags are NOT production choices or accepted whole-cycle speedups.

`--row-queue` is a separate rejected computational prefix trial: it assigns
independent rows of ONE actor to worker blocks without changing agent turns
or either grid dependency. Do not use it for long runs. Full-cycle benchmark
flags `--row-publish` and `--effective-cache` support `--compare-direct` for
short confirmation only. Their normal reporting stays included; checkpoint
I/O is included only with the explicit checkpoint options and recorded as such.

The conditional-graph capability prerequisite uses existing MSVC, pip CUDA
headers/device runtime and the installed driver, with no new installation:

```powershell
cmd.exe /c '"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cl.exe /nologo /W4 /I .venv\Lib\site-packages\nvidia\cuda_runtime\include scripts\cuda_conditional_graph_abi.c /Fe:tmp\cuda_conditional_graph_abi_20261005.exe /Fo:tmp\cuda_conditional_graph_abi_20261005.obj'
$env:PYTHONPATH='src'
$env:CUDA_PATH="$PWD\.venv\Lib\site-packages\nvidia\cuda_runtime"
$env:CUPY_CACHE_DIR="$PWD\tmp\cupy_conditional_graph_cache"
$env:RAYON_NUM_THREADS='8'
.venv\Scripts\python.exe -B scripts/verify_cuda_conditional_graph.py --abi-executable tmp/cuda_conditional_graph_abi_20261005.exe --output experiment_results/cuda_conditional_graph_litmus_20261005.json
```

The source, not the machine-specific `tmp` executable, is the portable artifact.
Rebuild the host ABI gate on the destination; mismatched SDK versions/layouts
are intentionally rejected. CUDA header nameless-union warnings are SDK C4201,
not build failures. The finite capability test does not execute agents or prove
speed. `--conditional-session` in the prefix sweep is an isolated, unpromoted
bounded session-loop trial. Its graph preparation is INCLUDED in elapsed time
and separately recorded; default execution and the production CLI are unchanged.

The separate nested capability prerequisite uses the same environment:

```powershell
.venv\Scripts\python.exe -B scripts/verify_cuda_nested_conditional_graph.py --output experiment_results/cuda_nested_conditional_graph_litmus_20261005.json
```

It exercises bounded scalar counters, not a population or a speed benchmark.
`tests/test_cuda_conditional_graph_resources.py` additionally gates failed graph
instantiation cleanup and explicit/idempotent cache/resource destruction. A
pre-requested stop is tested, NOT concurrent cross-stream user cancellation.
The two conditional prototypes deliberately expose no production CLI route.
