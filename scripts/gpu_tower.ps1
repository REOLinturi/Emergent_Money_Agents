# Windows PowerShell 5.1 / PowerShell 7. Start a new powershell -File process.
[CmdletBinding()]
param(
    [ValidateSet('Setup','Prepare','Check','Verify','Compile','Run','Status','Stop','Compare','Evidence')]
    [string]$Action = 'Check',
    [ValidatePattern('^[a-z][a-z0-9_]{0,40}$')]
    [string]$NativeName = 'tower',
    [string]$VenvPath = '.venv',
    [ValidateRange(0,63)][int]$Device = 0,
    [string]$RunId,
    [string]$Resume,
    [ValidateRange(1,3000)][int]$FromDay,
    [ValidateRange(103,100000)][int]$Population,
    [ValidateRange(0,2147483647)][int]$Seed,
    [ValidateRange(1,3000)][int]$Target = 225,
    [ValidateRange(1,3000)][int]$SaveEvery = 100,
    [switch]$Money
)
$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.FullName
$locked = $null
$original = (Get-Process -Id $PID).PriorityClass
$passive = $Action -in 'Status','Stop','Compare','Evidence'
if ($Action -in 'Status','Stop','Run','Compare' -and !$RunId) { throw 'Specify -RunId.' }
if ($FromDay -and !$Resume) { throw 'Specify -Resume when using -FromDay.' }
if ($Action -eq 'Setup' -and $VenvPath -ne '.venv') { throw 'Setup only creates its own .venv.' }

function Call-Python {
    & $py -u @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed with exit code $LASTEXITCODE." }
}

Push-Location -LiteralPath $root
try {
    if (!$passive) {
        (Get-Process -Id $PID).PriorityClass = 'Idle'
        New-Item -ItemType Directory -Force -Path tmp,runs,experiment_results | Out-Null
        # Also cover setup, verification and compilation, not just the day loop.
        $locked = [IO.File]::Open("$root\tmp\tower-launch.lock", 'OpenOrCreate', 'ReadWrite', 'None')
    }
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONPATH = ''
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
    $env:RAYON_NUM_THREADS = '8'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:CUDA_VISIBLE_DEVICES = [string]$Device
    $env:CUPY_CACHE_DIR = "$root\tmp\cupy_tower_cache"
    $env:EM_NATIVE_BASKET_SEARCH = 'optimized'
    $env:EM_PRICE_LIVE = '1'
    if ($Action -eq 'Setup') {
        if (!(Test-Path -LiteralPath '.venv')) {
            & py -3.11-64 -m venv .venv
            if ($LASTEXITCODE) { throw 'Install Windows x64 CPython 3.11 with the py launcher.' }
            New-Item -ItemType File -Path '.venv/tower-env' | Out-Null
        } elseif (!(Test-Path -LiteralPath '.venv/tower-env' -PathType Leaf)) {
            throw 'Not modifying an existing environment. Use a fresh checkout for Setup.'
        }
    }
    $venv = (Resolve-Path -LiteralPath $VenvPath).Path
    $py = (Resolve-Path -LiteralPath "$venv\Scripts\python.exe").Path
    $env:CUDA_PATH = "$venv\Lib\site-packages\nvidia\cuda_runtime"
    $env:EM_TOWER_NATIVE = "$root\tmp\$($NativeName)_native"
    $module = 'scripts.parallel_lab.tower'
    $wheel = "$root\portable\legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl"
    $dll = "$env:EM_TOWER_NATIVE\_legacy_native_search\_legacy_native_search.pyd"
    if ($Action -in 'Setup','Prepare') {
        Call-Python -c 'import sys; assert sys.version_info[:2]==(3,11) and sys.maxsize>2**32'
        if ($Action -eq 'Setup') {
            Call-Python -m pip install --only-binary=:all: -r scripts/gpu_tower_requirements.txt
            Call-Python -m pip check
        }
        if (Test-Path -LiteralPath $wheel -PathType Leaf) {
            if ((Get-FileHash -LiteralPath $wheel).Hash -ne '662843D90401791F79B29E6268D6CAFBDFF177DAA33574B5ADDA03A89E803AC9') {
                throw 'Unrecognized portable Rust wheel.'
            }
            if (!(Test-Path -LiteralPath $env:EM_TOWER_NATIVE)) {
                Call-Python -m zipfile -e $wheel $env:EM_TOWER_NATIVE
            }
            if ((Get-FileHash -LiteralPath $dll).Hash -ne '96F71B1F700B4B54F6F549DB0D9DCB9936155B37465E13FA8DAC6102EDBE0F86') {
                throw 'Unexpected extracted Rust extension.'
            }
        } elseif (!(Test-Path -LiteralPath $dll -PathType Leaf)) {
            if ($Action -eq 'Setup') {
                & cargo fetch --locked --manifest-path native/legacy_search/Cargo.toml
                if ($LASTEXITCODE) { throw 'Rust dependencies unavailable.' }
            }
            & "$PSScriptRoot\build_parallel_lab.ps1" -Name $NativeName -VenvPath $venv
        } else {
            Write-Host "Keeping $dll. For a fresh build choose a new -NativeName."
        }
        Get-FileHash -LiteralPath $dll
        return
    }
    $env:PYTHONPATH = "$env:EM_TOWER_NATIVE;$root\src"
    if ($Action -eq 'Evidence') {
        Call-Python -m scripts.parallel_lab.evidence
        return
    }
    if ($passive) {
        Call-Python -m $module ($Action.ToLowerInvariant()) --run $RunId
        return
    }
    if (!(Test-Path -LiteralPath $dll -PathType Leaf)) { throw 'Run Setup in a fresh checkout first.' }
    $options = @('--target',$Target,'--save',$SaveEvery)
    if ($Money) { $options += '--money' }
    if ($PSBoundParameters.ContainsKey('Population')) { $options += @('--population',$Population) }
    if ($PSBoundParameters.ContainsKey('Seed')) { $options += @('--seed',$Seed) }
    if ($Resume) { $options += @('--resume',$Resume) }
    if ($FromDay) { $options += @('--from-day',$FromDay) }
    switch ($Action) {
        'Check' {
            Call-Python -m $module check @options
        }
        'Compile' {
            $out = 'experiment_results/parallel_blackwell_' + [guid]::NewGuid().ToString('N') + '.json'
            Call-Python -m $module compile --out $out
            Write-Host "NVRTC compile-only report: $out"
        }
        'Verify' {
            Call-Python -m $module check --population 128 --target 16 --save 11
            $work = 'tmp/tower_verify_' + [guid]::NewGuid().ToString('N')
            New-Item -ItemType Directory -Path $work | Out-Null
            $env:EM_NATIVE_BASKET_SEARCH = 'auto'
            Call-Python -m pytest -q -p no:cacheprovider --tb=short -o "pythonpath=tmp/$($NativeName)_native src" `
                --junitxml "$work/unit.xml" --basetemp "$work/pytest" `
                tests/test_parallel_lab.py tests/test_parallel_population.py tests/test_gpu_tower.py tests/test_gpu_money.py
            $env:EM_NATIVE_BASKET_SEARCH = 'optimized'
            Call-Python -m scripts.parallel_lab.audit_bank --out "$work/bank.json"
            Call-Python -m scripts.parallel_lab.day_trial --out "$work/serial.json" --sizes 128 `
                --width 1 32 --pages 6 --both --device-report --small-bank --dated --steps 10 `
                --trace 2048 --check-history --fast-schedule
            Call-Python -m scripts.parallel_lab.resident_trial --out "$work/resume.json" --sizes 128 `
                --days 16 --save 11 --width 32 --audit --pages 6
            Call-Python -m scripts.parallel_lab.money_check --out "$work/money.json"
            Call-Python -m $module seal --work $work
            Write-Host "Verified. Diagnostic files: $work"
        }
        'Run' {
            Call-Python -m $module run --run $RunId @options
        }
    }
} finally {
    if ($locked) { $locked.Dispose() }
    if (!$passive) { (Get-Process -Id $PID).PriorityClass = $original }
    Pop-Location
}
