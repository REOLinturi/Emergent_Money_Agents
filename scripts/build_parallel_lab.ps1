# Run from the repository root. Never install or replace the active extension.
param(
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^[a-z][a-z0-9_]{0,40}$')]
    [string]$Name,
    [switch]$PrepareOnly,
    [switch]$Ordered,
    [switch]$Owner,
    [switch]$Control,
    [string]$VenvPath = '.venv'
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath 'native/legacy_search/Cargo.lock' -PathType Leaf)) {
    throw 'Start at the repository root.'
}
if (($Ordered -and $Control) -or ($Owner -and ($Ordered -or $Control))) {
    throw 'Choose only one of -Ordered, -Owner or -Control.'
}
$src = 'native/legacy_search'
$root = "tmp/parallel_rebuild_$Name"
$crate = "$root/$src"
$wheelDir = "tmp/${name}_wheel"
$extensionDir = "tmp/${name}_native"
$py = (Resolve-Path -LiteralPath (Join-Path $VenvPath 'Scripts/python.exe')).Path
$maturin = (Resolve-Path -LiteralPath (Join-Path $VenvPath 'Scripts/maturin.exe')).Path
$patch = "scripts/price_search_variants/combo.patch"
$lab = "scripts/parallel_lab"
foreach ($path in @($root,$wheelDir,$extensionDir)) {
    if (Test-Path -LiteralPath $path) { throw "Choose a new name. Found: $path" }
}
if (-not (Test-Path -LiteralPath $patch -PathType Leaf)) {
    throw "Missing $patch"
}

$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$env:PYO3_PYTHON = $py
$env:CARGO_BUILD_JOBS = '4'
$env:RAYON_NUM_THREADS = '8'
(Get-Process -Id $PID).PriorityClass = 'Idle'
New-Item -ItemType Directory -Path $crate | Out-Null
Copy-Item -Path "$src/Cargo.toml","$src/Cargo.lock","$src/README.md" -Destination $crate
Copy-Item -LiteralPath "$src/src" -Destination $crate -Recurse
git apply --check --unidiff-zero "--directory=$root" $patch
if ($LASTEXITCODE) {throw 'Cannot apply the requested variant to this source'}
git apply --unidiff-zero "--directory=$root" $patch
if ($LASTEXITCODE) {throw 'Failed applying the patch to an isolated copy'}
if ($PrepareOnly) { return }
if (-not $Control) {
    if ($Owner) {
        $changes = "$lab/owner.patch"
        $lab = "$lab/owner"
    } elseif ($Ordered) {
        $changes = "$lab/ordered.patch"
        $lab = "$lab/ordered"
    } else {
        $changes = "$lab/search.patch"
    }
    git apply --check --unidiff-zero "--directory=$root" $changes
    if ($LASTEXITCODE) {throw 'Parallel lab patch does not match the combo control'}
    git apply --unidiff-zero "--directory=$root" $changes
    if ($LASTEXITCODE) {throw 'Parallel lab patch failed'}
    Copy-Item -Path "$lab/*.rs" -Destination "$crate/src"
}
$env:CARGO_TARGET_DIR = Join-Path (Get-Location).Path "tmp/parallel_target"
cargo test --release --locked --offline --manifest-path "$crate/Cargo.toml"
if ($LASTEXITCODE) {throw 'Rust tests failed'}
& $maturin build --locked --offline --release --manifest-path "$crate/Cargo.toml" --out $wheelDir -i $py
if ($LASTEXITCODE) {throw 'Build failed'}
$wheels = @(Get-ChildItem -LiteralPath $wheelDir -Filter '*.whl' -File)
if ($wheels.Count -ne 1) {throw 'Expected exactly one wheel'}
& $py -m zipfile -e $wheels[0].FullName $extensionDir
if ($LASTEXITCODE) {throw 'Wheel extraction failed'}
Get-FileHash -LiteralPath "$extensionDir/_legacy_native_search/_legacy_native_search.pyd"
