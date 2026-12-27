# Run from the repository root. Never install or replace the active extension.
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('base','combo','winner','obs','par','bycontact','scratch24','gating','solo','hint2')]
    [string]$Variant,
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^[a-z][a-z0-9_]{0,40}$')]
    [string]$Name
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath 'native/legacy_search/Cargo.lock' -PathType Leaf)) {
    throw 'Start at the repository root.'
}
$src = 'native/legacy_search'
$root = "tmp/price_rebuild_$Name"
$crate = "$root/$src"
$wheelDir = "tmp/${name}_wheel"
$extensionDir = "tmp/${name}_native"
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$maturin = (Resolve-Path .venv/Scripts/maturin.exe).Path
$patch = "scripts/price_search_variants/$Variant.patch"
foreach ($path in @($root,$wheelDir,$extensionDir)) {
    if (Test-Path -LiteralPath $path) { throw "Choose a new name. Found: $path" }
}
if ($Variant -ne 'base' -and -not (Test-Path -LiteralPath $patch -PathType Leaf)) {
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
if ($Variant -ne 'base') {
    git apply --check --unidiff-zero "--directory=$root" $patch
    if ($LASTEXITCODE) {throw 'Cannot apply the requested variant to this source'}
    git apply --unidiff-zero "--directory=$root" $patch
    if ($LASTEXITCODE) {throw 'Failed applying the patch to an isolated copy'}
}
cargo test --release --locked --offline --manifest-path "$crate/Cargo.toml"
if ($LASTEXITCODE) {throw 'Rust tests failed'}
& $maturin build --locked --offline --release --manifest-path "$crate/Cargo.toml" --out $wheelDir -i $py
if ($LASTEXITCODE) {throw 'Build failed'}
$wheels = @(Get-ChildItem -LiteralPath $wheelDir -Filter '*.whl' -File)
if ($wheels.Count -ne 1) {throw 'Expected exactly one wheel'}
& $py -m zipfile -e $wheels[0].FullName $extensionDir
if ($LASTEXITCODE) {throw 'Wheel extraction failed'}
Get-FileHash -LiteralPath "$extensionDir/_legacy_native_search/_legacy_native_search.pyd"
