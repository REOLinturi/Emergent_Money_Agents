# Explicitly export the committed simulation sources, plus one known Windows wheel.
# Do not archive the working tree, .venv, CUDA cache, run directories or personal files.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Wheel,
    [string]$OutputDirectory = 'output'
)
$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.FullName
$expected = 'legacy_native_search-0.1.0-cp311-abi3-win_amd64.whl'
$hash = '662843D90401791F79B29E6268D6CAFBDFF177DAA33574B5ADDA03A89E803AC9'
$inputWheel = Get-Item -LiteralPath $Wheel
if ($inputWheel.Name -cne $expected -or (Get-FileHash -LiteralPath $inputWheel.FullName).Hash -ne $hash) {
    throw 'Only the verified original Windows experiment wheel can be bundled.'
}
Push-Location -LiteralPath $root
try {
    $id = git rev-parse --verify HEAD
    if ($LASTEXITCODE -or $id -notmatch '^[0-9a-f]{40}$') { throw 'Need a committed revision.' }
    $dirty = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $dirty) { throw 'Please use a clean, committed revision.' }
    $sources = @('LICENSE','.gitattributes','.gitignore','pyproject.toml','*.md',
                 'native/legacy_search','src/emergent_money','scripts','tests',
                 'experiment_results/parallel_g*.json')
    $names = @(git ls-files -- @sources)
    if ($LASTEXITCODE -or 'scripts/gpu_tower.ps1' -notin $names -or
        'experiment_results/parallel_g60main.json' -notin $names -or
        'GPU_TOWER_START.md' -notin $names) { throw 'Incomplete release sources.' }
    $bad = @($names | Where-Object { $_ -match '(^|/)(tmp|target|runs|__pycache__|\.venv|\.git|portable)/|\.(whl|zip|dll|pyd|exe|key|pem|bin|pyc)$' })
    if ($bad.Count) { throw "Files outside the source bundle: $bad" }
    $out = New-Item -ItemType Directory -Force -Path $OutputDirectory
    $stem = 'EM-GPU-' + $id.Substring(0,12)
    $zip = Join-Path $out.FullName "$stem.zip"
    $sidecar = Join-Path $out.FullName "$stem.sha256"
    if ((Test-Path -LiteralPath $zip) -or (Test-Path -LiteralPath $sidecar)) {
        throw 'Bundle already exists. Use a fresh destination.'
    }
    git archive --format=zip "--output=$zip" --prefix=Emergent_money/portable/ `
        "--add-file=$($inputWheel.FullName)" --prefix=Emergent_money/ `
        "--add-virtual-file=Emergent_money/REVISION.txt:$id" HEAD -- @sources
    if ($LASTEXITCODE) { throw 'Git archive failed.' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $contents = @($archive.Entries | Where-Object Name | ForEach-Object FullName)
        $wanted = @($names | ForEach-Object { "Emergent_money/$_" })
        $wanted += @("Emergent_money/portable/$expected",'Emergent_money/REVISION.txt')
        if (Compare-Object -ReferenceObject $wanted -DifferenceObject $contents -CaseSensitive) {
            throw 'Unexpected archive contents.'
        }
    } finally { $archive.Dispose() }
    $result = Get-FileHash -LiteralPath $zip
    [IO.File]::WriteAllText($sidecar, "$($result.Hash)  $stem.zip" + [Environment]::NewLine,
                            [Text.Encoding]::ASCII)
    $result | Format-List
} finally {
    Pop-Location
}
