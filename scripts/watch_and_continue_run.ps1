param(
    [Parameter(Mandatory = $true)]
    [string] $RunDir,

    [int] $WaitUntilCycle = 0,
    [int] $TargetCycle = 0,
    [int] $CheckpointEvery = 5,
    [int] $SampleEvery = 5,
    [int] $PollSeconds = 60
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repoRoot
$env:PYTHONPATH = "src"

$resolvedRunDir = Resolve-Path $RunDir
$logPath = Join-Path $resolvedRunDir "auto_continue.log"

function Write-RunLog([string] $Message) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$timestamp] $Message" | Out-File -FilePath $logPath -Append -Encoding utf8
}

function Get-CheckpointCycle {
    $checkpoint = Join-Path $resolvedRunDir "checkpoint_latest.json"
    if (-not (Test-Path $checkpoint)) {
        return 0
    }
    try {
        $payload = Get-Content $checkpoint -Raw | ConvertFrom-Json
        return [int] $payload.cycle
    } catch {
        Write-RunLog "checkpoint read failed: $($_.Exception.Message)"
        return 0
    }
}

function Get-SummaryEndCycle {
    $summary = Join-Path $resolvedRunDir "summary.json"
    if (-not (Test-Path $summary)) {
        return 0
    }
    try {
        $payload = Get-Content $summary -Raw | ConvertFrom-Json
        return [int] $payload.end_cycle
    } catch {
        Write-RunLog "summary read failed: $($_.Exception.Message)"
        return 0
    }
}

if ($TargetCycle -le 0) {
    throw "TargetCycle must be positive"
}

if ($WaitUntilCycle -le 0) {
    $WaitUntilCycle = Get-CheckpointCycle
}

Write-RunLog "watcher started wait_until_cycle=$WaitUntilCycle target_cycle=$TargetCycle"

while ($true) {
    $summaryCycle = Get-SummaryEndCycle
    $checkpointCycle = Get-CheckpointCycle
    if ($summaryCycle -ge $WaitUntilCycle) {
        break
    }
    Write-RunLog "waiting summary_cycle=$summaryCycle checkpoint_cycle=$checkpointCycle"
    Start-Sleep -Seconds $PollSeconds
}

$currentCycle = Get-CheckpointCycle
if ($currentCycle -ge $TargetCycle) {
    Write-RunLog "target already reached current_cycle=$currentCycle"
    exit 0
}

$remaining = $TargetCycle - $currentCycle
Write-RunLog "continuation starting current_cycle=$currentCycle remaining_cycles=$remaining"

$ErrorActionPreference = "Continue"
& .\.venv\Scripts\python.exe -m emergent_money `
    --backend numpy `
    --resume-from $resolvedRunDir `
    --checkpoint-dir $resolvedRunDir `
    --cycles $remaining `
    --checkpoint-every $CheckpointEvery `
    --sample-every $SampleEvery 2>&1 |
    Tee-Object -FilePath (Join-Path $resolvedRunDir "auto_continue_terminal.log") -Append
$exitCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"

Write-RunLog "continuation ended exit=$exitCode final_cycle=$(Get-CheckpointCycle)"
exit $exitCode
