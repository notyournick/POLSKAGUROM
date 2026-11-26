<#
.SYNOPSIS
    Audits host memory allocations from a victory stderr log or live process.
.DESCRIPTION
    PowerShell 5.1 compatible script that parses MemoryTopology and ramline
    entries from *_stderr.log, or samples live process memory and system free RAM.
#>
param(
    [string]$LogPath = "",
    [int]$TargetPid = 0,
    [string]$ProcessName = "victory",
    [int]$DurationSec = 30,
    [int]$IntervalSec = 2,
    [string]$OutJson = ""
)

$ErrorActionPreference = "Stop"
$inv = [System.Globalization.CultureInfo]::InvariantCulture

function Parse-RamlineValue {
    param([string]$Line, [string]$Key)
    $m = [regex]::Match($Line, "(?:^|\s)$([regex]::Escape($Key))=([0-9]+(?:\.[0-9]+)?)")
    if ($m.Success) {
        return [double]::Parse($m.Groups[1].Value, $inv)
    }
    return 0.0
}

$report = [ordered]@{
    timestamp      = (Get-Date).ToString("o")
    mode           = ""
    log_path       = $null
    memory_topology = $null
    last_ramline   = $null
    peak_ramline   = $null
    live_samples   = @()
    min_free_ram_mb = $null
    gate_pass      = $null
}

# --- Mode 1: Log analysis ---
$resolvedLog = $LogPath
if ([string]::IsNullOrWhiteSpace($resolvedLog) -and $TargetPid -eq 0) {
    $diagDir = Join-Path (Get-Location) "diag_logs"
    if (Test-Path $diagDir) {
        $latest = Get-ChildItem -Path $diagDir -Filter "bench_*_stderr.log" -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($null -ne $latest) {
            $resolvedLog = $latest.FullName
        }
    }
}

if (-not [string]::IsNullOrWhiteSpace($resolvedLog)) {
    if (-not (Test-Path $resolvedLog)) {
        Write-Error "Log file not found: $resolvedLog"
        exit 1
    }
    $report.mode = "log"
    $report.log_path = $resolvedLog
    $lines = Get-Content -Path $resolvedLog -Encoding UTF8

    $topoLine = $lines | Where-Object { $_ -match "MemoryTopology=" } | Select-Object -First 1
    if ($null -ne $topoLine) {
        $report.memory_topology = $topoLine.Trim()
        Write-Host "MemoryTopology: $($report.memory_topology)"
    } else {
        Write-Host "MemoryTopology: (not found in log)"
    }

    $ramLines = @($lines | Where-Object { $_ -match "ramline\s+" })
    if ($ramLines.Count -gt 0) {
        $lastLine = $ramLines[$ramLines.Count - 1].Trim()
        $peakLine = $lastLine
        $maxPeak = -1.0
        foreach ($rl in $ramLines) {
            $p = Parse-RamlineValue -Line $rl -Key "peak_mb"
            if ($p -gt $maxPeak) {
                $maxPeak = $p
                $peakLine = $rl.Trim()
            }
        }
        $report.last_ramline = $lastLine
        $report.peak_ramline = $peakLine

        $summary = @(
            [PSCustomObject]@{ Metric = "total_mb (last)"; Value = (Parse-RamlineValue -Line $lastLine -Key "total_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "peak_mb (max)";   Value = $maxPeak.ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "upload_mb";       Value = (Parse-RamlineValue -Line $lastLine -Key "upload_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "readback_mb";     Value = (Parse-RamlineValue -Line $lastLine -Key "readback_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "card_mb";         Value = (Parse-RamlineValue -Line $lastLine -Key "card_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "gpu_upload_mb";   Value = (Parse-RamlineValue -Line $lastLine -Key "gpu_upload_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "tex_staging_mb";  Value = (Parse-RamlineValue -Line $lastLine -Key "tex_staging_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "desc_heap_mb";    Value = (Parse-RamlineValue -Line $lastLine -Key "desc_heap_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "title_mem_mb";    Value = (Parse-RamlineValue -Line $lastLine -Key "title_mem_mb").ToString("F1", $inv) }
            [PSCustomObject]@{ Metric = "other_mb";        Value = (Parse-RamlineValue -Line $lastLine -Key "other_mb").ToString("F1", $inv) }
        )
        $summary | Format-Table -AutoSize
    } else {
        Write-Host "No ramline entries found in log."
    }
}
else {
    # --- Mode 2: Live process sampling ---
    $report.mode = "live"
    $targetProc = $null
    if ($TargetPid -gt 0) {
        $targetProc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    } else {
        $targetProc = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue | Select-Object -First 1
    }

    if ($null -eq $targetProc) {
        Write-Host "No target process found (Pid=$TargetPid, ProcessName=$ProcessName)."
    }

    $iterations = [Math]::Max(1, [int][Math]::Ceiling($DurationSec / [Math]::Max(1, $IntervalSec)))
    $minFreeMb = [double]::MaxValue
    $samples = New-Object System.Collections.ArrayList

    for ($i = 0; $i -lt $iterations; $i++) {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem
        $freeMb = [Math]::Round(($os.FreePhysicalMemory / 1024.0), 1)
        if ($freeMb -lt $minFreeMb) {
            $minFreeMb = $freeMb
        }

        $wsMb = 0.0
        $privMb = 0.0
        $pagedMb = 0.0
        if ($null -ne $targetProc) {
            $targetProc.Refresh()
            if (-not $targetProc.HasExited) {
                $wsMb = [Math]::Round(($targetProc.WorkingSet64 / 1MB), 1)
                $privMb = [Math]::Round(($targetProc.PrivateMemorySize64 / 1MB), 1)
                $pagedMb = [Math]::Round(($targetProc.PagedMemorySize64 / 1MB), 1)
            }
        }

        $sample = [PSCustomObject]@{
            Sample         = $i + 1
            WorkingSetMB   = $wsMb.ToString("F1", $inv)
            PrivateMemMB   = $privMb.ToString("F1", $inv)
            PagedMemMB     = $pagedMb.ToString("F1", $inv)
            FreeSysRamMB   = $freeMb.ToString("F1", $inv)
        }
        [void]$samples.Add($sample)

        if ($i -lt ($iterations - 1)) {
            Start-Sleep -Seconds $IntervalSec
        }
    }

    $report.live_samples = $samples
    $report.min_free_ram_mb = [Math]::Round($minFreeMb, 1)
    $gateOk = ($minFreeMb -ge 4096.0)
    $report.gate_pass = $gateOk

    $samples | Format-Table -AutoSize
    $gateLabel = if ($gateOk) { "PASS" } else { "FAIL" }
    Write-Host ("Gate MinFreeRamMB >= 4096: {0} (MinFreeRamMB={1})" -f $gateLabel, $minFreeMb.ToString("F1", $inv))
}

if (-not [string]::IsNullOrWhiteSpace($OutJson)) {
    $report | ConvertTo-Json -Depth 6 | Set-Content -Path $OutJson -Encoding UTF8
    Write-Host "Saved JSON report to $OutJson"
}
