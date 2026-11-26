param(
  [string]$GameDir = "F:\Gry\GTA6.Xbox.v1.0.2.1-CYBERLEEK",
  [ValidateSet('pareto', 'safe', 'raytracing')][string]$Preset = "pareto",
  [int]$WideThreads = 8,
  [switch]$DiagBuild,
  [string]$Ambient = "constant:0.45",
  [string]$AmbientAir = "1.5",
  [string]$CacheDir = "",
  [string]$Tag = "agent",
  [int]$LandThreads = 0,
  [switch]$DropDxil,
  [int]$CardBuffersMB = 0,
  [int]$CardWindowsMB = -1,
  [int]$CardTargetsRoomMB = 0,
  [string]$VramEvict = "",

  # Parametry autonomii dla agentow Orca
  [int]$SteadyTargetSec = 20,
  [int]$MaxRunSec = 180,
  [int]$No3DTimeoutSec = 110,
  [int]$StallTimeoutSec = 25,
  [int]$MinFreeRamStartMB = 6144,
  [int]$OomAbortFreeRamMB = 300,
  [string]$BaselineJson = "",
  [switch]$NoScreenshot
)

# Wymuszenie InvariantCulture (kropki dziesietne w CSV/JSON niezaleznie od jezyka Windows)
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
[System.Threading.Thread]::CurrentThread.CurrentUICulture = [System.Globalization.CultureInfo]::InvariantCulture

$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$testData = "$root-data"
$game = Join-Path $GameDir "game_scarlett_master.exe"
$exe  = if ($DiagBuild) {
  "$root\target\diag\victory.exe"
} elseif (Test-Path -LiteralPath "$root\victory-3d-rtx-pareto-residency.exe") {
  "$root\victory-3d-rtx-pareto-residency.exe"
} else {
  "$root\target\release\victory.exe"
}

$buildTag   = if ($DiagBuild) { "diag" } else { "rel" }
$ambSafe    = ($Ambient -replace '[:.]', '_')
$suffix     = "${Preset}_t${WideThreads}_${buildTag}_a${ambSafe}"
$stamp      = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir     = Join-Path $root "diag_logs"
New-Item -ItemType Directory -Path $outDir -Force | Out-Null

$log             = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_stderr.log"
$stdoutLog       = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_stdout.log"
$csv             = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}.csv"
$sysCsv          = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_sys.csv"
$report          = Join-Path $outDir "diag_${Tag}_${suffix}_${stamp}_report.txt"
$summaryJson     = Join-Path $outDir "diag_${Tag}_${suffix}_${stamp}_summary.json"
$screenshotPng   = Join-Path $outDir "diag_${Tag}_${suffix}_${stamp}_frame.png"
$latestReport    = Join-Path $root "diag_latest_report.txt"
$latestJson      = Join-Path $root "diag_latest_summary.json"
$latestFramePng  = Join-Path $root "diag_latest_frame.png"

function Write-Utf8NoBom([string]$path, [string]$content) {
  [System.IO.File]::WriteAllText($path, $content, [System.Text.UTF8Encoding]::new($false))
}

function Write-PreflightBlock([string]$reason) {
  $blocked = [ordered]@{
    status      = "preflight_blocked"
    reason      = $reason
    timestamp   = (Get-Date).ToString("o")
    exit_code   = 10
    preset      = $Preset
    build       = $buildTag
    tag         = $Tag
  } | ConvertTo-Json -Depth 4
  Write-Utf8NoBom $summaryJson $blocked
  Write-Utf8NoBom $latestJson $blocked
  Write-Error "PREFLIGHT BLOCKED: $reason"
  exit 10
}

if (-not (Test-Path -LiteralPath $game)) { Write-PreflightBlock "Nie znaleziono gry: $game" }
if (-not (Test-Path -LiteralPath $exe))  { Write-PreflightBlock "Nie znaleziono binarki: $exe" }

# 0. Pre-flight: pojedyncza instancja + minimalny wolny RAM
$running = Get-Process -Name "victory", "game_scarlett_master", "victory-3d-rtx-pareto-residency" -ErrorAction SilentlyContinue
if ($running) {
  $names = ($running | Select-Object -ExpandProperty ProcessName -Unique) -join ", "
  Write-PreflightBlock "Inna instancja juz dziala: $names"
}

if ($MinFreeRamStartMB -gt 0) {
  $osStart = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
  if ($osStart) {
    $freeStartMB = [math]::Round($osStart.FreePhysicalMemory / 1024, 0)
    if ($freeStartMB -lt $MinFreeRamStartMB) {
      Write-PreflightBlock "Za malo wolnego RAM przed startem: ${freeStartMB} MB < ${MinFreeRamStartMB} MB"
    }
  }
}

# 1. Czyszczenie starych zmiennych VICTORY_*
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Remove-Item

# 2. Flagi cool_fox
$env:RUST_BACKTRACE              = "1"
$env:VICTORY_LOG                 = "info"
$env:VICTORY_WIDE_THREADS        = "$WideThreads"
$env:VICTORY_GAME_DIR            = $GameDir
$env:VICTORY_CACHE_DIR           = if ($CacheDir) { $CacheDir } else { Join-Path $testData "cache-pareto" }
$env:VICTORY_DATA_DIR            = Join-Path $testData "saves"
$env:VICTORY_AMBIENT             = "$Ambient"
if ($AmbientAir -and $AmbientAir -ne "0") { $env:VICTORY_AMBIENT_AIR = "$AmbientAir" }
$env:VICTORY_TEXTURE_NO_WAIT     = "1"
$env:VICTORY_RELAY               = "2"
$env:VICTORY_WIDE_BACK           = "1"
$env:VICTORY_CARD_REHASH_RUNS    = "1"
$env:VICTORY_JOIN_COPIES         = "1"
$env:VICTORY_INDIRECT_WINDOW     = "1"
$env:VICTORY_RELAY_COPY          = "1"
$env:VICTORY_CARD_STEPS          = "2"
$env:VICTORY_INDIRECT_BATCH      = "2"
$env:VICTORY_MAP_THREADS         = "1"
$env:VICTORY_CARD_AWAKE          = "1"
$env:VICTORY_SHOW_AFTER          = "1"
$env:VICTORY_LEVELS_ON_DEMAND    = "1"
$env:VICTORY_CARD_BUFFERS_MIN_KB = "64"
$env:VICTORY_D3D12_DRED          = "light"

if ($Preset -eq 'safe') {
  $env:VICTORY_UNDER_WIDE = "0"
  $env:VICTORY_LAND_ECHO  = "0"
} else {
  $env:VICTORY_THIN         = "1"
  $env:VICTORY_JOIN_PARTS   = "8"
  $env:VICTORY_UPLOAD_AHEAD = "1"
}
if ($Preset -eq 'raytracing') {
  $env:VICTORY_BVH_BUILDER = "1"
}
if ($LandThreads -gt 0) { $env:VICTORY_LAND_THREADS = "$LandThreads" }
if ($DropDxil) { $env:VICTORY_DROP_DXIL = "1" }
if ($CardBuffersMB -gt 0) { $env:VICTORY_CARD_BUFFERS_MB = "$CardBuffersMB" }
if ($CardWindowsMB -ge 0) { $env:VICTORY_CARD_WINDOWS_MB = "$CardWindowsMB" }
if ($CardTargetsRoomMB -gt 0) { $env:VICTORY_CARD_ROOM_FOR_TARGETS_MB = "$CardTargetsRoomMB" }
if ($VramEvict) { $env:VICTORY_VRAM_EVICT = "$VramEvict" }

$fsr = Join-Path $GameDir "amd_fidelityfx_upscaler_dx12.dll"
if (Test-Path -LiteralPath $fsr) {
  $env:VICTORY_FSR_DLL = $fsr
  Write-Host "Tryb Series S | FSR DLL: $fsr" -ForegroundColor Green
} else {
  Write-Host "UWAGA: Brak amd_fidelityfx_upscaler_dx12.dll" -ForegroundColor Yellow
}

Write-Host "Agent Runner: cool_fox | Preset=$Preset | Build=$buildTag | SteadyTarget=${SteadyTargetSec}s | MaxRun=${MaxRunSec}s" -ForegroundColor Cyan

# Helper do zrzutu ekranu okna gry
function Capture-WindowPng([System.Diagnostics.Process]$targetProc, [string]$destPath, [string]$latestPath) {
  try {
    $targetProc.Refresh()
    $hwnd = $targetProc.MainWindowHandle
    if ($hwnd -eq [IntPtr]::Zero) { return $false }

    Add-Type -AssemblyName System.Drawing -ErrorAction SilentlyContinue
    if (-not ([System.Management.Automation.PSTypeName]'Win32RectHelper').Type) {
      Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public struct Win32Rect { public int Left; public int Top; public int Right; public int Bottom; }
public static class Win32RectHelper {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out Win32Rect rect);
}
"@ -ErrorAction SilentlyContinue
    }

    $rect = New-Object Win32Rect
    if (-not [Win32RectHelper]::GetWindowRect($hwnd, [ref]$rect)) { return $false }
    $w = $rect.Right - $rect.Left
    $h = $rect.Bottom - $rect.Top
    if ($w -lt 100 -or $h -lt 100) { return $false }

    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $gfx = [System.Drawing.Graphics]::FromImage($bmp)
    $gfx.CopyFromScreen($rect.Left, $rect.Top, 0, 0, $bmp.Size)
    $bmp.Save($destPath, [System.Drawing.Imaging.ImageFormat]::Png)
    Copy-Item -LiteralPath $destPath -Destination $latestPath -Force
    $gfx.Dispose()
    $bmp.Dispose()
    return $true
  } catch {
    return $false
  }
}

function Stop-GameGracefully([System.Diagnostics.Process]$targetProc) {
  try {
    if ($targetProc.HasExited) { return }
    [void]$targetProc.CloseMainWindow()
    if (-not $targetProc.WaitForExit(4000)) {
      Stop-Process -Id $targetProc.Id -Force -ErrorAction SilentlyContinue
      $null = $targetProc.WaitForExit(3000)
    }
  } catch {}
}

function Strip-Ansi([string]$text) {
  if ($null -eq $text) { return "" }
  return ($text -replace '\x1b\[[0-9;]*[A-Za-z]', '')
}

# 3. Uruchomienie procesu z live-tailingiem stderr i watchdogiem
$runStart = Get-Date
$args = @('run', "`"$game`"", '--console', 'series-s', '--execute')
$proc = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory $root `
  -RedirectStandardError $log -RedirectStandardOutput $stdoutLog -PassThru

$sysSamples      = New-Object System.Collections.Generic.List[object]
$hasNvSmi        = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$liveFrameRx     = [regex]'([0-9.]+)\s+fps,\s+[0-9.]+\s+ms/frame.*?\),\s+([0-9.]+)\s+draws/frame'
$logOffset       = [long]0
$entered3D       = $false
$entered3DTime   = $null
$entered3DSec    = $null
$lastLogGrowTime = $runStart
$lowRamStreak    = 0
$abortReason     = ""
$capturedPng     = $false

while (-not $proc.HasExited) {
  Start-Sleep -Seconds 2
  if ($proc.HasExited) { break }

  $now = Get-Date
  $elapsedSec = ($now - $runStart).TotalSeconds

  # Probkowanie RAM / VRAM / GPU
  $wsMB = 0; $privMB = 0; $freeRamMB = -1; $gpuPct = -1; $vramMB = -1
  try {
    $proc.Refresh()
    $wsMB   = [math]::Round($proc.WorkingSet64 / 1MB, 0)
    $privMB = [math]::Round($proc.PrivateMemorySize64 / 1MB, 0)
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($os) { $freeRamMB = [math]::Round($os.FreePhysicalMemory / 1024, 0) }
    if ($hasNvSmi) {
      $nv = & nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
      if ($nv -and $nv -match '(\d+)\s*,\s*(\d+)') {
        $gpuPct = [int]$matches[1]
        $vramMB = [int]$matches[2]
      }
    }
    $sysSamples.Add([PSCustomObject]@{
      Time        = $now.ToString('HH:mm:ss')
      ProcWS_MB   = $wsMB
      ProcPriv_MB = $privMB
      FreeRAM_MB  = $freeRamMB
      VRAM_MB     = $vramMB
      GPU_pct     = $gpuPct
    })
  } catch {}

  # OOM guard
  if ($OomAbortFreeRamMB -gt 0 -and $freeRamMB -ge 0 -and $freeRamMB -lt $OomAbortFreeRamMB) {
    $lowRamStreak++
    if ($lowRamStreak -ge 2) {
      $abortReason = "oom_abort"
      Write-Warning "OOM GUARD: FreeRAM=${freeRamMB} MB < ${OomAbortFreeRamMB} MB. Zamykam proces."
      Stop-GameGracefully $proc
      break
    }
  } else {
    $lowRamStreak = 0
  }

  # Live-tailing stderr w poszukiwaniu wejscia do 3D (draws >= 500)
  if (Test-Path -LiteralPath $log) {
    try {
      $fs = [System.IO.File]::Open($log, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
      if ($fs.Length -gt $logOffset) {
        $lastLogGrowTime = $now
        $fs.Seek($logOffset, [System.IO.SeekOrigin]::Begin) | Out-Null
        $sr = New-Object System.IO.StreamReader($fs)
        $chunk = $sr.ReadToEnd()
        $logOffset = $fs.Position
        $sr.Dispose()

        if (-not $entered3D -and $chunk) {
          foreach ($line in ($chunk -split "`r?`n")) {
            if ($line.IndexOf('draws/frame') -lt 0) { continue }
            $clean = Strip-Ansi $line
            $m = $liveFrameRx.Match($clean)
            if ($m.Success -and ([double]$m.Groups[2].Value -ge 500)) {
              $entered3D = $true
              $entered3DTime = $now
              $entered3DSec = [math]::Round($elapsedSec, 1)
              Write-Host "Wykryto wejscie do 3D po ${entered3DSec}s (draws=$($m.Groups[2].Value)). Zbieram ${SteadyTargetSec}s..." -ForegroundColor Green
              break
            }
          }
        }
      }
      $fs.Dispose()
    } catch {}
  }

  # Warunek zakonczenia po zebraniu SteadyTargetSec w 3D
  if ($entered3D -and $SteadyTargetSec -gt 0) {
    $in3DSec = ($now - $entered3DTime).TotalSeconds
    if ($in3DSec -ge $SteadyTargetSec) {
      if (-not $NoScreenshot) {
        $capturedPng = Capture-WindowPng $proc $screenshotPng $latestFramePng
      }
      Write-Host "Zebrano ${SteadyTargetSec}s stabilnego 3D. Zamykam gre..." -ForegroundColor Cyan
      Stop-GameGracefully $proc
      break
    }
  }

  # Watchdog: brak wejscia do 3D
  if (-not $entered3D -and $No3DTimeoutSec -gt 0 -and $elapsedSec -ge $No3DTimeoutSec) {
    $abortReason = "timeout_no_3d"
    Write-Warning "TIMEOUT: Gra nie weszla do 3D w ${No3DTimeoutSec}s. Zamykam proces."
    Stop-GameGracefully $proc
    break
  }

  # Watchdog: zawieszenie logow w trakcie 3D
  if ($entered3D -and $StallTimeoutSec -gt 0 -and (($now - $lastLogGrowTime).TotalSeconds -ge $StallTimeoutSec)) {
    $abortReason = "stall"
    Write-Warning "STALL: Brak nowych wpisow stderr przez ${StallTimeoutSec}s. Zamykam proces."
    Stop-GameGracefully $proc
    break
  }

  # Twardy timeout calego uruchomienia
  if ($MaxRunSec -gt 0 -and $elapsedSec -ge $MaxRunSec) {
    if ($entered3D -and $SteadyTargetSec -eq 0) {
      if (-not $NoScreenshot) { $capturedPng = Capture-WindowPng $proc $screenshotPng $latestFramePng }
    } else {
      $abortReason = "timeout_max_run"
    }
    Write-Warning "MAX RUN TIMEOUT (${MaxRunSec}s). Zamykam proces."
    Stop-GameGracefully $proc
    break
  }
}

$null = $proc.WaitForExit(3000)
$exitCode = if ($proc.HasExited) { $proc.ExitCode } else { -1 }
$runEnd   = Get-Date
$duration = [math]::Round(($runEnd - $runStart).TotalSeconds, 1)
$exitHex  = '0x{0:X8}' -f ($exitCode -band 0xFFFFFFFF)

if ($sysSamples.Count -gt 0) {
  $sysSamples | Export-Csv -LiteralPath $sysCsv -NoTypeInformation -Encoding UTF8
}

# 4. Raport tekstowy i parsowanie pelnego stderr
$sb = New-Object System.Text.StringBuilder
function Add-Line([string]$line = "") { [void]$sb.AppendLine($line) }

Add-Line "======================================================================"
Add-Line "COOL_FOX AGENT DIAGNOSTIC REPORT"
Add-Line "======================================================================"
Add-Line "Start:       $($runStart.ToString('yyyy-MM-dd HH:mm:ss'))"
Add-Line "End:         $($runEnd.ToString('yyyy-MM-dd HH:mm:ss')) (${duration}s)"
Add-Line "Binary:      $exe"
Add-Line "Preset:      $Preset | Build=$buildTag | Ambient=$Ambient | Air=$AmbientAir"
Add-Line "ExitCode:    $exitCode ($exitHex)"
Add-Line "AbortReason: $(if ($abortReason) { $abortReason } else { 'none' })"
Add-Line "Entered3D:   $(if ($entered3D) { "${entered3DSec}s" } else { 'no' })"
Add-Line "Screenshot:  $(if ($capturedPng) { $screenshotPng } else { 'none' })"

$maxWS = $null; $maxPriv = $null; $minFree = $null; $maxVram = $null; $avgGpu = $null; $maxGpu = $null
$vramGate = $null; $ramGate = $null
if ($sysSamples.Count -gt 0) {
  $maxWS   = ($sysSamples | Measure-Object ProcWS_MB -Maximum).Maximum
  $maxPriv = ($sysSamples | Measure-Object ProcPriv_MB -Maximum).Maximum
  $minFree = ($sysSamples | Where-Object { $_.FreeRAM_MB -ge 0 } | Measure-Object FreeRAM_MB -Minimum).Minimum
  $maxVram = ($sysSamples | Where-Object { $_.VRAM_MB -ge 0 } | Measure-Object VRAM_MB -Maximum).Maximum
  $avgGpu  = [math]::Round(($sysSamples | Where-Object { $_.GPU_pct -ge 0 } | Measure-Object GPU_pct -Average).Average, 1)
  $maxGpu  = ($sysSamples | Where-Object { $_.GPU_pct -ge 0 } | Measure-Object GPU_pct -Maximum).Maximum
  $vramGate = if ($null -eq $maxVram) { $null } else { $maxVram -le 12500 }
  $ramGate  = if ($null -eq $minFree) { $null } else { $minFree -ge 4096 }

  Add-Line ""
  Add-Line "--- SYSTEM TELEMETRY ---"
  Add-Line "Peak Proc WS RAM   : $maxWS MB"
  Add-Line "Peak Proc Priv RAM : $maxPriv MB"
  Add-Line "Min PC Free RAM    : $minFree MB"
  Add-Line "Peak GPU VRAM      : $maxVram MB"
  Add-Line "Avg / Peak GPU %   : $avgGpu% / $maxGpu%"
}

$summaryObj = $null
$steadyCount = 0
$errCount = 0
$firstErr = $null
$hasTdr = $false

if (Test-Path -LiteralPath $log) {
  $frameRows = New-Object System.Collections.Generic.List[object]
  $lastCardWaitMs = 0.0; $lastCardWaits = 0.0; $lastCardSentMB = 0.0
  $frameRx = [regex]'([0-9.]+)\s+fps,\s+([0-9.]+)\s+ms/frame\s+\(([0-9.]+)\s+preparing:\s+copies\s+([0-9.]+)\s+ms\s+([0-9.]+)\s+MB,\s+textures\s+([0-9.]+)\s+ms\s+([0-9.]+)\s+MB;\s+([0-9.]+)\s+on the GPU;\s+([0-9.]+)\s+copying back\s+([0-9.]+)\s+MB\),\s+([0-9.]+)\s+draws/frame,\s+dropped\s+([0-9.]+)\s+without a host pipeline\s+\(([0-9.]+)\s+being made\)\s+and\s+([0-9.]+)\s+indirect;\s+heap buffers\s+([0-9.]+)\s+passes\s+([0-9.]+)\s+ms'
  $cardRx  = [regex]'per frame:\s+([0-9.]+)\s+MB sent up.*with\s+([0-9.]+)\s+more waits for the card\s+\(([0-9.]+)\s+ms\)'

  Get-Content -LiteralPath $log -ReadCount 2000 | ForEach-Object {
    foreach ($rawLine in $_) {
      if ($rawLine.IndexOf('ms/frame') -lt 0 -and $rawLine.IndexOf('more waits for the card') -lt 0) { continue }
      $clean = Strip-Ansi $rawLine
      $cm = $cardRx.Match($clean)
      if ($cm.Success) {
        $lastCardSentMB = [double]$cm.Groups[1].Value
        $lastCardWaits  = [double]$cm.Groups[2].Value
        $lastCardWaitMs = [double]$cm.Groups[3].Value
        continue
      }
      $fm = $frameRx.Match($clean)
      if ($fm.Success) {
        $frameRows.Add([PSCustomObject]@{
          idx          = $frameRows.Count + 1
          fps          = [double]$fm.Groups[1].Value
          ms_per_frame = [double]$fm.Groups[2].Value
          cpu_prep_ms  = [double]$fm.Groups[3].Value
          copies_ms    = [double]$fm.Groups[4].Value
          copies_mb    = [double]$fm.Groups[5].Value
          textures_ms  = [double]$fm.Groups[6].Value
          textures_mb  = [double]$fm.Groups[7].Value
          gpu_ms       = [double]$fm.Groups[8].Value
          copyback_ms  = [double]$fm.Groups[9].Value
          copyback_mb  = [double]$fm.Groups[10].Value
          draws        = [double]$fm.Groups[11].Value
          dropped      = [double]$fm.Groups[12].Value
          making       = [double]$fm.Groups[13].Value
          indirect     = [double]$fm.Groups[14].Value
          heap_passes  = [double]$fm.Groups[15].Value
          heap_ms      = [double]$fm.Groups[16].Value
          card_sent_mb = $lastCardSentMB
          card_waits   = $lastCardWaits
          card_wait_ms = $lastCardWaitMs
        })
      }
    }
  }

  if ($frameRows.Count -gt 0) {
    $frameRows | Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8
    $rows3d = @($frameRows | Where-Object { $_.draws -ge 500 })
    $steady = if ($rows3d.Count -gt 3) { @($rows3d | Select-Object -Skip 3 | Select-Object -Last 15) } else { $rows3d }
    $steadyCount = $steady.Count

    if ($steadyCount -gt 0) {
      $avg = { param($col) [math]::Round(($steady | Measure-Object -Property $col -Average).Average, 2) }
      $sortedFps = @($steady | ForEach-Object { $_.fps } | Sort-Object)
      $summaryObj = [ordered]@{
        rows         = $steadyCount
        med_fps      = [math]::Round($sortedFps[[math]::Floor($sortedFps.Count / 2)], 2)
        avg_fps      = & $avg 'fps'
        min_fps      = [math]::Round($sortedFps[0], 2)
        max_fps      = [math]::Round($sortedFps[-1], 2)
        frame_ms     = & $avg 'ms_per_frame'
        cpu_prep_ms  = & $avg 'cpu_prep_ms'
        copies_ms    = & $avg 'copies_ms'
        copies_mb    = & $avg 'copies_mb'
        heap_ms      = & $avg 'heap_ms'
        textures_ms  = & $avg 'textures_ms'
        copyback_ms  = & $avg 'copyback_ms'
        card_wait_ms = & $avg 'card_wait_ms'
        card_sent_mb = & $avg 'card_sent_mb'
        gpu_ms       = & $avg 'gpu_ms'
        draws        = & $avg 'draws'
        dropped      = & $avg 'dropped'
      }

      Add-Line ""
      Add-Line "--- STEADY 3D METRICS (AVG, rows=$steadyCount) ---"
      foreach ($k in $summaryObj.Keys) {
        Add-Line ("{0,-18}: {1}" -f $k, $summaryObj[$k])
      }
    }
  }

  $errMatches = @(Select-String -LiteralPath $log -Pattern 'ERROR|panic|device removed|0x887A|host GPU failure|stack backtrace|access violation|fatal|unhandled exception' -CaseSensitive:$false -ErrorAction SilentlyContinue)
  $errCount = $errMatches.Count
  if ($errCount -gt 0) {
    $firstErr = Strip-Ansi $errMatches[0].Line
    $hasTdr = [bool]($errMatches | Where-Object { $_.Line -match '0x887A|device removed' })
    Add-Line ""
    Add-Line "--- MATCHED ERRORS (count=$errCount, last 20) ---"
    $errMatches | Select-Object -Last 20 | ForEach-Object { Add-Line ("L{0}: {1}" -f $_.LineNumber, (Strip-Ansi $_.Line)) }
  }
}

# 5. Okreslenie finalnego statusu i delty wzgledem baseline
$status = if ($abortReason) {
  $abortReason
} elseif ($hasTdr) {
  "tdr"
} elseif ($exitCode -ne 0 -and $exitCode -ne 1 -and -not $entered3D) {
  "crash"
} elseif ($errCount -gt 0 -and $steadyCount -eq 0) {
  "crash"
} elseif ($steadyCount -eq 0) {
  "no_3d"
} else {
  "ok"
}

$delta = $null
if ($BaselineJson -and (Test-Path -LiteralPath $BaselineJson) -and $summaryObj) {
  try {
    $base = Get-Content -LiteralPath $BaselineJson -Raw | ConvertFrom-Json
    if ($base.steady_3d) {
      $delta = [ordered]@{
        baseline_file = $BaselineJson
        med_fps_diff  = [math]::Round($summaryObj.med_fps - [double]$base.steady_3d.med_fps, 2)
        avg_fps_diff  = [math]::Round($summaryObj.avg_fps - [double]$base.steady_3d.avg_fps, 2)
        frame_ms_diff = [math]::Round($summaryObj.frame_ms - [double]$base.steady_3d.frame_ms, 2)
        vram_diff_mb  = if ($null -ne $maxVram -and $null -ne $base.system.peak_vram_mb) { [int]$maxVram - [int]$base.system.peak_vram_mb } else { $null }
      }
    }
  } catch {}
}

$jsonObj = [ordered]@{
  status       = $status
  timestamp    = $runEnd.ToString("o")
  duration_s   = $duration
  entered_3d_s = $entered3DSec
  exit_code    = $exitCode
  exit_hex     = $exitHex
  preset       = $Preset
  build        = $buildTag
  tag          = $Tag
  ambient      = $Ambient
  wide_threads = $WideThreads
  steady_3d    = $summaryObj
  system       = [ordered]@{
    samples         = $sysSamples.Count
    peak_ws_mb      = $maxWS
    peak_priv_mb    = $maxPriv
    min_free_ram_mb = $minFree
    peak_vram_mb    = $maxVram
    avg_gpu_pct     = $avgGpu
    max_gpu_pct     = $maxGpu
  }
  gates        = [ordered]@{
    vram_pass = $vramGate
    ram_pass  = $ramGate
  }
  delta        = $delta
  errors_count = $errCount
  first_error  = $firstErr
  artifacts    = [ordered]@{
    report_txt     = $report
    summary_json   = $summaryJson
    frame_csv      = $csv
    sys_csv        = $sysCsv
    stderr_log     = $log
    screenshot_png = if ($capturedPng) { $screenshotPng } else { $null }
  }
}

$jsonText = $jsonObj | ConvertTo-Json -Depth 6
Write-Utf8NoBom $summaryJson $jsonText
Write-Utf8NoBom $latestJson $jsonText

$reportText = $sb.ToString()
Write-Utf8NoBom $report $reportText
Write-Utf8NoBom $latestReport $reportText

Write-Host "`n=== AGENT RUN FINISHED: status=$status | duration=${duration}s ===" -ForegroundColor $(if ($status -eq 'ok') { 'Green' } else { 'Yellow' })
if ($summaryObj) {
  Write-Host ("FPS: med={0} avg={1} min={2} | Frame={3}ms | VRAM={4}MB | FreeRAM_min={5}MB" -f `
    $summaryObj.med_fps, $summaryObj.avg_fps, $summaryObj.min_fps, $summaryObj.frame_ms, $maxVram, $minFree) -ForegroundColor White
}
Write-Host "JSON: $latestJson" -ForegroundColor Gray

if ($status -eq "ok") { exit 0 }
elseif ($status -eq "oom_abort") { exit 11 }
else { exit 1 }
