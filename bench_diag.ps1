param(
  [string]$GameDir = "F:\Gry\GTA6.Xbox.v1.0.2.1-CYBERLEEK",
  [ValidateSet('pareto', 'safe', 'raytracing')][string]$Preset = "pareto",
  [int]$WideThreads = 8,
  [switch]$DiagBuild,
  [string]$Ambient = "constant:0.45",
  [string]$AmbientAir = "1.5",
  [string]$CacheDir = "",
  [string]$Tag = "cf",
  [int]$LandThreads = 0,
  [switch]$DropDxil,
  [int]$CardBuffersMB = 0,
  [int]$CardWindowsMB = -1,
  [int]$CardTargetsRoomMB = 0,
  [string]$VramEvict = "",
  [int]$UploadGap = -1,
  [int]$HeapRescanMod = 0,
  [int]$SendOwnMb = 0,
  [int]$CardMinKb = 0,
  [string]$DescCache = "",
  [string]$OptiScaler = "",
  [ValidateSet('dlss', 'xess', 'fsr31')][string]$Upscaler = "dlss",
  [switch]$FrameGen,
  [switch]$NoFsrRedirect,
  [string]$AmbientFile = "",
  [switch]$RamAudit,
  [switch]$RayTracing,
  [switch]$DxrHw,
  [int]$DxrVramMB = 0,
  [int]$DxrMaxProceed = 0,
  [switch]$RebarRing,
  [int]$RebarRingMB = 0,
  [int]$ListPoolMB = 0,
  [int]$SharedVramCapMB = 0,
  [string]$AsyncResident = "",
  [int]$RipeBlocks = -1,
  [switch]$Integrated,
  [switch]$IntegratedV2,
  [ValidateSet('0','1')][string]$LevelsOnDemand,
  [ValidateSet('0','1','turns')][string]$CardAwake,
  [ValidateSet('off','verify','on')][string]$TableMemo,
  [ValidateSet('off','on')][string]$PartialDelta,
  [ValidateSet('off','on')][string]$ExactTextureAlias,
  [switch]$ProbeRays,
  [switch]$NanGuard,
  [switch]$TargetVariants,
  [ValidateRange(-1,2500)][int]$StagingRestMs = -1,
  [ValidateRange(-1,10000)][int]$BakeTexturesMs = -1,
  [switch]$FrameCapture,
  [switch]$PortGuard,
  [switch]$PortJournal,
  [switch]$PortDescriptors,
  [switch]$PortCbv,
  [switch]$PortConstants,
  [string]$AmbientSettle = '',
  [string]$FrameIntervalMs = '',
  [switch]$KbmGta,
  [switch]$PrepareOnly,
  [switch]$WarmShadersOnly
)

$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$testData = "$root-data"
if ($IntegratedV2) {
  $Integrated = $true
  if (!$CacheDir) { $CacheDir = Join-Path $testData 'cache-v2' }
  if (!$TableMemo) { $TableMemo = 'on' }
  if ($StagingRestMs -lt 0) { $StagingRestMs = 1000 }
  if ($LandThreads -eq 0) { $LandThreads = 6 }
  $DropDxil = $true
  $ProbeRays = $true
  $NanGuard = $true
  $TargetVariants = $true
}
$game = Join-Path $GameDir "game_scarlett_master.exe"
$exe  = if ($DiagBuild) {
  "$root\target\diag\victory.exe"
} elseif (Test-Path -LiteralPath "$root\victory-3d-rtx-pareto-residency.exe") {
  "$root\victory-3d-rtx-pareto-residency.exe"
} else {
  "$root\target\release\victory.exe"
}

if (-not (Test-Path -LiteralPath $game)) { Write-Error "Nie znaleziono gry: $game"; exit 1 }
if (-not (Test-Path -LiteralPath $exe))  { Write-Error "Nie znaleziono binarki: $exe"; exit 1 }

$buildTag   = if ($DiagBuild) { "diag" } else { "rel" }
$ambSafe    = ($Ambient -replace '[:.]', '_')
$suffix     = "${Preset}_t${WideThreads}_${buildTag}_a${ambSafe}"
$stamp      = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir     = Join-Path $root "diag_logs"
New-Item -ItemType Directory -Path $outDir -Force | Out-Null

$log        = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_stderr.log"
$stdoutLog  = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_stdout.log"
$csv        = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}.csv"
$sysCsv     = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_sys.csv"
$presentCsv = Join-Path $outDir "bench_${Tag}_${suffix}_${stamp}_presents.csv"
$report     = Join-Path $outDir "diag_${Tag}_${suffix}_${stamp}_report.txt"
$latestLink = Join-Path $root "diag_latest_report.txt"

# 1. Czyszczenie starych zmiennych VICTORY_*
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Remove-Item

# 2. Flagi cool_fox (na bazie Play-VIctory.cmd pareto-residency + diagnostyka)
$env:RUST_BACKTRACE             = "1"
$env:VICTORY_LOG                = "info"
$env:VICTORY_WIDE_THREADS       = "$WideThreads"
$env:VICTORY_GAME_DIR           = $GameDir
$env:VICTORY_CACHE_DIR          = if ($CacheDir) { $CacheDir } else { Join-Path $testData "cache-pareto" }
$env:VICTORY_DATA_DIR           = Join-Path $testData "saves"
$env:VICTORY_AMBIENT            = "$Ambient"
if ($AmbientAir -and $AmbientAir -ne "0") { $env:VICTORY_AMBIENT_AIR = "$AmbientAir" }
$env:VICTORY_TEXTURE_NO_WAIT    = "1"
$env:VICTORY_RELAY              = "2"
$env:VICTORY_WIDE_BACK          = "1"
$env:VICTORY_CARD_REHASH_RUNS   = "1"
$env:VICTORY_JOIN_COPIES        = "1"
$env:VICTORY_INDIRECT_WINDOW    = "1"
$env:VICTORY_RELAY_COPY         = "1"
$env:VICTORY_CARD_STEPS         = "2"
$env:VICTORY_INDIRECT_BATCH     = "2"
$env:VICTORY_MAP_THREADS        = "1"
$env:VICTORY_CARD_AWAKE         = if ($CardAwake) { $CardAwake } elseif ($Integrated) { "0" } else { "1" }
$env:VICTORY_SHOW_AFTER         = "1"
$env:VICTORY_LEVELS_ON_DEMAND   = if ($LevelsOnDemand) { $LevelsOnDemand } elseif ($Integrated) { "0" } else { "1" }
$env:VICTORY_CARD_BUFFERS_MIN_KB = "64"
$env:VICTORY_D3D12_DRED         = "light"
if ($FrameCapture) { $env:VICTORY_PRESENT_TIMES = $presentCsv }
if ($PortGuard) { $env:VICTORY_PORT_GUARD = '1' }
if ($PortJournal) { $env:VICTORY_PORT_JOURNAL = '1' }
if ($PortDescriptors) { $env:VICTORY_PORT_DESCRIPTORS = '1' }
if ($PortCbv) {
  $env:VICTORY_PORT_CBV = '1'
  if (!$PortConstants) { $env:VICTORY_PORT_CBV_PLACE = '0' }
}
if ($PortConstants) { $env:VICTORY_PORT_CONSTANTS = '1' }
if ($AmbientSettle) { $env:VICTORY_AMBIENT_SETTLE = $AmbientSettle }
if ($FrameIntervalMs) { $env:VICTORY_FRAME_INTERVAL_MS = $FrameIntervalMs }
if ($KbmGta) { $env:VICTORY_KBM_GTA = '1' }

# Explicit component switches allow one-at-a-time follow-up runs.
if (!$TableMemo -and $Integrated) { $TableMemo = 'verify' }
$env:VICTORY_TABLE_MEMO = switch ($TableMemo) {
  'on'     { '1' }
  'verify' { 'verify' }
  default  { '0' }
}
$env:VICTORY_PARTIAL_DELTA = if ($PartialDelta -eq 'on' -or (!$PartialDelta -and $Integrated)) { '1' } else { '0' }
$env:VICTORY_LIST_ALIAS_EXACT = if ($ExactTextureAlias -eq 'on' -or (!$ExactTextureAlias -and $Integrated)) { '1' } else { '0' }
if ($ProbeRays) { $env:VICTORY_PROBE_RAYS = '1' }
if ($NanGuard) { $env:VICTORY_NAN_GUARD = '1' }
if ($TargetVariants) { $env:VICTORY_TARGET_VARIANTS = '1' }
if ($StagingRestMs -ge 0) { $env:VICTORY_STAGING_REST_MS = "$StagingRestMs" }
if ($BakeTexturesMs -ge 0) { $env:VICTORY_BAKE_TEXTURES_MS = "$BakeTexturesMs" }

if ($Preset -eq 'safe') {
  $env:VICTORY_UNDER_WIDE = "0"
  $env:VICTORY_LAND_ECHO  = "0"
} else {
  $env:VICTORY_THIN         = "1"
  $env:VICTORY_JOIN_PARTS   = "8"
  $env:VICTORY_UPLOAD_AHEAD = "1"
}
if ($Preset -eq 'raytracing' -or $RayTracing) {
  $env:VICTORY_BVH_BUILDER = "1"
}
if ($LandThreads -gt 0) { $env:VICTORY_LAND_THREADS = "$LandThreads" }
if ($DropDxil) { $env:VICTORY_DROP_DXIL = "1" }
if ($UploadGap -ge 0) { $env:VICTORY_UPLOAD_GAP = "$UploadGap" }
if ($HeapRescanMod -gt 0) { $env:VICTORY_HEAP_RESCAN_MOD = "$HeapRescanMod" }
if ($SendOwnMb -gt 0) { $env:VICTORY_SEND_OWN_MB = "$SendOwnMb" }
if ($CardMinKb -gt 0) { $env:VICTORY_CARD_BUFFERS_MIN_KB = "$CardMinKb" }
if ($DescCache) { $env:VICTORY_DESC_CACHE = "$DescCache" }
if ($CardBuffersMB -gt 0) { $env:VICTORY_CARD_BUFFERS_MB = "$CardBuffersMB" }
if ($CardWindowsMB -ge 0) { $env:VICTORY_CARD_WINDOWS_MB = "$CardWindowsMB" }
if ($CardTargetsRoomMB -gt 0) { $env:VICTORY_CARD_ROOM_FOR_TARGETS_MB = "$CardTargetsRoomMB" }
if ($VramEvict) { $env:VICTORY_VRAM_EVICT = "$VramEvict" }
if ($AmbientFile) { $env:VICTORY_AMBIENT_FILE = "$AmbientFile" }
if ($RamAudit) { $env:VICTORY_RAM_AUDIT = "1" }
if ($RebarRing) { $env:VICTORY_REBAR_RING = "1" } else { $env:VICTORY_REBAR_RING = "0" }
if ($RebarRingMB -gt 0) { $env:VICTORY_REBAR_RING_MB = "$RebarRingMB" }
if ($ListPoolMB -gt 0) { $env:VICTORY_LIST_POOL_MB = "$ListPoolMB" }
if ($SharedVramCapMB -gt 0) { $env:VICTORY_SHARED_VRAM_CAP_MB = "$SharedVramCapMB" }
if ($AsyncResident) { $env:VICTORY_ASYNC_RESIDENT = "$AsyncResident" }
if ($RipeBlocks -ge 0) { $env:VICTORY_RIPE_BLOCKS = "$RipeBlocks" }
if ($DxrHw) { $env:VICTORY_DXR_HW = "1" }
if ($DxrVramMB -gt 0) { $env:VICTORY_DXR_VRAM_MB = "$DxrVramMB" }
if ($DxrMaxProceed -gt 0) { $env:VICTORY_DXR_MAX_PROCEED = "$DxrMaxProceed" }

function Set-IniValue([string]$Text, [string]$Section, [string]$Key, [string]$Value) {
  $lines = $Text -split "`r?`n"
  $in = $false; $done = $false
  for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^\[(.+)\]\s*$') { $in = ($Matches[1] -eq $Section); continue }
    if ($in -and -not $done -and $lines[$i] -match ('^' + [regex]::Escape($Key) + '\s*=')) { $lines[$i] = "$Key=$Value"; $done = $true }
  }
  if (-not $done) { Write-Warning "OptiScaler.ini: no $Key in [$Section]" }
  $lines -join "`r`n"
}

function Initialize-Opti([string]$RunnerExe, [string]$OptiDir, [string]$UpscalerName, [bool]$UseFrameGen) {
  $to = Join-Path (Split-Path $RunnerExe -Parent) 'opti'
  New-Item -ItemType Directory -Force $to | Out-Null
  $stamp = Join-Path $to 'optiscaler.from'
  $from = (Get-Item (Join-Path $OptiDir 'OptiScaler.dll')).LastWriteTimeUtc.Ticks.ToString() + ' ' + $OptiDir
  if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $from) {
    Get-ChildItem $OptiDir -File | Where-Object { $_.Extension -in '.dll', '.ini' } | Copy-Item -Destination $to -Force
    Get-ChildItem $OptiDir -Directory | Where-Object { $_.Name -ne 'Licenses' } | Copy-Item -Destination $to -Recurse -Force
    Copy-Item (Join-Path $OptiDir 'OptiScaler.dll') (Join-Path $to 'dxgi.dll') -Force
    Remove-Item (Join-Path $to 'OptiScaler.dll') -Force -ErrorAction SilentlyContinue
    Set-Content $stamp $from
  }
  $ini = Get-Content (Join-Path $OptiDir 'OptiScaler.ini') -Raw
  $ini = Set-IniValue $ini 'Upscalers' 'Dx12Upscaler' $UpscalerName
  if ($UseFrameGen) {
    $ini = Set-IniValue $ini 'FrameGen' 'Enabled' 'true'
    $ini = Set-IniValue $ini 'FrameGen' 'FGInput' 'upscaler'
    $ini = Set-IniValue $ini 'FrameGen' 'FGOutput' 'fsrfg'
    $ini = Set-IniValue $ini 'FSRFG' 'AllowAsync' 'true'
    $ini = Set-IniValue $ini 'OptiFG' 'DisableHUDFix' 'true'
  } else {
    $ini = Set-IniValue $ini 'FrameGen' 'Enabled' 'false'
  }
  Set-Content (Join-Path $to 'OptiScaler.ini') $ini -NoNewline
  $copy = Join-Path $to (Split-Path $RunnerExe -Leaf)
  if (-not (Test-Path $copy) -or (Get-Item $copy).LastWriteTimeUtc -ne (Get-Item $RunnerExe).LastWriteTimeUtc -or (Get-Item $copy).Length -ne (Get-Item $RunnerExe).Length) {
    Copy-Item $RunnerExe $copy -Force
  }
  $copy
}

if ($OptiScaler -and -not (Test-Path -LiteralPath (Join-Path $OptiScaler 'OptiScaler.dll'))) {
  Write-Error "No OptiScaler.dll in $OptiScaler"; exit 1
}
if ($FrameGen -and -not $OptiScaler) {
  Write-Error "-FrameGen needs -OptiScaler <folder>"; exit 1
}

# 3. FSR DLL + OptiScaler + profil konsoli
$console = @('--console', 'series-s')
if (-not $NoFsrRedirect) {
  if ($OptiScaler) {
    $exe = Initialize-Opti $exe (Resolve-Path -LiteralPath $OptiScaler).Path $Upscaler $FrameGen.IsPresent
    $optiDir = Split-Path -Parent $exe
    $optiFgDll = Join-Path $optiDir 'amd_fidelityfx_dx12.dll'
    $optiUpDll = Join-Path $optiDir 'amd_fidelityfx_upscaler_dx12.dll'
    $gameUpDll = Join-Path $GameDir 'amd_fidelityfx_upscaler_dx12.dll'
    if ($FrameGen -and (Test-Path -LiteralPath $optiFgDll)) {
      $env:VICTORY_FSR_DLL = $optiFgDll
    } elseif (Test-Path -LiteralPath $optiUpDll) {
      $env:VICTORY_FSR_DLL = $optiUpDll
    } elseif (Test-Path -LiteralPath $gameUpDll) {
      $env:VICTORY_FSR_DLL = $gameUpDll
    } else {
      Write-Error "Brak amd_fidelityfx_dx12.dll lub amd_fidelityfx_upscaler_dx12.dll dla OptiScaler."; exit 1
    }
    Write-Host "Tryb Series S + OptiScaler ($Upscaler, FrameGen=$($FrameGen.IsPresent)) | FSR DLL: $($env:VICTORY_FSR_DLL)" -ForegroundColor Green
  } else {
    $fsr = Join-Path $GameDir "amd_fidelityfx_upscaler_dx12.dll"
    if (Test-Path -LiteralPath $fsr) {
      $env:VICTORY_FSR_DLL = $fsr
      Write-Host "Tryb Series S | FSR DLL: $fsr" -ForegroundColor Green
    } else {
      Write-Host "UWAGA: Brak amd_fidelityfx_upscaler_dx12.dll" -ForegroundColor Yellow
    }
  }
} else {
  Write-Host "Tryb Series S | NoFsrRedirect (bez VICTORY_FSR_DLL)" -ForegroundColor Yellow
}

if ($WarmShadersOnly) {
  $archive = Join-Path $GameDir 'shaders.rpf'
  if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { Write-Error "Shader archive missing: $archive"; exit 1 }
  $workerCount = [Math]::Max(1, $WideThreads)
  & $exe shaders --jobs $workerCount $archive
  exit $LASTEXITCODE
}
if ($PrepareOnly) {
  Write-Host "Cache: $env:VICTORY_CACHE_DIR"
  Write-Host "Data: $env:VICTORY_DATA_DIR"
  Write-Host "LevelsOnDemand=$env:VICTORY_LEVELS_ON_DEMAND | CardAwake=$env:VICTORY_CARD_AWAKE"
  Write-Host "TableMemo=$env:VICTORY_TABLE_MEMO | PartialDelta=$env:VICTORY_PARTIAL_DELTA | ExactTextureAlias=$env:VICTORY_LIST_ALIAS_EXACT"
  if ($env:VICTORY_STAGING_REST_MS) { Write-Host "StagingRestMs=$env:VICTORY_STAGING_REST_MS" }
  if ($env:VICTORY_BAKE_TEXTURES_MS) { Write-Host "BakeTexturesMs=$env:VICTORY_BAKE_TEXTURES_MS" }
  if ($FrameCapture) { Write-Host "Present timing CSV: $presentCsv" }
  Get-ChildItem Env:VICTORY_PORT_*,Env:VICTORY_AMBIENT_SETTLE,Env:VICTORY_FRAME_INTERVAL_MS,Env:VICTORY_KBM_GTA -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "$($_.Name)=$($_.Value)" }
  & $exe --version
  exit $LASTEXITCODE
}

Write-Host "Fork: cool_fox-integration | Preset=$Preset | Build=$buildTag | Ambient=$Ambient" -ForegroundColor Cyan
Write-Host "Raport: $report" -ForegroundColor Cyan

# 4. Uruchomienie procesu z rownoleglym probkowaniem RAM / VRAM / GPU co 2s
$preOs = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$preFreeRamMB = if ($preOs) { [math]::Round($preOs.FreePhysicalMemory / 1024, 0) } else { -1 }
$totalPhysRamMB = if ($preOs) { [math]::Round($preOs.TotalVisibleMemorySize / 1024, 0) } else { -1 }
$runStart = Get-Date
$args = @('run', "`"$game`"", '--console', 'series-s', '--execute')
$proc = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory $root `
  -RedirectStandardError $log -RedirectStandardOutput $stdoutLog -PassThru

$sysSamples = New-Object System.Collections.Generic.List[object]
$hasNvSmi = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$procPid = $proc.Id

while (-not $proc.HasExited) {
  Start-Sleep -Seconds 2
  if ($proc.HasExited) { break }
  try {
    $proc.Refresh()
    $wsMB   = [math]::Round($proc.WorkingSet64 / 1MB, 0)
    $privMB = [math]::Round($proc.PrivateMemorySize64 / 1MB, 0)
    $sampleTime = [datetimeoffset]::Now
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    $freeRamMB = if ($os) { [math]::Round($os.FreePhysicalMemory / 1024, 0) } else { -1 }
    $pageReads = if ($FrameCapture) {
      $memoryCounters = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction SilentlyContinue
      if ($memoryCounters) { $memoryCounters.PageReadsPersec }
    }
    $gpuPct = -1; $vramMB = -1
    if ($hasNvSmi) {
      $nv = & nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
      if ($nv -and $nv -match '(\d+)\s*,\s*(\d+)') {
        $gpuPct = [int]$matches[1]
        $vramMB = [int]$matches[2]
      }
    }
    $procVramMB = try {
      $c = Get-Counter "\GPU Process Memory(pid_${procPid}_*)\Dedicated Usage" -ErrorAction SilentlyContinue
      if ($c -and $c.CounterSamples) {
        [math]::Round((($c.CounterSamples | Measure-Object CookedValue -Sum).Sum) / 1MB, 0)
      } else { 0 }
    } catch { 0 }
    $procSharedVramMB = try {
      $c = Get-Counter "\GPU Process Memory(pid_${procPid}_*)\Shared Usage" -ErrorAction SilentlyContinue
      if ($c -and $c.CounterSamples) {
        [math]::Round((($c.CounterSamples | Measure-Object CookedValue -Sum).Sum) / 1MB, 0)
      } else { 0 }
    } catch { 0 }
    $otherVramMB = [math]::Max(0, $vramMB - $procVramMB)
    $otherRamMB  = if ($totalPhysRamMB -gt 0 -and $freeRamMB -ge 0) {
      [math]::Max(0, ($totalPhysRamMB - $freeRamMB) - $wsMB)
    } else { 0 }
    $sysSamples.Add([PSCustomObject]@{
      Time              = $sampleTime.ToString('HH:mm:ss')
      Unix_ms           = $sampleTime.ToUnixTimeMilliseconds()
      ProcWS_MB         = $wsMB
      ProcPriv_MB       = $privMB
      FreeRAM_MB        = $freeRamMB
      VRAM_MB           = $vramMB
      GPU_pct           = $gpuPct
      ProcVRAM_MB       = $procVramMB
      ProcSharedVRAM_MB = $procSharedVramMB
      OtherVRAM_MB      = $otherVramMB
      OtherRAM_MB       = $otherRamMB
      SystemPageReads_s = $pageReads
    })
  } catch {}
}

$proc.WaitForExit()
$exitCode = $proc.ExitCode
$runEnd   = Get-Date
$duration = [math]::Round(($runEnd - $runStart).TotalSeconds, 1)
$exitHex  = '0x{0:X8}' -f ($exitCode -band 0xFFFFFFFF)

if ($sysSamples.Count -gt 0) {
  $sysSamples | Export-Csv -LiteralPath $sysCsv -NoTypeInformation -Encoding UTF8
}

Write-Host "`nGra zamknieta. ExitCode=$exitCode ($exitHex) | Czas=${duration}s" -ForegroundColor Cyan

function Strip-Ansi([string]$text) {
  if ($null -eq $text) { return "" }
  return ($text -replace '\x1b\[[0-9;]*[A-Za-z]', '')
}

$sb = New-Object System.Text.StringBuilder
function Add-Line([string]$line = "") { [void]$sb.AppendLine($line) }

Add-Line "======================================================================"
Add-Line "COOL_FOX INTEGRATION DIAGNOSTIC REPORT"
Add-Line "======================================================================"
Add-Line "Start:       $($runStart.ToString('yyyy-MM-dd HH:mm:ss'))"
Add-Line "End:         $($runEnd.ToString('yyyy-MM-dd HH:mm:ss')) (${duration}s)"
Add-Line "Binary:      $exe"
Add-Line "Binary SHA256: $((Get-FileHash -LiteralPath $exe).Hash)"
Add-Line "Preset:      $Preset | Build=$buildTag | Ambient=$Ambient | Air=$AmbientAir"
$optiState = if ($OptiScaler) { "ON ($Upscaler, FrameGen=$($FrameGen.IsPresent))" } else { "OFF" }
Add-Line "OptiScaler:  $optiState"
if (Test-Path -LiteralPath $log) {
  $topoLine = Select-String -Path $log -Pattern "MemoryTopology=" -SimpleMatch | Select-Object -First 1
  if ($topoLine) { Add-Line (Strip-Ansi $topoLine.Line) }
  $ffxLines = Select-String -Path $log -Pattern "fidelityfx|ramline" | Select-Object -First 5
  foreach ($fl in $ffxLines) { Add-Line (Strip-Ansi $fl.Line) }
}
Add-Line "ExitCode:    $exitCode ($exitHex)"
Add-Line "StderrLog:   $log"
Add-Line "ParsedCSV:   $csv"
Add-Line "SysCSV:      $sysCsv"
if ($FrameCapture) { Add-Line "PresentCSV:  $presentCsv" }
Add-Line ""
Add-Line "--- ACTIVE ENV VARS (VICTORY_* / RUST_BACKTRACE) ---"
Get-ChildItem Env: | Where-Object { $_.Name -like 'VICTORY_*' -or $_.Name -eq 'RUST_BACKTRACE' } | Sort-Object Name | ForEach-Object {
  Add-Line "$($_.Name)=$($_.Value)"
}

# 5. Podsumowanie RAM / VRAM / GPU z probkowania systemowego
Add-Line ""
Add-Line "======================================================================"
Add-Line "SYSTEM TELEMETRY (OS + nvidia-smi; 2s pause between polls)"
Add-Line "======================================================================"
$evictCount = if (Test-Path -LiteralPath $log) {
  (Select-String -Path $log -Pattern "vram residency evicted" -SimpleMatch | Measure-Object).Count
} else {
  0
}
if ($sysSamples.Count -gt 0) {
  $maxWS          = ($sysSamples | Measure-Object ProcWS_MB -Maximum).Maximum
  $maxPriv        = ($sysSamples | Measure-Object ProcPriv_MB -Maximum).Maximum
  $minFree        = ($sysSamples | Where-Object { $_.FreeRAM_MB -ge 0 } | Measure-Object FreeRAM_MB -Minimum).Minimum
  $maxVram        = ($sysSamples | Where-Object { $_.VRAM_MB -ge 0 } | Measure-Object VRAM_MB -Maximum).Maximum
  $maxProcVram    = ($sysSamples | Measure-Object ProcVRAM_MB -Maximum).Maximum
  $maxProcShrVram = ($sysSamples | Measure-Object ProcSharedVRAM_MB -Maximum).Maximum
  $avgOtherRam    = [math]::Round(($sysSamples | Measure-Object OtherRAM_MB -Average).Average, 0)
  $avgOtherVram   = [math]::Round(($sysSamples | Measure-Object OtherVRAM_MB -Average).Average, 0)
  $avgGpu         = [math]::Round(($sysSamples | Where-Object { $_.GPU_pct -ge 0 } | Measure-Object GPU_pct -Average).Average, 1)
  $maxGpu         = ($sysSamples | Where-Object { $_.GPU_pct -ge 0 } | Measure-Object GPU_pct -Maximum).Maximum
  Add-Line "Samples            : $($sysSamples.Count)"
  Add-Line "--- GAME PROCESS ONLY (victory.exe) ---"
  Add-Line "Peak Game VRAM (Ded) : $maxProcVram MB"
  Add-Line "Peak Game VRAM (Shr) : $maxProcShrVram MB"
  Add-Line "Peak Game WS RAM     : $maxWS MB"
  Add-Line "Peak Game Priv RAM   : $maxPriv MB"
  Add-Line "Avg / Peak GPU %     : $avgGpu% / $maxGpu%"
  Add-Line "--- SYSTEM / BACKGROUND (context) ---"
  Add-Line "Pre-Launch Free RAM  : $preFreeRamMB MB"
  Add-Line "Min PC Free RAM      : $minFree MB"
  Add-Line "Avg Other Apps RAM   : $avgOtherRam MB"
  Add-Line "Peak Total GPU VRAM  : $maxVram MB (Avg Other Apps VRAM: $avgOtherVram MB)"
  Add-Line "VRAM Evict Events    : $evictCount"
  if ($maxProcVram -gt 0) {
    $vramGate = if ($maxProcVram -le 12500) { "PASS" } else { "FAIL" }
    Add-Line "Phase1 Gate Game VRAM: $vramGate (Peak Game Dedicated <= 12500 MB)"
  } else {
    $vramGate = if ($null -eq $maxVram) { "N/A" } elseif ($maxVram -le 12500) { "PASS" } else { "FAIL" }
    Add-Line "Phase1 Gate Game VRAM: $vramGate (Peak Game Dedicated <= 12500 MB) (fallback total)"
  }
  $ramGate = if ($maxPriv -le 24576 -and $maxWS -le 18432) { "PASS" } else { "FAIL" }
  Add-Line "Phase1 Gate Game RAM : $ramGate (Peak Game Priv <= 24576 MB & WS <= 18432 MB)"
  $p5RamGate = if ($maxPriv -le 22528 -and $maxWS -le 16384) { "PASS" } else { "FAIL" }
  Add-Line "Phase5 Gate Game RAM  : $p5RamGate (Peak Game Priv <= 22528 MB & WS <= 16384 MB)"
  $p5ShrGate = if ($maxProcShrVram -le 512) { "PASS" } else { "FAIL" }
  Add-Line "Phase5 Gate SharedVRAM: $p5ShrGate (Peak Game VRAM Shr <= 512 MB)"
  Add-Line "System Free RAM      : Min $minFree MB (context only; depends on background apps)"
} else {
  Add-Line "Pre-Launch Free RAM  : $preFreeRamMB MB"
  Add-Line "VRAM Evict Events    : $evictCount"
  Add-Line "(brak probek systemowych - proces zamknal sie < 2s)"
}

function Get-LogTimestampMs([string]$Line) {
  if ($Line -notmatch '^(\d{4}-\d\d-\d\dT\S+)\s') { return }
  $timestamp = [datetimeoffset]::MinValue
  if ([datetimeoffset]::TryParse($Matches[1], [cultureinfo]::InvariantCulture, [System.Globalization.DateTimeStyles]::None, [ref]$timestamp)) {
    $timestamp.ToUnixTimeMilliseconds()
  }
}

function Add-PresentSummary($FrameRows, $Steady, $Evictions) {
  Add-Line ""
  Add-Line "--- PER-PRESENT TIMING (host Present completion intervals) ---"
  if (!(Test-Path -LiteralPath $presentCsv)) {
    Add-Line 'Present timing CSV missing. Check stderr for capture warnings.'
    return
  }

  $windows = @($FrameRows | Where-Object { $null -ne $_.unix_ms })
  $steadyIndices = @($Steady | ForEach-Object idx)
  $first3d = $windows | Where-Object draws -ge 500 | Select-Object -First 1
  $windowIndex = 0
  $presents = @(foreach ($row in (Import-Csv -LiteralPath $presentCsv)) {
    $time = $row.unix_ms -as [long]
    $elapsed = $row.interval_us -as [long]
    if (!$time -or !$elapsed -or $row.status -ne '0') { continue }
    while ($windowIndex -lt $windows.Count -and $time -gt $windows[$windowIndex].unix_ms) {
      $windowIndex++
    }
    $window = if ($windowIndex -lt $windows.Count) { $windows[$windowIndex] }
    $phase = if (!$window -or !$first3d) { 'Unclassified' }
      elseif ($window.idx -lt $first3d.idx) { 'Loading' }
      elseif ($window.idx -in $steadyIndices) { 'Steady 3D' }
      elseif ($window.draws -ge 500) { 'Other 3D' }
      else { 'Unclassified' }
    [pscustomobject]@{
      Seq = [long]$row.seq
      Frame = [long]$row.frame
      Time = $time
      Ms = $elapsed / 1000.0
      PresentMs = [long]$row.present_us / 1000.0
      FreeRamMiB = $row.free_ram_mib
      Window = $window
      Phase = $phase
    }
  })
  if ($first3d) {
    $first3dSec = ($first3d.unix_ms - ([datetimeoffset]$runStart).ToUnixTimeMilliseconds()) / 1000.0
    Add-Line ('Time to first 3D sample: {0:F2} s' -f $first3dSec)
  }
  Add-Line 'Phases use the existing draw-count windows. Present timings are CPU-side.'
  foreach ($phase in 'Loading', 'Other 3D', 'Steady 3D', 'Unclassified') {
    $sorted = @($presents | Where-Object Phase -eq $phase | Sort-Object Ms)
    if ($sorted.Count -eq 0) { continue }
    $p95 = $sorted[[int][math]::Ceiling($sorted.Count * 0.95) - 1].Ms
    $p99 = $sorted[[int][math]::Ceiling($sorted.Count * 0.99) - 1].Ms
    $minutes = ($sorted | Measure-Object Ms -Sum).Sum / 60000.0
    Add-Line ('{0}: {1} presents | p95 {2:F2} ms | p99 {3:F2} ms | worst {4:F2} ms' -f $phase, $sorted.Count, $p95, $p99, $sorted[-1].Ms)
    foreach ($threshold in 100, 200, 500) {
      $count = @($sorted | Where-Object Ms -ge $threshold).Count
      Add-Line ('  Frames >= {0} ms: {1} ({2:F1}/min)' -f $threshold, $count, ($count / $minutes))
    }
  }

  $worst = @($presents | Where-Object { $_.Phase -eq 'Steady 3D' -and $_.Ms -ge 100 } | Sort-Object Ms -Descending | Select-Object -First 5)
  Add-Line 'Worst steady 3D hitches >= 100 ms:'
  if (!$worst) { Add-Line '  No qualifying frames in the captured steady 3D window.' }
  foreach ($frame in $worst) {
    $localTime = [datetimeoffset]::FromUnixTimeMilliseconds($frame.Time).ToLocalTime().ToString('HH:mm:ss.fff')
    $near = $sysSamples | Sort-Object { [math]::Abs($_.Unix_ms - $frame.Time) } | Select-Object -First 1
    $pages = if ($near -and [math]::Abs($near.Unix_ms - $frame.Time) -le 5000 -and $null -ne $near.SystemPageReads_s) {
      '{0}/s at {1:+0.00;-0.00;0.00}s' -f $near.SystemPageReads_s, (($near.Unix_ms - $frame.Time) / 1000.0)
    } else { 'unavailable' }
    $ram = if ($frame.FreeRamMiB) { "$($frame.FreeRamMiB) MiB" } else { 'unavailable' }
    $evicted = @($Evictions | Where-Object { $_ -gt ($frame.Time - $frame.Ms) -and $_ -le $frame.Time }).Count
    Add-Line ('  Present #{0} (game frame {1}) at {2}: {3:F2} ms | Present call {4:F2} ms | available RAM at frame end {5} | nearby system page reads {6} | logged VRAM evictions {7}' -f $frame.Seq, $frame.Frame, $localTime, $frame.Ms, $frame.PresentMs, $ram, $pages, $evicted)
    $window = $frame.Window
    Add-Line ('    Surrounding interval averages: CPU prep {0:F2} ms | copies {1:F2} ms | texture refresh {2:F2} ms | GPU wait {3:F2} ms | card wait {4:F2} ms' -f $window.cpu_prep_ms, $window.copies_ms, $window.textures_ms, $window.gpu_ms, $window.card_wait_ms)
  }
}

# 6. Parse aggregate frame lines from stderr and match captured presents to their time windows.
Add-Line ""
Add-Line "======================================================================"
Add-Line "PARSED FRAME TELEMETRY (from victory_gpu::host stderr)"
Add-Line "======================================================================"

$summaryObj = $null
if (Test-Path -LiteralPath $log) {
  $frameRows = New-Object System.Collections.Generic.List[object]
  $evictionTimes = New-Object System.Collections.Generic.List[long]
  $steady = @()
  $lastCardWaitMs = 0.0
  $lastCardWaits  = 0.0
  $lastCardSentMB = 0.0

  $frameRx = [regex]'([0-9.]+)\s+fps,\s+([0-9.]+)\s+ms/frame\s+\(([0-9.]+)\s+preparing:\s+copies\s+([0-9.]+)\s+ms\s+([0-9.]+)\s+MB,\s+textures\s+([0-9.]+)\s+ms\s+([0-9.]+)\s+MB;\s+([0-9.]+)\s+on the GPU;\s+([0-9.]+)\s+copying back\s+([0-9.]+)\s+MB\),\s+([0-9.]+)\s+draws/frame,\s+dropped\s+([0-9.]+)\s+without a host pipeline\s+\(([0-9.]+)\s+being made\)\s+and\s+([0-9.]+)\s+indirect;\s+heap buffers\s+([0-9.]+)\s+passes\s+([0-9.]+)\s+ms'
  $cardRx  = [regex]'per frame:\s+([0-9.]+)\s+MB sent up.*with\s+([0-9.]+)\s+more waits for the card\s+\(([0-9.]+)\s+ms\)'

  Get-Content -LiteralPath $log -ReadCount 2000 | ForEach-Object {
    foreach ($rawLine in $_) {
      $eviction = $FrameCapture -and $rawLine.Contains('vram residency evicted')
      if (!$eviction -and $rawLine.IndexOf('ms/frame') -lt 0 -and $rawLine.IndexOf('more waits for the card') -lt 0) { continue }
      $clean = Strip-Ansi $rawLine
      if ($eviction) {
        $stampMs = Get-LogTimestampMs $clean
        if ($null -ne $stampMs) { $evictionTimes.Add($stampMs) }
        continue
      }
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
          idx         = $frameRows.Count + 1
          unix_ms     = Get-LogTimestampMs $clean
          fps         = [double]$fm.Groups[1].Value
          ms_per_frame = [double]$fm.Groups[2].Value
          cpu_prep_ms = [double]$fm.Groups[3].Value
          copies_ms   = [double]$fm.Groups[4].Value
          copies_mb   = [double]$fm.Groups[5].Value
          textures_ms = [double]$fm.Groups[6].Value
          textures_mb = [double]$fm.Groups[7].Value
          gpu_ms      = [double]$fm.Groups[8].Value
          copyback_ms = [double]$fm.Groups[9].Value
          copyback_mb = [double]$fm.Groups[10].Value
          draws       = [double]$fm.Groups[11].Value
          dropped     = [double]$fm.Groups[12].Value
          making      = [double]$fm.Groups[13].Value
          indirect    = [double]$fm.Groups[14].Value
          heap_passes = [double]$fm.Groups[15].Value
          heap_ms     = [double]$fm.Groups[16].Value
          card_sent_mb = $lastCardSentMB
          card_waits  = $lastCardWaits
          card_wait_ms = $lastCardWaitMs
        })
      }
    }
  }

  Add-Line "Total parsed frame-log rows: $($frameRows.Count)"
  if ($frameRows.Count -gt 0) {
    $frameRows | Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8
    $rows3d = @($frameRows | Where-Object { $_.draws -ge 500 })
    $steady = if ($rows3d.Count -gt 3) { @($rows3d | Select-Object -Skip 3 | Select-Object -Last 15) } else { $rows3d }
    Add-Line "3D rows (draws >= 500): $($rows3d.Count) | Steady window used: $($steady.Count)"

    if ($steady.Count -gt 0) {
      $avg = { param($col) [math]::Round(($steady | Measure-Object -Property $col -Average).Average, 2) }
      $sortedFps = @($steady | ForEach-Object { $_.fps } | Sort-Object)
      $lowerMid = [int][math]::Floor(($sortedFps.Count - 1) / 2)
      $upperMid = [int][math]::Floor($sortedFps.Count / 2)
      $medFps = [math]::Round(($sortedFps[$lowerMid] + $sortedFps[$upperMid]) / 2, 2)
      $minFps = [math]::Round($sortedFps[0], 2)
      $maxFps = [math]::Round($sortedFps[-1], 2)

      $summaryObj = [PSCustomObject]@{
        Med_FPS     = $medFps
        Avg_FPS     = & $avg 'fps'
        Min_FPS     = $minFps
        Max_FPS     = $maxFps
        Frame_ms    = & $avg 'ms_per_frame'
        CPU_prep_ms = & $avg 'cpu_prep_ms'
        Copies_ms   = & $avg 'copies_ms'
        Copies_MB   = & $avg 'copies_mb'
        Heap_ms     = & $avg 'heap_ms'
        Copyback_ms = & $avg 'copyback_ms'
        CardWait_ms = & $avg 'card_wait_ms'
        Dropped     = & $avg 'dropped'
      }

      Add-Line ""
      Add-Line "--- STEADY 3D METRICS (AVG) ---"
      $summaryObj.PSObject.Properties | ForEach-Object {
        Add-Line ("{0,-18}: {1}" -f $_.Name, $_.Value)
      }
      foreach ($threshold in 75, 100) {
        $slow = @($steady | Where-Object { $_.ms_per_frame -ge $threshold }).Count
        Add-Line "Steady intervals averaging >= ${threshold} ms/frame: $slow/$($steady.Count)"
      }
      Add-Line ("{0,-18}: {1}" -f 'Textures_ms', (& $avg 'textures_ms'))
      Add-Line ("{0,-18}: {1}" -f 'GPU_ms', (& $avg 'gpu_ms'))
      Add-Line ("{0,-18}: {1}" -f 'Draws', (& $avg 'draws'))
      Add-Line ("{0,-18}: {1}" -f 'CardSent_MB', (& $avg 'card_sent_mb'))
      $cpuPrepGate = if ($summaryObj.CPU_prep_ms -le 15.0) { "PASS" } else { "FAIL" }
      Add-Line "Phase2 Gate CPU_prep : $cpuPrepGate (CPU_prep_ms <= 15.0 ms)"
      $p5CopiesGate = if ($summaryObj.Copies_ms -le 10.0) { "PASS" } else { "FAIL" }
      Add-Line "Phase5 Gate Copies_ms : $p5CopiesGate (Copies_ms <= 10.0 ms)"

      Add-Line ""
      Add-Line "--- TOP 5 WORST 3D INTERVALS (by ms_per_frame) ---"
      $rows3d | Sort-Object ms_per_frame -Descending | Select-Object -First 5 | ForEach-Object {
        Add-Line ("#{0} fps={1} ms={2} cpu={3} copy={4}ms/{5}MB heap={6}ms cb={7}ms cw={8}ms draws={9} drop={10}" -f `
          $_.idx, $_.fps, $_.ms_per_frame, $_.cpu_prep_ms, $_.copies_ms, $_.copies_mb, $_.heap_ms, $_.copyback_ms, $_.card_wait_ms, $_.draws, $_.dropped)
      }
    } else {
      Add-Line "WARNING: Brak wierszy 3D (draws >= 500) w logu."
    }

    Add-Line ""
    Add-Line "--- LAST 10 FRAME-LOG ROWS ---"
    $frameRows | Select-Object -Last 10 | ForEach-Object {
      Add-Line ("#{0} fps={1} ms={2} cpu={3} copy={4}ms/{5}MB heap={6}ms cb={7}ms cw={8}ms draws={9} drop={10}" -f `
        $_.idx, $_.fps, $_.ms_per_frame, $_.cpu_prep_ms, $_.copies_ms, $_.copies_mb, $_.heap_ms, $_.copyback_ms, $_.card_wait_ms, $_.draws, $_.dropped)
    }
  }

  if ($FrameCapture) {
    $presentSteady = if ($rows3d.Count -gt 3) { $steady } else { @() }
    Add-PresentSummary $frameRows $presentSteady $evictionTimes
  }

  # 7. Bledy, paniki, dropped pipelines, ogon stderr
  Add-Line ""
  Add-Line "======================================================================"
  Add-Line "STDERR ERRORS / DROPPED PIPELINES / TAIL"
  Add-Line "======================================================================"
  $logInfo = Get-Item -LiteralPath $log
  Add-Line "Stderr file size: $([math]::Round($logInfo.Length / 1MB, 2)) MB"

  $errMatches = Select-String -LiteralPath $log -Pattern 'ERROR|panic|device removed|0x887A|host GPU failure|stack backtrace|access violation|fatal|unhandled exception' -CaseSensitive:$false -ErrorAction SilentlyContinue
  Add-Line ""
  Add-Line "--- MATCHED ERROR/CRASH LINES (last 40) ---"
  if ($errMatches) {
    $errMatches | Select-Object -Last 40 | ForEach-Object { Add-Line ("L{0}: {1}" -f $_.LineNumber, (Strip-Ansi $_.Line)) }
  } else {
    Add-Line "(brak linii ERROR/panic/0x887A w stderr)"
  }

  $dropMatches = Select-String -LiteralPath $log -Pattern 'dropped [0-9.]+/frame without a host pipeline:' -CaseSensitive:$false -ErrorAction SilentlyContinue
  if ($dropMatches) {
    Add-Line ""
    Add-Line "--- DROPPED PIPELINES (last 40 from diagnostics build) ---"
    $dropMatches | Select-Object -Last 40 | ForEach-Object { Add-Line (Strip-Ansi $_.Line) }
  }

  $dxrLines = @(Select-String -LiteralPath $log -Pattern 'dxr:|dxr_tier|DXR 1\.1' -ErrorAction SilentlyContinue | Select-Object -Last 10)
  Add-Line ""
  Add-Line "=== DXR 1.1 STATUS ==="
  if ($dxrLines.Count -gt 0) {
    $dxrLines | ForEach-Object { Add-Line (Strip-Ansi $_.Line) }
  } else {
    Add-Line "(no DXR log lines)"
  }

  Add-Line ""
  Add-Line "--- STDERR LAST 50 LINES ---"
  Get-Content -LiteralPath $log -Tail 50 | ForEach-Object { Add-Line (Strip-Ansi $_) }
} else {
  Add-Line "WARNING: Brak pliku stderr ($log)."
}

# 8. Event Viewer
Add-Line ""
Add-Line "======================================================================"
Add-Line "WINDOWS EVENT LOG (od startu uruchomienia)"
Add-Line "======================================================================"
try {
  $winEvents = Get-WinEvent -FilterHashtable @{
    LogName   = 'Application', 'System'
    Level     = 1, 2, 3
    StartTime = $runStart.AddSeconds(-5)
  } -ErrorAction SilentlyContinue | Where-Object {
    $_.Message -match 'victory|scarlett|nvlddmkm|Display|TDR|d3d12|dxgi|Application Error|Windows Error Reporting'
  } | Select-Object -First 15

  if ($winEvents) {
    foreach ($ev in $winEvents) {
      $msgOneLine = ($ev.Message -replace '\r?\n', ' ')
      if ($msgOneLine.Length -gt 400) { $msgOneLine = $msgOneLine.Substring(0, 400) + "..." }
      Add-Line ("[{0}] {1} (ID {2}): {3}" -f $ev.TimeCreated.ToString('HH:mm:ss'), $ev.ProviderName, $ev.Id, $msgOneLine)
    }
  } else {
    Add-Line "(brak zdarzen crash/TDR w Event Viewer od startu testu)"
  }
} catch {
  Add-Line "Nie udalo sie odczytac Event Viewer: $($_.Exception.Message)"
}

$reportText = $sb.ToString()
[System.IO.File]::WriteAllText($report, $reportText, [System.Text.UTF8Encoding]::new($false))
[System.IO.File]::WriteAllText($latestLink, $reportText, [System.Text.UTF8Encoding]::new($false))

if ($summaryObj) {
  Write-Host "=== COOL_FOX STABILNE 3D ($suffix) ===" -ForegroundColor Green
  $summaryObj | Format-Table -AutoSize
} else {
  Write-Warning "Brak stabilnych danych 3D - sprawdz raport ponizej."
}
Write-Host "Zapisano pelny raport diagnostyczny:" -ForegroundColor Green
Write-Host "  $report" -ForegroundColor White
Write-Host "  $latestLink (zawsze ostatni test)" -ForegroundColor Gray
