# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{VICTORY_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [string]$OptiScaler = '',
    [ValidateSet('dlss', 'xess', 'fsr31')][string]$Upscaler = 'dlss',
    [switch]$FrameGen,
    [string]$FsrDll = '',
    [string]$AmbientFile = '',
    [hashtable]$More = @{}
)
$settings = @{
    VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '2'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_MAP_THREADS = '1'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '1'
    VICTORY_SHOW_AFTER = '1'; VICTORY_AMBIENT = '0.8'; VICTORY_D3D12_DRED = 'light'; VICTORY_SKIP_PIPELINES = 'none'
}
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
} else {
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_JOIN_PARTS = '8'; $settings.VICTORY_UPLOAD_AHEAD = '1'
}
if ($RayTracing) { $settings.VICTORY_BVH_BUILDER = '1' }
if ($AmbientFile) { $settings.VICTORY_AMBIENT_FILE = $AmbientFile }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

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

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first (README.md)."; return }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; return }
if ($OptiScaler -and -not (Test-Path (Join-Path $OptiScaler 'OptiScaler.dll'))) { Write-Host "No OptiScaler.dll in $OptiScaler"; exit 1 }
if ($FrameGen -and -not $OptiScaler) { Write-Host "-FrameGen needs -OptiScaler <folder>"; exit 1 }

$Exe = (Resolve-Path $Exe).Path
$gameDir = Split-Path -Parent $Exe
$console = @()
if ($OptiScaler) {
    $victory = Initialize-Opti $victory (Resolve-Path $OptiScaler).Path $Upscaler $FrameGen.IsPresent
    $optiDir = Split-Path -Parent $victory
    if ($FrameGen -and (Test-Path (Join-Path $optiDir 'amd_fidelityfx_dx12.dll'))) {
        $FsrDll = Join-Path $optiDir 'amd_fidelityfx_dx12.dll'
    } elseif (Test-Path (Join-Path $optiDir 'amd_fidelityfx_upscaler_dx12.dll')) {
        $FsrDll = Join-Path $optiDir 'amd_fidelityfx_upscaler_dx12.dll'
    } elseif (Test-Path (Join-Path $gameDir 'amd_fidelityfx_upscaler_dx12.dll')) {
        $FsrDll = Join-Path $gameDir 'amd_fidelityfx_upscaler_dx12.dll'
    } else {
        Write-Host "No amd_fidelityfx_dx12.dll or amd_fidelityfx_upscaler_dx12.dll found for OptiScaler."; exit 1
    }
} elseif (-not $FsrDll) {
    $candidate = Join-Path $gameDir 'amd_fidelityfx_upscaler_dx12.dll'
    if (Test-Path $candidate) { $FsrDll = $candidate }
}
if ($FsrDll -and (Test-Path $FsrDll)) {
    $settings.VICTORY_FSR_DLL = (Resolve-Path $FsrDll).Path
    $console = @('--console', 'series-s')
}

$testData = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\cool_fox-integration-data'))
if (!$env:VICTORY_CACHE_DIR) { $env:VICTORY_CACHE_DIR = Join-Path $testData 'cache-pareto' }
if (!$env:VICTORY_DATA_DIR) { $env:VICTORY_DATA_DIR = Join-Path $testData 'saves' }

# (Other settings left over in this window go; where your files are stays.)
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR'
Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
try { & $victory run $Exe @console --execute } finally { Pop-Location }
