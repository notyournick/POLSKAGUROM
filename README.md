# POLSKAGUROM

POLSKAGUROM is an NVIDIA RTX-focused fork of [cool_fox](https://github.com/codec-d/cool_fox) and [VIctory](https://github.com/Marvisak/VIctory). It runs an Xbox Series title on Windows using an Xbox dump you supply. The fork focuses on rendering correctness, frame pacing and memory pressure on discrete GPUs.

Bring your own complete dump. The project is independent of the game's developer and publisher.

## Requirements

- Windows 10/11 x64
- CPU with AVX2 (tuned for 8+ P-cores, e.g. `VICTORY_WIDE_THREADS=8`)
- Direct3D 12 GPU with Shader Model 6.6 and mesh shader support, plus DXR Tier 1.1 for hardware ray tracing
- Pinned Rust toolchain and MSVC C++ build tools with Windows SDK
- Your own complete Xbox dump of the title

## Build & Run

Open PowerShell in the folder where you want the checkout. Replace the dump path with the folder containing `game_scarlett_master.exe`.

```powershell
git clone https://github.com/polackangry/POLSKAGUROM.git
if ($LASTEXITCODE -ne 0) { throw 'Clone failed.' }
Set-Location -LiteralPath '.\POLSKAGUROM'
cargo build --release --locked -p victory
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }

$env:VICTORY_GAME_DIR = 'D:\Games\MyDump'
$env:VICTORY_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'POLSKAGUROM\cache'
$env:VICTORY_DATA_DIR = Join-Path $env:LOCALAPPDATA 'POLSKAGUROM\data'
$env:VICTORY_PORT_GUARD = '1'
$env:VICTORY_PORT_JOURNAL = '1'
$env:VICTORY_LIMIT_IDLE_LIST_TRIM = '1'
.\Play-VIctory.cmd pareto-residency
```

The launcher selects the Series S profile. The example enables Guard, Journal and the experimental four-list idle trim limit. In one short driving comparison, the limit reduced steady p99 from 212.28 ms to 144.68 ms and hitches of at least 200 ms from 13.5 per minute to zero. The measured gameplay windows were 31.20 and 25.84 seconds, and longer runs remain to be tested. For a per-present CSV, set `VICTORY_PRESENT_TIMES` to the full path of a new `.csv` file in an existing writable folder before launching.

Commands, debugging switches, and upstream's own description live in [docs/README-fxceless.md](docs/README-fxceless.md) and [docs/findings.md](docs/findings.md). Every `VICTORY_*` environment variable is documented in a comment where it is read.

## What's in this build

- **Guard and Journal** reduce contention around write tracking and descriptor heap preparation. Guard coordinates faults and refreshes per memory block. Journal shards heap records and starts gathering them when the title submits work.
- **Rendering integration** includes partial texture uploads, descriptor table memoization, render-target variants and support for DLSS via a separately supplied [OptiScaler](https://github.com/optiscaler/OptiScaler) package.
- **Other opt-in ports** include descriptor write tracking (`VICTORY_PORT_DESCRIPTORS`), raw constant-buffer reads (`VICTORY_PORT_CBV`) and in-place constants (`VICTORY_PORT_CONSTANTS`). These were disabled in the benchmark below.
- **Optional controls** include ambient settling (`VICTORY_AMBIENT_SETTLE=250,3`), a target frame interval (`VICTORY_FRAME_INTERVAL_MS=16.667`), and keyboard and mouse controls (`VICTORY_KBM_GTA=1`, F2 to toggle mouse look).

- **16 GB VRAM & 32 GB RAM residency budgeting:** Active DXGI `QueryVideoMemoryInfo` VRAM pressure tracking, TDR-safe `Evict`/`MakeResident` residency management for empty texture pool heaps, tighter staging/snapshot retention, and optional DXIL bytecode release after PSO creation (`VICTORY_DROP_DXIL=1`).
- **Non-UMA & CPU preparation optimizations:** Reduced redundant copyback/upload work, tuned worker thread scaling (`VICTORY_WIDE_THREADS`, `VICTORY_LAND_THREADS`), and upload pool reuse.
- **NVIDIA-focused fidelity & upscaling:** 16-bit half-float shader fixes (`halves.rs`), `MemoryTopology` (Discrete / ReBAR / DXR Tier 1.1 detection), FidelityFX/OptiScaler/DLSS hook support, and live ambient tuning (`VICTORY_AMBIENT_FILE`).
- **Native DXR Tier 1.1 foundation:** Host `DxrHostEngine` (BLAS/TLAS build & refit on hardware RT cores) and DXIL SM 6.6 `RayQuery` (`TraceRayInline`) lowering behind `VICTORY_DXR_HW=1`.

## Inherited core architecture (from `cool_fox` & upstream)

- **Multi-threaded list translation** (`VICTORY_THIN`) and **asynchronous submission preparation** (`VICTORY_ASYNC_SUBMIT`, `VICTORY_JOIN_PARTS`).
- **Background relay & parallel landing** (`VICTORY_RELAY`, `VICTORY_LAND`) with on-card buffer steps (`VICTORY_CARD_STEPS`).
- **Dedicated copy-queue texture uploads** (`VICTORY_SHOW_AFTER`) and **texture read-back** (boats float).
- **Frame record and replay** ([docs/replay.md](docs/replay.md)).

## RTX 5060 Ti benchmark

One local run per configuration on a Core Ultra 7 270K Plus, RTX 5060 Ti 16 GB and 32 GB system RAM. Both used the Series S profile, DLSS through OptiScaler with frame generation off, eight wide workers, constant ambient `0.45` and a 10-second character texture bake budget. Frame metrics cover steady gameplay. Memory peaks cover the full session.

| Metric | Previous DLSS run | DLSS with Guard + Journal |
| --- | ---: | ---: |
| Average FPS | 13.46 | **19.37** |
| Median FPS | 13.35 | **18.80** |
| Lowest sampled FPS | 9.9 | **15.9** |
| CPU preparation per frame | 41.38 ms | **31.60 ms** |
| Buffer copy time per frame | 20.71 ms | **13.06 ms** |
| 99th-percentile present interval | 214.52 ms | **166.91 ms** |
| Longest steady gameplay present interval | 565.61 ms | **316.96 ms** |
| Steady intervals of 200 ms or longer per minute | 13.5 | **3.9** |
| Peak dedicated VRAM | **4,574 MB** | 4,606 MB |
| Peak private process RAM | 18,788 MB | **18,669 MB** |

Draw counts differed between captures, so the table shows the observed run-to-run change. The Guard + Journal run still recorded a 3.24-second stall outside steady gameplay and a low of 199 MB of available system RAM.

## Credits

Thanks to everyone who built, shared, reviewed or tested the work this fork builds on. The Git history records the source commits and their authorship.

- **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)** — the direct upstream fork this repository is built upon (NVIDIA Wave32 lowering, pareto-residency profile, portable launcher, and residency/stability improvements).
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — the major performance, relay, async-submit, copy-queue, and ray-tracing foundation underneath `cool_fox`.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its contributors — the loader, runtime services, Direct3D 12 back end, and shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — the fork the downstream tree started from, and the contributors whose pull requests it carries.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)** — ray tracing fixes, cube gradients, sparse textures.
- Belobug and contributors including romainhedouin shared the renderer ports, ambient work and pipeline improvements. [VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)
- Op-lite and the Scarlett contributors shared the texture, descriptor and picture fixes that informed this integration. [victory-scarlett](https://github.com/Op-lite/victory-scarlett)
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — the guard over every view of a page (with Spexivus, joroyt, and tightfall), and Joshua Odom's reads into title memory.
- **Geckomacabre** and **cxy0072019-sketch** — texture read-back.
- ivall's XCL served as an independent interoperability reference. [XCL](https://github.com/ivall/xcl)
- The OptiScaler team made the upscaling integration possible. [OptiScaler](https://github.com/optiscaler/OptiScaler)
- polackangry maintained the integration and ran the RTX 5060 Ti tests. [POLSKAGUROM](https://github.com/polackangry/POLSKAGUROM)

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and the [repository asset policy](docs/asset-policy.md) for the BCPack table exception.
