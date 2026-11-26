# VIctory — NVIDIA RTX Fork (POLSKAGUROM)

A fork of **[cool_fox](https://github.com/codec-d/cool_fox)** (and upstream [VIctory](https://github.com/Marvisak/VIctory)), a compatibility layer that runs an Xbox Series title natively on Windows from files the user supplies.

This repository is specifically focused on **NVIDIA RTX GPUs** (Wave32 lowering, 16 GB VRAM / 32 GB System RAM residency budgets, Resizable BAR / `GPU_UPLOAD` topology detection, native DXR Tier 1.1 `RayQuery` / `TraceRayInline` infrastructure, and OptiScaler / DLSS hook support) — **not AMD RDNA**.

**This repository contains no game files, code or assets.** You need your own copy of the game. It is not affiliated with or endorsed by the game's developer or publisher.

## Requirements

- Windows 10/11 x64
- CPU with AVX2 (tuned for 8+ P-cores, e.g. `VICTORY_WIDE_THREADS=8`)
- **NVIDIA RTX GPU** supporting Direct3D 12, Shader Model 6.6, Mesh Shaders, and DXR Tier 1.1 (tested on RTX 5060 Ti 16 GB + 32 GB System RAM)
- Pinned Rust toolchain and MSVC C++ build tools with Windows SDK
- Your own complete Xbox dump of the title

## Build & Run

```powershell
git clone https://github.com/polackangry/POLSKAGUROM
cd POLSKAGUROM
cargo build --release --locked -p victory
```

Point the launcher at your own complete Xbox dump:

```powershell
$env:VICTORY_GAME_DIR = 'D:\Games\MyDump'
.\Play-VIctory.cmd pareto-residency
```

The launcher selects the Series S profile and the RTX-tested residency settings, building its shader cache locally under `%LOCALAPPDATA%\VIctory\cache-pareto`. Set `VICTORY_CACHE_DIR` to reuse an existing cache outside the checkout.

Commands, debugging switches, and upstream's own description live in [docs/README-fxceless.md](docs/README-fxceless.md) and [docs/findings.md](docs/findings.md). Every `VICTORY_*` environment variable is documented in a comment where it is read.

## What this NVIDIA fork adds on top of `cool_fox`

- **16 GB VRAM & 32 GB RAM residency budgeting:** Active DXGI `QueryVideoMemoryInfo` VRAM pressure tracking, TDR-safe `Evict`/`MakeResident` residency management for empty texture pool heaps, tighter staging/snapshot retention, and optional DXIL bytecode release after PSO creation (`VICTORY_DROP_DXIL=1`).
- **Non-UMA & CPU preparation optimizations:** Reduced redundant copyback/upload work, tuned worker thread scaling (`VICTORY_WIDE_THREADS`, `VICTORY_LAND_THREADS`), and upload pool reuse.
- **NVIDIA-focused fidelity & upscaling:** 16-bit half-float shader fixes (`halves.rs`), `MemoryTopology` (Discrete / ReBAR / DXR Tier 1.1 detection), FidelityFX/OptiScaler/DLSS hook support, and live ambient tuning (`VICTORY_AMBIENT_FILE`).
- **Native DXR Tier 1.1 foundation:** Host `DxrHostEngine` (BLAS/TLAS build & refit on hardware RT cores) and DXIL SM 6.6 `RayQuery` (`TraceRayInline`) lowering behind `VICTORY_DXR_HW=1`.

## Inherited core architecture (from `cool_fox` & upstream)

- **Multi-threaded list translation** (`VICTORY_THIN`) and **asynchronous submission preparation** (`VICTORY_ASYNC_SUBMIT`, `VICTORY_JOIN_PARTS`).
- **Background relay & parallel landing** (`VICTORY_RELAY`, `VICTORY_LAND`) with on-card buffer steps (`VICTORY_CARD_STEPS`).
- **Dedicated copy-queue texture uploads** (`VICTORY_SHOW_AFTER`) and **texture read-back** (boats float).
- **Frame record and replay** ([docs/replay.md](docs/replay.md)).

## Credits

This repository stands on the shoulders of a huge amount of upstream community work. Full git history is preserved, and commits taken from elsewhere retain their original authorship:

- **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)** — the direct upstream fork this repository is built upon (NVIDIA Wave32 lowering, pareto-residency profile, portable launcher, and residency/stability improvements).
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — the major performance, relay, async-submit, copy-queue, and ray-tracing foundation underneath `cool_fox`.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its contributors — the loader, runtime services, Direct3D 12 back end, and shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — the fork the downstream tree started from, and the contributors whose pull requests it carries.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)** — ray tracing fixes, cube gradients, sparse textures.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)** — the ambient light idea, pipeline workers, and work by romainhedouin.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — the guard over every view of a page (with Spexivus, joroyt, and tightfall), and Joshua Odom's reads into title memory.
- **Geckomacabre** and **cxy0072019-sketch** — texture read-back.
- **[XCL](https://github.com/ivall/xcl)** (GPL-2.0-only) was read for how the same title behaves under another layer; no code of it is here.

## License

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE); the one file that is not covered is named in [docs/asset-policy.md](docs/asset-policy.md).
