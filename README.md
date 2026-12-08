# Strata-9070XT (`qwen4`) — Qwen4-35B-A3B-Compact on AMD Radeon RX 9070 XT

An optimization branch of [Strata](https://github.com/Niko1221/Strata) (`main` @ `209be8e61`, `v0.2.28` / `strata-q4-lite` `0.1.75.2`, MIT License) tuned for **`Qwen4-35B-A3B-Compact.strata` + MTP + PLE** on the **16 GB AMD Radeon RX 9070 XT** (`gfx1201` / RDNA 4, Windows WDDM) up to **128K context**.

> **Inkling-2-Mini (default branch):** [`inkling`](https://github.com/R0sso-Corsa/Strata-9070XT/tree/inkling) · **Full Benchmarks:** [Google Sheet (Qwen4 Phases 1–7 & Inkling Steps 1–12f)](https://docs.google.com/spreadsheets/d/1Kzw05W9CVT5hSkCHCZUhle--FZLwwCRsfWuQuAlkYhE/edit) · **Diff vs upstream base:** [compare `209be8e61...qwen4`](https://github.com/R0sso-Corsa/Strata-9070XT/compare/209be8e61...qwen4)

## One-Click Auto-Patcher (Windows)

Already have **Strata Desktop / Terminal (`v0.2.28`)** installed? Run the PowerShell patcher to choose which model engine to optimize (**Inkling 2 Mini**, **Qwen4-35B-A3B**, or **Both**):

```powershell
# Interactive menu (choose Inkling 2 Mini, Qwen4-35B-A3B, Both, Status, or Uninstall)
irm https://github.com/R0sso-Corsa/Strata-9070XT/releases/latest/download/Patch-Strata9070XT.ps1 | iex
```

Or download `Patch-Strata9070XT.ps1` + `Install-Strata9070XT.cmd` from [Releases](https://github.com/R0sso-Corsa/Strata-9070XT/releases/latest) (or [`patcher/`](patcher/)) and double-click `Install-Strata9070XT.cmd`, or automate via flags:

```powershell
.\patcher\Patch-Strata9070XT.ps1 -Model Qwen4       # Qwen4-35B-A3B only
.\patcher\Patch-Strata9070XT.ps1 -Model Inkling     # Inkling 2 Mini only
.\patcher\Patch-Strata9070XT.ps1 -Model Both        # Both engines
.\patcher\Patch-Strata9070XT.ps1 -Status            # Check active patched/official packages
.\patcher\Patch-Strata9070XT.ps1 -Uninstall         # Restore untouched official signed Strata engines
```

<sub>The patcher creates a `-local` sibling engine package with verified SHA-256 hashes and pins it in `shapes\<shape>\.updates\state.json`, leaving your official signed Strata packages intact for instant rollback. Both engines auto-enable RX 9070 XT optimizations when launched from Strata Desktop (no manual environment variables needed).</sub>

## Available Versions & How to Get Them

This repository keeps separate optimized branches per model family:

| Branch | Model / Engine | Upstream Base | Highlights |
| --- | --- | --- | --- |
| **[`inkling`](https://github.com/R0sso-Corsa/Strata-9070XT/tree/inkling)** *(default)* | **`Inkling-2-Mini-SQ-10`** (`strata-inkling`) | `209be8e61` (`v0.2.28`) | WDDM residency, zero-LDS `sdot4` MoE across 24/24 layers, native FP8 WMMA global prefill & decode attention, DFlash 2 up to 128K (`118.1` plain / `198.2` DF2 tok/s) |
| **`qwen4`** *(this branch)* | **`Qwen4-35B-A3B-Compact`** (`strata-q4-lite`) | `209be8e61` | Zero-config RX 9070 XT WDDM profile, RDNA4 INT8 (`wmma_iu8_k32`) & FP8-KV WMMA prefill, RDNA4 `Q8_1` `sdot4` + in-place planar `S8_K` dense trunk decode, `Q8_0` MTP (`-150 MiB`), Q4 `lm_head` + pinned `S8_K` rescore (`114.9` plain / `204.6` MTP @ 32K, `106.9 / 180.3` @ 128K, 100% experts in VRAM) |

```powershell
# Fresh clone — Qwen4-35B-A3B-Compact (this branch, final Phase 7 build)
git clone -b qwen4 https://github.com/R0sso-Corsa/Strata-9070XT.git Strata-qwen4

# Fresh clone — Inkling 2 Mini (default branch)
git clone https://github.com/R0sso-Corsa/Strata-9070XT.git Strata-inkling

# Or switch inside an existing clone
git fetch origin
git checkout inkling    # switch to Inkling 2 Mini build (default)
git checkout qwen4      # switch back to Qwen4 build
```

*(Experimental intermediate branches are kept in a separate private repository.)*

## What Changed for 16 GB `gfx1201` (Windows WDDM)

1. **Zero-Config RX 9070 XT WDDM Profile (`q4_main.cpp`, `q4_model.cu`):**
   - Auto-detects discrete Windows `gfx12` (`<= 20 GiB`, overridable via `STRATA_Q4_RX9070_WDDM=0|1`) and enables `STRATA_Q4_GRAPH=1` + `STRATA_Q4_ONE_STREAM=1` across both `--serve` and CLI generation runs (almost doubling baseline `512`–`32K` decode).
   - Replaces stock `640` / `1536 MiB` reserves with WDDM-safe headroom floors (`1800 / 2600 / 3000 / 4650 MiB` for `<=32K / 64K / 96K / >96K`) and disables the `1.44 GiB` duplicate packed `S8_K` copies (`STRATA_Q4_PACK_MODE=0` default, with `1` = `0.34 GiB` hyper-connection-only option), eliminating Windows WDDM Dedicated-to-Shared PCIe spillover (`-54%` un-graphed `32K` decode time) while keeping **100% of experts (`10,240/10,240`) in VRAM** through 128K context.
2. **Native RDNA4 INT8 & FP8-KV WMMA Prefill (`q4_main.cpp`, `qsa_prompt_attn.cu`, `q4_moe_i8_*.inc`, `q4_hc.cu`, `q4_gemv.cu`):**
   - Defaults `STRATA_HIP_WMMA=auto` + `STRATA_HIP_WMMA_MIN_Q=1024` so `1024`-token prefill chunks use RDNA4 matrix cores while short prompts (`<1024`) and small MTP verify windows (`n_q=2..16`) use the exact FP32 summation path for deterministic greedy parity.
   - Adds native `bool FP8_KV` support + 1-cycle RDNA4 `__builtin_amdgcn_cvt_pk_f32_fp8` decoding inside `prompt_attn_wmma_body` (`STRATA_HIP_WMMA_FP8=1`) plus RDNA4 `wmma_f32_16x16x16_fp8_fp8_w32_gfx12` prompt attention (`STRATA_Q4_ATTN_FP8_WMMA=1`, `32K fp8` mean KLD `0.003282`, `100%` top-1 match).
   - Adds RDNA4 `wmma_i32_16x16x32_iu8_w32_gfx12` (`STRATA_Q4_WMMA32=1`), wire-direct `k_i8_dir_wire` (`STRATA_Q4_PF_I8_WIRE=1`), fused `hc_norm_rot` (`N>=16, D=2048`), activation-slice reuse across projections, and exact-FP32 `rows<=4` `hw.inject` (`STRATA_Q4_ROWS4=1`, saving `~0.8 s` on 32K prefill).
3. **Native RDNA4 `Q8_1` `sdot4` (`v_dot4_i32_iu8`) Decode & In-Place Planar `S8_K` Trunk (`q4_gemv.cu`, `q4_hc.cu`, `q4_model.cu`, `q4_mixers_fn.cu`, `q4_engine.cu`):**
   - Stores dense trunk weights in-place in planar `S8_K` (`STRATA_Q4_TRUNK_QBITS=8` default for `rx9070-wddm`: `1.66 GiB` trunk vs `1.62 GiB` file-form, zero duplicate copy) with precomputed FP32 group scales and fused planar `S8_K` `Q8_1` `sdot4` kernels (`gemv_s8p_q8`, `gemv2_swiglu_s8p_q8`, `hc_read_fused_pq8`) alongside file-form fallback (`STRATA_Q4_TRUNK_QBITS=0`, `STRATA_Q4_DECODE_Q8=1`).
   - Preserves mathematically lossless `S8_K` weights while clearing strict quality gates vs stock FP32/baseline (**`mean KLD = 0.006086`** on `32K fp8`, **`mean KLD = 0.010789`** on `p512`, **`100.00%` top-1 match**, and **`3/3 IDENTICAL`** Plain vs MTP `K=2`).
4. **Planar Q4 `lm_head` + Pinned `S8_K` Rescore & `Q8_0` MTP Draft (`q4_gemv.cu`, `q4_model.cu`, `q4_engine.cu`, `q4_mtp.cu`):**
   - Quantizes `lm_head.weight` (`[248320, 2048]`, `496 MiB` `S8_K`) at load time into a compact planar 4-bit Q4 table (`258 MiB`), scores all `248,320` rows via `sdot4`, and rescores top-512 candidates in pinned zero-copy host `S8_K` (`STRATA_Q4_HEAD_Q4=1` + `STRATA_Q4_HOST_HEAD=1`, `-238 MiB` net VRAM).
   - Quantizes all 19 2D MTP drafter tensors at load from FP32 (`203 MiB`) to `Q8_0` (`53 MiB`, **net `-150 MiB` VRAM**, `STRATA_Q4_MTP_WQUANT=1`) and skips redundant host-PCIe MTP rescoring (`STRATA_Q4_MTP_RESCORE=0` default), lifting 128K MTP `K=2` decode to **`180.30 tok/s`**.
5. **Windows Clang 22 HIP Build & Tight MoE Grid Fixes (`q4_elastic.cu`, `q4_moe.cu`):**
   - Fixes the Windows Clang 22 + MSVC 14.50 duplicate `std::min<int64_t>` ABI mangling symbol in `q4_elastic.cu` and bounds grouped MoE `max_tiles` by pair count `P` in `q4_moe.cu`.

## Measured Benchmarks (`Qwen4-35B-A3B-Compact.strata`, RX 9070 XT 16 GB, Windows WDDM)

Full multi-tab benchmark workbook (Summary, Qwen4 Phases 1–7, and Inkling 2 Mini Steps 1–12f): **[Strata RX 9070 XT Benchmarks (Google Sheets)](https://docs.google.com/spreadsheets/d/1Kzw05W9CVT5hSkCHCZUhle--FZLwwCRsfWuQuAlkYhE/edit)**.

Measured with zero manual `STRATA_Q4_*` overrides (`--spec 2 --gen 64`, `128K` `--gen 128`; **Baseline** = upstream `209be8e61` with `GRAPH=1`, `ONE_STREAM=1`, `--kv int8`, stock `1.44 GiB` packed S8 & reserve). All Plain vs MTP `K=2` greedy runs verify **100% `IDENTICAL`** (`prompts_parity.txt`: `3/3 IDENTICAL`, `113.08` plain / **`153.03 tok/s`** MTP; KLD vs stock: `32K fp8` `mean=0.006086`, `p512` `mean=0.010789`, `100.00%` top-1 match).

| Context | KV Format | Baseline Prefill | Optimized Prefill | Baseline Plain / MTP | Optimized Plain / MTP | Verify / Round |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **512** (`ctx=32K`) | `int8` | 0.44 s | **0.30 s** | 87.2 / 118.8 tps | **111.5 / 186.2 tps** | **13.2 ms** |
| **4096** (`ctx=32K`) | `int8` | 2.89 s | **1.25 s** (2.31×) | 84.0 / 92.4 tps | **119.0 / 177.9 tps** | **13.5 ms** |
| **32K** (`ctx=64K`) | `int8` | 23.90 s | **9.39 s** (2.55×) | 52.5 / 70.2 tps | **114.9 / 204.6 tps** (2.92×) | **13.8 ms** |
| **32K** (`ctx=64K`) | `fp8` | — | **9.01 s** | — | **114.8 / 197.5 tps** | **13.9 ms** |
| **65K** (`ctx=96K`) | `fp8` | 46.29 s | **18.85 s** (2.46×) | 38.5 / 79.7 tps | **110.5 / 179.6 tps** (2.25×) | **14.2 ms** |
| **128K** (`ctx=131K`, `gen=128`) | `fp8` | 124.98 s | **36.74 s** (3.40×) | 35.0 / 72.7 tps | **106.9 / 180.3 tps** (2.48×) | **14.9 ms** |

<sub>100.0% (`10,240/10,240`) of routed experts remain in VRAM with `0` swaps through `128K fp8`. Sampled MTP (`--temp 0.7 --top-p 0.9` at 512) reaches **`111.6` plain (`--spec 0`) / `180.5 tps` MTP** (`verify 13.9 ms/round`).</sub>

## Building & Running `strata-q4-lite` on Windows HIP

```powershell
# Configure & build gfx1201-only (pass -DHIP_PLATFORM=amd on Windows TheRock HIP)
cmake -S engine/src/q4lite -B build-q4lite-hip-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER="<rocm>\lib\llvm\bin\clang.exe" `
  -DCMAKE_CXX_COMPILER="<rocm>\lib\llvm\bin\clang++.exe" `
  -DCMAKE_HIP_COMPILER="<rocm>\lib\llvm\bin\clang++.exe" `
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF `
  -DHIP_PLATFORM=amd -DSTRATA_HIP_ARCHS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 `
  -DCMAKE_EXE_LINKER_FLAGS="<rocm>\lib\llvm\lib\clang\22\lib\windows\clang_rt.builtins-x86_64.lib"
cmake --build build-q4lite-hip-win --target strata-q4-lite
```

```powershell
# Set HIP_VISIBLE_DEVICES="1" if an iGPU occupies ordinal 0; rx9070-wddm profile auto-activates
$env:HIP_VISIBLE_DEVICES = "1"
.\build-q4lite-hip-win\strata-q4-lite.exe `
  --model path\to\Qwen4-35B-A3B-Compact.strata `
  --ple-gguf path\to\Qwen4-35B-A3B-PLE-Q4.gguf `
  --mtp path\to\Qwen4-35B-A3B-MTP.strata --spec 2 `
  --kv fp8 --max-ctx 65536 --device 0 --prompts prompts.txt --gen 64
```

### Runtime Overrides (`rx9070-wddm`)

| Env Var | Auto Default (RX 9070 XT) | Purpose |
| --- | --- | --- |
| `STRATA_Q4_RX9070_WDDM` | `1` (discrete `gfx12` `<= 20 GiB` on Windows) | Master toggle for WDDM defaults (`=0` reverts to upstream) |
| `STRATA_Q4_PACK_MODE` | `0` | `0` off (0.00 GiB), `1` HC-only (0.34 GiB), `2` full (1.44 GiB) |
| `STRATA_Q4_TRUNK_QBITS` | `8` | In-place planar `S8_K` dense trunk (`1.66 GiB`, zero duplicate copy, lossless; `=0` keeps file-form `S8_K`) |
| `STRATA_Q4_WMMA32` / `PF_I8_WIRE` / `ROWS4` | `1` / `1` / `1` | RDNA4 `iu8_k32` WMMA prefill, wire-direct `S8_K`/`S6_K` prefill decode, fast FP32 `rows<=4` `hw.inject` (`=0` disables each) |
| `STRATA_HIP_WMMA` / `STRATA_HIP_WMMA_MIN_Q` | `auto` / `1024` | RDNA4 matrix-core prefill threshold (`n_q >= MIN_Q`) |
| `STRATA_HIP_WMMA_FP8` / `ATTN_FP8_WMMA` | `1` / `1` | Native `cvt_pk_f32_fp8` + FP8 WMMA prompt attention (`=0` reverts to FP32 accumulator) |
| `STRATA_Q4_DECODE_Q8` | `1` | RDNA4 `Q8_1` `sdot4` decode & verify (`S8_K`/`S6_K` trunk, fused HC, routed MoE; `=0` reverts to FP32) |
| `STRATA_Q4_HEAD_Q4` | `1` | Planar Q4 `lm_head` candidate screen (`258 MiB`) + top-512 exact `S8_K` rescore (`=0` keeps full `S8_K` head) |
| `STRATA_Q4_HOST_HEAD` | `1` (with `HEAD_Q4=1`) | Pin full `S8_K` `lm_head` (`496 MiB`) in zero-copy host RAM (`-238 MiB` net VRAM, keeping `100%` experts in VRAM at 128K) |
| `STRATA_Q4_MTP_WQUANT` / `MTP_RESCORE` | `1` / `0` | Quantize 2D MTP weights to `Q8_0` (`-150 MiB` VRAM) and skip redundant host-PCIe MTP rescore (`=0` / `=1` reverts) |

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.28-windows-x64-setup.exe` · `Strata-0.2.28-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

