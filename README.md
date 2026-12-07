# Strata-9070XT (`inkling` — Default Branch) — Inkling 2 Mini on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4)

An optimization branch of [Strata](https://github.com/Niko1221/Strata) (`main` @ `209be8e61`, `v0.2.28` / `strata-inkling` `0.1.74`, MIT License) built for **`strata-inkling`** running `Inkling-2-Mini-SQ-10.strata` on the **16 GB AMD Radeon RX 9070 XT** (`gfx1201`, 640 GB/s GDDR6, Windows WDDM) up to full **128K context** with **DFlash 2** speculative decoding.

> **Qwen4-35B-A3B branch:** [`qwen4`](https://github.com/R0sso-Corsa/Strata-9070XT/tree/qwen4) · **Full Benchmarks:** [Google Sheet (Qwen4 Phases 1–6 & Inkling Steps 1–12f)](https://docs.google.com/spreadsheets/d/1Kzw05W9CVT5hSkCHCZUhle--FZLwwCRsfWuQuAlkYhE/edit) · **Full diff vs upstream base:** [compare `209be8e61...inkling`](https://github.com/R0sso-Corsa/Strata-9070XT/compare/209be8e61...inkling)

## One-Click Auto-Patcher (Windows)

Already have **Strata Desktop / Terminal (`v0.2.28`)** installed? Run the PowerShell patcher to choose which model engine to optimize (**Inkling 2 Mini**, **Qwen4-35B-A3B**, or **Both**):

```powershell
# Interactive menu (choose Inkling 2 Mini, Qwen4-35B-A3B, Both, Status, or Uninstall)
irm https://github.com/R0sso-Corsa/Strata-9070XT/releases/latest/download/Patch-Strata9070XT.ps1 | iex
```

Or download `Patch-Strata9070XT.ps1` + `Install-Strata9070XT.cmd` from [Releases](https://github.com/R0sso-Corsa/Strata-9070XT/releases/latest) (or [`patcher/`](patcher/)) and double-click `Install-Strata9070XT.cmd`, or automate via flags:

```powershell
.\patcher\Patch-Strata9070XT.ps1 -Model Inkling     # Inkling 2 Mini only
.\patcher\Patch-Strata9070XT.ps1 -Model Qwen4       # Qwen4-35B-A3B only
.\patcher\Patch-Strata9070XT.ps1 -Model Both        # Both engines
.\patcher\Patch-Strata9070XT.ps1 -Status            # Check active patched/official packages
.\patcher\Patch-Strata9070XT.ps1 -Uninstall         # Restore untouched official signed Strata engines
```

<sub>The patcher creates a `-local` sibling engine package with verified SHA-256 hashes and pins it in `shapes\<shape>\.updates\state.json`, leaving your official signed Strata packages intact for instant rollback. Both engines auto-enable RX 9070 XT optimizations when launched from Strata Desktop (no manual environment variables needed).</sub>

## Available Versions & How to Get Them

This repository keeps separate optimized branches per model family (`03bb4f48b` history merged through `209be8e61` `v0.2.28`):

| Branch | Model / Engine | Upstream Base | Highlights |
| --- | --- | --- | --- |
| **`inkling`** *(default)* | **`Inkling-2-Mini-SQ-10`** (`strata-inkling`) | `209be8e61` (`v0.2.28`) | WDDM residency, zero-LDS `sdot4` MoE across 24/24 layers, native FP8 WMMA global prefill & decode attention, DFlash 2 up to 128K (`118.1` plain / `198.2` DF2 tok/s) |
| **[`qwen4`](https://github.com/R0sso-Corsa/Strata-9070XT/tree/qwen4)** | **`Qwen4-35B-A3B-Compact`** (`strata-q4-lite`) | `209be8e61` | Zero-config RX 9070 XT WDDM profile, native INT8 & FP8-KV WMMA prefill, RDNA4 `Q8_1` `sdot4` decode & verify, Q4 `lm_head` screen + pinned host `S8_K` rescore (`107.2` plain / `185.1` MTP tok/s, 100% experts in VRAM at 128K) |

```powershell
# Fresh clone — Inkling 2 Mini (default branch)
git clone https://github.com/R0sso-Corsa/Strata-9070XT.git Strata-inkling

# Fresh clone — Qwen4-35B-A3B-Compact (final Phase 6 build)
git clone -b qwen4 https://github.com/R0sso-Corsa/Strata-9070XT.git Strata-qwen4

# Or switch inside an existing clone
git fetch origin
git checkout qwen4      # switch to Qwen4 build
git checkout inkling    # switch back to Inkling 2 Mini build
```

*(Experimental intermediate branches are kept in a separate private repository.)*

## Why This Project Exists

Upstream Strata's fast RDNA4 path (`STRATA_INK_R9700`) gates on `>= 28 GiB` VRAM and `"R9700"` in the GPU name. On a 16 GB RX 9070 XT under Windows WDDM (~11.5–11.8 GiB usable per-process Dedicated VRAM before VidMm spills allocations across PCIe into Shared RAM), `Inkling-2-Mini-SQ-10` (~8.60 GB experts) previously:
- Fell back to slower generic HIP kernels (`~70–75 tok/s` short context, `~24–34 tok/s` at 32K–65K).
- Used LDS/shuffle-heavy `S2_K` / `S3_K` dequantization and scalar MoE paths on mixed layers.
- Recomputed FP16 dequantized attention in split-KV decode and prefill rather than native RDNA4 FP8 WMMA.
- Triggered synchronous mid-prefill KV pool reallocations and WDDM Dedicated-to-Shared PCIe spillover past 32K–64K context.

## How It Works

### 1. Auto-Enabled 16 GB `gfx1201` Hardware Gate (`ink_hip_r9700_cfg.hpp`)
- Auto-activates on verified RX 9070 / RX 9070 XT cards (`STRATA_INK_RX9070=1` default, `device_is_verified_rx9070`: discrete `gfx1201`, `>= 24` WGPs/CUs, `>= 12 GiB` VRAM; set `STRATA_INK_RX9070=0` to disable), leaving all other GPUs completely untouched.
- Enables the VRAM-lean RDNA4 fast stack (`q8_trunk`, `fused_rel_attn`, `gqa4_attn`, `kcoal_moe`, `q4_screen`, `df2_fast`, `sk_q8_moe`, `cand_rows`) while keeping redundant shadow weight buffers (`fp8_trunk`, `fp8_moe`) disabled.

### 2. WDDM-Aware 16 GB VRAM Residency & Pre-Grow-Aware Prefill (`ink_hip_backend.hip.cpp`, `ink_hip_r9700_state.hpp`)
- **Shadow buffer elimination:** Deletes `1.61 GiB` `sc_rel_bias_` via fused relative-position attention and frees BF16 trunk weights immediately after building the `Q8_g32` trunk.
- **Selective host-mapping:** Maps cold lookup tables into pinned host memory — `model.llm.embed.weight` (`-442.5 MiB`) and `PromptCkpt` KV (`-122.3 MiB`) by default, plus optional `STRATA_INK_RX9070_HOST_UNEMBED=1` (`-341.6 MiB` for greedy `temp=0` low-VRAM runs; kept in GDDR6 VRAM by default so `temp > 0` full-vocab sampling avoids PCIe streaming).
- **Pre-grown global FP8 KV pools:** Pre-grows global FP8 KV pools upfront up to `2048` pages (`128K` tokens, `1536 MiB` headroom guard, `grow_step=128`) to prevent synchronous mid-prefill reallocation spikes and WDDM PCIe fragmentation/eviction.
- **Pre-grow-aware chunk scheduling:** `rx9070_stepdown_pos()` keeps `CHUNK=2048` prefill active across the entire prompt whenever pre-grown global KV already covers the context, then `shrink_prefill_scratch_to(kTreeMaxM)` releases prefill scratch (`2048 -> 16`) before decode begins.

### 3. Zero-LDS RDNA4 `sdot4_i32` MoE Across All 24/24 Layers (`ink_hip_r9700_v2.hip.h`, `ink_hip_codecs.hip.h`)
- Unlocks native `S2_K`, `S3_K`, and per-expert `SF4` fast paths across all **24/24** MoE layers of `SQ-10` (removing the FP16 LUT fallback on the 8 mixed `S_K+SF4` layers).
- **Single-token & small-batch decode (`B=1..4`):** `k_r9700_moe_direct_w13_sk_q8` + `k_r9700_moe_direct_w2_sk_fused_256cta` eliminate LDS LUTs and warp shuffles via pure-VALU `{0,8,4,12}` activation byte permutation (`perm_u4_08412`, `unpack_s2_16_08412`, `unpack_s3_16_08412`) and aligned 32-bit superblock loads.
- **Batched decode & tree verify (`B=2..8`, `--parallel` & DFlash 2):** K-coalesced active-expert kernels (`k_r9700_moe_active_{w13,w2}_kcoal_sk<2|4|8>`) plus fused `k_r9700_moe_reduce_shortconv4_tree_post` stream each unique active expert's weights once per batch.

### 4. Native `gfx1201` 389-TFLOPS FP8 WMMA Global Attention (`ink_hip_r9700_v2.hip.h`, `ink_hip_backend.hip.cpp`)
- **Vectorized FP8 unpack:** Uses RDNA4 `v_cvt_pk_f32_fp8` (`fp8x4_kv_to_f4`) and page-uniform wide `uint4` loads on short/fallback attention paths.
- **Global Prefill (`pos >= 2048`):** `k_r9700_flash_gqa4_prefill_fp8_wmma` executes native `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` directly on raw `uint4` FP8 KV pages with `v_scales`-folded FP8 softmax.
- **Global Decode & Tree Verify (`>=16K` Plain / `>=2K` DFlash 2):** `k_r9700_flash_gqa4_wmma16_fp8_part<IS_TREE, GQA, BM_Q>` fits in `16,320 B <= 16,384 B` LDS for **4 CTAs/WGP** (2× occupancy), overlaps V global prefetch before `Q·K^T`, transposes V in-register (`__shfl_xor` + `v_perm_b32`), and scales up to **64 KV splits** at `>=48K` (`~6.0 ms` `attn` at `128K`, ~80–85% of the RX 9070 XT's 640 GB/s GDDR6 bandwidth roofline).

### 5. Low-Overhead Decode & DFlash 2 Speculative Decoding (`ink_hip_backend.hip.cpp`)
- `prefers_candidate_rows()` keeps `Q4_g32` screen + top-128 candidate rescoring on GPU at `B=1`, eliminating 200K FP32 D2H logits copies (`+15–21%` plain greedy decode).
- Paired with `dflash2.safetensors` (`M=8` verify cap at long context, 64-split global verify) to sustain **150–198 tok/s** greedy from 4K to 128K context, and `df2_spec_step_sampled_r9700()` (`supports_sampled_spec()`) runs on-GPU lossless stochastic tree verification (`temp > 0`) for fast Web UI chat without copying 200K logits to the CPU.

## Measured Benchmarks (`Inkling-2-Mini-SQ-10.strata`, RX 9070 XT 16 GB, Windows WDDM)

Full multi-tab benchmark workbook (Summary, Qwen4 Phases 1–6, and Inkling 2 Mini Steps 1–12f): **[Strata RX 9070 XT Benchmarks (Google Sheets)](https://docs.google.com/spreadsheets/d/1Kzw05W9CVT5hSkCHCZUhle--FZLwwCRsfWuQuAlkYhE/edit)**.

Both builds measured on the same RX 9070 XT (Windows WDDM) with `--kv fp8 --gen 128`. **Upstream** = unmodified `main` @ `03bb4f48b` (default settings). **Optimized** = commit `8f684a77b` with `--fast-kernels`. Speedups are vs upstream in the same mode.

| Context | Upstream Plain Prefill | Optimized Plain Prefill | Upstream Plain Decode | Optimized Plain Decode | Upstream DFlash 2 Decode | Optimized DFlash 2 Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **512** (`ctx=32K`) | 1,754.6 ppts (0.29s) | 2,009.2 ppts (0.25s, 1.15×) | 73.5 tps | **118.1 tps** (1.61×) | 73.5 tps | **134.5 tps** (1.83×) |
| **4K** (`ctx=32K`) | 2,300.4 ppts (1.78s) | 3,591.4 ppts (1.14s, 1.56×) | 73.0 tps | **113.8 tps** (1.56×) | 72.0 tps | **198.2 tps** (2.75×) |
| **16K** (`ctx=32K`) | 2,169.6 ppts (7.55s) | 3,607.4 ppts (4.54s, 1.66×) | 64.9 tps | **111.6 tps** (1.72×) | 64.9 tps | **157.9 tps** (2.43×) |
| **32K** (`ctx=64K`) | 1,923.6 ppts (17.03s) | 3,377.8 ppts (9.70s, 1.76×) | 58.1 tps | **106.0 tps** (1.82×) | 57.4 tps | **187.8 tps** (3.27×) |
| **65K** (`ctx=96K`) | 1,557.6 ppts (42.07s) | 2,925.6 ppts (22.40s, 1.88×) | 36.6 tps | **97.2 tps** (2.66×) | 35.5 tps | **152.9 tps** (4.31×) |
| **128K** (`ctx=128K`) | 964.7 ppts (132.68s) | 2,329.8 ppts (54.94s, 2.42×) | 24.6 tps | **84.7 tps** (3.44×) | 22.9 tps | **151.8 tps** (6.63×) |

<sub>Upstream loads the DFlash 2 drafter (`dflash2.safetensors`) but gives no speedup on a 16 GB RX 9070 XT, so its DFlash 2 decode matches its plain decode. Optimized DFlash 2 prefill: 2,222.7 / 3,678.4 / 3,614.3 / 3,365.3 / 2,896.6 / 2,318.1 ppts at 512 / 4K / 16K / 32K / 65K / 128K (upstream: 1,558.5 / 2,259.9 / 2,131.7 / 1,894.9 / 1,541.8 / 929.0). `--parallel 4` at 512: 311.5 tps aggregate optimized.</sub>

**Verification gates (`8f684a77b`):** `--selfcheck` PASS · `ref32` Mean KLD `0.003165` (`96.77%` Top-1, `PPL 6.202`) · `ref512` KLD `0.000000` (`100%`) · `ref2048` KLD `0.000074` (`100%`) · `--spec-check 64` (`ref32`, `2K`) & `--spec-check 32` (`16K`) `identical`.

## Building & Running on RX 9070 XT (Windows HIP / ROCm)

### Build `strata-inkling` (`gfx1201`)

```powershell
cmake -S engine/src/inkling2 -B build-inkling-hip-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF `
  -DSTRATA_HIP_ARCHS=gfx1201 `
  -DSTRATA_ROCM_PATH=<path-to-rocm-sdk>
cmake --build build-inkling-hip-win --target strata-inkling
```

### Run / Benchmark

```powershell
# Set HIP_VISIBLE_DEVICES="1" if an integrated GPU occupies ordinal 0
$env:HIP_VISIBLE_DEVICES = "1"
$env:STRATA_INK_RX9070 = "1"
$env:STRATA_INK_FAST_KERNELS = "1"

.\build-inkling-hip-win\strata-inkling.exe --selfcheck `
  -m path\to\Inkling-2-Mini-SQ-10.strata `
  --max-context 131072 --kv fp8 --fast-kernels

.\build-inkling-hip-win\strata-inkling.exe --bench --prompt 32768 --gen 128 `
  -m path\to\Inkling-2-Mini-SQ-10.strata `
  --max-context 131072 --kv fp8 --fast-kernels --draft auto
```

### Key Runtime Toggles

| Env Var | Default (`RX9070=1`) | Purpose |
| --- | --- | --- |
| `STRATA_INK_RX9070` | `0` (opt-in) | Master gate for 16 GB `gfx1201` RX 9070 / RX 9070 XT optimizations |
| `STRATA_INK_R9700_EXACT` | `0` | Lossless mode (bit-identical to baseline `RX9070=0`) |
| `STRATA_INK_R9700_FP8_PF_ATTN` | `1` | Native FP8 WMMA global prefill FlashAttention (`pos >= 2048`) |
| `STRATA_INK_R9700_FP8_DEC_ATTN` | `1` | Native FP8 WMMA global decode (`>=16K`) and tree-verify (`>=2K`) |
| `STRATA_INK_R9700_DF2_SAMPLED` | `1` | On-GPU lossless stochastic DFlash 2 tree verify (`temperature > 0`) |
| `STRATA_INK_RX9070_HOST_UNEMBED` | `0` (opt-in) | Opt-in host-map `unembed.weight` (`-341.6 MiB` VRAM for greedy low-VRAM; `0` keeps it in GDDR6 for `temp > 0` sampling) |
| `STRATA_INK_RX9070_KV_PREGROW_MAX_PAGES` | `2048` | Pre-grow global FP8 KV pages upfront (`2048` pages = 128K tokens) |
| `STRATA_INK_R9700_Q6_TRUNK` | `0` (opt-in) | Optional Q6 trunk quantization (`~+4–5 tps` short decode, `+493 MiB` VRAM) |

## Modified Files vs Upstream `main`

- [`engine/src/inkling2/hip/ink_hip_r9700_cfg.hpp`](engine/src/inkling2/hip/ink_hip_r9700_cfg.hpp) — `rx9070_16g` hardware verification and feature defaults
- [`engine/src/inkling2/hip/ink_hip_r9700_state.hpp`](engine/src/inkling2/hip/ink_hip_r9700_state.hpp) — R9700/RX9070 scratch & prefill state sizing
- [`engine/src/inkling2/hip/ink_hip_r9700_v2.hip.h`](engine/src/inkling2/hip/ink_hip_r9700_v2.hip.h) — Zero-LDS `{0,8,4,12}` `S2_K`/`S3_K`/`SF4` MoE, `kcoal_sk`, and native FP8 WMMA prefill/decode/verify FlashAttention kernels
- [`engine/src/inkling2/hip/ink_hip_codecs.hip.h`](engine/src/inkling2/hip/ink_hip_codecs.hip.h) — Lossless FP16 LUTs and `BM=128` (`m_tiles=8`) prefill LUT helpers
- [`engine/src/inkling2/hip/ink_hip_backend.hip.cpp`](engine/src/inkling2/hip/ink_hip_backend.hip.cpp) — Dispatch logic, WDDM KV pre-grow/headroom guards, host-mapped embed/unembed/ckpt, `prefers_candidate_rows()`, and adaptive scratch shrink

---

<sub>Original upstream **Strata** documentation follows below.</sub>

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

