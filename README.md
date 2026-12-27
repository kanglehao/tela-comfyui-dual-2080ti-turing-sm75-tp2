# tela TP2 · ComfyUI + Dual RTX 2080 Ti 22GB (Turing sm75) Tensor-Parallel Build

**双 RTX 2080 Ti Turing 架构 sm75 · TP2 双卡张量并行 + ComfyUI 适配版**

A sm75 (Turing) build of the bare-metal MiniMax-H3 inference engine **tela** with **TP2 tensor parallelism across two RTX 2080 Ti 22GB cards over NVLink**. Upstream release binaries ship only `sm_86 / sm_89 / sm_120` fatbins and no multi-GPU tensor parallel path; this project provides the sm75-compiled binary and the incremental TP2 patch for 2× RTX 2080 Ti 22GB (44 GB aggregate VRAM).

> 面向 2018 图灵架构双卡 2080 Ti 22GB 的 sm75 + TP2 适配：官方 release 无 sm_75、无多卡 TP，本仓库给出可复现的编译参数、完整 TP2 补丁与预编译二进制。

## Highlights

- **2× RTX 2080 Ti 22GB (sm75 / Turing)** — every CUDA kernel compiled for `compute_75 / sm_75`; verified with `cuobjdump` ELF arch = `sm_75` only.
- **TP2 = 2-way Tensor Parallel** — DiT attention heads and FFN are sharded across rank0/rank1 (28+28 heads, 7168+7168 FFN), reduced with a custom **int32-exact AllReduce** (`tp_reduce.cu`) over NVLink, chunk = 4096.
- **int8 convrot on sm75** — int8 quantized DiT / text encoder / video VAE decoder tuned for Turing 2080 Ti.
- **C3 numerical validation passed** — 0 mismatch across W1 readback, 1200 block checkpoints, 17 full-tensor SHA256 dumps, 9/9 end-to-end latents, dynamic resolution and 2/3/4-segment extend.
- **1.385×–1.467× faster** than the single-GPU build on the same dual-card machine at identical settings.
- **Runtime-safe** — TP2 hooks are env-gated test-only (all off by default); no host credentials, no media assets, no prompts are included in this repository.

## Why this build

| Item | Upstream tela release | This build |
|---|---|---|
| CUDA arch | `sm_86`, `sm_89`, `sm_120` | `sm_75` (Turing / RTX 2080 Ti) |
| Multi-GPU | single GPU only | TP2 2-way tensor parallel (NVLink) |
| CMAKE_CUDA_ARCHITECTURES | `86 89 120` | `-DCMAKE_CUDA_ARCHITECTURES=75` |
| Cross-rank reduction | — | custom `tp_reduce` int32-exact AllReduce |

## Requirements

- 2× NVIDIA RTX 2080 Ti **22GB** with NVLink (PCIe-only dual card will be much slower on AllReduce)
- Linux x86_64, CUDA 13.0 toolkit (runtime `libcudart.so.13`, `libcublasLt.so.13`), g++ 15.2, CMake + Ninja
- MiniMax-H3 model weights (not included; user-supplied)

## Quick start

### Option A — prebuilt sm75 TP2 binary (Release asset)

Download `tela-tp2-sm75-linux-x86_64.tar.gz` from the Releases page, verify `SHA256SUMS`, and extract:

```bash
tar -xzf tela-tp2-sm75-linux-x86_64.tar.gz
cd tela-tp2-sm75
sha256sum -c SHA256SUMS
./bin/tela --version          # tela 0.5.26 (abi v5), sm75 TP2 build
```

The bundle carries `bin/tela`, `assets/` (tokenizer + act scales) and `presets/` next to the binary so runtime lookup stays self-contained.

### Option B — build from source with TP2 + sm75

1. Check out upstream tela **v0.5.26** source.
2. Apply the incremental patch: `patch -p1 < patches/tp2-sm75.patch`.
3. Configure and build with sm75 explicitly:

```bash
cmake -S native -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
```

CUDA 13.0 emits `--generate-code=arch=compute_75,code=[compute_75,sm_75]` for every translation unit. Verify with `cuobjdump -elf build/tela | grep sm_75`.

## Performance & validation

See [docs/VALIDATION.md](docs/VALIDATION.md) for the full C3 numerical validation summary and measured per-clip timings.

| Resolution (8 s clip, 6 steps, 2× 2080 Ti TP2) | Per-clip wall time | DiT | Peak VRAM / GPU |
|---|---|---|---|
| 704 × 416 | 76–84 s | 63–68 s | ~14.75 GiB |
| 928 × 544 | 149–159 s | 128±3 s | ~15.5 GiB |

## Repository layout

```text
patches/tp2-sm75.patch       incremental TP2 diff against upstream v0.5.26 (10 modified + 7 new source files)
scripts/                     sanitized TP2 preflight / start / wait-ready / verify-release scripts
comfyui/tela_workbench_bridge.py   optional multi-segment ComfyUI bridge node (temp-mux removed)
docs/ARCHITECTURE.md         TP2 sharding, sm75 reduction kernel and build internals
docs/VALIDATION.md           C3 numerical validation and measured performance
LICENSE / THIRD_PARTY_NOTICES.txt  upstream licenses
```

Release assets contain the compiled sm75 TP2 binary bundle (`tela-tp2-sm75-linux-x86_64.tar.gz`).

## Privacy / scope

This repository intentionally contains **no media assets, no generated videos or images, no reference media, no prompts, no model checkpoints, no host IP addresses, no hardware UUIDs, no account names and no credentials**. Hardware UUIDs and local paths in the deployment scripts are replaced with explicit placeholders (`REPLACE_WITH_GPU0_UUID`, `REPLACE_WITH_GPU1_UUID`, `TELA_TP_ENV`) for the adopter to fill in.

## Credits — 致谢原作者

This build stands entirely on the shoulders of **Sfumato AI (ScrapeGraphAI Inc.)** and the original authors of [sfumato-ai/tela](https://github.com/sfumato-ai/tela). The bare-metal C++20/CUDA engine, the int8 convrot kernels, the H3 pipeline and the overall engineering quality all come from upstream; this repository only contributes an incremental sm75 + TP2 patch and deployment notes for dual RTX 2080 Ti 22GB. If you find tela useful, please give the upstream repository your support and a Star as well.

衷心感谢 **Sfumato AI** 与 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) 的原作者团队：没有他们开源这套高质量的 C++20/CUDA 推理引擎，就没有这份双 2080 Ti 的 sm75 / TP2 适配。本仓库只是站在原作之上的增量补丁与使用记录，核心功劳属于原作者。

## A sincere request for a Star — 真诚求个 Star

If this sm75 + TP2 build helps you run MiniMax-H3 on dual RTX 2080 Ti 22GB, I would genuinely appreciate a **Star** on this repository. It makes the project easier for other Turing / sm75 users to discover, and it is the simplest way to tell me that continuing to maintain the patch and share dual-2080-Ti tuning notes is worthwhile. Thank you very much — every Star truly matters.

如果这份适配帮你把双 2080 Ti 跑起来了，恳请你给本仓库点一个 **Star**。这能让更多被 sm80+ 门槛卡住的 2080 Ti 用户搜到它，也是我继续维护补丁、整理双卡调优记录最实在的动力。真心感谢，每一个 Star 都很重要。

## License

Inherits the upstream tela license — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). TP2 incremental patches are provided under the same terms.
