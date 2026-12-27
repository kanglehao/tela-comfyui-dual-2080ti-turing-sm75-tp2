# TP2 on Dual RTX 2080 Ti (sm75) — Architecture Notes

## Target hardware

Two **RTX 2080 Ti 22GB** (Turing, `sm_75`) linked by NVLink. Each card has 22 GiB VRAM; the TP2 runtime keeps both ranks resident and synchronizes each DiT layer via NVLink AllReduce. Upstream release binaries target `sm_86 / sm_89 / sm_120` only, so a local sm75 build is mandatory (`-DCMAKE_CUDA_ARCHITECTURES=75`).

## TP2 sharding scheme

The TP2 patch adds a two-rank tensor-parallel path to the H3 DiT pipeline:

| Component | Rank 0 | Rank 1 |
|---|---|---|
| Attention heads | 28 | 28 |
| FFN intermediate | 7168 | 7168 |
| Reduction | int32-exact AllReduce over NVLink, chunk = 4096 | — |

Key added/modified source files (see `patches/tp2-sm75.patch`):

- `native/src/models/h3/dit_tp.cpp`, `dit_tp.h` — TP2 DiT graph / launch path, capture hooks, rank coordination.
- `native/src/kernels/linear/tp_reduce.cu`, `tp_reduce.h` — sm75 cross-rank int32-exact reduction kernel (7 warps / 14 half-warps, 4096-element chunks).
- `native/src/models/h3/mgpu.cpp`, `mgpu.h` — two-process/two-GPU NVLink rank bootstrap and communication.
- `native/src/models/h3/dit_capture_hook.inc` — CUDA graph / capture hook integration for the sharded path.
- `native/src/models/h3/{dit.cpp,dit.h,dit_graph.cpp,dit_sampler.cpp,dit_weights.cpp,options.cpp,options.h,pipeline.cpp}`, `native/src/nn/mlp.cpp`, `native/CMakeLists.txt` — local hooks and build wiring.

## sm75 build details

- Upstream CMake default: `set(CMAKE_CUDA_ARCHITECTURES 86 89 120)`. Override with `-DCMAKE_CUDA_ARCHITECTURES=75`.
- Toolchain used for the verified binary: CUDA 13.0.88, g++ 15.2.0, CMake Release + Ninja.
- Every nvcc invocation emits `--generate-code=arch=compute_75,code=[compute_75,sm_75]`; `cuobjdump` on the resulting ELF shows `sm_75` only.
- Runtime dynamic linkage: system `libcudart.so.13` / `libcublasLt.so.13`; RUNPATH is `$ORIGIN` plus the system CUDA lib directory. No build-machine source paths are required at runtime.

## Runtime safety

- All TP2 diagnostic/test hooks are `env`-gated (`TELA_TP_TEST_*`) and **disabled by default**.
- The supplied `scripts/preflight-tp2.sh` validates both GPU UUIDs, free VRAM, DRAM, and strips unauthorized `TELA_*` overrides before launch; `scripts/wait-ready-tp2.sh` confirms `/readyz` 200 and >=5000 MiB allocated on each rank before declaring dual-GPU TP2 active.
- GPU UUID placeholders (`REPLACE_WITH_GPU0_UUID`, `REPLACE_WITH_GPU1_UUID`) must be filled with the actual `nvidia-smi` UUIDs of the two cards.
