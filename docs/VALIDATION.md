# C3 Validation & Measured Performance

## C3 numerical validation (sm75 TP2 RC0)

| Check | Result |
|---|---|
| W1 GPU readback | 700 tensors per rank, **0 mismatch** (code / scale / norm / AdaLN) |
| Block checkpoints | 4 resolutions × 6 evals × 50 blocks × 3-way (G1, rank0, rank1) = **1200 checkpoints, 0 mismatch** |
| Full tensor dumps | 17 samples SHA256 byte-identical; NaN/Inf = 0 |
| End-to-end | 704×416 9/9 latent hashes 0 mismatch; decoded video & audio identical; 10× deterministic identical |
| Dynamic resolution | 10/10 pass; 1600×896 → 704×416 VRAM returns to 15002 / 10956 MiB |
| Extend 2/3/4 segments | 27 latent checkpoint hashes 0 mismatch; 3 MP4 SHA256 identical |
| P8 diagnostics | X1–X7 all pass (explicit unsupported-option rejection, watchdog rc=70, recovery pass) |
| Performance | **1.385×–1.467× faster** than single-GPU builds at identical settings; repeatability wall-clock delta ≤ 0.002 s |
| VRAM | 4 resolutions full-process peaks below effective limit; 1600×896 rank0 peak 18633.81 MiB |

## Production clip timings (6 steps, 8 s clip, dual 2080 Ti TP2)

| Resolution | Per-clip total | DiT | VAE decode | Encode | Peak VRAM / GPU |
|---|---|---|---|---|---|
| 704 × 416 | 76–84 s | 63–68 s | 8.6 s | 4.1–7.1 s | ~14.75 GiB |
| 928 × 544 | 149–159 s | 128±3 s | 16.3–16.5 s | 4.3–9.5 s | ~15.5 GiB |

GPU utilization during DiT is ~100% on rank0 and ~94% on rank1, temperature 68–75 °C under the 250 W power cap, no Xid errors, and no VRAM growth across repeated clips (peak_vram stable within 0.03 GiB).

Reproduce the binary identity with `sha256sum -c SHA256SUMS` inside the extracted release asset. Binary SHA256: `6d8dff8708d834b8e59d288dc0b0968b925eb950c05d51da64bda89c0a43eaef` (71,829,352 bytes).
