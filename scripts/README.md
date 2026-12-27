# Deployment scripts (sanitized)

These are adapted from the production dual-2080-Ti TP2 deployment for public reuse. Host-specific identifiers were removed:

- `REPLACE_WITH_GPU0_UUID` / `REPLACE_WITH_GPU1_UUID` — replace with the UUIDs reported by `nvidia-smi --query-gpu=index,uuid --format=csv,noheader`.
- `TELA_TP_ENV` — optional override for the environment file path (default `/opt/tela-tp/etc/tp2.env`).
- `HOME` — no longer hardcodes a system account; uses `${HOME:-/tmp}`.

| Script | Purpose |
|---|---|
| `preflight-tp2.sh` | Verify both GPU UUIDs, free VRAM, DRAM and launch preconditions |
| `start-tp2.sh` | Start the TP2 engine with a clean `env -i` allowlist |
| `wait-ready-tp2.sh` | systemd `ExecStartPost` gate: `/readyz` 200 + ≥5000 MiB on each GPU rank |
| `verify-release.sh` | Verify release manifest / SHA256SUMS |

No credentials, media assets, prompts, hardware UUIDs, LAN addresses or personal paths are present.
