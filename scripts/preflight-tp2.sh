#!/bin/bash
# Tela 统一入口启动前预检（systemd ExecStartPre；preset=TELA_PRESET: tp2|single|exp）
#   tp2    : /opt/tela-tp/current/bin/tela（RC0 双卡张量并行，受 B11 显存守护）
#   single : /opt/tela/bin/tela（单卡原版，仅 GPU0）
#   exp    : /opt/tela-exp/bin/tela（双卡分片驻留实验版）
# 三预设统一监听 0.0.0.0:8194。
# --static : 仅离线校验二进制 / 环境白名单 / 模型路径，不触碰 GPU（安装期使用）
# 无参数   : 额外执行运行期资源门禁（GPU 容量、空闲显存、端口、主机资源）
set -euo pipefail
BASE=/opt/tela-tp
MODE=full
[ "${1:-}" = "--static" ] && MODE=static
PRESET="${TELA_PRESET:-tp2}"
EXPECT_RC0=6d8dff8708d834b8e59d288dc0b0968b925eb950c05d51da64bda89c0a43eaef
EXPECT_SINGLE=69299df971c517e2ff6a421517278bd90fb455a1f0c736ff84b69f85262adbd3
EXPECT_EXP=5605215e92ef90ae368c7d2f0d43e73c35315a4ef4403ac4d3a2a6367ca861ae
UUID0=REPLACE_WITH_GPU0_UUID
UUID1=REPLACE_WITH_GPU1_UUID
fail(){ echo "[tela-tp2][preflight][FAIL] $*" >&2; exit 1; }
warn(){ echo "[tela-tp2][preflight][WARN] $*" >&2; }
case "$PRESET" in tp2|single|exp) : ;; *) fail "invalid TELA_PRESET='$PRESET' (expect tp2|single|exp)" ;; esac

# ---- 1. 二进制（按预设固定路径 + 固定 sha256） ----
if [ "$PRESET" = "tp2" ]; then
  REL=$(readlink -f "$BASE/current")
  BIN="$REL/bin/tela"
  [ -x "$BIN" ] || fail "release binary missing: $BIN"
  ACTUAL=$(sha256sum "$BIN" | awk '{print $1}')
  [ "$ACTUAL" = "$EXPECT_RC0" ] || fail "binary sha256 mismatch actual=$ACTUAL expect=$EXPECT_RC0"
  M=$(python3 - "$REL/manifest/release.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["binary"]["sha256"])
PY
)
  [ "$M" = "$ACTUAL" ] || fail "release.json binary sha mismatch: $M"
  [ -f "$REL/assets/qwen2-tokenizer/vocab.json" ] || fail "release assets missing"
  [ -f "$REL/presets/recipes.json" ] || fail "release presets missing"
elif [ "$PRESET" = "single" ]; then
  BIN=/opt/tela/bin/tela
  [ -x "$BIN" ] || fail "single binary missing: $BIN"
  ACTUAL=$(sha256sum "$BIN" | awk '{print $1}')
  [ "$ACTUAL" = "$EXPECT_SINGLE" ] || fail "single binary sha256 mismatch actual=$ACTUAL expect=$EXPECT_SINGLE"
else
  BIN=/opt/tela-exp/bin/tela
  [ -x "$BIN" ] || fail "exp binary missing: $BIN"
  ACTUAL=$(sha256sum "$BIN" | awk '{print $1}')
  [ "$ACTUAL" = "$EXPECT_EXP" ] || fail "exp binary sha256 mismatch actual=$ACTUAL expect=$EXPECT_EXP"
fi

# ---- 2. 环境变量白名单（任何未列入白名单的 TELA_* 都视为污染） ----
ALLOWED="TELA_MODELS COMFYUI_MODELS TELA_LISTEN TELA_DEVICE TELA_CHECKPOINT TELA_TEXT_ENCODER TELA_VIDEO_VAE TELA_AUDIO_VAE TELA_LORA CUDA_VISIBLE_DEVICES TMPDIR TELA_TP_ENABLE TELA_TP_MODE TELA_TP_W1_VERIFY TELA_TP_BLOCK_TIMEOUT_MS TELA_PRESET"
is_allowed(){ for a in $ALLOWED; do [ "$a" = "$1" ] && return 0; done; return 1; }
for k in $(compgen -e | grep -E '^(TELA_|COMFYUI_|CUDA_VISIBLE_DEVICES$|TMPDIR$)' || true); do
  is_allowed "$k" || fail "non-whitelisted environment variable present: $k"
done
REQ="TELA_MODELS COMFYUI_MODELS TELA_LISTEN TELA_DEVICE TELA_CHECKPOINT TELA_TEXT_ENCODER TELA_VIDEO_VAE TELA_AUDIO_VAE TELA_LORA TMPDIR TELA_PRESET"
if [ "$PRESET" = "tp2" ]; then
  REQ="$REQ CUDA_VISIBLE_DEVICES TELA_TP_ENABLE TELA_TP_MODE TELA_TP_W1_VERIFY TELA_TP_BLOCK_TIMEOUT_MS"
fi
for k in $REQ; do
  [ -n "${!k:-}" ] || fail "required env missing or empty: $k"
done
if [ "$PRESET" = "tp2" ]; then
  [ "$TELA_TP_ENABLE" = "1" ] || fail "TELA_TP_ENABLE must be 1 (got '$TELA_TP_ENABLE')"
  case "$TELA_TP_MODE" in 2|performance) : ;; *) fail "TELA_TP_MODE must be 2/performance (got '$TELA_TP_MODE')" ;; esac
  [ "$TELA_TP_W1_VERIFY" = "0" ] || fail "TELA_TP_W1_VERIFY must be explicitly 0 (got '$TELA_TP_W1_VERIFY'; unset defaults to true)"
  case "$TELA_TP_BLOCK_TIMEOUT_MS" in ''|*[!0-9]*) fail "TELA_TP_BLOCK_TIMEOUT_MS not an integer: '$TELA_TP_BLOCK_TIMEOUT_MS'" ;; esac
  [ "$TELA_TP_BLOCK_TIMEOUT_MS" -gt 0 ] || fail "TELA_TP_BLOCK_TIMEOUT_MS must be > 0"
  [ "$CUDA_VISIBLE_DEVICES" = "0,1" ] || fail "CUDA_VISIBLE_DEVICES must be 0,1 (R01 mapping, got '$CUDA_VISIBLE_DEVICES')"
fi
[ "$TELA_LORA" = "none" ] || fail "TELA_LORA must be none (got '$TELA_LORA')"
[ "$TELA_LISTEN" = "0.0.0.0:8194" ] || fail "TELA_LISTEN must be 0.0.0.0:8194 (got '$TELA_LISTEN')"
[ "$TELA_DEVICE" = "0" ] || fail "TELA_DEVICE must be 0"

# ---- 3. 模型只读路径 ----
[ -L "$BASE/models" ] || fail "$BASE/models is not a symlink to shared models"
MREAL=$(readlink -f "$BASE/models")
[ "$MREAL" = "/opt/tela/models" ] || fail "$BASE/models -> $MREAL (expect /opt/tela/models)"
[ -r "$MREAL/diffusion_models/$TELA_CHECKPOINT" ] || fail "checkpoint not readable: $TELA_CHECKPOINT"
[ -r "$MREAL/text_encoders/$TELA_TEXT_ENCODER" ] || fail "text encoder not readable: $TELA_TEXT_ENCODER"
[ -r "$MREAL/vae/$TELA_VIDEO_VAE" ] || fail "video vae not readable: $TELA_VIDEO_VAE"
[ -r "$MREAL/vae/$TELA_AUDIO_VAE" ] || fail "audio vae not readable: $TELA_AUDIO_VAE"
[ -d "$TMPDIR" ] && [ -w "$TMPDIR" ] || fail "TMPDIR not writable: $TMPDIR"

# ---- 4. 可审计启动横幅 ----
echo "[tela-tp2][preflight] preset=$PRESET binary=$BIN binary_sha256=$ACTUAL binary_bytes=$(stat -c %s "$BIN")"
if [ "$PRESET" = "tp2" ]; then
  echo "[tela-tp2][preflight] release=$(basename "$REL") release_dir=$REL"
  echo "[tela-tp2][preflight] tp_enabled=1 tp_world_size=2 tp_mode=performance(2) w1_verify=false heads=28+28 ffn=7168+7168 reduction=int32_exact chunk=4096"
  echo "[tela-tp2][preflight] diagnostic_hooks=false fault_injection=false digest=false latent_dump=false w1_out=false perf_out=false mem_out=false"
elif [ "$PRESET" = "single" ]; then
  echo "[tela-tp2][preflight] single_preset device=0 (only GPU0) listen=0.0.0.0:8194 b11_guard=not_applicable"
else
  echo "[tela-tp2][preflight] exp_preset device=0 device2=1 split_block=25 listen=0.0.0.0:8194 b11_guard=not_applicable"
fi
echo "[tela-tp2][preflight] env_whitelist=ok forbidden_TELA_vars=absent models=$MREAL (read-only shared)"

if [ "$MODE" = "static" ]; then
  echo "[tela-tp2][preflight] OK mode=static preset=$PRESET gpu_checks=skipped"
  exit 0
fi

# ---- 5. 运行期资源门禁 ----
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found"
GPUINFO=$(nvidia-smi --query-gpu=index,uuid,memory.total,memory.free --format=csv,noheader,nounits) || fail "nvidia-smi query failed"
while IFS= read -r line; do echo "[tela-tp2][preflight] gpu: $line"; done <<< "$GPUINFO"
N=$(printf '%s\n' "$GPUINFO" | grep -c . || true)
[ "$N" -eq 2 ] || fail "expected 2 GPUs, got $N"
U0=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==0{print $2}')
U1=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==1{print $2}')
[ "$U0" = "$UUID0" ] || fail "GPU0 uuid mismatch: $U0"
[ "$U1" = "$UUID1" ] || fail "GPU1 uuid mismatch: $U1"
T0=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==0{print $3}')
T1=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==1{print $3}')
[ "$T0" -eq 22528 ] && [ "$T1" -eq 22528 ] || fail "memory.total changed: $T0/$T1 MiB (expect 22528/22528)"
F0=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==0{print $4}')
F1=$(printf '%s\n' "$GPUINFO" | awk -F', ' '$1==1{print $4}')
# 冷启动门禁（各预设独立预算，按 2026-12-27 实测峰值留余量）：
#   tp2    : rank0 18634 / rank1 14659 MiB（实测全进程峰值）
#   single : GPU0 预算 21600 MiB（实测稳态 19864、704x416 48 帧渲染峰值 21100 MiB）；不使用 GPU1
#   exp    : GPU0 预算 21600 / GPU1 预算 12000 MiB（实测稳态 19864/9450、704x416 48 帧峰值 19866/9932 MiB）
MIN_F0=18634; MIN_F1=14659
case "$PRESET" in
  single) MIN_F0=21600; MIN_F1=0 ;;
  exp)    MIN_F0=21600; MIN_F1=12000 ;;
esac
[ "$F0" -ge "$MIN_F0" ] || fail "GPU0 free ${F0} MiB < preset=$PRESET cold-start budget ${MIN_F0} MiB"
if [ "$MIN_F1" -gt 0 ]; then
  [ "$F1" -ge "$MIN_F1" ] || fail "GPU1 free ${F1} MiB < preset=$PRESET cold-start budget ${MIN_F1} MiB"
fi
if ss -lnt 2>/dev/null | awk '{print $4}' | grep -qE '[:.]8194$'; then fail "port 8194 already in use"; fi
if nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null | grep -qi 'tela'; then
  fail "another tela process is using GPU"
fi
AVAIL_B=$(df -B1 --output=avail / | tail -1 | tr -d ' ')
[ "$AVAIL_B" -ge $((10*1024*1024*1024)) ] || fail "root fs available $((AVAIL_B/1048576)) MiB < 10 GiB"
[ "$AVAIL_B" -ge $((60*1024*1024*1024)) ] || warn "root fs available $((AVAIL_B/1048576)) MiB < 60 GiB recommended C4 gate"
MEMAVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
[ "$MEMAVAIL_KB" -ge $((16*1024*1024)) ] || fail "MemAvailable $((MEMAVAIL_KB/1024)) MiB < 16 GiB"
[ "$MEMAVAIL_KB" -ge $((32*1024*1024)) ] || warn "MemAvailable $((MEMAVAIL_KB/1024)) MiB < 32 GiB recommended gate"
SWAPUSED_KB=$(awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print t-f}' /proc/meminfo)
[ "$SWAPUSED_KB" -ge $((1024*1024)) ] && warn "swap in use: $((SWAPUSED_KB/1024)) MiB"

echo "[tela-tp2][preflight] OK mode=full preset=$PRESET gpu0_free=${F0}MiB gpu1_free=${F1}MiB root_avail=$((AVAIL_B/1048576))MiB mem_available=$((MEMAVAIL_KB/1024))MiB"
