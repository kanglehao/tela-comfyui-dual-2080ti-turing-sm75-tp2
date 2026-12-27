#!/bin/bash
# Tela 统一入口启动脚本（systemd ExecStart；preset=TELA_PRESET: tp2|single|exp）
#   tp2    : $(readlink -f /opt/tela-tp/current)/bin/tela —— 参数与 C3/P9 验证窗口完全一致，不读取 TELA_EXTRA_ARGS
#   single : /opt/tela/bin/tela（单卡原版，仅 GPU0；参数与 /opt/tela/tela-serve-start.sh 一致，端口统一 8194）
#   exp    : /opt/tela-exp/bin/tela（双卡分片驻留实验版 --device2 1 --split-block 25；参数与 /opt/tela-exp/tela-exp-start.sh 一致，端口统一 8194）
# 使用 env -i 显式白名单启动：任何未列出的 TELA_* 变量（诊断/故障注入/捕获）都不会进入二进制。
set -euo pipefail
set -f
BASE=/opt/tela-tp
PRESET="${TELA_PRESET:-tp2}"
for k in TELA_MODELS COMFYUI_MODELS TELA_LISTEN TELA_DEVICE TELA_CHECKPOINT TELA_TEXT_ENCODER TELA_VIDEO_VAE TELA_AUDIO_VAE TELA_LORA TMPDIR; do
  [ -n "${!k:-}" ] || { echo "[tela-tp2] env missing: $k" >&2; exit 1; }
done
mkdir -p "$TMPDIR" /run/tela-tp2
echo $$ > /run/tela-tp2/tp2.pid
# 实际运行的预设（供面板只读展示「实际运行预设」，与 env 里配置的 TELA_PRESET 区分）
echo "$PRESET" > /run/tela-tp2/active_preset
chmod 644 /run/tela-tp2/active_preset

SERVE_ARGS=(serve
  --models "$TELA_MODELS"
  --listen "$TELA_LISTEN"
  --device "$TELA_DEVICE"
  --allow-local-paths
  --max-body-mb 512
  --checkpoint "$TELA_CHECKPOINT"
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8
  --text-encoder "$TELA_TEXT_ENCODER"
  --video-vae "$TELA_VIDEO_VAE" --video-vae-decode "$TELA_VIDEO_VAE"
  --audio-vae "$TELA_AUDIO_VAE"
  --lora none
  --sampler euler --cfg 1.0 --steps 6 --shift 12/3
)

case "$PRESET" in
tp2)
  REL=$(readlink -f "$BASE/current")
  BIN="$REL/bin/tela"
  [ -x "$BIN" ] || { echo "[tela-tp2] release binary missing: $BIN" >&2; exit 1; }
  echo "[tela-tp2] $(date '+%F %T') preset=tp2 start release=$(basename "$REL") listen=$TELA_LISTEN device=$TELA_DEVICE cuda_visible=$CUDA_VISIBLE_DEVICES tmpdir=$TMPDIR"
  echo "[tela-tp2] exec: $BIN ${SERVE_ARGS[*]}"
  exec env -i \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME="${HOME:-/tmp}" \
    LANG=C.UTF-8 \
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    TMPDIR="$TMPDIR" \
    TELA_MODELS="$TELA_MODELS" \
    COMFYUI_MODELS="$COMFYUI_MODELS" \
    TELA_TP_ENABLE="$TELA_TP_ENABLE" \
    TELA_TP_MODE="$TELA_TP_MODE" \
    TELA_TP_W1_VERIFY="$TELA_TP_W1_VERIFY" \
    TELA_TP_BLOCK_TIMEOUT_MS="$TELA_TP_BLOCK_TIMEOUT_MS" \
    "$BIN" "${SERVE_ARGS[@]}"
  ;;
single)
  BIN=/opt/tela/bin/tela
  [ -x "$BIN" ] || { echo "[tela-tp2] single binary missing: $BIN" >&2; exit 1; }
  echo "[tela-tp2] $(date '+%F %T') preset=single start binary=$BIN listen=$TELA_LISTEN device=$TELA_DEVICE cuda_visible=0 tmpdir=$TMPDIR"
  echo "[tela-tp2] exec: $BIN ${SERVE_ARGS[*]}"
  exec env -i \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME="${HOME:-/tmp}" \
    LANG=C.UTF-8 \
    CUDA_VISIBLE_DEVICES=0 \
    TMPDIR="$TMPDIR" \
    TELA_MODELS="$TELA_MODELS" \
    COMFYUI_MODELS="$COMFYUI_MODELS" \
    "$BIN" "${SERVE_ARGS[@]}"
  ;;
exp)
  BIN=/opt/tela-exp/bin/tela
  [ -x "$BIN" ] || { echo "[tela-tp2] exp binary missing: $BIN" >&2; exit 1; }
  EXP_ARGS=(serve
    --models "$TELA_MODELS"
    --listen "$TELA_LISTEN"
    --device "$TELA_DEVICE"
    --device2 1
    --split-block 25
    --allow-local-paths
    --max-body-mb 512
    --checkpoint "$TELA_CHECKPOINT"
    --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8
    --text-encoder "$TELA_TEXT_ENCODER"
    --video-vae "$TELA_VIDEO_VAE" --video-vae-decode "$TELA_VIDEO_VAE"
    --audio-vae "$TELA_AUDIO_VAE"
    --lora none
    --sampler euler --cfg 1.0 --steps 6 --shift 12/3
  )
  echo "[tela-tp2] $(date '+%F %T') preset=exp start binary=$BIN listen=$TELA_LISTEN device=$TELA_DEVICE device2=1 split_block=25 cuda_visible=0,1 tmpdir=$TMPDIR"
  echo "[tela-tp2] exec: $BIN ${EXP_ARGS[*]}"
  exec env -i \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME="${HOME:-/tmp}" \
    LANG=C.UTF-8 \
    CUDA_VISIBLE_DEVICES=0,1 \
    TMPDIR="$TMPDIR" \
    TELA_MODELS="$TELA_MODELS" \
    COMFYUI_MODELS="$COMFYUI_MODELS" \
    "$BIN" "${EXP_ARGS[@]}"
  ;;
*)
  echo "[tela-tp2] invalid TELA_PRESET='$PRESET'" >&2
  exit 1
  ;;
esac
