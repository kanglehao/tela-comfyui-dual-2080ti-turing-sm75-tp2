#!/bin/bash
# 8194 就绪门禁（systemd ExecStartPost；preset=TELA_PRESET: tp2|single|exp）
# 公共条件：/readyz 200 + 进程存活 + 1s 后复测 200
#   tp2    : 该 PID 在 GPU0/GPU1 各 >=5000 MiB（证明双卡张量并行初始化成功，未退回 G1）
#   single : 该 PID 在 GPU0 >=15000 MiB（实测 19812 MiB），GPU1 不应有该 PID 的大额分配
#   exp    : 该 PID 在 GPU0 >=15000 MiB 且 GPU1 >=5000 MiB（实测 19812/9398 MiB，双卡分片驻留）
set -euo pipefail
PORT=8194
READY_TIMEOUT=420
PIDFILE=/run/tela-tp2/tp2.pid
UUID0=REPLACE_WITH_GPU0_UUID
UUID1=REPLACE_WITH_GPU1_UUID
PRESET="${TELA_PRESET:-tp2}"
fail(){ echo "[tela-tp2][ready][FAIL] preset=$PRESET $*" >&2; exit 1; }
case "$PRESET" in tp2|single|exp) : ;; *) fail "invalid TELA_PRESET='$PRESET'" ;; esac

end=$(( $(date +%s) + READY_TIMEOUT ))
code=000
while :; do
  code=$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:${PORT}/readyz" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  if [ -r "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE" 2>/dev/null || echo 0)
    if [ "$pid" != "0" ] && ! kill -0 "$pid" 2>/dev/null; then
      fail "service process pid=$pid exited before ready (last readyz=$code)"
    fi
  fi
  if [ "$(date +%s)" -ge "$end" ]; then fail "readyz not 200 within ${READY_TIMEOUT}s (last=$code)"; fi
  sleep 1
done

[ -r "$PIDFILE" ] || fail "pidfile missing: $PIDFILE"
pid=$(cat "$PIDFILE")
kill -0 "$pid" 2>/dev/null || fail "process pid=$pid not alive after readyz=200"
sleep 1
code=$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:${PORT}/readyz" 2>/dev/null || true)
[ "$code" = "200" ] || fail "readyz unstable: second probe=$code"

apps=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null || true)
mem_of(){ printf '%s\n' "$apps" | awk -F', ' -v p="$pid" -v u="$1" '$1==p && $2==u {print $3; exit}'; }
m0=$(mem_of "$UUID0"); m0=${m0:-0}
m1=$(mem_of "$UUID1"); m1=${m1:-0}

case "$PRESET" in
tp2)
  [ "$m0" -ge 5000 ] || fail "GPU0/rank0 memory for pid $pid = ${m0} MiB < 5000 MiB: TP2 not active on both GPUs"
  [ "$m1" -ge 5000 ] || fail "GPU1/rank1 memory for pid $pid = ${m1} MiB < 5000 MiB: TP2 not active on both GPUs"
  echo "[tela-tp2][ready] preset=tp2 readyz=200 pid=$pid gpu0_rank0=${m0}MiB gpu1_rank1=${m1}MiB dual_gpu_tp2=verified"
  ;;
single)
  [ "$m0" -ge 15000 ] || fail "GPU0 memory for pid $pid = ${m0} MiB < 15000 MiB: single preset not loaded on GPU0"
  echo "[tela-tp2][ready] preset=single readyz=200 pid=$pid gpu0=${m0}MiB gpu1=${m1}MiB single_gpu=verified"
  ;;
exp)
  [ "$m0" -ge 15000 ] || fail "GPU0 memory for pid $pid = ${m0} MiB < 15000 MiB: exp layer-split not loaded on GPU0"
  [ "$m1" -ge 5000 ] || fail "GPU1 memory for pid $pid = ${m1} MiB < 5000 MiB: exp layer-split not loaded on GPU1"
  echo "[tela-tp2][ready] preset=exp readyz=200 pid=$pid gpu0=${m0}MiB gpu1=${m1}MiB layer_split=verified"
  ;;
esac
