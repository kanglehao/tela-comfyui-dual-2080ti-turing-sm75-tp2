#!/bin/bash
# RC0 发布静态校验：不加载 GPU、不启动服务、不改任何文件
set -euo pipefail
BASE=${TP2_BASE:-/opt/tela-tp}
EXPECT_RC0=6d8dff8708d834b8e59d288dc0b0968b925eb950c05d51da64bda89c0a43eaef
fail(){ echo "[verify-release][FAIL] $*" >&2; exit 1; }

REL=${1:+$BASE/releases/$1}
REL=${REL:-$(readlink -f "$BASE/current")}
[ -d "$REL" ] || fail "release dir not found: $REL"
[ -x "$REL/bin/tela" ] || fail "missing executable: $REL/bin/tela"
[ -f "$REL/manifest/release.json" ] || fail "missing manifest/release.json"
[ -f "$REL/manifest/sha256sums.txt" ] || fail "missing manifest/sha256sums.txt"
[ -f "$REL/assets/qwen2-tokenizer/vocab.json" ] || fail "missing release assets/qwen2-tokenizer/vocab.json"
[ -f "$REL/presets/recipes.json" ] || fail "missing release presets/recipes.json"

( cd "$REL" && sha256sum -c --quiet manifest/sha256sums.txt ) || fail "sha256sums.txt mismatch"

ACTUAL=$(sha256sum "$REL/bin/tela" | awk '{print $1}')
[ "$ACTUAL" = "$EXPECT_RC0" ] || fail "binary sha256 $ACTUAL != expected RC0 $EXPECT_RC0"

M=$(python3 - "$REL/manifest/release.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d["binary"]["sha256"])
PY
)
[ "$M" = "$ACTUAL" ] || fail "manifest binary sha $M != actual $ACTUAL"

RP=$(readelf -d "$REL/bin/tela" | awk '/RUNPATH/{print $NF}' | tr -d '[]')
case "$RP" in
  *tela-tp-build*|*tela-tp-src*) fail "RUNPATH references experimental dirs: $RP" ;;
esac
if ldd "$REL/bin/tela" 2>&1 | grep -q "not found"; then fail "ldd reports unresolved shared libraries"; fi

echo "[verify-release] OK release=$(basename "$REL") binary_sha256=$ACTUAL"
echo "[verify-release] runpath=$RP"
echo "[verify-release] assets=$REL/assets presets=$REL/presets (exe-relative, shadows TELA_ASSETS_DIR fallback)"
