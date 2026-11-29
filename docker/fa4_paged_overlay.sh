#!/bin/bash
# A patched copy of the image's FA4 (flash_attn.cute) with paged KV on SM120: flash-attention PR #2348,
# ported onto the image's pin by docker/patches/fa4-sm120-paged-kv.patch (dev_guide 10.37).
# Inside the image, put OUT first on PYTHONPATH and start the server with --fa4-sm120-paged-kv. The image's
# FA4 is an editable install that maps flash_attn.cute only, so a full flash_attn/cute on PYTHONPATH wins.
# Nothing is compiled here: CuTe DSL kernels compile when first called.
#
# Usage: docker/fa4_paged_overlay.sh <SIF> <OUT>   (login node or compute node; needs unsquashfs and patch)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SIF=${1:?the image: fluxserve_v0.1-cu130-sm120.sif}
OUT=${2:?the directory the overlay is written to}
PATCH=$HERE/patches/fa4-sm120-paged-kv.patch
BASE_COMMIT=e9515d5dee6ade134a33d6020d38d01ef0596996   # Dockerfile.flux-sm120 FLASH_ATTN_COMMIT

if [[ -e $OUT && ! -f $OUT/SOURCE.txt ]]; then
  echo "refusing to replace $OUT: it is not an overlay made by this script" >&2; exit 1
fi
TMP=$(mktemp -d "$(dirname "$OUT")/.fa4_overlay.XXXXXX" 2>/dev/null || { mkdir -p "$(dirname "$OUT")"; mktemp -d "$(dirname "$OUT")/.fa4_overlay.XXXXXX"; })
trap 'rm -rf "$TMP"' EXIT

# The SIF's root filesystem is a squashfs partition; unsquashfs reads it at its offset.
OFFSET=$(python3 - "$SIF" <<'PY'
import sys
with open(sys.argv[1], "rb") as f:
    head = f.read(64 << 20)
i = head.find(b"hsqs")
if i < 0:
    sys.exit("no squashfs partition in the first 64 MB of the SIF")
print(i)
PY
)
unsquashfs -o "$OFFSET" -n -d "$TMP/root" "$SIF" \
  fa4-workspace/flash-attn-4/flash_attn/cute fa4-workspace/flash-attn-4/.git/HEAD >/dev/null
COMMIT=$(cat "$TMP/root/fa4-workspace/flash-attn-4/.git/HEAD")
if [[ $COMMIT != "$BASE_COMMIT" ]]; then
  echo "the image's FA4 is at $COMMIT, the patch is made for $BASE_COMMIT" >&2; exit 1
fi
mkdir -p "$TMP/overlay/flash_attn"
cp -r "$TMP/root/fa4-workspace/flash-attn-4/flash_attn/cute" "$TMP/overlay/flash_attn/"
patch -p1 -s -d "$TMP/overlay" < "$PATCH"
cat > "$TMP/overlay/SOURCE.txt" <<EOF
flash_attn.cute of $SIF (flash-attention $COMMIT)
patched with $PATCH (sha256 $(sha256sum "$PATCH" | cut -d' ' -f1))
built $(date -Is) on $(hostname)
EOF
rm -rf "$OUT"
mv "$TMP/overlay" "$OUT"
echo "FA4 overlay: $OUT (PYTHONPATH=$OUT:\$PYTHONPATH, --fa4-sm120-paged-kv)"
