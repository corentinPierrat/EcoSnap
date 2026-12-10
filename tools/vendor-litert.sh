#!/usr/bin/env bash
# Copy LiteRT.js into site/vendor/litertjs, so the app loads nothing from a CDN.
# The tarballs come from the npmmirror registry (fast from China) and are checked
# against the sha1 published on npm before anything is copied.
set -euo pipefail

VERSION=2.6.0
REGISTRY=https://registry.npmmirror.com
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST="$ROOT/site/vendor/litertjs"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# LICENSE stays: the npm packages ship no licence text, so the Apache-2.0 text is kept in git.
if [ ! -f "$DEST/LICENSE" ]; then
  echo "$DEST/LICENSE is missing: restore it with git checkout before vendoring" >&2
  exit 1
fi

fetch() { # fetch NAME SHA1: download @litertjs/NAME, check it, unpack it in $WORK/NAME
  local name=$1 sha1=$2 got
  curl -fsSL --retry 3 -o "$WORK/$name.tgz" "$REGISTRY/@litertjs/$name/-/$name-$VERSION.tgz"
  got=$(shasum -a 1 "$WORK/$name.tgz" | cut -d' ' -f1)
  if [ "$got" != "$sha1" ]; then
    echo "sha1 mismatch for @litertjs/$name: expected $sha1, got $got" >&2
    exit 1
  fi
  echo "sha1 OK: @litertjs/$name@$VERSION"
  mkdir "$WORK/$name"
  tar -xzf "$WORK/$name.tgz" -C "$WORK/$name"
}

fetch core 39172692b05bb1df1a82621c15a6f67fb3777d04
fetch wasm-utils bdf03498dee34f24d464d389249f308d0c60e7c0

rm -rf "$DEST/wasm" "$DEST/core.js" "$DEST/wasm-utils.js"
mkdir -p "$DEST/wasm"
sed 's#from "@litertjs/wasm-utils"#from "./wasm-utils.js"#g' "$WORK/core/package/dist/index.js" > "$DEST/core.js"
if grep -n '@litertjs/' "$DEST/core.js" >&2; then
  echo "core.js still refers to @litertjs/: adapt the rewrite in $0" >&2
  exit 1
fi
cp "$WORK/wasm-utils/package/dist/index.js" "$DEST/wasm-utils.js"
# Without the threads or jspi options, LiteRT.js only loads one of these two variants.
for variant in litert_wasm_internal litert_wasm_compat_internal; do
  cp "$WORK/core/package/wasm/$variant.js" "$WORK/core/package/wasm/$variant.wasm" "$DEST/wasm/"
done

chmod 644 "$DEST"/*.js "$DEST"/wasm/* # the tarball marks some files executable or private

cat > "$DEST/VERSION.txt" <<EOF
LiteRT.js $VERSION, copied by tools/vendor-litert.sh
- @litertjs/core@$VERSION: dist/index.js as core.js (import of @litertjs/wasm-utils rewritten to ./wasm-utils.js),
  wasm/litert_wasm_internal.{js,wasm} and wasm/litert_wasm_compat_internal.{js,wasm}
- @litertjs/wasm-utils@$VERSION: dist/index.js as wasm-utils.js
Source: https://www.npmjs.com/package/@litertjs/core (downloaded from $REGISTRY, sha1 checked)
License: Apache-2.0, full text in LICENSE
EOF

cd "$ROOT" && find site/vendor/litertjs -type f | sort
