#!/usr/bin/env bash
# Builds data/wheels-local: the competition test wheels plus the libraries the public tasks
# need but the competition data leaves out (typing_inspection, dirty_equals, inline_snapshot,
# attrs, pytest-httpbin, python-multipart, ujson, orjson, email-validator and their deps). Extras never replace a package that is already
# shipped, so the versions the harness picks for existing packages do not change.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=data/competition/wheels
OUT=data/wheels-local
DL=$(mktemp -d)
EXTRA=(typing-inspection dirty-equals inline-snapshot attrs pytest-httpbin python-multipart ujson orjson email-validator)

uvx pip download --only-binary=:all: --python-version 3.13 --implementation cp \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
  --abi cp313 --abi abi3 --abi none -d "$DL" "${EXTRA[@]}"

rm -rf "$OUT" && mkdir -p "$OUT"
cp -l "$SRC"/*.whl "$OUT"/
norm() { basename "$1" | cut -d- -f1 | tr '[:upper:]_.' '[:lower:]--'; }
shipped=$(for w in "$SRC"/*.whl; do norm "$w"; done | sort -u)
for w in "$DL"/*.whl; do
  grep -qx "$(norm "$w")" <<<"$shipped" || cp "$w" "$OUT"/
done
rm -rf "$DL"
echo "$(ls "$OUT" | wc -l) wheels in $OUT ($(ls "$SRC" | wc -l) shipped)"
