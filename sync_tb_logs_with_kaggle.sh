#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:?usage: $0 owner/slug target_name}"
TARGET="${2:?usage: $0 owner/slug target_name}"   # ex: cnn | mlp | linear
DEST_ROOT="${DEST_ROOT:-./kaggle_tb_logs}"
DEST="${DEST_ROOT}/${TARGET}"

TMP="$(mktemp -d /tmp/tb_sync.XXXXXX)"
UNZ="$TMP/unzipped"
trap 'rm -rf "$TMP"' EXIT

kaggle datasets download -d "$DATASET" -p "$TMP"
mkdir -p "$UNZ"

shopt -s nullglob
zips=("$TMP"/*.zip)
[[ ${#zips[@]} -gt 0 ]] || { echo "Aucun zip téléchargé"; exit 1; }
for z in "${zips[@]}"; do unzip -o "$z" -d "$UNZ" >/dev/null; done
shopt -u nullglob

mkdir -p "$DEST"
rsync -a --delete "$UNZ"/ "$DEST"/

echo "Sync OK -> $DEST"


# Usage
# ./sync_tb_logs_with_kaggle.sh revver/jaguar-tb-logs-cnn cnn
# ./sync_tb_logs_with_kaggle.sh revver/jaguar-tb-logs-mlp mlp
