#!/usr/bin/env bash
# Download the HPatches *sequence* release required by evaluate_posa_hpatches.py.
# This is intentionally not run automatically: the archive is large and should
# normally be downloaded directly onto the storage volume used for evaluation.
set -euo pipefail

DESTINATION="${1:-$PWD}"
URL="https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip"
ARCHIVE="$DESTINATION/hpatches-sequences-release.zip"
OUTPUT="$DESTINATION/hpatches-sequences-release"

mkdir -p "$DESTINATION"
if [ -d "$OUTPUT" ]; then
  echo "Already extracted: $OUTPUT"
  exit 0
fi

echo "Downloading HPatches sequence release to: $ARCHIVE"
curl -L --fail --retry 3 "$URL" -o "$ARCHIVE"
echo "Extracting to: $DESTINATION"
python3 -m zipfile -e "$ARCHIVE" "$DESTINATION"
echo "Done. Dataset root: $OUTPUT"
echo "For the ALIKE/D2-Net 108-sequence split, leave all files in place; the evaluator excludes its eight high-resolution sequences by default."
