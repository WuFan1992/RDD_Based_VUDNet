#!/usr/bin/env bash
# Download only the files necessary for the HLoc Aachen Day-Night v1.1 pipeline.
# It deliberately avoids aachen.db (about 19 GB), which this pipeline does not use.
set -euo pipefail

DESTINATION="${1:?Usage: bash download_aachen_v1_1.sh /path/to/aachen_v1.1}"
BASE="https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Aachen-Day-Night"
IMAGES_ARCHIVE="$DESTINATION/database_and_query_images.zip"
DATA_ARCHIVE="$DESTINATION/aachen_v1_1.zip"
DAY_QUERIES="$DESTINATION/queries/day_time_queries_with_intrinsics.txt"

mkdir -p "$DESTINATION"
if [ ! -d "$DESTINATION/images_upright" ]; then
  curl -L --fail --retry 3 "$BASE/images/database_and_query_images.zip" -o "$IMAGES_ARCHIVE"
  unzip -q "$IMAGES_ARCHIVE" -d "$DESTINATION"
fi
if [ ! -d "$DESTINATION/3D-models/aachen_v_1_1" ]; then
  curl -L --fail --retry 3 "$BASE/aachen_v1_1.zip" -o "$DATA_ARCHIVE"
  unzip -q "$DATA_ARCHIVE" -d "$DESTINATION"
fi
if [ ! -f "$DAY_QUERIES" ]; then
  mkdir -p "$DESTINATION/queries"
  curl -L --fail --retry 3 "$BASE/queries/day_time_queries_with_intrinsics.txt" -o "$DAY_QUERIES"
fi

echo "Aachen Day-Night v1.1 prepared at: $DESTINATION"
echo "The 824-image Day query list is available at: $DAY_QUERIES"
echo "Archives are retained. They occupy about 6.4 GB; extracted data needs additional space."
