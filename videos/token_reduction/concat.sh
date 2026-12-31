#!/usr/bin/env bash
# Join the scenes of the token-reduction video (render them first with --hd) into media/TokenReduction.mp4.
#   .venv/bin/manimgl videos/token_reduction/token_reduction.py ReduceTitle TokenCost FixedQueries \
#       MergeNeighbors TokenMerging FastVPrune VisionZip ReduceRecap -w --hd
#   videos/token_reduction/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in ReduceTitle TokenCost FixedQueries MergeNeighbors TokenMerging FastVPrune VisionZip ReduceRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/TokenReduction.mp4"
echo "$MEDIA/TokenReduction.mp4"
