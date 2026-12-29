#!/usr/bin/env bash
# Join the scenes of the position-encoding video (render them first with --hd) into media/PosLineage.mp4.
#   .venv/bin/manimgl videos/pos_lineage/pos_lineage.py PosTitle OrderBlind Sinusoidal LearnedPos \
#       RelativeBias RotaryRoPE MRoPE InterleavedMRoPE PosRecap -w --hd
#   videos/pos_lineage/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in PosTitle OrderBlind Sinusoidal LearnedPos RelativeBias RotaryRoPE MRoPE InterleavedMRoPE PosRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/PosLineage.mp4"
echo "$MEDIA/PosLineage.mp4"
