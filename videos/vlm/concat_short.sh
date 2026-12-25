#!/usr/bin/env bash
# Join the ...Short scenes (render them first with --hd) into media/VLMShort.mp4.
#   for s in TitleCard ImageToPatches VisionEncoder TextEmbedding ContextWindow \
#            DecoderAndHead AutoregressiveGeneration FullPipeline; do
#     .venv/bin/manimgl videos/vlm/vlm_overview.py ${s}Short -w --hd
#   done
#   videos/vlm/concat_short.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in TitleCard ImageToPatches VisionEncoder TextEmbedding ContextWindow \
         DecoderAndHead AutoregressiveGeneration FullPipeline; do
  echo "file '$MEDIA/${s}Short.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/VLMShort.mp4"
echo "$MEDIA/VLMShort.mp4"
