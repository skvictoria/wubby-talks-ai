#!/usr/bin/env bash
# Join the scenes of the image-into-LLM video (render them first with --hd) into media/VisionBridge.mp4.
#   .venv/bin/manimgl videos/vision_bridge/vision_bridge.py BridgeTitle TheGap FlamingoXAttn BLIP2QFormer \
#       LLaVAProject AnyResTiles NativeResolution BridgeRecap -w --hd
#   videos/vision_bridge/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in BridgeTitle TheGap FlamingoXAttn BLIP2QFormer LLaVAProject AnyResTiles NativeResolution BridgeRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/VisionBridge.mp4"
echo "$MEDIA/VisionBridge.mp4"
