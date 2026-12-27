#!/usr/bin/env bash
# Join the scenes of the CLS-lineage video (render them first with --hd) into media/CLSLineage.mp4.
#   .venv/bin/manimgl videos/cls_lineage/cls_lineage.py LineageTitle WhyOneVector BertCLS ViTCLS \
#       CLIPContrastive LLaVADropsCLS SigLIPAttnPool LineageRecap -w --hd
#   videos/cls_lineage/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in LineageTitle WhyOneVector BertCLS ViTCLS CLIPContrastive LLaVADropsCLS SigLIPAttnPool LineageRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/CLSLineage.mp4"
echo "$MEDIA/CLSLineage.mp4"
