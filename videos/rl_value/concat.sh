#!/usr/bin/env bash
# Join the scenes of the RL value video (render them first with --hd) into media/RLValue.mp4.
#   .venv/bin/manimgl videos/rl_value/rl_value.py ValueTitle ReturnInLLM ValueOfPrefix ValueCurve \
#       QIsNextV AdvantagePerToken ThreeWaysToV GroupMeanVsCritic ValueRecap -w --hd
#   videos/rl_value/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in ValueTitle ReturnInLLM ValueOfPrefix ValueCurve QIsNextV AdvantagePerToken ThreeWaysToV GroupMeanVsCritic ValueRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/RLValue.mp4"
echo "$MEDIA/RLValue.mp4"
