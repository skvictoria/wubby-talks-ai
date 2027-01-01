#!/usr/bin/env bash
# Join the scenes of the RL intro video (render them first with --hd) into media/RLIntro.mp4.
#   .venv/bin/manimgl videos/rl_intro/rl_intro.py RLTitle RLInOneLoop LLMAsAgent TextEnvironment \
#       AnswerProbability Rollouts RaiseTheGood SFTvsRL TrainingLoop RLRecap -w --hd
#   videos/rl_intro/concat.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MEDIA="$ROOT/media"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

for s in RLTitle RLInOneLoop LLMAsAgent TextEnvironment AnswerProbability Rollouts RaiseTheGood SFTvsRL TrainingLoop RLRecap; do
  echo "file '$MEDIA/${s}.mp4'" >> "$LIST"
done

ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy "$MEDIA/RLIntro.mp4"
echo "$MEDIA/RLIntro.mp4"
