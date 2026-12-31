#!/usr/bin/env bash
# Give the video pool its endpoints and keys, without anybody seeing or pasting a key.
#
#   scripts/set_video_pool.sh --list                 # which resources it finds, nothing changed
#   scripts/set_video_pool.sh user@host              # set them in ~/projects/aismm/.env there
#   scripts/set_video_pool.sh user@host /path/aismm  # ... when the app lives somewhere else
#   scripts/set_video_pool.sh --local                # set them in this checkout's .env
#
# It looks in every subscription your Azure CLI is signed in to for a resource with a
# deployment of the video model (AZURE_VIDEO_MODEL, default Fal-MiniMax-H3-Max), reads each
# key with your own login, and hands them over through stdin: never printed, never on a
# command line. The old .env is kept beside the new one as .env.before-video.
set -euo pipefail

MODEL="${AZURE_VIDEO_MODEL:-Fal-MiniMax-H3-Max}"
TARGET="${1:---list}"
APP_DIR="${2:-projects/aismm}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "Looking for resources with a $MODEL deployment..."
search() {   # one subscription -> its matching "subscription, group, name" lines
  az cognitiveservices account list --subscription "$1" \
    --query "[?kind=='AIServices'].[resourceGroup,name]" -o tsv 2>/dev/null |
  while IFS=$'\t' read -r group name; do
    state="$(az cognitiveservices account deployment list --subscription "$1" -g "$group" \
      -n "$name" --query "[?name=='$MODEL'].properties.provisioningState | [0]" -o tsv \
      2>/dev/null </dev/null || true)"
    if [ "$state" = "Succeeded" ]; then printf '%s\t%s\t%s\n' "$1" "$group" "$name"; fi
  done
}
for subscription in $(az account list --query "[?state=='Enabled'].id" -o tsv); do
  search "$subscription" >"$WORK/$subscription" &
done
wait
cat "$WORK"/* | sort -t "$(printf '\t')" -k3 >"$WORK/found.txt"
COUNT="$(wc -l <"$WORK/found.txt" | tr -d ' ')"
cut -f3 "$WORK/found.txt" | sed 's/^/  - /'
if [ "$COUNT" = 0 ]; then echo "None found. Is 'az login' done?"; exit 1; fi
if [ "$TARGET" = "--list" ]; then exit 0; fi

ENDPOINTS="" KEYS=""
while IFS=$'\t' read -r subscription group name; do
  key="$(az cognitiveservices account keys list --subscription "$subscription" -g "$group" \
    -n "$name" --query key1 -o tsv </dev/null)"
  [ -n "$key" ] || { echo "Could not read the key of $name"; exit 1; }
  ENDPOINTS="$ENDPOINTS,https://$name.services.ai.azure.com"
  KEYS="$KEYS,$key"
done <"$WORK/found.txt"

# Runs on the machine that has the .env. Replaces the old video lines, keeps all the rest.
read -r -d '' APPLY <<'PY' || true
import os, re, shutil, sys
path = sys.argv[1]
new = sys.stdin.read().strip().splitlines()
old = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else []
if old:
    shutil.copy2(path, path + ".before-video")
    os.chmod(path + ".before-video", 0o600)
drop = re.compile(r"\s*(AZURE_VIDEO_(ENDPOINTS|KEYS|MODEL)|AZURE_OPENAI_\w*_SORA|SORA_\w+)\s*=")
kept = [line for line in old if not drop.match(line)]
with open(path + ".tmp", "w", encoding="utf-8") as out:
    os.chmod(path + ".tmp", 0o600)
    out.write("\n".join(kept + new) + "\n")
os.replace(path + ".tmp", path)
print(f"{path}: {len(new)} video settings written, {len(old) - len(kept)} old ones removed")
PY

settings() {
  printf 'AZURE_VIDEO_ENDPOINTS=%s\nAZURE_VIDEO_KEYS=%s\nAZURE_VIDEO_MODEL=%s\n' \
    "${ENDPOINTS#,}" "${KEYS#,}" "$MODEL"
}

if [ "$TARGET" = "--local" ]; then
  cd "$(dirname "$0")/.."
  settings | python3 -c "$APPLY" .env
  exit 0
fi

settings | ssh "$TARGET" "cd $APP_DIR && python3 -c $(printf '%q' "$APPLY") .env"
echo "Checking the pool from the server..."
ssh "$TARGET" "cd $APP_DIR && .venv/bin/python scripts/smoke_video.py --check"
# A restart kills a run in progress, so wait for a quiet moment.
ssh "$TARGET" 'for i in $(seq 60); do
    log="$(sudo journalctl -u aismm --since "-2 hours" --no-pager)"
    started="$(printf "%s" "$log" | grep -c "RUN START" || true)"
    done_="$(printf "%s" "$log" | grep -c "RUN DONE" || true)"
    [ "$started" -le "$done_" ] && break
    [ "$i" = 1 ] && echo "A run is in progress, waiting for it to finish..."
    sleep 20
  done
  sudo systemctl restart aismm && sleep 5 && echo "aismm is $(systemctl is-active aismm)"'
