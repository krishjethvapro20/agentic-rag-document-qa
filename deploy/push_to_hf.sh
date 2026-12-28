#!/usr/bin/env bash
# Publishes the current commit to a Hugging Face Docker Space.
# Usage (from the repository root):  HF_TOKEN=<write token> bash deploy/push_to_hf.sh
# Only tracked files are sent (git archive), so .env and data/ can never be included.
set -euo pipefail

HF_USER="${HF_USER:-krishjethvaprof}"
SPACE="${SPACE:-agentic-rag}"
: "${HF_TOKEN:?set HF_TOKEN to a Hugging Face write token}"

python -c 'import os, sys; from huggingface_hub import HfApi; HfApi(token=os.environ["HF_TOKEN"]).create_repo(sys.argv[1], repo_type="space", space_sdk="docker", private=True, exist_ok=True)' "$HF_USER/$SPACE"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git archive HEAD | tar -x -C "$WORK"
cat deploy/hf_header.md README.md > "$WORK/README.md"

cd "$WORK"
git init -q -b main
git add -A
git -c user.name="$(git -C "$OLDPWD" config user.name)" -c user.email="$(git -C "$OLDPWD" config user.email)" \
    commit -q -m "Deploy $(git -C "$OLDPWD" rev-parse --short HEAD)"
AUTH="$(printf '%s:%s' "$HF_USER" "$HF_TOKEN" | base64 -w0)"
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraHeader GIT_CONFIG_VALUE_0="Authorization: Basic $AUTH" git push --force "https://huggingface.co/spaces/$HF_USER/$SPACE" main
echo "pushed to https://huggingface.co/spaces/$HF_USER/$SPACE"
