#!/usr/bin/env bash
# Build the sandbox image, load it into sbx and start OpenCode.
# Requires Docker (e.g. OrbStack) to be running, and sbx.
#
# Secrets are loaded from ~/.config/opencode/project-planner/.env by the
# lifecycle.initialize entry in sbxenv.yaml.
#
# An existing sandbox keeps its old image. After changing sbx.Dockerfile,
# run `sbx env rm` first (this discards anything stored only in the sandbox).
set -euo pipefail

cd "$(dirname "$0")"

image=$(awk '$1 == "template:" { print $2 }' sbxenv.yaml)

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/sbx-template.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

# The Dockerfile copies nothing from the repo, so no build context is sent
docker build -t "$image" - < sbx.Dockerfile
docker image save "$image" -o "$tmp_dir/image.tar"
sbx template load "$tmp_dir/image.tar"
rm -rf "$tmp_dir"

sbx env run
