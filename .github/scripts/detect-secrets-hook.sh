#!/usr/bin/env bash
# In CI, ignore baseline line-number drift (exit 3) instead of modifying the
# baseline, which prek would treat as a hook failure. Locally the baseline is
# still updated so it can be committed.
set -uo pipefail

backup=$(mktemp)
trap 'rm -f "$backup"' EXIT
cp .secrets.baseline "$backup"

output=$(uv run --frozen detect-secrets-hook --baseline .secrets.baseline "$@" 2>&1)
status=$?

if [ "$status" -eq 3 ] && [ -n "${CI:-}" ]; then
  cp "$backup" .secrets.baseline
  echo "Baseline line numbers drifted; no new secrets found."
  exit 0
fi

if [ -n "$output" ]; then
  printf '%s\n' "$output"
fi
exit "$status"
