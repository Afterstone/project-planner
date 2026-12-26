#!/usr/bin/env bash
# Serve the web UI from inside the sandbox. Run from the host.
# Extra arguments are passed on to `project-planner serve`.
# The UI has no authentication: publish its port on 127.0.0.1 only.
set -euo pipefail

cd "$(dirname "$0")"

name=$(awk '$1 == "name:" { print $2 }' sbxenv.yaml)

# 0.0.0.0 is needed for the published port to reach the server
exec sbx exec -it -w "$PWD" "$name" uv run project-planner serve --host 0.0.0.0 --dev "$@"
