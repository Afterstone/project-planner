#!/usr/bin/env bash
# Open a shell in the sandbox, in this repo. Run from the host.
set -euo pipefail

cd "$(dirname "$0")"

name=$(awk '$1 == "name:" { print $2 }' sbxenv.yaml)

exec sbx exec -it -w "$PWD" "$name" bash
