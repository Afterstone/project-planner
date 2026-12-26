#!/usr/bin/env bash
# Store the secrets the sandbox needs. Run from the host; press Enter to skip one.
# The real values stay on the host, the sandbox only sees placeholders.
#
# Secrets are scoped to this sandbox, so `sbx env rm` deletes them.
# Use --global to store them for all sandboxes instead.
# Recreate an existing sandbox after adding a secret for the first time.
set -euo pipefail

cd "$(dirname "$0")"

name=$(awk '$1 == "name:" { print $2 }' sbxenv.yaml)

case "${1:-}" in
    "") scope=(--sandbox "$name") ;;
    --global) scope=() ;;
    *) echo "Usage: $0 [--global]" >&2; exit 2 ;;
esac

# Sets $value without echoing it; returns non-zero if left empty
prompt() {
    read -rsp "$1 (Enter to skip): " value
    echo
    [[ -n $value ]]
}

# ${scope[@]+...} keeps an empty array from failing under `set -u` in macOS bash
# Placeholders are fixed so that the committed sbxenv.yaml works for every user. Each needs
# its own, as both tokens go to the same host.
for secret in \
    GITHUB_PROJECT_TOKEN:sbx-cs-github-project-token \
    GITHUB_REPO_TOKEN:sbx-cs-github-repo-token; do
    var=${secret%%:*}
    if prompt "$var"; then
        printf '%s' "$value" | sbx secret set-custom ${scope[@]+"${scope[@]}"} \
            --host api.github.com --env "$var" --placeholder "${secret#*:}" --value-stdin
    fi
done

# Built-in service: the OpenCode kit provides OPENROUTER_API_KEY in the sandbox
if prompt OPENROUTER_API_KEY; then
    printf '%s' "$value" | sbx secret set openrouter --force ${scope[@]+"${scope[@]}"}
fi
