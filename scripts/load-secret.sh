#!/usr/bin/env bash
# Load one secret from the host .env file into the sandbox's secret store.
#
# Usage: ./load-secret.sh <ENV_NAME> <SBX_PLACEHOLDER> <HOST>
#
# The value is read from the file named by SECRETS_ENV_FILE.
# The secret is scoped to the sandbox named by SBX_SANDBOX_NAME (set by sbx
# lifecycle commands), falling back to the name in sbxenv.yaml.
set -euo pipefail

usage() {
    echo "Usage: $0 <ENV_NAME> <SBX_PLACEHOLDER> <HOST>" >&2
    exit 2
}

if [[ $# -ne 3 ]]; then
    usage
fi

name=$1
placeholder=$2
host=$3

missing=()
[[ -n $name ]] || missing+=("ENV_NAME")
[[ -n $placeholder ]] || missing+=("SBX_PLACEHOLDER")
[[ -n $host ]] || missing+=("HOST")
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "Missing required argument(s): ${missing[*]}" >&2
    usage
fi

if [[ ! $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "Invalid ENV_NAME '$name': must be a valid environment variable name" >&2
    exit 2
fi

if [[ -z ${SECRETS_ENV_FILE:-} ]]; then
    echo "SECRETS_ENV_FILE is not set; export it to the path of the host .env file" >&2
    exit 1
fi
env_file=$SECRETS_ENV_FILE

if [[ ! -f $env_file ]]; then
    echo "Missing secrets file: $env_file" >&2
    exit 1
fi

sandbox=${SBX_SANDBOX_NAME:-$(awk '$1 == "name:" { print $2 }' "$(dirname "$0")/../sbxenv.yaml")}
if [[ -z $sandbox ]]; then
    echo "Could not determine the sandbox name; set SBX_SANDBOX_NAME or add name: to sbxenv.yaml" >&2
    exit 1
fi

value=$(awk -v key="$name" '
    {
        line = $0
        sub(/^[[:space:]]*export[[:space:]]+/, "", line)
        sub(/^[[:space:]]+/, "", line)
        if (index(line, key "=") == 1) value = substr(line, length(key) + 2)
    }
    END { print value }
' "$env_file")
value=${value%$'\r'}
value=${value#\"}
value=${value%\"}
value=${value#\'}
value=${value%\'}

if [[ -z $value ]]; then
    echo "Missing $name in $env_file" >&2
    exit 1
fi

printf '%s' "$value" | sbx secret set-custom \
    --sandbox "$sandbox" \
    --host "$host" \
    --env "$name" \
    --placeholder "$placeholder" \
    --value-stdin
