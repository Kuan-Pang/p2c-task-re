#!/usr/bin/env bash
# Load credentials on the execution host, including when Slurm inherited an older key.
set +x
set -e

case "${1:-}" in
    train|eval) entrypoint="p2c-rl-$1" ;;
    *) echo "Usage: bash launch.sh {train|eval} [key=value ...]" >&2; exit 2 ;;
esac
shift
backend_arg=(verifier_backend=harbor)
for arg in "$@"; do
    if [[ "$arg" == verifier_backend=* ]]; then backend_arg=(); break; fi
done
bin_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.venv/bin" && pwd)"
keys_file="${API_KEYS:-$HOME/.api_keys}"
if [[ ! -r "$keys_file" ]]; then
    echo "Cannot read the API key file." >&2
    exit 1
fi
unset ANTHROPIC_API_KEY
set -a
if ! source "$keys_file" >/dev/null 2>&1; then
    echo "Could not load the API key file." >&2
    exit 1
fi
set +a
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "The API key file did not set ANTHROPIC_API_KEY." >&2
    exit 1
fi
exec "$bin_dir/$entrypoint" "${backend_arg[@]}" "$@"
