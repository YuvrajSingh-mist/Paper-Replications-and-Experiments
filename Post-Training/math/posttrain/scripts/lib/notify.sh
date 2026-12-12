#!/usr/bin/env bash
# Deprecated shim → scripts/logging/notify.sh
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/logging/notify.sh" "$@"
