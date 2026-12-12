#!/usr/bin/env bash
# Deprecated shim → scripts/logging/trackio_dash.sh
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/logging/trackio_dash.sh" "$@"
