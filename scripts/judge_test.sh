#!/usr/bin/env bash
# Run the judge test: the good agent must pass, the do-nothing and cheater agents must fail.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
fi
exec "$PYTHON" -m refunds_team judge-test
