#!/usr/bin/env bash
# Set up Refunds Desk and run the judge test.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "== Future AGI Agent Learning Kit doctor =="
agent-learn doctor | head -5

echo "== Judge test =="
python -m refunds_team judge-test

echo "== Unit tests =="
python -m unittest discover -s tests

echo "== Future AGI Agent Learning Kit verification =="
python -m refunds_team alk-verify --out artifacts
