#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-demo.txt -e '.[dmss]'
.venv/bin/python -m health_twin_privacy.dmss_cli --out results/demo "$@"
