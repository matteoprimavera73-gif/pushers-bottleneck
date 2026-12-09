#!/usr/bin/env bash
# Runs every experiment then the analysis. ~45 min on a 4-core laptop.
set -e
cd "$(dirname "$0")/.."
python3 scripts/run_faster_is_slower.py
python3 scripts/run_main_sweep.py 10
python3 scripts/run_aggressiveness.py 8
python3 scripts/run_checks.py
python3 scripts/snapshots.py
python3 scripts/run_steady_sweep.py 5
python3 scripts/analyze.py
python3 scripts/run_steady_extra.py
python3 scripts/analyze_steady.py
python3 scripts/analyze_steady_extra.py
