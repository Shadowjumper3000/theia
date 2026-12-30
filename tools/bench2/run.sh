#!/bin/bash
# Rerun the whole benchmark and print the tables (work/bench2/REPORT.md). Every stage is cached, so a second
# run only rescores. THEIA_SRC = the checkout holding footage, labels and weights (read-only, default this checkout);
# PYTHON = an interpreter with theia's dependencies.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
for step in "players.py run" "balls.py run all" "balls.py sheets" "extras.py persons" "numbers_bench.py detect" \
            "numbers_bench.py sheets" "numbers_bench.py read" "extras.py follow" "extras.py read"; do
    [ -e "../../work/bench2/done/${step// /_}" ] && continue
    nice -n 19 "$PY" $step
    mkdir -p ../../work/bench2/done && touch "../../work/bench2/done/${step// /_}"
done
nice -n 19 "$PY" report.py
