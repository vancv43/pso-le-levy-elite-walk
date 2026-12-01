#!/usr/bin/env bash
# Full rerun of the study, in paper order. Results go to ../results/final/raw, statistics to ../results/final.
# The three parts are independent and were run on three separate 4-core machines.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY test_psole.py                                                     # correctness checks
$PY psole_bench.py --part funcs --out ../results/final/raw            # tuning + all function experiments
$PY psole_bench.py --part fs --datasets Wine,BreastCancer --out ../results/final/raw
$PY psole_bench.py --part fs --datasets Digits --out ../results/final/raw
$PY analyze.py ../results/final                                       # stats.json + supp/*.csv (minutes)
