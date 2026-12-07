#!/usr/bin/env bash
# Re-run the whole M3-M12 pipeline on heat_exchanger_data_clean_10000.csv (M1-M2 are documented in M01_M02_problem_and_data.md).
set -euo pipefail
cd "$(dirname "$0")"
for s in m03_eda m04_preprocess m05_m06_features m07_m08_train m09_evaluate m10_interpret m11_tune m12_recommend_compare; do
  echo "=== $s"; python3 "$s.py" > "${s}.log" 2>&1 || { tail -20 "${s}.log"; echo "FAILED: $s"; exit 1; }
done
