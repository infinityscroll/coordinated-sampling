#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
export PYTHON PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" -c 'import sys
if not __debug__ or sys.version_info < (3,11): raise SystemExit("Use Python 3.11 or later with assertions enabled")'
task="${1:-core}"
run() {
    printf '\n--- %s\n' "$*"
    "$PYTHON" "$@"
}
case "$task" in
  rational|core|all)
    run tests/binary.py
    run tests/exact_checks.py
    run tests/profile.py
    run tests/bags.py
    run study/report.py
    if [ "$task" = rational ]; then exit 0; fi
    make all
    run tests/binary.py --adaptive
    run tests/numeric_checks.py
    run tests/local_inputs.py
    run tests/quantile_checks.py
    run tests/histogram_checks.py
    run tests/last_checks.py
    run study/terminal_calls.py
    run study/on_your_data.py
    run study/report.py --bootstrap
    if [ "$task" = core ]; then exit 0; fi
    ;;
  native|torch|example) ;;
  *) echo 'Usage: sh check.sh [rational|core|native|torch|example|all]' >&2; exit 2 ;;
esac
if [ "$task" = native ] || [ "$task" = all ]; then
    make native
    run tests/native_checks.py
fi
if [ "$task" = torch ] || [ "$task" = all ]; then
    run tests/clock_checks.py
    "$PYTHON" -c 'import sys; sys.path.insert(0,"study"); from quantile_timing import test,torch; torch.set_num_threads(1); test(torch.Generator().manual_seed(400729))'
fi
if [ "$task" = example ] || [ "$task" = all ]; then
    node tests/example.mjs
fi
