#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/home/kyang/.conda/envs/marl_cpu/bin/python
export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset SUBMIT
suite=scripts/ozstar_submit_noise_decay36.py
"$py" "$suite"
srun --ntasks=1 --cpus-per-task=4 --mem=8G --time=00:30:00 "$py" "$suite" --preflight
SUBMIT=YES "$py" "$suite"
