#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
root=${1:-data}
mkdir -p "$root" results logs figures
sha256sum -c logs/protocol.sha256
python -V
python code/data.py "$root" >logs/files.log
python code/synthetic_tank_experiment.py --output tank --stress >logs/tank.log
python code/experiment_hai2305.py --zip "$root/hai.zip" --output legacy >logs/original.log
python code/postprocess_audit.py --zip "$root/hai.zip" --output legacy >>logs/original.log
python code/audit.py "$root" >logs/audit.log
python code/study.py "$root" >logs/study.log
g++ -O3 -shared -fPIC -fopenmp code/rank.cpp -o rank.so
python code/infer.py >logs/infer.log &
boot=$!
python code/stress.py "$root" >logs/stress.log
wait "$boot"
python code/infer.py stress >logs/stress_infer.log
python code/plots.py
echo PASS
