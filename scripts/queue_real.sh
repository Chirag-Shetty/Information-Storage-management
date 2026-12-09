#!/bin/bash
# Sequential queue (one job at a time). vscsi is started separately before this script.
cd "$(dirname "$0")/.."
while pgrep -f "run_real.py --source vscsi" >/dev/null 2>&1 || powershell -c "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -match 'source vscsi' }) {exit 0} else {exit 1}"; do sleep 20; done
python -u scripts/run_real.py --source twitter > results/real/run_twitter.log 2>&1
python -u scripts/run_real.py --source mlpipe  > results/real/run_mlpipe_s0.log 2>&1
python -u scripts/run_real.py --source shift --agent-seeds 1 > results/real/run_shift.log 2>&1
python scripts/collect_ml_trace.py --seed 1 > results/real/collect_s1.log 2>&1
python scripts/collect_ml_trace.py --seed 2 > results/real/collect_s2.log 2>&1
python -u scripts/run_real.py --source mlpipe  > results/real/run_mlpipe_all.log 2>&1
echo QUEUE_DONE > results/real/queue.done
