#!/bin/bash
# 批量跑所有算子的 flagos 和 vllm benchmark
cd /data/jianheng/works/Flagos/Flagtests

CASES=$(ls cases/demo/*.yaml | sort)
LOGFILE="results/run_all.log"
mkdir -p results

echo "=== Flagtests Batch Run $(date) ===" > "$LOGFILE"

for CASE in $CASES; do
    OP=$(basename "$CASE" .yaml)
    echo "---------- $OP ----------" | tee -a "$LOGFILE"

    # flagos
    echo "[$(date +%H:%M:%S)] Running $OP / flagos ..." | tee -a "$LOGFILE"
    timeout 180 python run.py --provider flagos --case "$CASE" >> "$LOGFILE" 2>&1
    RC=$?
    if [ $RC -eq 0 ]; then
        echo "  flagos: OK" | tee -a "$LOGFILE"
    elif [ $RC -eq 124 ]; then
        echo "  flagos: TIMEOUT" | tee -a "$LOGFILE"
    else
        echo "  flagos: FAILED (rc=$RC)" | tee -a "$LOGFILE"
    fi

    # vllm
    echo "[$(date +%H:%M:%S)] Running $OP / vllm ..." | tee -a "$LOGFILE"
    timeout 180 python run.py --provider vllm --case "$CASE" >> "$LOGFILE" 2>&1
    RC=$?
    if [ $RC -eq 0 ]; then
        echo "  vllm: OK" | tee -a "$LOGFILE"
    elif [ $RC -eq 124 ]; then
        echo "  vllm: TIMEOUT" | tee -a "$LOGFILE"
    else
        echo "  vllm: FAILED (rc=$RC)" | tee -a "$LOGFILE"
    fi
done

echo "=== Done $(date) ===" | tee -a "$LOGFILE"
echo "Results in results/"
ls results/*.json 2>/dev/null | wc -l
