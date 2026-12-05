#!/bin/bash
# 2026-11-23 ~02:40: LFM2 tune resume (numeric text rule now present; renamed locked-fetch labels) -> LFM2 fit resume.
# No --fresh: runs already in speedprobe/fit/*.jsonl with the same args are reused. Writes cards/*.md and tune/*.json only.
cd /e/freetoken-021 || exit 1
S=speedprobe
export FT_GUARD_DIR="T:/robot/state/gpu-guard"
LFM2="E:/ai-models/ft-models/LiquidAI_LFM2-24B-A2B-GGUF/LFM2-24B-A2B-Q4_K_M.gguf"
T0=$(date +%s)
step() { echo "[$1/2] $2 | elapsed $(( ($(date +%s) - T0) / 60 )) min | $(date +%H:%M)"; }
show() { grep -a --line-buffered "#####\|^\[[0-9]*/[0-9]*\]\|ABORT\|all done\|ERROR\|^  \[\|-> \|card:\|GPU reset\|STOP"; }
fault() { grep -aq "ABORT\|GPU resets in this fit\|Windows reset the GPU" "$1" && { echo "GPU FAULT/RESET in $1: queue stopped. Reboot before GPU work."; exit 1; }; }

for f in cards/lfm2-24b-a2b-q4-k-m.md cards/lfm2-24b-a2b-q4-k-m-tune.md tune/lfm2moe-moe.json; do
  [ -f "$S/$f" ] && cp -n "$S/$f" "$S/$f.bak-20261123b"
done

step 1 "LFM2 tune resume"
py -u scripts/ft-fit.py "$LFM2" --tune --ctx 65536 --reserve-gib 1 --max-runs 40 2>&1 | tee $S/fit-lfm2-tune2.log | show
fault $S/fit-lfm2-tune2.log; sleep 20

step 2 "LFM2 fit resume"
py -u scripts/ft-fit.py "$LFM2" --ctx 65536 --reserve-gib 1 --max-runs 30 2>&1 | tee $S/fit-lfm2-2.log | show
fault $S/fit-lfm2-2.log
echo "queue all done | total $(( ($(date +%s) - T0) / 60 )) min"
