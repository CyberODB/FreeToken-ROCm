#!/bin/bash
# 2026-11-23 queue after slotq: 48K collapse check -> LFM2 tune + fit -> Qwopus tune + fit. One GPU job at a time.
# Stops at a GPU fault/reset. Fits write speedprobe/cards/*.md only; live OpenFT cards are not touched.
cd /e/freetoken-021 || exit 1
S=speedprobe
LFM2="E:/ai-models/ft-models/LiquidAI_LFM2-24B-A2B-GGUF/LFM2-24B-A2B-Q4_K_M.gguf"
QWOP="E:/ai-models/ft-models/Jackrong_Qwopus3.6-35B-A3B-v1-MTP-GGUF/Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf"
T0=$(date +%s)
step() { echo "[$1/6] $2 | elapsed $(( ($(date +%s) - T0) / 60 )) min | $(date +%H:%M)"; }
show() { grep -a --line-buffered "#####\|^\[[0-9]*/[0-9]*\]\|ABORT\|all done\|ERROR\|^  \[\|-> \|card:\|GPU reset\|STOP"; }
fault() { grep -aq "ABORT\|GPU resets in this fit\|Windows reset the GPU" "$1" && { echo "GPU FAULT/RESET in $1: queue stopped. Reboot before GPU work."; exit 1; }; }

until grep -aq "^all done\|ABORT" $S/slotq.log 2>/dev/null; do sleep 30; done
grep -aq ABORT $S/slotq.log && { echo "slotq hit ABORT: queue not started"; exit 1; }
sleep 30

step 1 "48K check LFM2: bf16 / chunk2048 / chunk32k at 30-48K"
py -u $S/recall.py --run d48 --arms bf16,chunk2048,chunk32k --ctx 30000,34000,40000,48000 2>&1 | tee $S/recall48.log | show
fault $S/recall48.log; sleep 20

step 2 "48K check Qwopus bf16 (LFM2-only or engine-wide?)"
py -u $S/recall.py --run d48q --card "Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit" --arms bf16 --ctx 30000,34000,40000,48000 2>&1 | tee $S/recall48q.log | show
fault $S/recall48q.log; sleep 20

step 3 "LFM2 tune (class lfm2moe-moe, new fetch flags)"
py -u scripts/ft-fit.py "$LFM2" --tune --max-runs 40 2>&1 | tee $S/fit-lfm2-tune.log | show
fault $S/fit-lfm2-tune.log; sleep 20

step 4 "LFM2 fit (pinned profile, needle-checked context)"
py -u scripts/ft-fit.py "$LFM2" --max-runs 30 2>&1 | tee $S/fit-lfm2.log | show
fault $S/fit-lfm2.log; sleep 20

step 5 "Qwopus tune (class qwen35moe-moe; old file backed up)"
cp -n $S/tune/qwen35moe-moe.json $S/tune/qwen35moe-moe.json.bak-20261123
py -u scripts/ft-fit.py "$QWOP" --tune --max-runs 40 2>&1 | tee $S/fit-qwopus-tune.log | show
fault $S/fit-qwopus-tune.log; sleep 20

step 6 "Qwopus fit"
py -u scripts/ft-fit.py "$QWOP" --max-runs 30 2>&1 | tee $S/fit-qwopus.log | show
fault $S/fit-qwopus.log
echo "queue all done | total $(( ($(date +%s) - T0) / 60 )) min"
