#!/bin/bash
# 2026-11-23 (after the 00:16 hang): pin gate -> LFM2 tune + fit -> Qwopus tune + fit. The 48K check is skipped for now.
# One GPU job at a time. Stops at a GPU fault/reset. Fits write speedprobe/cards/*.md and speedprobe/tune/*.json only;
# live OpenFT cards (openft/state/saved.json) are not touched. Old cards/tune file are backed up first (*.bak-20261123).
cd /e/freetoken-021 || exit 1
S=speedprobe
export FT_GUARD_DIR="T:/robot/state/gpu-guard"
LFM2="E:/ai-models/ft-models/LiquidAI_LFM2-24B-A2B-GGUF/LFM2-24B-A2B-Q4_K_M.gguf"
QWOP="E:/ai-models/ft-models/Jackrong_Qwopus3.6-35B-A3B-v1-MTP-GGUF/Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf"
SNAP="E:/freetoken-021/speedprobe/benchbw/benchbw-614c6444.json"
T0=$(date +%s)
step() { echo "[$1/5] $2 | elapsed $(( ($(date +%s) - T0) / 60 )) min | $(date +%H:%M)"; }
show() { grep -a --line-buffered "#####\|^\[[0-9]*/[0-9]*\]\|ABORT\|all done\|ERROR\|^  \[\|-> \|card:\|GPU reset\|STOP"; }
fault() { grep -aq "ABORT\|GPU resets in this fit\|Windows reset the GPU" "$1" && { echo "GPU FAULT/RESET in $1: queue stopped. Reboot before GPU work."; exit 1; }; }

for f in cards/lfm2-24b-a2b-q4-k-m.md cards/qwopus3-6-35b-a3b-v1-mtp-q3-k-m.md tune/qwen35moe-moe.json tune/lfm2moe-moe.json; do
  [ -f "$S/$f" ] && cp -n "$S/$f" "$S/$f.bak-20261123"
done

step 1 "pin gate: one short LFM2 decode with --moe-bench-profile, the log must show the profile was read"
py scripts/gpu-guard.py --name pingate-lfm2 --profile debug --timeout 1500 -- \
  py -u scripts/ft-speedprobe.py pingate-lfm2 --model "$LFM2" --no-base-args --tests decode \
  --args "--max-seq-len-override 65536 --moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536 --desktop-reserve-gb 1 --moe-bench-profile $SNAP" \
  2>&1 | tee $S/pingate.log | show
fault $S/pingate.log
grep -aq "benchbw profile read:" $S/pingate-lfm2.log || { echo "PIN GATE FAILED: no 'benchbw profile read:' in $S/pingate-lfm2.log. Queue stopped."; exit 1; }
echo "pin gate OK: $(grep -a -m1 -o 'benchbw profile read:.*' $S/pingate-lfm2.log)"; sleep 20

step 2 "LFM2 tune (class lfm2moe-moe, fetch flags)"
py -u scripts/ft-fit.py "$LFM2" --tune --ctx 65536 --reserve-gib 1 --fresh --max-runs 40 2>&1 | tee $S/fit-lfm2-tune.log | show
fault $S/fit-lfm2-tune.log; sleep 20

step 3 "LFM2 fit (pinned profile, needle-checked context)"
py -u scripts/ft-fit.py "$LFM2" --ctx 65536 --reserve-gib 1 --fresh --max-runs 30 2>&1 | tee $S/fit-lfm2.log | show
fault $S/fit-lfm2.log; sleep 20

step 4 "Qwopus tune (class qwen35moe-moe; old file backed up)"
py -u scripts/ft-fit.py "$QWOP" --tune --ctx 65536 --reserve-gib auto --fresh --max-runs 40 2>&1 | tee $S/fit-qwopus-tune.log | show
fault $S/fit-qwopus-tune.log; sleep 20

step 5 "Qwopus fit"
py -u scripts/ft-fit.py "$QWOP" --ctx 65536 --reserve-gib auto --fresh --max-runs 30 2>&1 | tee $S/fit-qwopus.log | show
fault $S/fit-qwopus.log
echo "queue all done | total $(( ($(date +%s) - T0) / 60 )) min"
