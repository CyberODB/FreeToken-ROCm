#!/bin/bash
# 2026-11-23: Qwopus live card (token map) vs live + fit-card fetch flags (locked-fetch 0.33 + bench profile 5b101c80), same ctx/cache-auto, 2 reps each, unstamped. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
CARD=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
FIT='--moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json'
t0=$(date +%s); i=0
for name in qf-live-1 qf-fit-1 qf-live-2 qf-fit-2; do
  i=$((i+1)); el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$i/4] $name | elapsed $el min | ETA ~$(( (4 - i + 1) * 2 )) min"
  extra=""; case $name in qf-fit-*) extra="$FIT";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a qfit-1123.log
  if grep -q "ABORT: GPU fault" qfit-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('qf-'): r[j['name']]=j['tests']
for n in sorted(r): print(n, 'decode', r[n]['decode'].get('decode_tps'), 'p5k', r[n]['p5k'].get('decode_tps'), 'prefill', r[n]['p5k'].get('prefill_tps'))
" 2>&1 | tee -a qfit-1123.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
