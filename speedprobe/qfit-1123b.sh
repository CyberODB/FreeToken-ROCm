#!/bin/bash
# 2026-11-23 rerun of qfit-1123.sh: runs 2-3 there were guard kills (host RAM < 0.7 GiB at load, back-to-back starts).
# Same arms, 3 reps each, and before each run wait (max 3 min) until free RAM >= 12 GB. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
CARD=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
FIT='--moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json'
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0
for name in qf2-live-1 qf2-fit-1 qf2-live-2 qf2-fit-2 qf2-live-3 qf2-fit-3; do
  i=$((i+1))
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$i/6] $name | free RAM ${f} GB | elapsed $el min | ETA ~$(( (6 - i + 1) * 2 )) min"
  extra=""; case $name in qf2-fit-*) extra="$FIT";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a qfit-1123b.log
  if grep -q "ABORT: GPU fault" qfit-1123b.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('qf2-'): r[j['name']]=j['tests']
for n in sorted(r): print(n, 'decode', r[n]['decode'].get('decode_tps'), 'p5k', r[n]['p5k'].get('decode_tps'), 'prefill', r[n]['p5k'].get('prefill_tps'))
" 2>&1 | tee -a qfit-1123b.log
grep -E '\"name\": \"qf2-' /t/robot/state/gpu-guard/journal.jsonl | grep -E '\"ev\": \"(end|kill)\"' | cut -c1-160 | tee -a qfit-1123b.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
