#!/bin/bash
# 2026-11-23: Qwopus live card with vs without --speculative-token-map (unstamped), 2 reps each. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
CARD=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
MAP='--speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin'
t0=$(date +%s); i=0
for name in tm-base-1 tm-map-1 tm-base-2 tm-map-2; do
  i=$((i+1)); el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$i/4] $name | elapsed $el min | ETA ~$(( (4 - i + 1) * 3 )) min"
  extra=""; case $name in tm-map-*) extra="$MAP";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a tmap-1123.log
  if grep -q "ABORT: GPU fault" tmap-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('tm-'): r[j['name']]=j['tests']
for n in sorted(r): print(n, 'decode', r[n]['decode'].get('decode_tps'), 'p5k', r[n]['p5k'].get('decode_tps'), 'prefill', r[n]['p5k'].get('prefill_tps'))
b=r['tm-base-1']['decode']['text']
print('decode text same as tm-base-1:', {n: r[n]['decode']['text']==b for n in r})
" 2>&1 | tee -a tmap-1123.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
