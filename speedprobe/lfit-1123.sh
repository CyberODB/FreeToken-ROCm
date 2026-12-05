#!/bin/bash
# 2026-11-23: LFM2 live card vs fit-card flags (ratio 0.90, bench profile 614c6444, hybrid-max-fetch 2, locked-max-fetch 4),
# and the same at ctx 36864 (KV handed back to experts). 2 reps each, unstamped. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
CARD=LFM2-24B-A2B-Q4_K_M-fit
FIT='--memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4'
CTX='--kv-reserve-tokens 36864 --max-seq-len-override 36864'
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0
for name in lf-live-1 lf-fit-1 lf-fit36-1 lf-live-2 lf-fit-2 lf-fit36-2; do
  for w in $(seq 1 18); do f=$(freegb | tr -d ''); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1)); el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$i/6] $name | elapsed $el min | ETA ~$(( (6 - i + 1) * 2 )) min"
  case $name in lf-fit36-*) extra="$FIT $CTX";; lf-fit-*) extra="$FIT";; *) extra="";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a lfit-1123.log
  if grep -q "ABORT: GPU fault" lfit-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('lf-live-') or j.get('name','').startswith('lf-fit'): r[j['name']]=j['tests']
b=r.get('lf-live-1',{}).get('decode',{}).get('text')
for n in sorted(r): print(n, 'decode', r[n]['decode'].get('decode_tps'), 'p5k', r[n]['p5k'].get('decode_tps'), 'prefill', r[n]['p5k'].get('prefill_tps'), 'text=live-1' if r[n]['decode'].get('text')==b else 'text differs')
" 2>&1 | tee -a lfit-1123.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
