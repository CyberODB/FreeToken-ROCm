#!/bin/bash
# 2026-11-23 item 7 follow-up: does --moe-locked-fetch 0 (locked layers CPU-only) ever win? Coder MXFP4 is the one model where it loads
# (1 expert layout; 40 of 48 layers locked). Runs after hostgap-1123.sh. Arms: card as is (auto), 0, 0.33; 2 reps interleaved, unstamped.
cd /e/freetoken-021/speedprobe || exit 1
Q=/c/Users/CyberODB/AppData/Local/Temp/claude/818a130ddf9a6b9d/72d1502c-2d4b-4a20-a76c-003861392ccf/tasks/bwa7g9agr.output
until grep -q -E "live files restored|not running" $Q 2>/dev/null; do sleep 20; done
grep -q -E "FAULT|not running" $Q && { echo "hostgap stopped on a fault, not running"; exit 2; }
CARD=Qwen3-Coder-REAP-25B-A3B-MXFP4_MOE-GGUF-Qwen3-Coder-REAP-25B-A3B-i1-co-fit
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0
for name in clf-auto-1 clf-0-1 clf-033-1 clf-auto-2 clf-0-2 clf-033-2; do
  i=$((i+1))
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  echo "##### [$i/6] $name | free RAM ${f} GB | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (6 - i + 1) * 2 )) min"
  extra=""; case $name in clf-0-*) extra="--moe-locked-fetch 0";; clf-033-*) extra="--moe-locked-fetch 0.33";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a coderlf0-1123.log
  if grep -q "ABORT: GPU fault" coderlf0-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('clf-'): r[j['name']]=j
ref=(r.get('clf-auto-1') or {}).get('tests',{}).get('decode',{}).get('text')
for n in sorted(r):
    j=r[n]; t=j.get('tests',{})
    if j.get('error'): print(n,'ERROR',str(j['error'])[:200]); continue
    print(n,'decode',t.get('decode',{}).get('decode_tps'),'p5k',t.get('p5k',{}).get('decode_tps'),'prefill',t.get('p5k',{}).get('prefill_tps'),'text same as auto-1:',t.get('decode',{}).get('text')==ref)
" 2>&1 | tee -a coderlf0-1123.log
grep -E '\"name\": \"clf-' /t/robot/state/gpu-guard/journal.jsonl | grep -E '\"ev\": \"(end|kill)\"' | cut -c1-160 | tee -a coderlf0-1123.log
echo "##### coderlf0 done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
