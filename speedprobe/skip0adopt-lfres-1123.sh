#!/bin/bash
# 2026-11-23: (a) adopt skip0 (user OK 11:05) once the Coder locked-fetch test is done; (b) LFM2: is the fit's 140 tok/s real
# when the desktop holds more VRAM? Theory: fit ran at night (desktop 1.6 GiB), today desktop 2.35 GiB, so ratio 0.90 + reserve 1
# spills ~0.8 GiB into shared memory (journal shared 3.0 vs 2.2 GiB). Test fit flags with --desktop-reserve-gb auto (desktop use + 0.5).
# Undo skip0: cp -p $H.bak-20261123-skip0 $H; mv $C/$B $C/edit-skip0-20261123-$B; mv $C/old-skip0-20261123-$B $C/$B;
#             mv $C/old-skip0-20261123-$B64 $C/$B64
cd /e/freetoken-021/speedprobe || exit 1
Q=/c/Users/CyberODB/AppData/Local/Temp/claude/818a130ddf9a6b9d/72d1502c-2d4b-4a20-a76c-003861392ccf/tasks/bkrgrs1bq.output
until grep -q -E "coderlf0 done|not running|FAULT" $Q 2>/dev/null; do sleep 20; done
grep -q -E "FAULT|not running" $Q && { echo "coder test stopped on a fault, not adopting, not running"; exit 2; }
H=../python/freetoken/kernel/csrc/jit/fast_index_copy.cuh
C=../.tvm-ffi-cache
B=freetoken__fast_index_copy_multi_1024_8_b31a958c1bb736c4
B64=freetoken__fast_index_copy_multi_1024_64_fe657c5da575ce25
cmp -s $H $H.bak-20261123-skip0 || { echo "live header is not the old one, stopping"; exit 3; }
[ -d $C/edit-skip0-20261123-$B ] || { echo "new build dir missing, stopping"; exit 3; }
cp -p $H.edit-skip0-20261123 $H && mv $C/$B $C/old-skip0-20261123-$B && mv $C/edit-skip0-20261123-$B $C/$B && mv $C/$B64 $C/old-skip0-20261123-$B64 || { echo "ADOPT FAILED midway"; exit 4; }
echo "== skip0 adopted (header + 1024_8 build swapped; 1024_64 build moved aside so it rebuilds)"
CARD=LFM2-24B-A2B-Q4_K_M-fit
FIT='--memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4 --desktop-reserve-gb auto'
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0
for name in lr-live-1 lr-auto-1 lr-live-2 lr-auto-2; do
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1))
  echo "##### [$i/4] $name | free RAM ${f} GB | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (4 - i + 1) * 2 )) min"
  extra=""; case $name in lr-auto-*) extra="$FIT";; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a lfres-1123.log
  if grep -q "ABORT: GPU fault" lfres-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    try: j=json.loads(l)
    except Exception: continue
    if j.get('name','').startswith('lr-'): r[j['name']]=j
v={}
for l in open('/t/robot/state/gpu-guard/journal.jsonl',encoding='utf-8'):
    try: j=json.loads(l)
    except Exception: continue
    if j.get('ev')=='vram' and j.get('name','').startswith('lr-'): v.setdefault(j['name'],[]).append(j)
ref=(r.get('lr-live-1') or {}).get('tests',{}).get('decode',{}).get('text')
for n in sorted(r):
    t=r[n].get('tests',{}); x=v.get(n,[{}])
    print(n,'decode',t.get('decode',{}).get('decode_tps'),'p5k',t.get('p5k',{}).get('decode_tps'),'prefill',t.get('p5k',{}).get('prefill_tps'),
          'text=live-1' if t.get('decode',{}).get('text')==ref else 'text differs',
          'maxVRAM',max(y.get('used_gib',0) for y in x),'maxshared',max(y.get('shared_gib',0) for y in x))
" 2>&1 | tee -a lfres-1123.log
grep -h "Desktop VRAM reserve" lr-*.log 2>/dev/null | cut -c1-200 | tee -a lfres-1123.log
echo "##### lfres done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
