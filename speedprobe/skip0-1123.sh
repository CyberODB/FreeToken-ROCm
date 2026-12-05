#!/bin/bash
# 2026-11-23: item 2 gather skip0 (skip host-flag spin + fence when valid_length==0), new vs old on the LFM2 live card
# (no MTP, so decode text must be byte-identical). Header and JIT build dir swapped together (JIT records no header deps).
# Always ends on the OLD header + build. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
H=../python/freetoken/kernel/csrc/jit/fast_index_copy.cuh
C=../.tvm-ffi-cache
B=freetoken__fast_index_copy_multi_1024_8_b31a958c1bb736c4
CARD=LFM2-24B-A2B-Q4_K_M-fit
use_new() { cp -p $H.edit-skip0-20261123 $H && mv $C/$B $C/old-skip0-20261123-$B && mv $C/edit-skip0-20261123-$B $C/$B && echo "== NEW skip0 in place"; }
use_old() { cp -p $H.bak-20261123-skip0 $H && mv $C/$B $C/edit-skip0-20261123-$B && mv $C/old-skip0-20261123-$B $C/$B && echo "== OLD restored"; }
cmp -s $H $H.bak-20261123-skip0 || { echo "live header is not the .bak (old) one, stopping"; exit 3; }
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0
for name in s0-new-1 s0-old-1 s0-new-2 s0-old-2; do
  for w in $(seq 1 18); do f=$(freegb | tr -d ''); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1)); el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$i/4] $name | elapsed $el min | ETA ~$(( (4 - i + 1) * 2 )) min"
  case $name in s0-new-*) use_new || exit 4;; esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name 2>&1 | tee -a skip0-1123.log
  case $name in s0-new-*) use_old || exit 5;; esac
  if grep -q "ABORT: GPU fault" skip0-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name','').startswith('s0-'): r[j['name']]=j['tests']
b=r['s0-old-1']['decode']['text']
for n in sorted(r): print(n, 'decode', r[n]['decode'].get('decode_tps'), 'p5k', r[n]['p5k'].get('decode_tps'), 'text=old-1' if r[n]['decode']['text']==b else 'TEXT DIFFERS')
" 2>&1 | tee -a skip0-1123.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
