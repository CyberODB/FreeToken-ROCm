#!/bin/bash
# 2026-11-23: LFM2 shortconv cast hoist, new vs old (.bak), text byte-for-byte + speed. Stops at the first GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
D=../python/freetoken/models/lfm2
cp -p $D/shortconv.py $D/shortconv.py.edit-casts-20261123
t0=$(date +%s)
run() {  # $1 = step, $2 = name
  el=$(( ($(date +%s) - t0) / 60 ))
  echo "##### [$1/2] $2 | elapsed $el min | ETA ~$(( (2 - $1 + 1) * 5 )) min"
  py -u mathprobe.py --card LFM2-24B-A2B-Q4_K_M-fit --no-stamps --tests decode,p5k,c2 --name "$2" 2>&1 | tee -a lfcast-1123.log
  if grep -q "ABORT: GPU fault" lfcast-1123.log; then echo "FAULT, stopping"; restore; exit 2; fi
}
restore() { cp -p $D/shortconv.py.edit-casts-20261123 $D/shortconv.py; echo "restored new shortconv.py"; }
run 1 lf-cast-new
cp -p $D/shortconv.py.bak-20261123-casts $D/shortconv.py
run 2 lf-cast-old
restore
py -c "
import json
r={}
for l in open('results.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('name') in ('lf-cast-new','lf-cast-old'): r[j['name']]=j
n,o=r['lf-cast-new']['tests'],r['lf-cast-old']['tests']
for k in o:
    a,b=n.get(k,{}),o[k]
    if not isinstance(b,dict): continue
    f='text' if 'text' in b else ('texts' if 'texts' in b else None)
    same = (a.get(f)==b.get(f) and b.get(f) is not None) if f else None
    print(k,'new',a.get('decode_tps'),'old',b.get('decode_tps'),'text identical' if same else ('TEXT DIFFERS' if same is False else 'no text'))
" 2>&1 | tee -a lfcast-1123.log
echo "##### done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
