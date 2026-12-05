#!/bin/bash
# 2026-11-23 items 5+6.
# 5: Qwopus layers 0-1 (Q5_K down, 60-64% hit, CPU-locked by auto) -> pinned GPU path instead; lock 18 and 22 in their place.
#    auto locks 0-17,23-39 (pins 18-22); test locks 2-18,22-39 (pins 0,1,19,20,21). Card unchanged.
# 6: Coder-REAP card with vs without --moe-bench-profile benchbw-5b101c80.json. Card unchanged.
cd /e/freetoken-021/speedprobe || exit 1
QW=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
CO=Qwen3-Coder-REAP-25B-A3B-MXFP4_MOE-GGUF-Qwen3-Coder-REAP-25B-A3B-i1-co-fit
L=$(py -c "print(','.join(str(i) for i in range(40) if i not in (0,1,19,20,21)))")
BP='--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json'
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0; N=8
for name in l01-qpin-3 l01-qlive-3 bp-cbp-3 bp-clive-3 l01-qpin-4 l01-qlive-4 bp-cbp-4 bp-clive-4; do
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1))
  echo "##### [$i/$N] $name | free RAM ${f} GB | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (N - i + 1) * 3 )) min"
  case $name in
    l01-qlive-*) card=$QW; extra="";;
    l01-qpin-*)  card=$QW; extra="--moe-cpu-layers $L";;
    bp-clive-*)  card=$CO; extra="";;
    bp-cbp-*)    card=$CO; extra="$BP";;
  esac
  py -u mathprobe.py --card $card --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a l01bp2-1123.log
  if grep -q "ABORT: GPU fault" l01bp2-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
py C:/Users/CyberODB/AppData/Local/Temp/claude/818a130ddf9a6b9d/72d1502c-2d4b-4a20-a76c-003861392ccf/scratchpad/l01sum.py 2>&1 | tee -a l01bp2-1123.log
echo "##### l01bp reps 3-4 done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
