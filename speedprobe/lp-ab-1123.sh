#!/bin/bash
# 2026-11-23 --moe-layer-profile A/B, 4 interleaved pairs per card, cards unchanged.
# Pass (set before the run): mean decode >= live +2%, decode up in >=3/4 pairs, p5k mean not below live -2%.
cd /e/freetoken-021/speedprobe || exit 1
QW=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
CO=Qwen3-Coder-REAP-25B-A3B-MXFP4_MOE-GGUF-Qwen3-Coder-REAP-25B-A3B-i1-co-fit
QP='--moe-layer-profile E:\freetoken-021\speedprobe\layerprof\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.json'
CP='--moe-layer-profile E:\freetoken-021\speedprobe\layerprof\qwen3-coder-reap-25b-a3b-mxfp4-moe-gguf-qwen3-coder-reap-25b.json'
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
RUNS=""
for r in 1 2 3 4; do RUNS="$RUNS lp-qlive-$r lp-qprof-$r"; done
for r in 1 2 3 4; do RUNS="$RUNS lp-clive-$r lp-cprof-$r"; done
t0=$(date +%s); i=0; N=16
for name in $RUNS; do
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1))
  echo "##### [$i/$N] $name | free RAM ${f} GB | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (N - i + 1) * 3 )) min"
  case $name in
    lp-qlive-*) card=$QW; extra="";;
    lp-qprof-*) card=$QW; extra="$QP";;
    lp-clive-*) card=$CO; extra="";;
    lp-cprof-*) card=$CO; extra="$CP";;
  esac
  py -u mathprobe.py --card $card --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a lp-ab-1123.log
  grep -h "layer profile pins\|moe-layer-profile.*not used" $name.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-260 | tee -a lp-ab-1123.log
  if grep -q "ABORT: GPU fault" lp-ab-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
echo "##### lp-ab done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
