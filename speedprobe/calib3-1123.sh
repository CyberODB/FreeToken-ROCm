#!/bin/bash
# 2026-11-23 layer calibration: one stamped run per card (layercalib.py), cards unchanged.
cd /e/freetoken-021 || exit 1
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
t0=$(date +%s); i=0; N=3
for card in Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit Qwen3-Coder-REAP-25B-A3B-MXFP4_MOE-GGUF-Qwen3-Coder-REAP-25B-A3B-i1-co-fit LFM2-24B-A2B-Q4_K_M-fit; do
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  i=$((i+1))
  echo "##### [$i/$N] $card | free RAM ${f} GB | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (N - i + 1) * 4 )) min"
  py -u speedprobe/layercalib.py --card $card --tests decode,p5k 2>&1 | tee -a speedprobe/calib3-1123.log
  if grep -q "ABORT: GPU fault" speedprobe/calib3-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
echo "##### calib3 done | elapsed $(( ($(date +%s) - t0) / 60 )) min"
