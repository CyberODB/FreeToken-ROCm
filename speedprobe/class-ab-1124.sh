#!/bin/bash
# 2026-11-24, T:/robot/docs/30 step 1: do the qwen35moe class tune flags (tune/qwen35moe-moe.json, kept from the 11-23
# Qwopus tune) help or hurt a qwen35moe model they were not tuned on?
# Card: Distill IQ3_M's stamped live card (hybrid, --moe-cpu-layers auto, neither flag on it).
# Arms, 4 interleaved reps each: live | +locked-fetch 0.33 | +bench-profile 5b101c80 | both (what a fit gets from the
# class file). The card and the tune file are not changed.
# It exits at once if free RAM is under the bar (21 GB, set on 11-23 for Qwopus; BAR=<GB> overrides). Each run then
# waits up to 10 min for the bar. A run that starts under it is marked UNDER-BAR (rerun it).
# Run from Git Bash: bash /e/freetoken-021/speedprobe/class-ab-1124.sh   (summary: py class-ab-sum.py)
# The log holds the card's args (mathprobe prints them): a Claude session reads results through class-ab-sum.py only.
cd /e/freetoken-021/speedprobe || exit 1
CARD=qwen3.8-35b-a3b-distill
LF='--moe-locked-fetch 0.33'
BP='--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json'
LOG=class-ab-1124.log
BAR=${BAR:-21}
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
f=$(freegb | tr -d '\r')
if ! [ "$f" -ge $BAR ] 2>/dev/null; then
  echo "free RAM ${f} GB is under the ${BAR} GB bar. Free RAM first (AI-Off), or run with BAR=<GB> for a lower bar."
  exit 1
fi
[ -f $LOG ] && mv $LOG $LOG.$(date +%m%d-%H%M)
names=""
for r in 1 2 3 4; do names="$names cab-live-$r cab-lf-$r cab-bp-$r cab-both-$r"; done
t0=$(date +%s); i=0; N=16
for name in $names; do
  for w in $(seq 1 60); do
    f=$(freegb | tr -d '\r'); [ "$f" -ge $BAR ] 2>/dev/null && break
    [ $w -eq 1 ] && echo "  waiting up to 10 min for ${BAR} GB free RAM (now ${f} GB)" | tee -a $LOG
    sleep 10
  done
  i=$((i+1)); low=""; [ "$f" -ge $BAR ] 2>/dev/null || low=" UNDER-BAR"  # also when the reading failed
  echo "##### [$i/$N] $name | free RAM ${f} GB$low | elapsed $(( ($(date +%s) - t0) / 60 )) min | ETA ~$(( (N - i + 1) * 3 )) min" | tee -a $LOG
  case $name in
    cab-live-*) extra="";;
    cab-lf-*)   extra="$LF";;
    cab-bp-*)   extra="$BP";;
    cab-both-*) extra="$LF $BP";;
  esac
  py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name --extra "$extra" 2>&1 | tee -a $LOG
  if grep -q "ABORT: GPU fault" $LOG; then echo "FAULT, stopping"; exit 2; fi
done
py -u class-ab-sum.py 2>&1 | tee -a $LOG
echo "##### class-ab done | elapsed $(( ($(date +%s) - t0) / 60 )) min" | tee -a $LOG
