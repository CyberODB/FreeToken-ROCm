#!/bin/bash
# 2026-11-23 item 4: after chain-1123.sh ends, swap in the host-gap instrumentation (hostgap-patch.py side copies),
# run the live Qwopus card twice (stamped + marks + CPU timers; then unstamped CPU timers only), always restore live files.
cd /e/freetoken-021/speedprobe || exit 1
Q=/c/Users/CyberODB/AppData/Local/Temp/claude/818a130ddf9a6b9d/72d1502c-2d4b-4a20-a76c-003861392ccf/tasks/blsyi180h.output
until grep -q -E "^##### chain done|faulted|stopped rc=" $Q 2>/dev/null; do sleep 20; done
grep -q -E "faulted|FAULT" $Q lfit-1123.log skip0-1123.log 2>/dev/null && { echo "a GPU fault happened in the chain, not running"; exit 2; }
P=../python/freetoken
FILES="engine/graph.py kernel/graph_stamps.py spec/runner.py scheduler/scheduler.py"
for f in $FILES; do cp -p $P/$f $P/$f.bak-20261123-hostgap || exit 3; done
restore() { for f in $FILES; do cp -p $P/$f.bak-20261123-hostgap $P/$f; done; echo "== live files restored"; }
trap restore EXIT
for f in $FILES; do cp $P/$f.edit-hostgap-20261123 $P/$f || exit 4; done
echo "== instrumentation in place"
CARD=Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M-fit
freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
i=0
for name in hg-stamps-1123 hg-cpu-1123; do
  i=$((i+1))
  for w in $(seq 1 18); do f=$(freegb | tr -d '\r'); [ "$f" -ge 12 ] && break; sleep 10; done
  echo "##### [$i/2] $name | free RAM ${f} GB"
  case $name in
    hg-stamps-*) FT_HOSTGAP_MARKS=1 FT_HOSTGAP_CPU=64 py -u mathprobe.py --card $CARD --tests decode,p5k --name $name 2>&1 | tee -a hostgap-1123.log;;
    *) FT_HOSTGAP_CPU=64 py -u mathprobe.py --card $CARD --no-stamps --tests decode,p5k --name $name 2>&1 | tee -a hostgap-1123.log;;
  esac
  if grep -q "ABORT: GPU fault" hostgap-1123.log; then echo "FAULT, stopping"; exit 2; fi
done
for name in hg-stamps-1123 hg-cpu-1123; do echo "== $name"; grep -h -E "graph-stamps\] [0-9]+ steps|hostgap-cpu" $name.log 2>/dev/null | cut -c1-700 | tail -6; done | tee -a hostgap-1123.log
echo "##### hostgap done"
