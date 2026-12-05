#!/bin/bash
# 2026-11-23: after qfit-1123b.sh ends, run lfit-1123.sh then skip0-1123.sh. Stops on any GPU fault.
cd /e/freetoken-021/speedprobe || exit 1
Q=/c/Users/CyberODB/AppData/Local/Temp/claude/818a130ddf9a6b9d/72d1502c-2d4b-4a20-a76c-003861392ccf/tasks/bktuqwe71.output
until grep -q -E "^##### done|FAULT, stopping" $Q 2>/dev/null; do sleep 20; done
grep -q "FAULT, stopping" $Q && { echo "qfit faulted, not starting the rest"; exit 2; }
echo "##### chain [1/2] lfit-1123.sh"
bash lfit-1123.sh || { echo "lfit stopped rc=$?, not starting skip0"; exit 3; }
echo "##### chain [2/2] skip0-1123.sh"
bash skip0-1123.sh
echo "##### chain done rc=$?"
