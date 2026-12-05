#!/bin/bash
# 2026-11-27, T:/robot/docs/30 step 2: one cheap ft-fit per chat model that has no fit card that loaded, so most models
# get a card. pilot = REAP-48-v2 + Whittle (control: its 11-07 card loaded; --tag whittle-c1124 keeps that card).
# batch = the 13 models (small and dense first; the qwen35moe class last, held until step 1 passes).
# Each fit: --max-runs 2 --no-slots --no-parallel --reserve-gib auto --fresh --ctx 65536 (or the model's max if lower).
#
#   Git Bash:    bash /e/freetoken-021/speedprobe/fit-batch-1127.sh pilot        (then the same with batch)
#   PowerShell:  & 'C:\Program Files\Git\bin\bash.exe' /e/freetoken-021/speedprobe/fit-batch-1127.sh pilot
#   Options after the mode: DRY=1 (--plan-only: no GPU, no RAM bar, writes only fitbatch-1127/dry/), BAR=<GB> (free RAM
#   bar, default 21), STEP1=ok (run qwen35moe models before step 1 passes), ONLY=<name> (one model, run even if it
#   ended OK or NOCONFIG before), QUIET=1 (ft-fit output to its log only). Tests only: FTFIT=<stub ft-fit.py>,
#   FB_OUT=<output folder> (also skips card backups).
#
# Run it like step 1: AI off, nothing else on the GPU. It exits at once under the RAM bar and waits up to 10 min for the
# bar before each model; if RAM stays low it stops, and a rerun continues there.
# Out: speedprobe/fitbatch-1127/summary.tsv (a row per fit) and <name>.log + <name>.json; cards in speedprobe/cards (a
# card it replaces is kept once as <name>.md.bak-1127). A rerun skips models that ended OK or NOCONFIG, retries the rest.
# It stops at 2 GPU resets in the batch: the PC needs a look before more GPU runs. After a Ctrl+C, press AI-Off.
# The logs and JSONs hold args and env: a Claude session reads summary.tsv, this script's output and ft-coverage only.

MODE=""
for a in "$@"; do
  case "$a" in
    pilot|batch) MODE=$a ;;
    DRY=*|BAR=*|STEP1=*|ONLY=*|QUIET=*|FTFIT=*|FB_OUT=*) export "$a" ;;
    *) echo "unknown argument: $a (give pilot or batch, then KEY=value options)"; exit 1 ;;
  esac
done
cd /e/freetoken-021 || exit 1
DRY=${DRY:-}; QUIET=${QUIET:-}; ONLY=${ONLY:-}; BAR=${BAR:-21}; FTFIT=${FTFIT:-scripts/ft-fit.py}
BASE=${FB_OUT:-speedprobe/fitbatch-1127}
SUM=$BASE/summary.tsv
RUN=$BASE; [ -n "$DRY" ] && RUN=$BASE/dry
HELPER=speedprobe/fit-batch-res.py

# path|tag (tag empty = ft-fit's own slug of the file). E: Hugging Face folders where there is one: ft-fit looks for an
# mmproj and MTP heads next to the file. T: for the three that are only on T: (slower load).
PILOT=(
  'E:\ai-models\ft-models\crucible-labs_Qwen3.6-35B-A3B-REAP-48-v2-GGUF\Qwen3.6-35B-A3B-REAP-48-v2-GGUF-REAP-48-v2.gguf|'
  'E:\ai-models\ft-models\mradermacher_Qwen3.6-Whittle-25B-A3B-GGUF\Qwen3.6-Whittle-25B-A3B-GGUF-IQ4_XS.gguf|whittle-c1124'
)
BATCH=(
  'E:\ai-models\ft-models\library_qwen3\qwen3-0.6b.gguf|'
  'E:\ai-models\ft-models\yuxinlu1_gemma-4-12B-coder-fable5-composer2.5-v1-GGUF\gemma-4-12B-coder-fable5-composer2.5-v1-GGUF-Q4_K_M.gguf|gemma-4-12b-coder-fable5-q4-k-m'
  'E:\ai-models\ft-models\mradermacher_Qwen3.8-9B-Distill-uncensored-heretic-GGUF\Qwen3.8-9B-Distill-uncensored-heretic-GGUF-Q8_0.gguf|'
  'T:\ai-models\gguf\local\Qwythos-9B-v2-MTP-Q8_0.gguf|'
  'T:\ai-models\gguf\local\Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-plusIQ-TOOLS-NEO-MAX-MTP-Q8_0.gguf|qwen3-5-9b-defiant-fable-heretic-mtp-q8-0'
  'E:\ai-models\ft-models\vmarcelo_Qwen3.8-27B-MIX_GGUF\Qwen3.8-27B-IQ3-MIX.gguf|'
  'E:\ai-models\ft-models\hitsfmdj_Qwen3.8-27B-GGUF-4.2BPW-16GB\Qwen3.8-27B-GGUF-4.2BPW-16GB-4.2BPW-16GB.gguf|qwen38-27b-4-2bpw'
  'T:\ai-models\gguf\local\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-IQ3_M.gguf|qwen3-8-27b-turbofcfusion-neo-coder-iq3-m'
  'E:\ai-models\ft-models\WhiskyAKM_LFM2.5-24B-A2B-NVFP4-GGUF\LFM2.5-24B-A2B-NVFP4-GGUF-lfm2.5-24b-a2b-nvfp4.gguf|'
  'E:\ai-models\ft-models\crucible-labs_Qwen3.6-35B-A3B-REAP-48-v2-GGUF\Qwen3.6-35B-A3B-REAP-48-v2-GGUF-REAP-48-v2.gguf|'
  'E:\ai-models\ft-models\Accio-Lab_occamy-1.0-GGUF\occamy-1.0-IQ3_M.gguf|'
  'E:\ai-models\ft-models\unsloth_Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-MTP-GGUF-UD-IQ4_NL.gguf|'
  'E:\ai-models\ft-models\HauhauCS_Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive\Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_NL.gguf|qwen3-6-35b-a3b-uncensored-hauhaucs-iq4-nl'
)
case $MODE in
  pilot) LIST=("${PILOT[@]}") ;;
  batch) LIST=("${BATCH[@]}") ;;
  *) echo "usage: fit-batch-1127.sh pilot|batch [DRY=1] [BAR=21] [STEP1=ok] [ONLY=<name>] [QUIET=1]"; exit 1 ;;
esac
N=${#LIST[@]}
mkdir -p "$RUN" || exit 1

freegb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" 2>/dev/null | tr -d '\r'; }
above() { [ "$1" -ge "$BAR" ] 2>/dev/null; }  # false when the reading failed
last() { [ -f "$SUM" ] && awk -F'\t' -v n="$1" '$2 == n {o = $3} END {print o}' "$SUM"; }
row() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M')" "$name" "$1" "$mins" "${f:-?}" "$resets" "$2" >> "$SUM"; }
trap 'echo; echo "!! stopped by Ctrl+C. Press AI-Off in case a server is still up; a rerun continues here."; exit 130' INT

# step 1 gate for the qwen35moe class: class-ab-1124.sh finished and no flag hurts
STEP1_WHY=""
if [ "${STEP1:-}" != ok ]; then
  if ! grep -q "##### class-ab done" speedprobe/class-ab-1124.log 2>/dev/null; then
    STEP1_WHY="step 1 (class-ab-1124.sh) has not finished"
  else
    V=$(py -I speedprobe/class-ab-sum.py 2>/dev/null | grep "verdict:")
    if [ -z "$V" ] || echo "$V" | grep -q -E "HURTS|MIXED|incomplete|under the RAM bar"; then
      STEP1_WHY="step 1 did not pass"
      echo "step 1 verdicts (lf, bp, both):"; echo "$V"
      echo "If a flag hurts, set its \"keep\" to false in speedprobe/tune/qwen35moe-moe.json, then rerun with STEP1=ok."
    fi
  fi
fi

T0=$(date +%s)
f=""
if [ -z "$DRY" ]; then
  f=$(freegb)
  if ! above "$f"; then
    echo "free RAM ${f:-?} GB is under the ${BAR} GB bar. Free RAM first (AI-Off, close apps), or add BAR=<GB>. Nothing ran."
    exit 1
  fi
  [ -f "$SUM" ] || printf 'date\tname\toutcome\tminutes\tfree_ram_gb\tgpu_resets\tresult\n' > "$SUM"
fi

i=0; ran=0; run_s=0; total=0; declare -A seen
for e in "${LIST[@]}"; do
  i=$((i+1)); path=${e%%|*}; tag=${e#*|}
  IFS='|' read -r name card class ctx <<< "$(py -I "$HELPER" pre "$path" "$tag" 2>&1 | tail -n 1)"
  hold=""
  case $ctx in ''|*[!0-9]*) hold="fit-batch-res.py pre failed: $name"; name="model-$i" ;; esac
  [ -n "$ONLY" ] && [ "$name" != "$ONLY" ] && continue
  mins=0; resets=0
  prev=$(last "$name")
  if [ -z "$hold" ]; then
    if [ "$card" = missing ]; then hold="model file not found"
    elif [ -n "${seen[$name]:-}" ]; then hold="same name twice in this list"
    elif [ -z "$ONLY" ] && { [ "$prev" = OK ] || [ "$prev" = NOCONFIG ]; }; then
      seen[$name]=1; echo "##### [$i/$N] $name | done earlier ($prev): skipped (ONLY=$name reruns it)"; continue
    elif [ "${card%%:*}" = clash ]; then hold="cards/$name.md names another file (${card#clash:}): give this model a --tag"
    fi
  fi
  seen[$name]=1
  gate=""; [ "$class" = qwen35moe-moe ] && gate=$STEP1_WHY
  if [ -n "$DRY" ]; then
    echo "##### [$i/$N] $name | class $class | ctx $ctx | card $card"
    [ -n "$hold" ] && { echo "  HELD: $hold"; continue; }
  else
    [ -z "$hold" ] && hold=$gate
    if [ -n "$hold" ]; then
      echo "##### [$i/$N] $name | HELD: $hold"; row HELD "$hold"; continue
    fi
    f=$(freegb); w=0
    while ! above "$f" && [ $w -lt 60 ]; do
      [ $w -eq 0 ] && echo "  waiting up to 10 min for ${BAR} GB free RAM (now ${f:-?} GB)"
      sleep 10; w=$((w+1)); f=$(freegb)
    done
    if ! above "$f"; then
      row HELD "free RAM ${f:-?} GB, under the ${BAR} GB bar for 10 min"
      echo "!! free RAM stayed under ${BAR} GB: stopping. Free RAM and rerun; it continues here."; exit 3
    fi
    eta=""; [ $ran -gt 0 ] && eta=" | ETA ~$(( run_s / ran * (N - i + 1) / 60 )) min (rough: later models are bigger)"
    echo "##### [$i/$N] $name | free RAM ${f} GB | elapsed $(( ($(date +%s) - T0) / 60 )) min$eta"
    [ "$card" = same ] && [ -z "${FB_OUT:-}" ] && cp -n "speedprobe/cards/$name.md" "speedprobe/cards/$name.md.bak-1127"
  fi

  res=$RUN/$name.json; log=$RUN/$name.log
  rm -f "$res"
  args=("$path" --ctx "$ctx" --max-runs 2 --no-slots --no-parallel --reserve-gib auto --fresh --result "$res")
  [ -n "$tag" ] && args+=(--tag "$tag")
  [ -n "$DRY" ] && args+=(--plan-only)
  t1=$(date +%s)
  if [ -n "$QUIET" ]; then py -u "$FTFIT" "${args[@]}" > "$log" 2>&1; rc=$?
  else py -u "$FTFIT" "${args[@]}" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}; fi
  s=$(( $(date +%s) - t1 )); mins=$(awk -v s=$s 'BEGIN {printf "%.1f", s / 60}')
  IFS='|' read -r outcome resets nums <<< "$(py -I "$HELPER" post "$res" "$rc" 2>&1 | tail -n 1)"
  case $outcome in OK|NOCONFIG|STOPPED|SIZE|PLAN|CRASH) ;; *) nums="fit-batch-res.py post failed: $outcome"; outcome=CRASH; resets=0 ;; esac
  lr=$(grep -c -E "\.\. GPU reset: waiting|GPU resets in this fit: stopping" "$log" 2>/dev/null)
  [ "${lr:-0}" -gt "${resets:-0}" ] 2>/dev/null && resets=$lr

  if [ -n "$DRY" ]; then
    echo "  $outcome: $nums${gate:+ | a real run holds it: $gate}"
    continue
  fi
  row "$outcome" "$nums"
  echo "  => $outcome in $mins min: $nums"
  ran=$((ran + 1)); run_s=$((run_s + s)); total=$((total + resets))
  if [ "$outcome" = STOPPED ] || [ "$total" -ge 2 ]; then
    echo "!! $total GPU resets in this batch: stopping. The PC needs a look before more GPU runs."; exit 2
  fi
done

echo "##### fit-batch $MODE done | elapsed $(( ($(date +%s) - T0) / 60 )) min"
if [ -z "$DRY" ]; then
  echo "latest result per model (summary.tsv):"
  awk -F'\t' 'NR > 1 {o[$2] = $3 "  " $2 "  " $7} END {for (k in o) print "  " o[k]}' "$SUM" | sort
  if [ -z "${FB_OUT:-}" ]; then py -I scripts/ft-coverage.py | tail -n 2; fi
fi
exit 0
