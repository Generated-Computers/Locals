#!/bin/zsh
# run_all.sh LABEL BASE MODEL_ID TOKENIZER_JSON PROMPTS_JSON SIZES SERVER_PATTERN [client args...]
# The three sets against a server that is already up. Stops (and kills the server) under LINE% free memory (default
# 5, chosen on 16 December for the 16-18 GB models) or when swap has grown by 1 GB since the start.
cd "$(dirname "$0")"
PY=${PY:-python}
LABEL=$1 BASE=$2 MODEL=$3 TOK=$4 PROMPTS=$5 SIZES=$6 PAT=$7; shift 7
OUT=../runs/$LABEL
free() { memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}'; }
echo "$LABEL: free memory $(free)% at start, swap $(sysctl -n vm.swapusage | awk '{print $6}')" | tee $OUT.log
swap() { sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}'; }
SWAP0=$(swap)
: > $OUT.mem
( low=0; while sleep 4; do f=$(free); w=$(swap); echo "$(date +%H:%M:%S) $f $w" >> $OUT.mem
    if [ "$f" -lt ${LINE:-5} ]; then low=$((low+1)); else low=0; fi
    # (the swap line counts only under 10% free memory: chosen on 16 December, evening, after it stopped
    # a run at 31% free on the one-time move of other apps to swap)
    if [ $low -ge 2 ] || { [ $((w - SWAP0)) -ge 1024 ] && [ "$f" -lt 10 ]; }; then
      echo "free memory $f%, swap $w MB (was $SWAP0): stopping the server" >> $OUT.log; pkill -f "$PAT"; break; fi
  done ) &
WATCH=$!
for mode in ${=MODES:-fid speed task}; do
  extra=()
  [ $mode = fid ] && extra=(--prompts $PROMPTS)
  [ $mode = speed ] && extra=(--sizes $SIZES)
  [ $mode = speed ] && pkill -STOP -f "[h]f_get.py"   # (no download beside a timed set)
  $PY -u client.py $mode --base $BASE --model $MODEL --tokenizer $TOK --label $LABEL --out ${OUT}_$mode.json $extra "$@" 2>&1 \
    | perl -pe '$|=1; $_=substr($_,0,230)."\n" if length($_)>231' >> $OUT.log || { echo "$mode failed" >> $OUT.log; break; }
  [ $mode = speed ] && pkill -CONT -f "[h]f_get.py"
  echo "after $mode: free $(free)%" >> $OUT.log
done
kill $WATCH 2>/dev/null
echo "lowest free memory: $(awk '{print $2}' $OUT.mem | sort -n | head -1)%; swap $(sysctl -n vm.swapusage | awk '{print $6}')" >> $OUT.log
touch $OUT.done
