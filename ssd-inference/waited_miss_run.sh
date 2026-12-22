#!/bin/zsh
# Runs waited_miss.py once no other model server is running and memory is free on two checks 30 s apart (gives up after
# 3 hours); writes the temporary record file (738 MB) first and deletes it at the end.
cd /Users/you/locals/results/ssd-research
REC="/tmp/ssd-research-scratch/rec.bin"
free() { memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'; }
busy() { pgrep -f "locals.server|mtplx.server|mlx_lm.server" >/dev/null; }
end=$(( $(date +%s) + 10800 )); ok=0
until [ $ok -ge 2 ]; do
  if [ $(date +%s) -gt $end ]; then echo "gave up: memory never came free"; exit 4; fi
  if ! busy && [ "$(free)" -ge 70 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 30
done
echo "memory free $(free)%, starting"
/Users/you/locals/.venv/bin/python mkrec.py "$REC" 7 23 && ./evict "$REC"
ROUNDS=3 ARMS=wait,spec2,spec3 TAG=waited_miss3 /Users/you/locals/.venv/bin/python waited_miss.py "$REC"; rc=$?
rm -f "$REC" "$REC.json"; echo "record file deleted, exit $rc"
