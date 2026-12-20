#!/bin/zsh
# Runs waited_call2.py once no other model server is running and memory is free on two checks 30 s apart; gives up after 3 hours.
cd /Users/you/locals/results/ssd-research
free() { memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'; }
busy() { pgrep -f "locals.server|mtplx.server|mlx_lm.server" >/dev/null; }
end=$(( $(date +%s) + 10800 )); ok=0
until [ $ok -ge 2 ]; do
  if [ $(date +%s) -gt $end ]; then echo "gave up: memory never came free"; exit 4; fi
  if ! busy && [ "$(free)" -ge 70 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 30
done
echo "memory free $(free)%, starting"; /Users/you/locals/.venv/bin/python waited_call2.py
