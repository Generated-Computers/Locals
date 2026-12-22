#!/bin/zsh
# guard.sh PATTERN LOG [LINE] : while a server loads, kill it at once under LINE% free memory (default 7) or +600 MB swap.
PAT=$1 LOG=$2 LINE=${3:-7} SW=${4:-600}
free() { memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}'; }
swap() { sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}'; }
S0=$(swap)
while /bin/sleep 1; do
  f=$(free); w=$(swap); echo "$(date +%H:%M:%S) $f $w" >> $LOG
  if [ "$f" -lt $LINE ] || { [ $((w - S0)) -ge $SW ] && [ "$f" -lt 10 ]; }; then echo "guard: free $f%, swap $w (was $S0): killing" >> $LOG; pkill -9 -f "$PAT"; break; fi
  [ -f $LOG.stop ] && break
done
