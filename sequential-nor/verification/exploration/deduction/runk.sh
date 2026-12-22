#!/bin/zsh
# Certificates of the route table with exact windows (Table "Certificates" of the paper):
#   cc -O2 -o rt5 rt5.c;  K=13 BK=5 ./runk.sh "12 20 1" "12 20 2" "8 40 71" ...      (arguments "m T seed", noise 0, n0 = 4)
# K = top window in blocks (default 7), BK = bottom window (default 0), TS=1 lets the top window raise Phi (fails).
# Prints R3, Phi(empty), and the line "REACH ... (max d) => R3 >= certificate".
cd "$(dirname "$0")"
B=${B:-./rt5}
for a in "$@"; do set -- ${=a}; t0=$(date +%s)
  echo "== K ${K:-7} BOTK ${BK:-0} TOPSET ${TS:-0}: m $1 T $2 seed $3"
  UN=1 KC=0 ETC=1 SELF=511 DROP=1 DUMPB=1 DLO=$(( $2 - 2 )) TOPK=${K:-7} TOPSET=${TS:-0} BOTK=${BK:-0} EX=1 REX=2 $B 4 $1 $2 0 $3 2>&1 | grep -E 'R3 [0-9]|REACH|^    reach' | sed -E 's/W - Phi in (\[[^]]*\]).*/W - Phi in \1/' | cut -c1-200
  echo "   ($(( $(date +%s) - t0 )) s)"; done
