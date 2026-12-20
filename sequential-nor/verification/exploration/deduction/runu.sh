#!/bin/zsh
# Fractional line charges (a variant that fails, Section "A real bottleneck"): runu.sh UN KC ETC n0 m T eps seed
# e.g. ./runu.sh 2 1 2 4 8 40 0 71  (a line edge costs KC/UN rounds); SELF from the environment, default 511.
cd "$(dirname "$0")"
B=${B:-./rt5}; U=$1 K=$2 E=$3; shift 3
t0=$(date +%s)
echo "== UN $U KC $K ETC $E SELF ${SELF:-511}: $*"
UN=$U KC=$K ETC=$E SELF=${SELF:-511} DROP=1 DUMPB=1 DLO=$(( $3 - 2 )) TOPK=7 EX=1 REX=${REX:-2} $B "$@" 2>&1 | grep -E '^SELF|R3 [0-9]|REACH|^    reach' | sed -E 's/W - Phi in (\[[^]]*\]).*/W - Phi in \1/' | cut -c1-220
echo "   ($(( $(date +%s) - t0 )) s)"
