#!/bin/zsh
# probe_run.sh LABEL SIZES [DOCS] : Locals' server on the Qwen4 build (env passes through), then ctx_probe.py
Q=${Q:-$(cd "$(dirname "$0")/.." && pwd)}
L=$1; cd $Q
B=${BUILD:-$HOME/models/Qwen4-35B-A3B-MLX-mixed-3-4bit-cal}
rm -f runs/${L}_guard.log.stop
echo "before: $(memory_pressure | tail -1) $(sysctl -n vm.swapusage)"
LOCALS_QWEN4_DRAFT=0 LOCALS_MEMLOG=1 WT=${WT:-} zsh ${SERVE:-bench/serve_locals.sh} $B locals ${SLOTS:-4} $Q/runs/${L}_server.log &
(zsh bench/guard.sh "[l]ocals.server" runs/${L}_guard.log 5 1024 &)
until curl -s -m 2 http://127.0.0.1:8399/v1/models > /dev/null; do /bin/sleep 3; pgrep -f "[l]ocals.server" > /dev/null || { echo "server died while loading"; touch runs/${L}_guard.log.stop; exit 1; }; done
touch runs/${L}_guard.log.stop
${PY:-python} bench/ctx_probe.py $2 ${3:-1}
pkill -f "[l]ocals.server"
/bin/sleep 3; echo "after: $(memory_pressure | tail -1) $(sysctl -n vm.swapusage)"
