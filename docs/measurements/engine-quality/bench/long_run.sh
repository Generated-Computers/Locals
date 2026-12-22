#!/bin/zsh
# long_run.sh LABEL BUILD ENGINE(locals|mlx) CHAT_EXTRA_JSON [MODES] : Locals' server on a build, then the sets in MODES (default: long)
Q=${Q:-$(cd "$(dirname "$0")/.." && pwd)}
L=$1 B=$2 ENG=$3 CX=$4
cd $Q
rm -f runs/${L}_guard.log.stop
zsh ${SERVE:-bench/serve_locals.sh} $B $ENG ${SLOTS:-4} $Q/runs/${L}_server.log &
(zsh bench/guard.sh "[l]ocals.server" runs/${L}_guard.log 5 ${LOAD_SWAP:-600} &)
until curl -s -m 2 http://127.0.0.1:8399/v1/models > /dev/null; do /bin/sleep 3; pgrep -f "[l]ocals.server" > /dev/null || { echo "server died while loading"; touch runs/${L}_guard.log.stop; exit 1; }; done
touch runs/${L}_guard.log.stop
MODEL=$(curl -s http://127.0.0.1:8399/v1/models | ${PY:-python} -c "import json,sys;print([m['id'] for m in json.load(sys.stdin)['data'] if 'thinking' not in m['id']][0])")
echo "model $MODEL"
MODES="${5:-long}" zsh bench/run_all.sh $L http://127.0.0.1:8399/v1 $MODEL $B/tokenizer.json ../runs/none.json ${SIZES:-1,2} "[l]ocals.server" --chat-extra "$CX" --at-once ${AT_ONCE:-2} ${LONG_SIZES:+--long-sizes=$LONG_SIZES} ${SPEED_TOKENS:+--speed-tokens=$SPEED_TOKENS}
pkill -f "[l]ocals.server"
tail -8 runs/$L.log | cut -c1-220
