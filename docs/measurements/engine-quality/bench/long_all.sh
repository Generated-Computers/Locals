#!/bin/zsh
# long_all.sh: set L on every engine whose build is on this Mac, one server at a time
Q=${Q:-$(cd "$(dirname "$0")/.." && pwd)}
cd $Q
INK=$HOME/models/Inkling-2-Mini-MLX-nvfp4
Q4=$HOME/models/Qwen4-35B-A3B-MLX-mixed-3-4bit-cal
wait_free() { for i in $(seq 60); do f=$(memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}'); [ "$f" -ge 60 ] && return; /bin/sleep 5; done; }
for job in "$@"; do
  wait_free
  case $job in
    inkling_locals) zsh bench/long_run.sh inkling_locals_${SUF:-long} $INK locals '{}' "${MODES:-long}" ;;
    inkling_mlx) zsh bench/long_run.sh inkling_mlx_${SUF:-long} $INK mlx '{}' "${MODES:-long}" ;;
    qwen4_locals) LOCALS_QWEN4_DRAFT=0 LONG_SIZES=1000,2000,3000 zsh bench/long_run.sh qwen4_locals_cal_${SUF:-long} $Q4 locals '{"reasoning_effort":"none"}' "${MODES:-long}" ;;
    qwen4_mlx) LONG_SIZES=1000,2000,3000 zsh bench/long_run.sh qwen4_mlx_cal_${SUF:-long} $Q4 mlx '{"reasoning_effort":"none"}' "${MODES:-long}" ;;
    inkling_llamacpp)
      L=inkling_llamacpp_${SUF:-long}
      rm -f runs/${L}_guard.log.stop
      llama-server -m $HOME/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q4_K.gguf -a inkling -ngl 99 -fa on -np 1 -c 20480 --port 8399 > runs/${L}_server.log 2>&1 &
      (zsh bench/guard.sh "[l]lama-server" runs/${L}_guard.log 5 &)
      until curl -s -m 2 http://127.0.0.1:8399/v1/models | grep -q inkling; do /bin/sleep 3; pgrep -f "[l]lama-server" > /dev/null || { echo "server died while loading"; break; }; done
      touch runs/${L}_guard.log.stop
      pgrep -f "[l]lama-server" > /dev/null && MODES="${MODES:-long}" zsh bench/run_all.sh $L http://127.0.0.1:8399/v1 inkling $INK/tokenizer.json ../runs/none.json 1 "[l]lama-server" --chat-extra '{"reasoning_effort":"none"}'
      pkill -f "[l]lama-server" ;;
  esac
  echo "== $job done"; /bin/sleep 5
done
