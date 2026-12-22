#!/bin/zsh
# Logs, every 10 s, the memory of Python jobs on this Mac that are not this benchmark's (other work).
OUT=${Q:-$(cd "$(dirname "$0")/.." && pwd)}/runs/other_jobs.log
while true; do
  ps -Ao rss,pcpu,command | awk -v t="$(date +%H:%M:%S)" '/python/ && !/locals.server|client.py|ref_score|hf_get|mtplx|omlx|engine-bench|uv\/archive|awk/ && $1 > 500000 {printf "%s %.1f GB %s%% %s %s\n", t, $1/1048576, $2, $4, $5}' >> $OUT
  sleep 10
done
