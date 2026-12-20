#!/bin/zsh
# serve_locals.sh BUILD_FOLDER ENGINE(locals|mlx) SLOTS LOGFILE  -> Locals' server at origin/main on port 8399
WT=${WT:-$(cd "$(dirname "$0")/../../../.." && pwd)}
cd $WT
PYTHONPATH=$WT HF_HUB_OFFLINE=1 LOCALS_DISK_CACHE=0 exec ${PY:-python} -m locals.server \
  --model "$1" --engines "$2" --preload "$2" --slots "$3" --port 8399 --temp 0 > "$4" 2>&1
