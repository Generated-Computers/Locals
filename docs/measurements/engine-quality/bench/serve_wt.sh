#!/bin/zsh
# serve_wt.sh BUILD_FOLDER ENGINE SLOTS LOGFILE : as serve_locals.sh, with Locals' code from the worktree $WT
cd $WT
PYTHONPATH=$WT HF_HUB_OFFLINE=1 LOCALS_DISK_CACHE=0 exec ${PY:-python} -m locals.server \
  --model "$1" --engines "$2" --preload "$2" --slots "$3" --port 8399 --temp 0 > "$4" 2>&1
