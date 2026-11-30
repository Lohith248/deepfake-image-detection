#!/bin/bash
# Resumable queue: each fit is skipped if its final dir exists. Usage: bash run_queue.sh FIT [FIT...]  (FIT = MEMBER:FOLD)
cd <WORKDIR>/code
export HF_HOME=<WORKDIR>/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
PY=<WORKDIR>/env/bin/python
for fit in "$@"; do
  m=${fit%%:*}; f=${fit##*:}
  if [ -d <WORKDIR>/runs/${m}_f${f} ]; then echo "$(date '+%F %T') SKIP $fit"; continue; fi
  # Shared host: wait until no other job holds GPU memory (other users). Never preempt anyone.
  while true; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 1500 ] && break; echo "$(date '+%F %T') WAIT gpu_used=${u}MiB before $fit"; sleep 60; done
  echo "$(date '+%F %T') START $fit"
  timeout -k 60 3600 $PY -B train_enc.py --member $m --fold $f --out <WORKDIR>/runs --manifest pool_manifest.csv --pool_dir <HOME>/<PREPARED_POOL_IMAGES> > <WORKDIR>/logs/${m}_f${f}.log 2>&1
  rc=$?; echo "$(date '+%F %T') END $fit rc=$rc"
  grep -h "ENC_METRICS" <WORKDIR>/logs/${m}_f${f}.log | cut -c1-200
  if [ "$m:$f" = "E1:0" ] && [ $rc -eq 0 ]; then
    a=$(grep -h ENC_METRICS <WORKDIR>/logs/E1_f0.log | sed 's/.*"original_auc": \([0-9.]*\).*/\1/')
    if awk "BEGIN{exit !($a < 0.85)}"; then echo "PILOT_FAIL E1 auc=$a: skipping E1 folds"; SKIPE1=1; fi
  fi
  if [ "$m" = "E1" ] && [ "${SKIPE1:-0}" = 1 ]; then continue; fi
done
echo "$(date '+%F %T') QUEUE_DONE"
