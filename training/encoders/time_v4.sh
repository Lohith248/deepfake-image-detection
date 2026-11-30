#!/bin/bash
# E-G3 timing on <GPU_HOST> (RTX 5060 Ti). Usage: bash time_v4.sh PKG IMAGES OUT PYTHON REPEATS SPEC...   (SPEC = CONFIG:PRECISION, e.g. K4:fp32 K4:fp16)
# End to end (process start to exit), shipped script, batch 64, workers 0, TF32 off (set in the script).
PKG=$1; IMG=$2; OUT=$3; PY=$4; REP=$5; shift 5; mkdir -p $OUT
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
for spec in "$@"; do K=${spec%%:*}; P=${spec##*:}; for r in $(seq 1 $REP); do
  s=$(date +%s.%N)
  $PY -B $PKG/inference_script.py --test_dir $IMG --weights $PKG/model_weights.pt --output $OUT/$K.$P.r$r.csv --configuration $K --encoder_precision $P > $OUT/$K.$P.r$r.out 2> $OUT/$K.$P.r$r.err
  rc=$?; e=$(date +%s.%N)
  echo "{\"config\":\"$K\",\"enc_precision\":\"$P\",\"run\":$r,\"rc\":$rc,\"wall_s\":$(echo "$e - $s" | bc),\"stdout\":$(tail -1 $OUT/$K.$P.r$r.out)}" | tee -a $OUT/timing_runs.jsonl
done; done
