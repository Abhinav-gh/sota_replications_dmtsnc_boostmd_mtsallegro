#!/bin/bash
# run_job.sh NAME GPU ENV CMD...  : run one job on one GPU, from the Frost repo root ($FROST).
# Log in data/logs/jobs/NAME.log, exit code in NAME.exit, start and end stamps in NAME.time.
set -u
NAME=$1; GPU=$2; ENVN=$3; shift 3
cd "${FROST:?set FROST to the Frost repo root}"
J=data/logs/jobs; mkdir -p $J
unset LD_PRELOAD LD_LIBRARY_PATH   # each environment brings its own CUDA libraries (pip wheels)
if [ "$ENVN" = fennol ]; then
  export VIRTUAL_ENV=$PWD/.venvs/frost-fennol PATH=$PWD/.venvs/frost-fennol/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
  unset LD_LIBRARY_PATH CUDA_HOME
else
  source scripts/env.sh "$ENVN" >/dev/null 2>&1
  export TORCH_CUDA_ARCH_LIST=8.0  # A100 is sm_80
fi
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$PWD/src OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "start $(date -Is) gpu=$GPU env=$ENVN cmd=$*" > $J/$NAME.time
"$@" > $J/$NAME.log 2>&1
rc=$?
echo $rc > $J/$NAME.exit
echo "end $(date -Is) rc=$rc" >> $J/$NAME.time
