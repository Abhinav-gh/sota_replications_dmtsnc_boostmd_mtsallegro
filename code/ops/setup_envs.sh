#!/bin/bash
# The three Python environments for the reproductions. Run from the Frost repo root with FROST set. Needs uv.
#   frost-mace    BoostMD (MACE-OFF23-M reference, cuEquivariance) and Frost itself (the Frost-vs-BoostMD runs)
#   frost-nequip  MTS-Allegro (NequIP / Allegro)
#   frost-fennol  DMTS-NC (FeNNol, JAX with CUDA 13; CPU torch for fennol_train)
set -u
cd "${FROST:?set FROST to the Frost repo root}"
UV=${UV:-uv}; export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
unset LD_PRELOAD LD_LIBRARY_PATH
$UV python install 3.12
build() {  # name lockfile
  local v=.venvs/frost-$1
  $UV venv --python 3.12 "$v" && VIRTUAL_ENV=$v $UV pip install -r "$2" && VIRTUAL_ENV=$v $UV pip install -e . --no-deps \
    && echo "ENV_OK $1"
}
# the mace lock file pins an optional local FlashTP build; it is not used here
grep -v "flashtp-e3nn @ file://" configs/env/requirements-mace.lock.txt > /tmp/requirements-mace.txt
build mace /tmp/requirements-mace.txt &
build nequip configs/env/requirements-nequip.lock.txt &
( v=.venvs/frost-fennol
  $UV venv --python 3.12 $v && VIRTUAL_ENV=$v $UV pip install "jax[cuda13]" h5py ase numpy scipy \
    "fennol @ git+https://github.com/FeNNol-tools/FeNNol.git" \
  && VIRTUAL_ENV=$v $UV pip install torch --index-url https://download.pytorch.org/whl/cpu \
  && VIRTUAL_ENV=$v $UV pip install --no-deps e3nn-jax && echo "ENV_OK fennol" ) &   # e3nn-jax: FeNNol's MACE-OFF23 port
wait
# the mace lock file pins both nvidia-nccl-cu12 and -cu13, which write the same libnccl.so.2; torch 2.14+cu130 needs cu13's
VIRTUAL_ENV=.venvs/frost-mace $UV pip install --reinstall --no-deps nvidia-nccl-cu13==2.30.7
