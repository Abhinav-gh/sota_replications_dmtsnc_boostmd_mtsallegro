#!/bin/bash
# Public datasets and model files the three reproductions need. Run from the Frost repo root with FROST set.
set -u
cd "${FROST:?set FROST to the Frost repo root}"
D=data/datasets; mkdir -p $D/spice_dipeptides $D/3bpa $D/water_cheng2019 $D/spice2 data/baselines/dmts third_party/fennol-pmc
c() { curl -sSfL --retry 5 -o "$1" "$2" && echo "OK $1 $(stat -c %s "$1")" || echo "FAIL $1 $2"; }
# BoostMD: SPICE dipeptides, alanine dipeptide structure
c $D/spice_dipeptides/dipeptides.hdf5 https://raw.githubusercontent.com/openmm/spice-dataset/main/dipeptides/dipeptides.hdf5
c $D/spice_dipeptides/ala_dipeptide_cid141892.sdf "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/141892/SDF?record_type=3d"
c $D/3bpa/dataset_3BPA.tar.gz https://github.com/davkovacs/BOTNet-datasets/raw/main/dataset_3BPA.tar.gz && tar -xzf $D/3bpa/dataset_3BPA.tar.gz -C $D/3bpa
# MTS-Allegro: revPBE0-D3 water (Cheng et al. 2019), converted to A and eV
for f in training-set.zip files_description.md NOTE; do c $D/water_cheng2019/$f https://archive.materialscloud.org/records/eg3pn-1fw83/files/$f; done
(cd $D/water_cheng2019 && unzip -oq training-set.zip)
PYTHONPATH=src .venvs/frost-nequip/bin/python experiments/e14_baselines/cheng_water_convert.py $D/water_cheng2019
# DMTS-NC: FeNNix-Bio1(M) and FeNNol's MACE-OFF23(S) port, the water boxes and DHFR
L=https://raw.githubusercontent.com/FeNNol-tools/FeNNol-PMC/main
c third_party/fennol-pmc/fennix-bio1M.fnx $L/FENNIX-BIO1/fennix-bio1M.fnx
c third_party/fennol-pmc/mace_off_small.fnx $L/MACE-OFF23/mace_off_small.fnx
mkdir -p third_party/fennol-pmc/v1.0
for f in train_bio1M.yaml train_bio1S.yaml energy_references.py; do c third_party/fennol-pmc/v1.0/$f $L/FENNIX-BIO1/v1.0/$f; done
R=https://raw.githubusercontent.com/FeNNol-tools/FeNNol/main/examples/md
for b in watersmall waterbig waterhuge; do c data/baselines/dmts/$b.xyz $R/$b/$b.xyz; c data/baselines/dmts/$b.input.yaml $R/$b/input.yaml; done
c data/baselines/dmts/watersmall.gr.dat.ref $R/watersmall/gr.dat.ref
c data/baselines/dmts/dhfr2.xyz $R/dhfr/dhfr2.xyz
# DMTS-NC students: SPICE 2.0.1 (37.5 GB) from its Hugging Face mirror, md5-checked against Zenodo record 10975225
c $D/spice2/SPICE-2.0.1.hdf5 https://huggingface.co/datasets/StructureCloud/SPICE2/resolve/main/raw/SPICE-2.0.1.hdf5
want=$(curl -s https://zenodo.org/api/records/10975225 | python3 -c "import json,sys; print([f['checksum'] for f in json.load(sys.stdin)['files']][0].split(':')[1])")
[ "$(md5sum $D/spice2/SPICE-2.0.1.hdf5 | cut -d' ' -f1)" = "$want" ] && echo SPICE2_OK || echo SPICE2_MD5_MISMATCH
