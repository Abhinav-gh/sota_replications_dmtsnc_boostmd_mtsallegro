# Exact command of every job whose log is in logs/

Each job ran as `bash code/ops/run_job.sh <name> <gpu> <env> <command>` from the Frost repo root (`$FROST`; `$WORK` is its parent directory). `.seg1` / `.seg2` are one run continued from its checkpoint (`--resume`).

## boostmd

- `boostmd_data_md_s0`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 0/6
  ```
- `boostmd_data_md_s1`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 1/6
  ```
- `boostmd_data_md_s2`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 2/6
  ```
- `boostmd_data_md_s3`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 3/6
  ```
- `boostmd_data_md_s4`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 4/6
  ```
- `boostmd_data_md_s5`
  ```
  python experiments/e14_baselines/boostmd.py md --shard 5/6
  ```
- `boostmd_train_test_p8u2`
  ```
  bash -c python experiments/e14_baselines/boostmd.py train --model boost --run-tag _p8u --eq7 unit --eq8 paper && python experiments/e14_baselines/boostmd.py train --model boost --run-tag _p8u2 --init-from boost_p8u/best.pt --eq7 unit --eq8 paper --w-e 30000 --w-f 100 --lr 1e-4 --epochs 100 && python experiments/e14_baselines/boostmd.py test --run-tag _p8u2 --xsplus-tag _s2b
  ```
- `boostmd_time_p8u2`
  ```
  python experiments/e14_baselines/boostmd.py time --run-tag _p8u2 --xsplus-tag _s2b
  ```
- `boostmd_metad_reference`
  ```
  python experiments/e14_baselines/boostmd.py metad --engine ref --ps 5000 --checkpoint-ps 50 --resume
  ```
- `boostmd_metad_p8u2`
  ```
  python experiments/e14_baselines/boostmd.py metad --engine boost --run-tag _p8u2 --ps 2500 --checkpoint-ps 50 --resume
  ```
- `boostmd_stab_5ns_p8u2.seg1`
  ```
  python experiments/e14_baselines/boostmd.py stab --ps 5000 --run-tag _p8u2 --checkpoint-ps 50 --resume --stab-tag _5ns_p8u2
  ```
- `boostmd_stab_5ns_p8u2.seg2`
  ```
  python experiments/e14_baselines/boostmd.py stab --ps 5000 --run-tag _p8u2 --checkpoint-ps 50 --resume --stab-tag _5ns_p8u2
  ```

## dmts_nc

- `dmtsnc_label_fennix_s0`
  ```
  python experiments/e14_baselines/dmts_nc.py label --shard 0/4
  ```
- `dmtsnc_label_fennix_s1`
  ```
  python experiments/e14_baselines/dmts_nc.py label --shard 1/4
  ```
- `dmtsnc_label_fennix_s2`
  ```
  python experiments/e14_baselines/dmts_nc.py label --shard 2/4
  ```
- `dmtsnc_label_fennix_s3`
  ```
  python experiments/e14_baselines/dmts_nc.py label --shard 3/4
  ```
- `dmtsnc_label_maceoffS_s0`
  ```
  python experiments/e14_baselines/dmts_nc.py label --teacher third_party/fennol-pmc/mace_off_small.fnx --label-dir labels_maceoffS --shard 0/2
  ```
- `dmtsnc_label_maceoffS_s1`
  ```
  python experiments/e14_baselines/dmts_nc.py label --teacher third_party/fennol-pmc/mace_off_small.fnx --label-dir labels_maceoffS --shard 1/2
  ```
- `dmtsnc_train_nc2_paper`
  ```
  fennol_train data/baselines/dmts_nc/train_student_nc2_paper.yaml
  ```
- `dmtsnc_train_nc2_ours`
  ```
  fennol_train data/baselines/dmts_nc/train_student_nc2_ours.yaml
  ```
- `dmtsnc_train_nc2_mo_paper`
  ```
  fennol_train data/baselines/dmts_nc/train_student_nc2_mo_paper.yaml
  ```
- `dmtsnc_train_nc2_mo_ours`
  ```
  fennol_train data/baselines/dmts_nc/train_student_nc2_mo_ours.yaml
  ```
- `dmtsnc_nc2p_table1_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 5 --ps 200 --tag nc_nc2p_small_1-5
  ```
- `dmtsnc_nc2p_table1_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 6 --ps 200 --tag nc_nc2p_small_1-6
  ```
- `dmtsnc_nc2p_table1_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1.625 --k 4 --ps 200 --tag nc_nc2p_small_1.625-6.5
  ```
- `dmtsnc_nc2p_table1_3`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 7 --ps 200 --tag nc_nc2p_small_1-7
  ```
- `dmtsnc_nc2p_table1_4`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 5 --ps 100 --tag nc_nc2p_big_1-5
  ```
- `dmtsnc_nc2p_table1_5`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 6 --ps 100 --tag nc_nc2p_big_1-6
  ```
- `dmtsnc_nc2p_table1_6`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1.625 --k 4 --ps 100 --tag nc_nc2p_big_1.625-6.5
  ```
- `dmtsnc_nc2p_table1_7`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 7 --ps 100 --tag nc_nc2p_big_1-7
  ```
- `dmtsnc_nc2p_table1_8`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 5 --ps 50 --tag nc_nc2p_huge_1-5
  ```
- `dmtsnc_nc2p_table1_9`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 6 --ps 50 --tag nc_nc2p_huge_1-6
  ```
- `dmtsnc_nc2p_table1_10`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1.625 --k 4 --ps 50 --tag nc_nc2p_huge_1.625-6.5
  ```
- `dmtsnc_nc2p_table1_11`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 7 --ps 50 --tag nc_nc2p_huge_1-7
  ```
- `dmtsnc_nc2o_table1_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 5 --ps 200 --tag nc_nc2o_small_1-5
  ```
- `dmtsnc_nc2o_table1_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 6 --ps 200 --tag nc_nc2o_small_1-6
  ```
- `dmtsnc_nc2o_table1_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1.625 --k 4 --ps 200 --tag nc_nc2o_small_1.625-6.5
  ```
- `dmtsnc_nc2o_table1_3`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1 --k 7 --ps 200 --tag nc_nc2o_small_1-7
  ```
- `dmtsnc_nc2o_table1_4`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 5 --ps 100 --tag nc_nc2o_big_1-5
  ```
- `dmtsnc_nc2o_table1_5`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 6 --ps 100 --tag nc_nc2o_big_1-6
  ```
- `dmtsnc_nc2o_table1_6`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1.625 --k 4 --ps 100 --tag nc_nc2o_big_1.625-6.5
  ```
- `dmtsnc_nc2o_table1_7`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 7 --ps 100 --tag nc_nc2o_big_1-7
  ```
- `dmtsnc_nc2o_table1_8`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 5 --ps 50 --tag nc_nc2o_huge_1-5
  ```
- `dmtsnc_nc2o_table1_9`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 6 --ps 50 --tag nc_nc2o_huge_1-6
  ```
- `dmtsnc_nc2o_table1_10`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1.625 --k 4 --ps 50 --tag nc_nc2o_huge_1.625-6.5
  ```
- `dmtsnc_nc2o_table1_11`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 7 --ps 50 --tag nc_nc2o_huge_1-7
  ```
- `dmtsnc_nc2p_table2_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 4 --ps 20 --sample-fs 1000 --tag nc_nc2p_dhfr_1-4
  ```
- `dmtsnc_nc2p_table2_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 5 --ps 20 --sample-fs 1000 --tag nc_nc2p_dhfr_1-5
  ```
- `dmtsnc_nc2p_table2_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.25 --k 4 --ps 20 --sample-fs 1000 --tag nc_nc2p_dhfr_1.25-5
  ```
- `dmtsnc_nc2p_table2_3`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.1 --k 5 --ps 20 --sample-fs 1000 --tag nc_nc2p_dhfr_1.1-5.5
  ```
- `dmtsnc_nc2p_table2_4`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 7 --h-friction 0.01 --ps 20 --sample-fs 1000 --tag nc_nc2p_dhfr_hhf_1-7
  ```
- `dmtsnc_nc2o_table2_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 4 --ps 20 --sample-fs 1000 --tag nc_nc2o_dhfr_1-4
  ```
- `dmtsnc_nc2o_table2_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 5 --ps 20 --sample-fs 1000 --tag nc_nc2o_dhfr_1-5
  ```
- `dmtsnc_nc2o_table2_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.25 --k 4 --ps 20 --sample-fs 1000 --tag nc_nc2o_dhfr_1.25-5
  ```
- `dmtsnc_nc2o_table2_3`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.1 --k 5 --ps 20 --sample-fs 1000 --tag nc_nc2o_dhfr_1.1-5.5
  ```
- `dmtsnc_nc2o_table2_4`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1 --k 7 --h-friction 0.01 --ps 20 --sample-fs 1000 --tag nc_nc2o_dhfr_hhf_1-7
  ```
- `dmtsnc_nc2p_table4_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 10 --h-friction 0.01 --ps 50 --tag nc_nc2p_big_hhf_1-10
  ```
- `dmtsnc_nc2p_table4_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 10 --h-friction 0.01 --ps 50 --tag nc_nc2p_huge_hhf_1-10
  ```
- `dmtsnc_nc2o_table4_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 10 --h-friction 0.01 --ps 50 --tag nc_nc2o_big_hhf_1-10
  ```
- `dmtsnc_nc2o_table4_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1 --k 10 --h-friction 0.01 --ps 50 --tag nc_nc2o_huge_hhf_1-10
  ```
- `dmtsnc_nc2p_table6_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1.2 --k 5 --ps 200 --tag ncmo_nc2p_small_1.2-6
  ```
- `dmtsnc_nc2p_table6_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1.2 --k 5 --ps 100 --tag ncmo_nc2p_big_1.2-6
  ```
- `dmtsnc_nc2p_table6_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1.2 --k 5 --ps 50 --tag ncmo_nc2p_huge_1.2-6
  ```
- `dmtsnc_nc2p_table6_3`
  ```
  env XLA_PYTHON_CLIENT_ALLOCATOR=platform python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.25 --k 4 --ps 20 --sample-fs 1000 --tag ncmo_nc2p_dhfr_1.25-5 --teacher-skin 1.0 --student-skin 1.0
  ```
- `dmtsnc_nc2o_table6_0`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/watersmall.xyz --cell 18.643 --dt 1.2 --k 5 --ps 200 --tag ncmo_nc2o_small_1.2-6
  ```
- `dmtsnc_nc2o_table6_1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1.2 --k 5 --ps 100 --tag ncmo_nc2o_big_1.2-6
  ```
- `dmtsnc_nc2o_table6_2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterhuge.xyz --cell 49.323 --dt 1.2 --k 5 --ps 50 --tag ncmo_nc2o_huge_1.2-6
  ```
- `dmtsnc_nc2o_table6_3`
  ```
  env XLA_PYTHON_CLIENT_ALLOCATOR=platform python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --student data/baselines/dmts_nc/student_nc2_mo_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/dhfr2.xyz --cell 62.23 --dt 1.25 --k 4 --ps 20 --sample-fs 1000 --tag ncmo_nc2o_dhfr_1.25-5 --teacher-skin 1.0 --student-skin 1.0
  ```
- `dmtsnc_nc2p_table7_1-6_5ns`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 6 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2p_big_1-6_5ns
  ```
- `dmtsnc_nc2p_table7_hhf_5ns`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_paper/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 10 --h-friction 0.01 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2p_big_hhf_1-10_5ns
  ```
- `dmtsnc_nc2o_table7_1-6_5ns.seg1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 6 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2o_big_1-6_5ns
  ```
- `dmtsnc_nc2o_table7_1-6_5ns.seg2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 6 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2o_big_1-6_5ns
  ```
- `dmtsnc_nc2o_table7_1-6_5ns.diffusion`
  ```
  env JAX_PLATFORMS=cpu python $WORK/analysis/dmtsnc_t7_5ns.py nc_nc2o_big_1-6_5ns
  ```
- `dmtsnc_nc2o_table7_hhf_5ns.seg1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 10 --h-friction 0.01 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2o_big_hhf_1-10_5ns
  ```
- `dmtsnc_nc2o_table7_hhf_5ns.seg2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --student data/baselines/dmts_nc/student_nc2_ours/best_model.fnx --hmr 3 --sts-after-rewind-ps 2 --rewind-save-ps 1 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --dt 1 --k 10 --h-friction 0.01 --ps 5000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag nc_nc2o_big_hhf_1-10_5ns
  ```
- `dmtsnc_nc2o_table7_hhf_5ns.diffusion`
  ```
  env JAX_PLATFORMS=cpu python $WORK/analysis/dmtsnc_t7_5ns.py nc_nc2o_big_hhf_1-10_5ns
  ```
- `dmtsnc_sts_maceoffS_648_2ns`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/mace_off_small.fnx --box data/baselines/dmts/watersmall.xyz --cell 18.643 --ps 2000 --checkpoint-ps 100 --resume --log-every 10000 --tag sts_maceoffS_648_2ns
  ```
- `dmtsnc_sts_fennix_4800_table7`
  ```
  python experiments/e14_baselines/dmts_nc.py md --box data/baselines/dmts/waterbig.xyz --cell 36.342 --ps 20000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag sts_fennix_4800_20ns
  ```
- `dmtsnc_sts_hmr_fennix_4800_table7.seg1`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --hmr 3 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --ps 20000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag sts_hmr_fennix_4800_20ns
  ```
- `dmtsnc_sts_hmr_fennix_4800_table7.seg2`
  ```
  python experiments/e14_baselines/dmts_nc.py md --teacher third_party/fennol-pmc/fennix-bio1M.fnx --hmr 3 --box data/baselines/dmts/waterbig.xyz --cell 36.342 --ps 20000 --sample-fs 1000 --checkpoint-ps 100 --resume --log-every 10000 --tag sts_hmr_fennix_4800_20ns
  ```

## mts_allegro

- `mtsallegro_train_allegro`
  ```
  python experiments/e14_baselines/mts_allegro.py train --model allegro --max-epochs 100000
  ```
- `mtsallegro_train_mts`
  ```
  python experiments/e14_baselines/mts_allegro.py train --model mts --max-epochs 100000
  ```
- `mtsallegro_speed1536`
  ```
  python experiments/e14_baselines/mts_allegro.py md --their-start --tile 2 --arms allegro,2,4,6,8 --ps 10 --tag speed1536
  ```
- `mtsallegro_nvt_allegro_inner_6_8`
  ```
  bash -c python experiments/e14_baselines/mts_allegro.py md --equil-only && python experiments/e14_baselines/mts_allegro.py nvt --arms allegro,inner --ps 400   --tag nvt400_g1 && python experiments/e14_baselines/mts_allegro.py nvt --arms 6,8 --ps 400 --tag nvt400_g1b
  ```
- `mtsallegro_nvt_4`
  ```
  python experiments/e14_baselines/mts_allegro.py nvt --arms 4 --ps 400 --tag nvt400_g0
  ```
- `mtsallegro_nvt_2`
  ```
  python experiments/e14_baselines/mts_allegro.py nvt --arms 2 --ps 400 --tag nvt400_g7
  ```

## frost_vs_boostmd

- `vsboost_f1_prep`
  ```
  env TAG=vsboost bash scripts/boost_pipeline.sh prep
  ```
- `vsboost_f1_frost`
  ```
  env TAG=vsboost bash scripts/boost_pipeline.sh frost
  ```
- `vsboost_f1_boost`
  ```
  env TAG=vsboost RUN_TAG=_p8u2 bash scripts/boost_pipeline.sh boost 10
  ```
- `vsboost_f1_score`
  ```
  env TAG=vsboost bash scripts/boost_pipeline.sh score
  ```
- `vsboost_f1_student_mace`
  ```
  env TAG=vsboost bash scripts/boost_pipeline.sh student_mace
  ```
- `vsboost_f1_frost_m45`
  ```
  env TAG=vsboost_m45 STUDENT_TAG=m45c16L bash scripts/boost_pipeline.sh frost
  ```
- `vsboost_f1_score_m45`
  ```
  env TAG=vsboost_m45 bash scripts/boost_pipeline.sh score
  ```
- `vsboost_f10_frost`
  ```
  env TAG=vsboost_f10 FRICTION=0.01 bash scripts/boost_pipeline.sh frost
  ```
- `vsboost_f10_boost`
  ```
  env TAG=vsboost_f10 FRICTION=0.01 RUN_TAG=_p8u2 bash scripts/boost_pipeline.sh boost 10
  ```
- `vsboost_f10_score`
  ```
  env TAG=vsboost_f10 bash scripts/boost_pipeline.sh score
  ```
