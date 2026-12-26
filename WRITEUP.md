# Reproductions of MTS-Allegro, DMTS-NC and BoostMD, and how Frost compares

## Hardware and software
- **GPU:** NVIDIA A100-SXM4-40GB for every run (recorded in the result files), one job per GPU, on 8-GPU NVLink
  nodes. The host CPU and RAM were recorded for the Frost runs' node: 2x Intel Xeon Platinum 8275CL, 1.1 TiB.
- **Software:** Python 3.12. Environments are built by `code/ops/setup_envs.sh`:
  - `frost-mace`: BoostMD and Frost; torch 2.14.0, mace-torch 0.3.16, cuEquivariance 0.11.1;
  - `frost-nequip`: MTS-Allegro, from `configs/env/requirements-nequip.lock.txt`;
  - `frost-fennol`: DMTS-NC; FeNNol, JAX 0.12.1 with CUDA 13.
- Datasets and model files: `code/ops/fetch_data.sh`.

## 1. MTS-Allegro (Fu et al., arXiv:2310.13756)
| Item | Paper | Ours | Verdict |
|---|---|---|---|
| Allegro E MAE / F MAE / F RMSE | 2.4 / 40.3 / 77.4 | 1.52 / 32.9 / 68.6 | reproduced (ours lower) |
| MTS-Allegro E MAE / F MAE / F RMSE | 1.6 / 35.5 / 76.9 | 1.46 / 34.5 / 67.7 | reproduced |
| NVE drift, outer step 6x / 8x | 0.12 / 0.18 | 0.081 / 0.241 | same order |
| Speedup at 4x, 192 atoms | 2.6x | 2.87x | reproduced |
| Speedup at 4x, 1536 atoms | 2.9x | 3.23x | reproduced |
| NVT RDF / O diffusion, 400 ps | MTS agrees with Allegro | RDF agrees at 2-8x; D_O 0.82-1.03x Allegro | RDF reproduced; D_O within single-replica noise (INFERRED) |

Notes:
- Units: E in meV/atom, F in meV/Å, drift in meV/atom/ps. Test errors are against DFT (493 test structures), at
  the final checkpoint.
- Our code is PyTorch on A100; the paper used LAMMPS on V100, so only the ratios are compared.
- Other speedups at 1536 atoms: 2x 1.79, 6x 4.41, 8x 5.40.
- The inner model alone diffuses at 0.55x Allegro.

## 2. DMTS-NC (Gouraud et al., JCTC 22, 5957, 2026; arXiv:2602.14975)
Students, trained with FeNNol on our SPICE 2 subset; force error against the teacher is MAE / RMSE in kcal/mol/Å,
from the lowest-RMSE epoch printed in `train.log`:
| Student | Paper | Ours |
|---|---|---|
| FeNNix, paper-size (nc2p; the headline) | 1.46 / 2.33 | 1.76 / 2.91 |
| FeNNix, larger (nc2o) | - | 1.31 / 2.33 |
| MACE-OFF23-S, paper-size | 1.484 / 2.363 | 1.80 / 2.91 |
| MACE-OFF23-S, larger (the headline) | - | 1.23 / 2.14 |

Headline student per teacher: the one whose small-box water stays within 300 +- 5 K mid-step temperature.

Speed in ns/day. Ours is the headline student (nc2p for FeNNix; the larger student for MACE-OFF):
| Table | System | Paper | Ours |
|---|---|---|---|
| T1 STS | 648 / 4800 / 12000 atoms | 36.89 / 9.08 / 3.63 | 39.96 / 9.14 / 3.79 |
| T1 DMTS-NC, 1-5 / 1-6 / 1.625-6.5 / 1-7 fs | 648 atoms | 91.13 / 103.67 / 108.29 / 114.11 | 48.63 / 52.58 / 71.92 / 54.24 |
| (same) | 4800 atoms | 32.69 / 36.15 / 41.10 / 39.72 | 24.76 / 28.77 / 35.67 / 32.99 |
| (same) | 12000 atoms | 12.39 / 13.67 / 15.64 / 13.56 | 13.47 / 15.38 / 17.54 / 17.25 |
| T2 DHFR, 1-4 / 1-5 / 1.25-5 / 1.1-5.5 fs | 23558 atoms | 4.89 / 5.57 / 5.72 / unstable | 5.72 / 6.75 / 6.91 / 7.32 (T_mid 374.7 K) |
| T4 HHF | 4800 / 12000 / DHFR | 47.9 / 17.2 / 6.38 | 39.69 / 21.37 / 8.42 |
| T6 MACE-OFF23-S | 648 / 4800 / 12000 / DHFR | 37.59 / 5.88 / 2.07 / 1.00 | 40.18 / 9.40 / 4.16 / 0.49 |
| T6 MACE-OFF23-S STS | same | 7.40 / 1.04 / 0.38 / 0.22 | 12.22 / 2.08 / 0.83 / 0.43 |

Further notes on these runs:
- The paper-size student had zero rewinds in every Table 1, 2 and 4 run.
- T_mid was 303-306 K at 1-5 / 1-6 fs and HHF, and 313-324 K at 1.625-6.5 and 1-7 fs.
- Table 6 with the larger MACE-OFF student: T_mid 304.5-304.8 K on all three water boxes.
- Both students' runs are in `results/dmts_nc` (`nc2p`/`nc2o` for FeNNix, `ncmo_nc2p`/`ncmo_nc2o` for MACE-OFF).

Table 7, O diffusion in 4800-atom water (Å^2/ps):
| Row | Paper | Ours | Verdict |
|---|---|---|---|
| STS | 0.1672 +- 0.0017 | 0.1692 (13.5 ns) | +1.2% |
| STS-HMR | 0.1472 +- 0.0012 | 0.1445 (9.5 ns) | -1.8% |
| DMTS-NC 1-6 fs, paper-size student, 5 ns | 0.1461 +- 0.0005 | 0.1476 (0 rewinds, 29.8 ns/day) | +1.0% |
| HHF 1-10 fs, paper-size student, 5 ns | 0.1016 +- 0.0003 | 0.1026 (0 rewinds, 39.3 ns/day) | +1.0% |
| DMTS-NC 1-6 fs, larger student, 5 ns | 0.1461 | 0.1563 (T_mid 311.2 K, 44 rewinds) | +7.0% |
| HHF 1-10 fs, larger student, 5 ns | 0.1016 | 0.1009 (2490 rewinds, 8.0 ns/day) | -0.7% |

The paper runs Table 7 for 20 ns; ours are 5 ns, and the two STS rows 13.5 and 9.5 ns.

Summary:
- Reproduced: diffusion with the paper-size student; speed at 12000 atoms, DHFR, and MACE-OFF water.
- Below the paper: 648 atoms (about 50%) and 4800 atoms (about 80%).
- Not reproduced: MACE-OFF DHFR (0.49 vs 1.00).

## 3. BoostMD (Schaaf et al., arXiv:2412.18633)
| Item | Paper | Ours | Verdict |
|---|---|---|---|
| Table 1 E RMSE vs MACE-OFF23-M | 0.84 meV/atom | 1.79 | not reproduced |
| Table 1 F RMSE | 75.3 meV/Å | 66.1 | ours lower |
| F RMSE ratio BoostMD / XS+ | 0.622 | 0.540 | ours better |
| Speedup vs MACE-OFF23-M, e3nn | 8.6x | 7.85x | reproduced; 1.70x vs cuEquivariance |
| XS+ speedup | 5.6x | 5.71x | reproduced; 1.24x vs cuEquivariance |
| Fig. 3 metadynamics, 2.5 ns | agrees with reference | stable; FES RMSE 2.62, MAE 2.06, max 9.23 kJ/mol | close |
| Stability, reference every 10 steps | robust after 10 ns | 5 ns: intact, max bond strain 0.136, T 313.8 K (T_mid 321.1 K) | structure stable; 21 K warm |

Notes:
- The Table 1 test set is 68 held-out SPICE dipeptides (67,320 pairs). The force RMSE is per component.
- Timing is on 3,375 atoms: MACE-OFF23-M 38.67 ms (cuEquivariance) / 178.5 ms (e3nn), BoostMD 22.73 ms,
  XS+ 31.24 ms.
- The metadynamics comparison uses the grid points below 20 kJ/mol on the reference surface. The reference's own
  window-vs-full RMSE is 0.20 kJ/mol.
- The 5 ns stability run fails the pre-registered criterion of |T_mid - 300| < 15 K.
- Model choice: the stage-two run with the lowest validation energy RMSE, among those whose validation force RMSE
  is within 1.05x of their own stage one (`results/boostmd/boostmd_p8_selection.json`); files are tagged `_p8u2`.

## 4. How Frost compares
**4a. Frost vs BoostMD, head to head.** Same teacher (MACE-OFF23-M, float32, cuEquivariance), same 64 x alanine
dipeptide (1408 atoms), 50 ps, one A100, scored by the same scorer. Dihedral L1 is against the teacher; its noise
level is the teacher's own half-to-half value, 0.126 at 1/ps and 0.080 at 10/ps.

At 1/ps friction:
| Arm | ms/fs | Speedup vs Frost's teacher alone (8.65 ms/fs) | Scorer | Dihedral L1 |
|---|---|---|---|---|
| Frost certified (adaptive), frost student | 8.64 | 1.00x | pass | 0.058 |
| Frost certified (adaptive), MACE student | 6.23 | 1.39x | pass | 0.089 |
| BoostMD, N = 10 | 16.13 | 0.54x (2.41x vs its own loop's baseline, 38.90 ms/fs) | blew up, T ~4e18 K | 1.69 |

At 10/ps friction:
| Arm | ms/fs | Speedup vs Frost's teacher alone (8.63 ms/fs) | Scorer | Dihedral L1 |
|---|---|---|---|---|
| Frost certified (adaptive) | 8.62 | 1.00x | pass | 0.040 |
| BoostMD, N = 10 | 16.68 | 0.52x (2.25x vs its own loop's baseline, 37.49 ms/fs) | fail: T +21.6 K; VDOS 0.178 vs limit 0.015 | 0.80 |

Notes:
- The two baselines differ because Frost runs the teacher through a CUDA graph with edge forces and BoostMD's own
  loop does not; the model is the same.
- Uncertified fixed-k diagnostic arms: k = 2 passes at 1.53-1.55x; k = 10 blows up at both frictions.
- Force error against the teacher, per component:
  - Frost frost student about 110 meV/Å, MACE student about 31 meV/Å (INFERRED: per-atom vector RMS / sqrt(3)),
    measured on the alanine windows;
  - BoostMD 66.1 meV/Å, measured on its 68-dipeptide test set. The test sets differ.
- Verdict: Frost is slower but faithful. BoostMD is faster against its own baseline, but slower than Frost's teacher
  alone and fails at both frictions.

**4b. Frost vs DMTS-NC on DMTS-NC's own system.** 648-atom water, MACE-OFF23-S teacher, one A100.
| Run | ns/day | Speedup | Result |
|---|---|---|---|
| Frost teacher alone, 1 fs | 15.03 (5.748 ms/fs) | - | - |
| Frost certified, HMR 3 Da | 15.3 | 1.00x | Frost refuses water: the fastest period with HMR is 16.8 fs, which caps k at 2, and the certified arm stays on the teacher (mean k 1.0) |
| DMTS-style fixed k = 5 in Frost's stack | - | 2.30x | fails the scorer: VDOS 0.0339 vs limit 0.0259; RDF 0.0091 vs 0.0063 |
| Our DMTS-NC reproduction, larger MACE-OFF student | 40.18 (T_mid 304.7 K) | 3.29x over our FeNNol STS (12.22); 2.67x over Frost's teacher alone | - |

- Verdict: DMTS-NC wins water.
- The DMTS-NC run was checked against the paper's diffusion and RDF, not against Frost's VDOS/RDF gates.

**4c. Frost vs MTS-Allegro.** There is no same-system head to head.
- On water, MTS-Allegro's home system, Frost refuses (above).
- On Cu 500, MTS-Allegro's schedule is projected only (T3: formula on our kernels, not a rerun):
  2.56x nominal, 6.57x at its most favourable bound. Frost certified on the same system is 10.2-11.1x
  (`results/frost_comparison/projections`).
- Our MTS-Allegro reproduction measured 2.87x (192 atoms) and 3.23x (1536 atoms) on water.

**4d. DMTS-style fixed schedule on Frost's home system** (Cu 500, MACE-MP-0 teacher,
`results/frost_comparison/frost_cu500_dmts_schedule`): fixed 5 = 3.83x and fixed 6 = 4.41x, against Frost certified
10.37x. All three pass the scorer.

Overall:
- Frost wins on inorganic solids, at 5-36x with the new teachers (`frost_new_teachers_18runs`).
- DMTS-NC and MTS-Allegro win water, where Frost's certificate refuses.
- BoostMD fails the scorer on its own molecule.

## Caveats
- One replica per arm; no error bars except the paper's.
- Our FeNNol runs stand in for the paper's Tinker-HP.
- The comparisons in 4c are formula projections, not reruns.

## Files
- `code/frost`: the Frost repo subset these runs need.
  - `experiments/e14_baselines`: `boostmd.py`, `boostmd_md.py`, `dmts_nc.py`, `dmts_fennol.py`, `mts_allegro.py`
    and `cheng_water_convert.py`;
  - `experiments/e13_runtime`, `e1_redundancy` and `e5_student`: the Frost runtime, trajectory and student scripts
    used by `scripts/boost_pipeline.sh`;
  - `src/frost`.
- `code/analysis`: the BoostMD model selection and metadynamics comparison, Table 7 diffusion, and the MTS-Allegro
  NVT comparison.
- `code/dmts_nc_configs`: the four student training configs.
- `code/ops`:
  - `setup_envs.sh`, `fetch_data.sh` and `run_job.sh`;
  - `commands.md`: the exact command of every job in `logs/`.
- `results/<method>/`: one JSON per run. `results/dmts_nc/students`: each student's config and training log.
- `results/frost_comparison/`: the files behind section 4.
- `logs/<method>/`:
  - one `.log` per job; `.time` gives the GPU, environment, wall seconds, exit code and command;
  - `.seg1` / `.seg2` are one run continued from its checkpoint.
- Not included: model checkpoints, trajectories and datasets (size).
