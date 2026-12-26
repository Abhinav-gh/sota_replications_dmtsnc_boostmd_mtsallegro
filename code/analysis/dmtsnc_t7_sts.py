"""Table 7, STS and STS-HMR rows: oxygen self-diffusion from the two STS runs on 4800-atom water (with and without
HMR 3 Da) over their stored trajectory (13.5 ns and 9.5 ns), with dmts_nc.py's own estimator (diffusion_log) on the
stored O positions (every 1 ps). Reads the checkpoints only; writes data/baselines/dmts_nc/results/t7_<tag>.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "experiments/e14_baselines")
from dmts_nc import diffusion_log
R = Path("data/baselines/dmts_nc/results")
paper = {"sts_fennix_4800_20ns": ("STS", 0.1672, 0.0017), "sts_hmr_fennix_4800_20ns": ("STS-HMR", 0.1472, 0.0012)}
for tag, (lab, d_p, e_p) in paper.items():
    st = np.load(R / f"state_{tag}.npz")
    s = st["samples"]; ns = s.shape[0] * 1.0 / 1000.0
    d = diffusion_log(s, 1000.0)          # 1e-5 cm2/s
    halves = [diffusion_log(s[: len(s) // 2], 1000.0), diffusion_log(s[len(s) // 2:], 1000.0)]
    out = {"tag": tag, "paper_row": lab, "ns_sampled": ns, "steps": int(st["step"]), "wall_s": float(st["wall"]),
           "ns_per_day": float(st["step"]) * 1e-6 / (float(st["wall"]) / 86400.0),
           "D_O_1e-5_cm2_s": d, "D_O_A2_per_ps": d * 0.1, "D_O_halves_A2_per_ps": [h * 0.1 for h in halves],
           "paper_D_A2_per_ps": d_p, "paper_D_err": e_p, "T_mean": float(np.mean(st["temps"])),
           "T_mid_mean": float(np.mean(st["temps_mid"])) if len(st["temps_mid"]) else None,
           "Epot_kcal_mol_atom_mean": float(np.mean(st["epots"])) * 23.060548 / 4800 if len(st["epots"]) else None,
           "rewinds": int(st["rewinds"])}
    (R / f"t7_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
