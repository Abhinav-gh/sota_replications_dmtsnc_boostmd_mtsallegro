"""Table 7 at 5 ns (the paper runs 20 ns): oxygen self-diffusion on 4800-atom water from the
students' 5 ns runs, with dmts_nc.py's own estimator (diffusion_log) on the stored O positions (every 1 ps), over the
whole run and over each half. Reads state_<tag>.npz only; writes data/baselines/dmts_nc/results/t7_<tag>.json.
Usage (from Frost/, fennol env): python code/analysis/dmtsnc_t7_5ns.py <tag> [<tag> ...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "experiments/e14_baselines")
from dmts_nc import diffusion_log
R = Path("data/baselines/dmts_nc/results")
PAPER = {"1-6": ("DMTS-NC 1-6", 0.1461, 0.0005), "hhf_1-10": ("HHF 1-10 Langevin", 0.1016, 0.0003)}
for tag in sys.argv[1:]:
    row = next(v for k, v in PAPER.items() if f"_big_{k}_5ns" in tag)
    st = np.load(R / f"state_{tag}.npz")
    s = st["samples"]
    d = diffusion_log(s, 1000.0)  # 1e-5 cm2/s
    halves = [diffusion_log(s[: len(s) // 2], 1000.0), diffusion_log(s[len(s) // 2:], 1000.0)]
    md = R / f"md_{tag}.json"
    fin = json.loads(md.read_text()) if md.exists() else {}
    out = {"tag": tag, "paper_row": row[0], "ns_sampled": s.shape[0] / 1000.0, "steps": int(st["step"]),
           "D_O_A2_per_ps": d * 0.1, "D_O_halves_A2_per_ps": [h * 0.1 for h in halves],
           "paper_D_A2_per_ps": row[1], "paper_D_err": row[2], "T_mean": float(np.mean(st["temps"])),
           "T_mid_mean": float(np.mean(st["temps_mid"])) if len(st["temps_mid"]) else None,
           "rewinds": int(st["rewinds"]), "ns_per_day_final": fin.get("ns_per_day"),
           "D_O_final_json_1e-5_cm2_s": fin.get("D_O_1e-5_cm2_s")}
    (R / f"t7_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
