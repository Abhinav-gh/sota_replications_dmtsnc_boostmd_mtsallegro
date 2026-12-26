"""MTS-Allegro section 4 (Fig. 1): every NVT arm against Allegro, merged across the per-GPU reports
(mts_allegro_nvt_nvt400_*.json; all arms start from the same equilibrated state and seed, 400 ps, first 50 ps dropped).
Per arm: RDF RMSE and max |diff| vs Allegro (O-O, H-H, H-O; 0-6 A, 0.02 A bins), first O-O peak, O self-diffusion
and its ratio to Allegro, mean T, cost. One replica per arm, so no error bar on D. Writes mts_allegro_nvt_compare.json."""
import json, glob
import numpy as np
from pathlib import Path
R = Path("data/results/e14")
arms = {}
for f in sorted(glob.glob(str(R / "mts_allegro_nvt_nvt400_*.json"))):
    for k, a in json.load(open(f))["arms"].items():
        arms[k] = dict(a, source=Path(f).name)
base = arms["allegro"]
out = {}
for k, a in arms.items():
    r = np.array(a["rdf_r"])
    out[k] = {"source": a["source"], "k": a["k"], "finite": a["finite"], "ps_run": a["ps_run"], "T_mean": a["T_mean"],
              "ms_per_fs": a["ms_per_fs"], "speedup_vs_allegro": base["ms_per_fs"] / a["ms_per_fs"],
              "D_O_A2_per_ps": a["D_O_A2_per_ps"], "D_O_ratio_vs_allegro": a["D_O_A2_per_ps"] / base["D_O_A2_per_ps"],
              "OO_first_peak": {"r_A": float(r[int(np.argmax(a["rdf"]["OO"]))]), "g": float(np.max(a["rdf"]["OO"]))},
              "rdf_vs_allegro": {q: {"rmse": float(np.sqrt(np.mean((np.array(a["rdf"][q]) - np.array(base["rdf"][q])) ** 2))),
                                     "max_abs": float(np.max(np.abs(np.array(a["rdf"][q]) - np.array(base["rdf"][q]))))}
                                 for q in ("OO", "HH", "HO")}}
(R / "mts_allegro_nvt_compare.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, json.dumps({q: v[q] for q in ("T_mean", "D_O_A2_per_ps", "D_O_ratio_vs_allegro", "OO_first_peak", "speedup_vs_allegro")}),
          {q: round(v["rdf_vs_allegro"][q]["rmse"], 4) for q in ("OO", "HH", "HO")})
