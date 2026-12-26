"""BoostMD Fig. 3: the reference metadynamics (about 2.5 ns) and the BoostMD arm (run tag given, 2.5 ns). Both free-energy surfaces are rebuilt from the hills deposited up
to the time both checkpoints reach (and before the BoostMD molecule's temperature first exceeds 1000 K, if it does),
with stage_metad's formula -(g/(g-1)) V(s) on the 72 x 72 grid, and compared as stage_metad_compare does (grid points
below 20 kJ/mol on the reference surface). Also: the reference over that window against the reference's own full
checkpoint (how converged the window is). Reads the two checkpoints; writes new files only.
Usage (from Frost/): python code/analysis/boostmd_metad_compare.py <run_tag>"""
import json, math, sys
from pathlib import Path
import numpy as np, torch

B = Path("data/baselines/boostmd"); RES = Path("data/results/e14")
PACE_PS, SIG, GAM = 0.5, 0.35, 6.0
tag = sys.argv[1]

def fes(C, H):
    g = torch.linspace(-math.pi, math.pi, 73, dtype=torch.float64)[:-1]
    gg = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    Vg = torch.zeros(gg.shape[0], dtype=torch.float64)
    for c in range(0, C.shape[0], 2000):
        dd = torch.remainder(gg[:, None] - C[None, c:c + 2000] + math.pi, 2 * math.pi) - math.pi
        Vg += (H[None, c:c + 2000] * torch.exp(-(dd * dd).sum(-1) / (2 * SIG * SIG))).sum(-1)
    f = -(GAM / (GAM - 1.0)) * Vg * 96.485332
    return g.numpy(), (f - f.min()).reshape(72, 72).numpy()

def compare(fa, fb, g):
    mask = fa < 20.0; d = fb - fa
    ia, ib = np.unravel_index(fa.argmin(), fa.shape), np.unravel_index(fb.argmin(), fb.shape)
    return {"grid_points_below_20kJmol": int(mask.sum()), "rmse_kjmol": float(np.sqrt((d[mask] ** 2).mean())),
            "mae_kjmol": float(np.abs(d[mask]).mean()), "max_abs_kjmol": float(np.abs(d[mask]).max()),
            "a_min_phi_psi_deg": [float(np.degrees(g[ia[0]])), float(np.degrees(g[ia[1]]))],
            "b_min_phi_psi_deg": [float(np.degrees(g[ib[0]])), float(np.degrees(g[ib[1]]))]}

st = {k: torch.load(B / f"metad_state_{k}.pt", map_location="cpu", weights_only=False) for k in ("ref", f"boost{tag}")}
hills = {k: int(v["C"].shape[0]) for k, v in st.items()}
cv = np.asarray(st[f"boost{tag}"]["colvar"], dtype=float)
hot = np.nonzero(cv[:, 4] > 1000)[0]
t_blow = float(cv[hot[0], 0]) if len(hot) else None
n = min(hills.values())
if t_blow is not None:
    n = min(n, int(t_blow / PACE_PS) - 1)
out = {"run_tag": tag, "hills_in_checkpoints": hills, "hills_used": n, "window_ps": n * PACE_PS,
       "boost_first_T_above_1000K_ps": t_blow, "boost_T_mean_K_in_window": float(cv[cv[:, 0] <= n * PACE_PS, 4].mean())}
surf = {}
for k, v in st.items():
    g, surf[k] = fes(v["C"].double()[:n], v["H"].double()[:n])
_, ref_all = fes(st["ref"]["C"].double(), st["ref"]["H"].double())
out["boost_vs_ref"] = compare(surf["ref"], surf[f"boost{tag}"], g)
out["ref_window_vs_ref_all"] = compare(ref_all, surf["ref"], g)
(RES / f"boostmd_metad_compare{tag}.json").write_text(json.dumps(out, indent=1))
np.savez(RES / f"boostmd_metad_fes{tag}.npz", grid=g, ref=surf["ref"], boost=surf[f"boost{tag}"], ref_all=ref_all)
print(json.dumps(out, indent=1))
