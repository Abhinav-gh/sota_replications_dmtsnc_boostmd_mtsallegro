"""Pre-registered choice among the decision-15 BoostMD runs (before any of them finished): the Eq. 8
(paper) XS with Eq. 7 unit / soft / solid, stage two (_p8u2, _p8s2, _p8x2). The same rule as boost_select.py: the
lowest validation energy RMSE at the saved best.pt (minimum validation loss), among runs whose validation force RMSE
there is at most 1.05 x their own stage one's. Writes data/results/e14/boostmd_p8_selection.json, prints the tag."""
import json, sys
from pathlib import Path
import torch

B = Path("data/baselines/boostmd")
def best_row(d):
    p = B / d / "last.pt"
    if not p.exists():
        return None, 0
    log = torch.load(p, map_location="cpu", weights_only=False)["log"]
    return min(log, key=lambda r: r["val_loss"]), len(log)
out = {"rule": "min val E RMSE at best.pt among stage-two runs with val F RMSE <= 1.05 x their stage one", "runs": {}}
for v in ("u", "s", "x"):
    s1, n1 = best_row(f"boost_p8{v}")
    s2, n2 = best_row(f"boost_p8{v}2")
    if s1 is None or s2 is None:
        out["runs"][f"_p8{v}2"] = {"missing": True}
        continue
    out["runs"][f"_p8{v}2"] = {**s2, "epochs": n2, "stage_one": {**s1, "epochs": n1},
                               "eligible": s2["F_rmse_meV_A"] <= 1.05 * s1["F_rmse_meV_A"]}
ok = {t: r for t, r in out["runs"].items() if r.get("eligible")}
out["chosen"] = min(ok, key=lambda t: ok[t]["E_rmse_meV_atom"]) if ok else None
Path("data/results/e14/boostmd_p8_selection.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1), file=sys.stderr)
print(out["chosen"] or "")
