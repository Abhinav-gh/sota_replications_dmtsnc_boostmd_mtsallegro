"""Convert Cheng et al.'s revPBE0-D3 water set (PNAS 2019, Materials Cloud 2018.0020/v1) to A and eV for MTS-Allegro.

The archive's ``training-set/dataset_1593.xyz`` is extended xyz in atomic units: positions and lattice in Bohr,
``TotEnergy`` in Hartree, ``force`` in Hartree/Bohr (64 waters in a 23.465 Bohr = 12.417 A box). This writes
``water_1593_eVA.xyz`` beside it, frame order unchanged (``mts_allegro.load_frames`` permutes with its own seed).

    python experiments/e14_baselines/cheng_water_convert.py data/datasets/water_cheng2019
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

BOHR = 0.529177210903  # A (CODATA 2018)
HARTREE = 27.211386245988  # eV (CODATA 2018)


def main() -> int:
    root = Path(sys.argv[1])
    frames = read(root / "training-set" / "dataset_1593.xyz", ":")
    out = []
    for a in frames:
        e = float(a.info["TotEnergy"]) * HARTREE
        f = np.asarray(a.arrays["force"], dtype=np.float64) * HARTREE / BOHR
        b = a.copy()
        for k in ("force", "Z"):
            b.arrays.pop(k, None)
        b.info = {}
        b.set_cell(np.asarray(a.get_cell()) * BOHR)
        b.set_positions(a.get_positions() * BOHR)
        b.pbc = True
        b.calc = SinglePointCalculator(b, energy=e, forces=f)
        out.append(b)
    assert len(out) == 1593 and all(len(b) == 192 for b in out), (len(out), {len(b) for b in out})
    write(root / "water_1593_eVA.xyz", out, format="extxyz")
    L = out[0].cell.lengths()
    print(f"{len(out)} frames, box {L[0]:.3f} A, E/atom {np.mean([b.get_potential_energy() / len(b) for b in out]):.3f} eV, "
          f"|F| rms {np.sqrt(np.mean(np.concatenate([b.get_forces().ravel() for b in out]) ** 2)):.3f} eV/A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
