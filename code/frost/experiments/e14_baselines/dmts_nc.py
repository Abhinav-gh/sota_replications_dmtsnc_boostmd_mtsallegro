"""DMTS-NC (Gouraud, Cattin, Ple, Adjoua, Lagardere, Piquemal, JCTC 22, 5957, 2026; arXiv 2602.14975 v3) rebuilt on
FeNNol's public API. Their student weights, training set and integrator code are not public; FeNNol (LGPL-3.0) ships
the force-only head (``PAIR_FORCES``, "learned, generally nonconservative pair forces") and FeNNol-PMC the teacher
(FeNNix-Bio1(M), ASL) and its training recipe (``FENNIX-BIO1/v1.0/train_bio1M.yaml``).

What the paper states (from the arXiv HTML), and where each piece lives here:
- student: FeNNix-Bio1 modified to predict forces directly, short-range messages only in both embedding layers,
  N_f = 64, n_c = 8, lambda_max = 1, n_l = 2, n_s = 8, 286,736 parameters (teacher 9,526,855): ``student_config``,
  whose mapping of those symbols onto RaSTER's arguments is chosen by matching the stated parameter count exactly;
- data: a SPICE2 subset labelled by the teacher (not DFT); 1000 batches of 128 per epoch, 2200 epochs, 28 h 47 min
  on one A100 40GB; forces-only loss: stages ``label`` and ``train`` (the subset is not specified: decision D1 below);
- dynamics: BAOAB-RESPA with the student as the fast force and F_T - F_S as outer half kicks (as DMTS), HMR, a
  rewind when teacher and student forces differ by more than a threshold, and HHF (higher hydrogen friction) for
  the 10 fs arms: stage ``md`` (``dmts_fennol.py``'s Algorithm 1 loop with the force-only student).

Decisions for what the paper leaves unstated (numbered so a reviewer can check each):
- D1 subset: every SPICE2 conformation whose molecule has only H C N O S and at most --max-atoms atoms, sampled
  uniformly to --n-confs (default 1,000,000), split 95/5 by molecule;
- D2 the student's radial cutoff is the teacher's short-range graph (3.5 A), its receptive field 2 x 3.5 A;
- D3 optimiser and schedule: the teacher's own recipe (adabelief, one-cycle to 1e-7) with the stated epochs and
  batches;
- D5 (MACE-OFF23(S) arm only): its labels include teacher failures (one conformation at 7.4e6 eV/A, ten above
  50 eV/A of 948,024) and the first run diverged to NaN at epoch ~590; the rerun drops max |F| > 50 eV/A and uses the
  teacher recipe's force-loss threshold 1.5 (--max-force 50 --loss-threshold 1.5);
- D4 rewind: the paper gives no threshold value and rewinds "until the last saved frame" then runs STS "for a few
  picoseconds"; here an interval whose max over atoms of |F_T - F_S| exceeds --rewind-threshold (default 150 kcal/mol/A,
  DMTS's active-learning trigger) is redone from its start with the teacher alone (a one-interval rewind);
- protocol stated in the paper and used for the arms: HMR +3.0 Da on hydrogens in every DMTS-NC run (--hmr 3), Langevin
  300 K at 1 ps^-1, HHF 10 ps^-1 on hydrogens (--h-friction 0.01), water at 1-6 fs (Table 1) or 1.2-6 fs (Table 3).

Usage (frost-fennol environment; JAX: LD_LIBRARY_PATH and CUDA_HOME unset)
  python experiments/e14_baselines/dmts_nc.py student_config            # the parameter-count match, writes the yaml
  python experiments/e14_baselines/dmts_nc.py label --shard 0/4          # teacher labels on the SPICE2 subset
  python experiments/e14_baselines/dmts_nc.py train                      # writes the fennol_train config and runs it
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import pickle
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "baselines" / "dmts_nc"
PMC = ROOT / "third_party" / "fennol-pmc"
TEACHER = PMC / "fennix-bio1M.fnx"
TEACHER_YAML = PMC / "v1.0" / "train_bio1M.yaml"
SPICE2 = ROOT / "data" / "datasets" / "spice2" / "SPICE-2.0.1.hdf5"
PAPER_PARAMS = 286_736
BOHR = 0.529177210903
HARTREE = 27.211386245988
ELEMENTS = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}


def _yaml():
    import yaml

    return yaml


def student_model(dim: int, lmax: int, nlayers: int, scal_heads: int, tens_heads: int, ncharges: int, att_dim: int,
                  emb_hidden: int, update_hidden: int, pair_dim: int, rbf: int, use_charges: bool) -> dict:
    """The teacher's model section with the paper's student changes: short-range graph only (no LODE), RaSTER at the
    stated sizes, and a PAIR_FORCES head instead of the energy heads (output ``nc_forces``)."""
    teacher = _yaml().safe_load(TEACHER_YAML.read_text())["model"]
    m = {"cutoff": 3.5, "energy_unit": teacher["energy_unit"], "preprocessing": {
        "graph": {"switch_params": {"switch_type": "polynomial", "p": 8.0, "trainable": True}},
    }}
    mods = OrderedDict()
    t = teacher["modules"]
    mods["species_encoding"] = copy.deepcopy(t["species_encoding"])
    mods["species_embedding"] = {**t["species_embedding"], "neurons": [emb_hidden, dim]}
    if use_charges:
        mods["static_charges"] = {**t["static_charges"], "ncharges": ncharges}
        mods["concat_charge"] = copy.deepcopy(t["concat_charge"])
        mods["charge_embedding"] = {**t["charge_embedding"], "neurons": [emb_hidden, dim]}
    emb = copy.deepcopy(t["embedding"])
    for key in ("graph_lode", "lmax_lode", "lode_rshort", "lode_dshort", "lode_extra_powers", "lode_channels",
                "block_index_key"):
        emb.pop(key, None)
    emb.update({"dim": dim, "lmax": lmax, "nlayers": nlayers, "scal_heads": scal_heads, "tens_heads": tens_heads,
                "att_dim": att_dim, "update_hidden": [update_hidden, dim], "graph_key": "graph",
                "radial_basis": {**emb["radial_basis"], "dim": rbf}})
    mods["embedding"] = emb
    mods["nc_forces"] = {"module_name": "PAIR_FORCES", "embedding_key": "embedding", "graph_key": "graph",
                         "intermediate_dim": pair_dim, "activation": "swish", "output_key": "nc_forces",
                         "radial_basis": {"dim": rbf, "basis": "bessel", "trainable": False}}
    m["modules"] = mods
    return m


def nc2_model(kind: str) -> dict:
    """D7 : the force head the paper writes down. F_ij also takes the tensor embedding's vectors (one
    coefficient per vector channel: FeNNol's PAIR_FORCES ``tensors_key``), the coefficients c_ijh are the plain scaled
    dot products (no activation), and the analytic NLH screened nuclear repulsion of FeNNix-Bio1 (not trainable) is
    added to the forces (F_i = sum_j (F_ij - F_ji) + F_rep,i), so the network fits F_T - F_rep. Two size readings:
    ``paper``, every size the paper states, mapped onto RaSTER the way the teacher's yaml maps (that mapping gives the
    teacher's 9,526,855 parameters exactly), 67,737 parameters; ``ours``, the v3muon sizes (searched for the paper's
    286,736, which no reading of the stated sizes reaches: 7,776 tried with this head)."""
    if kind == "paper":  # N_f 64, n_c 8, lambda_max 1, n_l 2, n_s 8, N_Q 8, species net 64, h_s 4, one hidden layer of 64
        m = student_model(dim=64, lmax=1, nlayers=2, scal_heads=4, tens_heads=2, ncharges=8, att_dim=8, emb_hidden=64,
                          update_hidden=64, pair_dim=8, rbf=8, use_charges=True)
        m["preprocessing"]["graph"]["switch_params"]["p"] = 5.0  # "the polynomial f_c is of order ... 5 in the NC model"
        m["modules"]["embedding"]["update_hidden"] = [64]
    elif kind == "ours":
        m = student_model(dim=64, lmax=1, nlayers=2, scal_heads=16, tens_heads=4, ncharges=8, att_dim=16, emb_hidden=256,
                          update_hidden=96, pair_dim=4, rbf=16, use_charges=True)
    else:
        raise ValueError(kind)
    mods = m["modules"]
    head = mods.pop("nc_forces")
    head.update({"activation": "identity", "output_key": "nc_pair", "tensors_key": "embedding_tensor"})
    mods["nc_pair"] = head
    mods["repulsion"] = {"module_name": "REPULSION_NLH", "graph_key": "graph", "trainable": False,
                         "direct_forces_key": "rep_forces"}
    mods["nc_forces"] = {"module_name": "ADD", "keys": ["nc_pair", "rep_forces"], "output_key": "nc_forces"}
    m["modules"] = dict(mods)  # a plain dict (ordered), so yaml.safe_dump can write the training config
    return m


def build(model_cfg: dict):
    import jax

    from fennol import FENNIX

    cfg = copy.deepcopy(model_cfg)
    return FENNIX(cutoff=cfg.pop("cutoff"), modules=OrderedDict(cfg.pop("modules")),
                  preprocessing=OrderedDict(cfg.pop("preprocessing")), rng_key=jax.random.PRNGKey(0), **cfg)


def n_params(model) -> int:
    import jax

    return int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(model.variables["params"])))


def _count(g: dict):
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # parameter counts only: keep the search off the GPUs
    try:
        return {**g, "params": n_params(build(student_model(**g)))}
    except Exception as e:  # a combination RaSTER rejects
        return {**g, "params": None, "error": f"{type(e).__name__}: {str(e)[:160]}"}


def stage_student_config(args) -> int:
    """Search the unstated sizes for the mapping whose parameter count equals the paper's 286,736 exactly (CPU)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    BASE.mkdir(parents=True, exist_ok=True)
    fixed = dict(dim=64, lmax=1, nlayers=2)
    # the paper's n_c = 8 and n_s = 8: which RaSTER arguments they name is not stated, so the readings are searched
    axes = {"narrow": ([8, 16], [8, 4, 2, 1], [8, 32], [True, False], [64, 128, 256], [64, 128], [8, 16],
                       [8, 16, 32], [8, 10]),
            "wide": ([8, 16], [8, 4], [8, 32], [True], [32, 48, 64, 96, 128, 176, 256], [32, 64, 96, 128, 192],
                     [8, 16, 32], [4, 8, 12, 16, 24, 32, 64], [8, 10, 12, 16])}[args.grid]
    grid = [dict(fixed, scal_heads=s, tens_heads=t, ncharges=nc, use_charges=ch, emb_hidden=eh, update_hidden=uh,
                 att_dim=ad, pair_dim=pd, rbf=rb)
            for s, t, nc, ch, eh, uh, ad, pd, rb in itertools.product(*axes)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(_count, grid, chunksize=4))
    ok = [r for r in rows if r["params"] is not None]
    for r in ok:
        r["diff"] = r["params"] - PAPER_PARAMS
    ok.sort(key=lambda r: abs(r["diff"]))
    exact = [r for r in ok if r["diff"] == 0]
    (BASE / f"student_config_search_{args.grid}.json").write_text(json.dumps({"paper_params": PAPER_PARAMS, "exact": exact,
                                                                  "closest": ok[:40], "n_tried": len(rows)}, indent=1))
    print(f"{len(rows)} configs in {time.time() - t0:.0f} s; {len(exact)} exact; closest {ok[0]}", flush=True)
    best = ok[0]
    cfg = student_model(**{k: best[k] for k in best if k not in ("params", "diff", "error")})
    (BASE / "student_model.yaml").write_text(_yaml().safe_dump(json.loads(json.dumps(cfg)), sort_keys=False))
    return 0


def spice2_subset(max_atoms: int, n_confs: int, seed: int = 0):
    """(molecule, conformation index) pairs of SPICE2 (D1), and a molecule-level 95/5 split."""
    import h5py

    rng = np.random.default_rng(seed)
    pairs, mols = [], []
    with h5py.File(SPICE2, "r") as f:
        for name in f:
            z = f[name]["atomic_numbers"][()]
            if len(z) > max_atoms or not set(int(a) for a in z) <= set(ELEMENTS):
                continue
            if "total_charge" in f[name] and abs(float(np.ravel(f[name]["total_charge"][()])[0])) > 0:
                pass  # charged molecules kept: FeNNix-Bio1 takes the total charge
            mols.append(name)
            pairs.extend((name, i) for i in range(f[name]["conformations"].shape[0]))
    pick = rng.choice(len(pairs), size=min(n_confs, len(pairs)), replace=False)
    order = rng.permutation(len(mols))
    val = {mols[i] for i in order[: max(1, len(mols) // 20)]}
    return [pairs[i] for i in sorted(pick)], val


def stage_label(args) -> int:
    """FeNNix-Bio1(M) energies and forces on this shard's SPICE2 conformations (eV, A), as FeNNol pickle rows.
    Conformations go --batch-confs per call, with FeNNol's atom padding, so shapes are fixed (few recompiles)."""
    import h5py

    from fennol import FENNIX

    shard, n_shards = (int(s) for s in args.shard.split("/"))
    out = BASE / args.label_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"labels_{shard}_of_{n_shards}.pkl"
    if path.exists():
        print(f"{path} exists", flush=True)
        return 0
    pairs, val = spice2_subset(args.max_atoms, args.n_confs)
    mine = pairs[shard::n_shards]
    print(f"shard {shard}/{n_shards}: {len(mine)} of {len(pairs)} conformations", flush=True)
    model = FENNIX.load(str(args.teacher), use_atom_padding=True)
    to_ev = 27.211386245988 / float(model.Ha_to_model_energy)  # FeNNix-Bio1: eV; the MACE-OFF23 port: Hartree
    # fixed batch shapes: every call has --batch-confs systems, and the neighbour-list capacities grow by 30% when
    # exceeded (FeNNol's default 5% recompiles the teacher every few batches early on)
    from flax.core import freeze, unfreeze

    st = unfreeze(model.preproc_state)
    st["layers_state"] = tuple(freeze({**unfreeze(x), "nblist_mult_size": 1.3}) for x in st["layers_state"])
    object.__setattr__(model, "preproc_state", freeze(st))  # FENNIX sets its fields this way
    rows = {"training": [], "validation": []}
    t0 = time.time()

    def flush(batch):
        z = np.concatenate([r["species"] for r in batch])
        x = np.concatenate([r["coordinates"] for r in batch])
        nat = np.array([len(r["species"]) for r in batch], np.int32)
        bi = np.repeat(np.arange(len(batch), dtype=np.int32), nat)
        q = np.array([r["total_charge"] for r in batch], np.float32)
        e, fr, _ = model.energy_and_forces(species=z, coordinates=x, natoms=nat, batch_index=bi, total_charge=q,
                                           gpu_preprocessing=True)
        e, fr = np.asarray(e), np.asarray(fr, np.float32)
        a = 0
        for r, n, en in zip(batch, nat, e):
            r["energy"], r["forces"] = float(en) * to_ev, fr[a:a + n] * np.float32(to_ev)
            a += n
            rows["validation" if r["name"] in val else "training"].append(r)

    with h5py.File(SPICE2, "r") as f:
        batch, n_at = [], 0
        for c, (name, i) in enumerate(mine):
            g = f[name]
            z = g["atomic_numbers"][()].astype(np.int32)
            x = (g["conformations"][i] * BOHR).astype(np.float32)  # SPICE2 stores Bohr
            q = float(np.round(np.sum(g["mbis_charges"][i])))
            if len(batch) == args.batch_confs:
                flush(batch)
                batch, n_at = [], 0
            batch.append({"species": z, "coordinates": x, "total_charge": np.float32(q), "name": name})
            n_at += len(z)
            if c % 20000 == 0:
                print(f"shard {shard}: {c}/{len(mine)} in {time.time() - t0:.0f} s", flush=True)
        if batch:  # the last, short batch: pad with copies so the shape stays fixed, keep only the real rows
            real = len(batch)
            batch = batch + [dict(batch[-1], name="__pad__") for _ in range(args.batch_confs - real)]
            flush(batch)
            for split in ("training", "validation"):
                rows[split] = [r for r in rows[split] if r["name"] != "__pad__"]
    rows["description"] = f"{Path(args.teacher).name} labels (eV, A) on SPICE2 2.0.1 subset D1, shard {shard}/{n_shards}"
    with open(path.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(rows, fh)
    path.with_suffix(".tmp").replace(path)
    print(f"shard {shard}: {len(mine)} conformations in {time.time() - t0:.0f} s -> {path}", flush=True)
    return 0


def stage_train(args) -> int:
    """Merge the label shards and write FeNNol's training config: the student yaml, the stated epochs and batches,
    a forces-only loss on ``nc_forces`` (D3: the teacher recipe's optimiser and schedule)."""
    yaml = _yaml()
    data = {"training": [], "validation": []}
    for p in sorted((BASE / args.label_dir).glob("labels_*_of_*.pkl")):
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        data["training"] += d["training"]
        data["validation"] += d["validation"]
    if args.max_force > 0:  # D5: drop teacher failures (MACE-OFF23(S) gave one 7.4e6 eV/A label on a SPICE2 geometry)
        for split in ("training", "validation"):
            n0 = len(data[split])
            data[split] = [r for r in data[split] if float(np.abs(r["forces"]).max()) <= args.max_force]
            print(f"{split}: dropped {n0 - len(data[split])} of {n0} conformations with max |F| > {args.max_force} eV/A",
                  flush=True)
    ds = BASE / f"spice2_subset_{args.label_dir}.pkl"
    with open(ds, "wb") as fh:
        pickle.dump(data, fh)
    teacher = yaml.safe_load(TEACHER_YAML.read_text())
    tr = {k: teacher["training"][k] for k in ("batch_size", "max_epochs", "nbatch_per_epoch", "nbatch_per_validation",
                                               "ema_decay", "metrics_ema_decay", "gpu_preprocessing", "nblist_add_atoms",
                                               "nblist_mult_size", "nblist_add_neigh", "weight_decay", "zero_nans",
                                               "optimizer", "init_lr", "lr", "final_lr", "onecycle_epochs",
                                               "peak_epoch")}
    if args.recipe == "paper":  # v3 section 2: "Muon ... 1.0e-5 linearly increasing up to 5.0e-4 after a warm-up ...
        # down to 1.0e-6 ... cosine one-cycle"; the warm-up length is not stated: the teacher recipe's peak_epoch (D3b)
        tr.update({"optimizer": "muon", "init_lr": 1.0e-5, "lr": 5.0e-4, "final_lr": 1.0e-6})
    tr.update({"dspath": str(ds), "default_loss_type": "mse", "random_rotation": True,
               # FeNNol's "energy_unit" is the unit of the reference data (it scales the labels into model units),
               # so it must be the labels' eV; metrics are displayed in kcal/mol, the paper's unit
               "loss": {"f": {"key": "nc_forces", "ref": "forces", "weight": 1000.0, "energy_unit": "ev",
                              "display_unit": "kcalpermol",
                              **({"threshold": args.loss_threshold} if args.loss_threshold > 0 else {})}}})
    cfg = {"device": "cuda:0", "output_directory": str(BASE / args.run_name), "log_file": "train.log",
           "training": tr, "model": (nc2_model(args.student_config) if args.student_config else
                                     yaml.safe_load((BASE / "student_model.yaml").read_text()))}
    (BASE / f"train_{args.run_name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"{len(data['training'])} training / {len(data['validation'])} validation conformations; "
          f"config {BASE / f'train_{args.run_name}.yaml'}", flush=True)
    return 0


def diffusion_log(traj_o, every_fs: float, n_lags: int = 80) -> float:
    """Einstein D of oxygen (1e-5 cm^2/s) from unwrapped O positions (frames, atoms, 3): MSD on log-spaced lags up to
    half the window, slope fitted over lags from 10% to 100% of that (dmts_fennol.diffusion_o's window, without its
    every-lag O(n^2) loop, which a 20 ns run cannot afford)."""
    n = len(traj_o)
    lags = np.unique(np.geomspace(1, max(2, n // 2 - 1), n_lags).astype(int))
    msd = np.array([((traj_o[lag:] - traj_o[:-lag]) ** 2).sum(-1).mean() for lag in lags])
    t = lags * every_fs
    sel = (t >= 0.1 * t[-1]) & (t <= t[-1])
    slope = np.polyfit(t[sel], msd[sel], 1)[0]  # A^2 / fs
    return slope / 6.0 * 1e-16 / 1e-15 / 1e-5


def stage_md(args) -> int:
    """STS (no --student) or DMTS-NC: BAOAB-RESPA with the force-only student every inner step and F_T - F_S as outer
    half kicks (dmts_fennol.py's Algorithm 1), HMR, HHF (--h-friction on hydrogens), and the rewind (D4): when
    max |F_T - F_S| over atoms exceeds the threshold, the interval is redone from its start with the teacher alone; with
    --rewind-save-ps (D4c, the paper's "rewinds until the last saved frame") the dynamics instead goes back to the last
    frame saved every that many ps, drops what was sampled after it, and runs --sts-after-rewind-ps of STS from there."""
    import sys

    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dmts_fennol as dm

    z, x0 = dm.read_tinker(Path(args.box))
    cell = np.eye(3) * args.cell
    out_dir = BASE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    m = dm.hmr_masses(z, args.hmr)
    minv = jnp.asarray(dm.ACC / m, jnp.float32)[:, None]
    dt = args.dt
    gam = np.where(z == 1, args.h_friction or args.friction, args.friction)[:, None]  # HHF: hydrogens only
    c1 = jnp.asarray(np.exp(-gam * dt), jnp.float32)
    c2 = jnp.asarray(np.sqrt(1.0 - np.exp(-2.0 * gam * dt)), jnp.float32)
    sigma = jnp.asarray(np.sqrt(dm.KB * args.temperature * dm.ACC / m), jnp.float32)[:, None]
    teacher = dm.Forces(Path(args.teacher), z, x0, cell, skin=args.teacher_skin, dt_fs=dt)
    student = None
    if args.student:
        student = dm.Forces(Path(args.student), z, x0, cell, skin=args.student_skin, dt_fs=dt)
        nc = jax.jit(lambda v, c: student.model.modules.apply(v, c)["nc_forces"])

        def student_call(x, steps=1, _s=student):  # the force-only head: no energy, no gradient
            conf = {**_s.conf, "coordinates": x}
            if _s.countdown <= 0:
                conf = _s.model.preprocessing.process(_s.state, conf)
                _s.state, _, conf, _ = _s.model.preprocessing.check_reallocate(_s.state, conf)
                _s.countdown = _s.stride - steps
                _s.rebuilds += 1
            else:
                conf = _s.model.preprocessing.update_skin(conf)
                _s.countdown -= steps
            _s.conf = conf
            return None, nc(_s.model.variables, conf) * _s.to_ev
    fast = student_call if student else teacher
    k = args.k if student else 1
    thr = args.rewind_threshold

    @jax.jit
    def b(v, f, h):
        return v + h * f * minv

    @jax.jit
    def boa(x, v, f, key, i):
        v = v + (0.5 * dt) * f * minv
        x = x + 0.5 * dt * v
        v = c1 * v + c2 * sigma * jax.random.normal(jax.random.fold_in(key, i), v.shape, v.dtype)
        # v after O is also returned: the full-step velocity's kinetic temperature runs low by O(dt^2 w^2) for stiff
        # O-H modes (about 3% for water at 1 fs), the post-O one does not (both are reported: T and T_mid)
        return x + 0.5 * dt * v, v, v

    rng = np.random.default_rng(args.seed)
    v = jnp.asarray(rng.normal(size=x0.shape) * np.sqrt(dm.KB * args.temperature * dm.ACC / m)[:, None], jnp.float32)
    x = jnp.asarray(x0, jnp.float32)
    key = jax.random.PRNGKey(args.seed)
    _, f_fast = fast(x)
    corr = jnp.zeros_like(x)
    if student:
        _, f_t = teacher(x)
        corr = f_t - f_fast
    n_warm = int(round(args.warm_ps * 1000 / dt))
    n_total = n_warm + int(round(args.ps * 1000 / dt))
    every = max(1, int(round(args.sample_fs / dt)))
    o_idx = np.nonzero(z == 8)[0]  # samples keep the oxygens only: the O-O RDF and D_O need nothing else
    samples, temps, rewinds, calls = [], [], 0, 0
    temps_mid, epots, sts_left, mid_from = [], [], 0, 0  # epots: teacher E_pot (eV) at the outer step after a sample
    n_sts = int(round(args.sts_after_rewind_ps * 1000 / dt))
    n_save = int(round(args.rewind_save_ps * 1000 / dt)) if (student is not None and args.rewind_save_ps > 0) else 0
    saved, saved_at, rewound_steps = None, -1, 0  # D4c: the last saved frame and the steps a rewind threw away
    t_seg, step, wall_acc = None, 0, 0.0
    ckpt = out_dir / f"state_{args.tag}.npz"
    n_ckpt = int(round(args.checkpoint_ps * 1000 / dt)) if args.checkpoint_ps > 0 else 0
    if args.resume and ckpt.exists():  # continue a long trajectory exactly where its last checkpoint left it
        st = np.load(ckpt)
        x, v, f_fast, corr = (jnp.asarray(st[q]) for q in ("x", "v", "f_fast", "corr"))
        step, wall_acc = int(st["step"]), float(st["wall"])
        rewinds, calls = int(st["rewinds"]), int(st["calls"])
        samples, temps = list(st["samples"]), list(st["temps"])
        if "temps_mid" in st:
            temps_mid, epots, sts_left, mid_from = list(st["temps_mid"]), list(st["epots"]), int(st["sts_left"]), int(st["mid_from"])
        else:  # a state from before T_mid and E_pot were recorded: they start here
            mid_from = len(temps)
        # the models' neighbour lists were built at the box file's positions: rebuild at the restored ones on the next
        # call (a rebuild is otherwise due only every `stride` steps, so a resumed run needs it)
        teacher.countdown = 0
        if student:
            student.countdown = 0
        print(f"resumed {ckpt} at step {step} ({wall_acc:.0f} s timed so far)", flush=True)

    def save_state():
        jax.block_until_ready(x)
        w = wall_acc + (time.perf_counter() - t_seg if t_seg is not None else 0.0)
        tmp = ckpt.with_suffix(".tmp.npz")
        np.savez(tmp, x=np.asarray(x), v=np.asarray(v), f_fast=np.asarray(f_fast), corr=np.asarray(corr), step=step,
                 wall=w, rewinds=rewinds, calls=calls, samples=np.asarray(samples, np.float32).reshape(-1, len(o_idx), 3),
                 temps=np.asarray(temps), temps_mid=np.asarray(temps_mid), epots=np.asarray(epots), sts_left=sts_left,
                 mid_from=mid_from)
        tmp.replace(ckpt)

    kT = lambda u: float((m[:, None] * np.asarray(u) ** 2).sum() / (3 * len(z) * dm.KB * dm.ACC))  # noqa: E731

    def teacher_interval(x, v, step, new):
        """k inner steps with the teacher alone (a rewound interval, or the STS window after a rewind)."""
        e_tt, f_tt = teacher(x)
        for _ in range(k):
            x, v, vm = boa(x, v, f_tt, key, np.int32(step))
            e_tt, f_tt = teacher(x)
            v = b(v, f_tt, 0.5 * dt)
            step += 1
            if step > n_warm and step % every == 0:
                new.append((np.asarray(x)[o_idx], kT(v), kT(vm)))
        return x, v, f_tt, e_tt, step

    while step < n_total:
        if step >= n_warm and t_seg is None:
            jax.block_until_ready(x)
            t_seg = time.perf_counter()
        if n_ckpt and step > 0 and step % n_ckpt < k:
            save_state()
        if n_save and step // n_save > saved_at:  # D4c: save a frame (in memory) at every --rewind-save-ps boundary
            saved_at = step // n_save
            saved = (x, v, f_fast, corr, step, len(samples), len(temps), len(temps_mid), len(epots), sts_left)
        start = (x, v, f_fast, corr, step)
        new, e_out = [], None
        if student and sts_left > 0:  # D4b: STS for --sts-after-rewind-ps after a rewind (the paper's "few ps")
            x, v, f_tt, e_out, step = teacher_interval(x, v, step, new)
            sts_left -= k
            _, f_fast = fast(x)
            corr = f_tt - f_fast
        else:
            if student:
                v = b(v, corr, 0.5 * k * dt)
            for _ in range(k):
                x, v, vm = boa(x, v, f_fast, key, np.int32(step))
                e_fast, f_fast = fast(x)
                v = b(v, f_fast, 0.5 * dt)
                step += 1
                if step > n_warm and step % every == 0:
                    new.append((np.asarray(x)[o_idx], kT(v), kT(vm)))
            e_out = None if student else e_fast
            if student:
                e_t, f_t = teacher(x, steps=k)
                calls += 1
                new_corr = f_t - f_fast
                if float(jnp.abs(new_corr).max()) > thr and saved is not None:  # D4c: back to the last saved frame
                    rewinds += 1
                    rewound_steps += step - saved[4]
                    x, v, f_fast, corr, step = saved[:5]
                    teacher.countdown = student.countdown = 0  # positions jumped back up to a ps: rebuild both lists
                    del samples[saved[5]:], temps[saved[6]:], temps_mid[saved[7]:], epots[saved[8]:]
                    sts_left = n_sts  # the STS window starts at the saved frame (the branch above, next intervals)
                    continue
                if float(jnp.abs(new_corr).max()) > thr:  # rewind: redo the interval with the teacher alone (D4)
                    rewinds += 1
                    x, v, f_fast, corr, step = start
                    new = []
                    x, v, f_tt, e_out, step = teacher_interval(x, v, step, new)
                    _, f_fast = fast(x)
                    corr = f_tt - f_fast
                    sts_left = n_sts
                else:
                    e_out = e_t
                    corr = new_corr
                    v = b(v, corr, 0.5 * k * dt)
        for xs, temp, temp_mid in new:
            samples.append(xs)
            temps.append(temp)
            temps_mid.append(temp_mid)
            epots.append(float(jnp.sum(e_out)))  # one system: the energy comes as shape (1,)
        if temps and not np.isfinite(temps[-1]):
            print(f"non-finite at step {step}", flush=True)
            break
        if args.log_every and step % (args.log_every * k) < k and temps:
            print(f"step {step}: T {np.mean(temps[-50:]):.1f} K, T_mid {np.mean(temps_mid[-50:]) if temps_mid else float('nan'):.1f} K,"
                  f" rewinds {rewinds}", flush=True)
    jax.block_until_ready(x)
    wall = wall_acc + (time.perf_counter() - t_seg)
    if n_ckpt:
        save_state()
    ps = (step - n_warm) * dt / 1000.0
    zo = np.full(len(o_idx), 8)
    r, g = dm.rdf_oo(samples, args.cell, zo)
    d = diffusion_log(np.asarray(samples), every * dt)
    res = {"tag": args.tag, "teacher": args.teacher, "student": args.student, "k": k, "dt_fs": dt, "outer_fs": k * dt,
           "hmr": args.hmr, "friction_per_fs": args.friction, "h_friction_per_fs": args.h_friction,
           "rewind_threshold_eV_A": thr, "rewinds": rewinds, "teacher_calls": calls, "atoms": len(z), "ps": ps,
           "wall_s": wall, "ms_per_fs": 1e3 * wall / (ps * 1000.0), "ns_per_day": ps / 1000.0 / (wall / 86400.0),
           "T_mean": float(np.mean(temps)), "T_std": float(np.std(temps)), "D_O_1e-5_cm2_s": d,
           "T_mid_mean": float(np.mean(temps_mid)) if temps_mid else None,
           "T_mid_std": float(np.std(temps_mid)) if temps_mid else None, "mid_samples": len(temps_mid),
           "Epot_kcal_mol_atom_mean": float(np.mean(epots)) * 23.060548 / len(z) if epots else None,
           "Epot_kcal_mol_atom_std": float(np.std(epots)) * 23.060548 / len(z) if epots else None,
           "sts_after_rewind_ps": args.sts_after_rewind_ps,
           "rewind_save_ps": args.rewind_save_ps, "rewound_ps": rewound_steps * dt / 1000.0,
           "rdf_r": r.tolist(), "rdf_oo": g.tolist(), "gpu": str(jax.devices()[0])}
    (out_dir / f"md_{args.tag}.json").write_text(json.dumps(res, indent=1))
    print(f"{args.tag}: {res['ns_per_day']:.2f} ns/day ({res['ms_per_fs']:.3f} ms/fs), T {res['T_mean']:.1f} K, "
          f"D_O {d:.2f}, rewinds {rewinds}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("student_config", "label", "train", "md"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-atoms", type=int, default=110)
    ap.add_argument("--n-confs", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--grid", choices=("narrow", "wide"), default="narrow")
    ap.add_argument("--run-name", default="student_run_v2", help="train: FeNNol output directory under data/baselines/dmts_nc")
    ap.add_argument("--max-force", type=float, default=0.0, help="train: drop labels with max |F| above this, eV/A (D5)")
    ap.add_argument("--loss-threshold", type=float, default=0.0, help="train: FeNNol loss threshold (teacher recipe: 1.5)")
    ap.add_argument("--batch-confs", type=int, default=96, help="label: conformations per teacher call (fixed)")
    ap.add_argument("--box", default=str(ROOT / "data" / "baselines" / "dmts" / "watersmall.xyz"))
    ap.add_argument("--cell", type=float, default=18.643)
    ap.add_argument("--teacher", default=str(TEACHER), help="label/md: teacher .fnx (MACE-OFF23(S) for Table 6)")
    ap.add_argument("--label-dir", default="labels", help="label/train: labels_maceoffS for the MACE-OFF23(S) teacher")
    ap.add_argument("--student", default="")
    ap.add_argument("--k", type=int, default=6, help="md: outer step in inner steps (paper: 1-6 fs stable for water)")
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--hmr", type=float, default=0.0)
    ap.add_argument("--friction", type=float, default=0.001, help="per fs")
    ap.add_argument("--h-friction", type=float, default=0.0, help="per fs, hydrogens only (HHF); 0 = --friction")
    ap.add_argument("--rewind-threshold", type=float, default=150.0 * 0.0433641, help="eV/A (D4: 150 kcal/mol/A)")
    ap.add_argument("--sts-after-rewind-ps", type=float, default=0.0,
                    help="md: teacher-only dynamics after a rewind, ps (D4b; the paper: 'a few picoseconds')")
    ap.add_argument("--teacher-skin", type=float, default=2.0,
                    help="md: teacher neighbour-list skin, A (FeNNol's 2 A; a smaller skin cuts the edge memory)")
    ap.add_argument("--student-skin", type=float, default=2.0, help="md: student neighbour-list skin, A")
    ap.add_argument("--rewind-save-ps", type=float, default=0.0,
                    help="md: D4c, rewind to the last frame saved every this many ps (0 = redo the interval only, D4)")
    ap.add_argument("--student-config", choices=("paper", "ours"), default="",
                    help="train: D7, the paper's force head (vectors + NLH repulsion) at the paper's sizes or ours")
    ap.add_argument("--recipe", choices=("teacher", "paper"), default="teacher",
                    help="train: optimiser and schedule; paper = DMTS-NC v3's Muon, 1e-5 -> 5e-4 -> 1e-6 one-cycle")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--ps", type=float, default=20.0)
    ap.add_argument("--warm-ps", type=float, default=2.0)
    ap.add_argument("--sample-fs", type=float, default=100.0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--checkpoint-ps", type=float, default=0.0, help="md: save the state every this many ps (0 = never)")
    ap.add_argument("--resume", action="store_true", help="md: continue from data/baselines/dmts_nc/results/state_<tag>.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="nc")
    args = ap.parse_args()
    return {"student_config": stage_student_config, "label": stage_label, "train": stage_train,
            "md": stage_md}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
