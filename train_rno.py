"""Generate LC training data, train the RNO with a definiteness penalty, evaluate it.

The loss is

    L    = <(sigma_pred - sigma_ref)^2> + lambda_PD * L_PD,
    L_PD = <max(0, eps_PD - lambda_min(sym J))^2> / lambda_ref^2,

with stress made non-dimensional by E_norm and J = dsigma/deps, the tangent the
UMAT returns. A loss on stress alone leaves J unconstrained, and where J is
indefinite the Abaqus Newton iteration can be given ascent directions. The
penalty keeps the smallest eigenvalue of sym(J) above eps_PD = lambda_ref /
kappa, where lambda_ref is the largest eigenvalue of the elastic stiffness. The
LC reference satisfies this bound (--check-reference confirms it), so the
penalty does not pull the fit away from the reference. lambda_PD = 0 trains on
stress alone.

The data come from traj_gen_physical.py and lc_3d.py, which must be in the same
directory. With m > 1 each trajectory is solved on a grid m times finer and
every m-th point is kept.

Outputs, under --out:
    RUN.json                   configuration, scales, metrics, software versions
    NORMS.json                 strain and stress scales eps_norm and E_norm
    data/{train,val,test}.npz  eps, sig, mode, seed (and LC state with --store-state)
    model_best.pt              weights at the lowest validation loss
    model_final.pt             weights at the last epoch
    ckpt_best.pt               weights, optimiser and RNG state at the best epoch
    history.npz                losses, learning rate, validation RMSE and time per epoch
    predictions_test.npz       predicted and reference test stress in MPa

Usage:
    python train_rno.py --all --lambda-pd 10      # generate data, then train
    python train_rno.py --train --lambda-pd 0     # train on stress alone
    python train_rno.py --check-reference         # is eps_PD safe for this material?
    python train_rno.py --eval --out runs/rno     # re-evaluate a trained model
    python train_rno.py --summarise runs          # one line per run under runs/
    python train_rno.py --all --smoke             # quick end-to-end test

Requires numpy, scipy and torch.
"""

import argparse
import json
import platform
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lc_3d import LemaitreChaboche3D
from traj_gen_physical import PhysicalTrajectoryGenerator

F32 = torch.float32
MODES = ["bulk", "uniaxial", "biaxial", "surface_shear"]
COMP = ["s11", "s22", "s33", "s12", "s13", "s23"]
# Strain is stored with engineering shear g = 2 eps, so the shears carry weight
# 1/2 in the squared tensor norm.
STRAIN_W = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])

CFG = {
    # data
    "n_train_per_mode": 1200,
    "n_val_per_mode": 150,
    "n_test_per_mode": 150,
    "n_ref": 100,  # points per trajectory
    "eps_max": 0.02,  # bound on the norm of the driven strain
    "seg_range": (2, 10),  # straight segments per random walk
    "smooth_sigma": 1.0,  # Gaussian filter bandwidth, in increments of the n_ref grid
    "noise_frac": 0.0,
    "m": 32,  # solve on a grid m times finer and keep every m-th point
    "pct": 95.0,  # percentile that sets eps_norm and E_norm
    "data_seed": 0,
    # model
    "k": 12,  # number of internal state variables
    "n_layers": 3,
    "n_neurons": 256,
    # optimisation
    "loss": "mse",  # or "rel_l2"
    "n_epochs": 2000,
    "lr": 5e-4,
    "batch_size": 32,
    "clip_grad": 1.0,
    "sched_patience": 40,  # ReduceLROnPlateau
    "sched_factor": 0.5,
    "min_lr": 1e-5,
    "early_stop_patience": 120,  # applies only once lr has reached min_lr
    "seed": 0,  # weight initialisation and batch order
    # definiteness penalty
    "lambda_PD": 0.0,
    "pd_kappa": 1000.0,  # eps_PD = pd_lambda_ref_MPa / pd_kappa
    "pd_eps_MPa": None,  # gives eps_PD directly, overriding pd_kappa
    "pd_lambda_ref_MPa": 395000.0,  # largest elastic eigenvalue 3K = E / (1 - 2 nu)
    "n_pd": 8,  # increments per trajectory where the penalty is evaluated
    "pd_sample": "random",  # "random": redrawn every batch; "equal": evenly spaced
    # reporting
    "t_min": 1,  # skip t = 0, where the stress is zero by construction
    "zero_tol_MPa": 0.05,  # a component below this throughout is "held at zero"
    "log_every": 25,
    "out_dir": "runs/rno",
    "data_root": None,  # default <out_dir>/data; set it to share one dataset
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def _make_trajectory(task):
    """One trajectory. Defined at module level so that Pool can pickle it."""
    cfg, mode_i, seed = task
    m = cfg["m"]
    gen = PhysicalTrajectoryGenerator(
        LemaitreChaboche3D(),
        seg_range=tuple(cfg["seg_range"]),
        # scaled with m so that refining the grid does not also smooth the path
        smooth_sigma=cfg["smooth_sigma"] * m,
        noise_frac=cfg["noise_frac"],
    )
    n_fine = m * (cfg["n_ref"] - 1) + 1
    eps, sig, _, tang = gen.generate(
        MODES[mode_i], n_steps=n_fine, eps_max=cfg["eps_max"], seed=seed
    )
    keep = slice(None, None, m)
    out = {
        "mode": mode_i,
        "seed": seed,
        "eps": eps[keep].astype(np.float32),
        "sig": sig[keep].astype(np.float32),
    }
    if cfg.get("store_state"):
        _, _, state = LemaitreChaboche3D().solve_trajectory(eps)
        out["tang"] = tang[keep].astype(np.float32)
        for q in ("chi1", "chi2", "R", "p"):
            out[q] = state[q][keep].astype(np.float32)
        out["plastic"] = state["plastic"][keep]
    return out


def data_root(cfg):
    return Path(cfg["data_root"] or (Path(cfg["out_dir"]) / "data"))


def generate(cfg, workers=1):
    """Write the train, val and test splits and NORMS.json.

    Each split and mode has its own block of seeds, so no trajectory can appear
    in two splits.
    """
    out = data_root(cfg)
    out.mkdir(parents=True, exist_ok=True)
    n_per_mode = {
        "train": cfg["n_train_per_mode"],
        "val": cfg["n_val_per_mode"],
        "test": cfg["n_test_per_mode"],
    }
    seed_base = {"train": 0, "val": 10_000_000, "test": 20_000_000}
    n_fine = cfg["m"] * (cfg["n_ref"] - 1) + 1
    print(
        f"[data] m {cfg['m']}, n_ref {cfg['n_ref']}, n_fine {n_fine}, "
        f"eps_max {cfg['eps_max']}, seg_range {tuple(cfg['seg_range'])}"
    )

    for split, n in n_per_mode.items():
        t0 = time.time()
        tasks = [
            (cfg, mi, seed_base[split] + cfg["data_seed"] + 1_000_000 * mi + j)
            for mi in range(len(MODES))
            for j in range(n)
        ]
        if workers > 1:
            with Pool(workers) as pool:
                res = pool.map(_make_trajectory, tasks, chunksize=8)
        else:
            res = [_make_trajectory(t) for t in tasks]
        d = {
            q: np.stack([r[q] for r in res])
            for q in res[0]
            if q not in ("mode", "seed")
        }
        d["mode"] = np.array([r["mode"] for r in res], np.int64)
        d["seed"] = np.array([r["seed"] for r in res], np.int64)
        f = out / f"{split}.npz"
        np.savez_compressed(f, **d)
        print(
            f"[data] {split:5s} {d['eps'].shape} -> {f} "
            f"({f.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f} s)"
        )

    # Strain and stress scales, from the training split only.
    tr = np.load(out / "train.npz")
    eps, sig = tr["eps"], tr["sig"]
    eps_mag = np.sqrt((STRAIN_W * eps.reshape(-1, 6) ** 2).sum(-1))
    norms = {
        "eps_norm": float(np.percentile(eps_mag, cfg["pct"])),
        "E_norm": float(np.percentile(np.abs(sig), cfg["pct"])),
        "pct": cfg["pct"],
        "n_train": int(eps.shape[0]),
        "m": cfg["m"],
        "metric": (
            "eps: (1,1,1,1/2,1/2,1/2) engineering Voigt; E_norm: pct of |sigma_c|"
        ),
    }
    norms["tau"] = norms["eps_norm"] / norms["E_norm"]
    (out / "NORMS.json").write_text(json.dumps(norms, indent=2))
    print(
        f"[norms] eps_norm {norms['eps_norm']:.6f}, E_norm {norms['E_norm']:.2f} MPa, "
        f"tau {norms['tau']:.4e}"
    )
    return norms


def load(cfg, split):
    d = np.load(data_root(cfg) / f"{split}.npz")
    return {q: d[q] for q in d.files}


def mlp(in_dim, out_dim, n_layers, n_neurons):
    layers = [nn.Linear(in_dim, n_neurons), nn.SELU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SELU()]
    return nn.Sequential(*layers, nn.Linear(n_neurons, out_dim))


class RNO(nn.Module):
    """sigma_t = f(eps_t, xi_t),  xi_{t+1} = xi_t + g(eps_t, xi_t) * dt.

    Strain and stress are non-dimensional (eps / eps_norm, sigma / E_norm). The
    state update is explicit, so xi_t does not depend on eps_t and the tangent
    is df/deps alone: DDSDDE = df/deps / tau, with tau = eps_norm / E_norm.
    """

    def __init__(self, k=12, n_layers=3, n_neurons=256, dt_ref=1.0 / 99):
        super().__init__()
        self.k, self.dt_ref = k, float(dt_ref)
        self.f_net = mlp(6 + k, 6, n_layers, n_neurons)
        self.g_net = mlp(6 + k, k, n_layers, n_neurons)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(
                    mod.weight, mode="fan_in", nonlinearity="linear"
                )
                nn.init.zeros_(mod.bias)
        # start with stress and state rates close to zero
        for net in (self.f_net, self.g_net):
            nn.init.normal_(net[-1].weight, std=1e-3)

    def forward(self, eps, return_state=False):
        n_batch, n_steps, _ = eps.shape
        xi = eps.new_zeros(n_batch, self.k)
        sig, states = [], []
        for t in range(n_steps):
            states.append(xi)  # the state before the update goes with sig_t
            x = torch.cat([eps[:, t], xi], 1)
            sig.append(self.f_net(x))
            if t < n_steps - 1:
                xi = xi + self.g_net(x) * self.dt_ref
        sig = torch.stack(sig, 1)
        return (sig, torch.stack(states, 1)) if return_state else sig


def loss_mse(pred, true):
    return ((pred - true) ** 2).mean()


def loss_rel_l2(pred, true, floor=1e-12):
    """Relative L2 error per trajectory (Liu et al. 2023, Eq. 16), batch mean.

    The time grid is uniform, so the time integrals become sums and dt cancels.
    """
    num = ((pred - true) ** 2).flatten(1).sum(1)
    den = (true**2).flatten(1).sum(1).clamp_min(floor)
    return torch.sqrt(num / den).mean()


def f_jacobian(model, eps_n, xi_n, create_graph=True):
    """df/deps at fixed state xi_n, shape (M, 6, 6), J[m, i, j] = df_i/deps_j.

    With create_graph=True the result can be differentiated with respect to the
    weights, which is what the penalty needs.
    """
    e = eps_n.detach().requires_grad_(True)
    x = torch.cat([e, xi_n], -1).reshape(-1, 6 + model.k)
    y = model.f_net(x)
    # the six rows share one graph, so it is kept between calls
    rows = [
        torch.autograd.grad(
            y[:, i].sum(), e, create_graph=create_graph, retain_graph=True
        )[0].reshape(-1, 6)
        for i in range(6)
    ]
    return torch.stack(rows, 1)


def lambda_min(J, differentiable=True):
    """Smallest eigenvalue of sym(J), as v^T J v with v its eigenvector.

    v is found without gradients and then held fixed. For a simple eigenvalue
    this gives the correct gradient, and it avoids backpropagating through eigh,
    which returns NaN for repeated eigenvalues such as those of the elastic
    tangent.
    """
    S = (J + J.transpose(-1, -2)) / 2
    with torch.no_grad():
        v = torch.linalg.eigh(S.detach())[1][..., 0]
    if not differentiable:
        return torch.einsum("mi,mij,mj->m", v, S.detach(), v)
    return torch.einsum("mi,mij,mj->m", v, J, v)


def pd_eps_MPa(cfg):
    """eps_PD in MPa: pd_eps_MPa if set, otherwise lambda_ref / kappa."""
    if cfg.get("pd_eps_MPa") is not None:
        return float(cfg["pd_eps_MPa"])
    if not cfg["pd_kappa"]:
        return 0.0
    return float(cfg["pd_lambda_ref_MPa"]) / float(cfg["pd_kappa"])


def pd_indices(n_steps, n, how, t_min=1, device="cpu"):
    if how == "equal":
        return torch.linspace(t_min, n_steps - 1, n).long().to(device)
    return torch.randint(t_min, n_steps, (n,), device=device)


def loss_pd(model, eps_n, xi, idx, eps_pd, lam_ref, tau):
    """Mean squared shortfall of lambda_min below eps_PD, in MPa, over lambda_ref^2.

    sqrt(L_PD) * lambda_ref is then the RMS shortfall in MPa.
    """
    J = f_jacobian(model, eps_n[:, idx], xi[:, idx])
    lm = lambda_min(J) / tau
    return (torch.clamp(eps_pd - lm, min=0.0) ** 2).mean() / lam_ref**2


@torch.no_grad()
def predict(model, eps_MPa, norms, dev, batch=64):
    e = torch.as_tensor(eps_MPa / norms["eps_norm"], dtype=F32).to(dev)
    model.eval()
    p = torch.cat([model(e[i : i + batch]) for i in range(0, e.shape[0], batch)])
    return (p * norms["E_norm"]).cpu().numpy()


def evaluate(model, data, norms, cfg, tag=""):
    t_min = cfg["t_min"]
    pred = predict(model, data["eps"], norms, cfg["device"])
    true = data["sig"]
    err = (pred - true)[:, t_min:]

    num = ((pred - true) ** 2).reshape(len(true), -1).sum(1)
    den = np.maximum((true**2).reshape(len(true), -1).sum(1), 1e-30)
    out = {
        "t_min": t_min,
        "rmse_MPa": float(np.sqrt((err**2).mean())),
        "mae_MPa": float(np.abs(err).mean()),
        "max_abs_MPa": float(np.abs(err).max()),
        "rel_l2": float(np.mean(np.sqrt(num / den))),
        "rmse_per_comp_MPa": {
            COMP[c]: float(np.sqrt((err[..., c] ** 2).mean())) for c in range(6)
        },
        "rmse_per_mode_MPa": {
            MODES[i]: float(np.sqrt((err[data["mode"] == i] ** 2).mean()))
            for i in range(len(MODES))
            if (data["mode"] == i).any()
        },
    }
    # Error on the stress components a free-surface mode holds at zero.
    held = np.abs(true).max(axis=1) < cfg["zero_tol_MPa"]
    M = np.repeat(held[:, None, :], err.shape[1], axis=1)
    if M.any():
        out["held_zero"] = {
            "frac_entries": float(M.mean()),
            "rmse_MPa": float(np.sqrt((err[M] ** 2).mean())),
            "max_abs_pred_MPa": float(np.abs(pred[:, t_min:][M]).max()),
            "rmse_free_MPa": float(np.sqrt((err[~M] ** 2).mean())),
        }
    if tag:
        h = out.get("held_zero", {})
        line = (
            f"[eval:{tag}] RMSE {out['rmse_MPa']:.4f} MPa, "
            f"rel. L2 {100 * out['rel_l2']:.3f}%, max {out['max_abs_MPa']:.2f} MPa"
        )
        if h:
            line += (
                f", held at zero {h['rmse_MPa']:.4f} MPa "
                f"(peak {h['max_abs_pred_MPa']:.3f})"
            )
        print(line)
        print(
            "    per component [MPa] "
            + "  ".join(f"{c} {out['rmse_per_comp_MPa'][c]:.3f}" for c in COMP)
        )
        print(
            "    per mode [MPa] "
            + "  ".join(f"{q} {v:.3f}" for q, v in out["rmse_per_mode_MPa"].items())
        )
    return out, pred


def _lambda_min_stats(x, eps_pd):
    if x.size == 0:
        return None
    return {
        "n": int(x.size),
        "frac_neg": float((x < 0).mean()),
        "frac_below_eps": float((x < eps_pd).mean()),
        "min_MPa": float(x.min()),
        "p1_MPa": float(np.percentile(x, 1)),
        "median_MPa": float(np.median(x)),
        "rms_violation_MPa": float(np.sqrt((np.clip(eps_pd - x, 0, None) ** 2).mean())),
    }


def pd_report(model, data, norms, cfg, n_traj=200, batch=32):
    """lambda_min(sym J) in MPa over the first n_traj trajectories of a split.

    Reported only: the checkpoint is chosen on validation loss alone.
    """
    dev, tau = cfg["device"], norms["eps_norm"] / norms["E_norm"]
    e0 = pd_eps_MPa(cfg)
    lam_ref = float(cfg["pd_lambda_ref_MPa"])
    n = min(n_traj, data["eps"].shape[0])
    X = torch.as_tensor(data["eps"][:n] / norms["eps_norm"], dtype=F32).to(dev)
    model.eval()
    lm = []
    for i in range(0, n, batch):
        with torch.no_grad():
            _, xi = model(X[i : i + batch], return_state=True)
        with torch.enable_grad():
            J = f_jacobian(
                model,
                X[i : i + batch, cfg["t_min"] :],
                xi[:, cfg["t_min"] :],
                create_graph=False,
            )
            lm.append((lambda_min(J, differentiable=False) / tau).detach().cpu())
    lm = torch.cat(lm).numpy()

    out = {
        "eps_PD_MPa": e0,
        "lambda_ref_MPa": lam_ref,
        "kappa": lam_ref / e0 if e0 > 0 else float("inf"),
        "all": _lambda_min_stats(lm, e0),
    }
    if "plastic" in data:
        f = data["plastic"][:n, cfg["t_min"] :].reshape(-1)
        out["elastic"] = _lambda_min_stats(lm[~f], e0)
        out["plastic"] = _lambda_min_stats(lm[f], e0)

    # The trained tangent at eps = 0, xi = 0 should have lambda_max = lambda_ref.
    z = torch.zeros(1, 1, 6, device=dev)
    with torch.enable_grad():
        J0 = f_jacobian(
            model, z, torch.zeros(1, 1, model.k, device=dev), create_graph=False
        )
    ev0 = torch.linalg.eigvalsh((J0 + J0.mT) / 2).detach().cpu().numpy()[0] / tau
    out["elastic_anchor"] = {
        "lambda_max_MPa": float(ev0.max()),
        "lambda_min_MPa": float(ev0.min()),
        "lambda_ref_rel_err": float(ev0.max() / lam_ref - 1),
    }

    a = out["all"]
    print(
        f"[pd] eps_PD {e0:.1f} MPa (kappa {out['kappa']:.0f}, "
        f"lambda_ref {lam_ref:.0f}), {a['n']:,} increments"
    )
    print(
        f"    lambda_min < 0: {100 * a['frac_neg']:.3f}%   < eps_PD: "
        f"{100 * a['frac_below_eps']:.3f}%   min {a['min_MPa']:.1f}   "
        f"1st pct {a['p1_MPa']:.1f}   median {a['median_MPa']:.1f} MPa"
    )
    for q in ("elastic", "plastic"):
        b = out.get(q)
        if b:
            print(
                f"    {q:8s} lambda_min < 0: {100 * b['frac_neg']:7.3f}%   "
                f"min {b['min_MPa']:10.1f}   median {b['median_MPa']:10.1f} MPa"
            )
    print(
        f"    at eps = 0, xi = 0: lambda_max {ev0.max():.0f} MPa against lambda_ref "
        f"{lam_ref:.0f} ({100 * out['elastic_anchor']['lambda_ref_rel_err']:+.1f}%)"
    )
    return out


def check_reference(cfg, n_traj=100):
    """Evaluate L_PD on the LC tangent over the first n_traj test trajectories.

    The penalty should be zero there. If the reference tangent itself is
    indefinite, the material softens and the penalty should not be used.
    """
    d = load(cfg, "test")
    t_min = cfg["t_min"]
    if "tang" in d:
        C = d["tang"][:n_traj, t_min:]
    else:
        # Re-solve the stored strain paths. With m > 1 these are the decimated
        # paths, so the states differ slightly from those of the fine solve.
        print(
            "[check] no stored tangents (see --store-state); re-solving the test paths"
        )
        lc = LemaitreChaboche3D()
        n = min(n_traj, d["eps"].shape[0])
        C = np.stack(
            [lc.solve_trajectory(d["eps"][i].astype(np.float64))[1] for i in range(n)]
        )
        C = C[:, t_min:]
    C = C.reshape(-1, 6, 6).astype(np.float64)
    lm = np.linalg.eigvalsh((C + C.transpose(0, 2, 1)) / 2).min(-1)
    e0 = pd_eps_MPa(cfg)
    lam_ref = float(cfg["pd_lambda_ref_MPa"])
    L = float((np.clip(e0 - lm, 0, None) ** 2).mean()) / lam_ref**2
    floor = lm.min()
    print(f"\n[check-reference] {len(lm):,} reference tangents")
    print(
        f"    lambda_min: min {lm.min():.1f}, 1st pct {np.percentile(lm, 1):.1f}, "
        f"median {np.median(lm):.1f} MPa; negative on {100 * (lm < 0).mean():.4f}%"
    )
    print(f"    eps_PD {e0:.1f} MPa, L_PD on the reference {L:.4e}")
    if (lm < 0).any():
        print(
            f"    The reference tangent is indefinite on {100 * (lm < 0).mean():.3f}% "
            "of increments: the material softens, so do not use the penalty."
        )
    elif L > 0:
        print(
            f"    eps_PD is above the reference floor, so the penalty would act on the "
            f"reference. Use eps_PD < {floor:.1f} MPa "
            f"(kappa > {lam_ref / max(floor, 1e-9):.0f})."
        )
    else:
        print(
            f"    L_PD is zero on the reference. eps_PD could be raised to "
            f"{floor:.1f} MPa (kappa {lam_ref / max(floor, 1e-9):.0f})."
        )
    return {
        "ref_min_MPa": float(lm.min()),
        "ref_frac_neg": float((lm < 0).mean()),
        "eps_PD_MPa": e0,
        "L_PD_reference": L,
        "ok": bool(L == 0 and (lm >= 0).all()),
    }


def train(cfg):
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dev = cfg["device"]
    norms_file = data_root(cfg) / "NORMS.json"
    if not norms_file.exists():
        raise FileNotFoundError(f"{norms_file} not found; run --generate first")
    norms = json.loads(norms_file.read_text())

    tr, va, te = (load(cfg, s) for s in ("train", "val", "test"))
    T = tr["eps"].shape[1]
    for name, s in (("val", va), ("test", te)):
        if s["eps"].shape[1] != T:
            raise ValueError(
                f"{name} has {s['eps'].shape[1]} points per trajectory, train {T}"
            )

    def to_tensors(d):
        return (
            torch.as_tensor(d["eps"] / norms["eps_norm"], dtype=F32).to(dev),
            torch.as_tensor(d["sig"] / norms["E_norm"], dtype=F32).to(dev),
        )

    Xtr, Ytr = to_tensors(tr)
    Xva, Yva = to_tensors(va)

    torch.manual_seed(1000 + cfg["seed"])
    np.random.seed(1000 + cfg["seed"])
    model = RNO(cfg["k"], cfg["n_layers"], cfg["n_neurons"], 1.0 / (T - 1)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    crit = {"mse": loss_mse, "rel_l2": loss_rel_l2}[cfg["loss"]]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        "min",
        factor=cfg["sched_factor"],
        patience=cfg["sched_patience"],
        min_lr=cfg["min_lr"],
    )

    N, B = Xtr.shape[0], cfg["batch_size"]
    e0 = pd_eps_MPa(cfg)
    lam_ref, tau = float(cfg["pd_lambda_ref_MPa"]), norms["eps_norm"] / norms["E_norm"]
    lam_pd = float(cfg["lambda_PD"])
    print(
        f"[model] k {cfg['k']}, {cfg['n_layers']} x {cfg['n_neurons']}, "
        f"{n_par:,} parameters, dt_ref {1.0 / (T - 1):.6f}, device {dev}"
    )
    loss_desc = f"[loss] {cfg['loss']}"
    if lam_pd > 0:
        loss_desc += (
            f" + {lam_pd:g} * L_PD, eps_PD {e0:.1f} MPa, {cfg['n_pd']} of {T} "
            f"increments per trajectory ({cfg['pd_sample']})"
        )
    print(loss_desc)
    print(
        f"[train] {N} trajectories, {-(-N // B)} batches per epoch, "
        f"up to {cfg['n_epochs']} epochs"
    )

    hist = {
        q: []
        for q in (
            "train_loss",
            "val_loss",
            "val_rmse_MPa",
            "lr",
            "epoch_s",
            "L_mse",
            "L_PD",
            "rms_viol_MPa",
        )
    }
    best, best_ep, best_sd = float("inf"), -1, None
    stale, stopped = 0, None
    t0 = time.time()

    for ep in range(1, cfg["n_epochs"] + 1):
        te0 = time.time()
        model.train()
        perm = torch.randperm(N, device=dev)
        acc, a_m, a_p, nb = 0.0, 0.0, 0.0, 0
        for i in range(0, N, B):
            j = perm[i : i + B]
            if lam_pd > 0:
                sig_p, xi = model(Xtr[j], return_state=True)
                Lm = crit(sig_p, Ytr[j])
                idx = pd_indices(T, cfg["n_pd"], cfg["pd_sample"], cfg["t_min"], dev)
                Lp = loss_pd(model, Xtr[j], xi, idx, e0, lam_ref, tau)
                L = Lm + lam_pd * Lp
                a_m += float(Lm.detach())
                a_p += float(Lp.detach())
            else:
                L = Lm = crit(model(Xtr[j]), Ytr[j])
                a_m += float(L.detach())
            opt.zero_grad()
            L.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
            opt.step()
            acc += float(L.detach())
            nb += 1

        model.eval()
        with torch.no_grad():
            vp = torch.cat([model(Xva[i : i + 64]) for i in range(0, len(Xva), 64)])
            v = float(crit(vp, Yva))
            vr = float(
                torch.sqrt(
                    (((vp - Yva) * norms["E_norm"])[:, cfg["t_min"] :] ** 2).mean()
                )
            )
        sched.step(v)
        lr_now = opt.param_groups[0]["lr"]
        if v < best:
            best, best_ep, stale = v, ep, 0
            best_sd = {
                q: p.detach().cpu().clone() for q, p in model.state_dict().items()
            }
            torch.save(
                {
                    "model": best_sd,
                    "opt": opt.state_dict(),
                    "epoch": ep,
                    "val": v,
                    "rng": torch.get_rng_state(),
                    "cfg": _jsonable(cfg),
                },
                out / "ckpt_best.pt",
            )
        else:
            stale += 1
        rv = np.sqrt(a_p / nb) * lam_ref if lam_pd > 0 else 0.0
        epoch_values = (
            acc / nb,
            v,
            vr,
            lr_now,
            time.time() - te0,
            a_m / nb,
            a_p / nb,
            rv,
        )
        for q, value in zip(hist, epoch_values):
            hist[q].append(value)

        if ep == 1 or ep % cfg["log_every"] == 0:
            msg = (
                f"    epoch {ep:5d}  train {acc / nb:.4e}  val {v:.4e}  "
                f"val RMSE {vr:8.4f} MPa  lr {lr_now:.1e}  ({time.time() - t0:.0f} s)"
            )
            if lam_pd > 0:
                msg += (
                    f"\n                L_mse {a_m / nb:.4e}  L_PD {a_p / nb:.4e}  "
                    f"RMS shortfall {rv:7.2f} MPa"
                )
            print(msg)

        # Stop once lr is at its floor and the best validation loss is at least
        # early_stop_patience epochs old.
        if (
            cfg["early_stop_patience"]
            and lr_now <= cfg["min_lr"] * 1.001
            and stale >= cfg["early_stop_patience"]
        ):
            stopped = ep
            print(
                f"    stopped at epoch {ep}: lr at {cfg['min_lr']:.1e} and no "
                f"improvement for {stale} epochs (best epoch {best_ep})"
            )
            break

    wall = time.time() - t0
    torch.save(model.state_dict(), out / "model_final.pt")
    model.load_state_dict(best_sd)
    torch.save(best_sd, out / "model_best.pt")
    np.savez(out / "history.npz", **{q: np.array(v) for q, v in hist.items()})
    print(
        f"[train] {len(hist['val_loss'])} epochs in {wall:.0f} s; "
        f"best epoch {best_ep} (val {best:.4e})"
    )

    res = {}
    pd_res = pd_report(model, te, norms, cfg)
    for name, d in (("test", te), ("val", va), ("train", tr)):
        res[name], p = evaluate(model, d, norms, cfg, tag=name)
        if name == "test":
            np.savez_compressed(
                out / "predictions_test.npz",
                pred_MPa=p.astype(np.float32),
                true_MPa=d["sig"],
                eps=d["eps"],
                mode=d["mode"],
                seed=d["seed"],
            )

    run = {
        "cfg": _jsonable(cfg),
        "norms": norms,
        "n_params": n_par,
        "pd": pd_res,
        "eps_PD_MPa": e0,
        "best_epoch": best_ep,
        "val_best": best,
        "epochs_run": len(hist["val_loss"]),
        "early_stopped_at": stopped,
        "wall_s": round(wall, 1),
        "median_epoch_s": float(np.median(hist["epoch_s"])),
        "results": res,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (out / "RUN.json").write_text(json.dumps(run, indent=2, default=float))
    print(f"[save] {out}")
    return res


def _jsonable(cfg):
    return {q: list(v) if isinstance(v, tuple) else v for q, v in cfg.items()}


def evaluate_only(cfg):
    out = Path(cfg["out_dir"])
    norms = json.loads((data_root(cfg) / "NORMS.json").read_text())
    te = load(cfg, "test")
    sd = torch.load(out / "model_best.pt", map_location="cpu", weights_only=True)
    # architecture from the weight shapes
    w0 = sd["f_net.0.weight"]
    k, nw = int(w0.shape[1]) - 6, int(w0.shape[0])
    nl = len([q for q in sd if q.startswith("f_net.") and q.endswith(".weight")]) - 1
    model = RNO(k, nl, nw, 1.0 / (te["eps"].shape[1] - 1)).to(cfg["device"])
    model.load_state_dict(sd)
    print(f"[eval] {out}/model_best.pt (k {k}, {nl} x {nw})")
    r = evaluate(model, te, norms, cfg, tag="test")[0]
    r["pd"] = pd_report(model, te, norms, cfg)
    return r


def summarise(root):
    """Print one line per root/*/RUN.json."""
    files = sorted(Path(root).glob("*/RUN.json"))
    if not files:
        print(f"no */RUN.json under {root}")
        return
    runs = [(f, json.loads(f.read_text())) for f in files]
    runs.sort(
        key=lambda fr: (
            fr[1]["cfg"].get("lambda_PD", 0.0),
            fr[1]["cfg"]["k"],
            fr[1]["cfg"]["seed"],
        )
    )
    losses = sorted({r["cfg"]["loss"] for _, r in runs})
    print(f"{root}: loss {'/'.join(losses)}, checkpoint at the lowest validation loss")
    print(
        f"{'run':>20}{'k':>4}{'lam_PD':>9}{'ep':>6}{'best':>6}{'hours':>7}{'RMSE':>9}"
        f"{'relL2':>8}{'held0':>8}{'frac<0':>9}{'min lmin':>10}{'RMSviol':>9}"
    )
    print("-" * 111)
    nan = float("nan")
    for f, r in runs:
        c, t = r["cfg"], r["results"]["test"]
        h = t.get("held_zero", {})
        pd = (r.get("pd") or {}).get("all") or {}
        print(
            f"{f.parent.name[:20]:>20}{c['k']:>4}{c.get('lambda_PD', 0):>9g}"
            f"{r['epochs_run']:>6}{r['best_epoch']:>6}{r['wall_s'] / 3600:>7.2f}"
            f"{t['rmse_MPa']:>9.4f}{100 * t['rel_l2']:>7.2f}%"
            f"{h.get('rmse_MPa', nan):>8.4f}"
            f"{100 * pd.get('frac_neg', nan):>8.3f}%{pd.get('min_MPa', nan):>10.1f}"
            f"{pd.get('rms_violation_MPa', nan):>9.2f}"
        )
    print("-" * 111)
    print(
        "Test split, t >= t_min. RMSE, held0, min lmin and RMSviol in MPa;\n"
        "frac<0 is the share of increments with an indefinite tangent."
    )


def main():
    ap = argparse.ArgumentParser(
        description="Generate LC data, train the RNO and evaluate it."
    )
    ap.add_argument("--generate", action="store_true", help="generate the dataset")
    ap.add_argument("--train", action="store_true", help="train on an existing dataset")
    ap.add_argument("--all", action="store_true", help="generate, then train")
    ap.add_argument("--eval", action="store_true", help="evaluate <out>/model_best.pt")
    ap.add_argument(
        "--smoke", action="store_true", help="tiny dataset and model, for testing"
    )
    ap.add_argument(
        "--workers", type=int, default=1, help="processes for data generation"
    )
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="dataset directory, default <out>/data",
    )
    ap.add_argument(
        "--summarise",
        type=str,
        default=None,
        metavar="DIR",
        help="print a table of every DIR/*/RUN.json",
    )
    ap.add_argument("--lambda-pd", type=float, default=None, help="weight of L_PD")
    ap.add_argument(
        "--pd-kappa",
        type=float,
        default=None,
        help="eps_PD = lambda_ref / kappa; 0 gives eps_PD = 0",
    )
    ap.add_argument("--pd-eps-mpa", type=float, default=None, help="eps_PD in MPa")
    ap.add_argument(
        "--pd-lambda-ref",
        type=float,
        default=None,
        help="floor elastic eigenvalue in MPa",
    )
    ap.add_argument("--n-pd", type=int, default=None)
    ap.add_argument("--pd-sample", choices=["random", "equal"], default=None)
    ap.add_argument(
        "--check-reference",
        action="store_true",
        help="evaluate L_PD on the LC tangent of the test split",
    )
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-neurons", type=int, default=None)
    ap.add_argument("--loss", choices=["mse", "rel_l2"], default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--n-train-per-mode", type=int, default=None)
    ap.add_argument(
        "--store-state",
        action="store_true",
        help="also store the LC tangent and internal variables",
    )
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    cfg = dict(CFG)
    if a.threads:
        torch.set_num_threads(a.threads)
        torch.set_num_interop_threads(1)
    for key, v in (
        ("out_dir", a.out),
        ("k", a.k),
        ("n_layers", a.n_layers),
        ("n_neurons", a.n_neurons),
        ("loss", a.loss),
        ("n_epochs", a.epochs),
        ("lr", a.lr),
        ("batch_size", a.batch_size),
        ("m", a.m),
        ("seed", a.seed),
        ("data_seed", a.data_seed),
        ("n_train_per_mode", a.n_train_per_mode),
        ("data_root", a.data_root),
        ("lambda_PD", a.lambda_pd),
        ("pd_kappa", a.pd_kappa),
        ("pd_eps_MPa", a.pd_eps_mpa),
        ("pd_lambda_ref_MPa", a.pd_lambda_ref),
        ("n_pd", a.n_pd),
        ("pd_sample", a.pd_sample),
    ):
        if v is not None:
            cfg[key] = v
    cfg["store_state"] = a.store_state
    if a.no_early_stop:
        cfg["early_stop_patience"] = 0
    if a.smoke:
        cfg.update(
            n_train_per_mode=20,
            n_val_per_mode=8,
            n_test_per_mode=8,
            n_epochs=15,
            log_every=2,
            k=min(cfg["k"], 6),
            n_neurons=64,
            n_layers=2,
            early_stop_patience=0,
            n_pd=4,
            out_dir=a.out or "runs/smoke",
        )

    if a.summarise:
        summarise(a.summarise)
        return
    if a.check_reference:
        check_reference(cfg)
        return
    if a.all or a.generate:
        generate(cfg, workers=a.workers)
    if a.all or a.train:
        train(cfg)
    if a.eval and not (a.all or a.train):
        evaluate_only(cfg)
    if not any((a.all, a.generate, a.train, a.eval)):
        ap.print_help()


if __name__ == "__main__":
    main()
