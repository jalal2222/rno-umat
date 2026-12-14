"""Abaqus input decks for the cyclically loaded notched bar.

A double-edge-notched bar of length 4, width 1 and thickness 0.5, with notch
radius equal to notch depth, 0.25, under 1.5 fully reversed cycles of nominal
axial strain at 0.75% amplitude. One quarter is meshed with C3D8R elements graded
towards the notch root and the free surface: symmetry on x = 0 and y = 0, z = L
held axially, and the axial displacement prescribed at z = 0.

Writes notched_rno.inp for the RNO subroutine, rno_umat.f, and notched_lc.inp for
the reference Lemaitre-Chaboche subroutine, lc_umat.f. The two decks share the
mesh, the loading and the step.

The RNO was trained on paths spanning a pseudo-time of 1 in n_ref - 1 increments,
and its explicit state update is stable only up to about that increment, so the
time increment is capped at 1 / (n_ref - 1). With TSCALE = 1 in the UMAT, the
default step time of 1 maps the history onto the unit pseudo-time of the training
paths; --step-time 4 spreads the same history over a pseudo-time of 4, a quarter
of the pace, in at least four times as many increments.

Usage:
    python notched_bar.py --run model --out examples
    cd examples
    export RNO_WEIGHTS_DIR=$PWD/../umat
    abaqus job=notched_rno user=../umat/rno_umat.f interactive
    abaqus job=notched_lc user=../umat/lc_umat.f interactive
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lc_3d import LemaitreChaboche3D

L_TOTAL, W_FULL, D_FULL = 4.0, 1.0, 0.5
R_NOTCH = 0.25
Z_C = L_TOTAL / 2.0
N_CYCLES, EPS_AMP = 1.5, 0.0075

N_Z_NOTCH, N_Z_FAR = 14, 16  # elements along z across the notch and on each side
N_Y, N_X = 8, 4
BIAS_Z, BIAS_Y = 1.36, 1.25  # > 1 clusters elements towards the notch and free surface
# A UMAT gives Abaqus no elastic moduli for its default hourglass control, so
# reduced-integration elements need an explicit hourglass stiffness.
HG_FRAC = 0.03  # hourglass stiffness as a fraction of the shear modulus

LC_NSTATV = 50  # chi1 (6), chi2 (6), R, p, DDSDDE (36) in lc_umat.f
VOIGT = ["11", "22", "33", "12", "13", "23"]


def grade(a, b, n, bias, dense_at_b=True):
    s = np.linspace(0.0, 1.0, n + 1)
    f = 1.0 - (1.0 - s) ** bias if dense_at_b else s**bias
    return a + (b - a) * f


def y_top(z):
    """Half-width of the bar at z: W/2, less the circular notch near z = Z_C."""
    dz = z - Z_C
    return (
        W_FULL / 2.0
        if abs(dz) >= R_NOTCH
        else W_FULL / 2.0 - np.sqrt(R_NOTCH**2 - dz**2)
    )


def node_id(i, j, k):
    return i + j * (N_X + 1) + k * (N_X + 1) * (N_Y + 1) + 1


def elem_id(i, j, k):
    return i + j * N_X + k * N_X * N_Y + 1


def mesh():
    zl, zr = Z_C - R_NOTCH, Z_C + R_NOTCH
    zs = np.unique(
        np.concatenate(
            [
                grade(0.0, zl, N_Z_FAR, BIAS_Z, True),
                np.linspace(zl, zr, N_Z_NOTCH + 1),
                grade(L_TOTAL, zr, N_Z_FAR, BIAS_Z, True)[::-1],
            ]
        )
    )
    n_z = len(zs) - 1
    nodes = []
    for k, z in enumerate(zs):
        ys = grade(0.0, y_top(z), N_Y, BIAS_Y, True)
        for j in range(N_Y + 1):
            for i in range(N_X + 1):
                nodes.append((node_id(i, j, k), i * (D_FULL / 2.0) / N_X, ys[j], z))
    elems = [
        (
            elem_id(i, j, k),
            [
                node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k),
                node_id(i, j + 1, k), node_id(i, j, k + 1), node_id(i + 1, j, k + 1),
                node_id(i + 1, j + 1, k + 1), node_id(i, j + 1, k + 1),
            ],
        )
        for k in range(n_z)
        for j in range(N_Y)
        for i in range(N_X)
    ]  # fmt: skip
    k_notch = int(np.argmin(np.abs(zs - Z_C)))
    k_gauge = int(np.argmin(np.abs(zs - 0.25 * L_TOTAL)))
    sets = {
        "LEFT": [node_id(i, j, 0) for i in range(N_X + 1) for j in range(N_Y + 1)],
        "RIGHT": [node_id(i, j, n_z) for i in range(N_X + 1) for j in range(N_Y + 1)],
        "SYMX": [node_id(0, j, k) for j in range(N_Y + 1) for k in range(n_z + 1)],
        "SYMY": [node_id(i, 0, k) for i in range(N_X + 1) for k in range(n_z + 1)],
    }
    probes = {
        "node_root": node_id(0, N_Y, k_notch),
        "elem_notch": elem_id(0, N_Y - 1, min(k_notch, n_z - 1)),
        "elem_gauge": elem_id(0, N_Y - 1, min(k_gauge, n_z - 1)),
    }
    return nodes, elems, sets, probes


def deck(label, material, depvar, nodes, elems, sets, probes, n_steps, step_time):
    """Input deck for one material; mesh, loading and step are shared."""
    dt = 1.0 / n_steps  # the training increment, for a step time of 1
    t = np.arange(1, n_steps + 1) * dt
    u_z_left = -EPS_AMP * np.sin(2.0 * np.pi * N_CYCLES * t) * L_TOTAL  # < 0 is tension
    hg_stiff = HG_FRAC * LemaitreChaboche3D().mu

    lines = [
        "*Heading",
        f"** Notched bar, uniaxial cyclic, {label}",
        f"** eps_zz = {EPS_AMP}*sin(2pi*{N_CYCLES}*t/T), T = {step_time:g}",
        "** u_z(LEFT) = -eps_zz*L, u_z(RIGHT) = 0",
        f"** L={L_TOTAL} W={W_FULL} D={D_FULL} R_notch={R_NOTCH}, quarter model",
        f"** {len(elems)} C3D8R, step time {step_time:g}, increment at most {dt:.8f}",
        "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
        "**",
        "*Node, nset=NALL",
    ]
    lines += [f"{n}, {x:.8f}, {y:.8f}, {z:.8f}" for n, x, y, z in nodes]
    lines.append("*Element, type=C3D8R, elset=ALL")
    lines += [f"{e}, " + ", ".join(str(q) for q in nl) for e, nl in elems]
    lines += ["*Solid Section, elset=ALL, material=MAT", ",", "*Hourglass Stiffness"]
    lines += [f"{hg_stiff:.6e}", "**"]
    for name, ns in sets.items():
        lines.append(f"*Nset, nset={name}")
        ids = sorted(set(ns))
        lines += [
            ", ".join(str(q) for q in ids[i : i + 16]) for i in range(0, len(ids), 16)
        ]
    lines += ["*Nset, nset=NOTCH_ROOT", f"{probes['node_root']}"]
    lines += ["*Elset, elset=E_NOTCH", f"{probes['elem_notch']}"]
    lines += ["*Elset, elset=E_GAUGE", f"{probes['elem_gauge']}", "**"]
    lines += material + depvar
    lines += [
        "**",
        "*Boundary",
        "RIGHT, 3, 3, 0.0",
        "SYMX, 1, 1, 0.0",
        "SYMY, 2, 2, 0.0",
    ]
    lines += ["**", "*Amplitude, name=AMP_LEFT_UZ, definition=TABULAR"]
    lines.append("0.0000000000e+00, 0.0000000000e+00")
    lines += [f"{t[n] * step_time:.10e}, {u_z_left[n]:.10e}" for n in range(n_steps)]
    n_inc = round(step_time * n_steps)
    lines += [
        "**",
        f"*Step, name=Notched, nlgeom=NO, inc={4 * n_inc}, unsymm=YES",
        "*Static",
        f"{dt:.10e}, {step_time:.1f}, {dt / 500:.10e}, {dt:.10e}",
        "**",
        "*Boundary, type=DISPLACEMENT, amplitude=AMP_LEFT_UZ",
        "LEFT, 3, 3, 1.0",
        "**",
        "*Output, field, frequency=1",
        "*Node Output",
        "U, RF",
        "*Element Output, elset=ALL, directions=YES",
        "S, E, SDV",
        "**",
        "*Output, history, frequency=1",
        "*Node Output, nset=LEFT",
        "U3, RF3",
        "*Element Output, elset=E_NOTCH",
        "S, SDV",
        "*Element Output, elset=E_GAUGE",
        "S, SDV",
        "*End Step",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Write the notched-bar Abaqus decks.")
    ap.add_argument(
        "--run", type=Path, default=Path("model"), help="folder with RUN.json"
    )
    ap.add_argument("--out", type=Path, default=Path("examples"))
    ap.add_argument(
        "--step-time", type=float, default=1.0, help="4 gives a quarter of the pace"
    )
    a = ap.parse_args()

    cfg = json.loads((a.run / "RUN.json").read_text())["cfg"]
    k, n_steps = cfg["k"], cfg["n_ref"] - 1
    nodes, elems, sets, probes = mesh()

    rno_depvar = ["*Depvar", f"  {k + 36},"]
    rno_depvar += [f"  {i + 1}, XI_{i + 1}" for i in range(k)]
    rno_depvar += [
        f"  {k + 1 + i * 6 + j}, C{VOIGT[i]}{VOIGT[j]}"
        for i in range(6)
        for j in range(6)
    ]
    lc_depvar = ["*Depvar", f"  {LC_NSTATV},"]
    lc_depvar += [f"  {i + 1}, chi1_{v}" for i, v in enumerate(VOIGT)]
    lc_depvar += [f"  {7 + i}, chi2_{v}" for i, v in enumerate(VOIGT)]
    lc_depvar += ["  13, R_drag", "  14, p_cum"]
    lc_depvar += [
        f"  {15 + i * 6 + j}, C{VOIGT[i]}{VOIGT[j]}" for i in range(6) for j in range(6)
    ]

    decks = {
        "notched_rno.inp": (
            "RNO UMAT",
            ["*Material, name=MAT", "*User Material, constants=1, unsymm", "0.0"],
            rno_depvar,
        ),
        "notched_lc.inp": (
            "reference LC UMAT",
            ["*Material, name=MAT", "*User Material, constants=0, unsymm"],
            lc_depvar,
        ),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (label, material, depvar) in decks.items():
        text = deck(
            label, material, depvar, nodes, elems, sets, probes, n_steps, a.step_time
        )
        (a.out / name).write_text(text, encoding="ascii")
        print(f"{a.out / name}")
    print(
        f"{len(nodes)} nodes, {len(elems)} C3D8R; probe elements: notch root "
        f"{probes['elem_notch']}, gauge {probes['elem_gauge']}"
    )


if __name__ == "__main__":
    main()
