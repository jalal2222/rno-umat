"""Write an Abaqus/Standard UMAT for an RNO trained with train_rno.py.

Reads model_best.pt and RUN.json from a training run and writes to --out:

    rno_weights.bin  the weights in float64: f_net, then g_net, each layer as W
                     in column-major order followed by b
    rno_umat.f       a fixed-form Fortran UMAT that reads rno_weights.bin

On each call the UMAT reads the state xi_n from STATEV(1:k), which Abaqus resets
to its start-of-increment value on every call, and then

    1. advances the state with the strain at the start of the increment,
           xi = xi_n + g(STRAN / EPS_NORM, xi_n) * DTIME * TSCALE,
    2. evaluates the stress with the strain at the end of the increment,
           STRESS = E_NORM * f((STRAN + DSTRAN) / EPS_NORM, xi),
    3. returns DDSDDE = (E_NORM / EPS_NORM) * df/deps at fixed xi, either by
       forward-mode differentiation, which is exact, or by central differences.

This is the order used in training, so xi does not depend on DSTRAN and the
tangent has no part that passes through the state.

Usage:
    python export_umat.py --run runs/rno --out umat_export
    python export_umat.py --run runs/rno --out umat_export --tangent fd --h 1e-6
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_rno import RNO

SELU_ALPHA = 1.6732632423543772848170429916717
SELU_LAMBDA = 1.0507009873554804934193349852946
WEIGHTS_FILE = "rno_weights.bin"


def load_run(run_dir):
    run = json.loads((run_dir / "RUN.json").read_text())
    sd = torch.load(run_dir / "model_best.pt", map_location="cpu", weights_only=True)
    w0 = sd["f_net.0.weight"]
    k, n_neurons = int(w0.shape[1]) - 6, int(w0.shape[0])
    n_layers = (
        len([q for q in sd if q.startswith("f_net.") and q.endswith(".weight")]) - 1
    )
    model = RNO(k, n_layers, n_neurons, 1.0 / (run["cfg"]["n_ref"] - 1))
    model.load_state_dict(sd)
    return model.eval(), run


def net_layers(model, net):
    """[(W, b), ...] of one sub-network, in float64."""
    return [
        (
            m.weight.detach().numpy().astype(np.float64),
            m.bias.detach().numpy().astype(np.float64),
        )
        for m in getattr(model, net)
        if isinstance(m, torch.nn.Linear)
    ]


def write_weights(path, f_layers, g_layers):
    with open(path, "wb") as fh:
        for W, b in f_layers + g_layers:
            fh.write(W.tobytes(order="F"))
            fh.write(b.tobytes())


def read_weights(path, shapes):
    """Read the weights back in the order and layout the UMAT uses."""
    out = []
    with open(path, "rb") as fh:
        for r, c in shapes:
            W = np.frombuffer(fh.read(r * c * 8), np.float64).reshape(r, c, order="F")
            b = np.frombuffer(fh.read(r * 8), np.float64)
            out.append((W, b))
        if fh.read():
            raise RuntimeError(f"{path} is longer than the architecture needs")
    return out


def f_and_jacobian(layers, x):
    """f and df/deps by forward mode, as EVAL_FJ in the UMAT computes them."""
    h = np.asarray(x, np.float64)
    J = np.eye(len(h))[:, :6]  # identity on the strain, zero on the state
    for i, (W, b) in enumerate(layers):
        h = W @ h + b
        J = W @ J
        if i < len(layers) - 1:
            z = h
            h = np.where(
                z > 0, SELU_LAMBDA * z, SELU_LAMBDA * SELU_ALPHA * (np.exp(z) - 1.0)
            )
            J = J * np.where(z > 0, SELU_LAMBDA, h + SELU_LAMBDA * SELU_ALPHA)[:, None]
    return h, J


def check_export(model, f_layers, k, n_probe=12, seed=0):
    """Compare the exported f_net and its forward-mode Jacobian with the model."""
    m64 = copy.deepcopy(model).double()
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_probe):
        x = np.concatenate([rng.normal(0, 0.6, 6), rng.normal(0, 0.3, k)])
        val, jac = f_and_jacobian(f_layers, x)
        xt = torch.as_tensor(x)
        ref_val = m64.f_net(xt).detach().numpy()
        ref_jac = torch.func.jacrev(lambda e, xt=xt: m64.f_net(torch.cat([e, xt[6:]])))(
            xt[:6]
        )
        ref_jac = ref_jac.detach().numpy()
        for a, b in ((val, ref_val), (jac, ref_jac)):
            worst = max(worst, np.linalg.norm(a - b) / np.linalg.norm(b))
    if worst > 1e-10:
        raise RuntimeError(
            f"exported network differs from the model (rel. error {worst:.2e})"
        )
    return worst


def _d(v):
    """Fortran double-precision literal."""
    return f"{float(v):.15e}".replace("e", "D")


def _statement(head, items, cont="     &     "):
    """Join items after head, continuing lines so none passes column 72."""
    lines, cur = [], head
    for i, item in enumerate(items):
        piece = item + ("," if i < len(items) - 1 else "")
        if len(cur) + len(piece) > 71:
            lines.append(cur)
            cur = cont + piece
        else:
            cur += piece
    lines.append(cur)
    return "\n".join(lines)


def _weight_names(p, n_tot):
    return [f"{p}_{x}{i}" for i in range(n_tot) for x in ("W", "B")]


def _common(p, n_out, a):
    """Declarations and COMMON block holding the weights of net p (F or G)."""
    n_tot = a["nlay"] + 1
    lines = [
        f"      REAL*8 {p}_W{i}({a['nn'] if i < a['nlay'] else n_out},"
        f"{a['ni'] if i == 0 else a['nn']}),{p}_B{i}"
        f"({a['nn'] if i < a['nlay'] else n_out})"
        for i in range(n_tot)
    ]
    lines.append(_statement(f"      COMMON /{p}_NET/ ", _weight_names(p, n_tot)))
    return "\n".join(lines)


def _eval_sub(name, p, n_out, a):
    """Value of net p at XV."""
    nn, ni, nlay = a["nn"], a["ni"], a["nlay"]
    hid = [f"L{i}" for i in range(nlay)]
    s = [
        "C" + "=" * 69,
        f"      SUBROUTINE {name}(XV,RES)",
        "      IMPLICIT NONE",
        f"      REAL*8 XV({ni}), RES({n_out})",
        _common(p, n_out, a),
        f"      REAL*8 {', '.join(f'{q}({nn})' for q in hid)}",
        "      INTEGER I, J",
        f"      DO I = 1, {nn}",
        f"          {hid[0]}(I) = {p}_B0(I)",
        f"          DO J = 1, {ni}",
        f"              {hid[0]}(I) = {hid[0]}(I) + {p}_W0(I,J)*XV(J)",
        "          END DO",
        "      END DO",
        f"      CALL SELU_VEC({hid[0]},{nn})",
    ]
    for li in range(1, nlay):
        prev = hid[li - 1]
        s += [
            f"      DO I = 1, {nn}",
            f"          {hid[li]}(I) = {p}_B{li}(I)",
            f"          DO J = 1, {nn}",
            f"              {hid[li]}(I) = {hid[li]}(I) + {p}_W{li}(I,J)*{prev}(J)",
            "          END DO",
            "      END DO",
            f"      CALL SELU_VEC({hid[li]},{nn})",
        ]
    s += [
        f"      DO I = 1, {n_out}",
        f"          RES(I) = {p}_B{nlay}(I)",
        f"          DO J = 1, {nn}",
        f"              RES(I) = RES(I) + {p}_W{nlay}(I,J)*{hid[-1]}(J)",
        "          END DO",
        "      END DO",
        "      RETURN",
        "      END",
    ]
    return "\n".join(s)


def _eval_fj_sub(a):
    """f at XV and df/dXV(1:6), by forward mode."""
    nn, ni, nlay = a["nn"], a["ni"], a["nlay"]
    hid = [f"L{i}" for i in range(nlay)]
    jac = [f"JM{i}" for i in range(nlay)]
    s = [
        "C" + "=" * 69,
        "C     f at XV and its derivative with respect to XV(1:6), carried",
        "C     through the layers with the values. XV(7:) is the state, held",
        "C     fixed, so the first layer's derivative is W0(:,1:6).",
        "      SUBROUTINE EVAL_FJ(XV,RES,DJ)",
        "      IMPLICIT NONE",
        f"      REAL*8 XV({ni}), RES(6), DJ(6,6)",
        _common("F", 6, a),
    ]
    s += [f"      REAL*8 {q}({nn})" for q in hid]
    s += [f"      REAL*8 {q}({nn},6)" for q in jac]
    s += [
        "      REAL*8 ACC",
        "      INTEGER I, J, M",
        f"      DO I = 1, {nn}",
        f"          {hid[0]}(I) = F_B0(I)",
        f"          DO J = 1, {ni}",
        f"              {hid[0]}(I) = {hid[0]}(I) + F_W0(I,J)*XV(J)",
        "          END DO",
        "          DO J = 1, 6",
        f"              {jac[0]}(I,J) = F_W0(I,J)",
        "          END DO",
        "      END DO",
        f"      CALL SELU_JAC({hid[0]},{jac[0]},{nn})",
    ]
    for li in range(1, nlay):
        prev = hid[li - 1]
        s += [
            f"      DO I = 1, {nn}",
            f"          {hid[li]}(I) = F_B{li}(I)",
            f"          DO M = 1, {nn}",
            f"              {hid[li]}(I) = {hid[li]}(I) + F_W{li}(I,M)*{prev}(M)",
            "          END DO",
            "          DO J = 1, 6",
            "              ACC = 0.0D0",
            f"              DO M = 1, {nn}",
            f"                  ACC = ACC + F_W{li}(I,M)*{jac[li - 1]}(M,J)",
            "              END DO",
            f"              {jac[li]}(I,J) = ACC",
            "          END DO",
            "      END DO",
            f"      CALL SELU_JAC({hid[li]},{jac[li]},{nn})",
        ]
    s += [
        "      DO I = 1, 6",
        f"          RES(I) = F_B{nlay}(I)",
        f"          DO M = 1, {nn}",
        f"              RES(I) = RES(I) + F_W{nlay}(I,M)*{hid[-1]}(M)",
        "          END DO",
        "          DO J = 1, 6",
        "              ACC = 0.0D0",
        f"              DO M = 1, {nn}",
        f"                  ACC = ACC + F_W{nlay}(I,M)*{jac[-1]}(M,J)",
        "              END DO",
        "              DJ(I,J) = ACC",
        "          END DO",
        "      END DO",
        "      RETURN",
        "      END",
    ]
    return "\n".join(s)


SELU_VEC = """\
C======================================================================
      SUBROUTINE SELU_VEC(X, N)
      IMPLICIT NONE
      INTEGER N, I
      REAL*8 X(N), ALPHA, XLAMB
      PARAMETER (ALPHA = 1.6732632423543772D0)
      PARAMETER (XLAMB = 1.0507009873554805D0)
      DO I = 1, N
          IF (X(I) .GT. 0.0D0) THEN
              X(I) = XLAMB * X(I)
          ELSE
              X(I) = XLAMB * ALPHA * (DEXP(X(I)) - 1.0D0)
          END IF
      END DO
      RETURN
      END"""

SELU_JAC = """\
C======================================================================
C     SELU in place, scaling the rows of JX by its derivative. For
C     X <= 0 the derivative is SELU(X) + LAMBDA*ALPHA.
      SUBROUTINE SELU_JAC(X, JX, N)
      IMPLICIT NONE
      INTEGER N, I, J
      REAL*8 X(N), JX(N,6), ALPHA, XLAMB, XLA, ZZ, DS
      PARAMETER (ALPHA = 1.6732632423543772D0)
      PARAMETER (XLAMB = 1.0507009873554805D0)
      PARAMETER (XLA   = 1.7580993408473766D0)
      DO I = 1, N
          ZZ = X(I)
          IF (ZZ .GT. 0.0D0) THEN
              X(I) = XLAMB*ZZ
              DS   = XLAMB
          ELSE
              X(I) = XLAMB*ALPHA*(DEXP(ZZ) - 1.0D0)
              DS   = X(I) + XLA
          END IF
          DO J = 1, 6
              JX(I,J) = JX(I,J)*DS
          END DO
      END DO
      RETURN
      END"""


def umat_source(a, norms, tangent, h, tscale, dt_ref, build_id, w_sha, tag):
    k, ni = a["k"], a["ni"]
    eps_norm, e_norm = norms["eps_norm"], norms["E_norm"]
    jfac = e_norm / eps_norm
    nstatv = k + 36
    forward = tangent == "forward"
    tangent_doc = (
        "forward mode (exact)" if forward else f"central differences, h = {h:g}"
    )

    if forward:
        consts = ""
        locals_ = "      REAL*8 DJ(6,6)"
        stress_tangent = """\
      CALL EVAL_FJ(XVEC, SIG_N, DJ)
      DO I = 1, 6
          STRESS(I) = SIG_N(I) * E_NORM
      END DO
      DO J = 1, 6
          DO I = 1, 6
              DDSDDE(I,J) = DJ(I,J) * JFAC
          END DO
      END DO"""
        subs = _eval_fj_sub(a) + "\n" + SELU_JAC
    else:
        consts = (
            "\n      REAL*8 HPN, DFAC"
            f"\n      PARAMETER (HPN      = {_d(h)})"
            f"\n      PARAMETER (DFAC     = {_d(e_norm / (2.0 * h * eps_norm))})"
        )
        locals_ = f"      REAL*8 XP({ni}), XM({ni}), SP(6), SM(6)"
        stress_tangent = f"""\
      CALL EVAL_F(XVEC, SIG_N)
      DO I = 1, 6
          STRESS(I) = SIG_N(I) * E_NORM
      END DO
      DO J = 1, 6
          DO I = 1, {ni}
              XP(I) = XVEC(I)
              XM(I) = XVEC(I)
          END DO
          XP(J) = XP(J) + HPN
          XM(J) = XM(J) - HPN
          CALL EVAL_F(XP, SP)
          CALL EVAL_F(XM, SM)
          DO I = 1, 6
              DDSDDE(I,J) = (SP(I) - SM(I)) * DFAC
          END DO
      END DO"""
        subs = _eval_sub("EVAL_F", "F", 6, a)

    n_tot = a["nlay"] + 1
    read_f = _statement("      READ(IU) ", _weight_names("F", n_tot))
    read_g = _statement("      READ(IU) ", _weight_names("G", n_tot))

    return f"""\
C======================================================================
C  RNO_UMAT.F  Recurrent neural operator surrogate for Abaqus/Standard.
C  Generated by export_umat.py from {tag}.
C  Build {build_id}, weights sha1 {w_sha}.
C  Tangent: {tangent_doc}.
C
C  STATEV(1:{k}) holds the state xi_n, which Abaqus resets to its value
C  at the start of the increment on every call. Each call computes
C      xi     = xi_n + g(STRAN/EPS_NORM, xi_n) * DTIME*TSCALE
C      STRESS = E_NORM * f((STRAN+DSTRAN)/EPS_NORM, xi)
C      DDSDDE = JFAC * df/deps at fixed xi
C  f and g take [total strain/EPS_NORM (6); xi ({k})]. Strain components
C  4-6 are engineering shears, as Abaqus passes them.
C
C  STATEV: 1..{k} xi; {k + 1}..{nstatv} DDSDDE, row by row.
C
C  Input deck:
C      *DEPVAR
C      {nstatv}
C      *USER MATERIAL, CONSTANTS=1
C      0.0
C      *STEP, UNSYMM=YES        (DDSDDE is not symmetric)
C  Training paths span a pseudo-time of 1, so TSCALE = 1/(step time),
C  here {tscale:g}. Keep the time increment at or below the training
C  increment, DT_REF = {dt_ref:.8f} for a step time of 1.
C
C  The weights are read from {WEIGHTS_FILE} in the directory given by
C  the environment variable RNO_WEIGHTS_DIR, or the working directory.
C======================================================================
      SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),DFGRD1(3,3)
C
      REAL*8 E_NORM, EPS_NORM, JFAC, TSCALE
      PARAMETER (E_NORM   = {_d(e_norm)})
      PARAMETER (EPS_NORM = {_d(eps_norm)})
      PARAMETER (JFAC     = {_d(jfac)})
      PARAMETER (TSCALE   = {_d(tscale)}){consts}
C
      REAL*8 XSTART({ni}), XVEC({ni}), SIG_N(6), DH({k}), XIN({k}), DTN
{locals_}
      INTEGER I, J
      LOGICAL WLOADED
      SAVE WLOADED
      DATA WLOADED /.FALSE./
C
{_common("F", 6, a)}
{_common("G", k, a)}
C
      IF (NTENS .NE. 6) THEN
          WRITE(7,*) 'RNO_UMAT ERROR: NTENS =', NTENS, '; 3D only'
          CALL XIT
      END IF
      IF (NSTATV .LT. {nstatv}) THEN
          WRITE(7,*) 'RNO_UMAT ERROR: NSTATV =', NSTATV,
     &               '; *DEPVAR must be at least {nstatv}'
          CALL XIT
      END IF
      IF (.NOT. WLOADED) THEN
          CALL LOAD_RNO_WEIGHTS()
          WLOADED = .TRUE.
          WRITE(7,*) 'RNO_UMAT: build {build_id}, tangent {tangent}'
          WRITE(7,*) '  EPS_NORM =', EPS_NORM, ' E_NORM =', E_NORM
          WRITE(7,*) '  TSCALE   =', TSCALE
      END IF
C
C     Advance the state with the strain at the start of the increment.
      DO I = 1, 6
          XSTART(I) = STRAN(I) / EPS_NORM
      END DO
      DO I = 1, {k}
          XSTART(6+I) = STATEV(I)
      END DO
      DTN = DTIME * TSCALE
      CALL EVAL_G(XSTART, DH)
      DO I = 1, {k}
          XIN(I) = STATEV(I) + DH(I)*DTN
      END DO
C
C     Stress and tangent at the strain at the end of the increment.
      DO I = 1, 6
          XVEC(I) = (STRAN(I) + DSTRAN(I)) / EPS_NORM
      END DO
      DO I = 1, {k}
          XVEC(6+I) = XIN(I)
      END DO
{stress_tangent}
C
      DO I = 1, {k}
          STATEV(I) = XIN(I)
      END DO
      DO I = 1, 6
          DO J = 1, 6
              STATEV({k}+(I-1)*6+J) = DDSDDE(I,J)
          END DO
      END DO
      RETURN
      END
C
C======================================================================
C     Weights: f_net then g_net, each layer W (column-major) then b.
      SUBROUTINE LOAD_RNO_WEIGHTS()
      IMPLICIT NONE
      INTEGER IU, IOS
      CHARACTER*512 FNAME
      CHARACTER*256 WDIR
      LOGICAL FEXIST
{_common("F", 6, a)}
{_common("G", k, a)}
      IU = 77
      CALL GETENV('RNO_WEIGHTS_DIR', WDIR)
      IF (LEN_TRIM(WDIR) .GT. 0) THEN
          FNAME = TRIM(WDIR) // '/{WEIGHTS_FILE}'
      ELSE
          FNAME = '{WEIGHTS_FILE}'
      END IF
      INQUIRE(FILE=FNAME, EXIST=FEXIST)
      IF (.NOT. FEXIST) THEN
          WRITE(7,*) 'RNO_UMAT ERROR: cannot find ', TRIM(FNAME)
          CALL XIT
      END IF
      OPEN(UNIT=IU, FILE=FNAME, STATUS='OLD',
     &     FORM='UNFORMATTED', ACCESS='STREAM', IOSTAT=IOS)
      IF (IOS .NE. 0) THEN
          WRITE(7,*) 'RNO_UMAT ERROR: cannot open ', TRIM(FNAME)
          CALL XIT
      END IF
{read_f}
{read_g}
      CLOSE(IU)
      RETURN
      END
C
{_eval_sub("EVAL_G", "G", k, a)}
C
{subs}
C
{SELU_VEC}
"""


def main():
    ap = argparse.ArgumentParser(description="Write an Abaqus UMAT for a trained RNO.")
    ap.add_argument("--run", type=Path, required=True, help="training output directory")
    ap.add_argument("--out", type=Path, default=Path("umat_export"))
    ap.add_argument("--tangent", choices=["forward", "fd"], default="forward")
    ap.add_argument("--h", type=float, default=1e-6, help="central-difference step")
    ap.add_argument("--tscale", type=float, default=1.0, help="1 / (step time)")
    a = ap.parse_args()

    model, run = load_run(a.run)
    norms = run["norms"]
    f_layers, g_layers = net_layers(model, "f_net"), net_layers(model, "g_net")
    k = model.k
    arch = {
        "k": k,
        "ni": 6 + k,
        "nn": f_layers[0][0].shape[0],
        "nlay": len(f_layers) - 1,
    }

    a.out.mkdir(parents=True, exist_ok=True)
    bin_path = a.out / WEIGHTS_FILE
    write_weights(bin_path, f_layers, g_layers)
    read_back = read_weights(bin_path, [W.shape for W, _ in f_layers + g_layers])
    f_read = read_back[: len(f_layers)]
    err = check_export(model, f_read, k)
    print(f"{bin_path}: f_net and its Jacobian match the model to {err:.1e}")

    w_sha = hashlib.sha1(bin_path.read_bytes()).hexdigest()[:12]
    settings = json.dumps(
        {"tangent": a.tangent, "h": a.h, "tscale": a.tscale}, sort_keys=True
    )
    build_id = hashlib.sha1((settings + w_sha).encode()).hexdigest()[:12]
    src = umat_source(
        arch,
        norms,
        a.tangent,
        a.h,
        a.tscale,
        model.dt_ref,
        build_id,
        w_sha,
        a.run.resolve().name,
    )
    # Fixed form ignores everything past column 72 without warning.
    long = [ln for ln in src.splitlines() if len(ln) > 72 and not ln.startswith("C")]
    if long:
        raise RuntimeError(
            f"{len(long)} Fortran lines exceed 72 columns, e.g. {long[0]!r}"
        )
    umat_path = a.out / "rno_umat.f"
    umat_path.write_text(src, encoding="ascii")
    print(f"{umat_path}: build {build_id}, tangent {a.tangent}, *DEPVAR {k + 36}")


if __name__ == "__main__":
    main()
