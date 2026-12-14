# rno-umat

Code for deploying a recurrent neural operator (RNO) as an Abaqus/Standard UMAT
with an exact and admissible material Jacobian: trajectory generation, training
and Fortran export.

The RNO is trained on a three-dimensional Lemaitre-Chaboche (LC) model of 316H
stainless steel at 550 °C. Training adds a penalty on the smallest eigenvalue of
the symmetric part of the network's material Jacobian. This cuts the share of
test increments with an indefinite Jacobian from about one in eight to about one
in a thousand, without repairing or symmetrising the Jacobian. The state update
is explicit, so the Jacobian is the exact derivative of the stress the
subroutine returns.

## Contents

| Path | Contents |
|---|---|
| `lc_3d.py` | LC model with its consistent tangent; generates the training data and is the reference |
| `traj_gen_physical.py` | Random-walk strain paths under four control modes (bulk, uniaxial, biaxial, surface shear), with stress-free components solved for |
| `train_rno.py` | Data generation, training with the definiteness penalty, evaluation |
| `export_umat.py` | Writes `rno_weights.bin` and `rno_umat.f` from a trained model |
| `notched_bar.py` | Writes the notched-bar input decks |
| `model/` | The deployed model (penalty weight 10, seed 5): `model_best.pt` and `RUN.json` |
| `umat/` | `rno_umat.f` and `rno_weights.bin` exported from `model/`, and `lc_umat.f`, the LC reference UMAT |
| `example/` | `notched_rno.inp` and `notched_lc.inp` |

## Requirements

Python 3.9 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

A GPU is used for training if PyTorch finds one. Running the subroutines needs
Abaqus/Standard with a Fortran compiler set up for user subroutines
(`abaqus verify -user_std` checks this).

## Running the notched bar

The bar is a double-edge-notched bar under 1.5 fully reversed cycles of axial
strain at 0.75% amplitude, meshed as a quarter with 1,472 C3D8R elements. The two
decks differ only in the material.

```
cd example
export RNO_WEIGHTS_DIR=$PWD/../umat        # Windows: set RNO_WEIGHTS_DIR=C:\...\rno-umat\umat
abaqus job=notched_rno user=../umat/rno_umat.f interactive
abaqus job=notched_lc user=../umat/lc_umat.f interactive
```

`rno_umat.f` reads `rno_weights.bin` from `RNO_WEIGHTS_DIR`, or from the job
directory if the variable is not set. Its first call writes the build ID and the
scales it uses to the `.msg` file.

`python notched_bar.py --step-time 4` writes the same analysis at a quarter of
the loading pace.

## Using rno_umat.f in another model

- 3D continuum elements only. Reduced-integration elements need
  `*HOURGLASS STIFFNESS`, since a UMAT gives Abaqus no elastic moduli.
- The material needs `*DEPVAR` 48 and `*USER MATERIAL, CONSTANTS=1` with the
  single value 0.0.
- The material Jacobian is not symmetric. Use `*STEP, UNSYMM=YES`, or Abaqus will
  use only its symmetric part.
- Small strain only (`NLGEOM=NO`).
- The internal state evolves with pseudo-time, the step time multiplied by
  TSCALE, which is compiled into the subroutine. The training paths span a
  pseudo-time of 1 in 99 increments, and the explicit state update is stable
  only up to about that increment. With the exported TSCALE = 1, use a step time
  of 1 and a maximum time increment of 1/99. For a step time T, export with
  `--tscale` set to 1/T and cap the increment at T/99.
- The learned law depends on loading pace, which the LC model does not: the
  stress relaxes while the strain is held, and the error grows when loading is
  faster than in the training paths.

State variables:

| `rno_umat.f` | | `lc_umat.f` | |
|---|---|---|---|
| 1-12 | internal state ξ | 1-6 | backstress χ1 |
| 13-48 | DDSDDE, row by row | 7-12 | backstress χ2 |
| | | 13 | isotropic hardening R |
| | | 14 | accumulated plastic strain p |
| | | 15-50 | DDSDDE, row by row |

The stored DDSDDE is for post-processing only and does not enter the
computation.

## Reproducing the model

```
python train_rno.py --generate --data-root runs/data --workers 8
python train_rno.py --check-reference --data-root runs/data
python train_rno.py --train --data-root runs/data --out runs/pd10_seed5 \
    --lambda-pd 10 --seed 5 --epochs 3500
python export_umat.py --run runs/pd10_seed5 --out runs/pd10_seed5/umat
python notched_bar.py --run runs/pd10_seed5 --out runs/pd10_seed5/example
```

The first command generates 6,000 trajectories (1,500 per control mode, split
1,200/150/150 into training, validation and test). Each is solved on a grid 32
times finer than the 100 points kept. The data are fixed by their seeds.
`--check-reference` confirms that the LC tangent satisfies the bound the penalty
enforces. Training the deployed model took about 11 hours on one NVIDIA L40S.
Training on a GPU is not bit-reproducible, so a retrained model will be close to
`model/model_best.pt` but not identical.

`--lambda-pd 0` trains on stress alone. `python train_rno.py --all --smoke` runs
a short end-to-end test, and `python train_rno.py --help` lists the other
options. `export_umat.py` reads the weights back from `rno_weights.bin` and
checks the stress and Jacobian against the PyTorch model before writing the
subroutine; `--tangent fd` writes a central-difference version for comparison.

## Citation

J. Abdolahi, D. Agius, S. Safari, P. Wilcox, D. Knowles, M. Mostafavi. Learning
constitutive laws for implicit finite-element analysis of history-dependent
elastoplasticity. Manuscript in preparation.

## Licence

See `LICENSE`.
