# Selected experiment artifacts

This directory contains the four experiments retained for the course project.
Every policy was initialized from scratch and trained continuously for 100
epochs with `seed=42`, `num_envs=4096`, `learning_rate=2e-4`, and
`actionsMovingAverage=0.4`.

| Hand | Method | Success | et (cm) | er (degree) | ej (cm) | eft (cm) |
|---|---|---:|---:|---:|---:|---:|
| Inspire | Baseline | 495/512 (96.6797%) | 0.222 | 8.495 | 1.665 | 1.338 |
| Inspire | Stage B I3 | 507/512 (99.0234%) | 0.222 | 8.856 | 1.711 | 1.493 |
| Sharpa | V2 baseline | 457/512 (89.2578%) | 0.339 | 10.247 | 2.156 | 1.400 |
| Sharpa | Stage B B2 | 506/512 (98.8281%) | 0.286 | 8.009 | 2.135 | 1.438 |

Stage B weights:

| Experiment | contact | object hold | rotation hold | excess-force penalty |
|---|---:|---:|---:|---:|
| Inspire I3 | 2.0 | 2.0 | 0.5 | 0.5 |
| Sharpa B2 | 1.0 | 4.0 | 1.0 | 0.5 |

Each experiment directory includes the evaluated epoch-100 checkpoint, the
training and evaluation configurations, `eval.json`, and the available text
logs. Raw `rollouts.hdf5` files remain local because each file is approximately
1--1.8 GB.

The archived Sharpa V2 baseline configuration and logs contain
`referenceResidual: false` and an unused `residualScale` value because they are
verbatim records from the earlier training process. Residual control was
disabled for that run, and the current source tree contains no Stage A residual
implementation. These records are intentionally not rewritten so that the
checkpoint provenance remains auditable.

Checkpoint SHA256:

```text
cfdf5b0a785a2724dbabd5d95175f2dc647de87e94f33f163e95fa77ad4e5757  inspire/baseline/checkpoint_epoch100.pth
20f31ee3896e734902f822123b3a05bf4323f7ea23b2a416ca04a3a3d1d796c1  inspire/stage_b_i3/checkpoint_epoch100.pth
6a8c35f887e5aebc42da1286302712a5fd14342d51efaa010d7b6defbaafdd9d  sharpa/baseline_v2/checkpoint_epoch100.pth
59c47ad9f71875cfebe608c5080b7968cf273d6616c6adabf3d726147c2e21b4  sharpa/stage_b_b2/checkpoint_epoch100.pth
```
