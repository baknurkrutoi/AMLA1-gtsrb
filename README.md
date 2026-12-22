# AMLA1 — programming part (GTSRB)

NumPy-only neural network library, convolutions, and PyTorch experiments on the
German Traffic Sign Recognition Benchmark (GTSRB).

## Layout

- `amla/config.py` — variant parameters (a, b, c, d, s, H) derived from the student ID
- `amla/data.py` — GTSRB loading, resizing, track-based split
- `amla/layers.py`, `amla/losses.py`, `amla/optim.py` — NumPy library (B1)
- `amla/conv.py` — Conv2d (im2col) and MaxPool2d (B2)
- `amla/geometry.py` — ReLU region counting for make_moons (B4)
- `tests/` — gradient checks and cross-checks
- `experiments/experiment_log.csv` — every training run (written by code)

## Variant

The variant is taken from the last four digits of the student ID. Set it with
the environment variable `AMLA_STUDENT_ID` (e.g. `4719`). The default in
`amla/config.py` is a placeholder and must be replaced before final results.
