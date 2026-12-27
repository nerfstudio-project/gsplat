# TailorGS

[TailorGS](https://arxiv.org/abs/2609.31248) estimates a Gaussian budget from
camera coverage. During growth, it samples parents using the variance of
each Gaussian's opacity gradients across pixels. At 80% of training, it
scores each Gaussian by how much the rendered views would change without it,
prunes low-scoring Gaussians and refines the rest.

## Train a scene

Build the CUDA extension from this checkout. Use a static COLMAP scene with
fixed pinhole cameras and one full image per step. Run from `examples/` with
one visible CUDA GPU and set `SCENE` to the directory containing `images/`
and `sparse/0/`.

```bash
python simple_trainer.py default --tailor --data-dir "$SCENE" --data-factor 1 \
    --result-dir results/tailor
```

Tailor schedules growth and opacity decay from `--max-steps` and the number
of training views. Checkpoints go in `results/tailor/ckpts/`. Add `--save-ply`
for a PLY export.

To limit growth, add `--tailor-cap 1000000` when starting either trainer.
Tailor uses the smaller of this value and its estimate. Growth starts from
all SfM points and can briefly exceed the cap before pruning. To compare
models at similar sizes, set MCMC's `--strategy.cap-max` to Tailor's
`retained` count and check both final counts.

## Reuse a teacher

To try several model sizes, train with `--save-teacher` instead.

```bash
python tailored_trainer.py --data-dir "$SCENE" --data-factor 1 \
    --result-dir results/base --save-teacher
```

`teacher.pt` stores the model before pruning, its scores and the optimizer
state, so it can be much larger than a regular checkpoint.

Use the same scene and a new result directory. `--resume` reuses the scores
and runs only pruning and final refinement.

```bash
python tailored_trainer.py --data-dir "$SCENE" --result-dir results/small \
    --resume results/base/ckpts/teacher.pt --lambda-scale 4
```

A higher `--lambda-scale` (default `1`) raises the score cutoff and usually
keeps fewer Gaussians.
