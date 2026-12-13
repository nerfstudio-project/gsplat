# TailorGS

[TailorGS](https://arxiv.org/abs/2609.31248) uses camera coverage to guess the
number of Gaussians in a scene. It scores each Gaussian by how much the
rendered views would change without it. After pruning low-scoring Gaussians,
it spends the last 20% of training refining the rest.

## Train a scene

Use a static COLMAP scene with fixed pinhole cameras and one full image per
step. Run from `examples/` with one visible CUDA GPU and set `SCENE` to the
directory containing `images/` and `sparse/0/`.

```bash
python simple_trainer.py default --tailor --data-dir "$SCENE" --data-factor 1 \
    --result-dir results/tailor
```

Checkpoints go in `results/tailor/ckpts/`. Add `--save-ply` for a PLY export.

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
