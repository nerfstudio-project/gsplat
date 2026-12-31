"""Fresh Wolfy training using the public API, Adam and stock DefaultStrategy.

No pre-trained PLY is read. init.ply is only a point-cloud initialization.
Only the 72 non-placeholder train images are targets; no held-out claim.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData
import torch
from gsplat import rasterization, DefaultStrategy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1800)
    parser.add_argument('--size', type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    assert torch.xpu.is_available()
    device = 'xpu'
    config = json.loads((args.dataset / 'transforms_train.json').read_text())
    assert len(config['frames']) == 72
    targets, views = [], []
    for frame in config['frames']:
        image = Image.open(args.dataset / frame['file_path']).convert('RGB').resize((args.size, args.size), Image.Resampling.LANCZOS)
        targets.append(torch.from_numpy(np.asarray(image).copy()).float() / 255)
        c2w = torch.tensor(frame['transform_matrix'], dtype=torch.float32)
        c2w[:3, 1:3] *= -1  # OpenGL to OpenCV (positive Z forward).
        views.append(torch.linalg.inv(c2w))
    targets = torch.stack(targets).to(device)
    views = torch.stack(views).to(device)
    K = torch.tensor([[config['fl_x'] * args.size / config['w'], 0, config['cx'] * args.size / config['w']],
                      [0, config['fl_y'] * args.size / config['h'], config['cy'] * args.size / config['h']],
                      [0, 0, 1]], device=device)
    vertices = PlyData.read(args.dataset / 'init.ply')['vertex'].data
    positions = torch.from_numpy(np.stack([vertices[k] for k in ('x', 'y', 'z')], -1).copy()).float().to(device)
    colors = torch.from_numpy(np.stack([vertices[k] for k in ('red', 'green', 'blue')], -1).copy()).float().to(device) / 255
    N = len(positions)
    # Small random subset only if initialization exceeds 12000 points. This is
    # deterministic fresh training, not a render of a Brush-trained splat.
    if N > 12000:
        selection = torch.randperm(N, device=device)[:12000]
        positions, colors = positions[selection], colors[selection]
        N = len(positions)
    scene_scale = float((positions.max(0).values - positions.min(0).values).norm().item())
    sh = torch.zeros(N, 16, 3, device=device)
    sh[:, 0] = (colors - .5) / .28209479177387814
    quats = torch.zeros(N, 4, device=device); quats[:, 0] = 1
    params = torch.nn.ParameterDict(dict(means=torch.nn.Parameter(positions),
        quats=torch.nn.Parameter(quats), scales=torch.nn.Parameter(torch.full((N, 3), np.log(.03), device=device)),
        opacities=torch.nn.Parameter(torch.full((N,), -2.197224577, device=device)),
        sh=torch.nn.Parameter(sh)))
    rates = dict(means=.00016 * scene_scale, quats=.001, scales=.005, opacities=.05, sh=.0025)
    optimizers = {key: torch.optim.Adam([param], lr=rates[key], eps=1e-15) for key, param in params.items()}
    strategy = DefaultStrategy(verbose=True)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    losses, durations, counts = [], [], [N]
    torch.xpu.reset_peak_memory_stats()
    start = time.perf_counter()
    def render(index, degree):
        return rasterization(params['means'], params['quats'], params['scales'].exp(),
            params['opacities'].sigmoid(), params['sh'], views[index:index + 1], K[None],
            args.size, args.size, sh_degree=degree, packed=True)
    with torch.no_grad():
        before, _, _ = render(0, 0)
        Image.fromarray((before[0].clamp(0, 1).cpu().numpy() * 255).astype('uint8')).save(args.output / 'before.png')
    for step in range(1, args.steps + 1):
        torch.xpu.synchronize(); tick = time.perf_counter()
        index = (step - 1) % 72
        degree = min(3, step // 500)
        image, alpha, info = render(index, degree)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = (image[0] - targets[index]).abs().mean()
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        torch.xpu.synchronize()
        durations.append(time.perf_counter() - tick)
        losses.append(float(loss.detach().item()))
        if step % 100 == 0 or step == 1:
            n = len(params['means']); counts.append(n)
            record = dict(step=step, loss=losses[-1], gaussians=n, step_seconds=durations[-1],
                          peak_allocated_bytes=torch.xpu.max_memory_allocated())
            print('TRAIN', json.dumps(record), flush=True)
            with (args.output / 'training.jsonl').open('a') as file: file.write(json.dumps(record) + '\n')
        assert torch.isfinite(loss)
    with torch.no_grad():
        mse = []
        for index in range(72):
            image, _, _ = render(index, 3)
            mse.append(float((image[0] - targets[index]).square().mean().item()))
            if index in (0, 24, 48):
                Image.fromarray((image[0].clamp(0, 1).cpu().numpy() * 255).astype('uint8')).save(args.output / f'after-{index:03d}.png')
        summary = dict(device=torch.xpu.get_device_name(), torch=torch.__version__, steps=args.steps,
            target_views=72, heldout=False, fresh_initialization=str(args.dataset / 'init.ply'),
            initial_gaussians=N, final_gaussians=len(params['means']), counts=counts,
            first_cycle_l1=float(np.mean(losses[:72])), last_cycle_l1=float(np.mean(losses[-72:])),
            train_psnr=float(-10 * np.log10(np.mean(mse))), wall_seconds=time.perf_counter()-start,
            median_step_seconds=float(np.median(durations[10:])), peak_allocated_bytes=torch.xpu.max_memory_allocated(),
            peak_reserved_bytes=torch.xpu.max_memory_reserved())
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        torch.save({key: param.detach().cpu() for key, param in params.items()}, args.output / 'fresh-splats.pt')
        print('TRAIN_SUMMARY', json.dumps(summary), flush=True)
    assert summary['last_cycle_l1'] < summary['first_cycle_l1'], 'training did not improve'
    assert any(count != N for count in counts), 'default densification did not change the population'


if __name__ == '__main__':
    main()
