"""Scoped perspective 3DGS XPU orchestration."""


import torch


@torch.no_grad()
def tile_intersections(means2d, radii, depths, width, height, tile):
    """Enumerate sparse tile hits using device tensor ops, never CPU scheduling.

    repeat_interleave/nonzero have dynamic output sizes and may synchronize the
    host for allocation. No per-Gaussian/per-tile Python loop or CPU copy is used.
    """
    C, N = depths.shape
    tw, th = (width + tile - 1) // tile, (height + tile - 1) // tile
    lo = torch.floor((means2d - radii) / tile).long()
    hi = torch.ceil((means2d + radii) / tile).long()
    limit = torch.tensor([tw, th], device=means2d.device)
    lo = lo.clamp_min(0).minimum(limit)
    hi = hi.clamp_min(0).minimum(limit)
    span = hi - lo
    counts = span.prod(-1) * (radii > 0).all(-1)
    flat_counts = counts.flatten()
    ends = flat_counts.cumsum(0)
    source = torch.repeat_interleave(torch.arange(C * N, device=depths.device), flat_counts)
    local = torch.arange(source.numel(), device=depths.device) - (ends - flat_counts)[source]
    sx = span[..., 0].flatten()[source].clamp_min(1)
    tx = lo[..., 0].flatten()[source] + local % sx
    ty = lo[..., 1].flatten()[source] + local // sx
    tile_ids = source // N * (tw * th) + ty * tw + tx
    # Stable two-pass sorting: depth primary within tile, then tile primary.
    order = depths.flatten()[source].argsort(stable=True)
    order = order[tile_ids[order].argsort(stable=True)]
    ids = source[order].contiguous()
    hits = torch.bincount(tile_ids, minlength=C * tw * th)
    offsets = torch.cat([hits.new_zeros(1), hits.cumsum(0)]).contiguous()
    return offsets, ids


def rasterization(**options):
    supported = {'camera_model': 'pinhole', 'render_mode': 'RGB',
                 'rasterize_mode': 'classic', 'global_z_order': True,
                 'rolling_shutter': 4}
    for name, value in supported.items():
        if options[name] != value:
            raise NotImplementedError(f'XPU does not support {name}={options[name]!r}')
    for name in ('with_ut', 'with_eval3d', 'absgrad', 'sparse_grad', 'distributed',
                 'segmented', 'return_normals'):
        if options[name]:
            raise NotImplementedError(f'XPU does not support {name}')
    for name in ('covars', 'rays', 'radial_coeffs', 'tangential_coeffs',
                 'thin_prism_coeffs', 'ftheta_coeffs', 'lidar_coeffs',
                 'external_distortion_coeffs', 'viewmats_rs', 'ut_params',
                 'extra_signals', 'extra_signals_sh_degree', 'renderer_config'):
        if options[name] is not None:
            raise NotImplementedError(f'XPU does not support {name}')
    if options['tile_size'] not in (None, 16):
        raise NotImplementedError('XPU supports tile_size=16 only')
    return _render(options)


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, opacities, colors, backgrounds, offsets, ids, width, height):
        from ._backend import get_backend
        outputs = get_backend().forward(means2d, conics, opacities, colors,
                                        backgrounds, offsets, ids, width, height)
        image, alpha, trans, last = outputs
        ctx.save_for_backward(means2d, conics, opacities, colors, backgrounds,
                              offsets, ids, trans, last)
        ctx.width, ctx.height = width, height
        ctx.set_materialize_grads(False)
        return image, alpha

    @staticmethod
    def backward(ctx, grad_image, grad_alpha):
        from ._backend import get_backend
        means2d, conics, opacities, colors, backgrounds, offsets, ids, trans, last = ctx.saved_tensors
        C = backgrounds.shape[0]
        if grad_image is None:
            grad_image = means2d.new_zeros((C, ctx.height, ctx.width, 3))
        if grad_alpha is None:
            grad_alpha = means2d.new_zeros((C, ctx.height, ctx.width, 1))
        gradients = get_backend().backward(
            means2d, conics, opacities, colors, backgrounds, offsets, ids,
            trans, last, grad_image.contiguous(), grad_alpha.contiguous(),
            ctx.width, ctx.height)
        grad_bg = (grad_image * trans[..., None]).sum((1, 2))
        return (*gradients, grad_bg, None, None, None, None)


def _render(options):
    # Projection, SH evaluation and sparse scheduling are ordinary device tensor
    # operations. Only compositing needs a custom kernel: it must not allocate
    # an N*H*W tape or run a per-Gaussian Python loop during training.
    from ..cuda._math import _quat_scale_to_covar_preci
    from ..cuda._torch_impl import _fully_fused_projection, _spherical_harmonics

    means, quats, scales, opacities, colors, viewmats, Ks = (
        options[k] for k in ('means', 'quats', 'scales', 'opacities', 'colors', 'viewmats', 'Ks'))
    N, C = means.shape[0], viewmats.shape[0]
    if means.ndim != 2 or viewmats.ndim != 3:
        raise NotImplementedError('XPU supports unbatched Gaussians and a batch of cameras only')
    for tensor in (means, quats, scales, opacities, colors, viewmats, Ks, options['backgrounds']):
        if tensor is not None and tensor.dtype != torch.float32:
            raise ValueError('XPU rasterization supports float32 tensors only')
    shapes = ((means, (N, 3)), (quats, (N, 4)), (scales, (N, 3)),
              (opacities, (N,)), (viewmats, (C, 4, 4)), (Ks, (C, 3, 3)))
    if any(tuple(t.shape) != s for t, s in shapes):
        raise ValueError('invalid XPU rasterization tensor shapes')
    if C < 1 or options['width'] < 1 or options['height'] < 1:
        raise ValueError('XPU requires positive camera count and image dimensions')
    if colors is None:
        raise ValueError('XPU RGB rasterization requires colors')
    degree = options['sh_degree']
    if degree is None:
        if colors.shape not in ((N, 3), (C, N, 3)):
            raise ValueError('XPU requires RGB colors shaped [N,3] or [C,N,3]')
    elif degree not in range(4) or colors.ndim != 3 or colors.shape[0] != N or colors.shape[-1] != 3 or colors.shape[1] < (degree + 1) ** 2:
        raise NotImplementedError('XPU supports SH degrees 0 through 3 with [N,K,3] coefficients')
    width, height = options['width'], options['height']
    covars, _ = _quat_scale_to_covar_preci(quats, scales, compute_covar=True,
                                          compute_preci=False, triu=False)
    radii, means2d, depths, conics, _ = _fully_fused_projection(
        means, covars, viewmats, Ks, width, height, eps2d=options['eps2d'],
        near_plane=options['near_plane'], far_plane=options['far_plane'])
    radii = torch.where((radii.max(-1).values > options['radius_clip'])[..., None], radii, 0)
    offsets, ids = tile_intersections(means2d.detach(), radii, depths.detach(), width, height, 16)
    if degree is not None:
        # Camera position = -R^T t, matching the CUDA SH convention.
        camera_positions = -(viewmats[:, :3, :3].transpose(-1, -2) @ viewmats[:, :3, 3:4]).squeeze(-1)
        features = (_spherical_harmonics(degree, means[None] - camera_positions[:, None], colors) + .5).clamp_min(0)
    else:
        features = colors.expand(C, N, 3)
    projected_opacities = opacities.expand(C, N)
    camera_ids = gaussian_ids = None
    if options['packed']:
        camera_ids, gaussian_ids = torch.where((radii > 0).all(-1))
        # Keep the actual rasterizer input in metadata: DefaultStrategy retains
        # this tensor's gradient, not a disconnected post-render packed copy.
        lookup = torch.empty(C * N, device=means.device, dtype=torch.long)
        lookup[camera_ids * N + gaussian_ids] = torch.arange(camera_ids.numel(), device=means.device)
        ids = lookup[ids]
        means2d = means2d[camera_ids, gaussian_ids]
        conics = conics[camera_ids, gaussian_ids]
        depths = depths[camera_ids, gaussian_ids]
        radii = radii[camera_ids, gaussian_ids]
        features = features[camera_ids, gaussian_ids]
        projected_opacities = projected_opacities[camera_ids, gaussian_ids]
    backgrounds = options['backgrounds']
    if backgrounds is None:
        backgrounds = means.new_zeros((C, 3))
    elif backgrounds.shape != (C, 3):
        raise ValueError('XPU backgrounds must have shape [C,3]')
    # Metadata tensors and the custom Function inputs must be identical objects
    # (especially means2d, whose retained gradient drives densification).
    means2d, conics, projected_opacities, features = (
        t.contiguous() for t in (means2d, conics, projected_opacities, features))
    image, alpha = _Rasterize.apply(means2d, conics, projected_opacities, features,
                                    backgrounds.contiguous(), offsets, ids, width, height)
    meta = dict(batch_ids=None, camera_ids=camera_ids, gaussian_ids=gaussian_ids,
                means2d=means2d, conics=conics, radii=radii, depths=depths,
                opacities=projected_opacities, flatten_ids=ids,
                isect_offsets=offsets[:-1].reshape(C, (height + 15) // 16, (width + 15) // 16),
                width=width, height=height, tile_size=16, n_batches=1, n_cameras=C,
                tile_width=(width + 15) // 16, tile_height=(height + 15) // 16)
    return image, alpha, meta
