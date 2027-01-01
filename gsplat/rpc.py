# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rational Polynomial Camera math in metric East-North-Up.

The geographic projection follows EOGS++ (arXiv:2606.06690, equations 3-15).
The analytic pixel Jacobian in ENU metres is the projection used by the
wrapping compositor. World coordinates stay in metres: the rpcgs_min scene
scale of 0.01 is not applied.

Pixels are ``(column, row)``. Geodetic vectors are
``(longitude degrees, latitude degrees, ellipsoidal metres)``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, fields, replace
from os import PathLike
from pathlib import Path as FilePath
from typing import Mapping, Union

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257_223_563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_DEG = math.pi / 180.0

Path = Union[str, PathLike[str]]


def _as_f64(value: Tensor | float, like: Tensor) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float64, device=like.device)


@dataclass(frozen=True)
class RPCModel:
    """One RPC00B camera.

    Coefficient tensors end in 20. Offsets and scales are scalars or share a
    leading batch shape. Image outputs are ``(column, row)``.
    """

    samp_num: Float[Tensor, "*batch 20"]
    samp_den: Float[Tensor, "*batch 20"]
    line_num: Float[Tensor, "*batch 20"]
    line_den: Float[Tensor, "*batch 20"]
    lon_off: Float[Tensor, "*batch"]
    lat_off: Float[Tensor, "*batch"]
    alt_off: Float[Tensor, "*batch"]
    lon_scale: Float[Tensor, "*batch"]
    lat_scale: Float[Tensor, "*batch"]
    alt_scale: Float[Tensor, "*batch"]
    samp_off: Float[Tensor, "*batch"]
    line_off: Float[Tensor, "*batch"]
    samp_scale: Float[Tensor, "*batch"]
    line_scale: Float[Tensor, "*batch"]

    def __post_init__(self) -> None:
        coeffs = (self.samp_num, self.samp_den, self.line_num, self.line_den)
        if any(tensor.shape[-1] != 20 for tensor in coeffs):
            raise ValueError("Each RPC polynomial needs 20 coefficients")
        scales = (
            self.lon_scale,
            self.lat_scale,
            self.alt_scale,
            self.samp_scale,
            self.line_scale,
        )
        for scale in scales:
            if not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("RPC scales must be finite and positive")


def _coeff(mapping: Mapping[str, object], *keys: str) -> list[float]:
    for key in keys:
        if key in mapping:
            values = mapping[key]
            return [float(value) for value in values]  # type: ignore[union-attr]
    raise KeyError(f"RPC metadata is missing one of {keys}")


def _scalar(mapping: Mapping[str, object], *keys: str) -> float:
    for key in keys:
        if key in mapping:
            return float(mapping[key])  # type: ignore[arg-type]
    raise KeyError(f"RPC metadata is missing one of {keys}")


def rpc_from_mapping(
    mapping: Mapping[str, object], *, dtype: torch.dtype = torch.float64
) -> RPCModel:
    """Build an RPC from RPC00B names or an rpcm JSON object."""

    nested = (
        mapping["rpc"]
        if "rpc" in mapping and isinstance(mapping["rpc"], dict)
        else mapping
    )
    source = nested if isinstance(nested, Mapping) else mapping

    def series(
        num_keys: tuple[str, ...], den_keys: tuple[str, ...]
    ) -> tuple[Tensor, Tensor]:
        return (
            torch.tensor(_coeff(source, *num_keys), dtype=dtype),
            torch.tensor(_coeff(source, *den_keys), dtype=dtype),
        )

    samp_num, samp_den = series(
        ("sampNum", "col_num", "samp_num"), ("sampDen", "col_den", "samp_den")
    )
    line_num, line_den = series(
        ("lineNum", "row_num", "line_num"), ("lineDen", "row_den", "line_den")
    )
    return RPCModel(
        samp_num=samp_num,
        samp_den=samp_den,
        line_num=line_num,
        line_den=line_den,
        lon_off=torch.tensor(_scalar(source, "lonOff", "lon_off"), dtype=dtype),
        lat_off=torch.tensor(_scalar(source, "latOff", "lat_off"), dtype=dtype),
        alt_off=torch.tensor(
            _scalar(source, "hOff", "alt_off", "height_off"), dtype=dtype
        ),
        lon_scale=torch.tensor(_scalar(source, "lonScale", "lon_scale"), dtype=dtype),
        lat_scale=torch.tensor(_scalar(source, "latScale", "lat_scale"), dtype=dtype),
        alt_scale=torch.tensor(
            _scalar(source, "hScale", "alt_scale", "height_scale"), dtype=dtype
        ),
        samp_off=torch.tensor(
            _scalar(source, "sampOff", "col_off", "samp_off"), dtype=dtype
        ),
        line_off=torch.tensor(
            _scalar(source, "lineOff", "row_off", "line_off"), dtype=dtype
        ),
        samp_scale=torch.tensor(
            _scalar(source, "sampScale", "col_scale", "samp_scale"), dtype=dtype
        ),
        line_scale=torch.tensor(
            _scalar(source, "lineScale", "row_scale", "line_scale"), dtype=dtype
        ),
    )


def load_rpc(path: Path) -> RPCModel:
    """Load an RPC JSON object or an IKONOS ``*_RPC.TXT`` coefficient file.

    The text form is the coefficient block (``LINE_OFF``, ``LINE_NUM_COEFF_1``,
    and the matching sample fields). Image filenames are not interpreted.
    """

    text = FilePath(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError(f"RPC file {path} must contain a JSON object")
        return rpc_from_mapping(payload)
    return _load_ikonos_rpc(path, text)


def _load_ikonos_rpc(path: Path, text: str) -> RPCModel:
    """Parse one IKONOS-style text RPC into :class:`RPCModel`."""

    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"

    def scalar(*names: str) -> float:
        for name in names:
            matches = re.findall(rf"(?im)^\s*{re.escape(name)}\s*:\s*{number}", text)
            if len(matches) == 1:
                return float(matches[0])
            if len(matches) > 1:
                raise ValueError(
                    f"RPC file {path} has {len(matches)} values for {name}"
                )
        raise ValueError(f"RPC file {path} is missing one of {names}")

    def coefficients(*prefixes: str) -> list[float]:
        for prefix in prefixes:
            matches = re.findall(
                rf"(?im)^\s*{re.escape(prefix)}_(\d+)\s*:\s*{number}", text
            )
            indexed = {int(index): float(value) for index, value in matches}
            if set(indexed) == set(range(1, 21)) and len(matches) == 20:
                return [indexed[index] for index in range(1, 21)]
        raise ValueError(f"RPC file {path} is missing 20 coefficients for {prefixes}")

    return rpc_from_mapping(
        {
            "lonOff": scalar("LONG_OFF", "LON_OFF"),
            "latOff": scalar("LAT_OFF"),
            "hOff": scalar("HEIGHT_OFF", "ALT_OFF"),
            "lonScale": scalar("LONG_SCALE", "LON_SCALE"),
            "latScale": scalar("LAT_SCALE"),
            "hScale": scalar("HEIGHT_SCALE", "ALT_SCALE"),
            "sampOff": scalar("SAMP_OFF"),
            "lineOff": scalar("LINE_OFF"),
            "sampScale": scalar("SAMP_SCALE"),
            "lineScale": scalar("LINE_SCALE"),
            "sampNum": coefficients("SAMP_NUM_COEFF", "SAMP_NUM_COEF"),
            "sampDen": coefficients("SAMP_DEN_COEFF", "SAMP_DEN_COEF"),
            "lineNum": coefficients("LINE_NUM_COEFF", "LINE_NUM_COEF"),
            "lineDen": coefficients("LINE_DEN_COEFF", "LINE_DEN_COEF"),
        }
    )


def enu_rotation(origin: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 3 3"]:
    """Rotation whose columns are east, north, and up in ECEF."""

    lon = origin[..., 0] * _DEG
    lat = origin[..., 1] * _DEG
    sl, cl, sp, cp = lon.sin(), lon.cos(), lat.sin(), lat.cos()
    zero = torch.zeros_like(lon)
    # Assemble [N, 9] so DGX partitions over Gaussians before viewing as matrices.
    rotation = torch.stack(
        (-sl, -sp * cl, cp * cl, cl, -sp * sl, cp * sl, zero, cp, sp), dim=-1
    )
    return rotation.reshape(*origin.shape[:-1], 3, 3)


def geodetic_to_ecef(geodetic: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 3"]:
    """Convert longitude, latitude, and ellipsoidal height to ECEF metres."""

    lon = geodetic[..., 0] * _DEG
    lat = geodetic[..., 1] * _DEG
    height = geodetic[..., 2]
    radius = _WGS84_A / torch.sqrt(1.0 - _WGS84_E2 * lat.sin().square())
    return torch.stack(
        (
            (radius + height) * lat.cos() * lon.cos(),
            (radius + height) * lat.cos() * lon.sin(),
            (radius * (1.0 - _WGS84_E2) + height) * lat.sin(),
        ),
        dim=-1,
    )


def _inverse_geodetic_jacobian(
    geodetic: Float[Tensor, "*batch 3"]
) -> Float[Tensor, "*batch 3 3"]:
    """Derivative of ``(lon degrees, lat degrees, height)`` with respect to ECEF."""

    lat = geodetic[..., 1] * _DEG
    height = geodetic[..., 2]
    width = 1.0 - _WGS84_E2 * lat.sin().square()
    prime = _WGS84_A / width.sqrt()
    meridional = _WGS84_A * (1.0 - _WGS84_E2) / width.pow(1.5)
    factors = torch.stack(
        (
            1.0 / ((prime + height) * lat.cos() * _DEG),
            1.0 / ((meridional + height) * _DEG),
            torch.ones_like(height),
        ),
        dim=-1,
    )
    return factors[..., :, None] * enu_rotation(geodetic).transpose(-1, -2)


class _ECEFToGeodetic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xyz: Tensor) -> Tensor:  # type: ignore[override]
        x, y, z = xyz.unbind(-1)
        planar = torch.hypot(x, y)
        if (planar < 1).any():
            raise ValueError("Longitude is singular at the poles")
        lon = torch.atan2(y, x)
        lat = torch.atan2(z, planar * (1.0 - _WGS84_E2))
        for _ in range(8):
            radius = _WGS84_A / torch.sqrt(1.0 - _WGS84_E2 * lat.sin().square())
            lat = torch.atan2(z + _WGS84_E2 * radius * lat.sin(), planar)
        radius = _WGS84_A / torch.sqrt(1.0 - _WGS84_E2 * lat.sin().square())
        height = (
            planar * lat.cos()
            + z * lat.sin()
            - radius * (1.0 - _WGS84_E2 * lat.sin().square())
        )
        result = torch.stack((lon / _DEG, lat / _DEG, height), dim=-1)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, gradient: Tensor) -> Tensor:  # type: ignore[override]
        (geodetic,) = ctx.saved_tensors
        jacobian = _inverse_geodetic_jacobian(geodetic)
        return (gradient[..., None, :] @ jacobian).squeeze(-2)


def ecef_to_geodetic(ecef: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 3"]:
    """Convert ECEF metres to longitude, latitude, and ellipsoidal height."""

    return _ECEFToGeodetic.apply(ecef.double())


def geodetic_to_enu(
    geodetic: Float[Tensor, "*batch 3"], origin: Float[Tensor, "3"]
) -> Float[Tensor, "*batch 3"]:
    """Express geodetic points as metres east, north, and up of ``origin``."""

    origin = origin.to(device=geodetic.device, dtype=torch.float64)
    origin_ecef = geodetic_to_ecef(origin)
    rotation = enu_rotation(origin)
    return (geodetic_to_ecef(geodetic.double()) - origin_ecef) @ rotation


def enu_to_geodetic(
    enu: Float[Tensor, "*batch 3"], origin: Float[Tensor, "3"]
) -> Float[Tensor, "*batch 3"]:
    """Convert metric ENU coordinates back to geodetic coordinates."""

    origin = origin.to(device=enu.device, dtype=torch.float64)
    origin_ecef = geodetic_to_ecef(origin)
    rotation = enu_rotation(origin)
    return ecef_to_geodetic(enu.double() @ rotation.T + origin_ecef)


def _monomials(normalized: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 20"]:
    x, y, z = normalized.unbind(-1)
    one = torch.ones_like(x)
    x2, y2, z2 = x * x, y * y, z * z
    return torch.stack(
        (
            one,
            x,
            y,
            z,
            x * y,
            x * z,
            y * z,
            x2,
            y2,
            z2,
            x * y * z,
            x2 * x,
            x * y2,
            x * z2,
            x2 * y,
            y2 * y,
            y * z2,
            x2 * z,
            y2 * z,
            z2 * z,
        ),
        dim=-1,
    )


def _monomial_derivatives(
    normalized: Float[Tensor, "*batch 3"],
) -> tuple[Tensor, Tensor, Tensor]:
    x, y, z = normalized.unbind(-1)
    zero = torch.zeros_like(x)
    x2, y2, z2 = x * x, y * y, z * z
    dx = torch.stack(
        (
            zero,
            torch.ones_like(x),
            zero,
            zero,
            y,
            z,
            zero,
            2 * x,
            zero,
            zero,
            y * z,
            3 * x2,
            y2,
            z2,
            2 * x * y,
            zero,
            zero,
            2 * x * z,
            zero,
            zero,
        ),
        dim=-1,
    )
    dy = torch.stack(
        (
            zero,
            zero,
            torch.ones_like(y),
            zero,
            x,
            zero,
            z,
            zero,
            2 * y,
            zero,
            x * z,
            zero,
            2 * x * y,
            zero,
            x2,
            3 * y2,
            z2,
            zero,
            2 * y * z,
            zero,
        ),
        dim=-1,
    )
    dz = torch.stack(
        (
            zero,
            zero,
            zero,
            torch.ones_like(z),
            zero,
            x,
            y,
            zero,
            zero,
            2 * z,
            x * y,
            zero,
            zero,
            2 * x * z,
            zero,
            zero,
            2 * y * z,
            x2,
            y2,
            3 * z2,
        ),
        dim=-1,
    )
    return dx, dy, dz


def rpc_project(
    rpc: RPCModel, geodetic: Float[Tensor, "*batch 3"], *, jacobian: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """Project geodetic coordinates to ``(column, row)``.

    When ``jacobian`` is true, also return ``d(column, row) / d(lon, lat, height)``
    with shape ``(..., 2, 3)``.
    """

    geodetic = geodetic.double()
    offset = torch.stack((rpc.lon_off, rpc.lat_off, rpc.alt_off)).to(geodetic)
    scale = torch.stack((rpc.lon_scale, rpc.lat_scale, rpc.alt_scale)).to(geodetic)
    normalized = (geodetic - offset) / scale
    terms = _monomials(normalized)
    coefficients = torch.stack(
        (rpc.samp_num, rpc.samp_den, rpc.line_num, rpc.line_den)
    ).to(geodetic)
    values = terms @ coefficients.T
    numerator, denominator = values[..., ::2], values[..., 1::2]
    if (denominator.abs() < 1e-10).any():
        raise ValueError("RPC denominator is too close to zero")
    image_scale = torch.stack((rpc.samp_scale, rpc.line_scale)).to(geodetic)
    image_offset = torch.stack((rpc.samp_off, rpc.line_off)).to(geodetic)
    pixels = numerator / denominator * image_scale + image_offset
    if not jacobian:
        return pixels
    derivatives = []
    monomial_derivatives = _monomial_derivatives(normalized)
    for axis, derivative_terms in enumerate(monomial_derivatives):
        gradient = derivative_terms @ coefficients.T
        quotient = (
            gradient[..., ::2] * denominator - numerator * gradient[..., 1::2]
        ) / denominator.square()
        derivatives.append(quotient * image_scale / scale[axis])
    # Assemble [N, 6] to retain the Gaussian partition for subsequent matrix math.
    jac = torch.stack(
        [derivative[..., row] for row in range(2) for derivative in derivatives],
        dim=-1,
    )
    return pixels, jac.reshape(*pixels.shape[:-1], 2, 3)


def rpc_project_enu(
    rpc: RPCModel,
    enu: Float[Tensor, "*batch 3"],
    origin: Float[Tensor, "3"],
    *,
    jacobian: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Project metric ENU points. The Jacobian is in pixels per ENU metre."""

    geodetic = enu_to_geodetic(enu, origin)
    if not jacobian:
        return rpc_project(rpc, geodetic)
    pixels, geographic = rpc_project(rpc, geodetic, jacobian=True)
    # Scene scale is 1, so this is d(geodetic)/d(ENU metres).
    rotation = enu_rotation(geodetic)
    metric = _inverse_geodetic_jacobian(geodetic) @ rotation
    return pixels, geographic @ metric


@torch.no_grad()
def rpc_localize(
    rpc: RPCModel,
    pixels: Float[Tensor, "*batch 2"],
    height: Float[Tensor, "*batch"] | float,
    *,
    iterations: int = 20,
    tolerance: float = 1e-6,
) -> Float[Tensor, "*batch 3"]:
    """Invert the RPC at a fixed ellipsoidal height. Returns longitude, latitude, height."""

    pixels = pixels.double()
    geodetic = torch.stack(
        (
            rpc.lon_off.expand(pixels.shape[:-1]).to(pixels),
            rpc.lat_off.expand(pixels.shape[:-1]).to(pixels),
            torch.as_tensor(height, dtype=pixels.dtype, device=pixels.device).expand(
                pixels.shape[:-1]
            ),
        ),
        dim=-1,
    ).clone()
    solve_failed = torch.zeros((), dtype=torch.bool, device=pixels.device)
    for _ in range(iterations):
        predicted, jac = rpc_project(rpc, geodetic, jacobian=True)
        residual = predicted - pixels
        error = residual.abs().max()
        if error < tolerance:
            break
        # Keep error flags on the GPU until the final localization check.
        step, info = torch.linalg.solve_ex(
            jac[..., :2], residual[..., None], check_errors=False
        )
        solve_failed |= (info != 0).any()
        geodetic[..., :2] = geodetic[..., :2] - step.squeeze(-1)
    else:
        error = (rpc_project(rpc, geodetic) - pixels).abs().max()
    error = torch.where(solve_failed, float("inf"), error).item()
    if not error < tolerance:
        raise RuntimeError(f"RPC localization failed with {error:.3g} px residual")
    return geodetic


def rays_from_height_bank(
    rpc: RPCModel,
    origin: Float[Tensor, "3"],
    height: int,
    width: int,
    h_min: float,
    h_max: float,
    *,
    device: torch.device | str = "cpu",
    chunk_size: int = 262144,
) -> Float[Tensor, "H W 6"]:
    """One ray per pixel: origin at the top of the height bank, then a unit direction.

    The two localizations are at the bank ends. Direction points from the high
    end toward the low end, which is the direction a downward satellite ray travels.
    Compute and return rays on ``device``. Localize at most ``chunk_size`` pixels
    at once to bound the double-precision polynomial and Jacobian workspaces.
    """

    if width < 2 or height < 2 or h_min >= h_max:
        raise ValueError(
            "A ray image needs height and width of at least 2 and h_min < h_max"
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    device = torch.device(device)
    rpc = replace(
        rpc,
        **{field.name: getattr(rpc, field.name).to(device) for field in fields(rpc)},
    )
    origin = origin.to(device=device, dtype=torch.float64)
    rays = torch.empty((height * width, 6), device=device, dtype=torch.float32)
    for start in range(0, height * width, chunk_size):
        end = min(start + chunk_size, height * width)
        index = torch.arange(start, end, device=device)
        pixels = torch.stack((index % width, index // width), dim=-1).double()
        high = geodetic_to_enu(rpc_localize(rpc, pixels, h_max), origin)
        low = geodetic_to_enu(rpc_localize(rpc, pixels, h_min), origin)
        direction = F.normalize(low - high, dim=-1)
        rays[start:end] = torch.cat((high, direction), dim=-1).float()
    return rays.reshape(height, width, 6)


def ray_points(
    rays: Float[Tensor, "*batch 6"], hit_distance: Float[Tensor, "*batch"]
) -> Float[Tensor, "*batch 3"]:
    """Lift a hit distance along ``origin + t * direction``."""

    if rays.shape[-1] != 6:
        raise ValueError(f"rays must end in 6, got {tuple(rays.shape)}")
    return rays[..., :3] + hit_distance[..., None] * rays[..., 3:]


def ray_surface_normals(
    points: Float[Tensor, "*batch H W 3"],
    rays: Float[Tensor, "*batch H W 6"] | None = None,
    mask: Float[Tensor, "*batch H W"] | None = None,
) -> tuple[Tensor, Tensor]:
    """Finite-difference normals of a point map, oriented against the ray when given."""

    if points.shape[-1] != 3 or points.shape[-3] < 3 or points.shape[-2] < 3:
        raise ValueError(
            "points must have shape [..., H, W, 3] with H and W at least 3"
        )
    valid = torch.isfinite(points).all(dim=-1)
    if mask is not None:
        valid = valid & mask.bool()
    neighbor = (
        valid[..., 2:, 1:-1]
        & valid[..., :-2, 1:-1]
        & valid[..., 1:-1, 2:]
        & valid[..., 1:-1, :-2]
    )
    dx = points[..., 2:, 1:-1, :] - points[..., :-2, 1:-1, :]
    dy = points[..., 1:-1, 2:, :] - points[..., 1:-1, :-2, :]
    interior = F.normalize(torch.linalg.cross(dx, dy, dim=-1), dim=-1)
    normals = points.new_zeros(points.shape)
    normals[..., 1:-1, 1:-1, :] = torch.where(neighbor[..., None], interior, 0)
    valid_full = torch.zeros_like(valid)
    valid_full[..., 1:-1, 1:-1] = neighbor
    if rays is not None:
        facing_along_ray = (normals * rays[..., 3:]).sum(dim=-1, keepdim=True) > 0
        normals = torch.where(facing_along_ray, -normals, normals)
    normals = torch.where(valid_full[..., None], normals, 0)
    return normals, valid_full


def rpc_with_pixel_offset(rpc: RPCModel, column: float, row: float) -> RPCModel:
    """Return a copy whose column and row offsets include a rigid pixel shift."""

    return replace(
        rpc,
        samp_off=rpc.samp_off + float(column),
        line_off=rpc.line_off + float(row),
    )


def rpc_with_pixel_scale(rpc: RPCModel, scale: float) -> RPCModel:
    """Return a copy for an image ``scale`` times finer than the original.

    Pixel ``p`` of the original image lands on ``(p + 0.5) * scale - 0.5``, so
    pixel centres stay on the same ground point.
    """

    shift = 0.5 * float(scale) - 0.5
    return replace(
        rpc,
        samp_off=rpc.samp_off * float(scale) + shift,
        line_off=rpc.line_off * float(scale) + shift,
        samp_scale=rpc.samp_scale * float(scale),
        line_scale=rpc.line_scale * float(scale),
    )


def solve_rpc_offsets(
    rpc: RPCModel,
    geodetic: Float[Tensor, "N 3"],
    pixels: Float[Tensor, "N 2"],
) -> Float[Tensor, "2"]:
    """Least-squares ``(column, row)`` offset that best fits the tie points.

    A rigid pixel shift is the observable part of a tie-point adjustment when
    the caller has already estimated the 3D points.
    """

    predicted = rpc_project(rpc, geodetic)
    return (pixels.double() - predicted).mean(dim=0)


def approximate_pinhole(
    rpc: RPCModel,
    origin: Float[Tensor, "3"],
    width: int,
    height: int,
) -> tuple[Tensor, Tensor]:
    """Fit a pinhole ``K`` and camera-to-world pose for a non-RPC comparison render.

    The camera looks along the RPC ray through the image centre. Focal lengths
    come from the ENU Jacobian at the anchor, so the comparison uses the same
    scene frame without claiming the RPC is a pinhole.
    """

    centre = torch.tensor(
        [[(width - 1) / 2.0, (height - 1) / 2.0]], dtype=torch.float64
    )
    low = geodetic_to_enu(rpc_localize(rpc, centre, float(origin[2]) - 50.0), origin)[0]
    high = geodetic_to_enu(rpc_localize(rpc, centre, float(origin[2]) + 50.0), origin)[
        0
    ]
    forward = F.normalize(low - high, dim=0)
    up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    if forward[2].abs() > 0.9:
        up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    right = F.normalize(torch.linalg.cross(forward, up), dim=0)
    up = torch.linalg.cross(right, forward)
    camera = high
    world_from_camera = torch.eye(4, dtype=torch.float64)
    world_from_camera[:3, 0] = right
    world_from_camera[:3, 1] = up
    world_from_camera[:3, 2] = forward
    world_from_camera[:3, 3] = camera
    _, jac = rpc_project_enu(rpc, origin.double()[None], origin, jacobian=True)
    fx = jac[0, 0, 0].abs().clamp_min(1e-6).reciprocal()
    fy = jac[0, 1, 1].abs().clamp_min(1e-6).reciprocal()
    intrinsics = torch.eye(3, dtype=torch.float64)
    intrinsics[0, 0] = fx * width
    intrinsics[1, 1] = fy * height
    intrinsics[0, 2] = centre[0, 0]
    intrinsics[1, 2] = centre[0, 1]
    return intrinsics, world_from_camera
