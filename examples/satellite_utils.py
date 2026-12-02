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

"""Shared satellite appearance and image metrics, independent of data providers."""

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn

EMBED_DIM = 8
COLOR_INIT_RANGE = (0.01, 0.99)


def init_color_logits(colors: Float[Tensor, "N C"]) -> Float[Tensor, "N C"]:
    """Logits of the initial colours, clamped to 0.01–0.99. Misses become 0.5."""

    low, high = COLOR_INIT_RANGE
    return torch.logit(colors.nan_to_num(0.5).clamp(low, high))


class RpcgsAppearance(nn.Module):
    """rpcgs_min per-view gain and bias on the base colour.

    The 8-d per-Gaussian code lives with the Gaussians so density ops resize it.
    The 8-d per-view code and the (32, 32) MLP live here. The last layer is
    zero, so step 1 starts from gain 1 and bias 0. ``view=None`` uses the mean
    view code, which is the exported colour.
    """

    def __init__(
        self, n_views: int, channels: int = 3, embed_dim: int = EMBED_DIM
    ) -> None:
        super().__init__()
        self.view_embedding = nn.Parameter(torch.randn(n_views, embed_dim) * 0.01)
        self.mlp = nn.Sequential(
            nn.Linear(channels + 2 * embed_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2 * channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def gain_bias(
        self,
        base: Float[Tensor, "N C"],
        gaussian_embedding: Float[Tensor, "N D"],
        view: int | None,
    ) -> tuple[Float[Tensor, "N C"], Float[Tensor, "N C"]]:
        """Gain ``exp(0.1 g)`` and bias ``0.1 b`` for one view."""

        view_code = (
            self.view_embedding.mean(dim=0)
            if view is None
            else self.view_embedding[int(view)]
        )
        # Fold the shared view code into the first-layer bias once per view.
        inputs = torch.cat((base, gaussian_embedding), dim=-1)
        first_layer = self.mlp[0]
        feature_dim = inputs.shape[-1]
        view_weight = first_layer.weight[:, feature_dim:]
        view_bias = F.linear(view_code, view_weight, first_layer.bias)
        feature_weight = first_layer.weight[:, :feature_dim]
        hidden = F.linear(inputs, feature_weight, view_bias)
        remaining_layers = self.mlp[1:]
        log_gain, bias = remaining_layers(hidden).chunk(2, dim=-1)
        return torch.exp(0.1 * log_gain.clamp(-10, 10)), 0.1 * bias

    def forward(
        self,
        base: Float[Tensor, "N C"],
        gaussian_embedding: Float[Tensor, "N D"],
        view: int | None,
    ) -> Float[Tensor, "N C"]:
        gain, bias = self.gain_bias(base, gaussian_embedding, view)
        return (base * gain + bias).clamp(0, 1)


def psnr(
    pred: Float[Tensor, "*batch H W C"], target: Float[Tensor, "*batch H W C"]
) -> float:
    """``-10 log10(MSE)`` in dB for images in [0, 1]."""

    return float(-10.0 * torch.log10((pred - target).square().mean()))
