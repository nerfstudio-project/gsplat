from io import BytesIO

import pytest
import torch

from gsplat.exporter import export_splats, load_ply_to_splats


@pytest.mark.parametrize("byte_order", ["<", ">"])
def test_load_binary_ply_byte_order(tmp_path, byte_order):
    plyfile = pytest.importorskip("plyfile")
    splats = {
        "means": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "scales": torch.full((2, 3), -1.0),
        "quats": torch.eye(4)[:2],
        "opacities": torch.tensor([-1.25, 0.75]),
        "sh0": torch.zeros(2, 1, 3),
        "shN": torch.arange(18, dtype=torch.float32).reshape(2, 3, 3),
    }
    ply = plyfile.PlyData.read(BytesIO(export_splats(**splats, format="ply")))
    ply.byte_order = byte_order
    path = tmp_path / "splats.ply"
    ply.write(str(path))

    loaded = load_ply_to_splats(str(path))
    for name, expected in splats.items():
        torch.testing.assert_close(loaded[name], expected)
