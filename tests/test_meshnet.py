import torch

from brainchimp.meshnet import MeshNet


def test_mindgrab_weights_load_strictly(mindgrab_dir):
    model = MeshNet(1, 2, 15, mindgrab_dir / "model.json")
    state = torch.load(mindgrab_dir / "model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)

    assert sum(param.numel() for param in model.parameters()) == 146_237
