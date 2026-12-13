import numpy as np, torch, torch.nn as nn
from mri_reliability.explainability import GradCAM
from mri_reliability.signals import cam_signals, entropy


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1); self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(torch.relu(self.conv(x)).mean((2, 3)))


def test_gradcam_shapes_and_logits():
    torch.manual_seed(0); m = Tiny().eval(); x = torch.randn(5, 3, 12, 12)
    logits, cam = GradCAM(m, m.conv)(x, torch.tensor([0, 1, 2, 3, 0]))
    assert torch.allclose(logits, m(x), atol=1e-6)
    assert cam.shape == (5, 12, 12) and (cam >= 0).all()


def test_gradcam_batch_independence():
    """Per-sample maps must not depend on the other samples in the batch (score.py relies on it)."""
    torch.manual_seed(1); m = Tiny().eval(); x = torch.randn(4, 3, 10, 10); t = torch.tensor([2, 0, 1, 3])
    gc = GradCAM(m, m.conv)
    _, batch = gc(x, t)
    _, single = gc(x[1:2], t[1:2])
    assert torch.allclose(batch[1], single[0], atol=1e-5)


def test_identical_maps_are_perfectly_stable():
    rng = np.random.default_rng(0)
    base = rng.random((3, 1, 7, 7)).astype(np.float32)
    s = cam_signals(np.repeat(base, 4, axis=1))
    for k in ["S_var", "S_var_raw", "S_rho", "S_ssim", "S_iou", "S_com"]:
        assert np.allclose(s[k], 0, atol=1e-5), k


def test_changed_maps_are_less_stable():
    rng = np.random.default_rng(0)
    base = rng.random((2, 1, 7, 7)).astype(np.float32)
    stable = np.repeat(base, 4, axis=1)
    unstable = np.concatenate([base, rng.random((2, 3, 7, 7)).astype(np.float32)], axis=1)
    for k in ["S_var", "S_rho", "S_ssim"]:
        assert (cam_signals(unstable)[k] > cam_signals(stable)[k]).all(), k


def test_entropy_bounds():
    assert np.isclose(entropy(np.full(4, 0.25)), np.log(4)) and np.isclose(entropy(np.eye(4)[0]), 0)
