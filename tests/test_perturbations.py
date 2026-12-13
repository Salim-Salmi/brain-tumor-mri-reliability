import pytest, torch
from mri_reliability.perturbations import perturb, gaussian_blur

FAMILIES = [("default", (0.02, 1.0)), ("noise", 0.05), ("blur", 1.0), ("brightness", 0.1),
            ("contrast", 0.2), ("gamma", 0.25), ("downsample", 0.5)]


@pytest.mark.parametrize("fam,mag", FAMILIES)
def test_shape_and_range(fam, mag):
    x = torch.rand(3, 1, 32, 32)
    out = perturb(x, fam, mag, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1


def test_seeded_generator_is_deterministic():
    x = torch.rand(2, 1, 32, 32)
    a = perturb(x, "default", (0.02, 1.0), torch.Generator().manual_seed(1000))
    b = perturb(x, "default", (0.02, 1.0), torch.Generator().manual_seed(1000))
    assert torch.equal(a, b)


def test_identity_cases():
    x = torch.rand(2, 1, 16, 16)
    assert torch.equal(perturb(x, "none", 0, torch.Generator()), x)
    assert torch.equal(gaussian_blur(x, torch.zeros(2)), x)


def test_blur_preserves_constant_image():
    x = torch.full((1, 1, 16, 16), 0.4)
    assert torch.allclose(gaussian_blur(x, torch.tensor([1.5])), x, atol=1e-6)


def test_unknown_family_raises():
    with pytest.raises(ValueError):
        perturb(torch.rand(1, 1, 8, 8), "rotate", 1, torch.Generator())
