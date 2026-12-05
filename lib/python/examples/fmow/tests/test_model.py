import pytest
import torch

from fmow.dependencies.model import build_model


@pytest.fixture(autouse=True)
def random_pretrained_weights(monkeypatch):
    """Exercise the real architecture without downloading ImageNet weights."""
    from torchvision.models import densenet161
    import fmow.dependencies.model as model_module

    monkeypatch.setattr(model_module, "densenet161", lambda **kwargs: densenet161(weights=None))

def test_build_model_shape():
    model = build_model()
    model.eval()

    dummy_input = torch.randn(2,3,224,224)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (2,62)

def test_frozen_layers():
    model = build_model()

    assert not model.features.conv0.weight.requires_grad
    assert model.classifier.weight.requires_grad


def test_split_forward_preserves_logits_gradients_and_sgd_updates():
    torch.manual_seed(17)
    full = build_model()
    split = build_model(use_cached_features=True)
    split.load_state_dict(full.state_dict(), strict=True)
    keys = tuple(full.state_dict())
    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([3, 7])
    cached = split.extract_features(images)
    assert not cached.requires_grad
    assert cached.shape == (2, 1056, 2, 2)

    logits = full(images)
    cached_logits = split(cached)
    torch.testing.assert_close(cached_logits, logits)
    torch.nn.functional.cross_entropy(logits, labels).backward()
    torch.nn.functional.cross_entropy(cached_logits, labels).backward()
    for (name, p), (other_name, q) in zip(full.named_parameters(), split.named_parameters()):
        assert name == other_name
        if p.requires_grad:
            torch.testing.assert_close(q.grad, p.grad)
        else:
            assert p.grad is q.grad is None

    torch.optim.SGD(full.parameters(), lr=.0004).step()
    torch.optim.SGD(split.parameters(), lr=.0004).step()
    assert tuple(split.state_dict()) == keys
    for name, weight in full.state_dict().items():
        torch.testing.assert_close(split.state_dict()[name], weight)


def test_image_mode_preserves_torchvision_forward_and_checkpoint_names():
    from torchvision.models import densenet161
    from fmow.dependencies.model import use_group_normalization, MAX_GROUPS

    model = build_model()
    original = densenet161(weights=None)
    original.classifier = torch.nn.Linear(original.classifier.in_features, 62)
    use_group_normalization(original, MAX_GROUPS)
    assert tuple(model.state_dict()) == tuple(original.state_dict())
    original.load_state_dict(model.state_dict(), strict=True)
    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(images), original(images))
