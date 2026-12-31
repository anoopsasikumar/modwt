"""PyTorch backend (tested on CPU; the code is device-agnostic)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import modwt as M  # noqa: E402
from modwt import torch as mt  # noqa: E402


@pytest.fixture
def X():
    return np.random.default_rng(0).standard_normal((3, 2, 127))


@pytest.mark.parametrize("wf", ["haar", "d4", "la8", "sym4", "fk8"])
def test_matches_numpy_float64(X, wf):
    t = torch.tensor(X)
    w = mt.modwt(t, wf, 4)
    np.testing.assert_allclose(w.numpy(), M.modwt(X, wf, 4), atol=1e-12)
    np.testing.assert_allclose(mt.imodwt(w, wf).numpy(), X, atol=1e-10)
    np.testing.assert_allclose(mt.modwtmra(w, wf).numpy(), M.modwtmra(M.modwt(X, wf, 4), wf), atol=1e-12)
    np.testing.assert_allclose(mt.modwt_causal(t, wf, 3).numpy(), M.modwt_causal(X, wf, 3),
                               atol=1e-12, equal_nan=True)


def test_reflection_and_one_dimensional(X):
    x = X[0, 0]
    t = torch.tensor(x)
    w = mt.modwt(t, "d4", 3, boundary="reflection")
    np.testing.assert_allclose(w.numpy(), M.modwt(x, "d4", 3, boundary="reflection"), atol=1e-12)
    np.testing.assert_allclose(mt.imodwt(w, "d4", boundary="reflection").numpy(), x, atol=1e-10)


def test_float32_keeps_dtype(X):
    w = mt.modwt(torch.tensor(X, dtype=torch.float32), "la8", 4)
    assert w.dtype == torch.float32
    np.testing.assert_allclose(w.numpy(), M.modwt(X, "la8", 4), atol=1e-5)


def test_gradients():
    x = torch.randn(2, 40, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: mt.modwt(a, "d4", 3), (x,))
    assert torch.autograd.gradcheck(lambda a: mt.imodwt(mt.modwt(a, "d4", 3), "d4"), (x,))
    assert torch.autograd.gradcheck(lambda a: mt.modwt_causal(a, "d4", 2, fill_value=0.0), (x,))


def test_layer_shapes_and_training_step():
    layer = mt.MODWTLayer("la8", level=3)
    x = torch.randn(8, 4, 200)
    assert layer(x).shape == (8, 4, 4, 200)
    causal = mt.MODWTLayer("la8", level=3, causal=True)
    out = causal(x)
    assert out.shape == (8, 4, 4, 200) and torch.isfinite(out).all()
    head = torch.nn.Linear(4 * 4, 1)
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    feats = layer(x)[..., -1].reshape(8, -1)
    loss = head(feats).pow(2).mean()
    loss.backward()
    opt.step()
    assert len(list(layer.parameters())) == 0
