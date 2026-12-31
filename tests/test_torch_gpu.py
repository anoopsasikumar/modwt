"""PyTorch backend on a CUDA GPU. Skipped automatically when no GPU is present.

Run on a GPU machine (e.g. Google Colab with a GPU runtime):
    pytest tests/test_torch_gpu.py -v
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA GPU available", allow_module_level=True)

import modwt as M  # noqa: E402
from modwt import torch as mt  # noqa: E402

DEV = torch.device("cuda")


@pytest.fixture
def X():
    return np.random.default_rng(0).standard_normal((4, 3, 1001))


@pytest.mark.parametrize("wf", ["haar", "d4", "la8", "sym4", "fk8"])
def test_gpu_float64_matches_numpy(X, wf):
    t = torch.tensor(X, device=DEV)
    w = mt.modwt(t, wf, 5)
    assert w.device.type == "cuda" and w.dtype == torch.float64
    np.testing.assert_allclose(w.cpu().numpy(), M.modwt(X, wf, 5), atol=1e-12)
    np.testing.assert_allclose(mt.imodwt(w, wf).cpu().numpy(), X, atol=1e-10)
    np.testing.assert_allclose(mt.modwtmra(w, wf).cpu().numpy(),
                               M.modwtmra(M.modwt(X, wf, 5), wf), atol=1e-12)
    np.testing.assert_allclose(mt.modwt_causal(t, wf, 4).cpu().numpy(),
                               M.modwt_causal(X, wf, 4), atol=1e-12, equal_nan=True)


def test_gpu_reflection(X):
    t = torch.tensor(X, device=DEV)
    w = mt.modwt(t, "la8", 4, boundary="reflection")
    np.testing.assert_allclose(w.cpu().numpy(), M.modwt(X, "la8", 4, boundary="reflection"), atol=1e-12)
    np.testing.assert_allclose(mt.imodwt(w, "la8", boundary="reflection").cpu().numpy(), X, atol=1e-10)


def test_gpu_float32(X):
    w = mt.modwt(torch.tensor(X, device=DEV, dtype=torch.float32), "la8", 5)
    assert w.dtype == torch.float32 and w.device.type == "cuda"
    np.testing.assert_allclose(w.cpu().numpy(), M.modwt(X, "la8", 5), atol=1e-4)


def test_gpu_matches_cpu_backend(X):
    t = torch.tensor(X)
    np.testing.assert_allclose(mt.modwt(t.to(DEV), "la8", 5).cpu().numpy(),
                               mt.modwt(t, "la8", 5).numpy(), atol=1e-12)


def test_gpu_gradients():
    x = torch.randn(2, 64, dtype=torch.float64, device=DEV, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: mt.modwt(a, "d4", 3), (x,))
    assert torch.autograd.gradcheck(lambda a: mt.imodwt(mt.modwt(a, "la8", 3), "la8"), (x,))
    assert torch.autograd.gradcheck(lambda a: mt.modwt_causal(a, "d4", 2, fill_value=0.0), (x,))


def test_gpu_layer_training_step():
    torch.manual_seed(0)
    x = torch.randn(16, 4, 512, device=DEV)
    y = torch.randn(16, device=DEV)
    model = torch.nn.Sequential(
        mt.MODWTLayer("la8", level=4, causal=True),   # (16, 4, 5, 512)
        torch.nn.Flatten(start_dim=1),
        torch.nn.Linear(4 * 5 * 512, 1),
    ).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = (model(x).squeeze(-1) - y).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and losses[-1] < losses[0]
