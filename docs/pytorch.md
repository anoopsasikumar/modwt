# PyTorch and GPUs

`modwt.torch` computes the same transforms with PyTorch, on whatever device
and precision your tensor uses, with gradients. Install PyTorch first
(`pip install "modwt[torch]"`, or follow pytorch.org for a GPU build).

```python
import torch
from modwt import torch as mt

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(32, 1000, device=device)

w = mt.modwt(x, "la8", level=4)          # (5, 32, 1000), on the same device
mra = mt.modwtmra(w, "la8")
x_back = mt.imodwt(w, "la8")
c = mt.modwt_causal(x, "la8", 4, fill_value=0.0)
print(w.shape, w.device, torch.allclose(x_back, x, atol=1e-4))
```

The functions mirror the NumPy ones (`modwt`, `imodwt`, `modwtmra`,
`modwt_causal`) with the same arguments and output layout. Results match the
NumPy functions to about 1e-15 in float64 and 1e-6 in float32, and the output
keeps the input's dtype.

## Gradients

Every function is differentiable, so it can sit inside a loss or a model:

```python
x = torch.randn(4, 256, dtype=torch.float64, requires_grad=True)
energy_w1 = mt.modwt(x, "d4", 3)[0].pow(2).sum()
energy_w1.backward()
print(x.grad.shape)
```

The test suite checks the gradients with `torch.autograd.gradcheck`.

## A layer for neural networks

`MODWTLayer` turns input of shape `(..., N)` into `(..., J+1, N)`, placing the
level axis just before time. It has no trainable parameters.

```python
model = torch.nn.Sequential(
    mt.MODWTLayer("la8", level=4, causal=True),   # (batch, 4, 512) -> (batch, 4, 5, 512)
    torch.nn.Flatten(start_dim=1),
    torch.nn.Linear(4 * 5 * 512, 1),
)
print(model(torch.randn(8, 4, 512)).shape)       # (8, 1)
```

With `causal=True` the layer uses the past-only transform and fills the
warm-up with `fill_value` (default 0.0), which suits forecasting models.

## Speed

Measured on an NVIDIA Tesla T4 (Google Colab) with `examples/gpu_benchmark.py`
(`la8`, best of 5):

| Batch × length | Levels | NumPy | PyTorch CPU | PyTorch GPU | GPU vs NumPy |
|---|---|---|---|---|---|
| 1 × 1,000,000 | 8 | 785 ms | 258 ms | 4.0 ms | 198× |
| 64 × 16,384 | 6 | 186 ms | 85 ms | 2.2 ms | 84× |
| 1024 × 2,048 | 5 | 285 ms | 143 ms | 2.8 ms | 101× |

The GPU ran in float32 and NumPy in float64, and the times exclude copying
data to the GPU. Treat the ratios as the gain for data that is already on the
GPU, for example inside a training loop.

## Testing on a GPU

`tests/test_torch_gpu.py` repeats the checks on a CUDA device and is skipped
on machines without one. To run it on Google Colab:

1. **Runtime → Change runtime type → T4 GPU.**
2. Get the code into the notebook, for example
   `!git clone https://github.com/anoopsasikumar/modwt`.
3. Install it, keeping Colab's own PyTorch:
   `!pip install -q ./modwt pytest scikit-learn pandas matplotlib`.
4. Run `!cd modwt && python -m pytest tests/test_torch_gpu.py -v` and
   `!cd modwt && python examples/gpu_benchmark.py`.
