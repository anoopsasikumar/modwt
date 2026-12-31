"""Time the MODWT with NumPy, PyTorch on CPU and PyTorch on GPU.

Run: python examples/gpu_benchmark.py
"""
import time

import numpy as np
import torch

import modwt as M
from modwt import torch as mt

has_gpu = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if has_gpu else "none")


def timeit(fn, sync=False, repeats=5):
    fn()  # warm-up (filter cache, CUDA kernels)
    if sync:
        torch.cuda.synchronize()
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


cases = [((1, 1_000_000), 8), ((64, 16_384), 6), ((1024, 2_048), 5)]
print(f"{'batch x length':>18} {'level':>5} {'numpy':>9} {'torch cpu':>10} {'torch gpu':>10} {'speed-up':>9}")
for shape, J in cases:
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    t_np = timeit(lambda: M.modwt(x, "la8", J))
    xt = torch.from_numpy(x)
    t_cpu = timeit(lambda: mt.modwt(xt, "la8", J))
    if has_gpu:
        xg = xt.cuda()
        t_gpu = timeit(lambda: mt.modwt(xg, "la8", J), sync=True)
        gpu, speed = f"{t_gpu * 1e3:8.1f}ms", f"{t_np / t_gpu:8.1f}x"
    else:
        gpu, speed = f"{'-':>10}", f"{'-':>9}"
    label = f"{shape[0]} x {shape[1]}"
    print(f"{label:>18} {J:>5} {t_np * 1e3:7.1f}ms {t_cpu * 1e3:8.1f}ms {gpu} {speed}")
print("speed-up = numpy time / GPU time (float32 on GPU; numpy computes in float64)")
