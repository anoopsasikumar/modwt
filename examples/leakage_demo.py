"""Why MODWT forecasting features must be causal.

The target is the next value of pure white noise: unpredictable by
construction, so an honest model scores R^2 ~ 0 out of sample.

* MRA of the whole series (modwtmra): zero-phase, so each component at time
  t uses values after t. A very common mistake in published wavelet
  forecasting work. Out-of-sample R^2 looks impressive and is fake.
* Periodic MODWT coefficients of the whole series: the filters only look
  back, so once the wrapped-around boundary rows at the start are dropped
  these are past-only, and identical to modwt_causal.
* modwt_causal: past-only by construction, boundary rows marked NaN.

Run: python examples/leakage_demo.py
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

import modwt as M

rng = np.random.default_rng(0)
r = rng.standard_normal(5000)
target = r[1:]
wf, J = "la8", 4
start, split = M.warmup_length(wf, J), 4000

features = {
    "MRA of full series (leaks)": M.modwtmra(M.modwt(r, wf, J), wf).T[:-1],
    "periodic MODWT, boundary rows dropped": M.modwt(r, wf, J).T[:-1],
    "modwt_causal": M.modwt_causal(r, wf, J).T[:-1],
}
for name, F in features.items():
    model = Ridge(alpha=1.0).fit(F[start:split], target[start:split])
    print(f"{name:40s} out-of-sample R^2 = {r2_score(target[split:], model.predict(F[split:])):+.3f}")
