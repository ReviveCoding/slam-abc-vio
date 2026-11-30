"""Fixed measurement covariance profiles. The common scale is set only on the V1_01 training features."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from paths import ROOT
from covariance import NATIVE, design, sigma_rows as raw_sigma

def fit_scale(cache):
    models = json.loads((ROOT/"models.json").read_text())["models"]
    with np.load(cache) as f:
        q = f["quality"]
    lo, hi = np.log(.5*NATIVE), np.log(2*NATIVE)
    common = .75*np.log(NATIVE) + .25*models["global"][0]
    covariate = .25*np.clip(design(q) @ models["learned"], np.log(.0004), np.log(.07))
    intercept = brentq(lambda b: np.mean(np.clip(b+covariate, lo, hi))-common, -12., 4.)
    return dict(training="V1_01_easy",observations=len(q),global_sigma=float(np.exp(common)),
                intercept=float(intercept),beta=models["learned"],slope=.25,sigma_limits=[.5*NATIVE,2*NATIVE])

def profile_rows(q, profile):
    if profile is None or not isinstance(profile,tuple):
        return raw_sigma(q,profile)
    kind, params=profile
    if kind=="global":
        return np.full(4*len(q),params["global_sigma"])
    if kind!="quality":
        raise ValueError(kind)
    x=design(q) @ np.array(params["beta"])
    log=np.clip(x,np.log(.0004),np.log(.07))*params["slope"]+params["intercept"]
    return np.repeat(np.clip(np.exp(log),*params["sigma_limits"]),2)
