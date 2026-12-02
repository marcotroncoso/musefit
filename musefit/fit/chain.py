"""Run the ordered steps for one bin; results of earlier steps feed later ones."""
import traceback

import numpy as np

from ..products.linestrengths import run_linestrengths
from .step import run_step

_G = {}   # set in the parent before forking: plans, spectra, seed


def init_globals(plans, spectra, seed):
    _G.update(plans=plans, spectra=spectra, seed=seed)


def fit_bin(j):
    plans, sp = _G["plans"], _G["spectra"]
    rng = np.random.default_rng(_G["seed"] + j)
    gal, noise, valid = sp.galaxy[:, j], sp.noise[:, j], sp.valid[:, j]
    prev = {}
    for plan in plans:
        plan.bin_now = j          # sky mode 'assigned' looks up the sky of this bin
        try:
            if plan.type == "linestrengths":
                prev[plan.name] = run_linestrengths(plan, gal, noise, prev, rng)
            else:
                prev[plan.name] = run_step(plan, gal, noise, valid, sp.norm[j], prev, rng)
        except Exception as e:   # one failing bin/step must not stop the run
            prev[plan.name] = dict(ok=False, error=f"{type(e).__name__}: {e}",
                                   trace=traceback.format_exc(limit=3))
    return j, prev


_S = {}   # per_spaxel steps: plans, slab spectra, parent bin of each spaxel, bin results


def init_spaxel_globals(plans, spectra, parent, bin_results, seed, offset):
    _S.update(plans=plans, spectra=spectra, parent=parent, bin_results=bin_results,
              seed=seed, offset=offset)


def fit_spaxel(j):
    """Per-spaxel steps for spaxel j of the current slab; earlier steps come from its bin."""
    from ..output.native import flatten
    plans, sp = _S["plans"], _S["spectra"]
    rng = np.random.default_rng(_S["seed"] + 1_000_003 + _S["offset"] + j)
    gal, noise, valid = sp.galaxy[:, j], sp.noise[:, j], sp.valid[:, j]
    prev = dict(_S["bin_results"][_S["parent"][j]] or {})
    rows = {}
    for plan in plans:
        try:
            prev[plan.name] = run_step(plan, gal, noise, valid, sp.norm[j], prev, rng)
        except Exception as e:
            prev[plan.name] = dict(ok=False, error=f"{type(e).__name__}: {e}")
        rows[plan.name] = flatten(prev[plan.name])
    return j, rows
