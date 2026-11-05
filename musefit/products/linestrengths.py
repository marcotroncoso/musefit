"""Absorption line-strength indices on emission- and sky-cleaned spectra.

Step config (``type: linestrengths``)::

    - name: ls
      type: linestrengths
      from: gas              # step whose gas_bestfit and sky_bestfit are removed
      velocity_from: kin4    # step/component giving the stellar V (default: 'from' step, stars)
      fwhm: 8.4              # broaden to this constant FWHM [A, rest] before measuring (null: native)
      indices: default       # or a file: name lo_band hi_band lo_blue hi_blue lo_red hi_red unit(A|mag)
      mc: 30                 # noise realisations for errors
"""
from pathlib import Path

import numpy as np
from ppxf import ppxf_util

from ..util import C_KMS

# Lick/IDS (Trager+98) bandpasses + Hbeta_o (Cervantes & Vazdekis 2009); air, Angstrom
DEFAULT_INDICES = {
    "Hbeta_o": ((4839.275, 4877.097), (4821.175, 4838.404), (4897.445, 4915.845), "A"),
    "Hbeta": ((4847.875, 4876.625), (4827.875, 4847.875), (4876.625, 4891.625), "A"),
    "Fe5015": ((4977.750, 5054.000), (4946.500, 4977.750), (5054.000, 5065.250), "A"),
    "Mgb": ((5160.125, 5192.625), (5142.625, 5161.375), (5191.375, 5206.375), "A"),
    "Fe5270": ((5245.650, 5285.650), (5233.150, 5248.150), (5285.650, 5318.150), "A"),
    "Fe5335": ((5312.125, 5352.125), (5304.625, 5315.875), (5353.375, 5363.375), "A"),
    "Fe5406": ((5387.500, 5415.000), (5376.250, 5387.500), (5415.000, 5425.000), "A"),
    "Fe5709": ((5696.625, 5720.375), (5672.875, 5696.625), (5722.875, 5736.625), "A"),
    "Fe5782": ((5776.625, 5796.625), (5765.375, 5775.375), (5797.875, 5811.625), "A"),
    "NaD": ((5876.875, 5909.375), (5860.625, 5875.625), (5922.125, 5948.125), "A"),
    "TiO1": ((5936.625, 5994.125), (5816.625, 5849.125), (6038.625, 6103.625), "mag"),
    "TiO2": ((6189.625, 6272.125), (6066.625, 6141.625), (6372.625, 6415.125), "mag"),
}


def read_indices(spec):
    if spec in (None, "default"):
        return DEFAULT_INDICES
    out = {}
    for line in Path(spec).read_text().splitlines():
        s = line.split("#")[0].split()
        if len(s) >= 8:
            v = [float(x) for x in s[1:7]]
            out[s[0]] = ((v[0], v[1]), (v[2], v[3]), (v[4], v[5]), s[7])
    return out


def _mean_in(lam, f, lo, hi):
    w = (lam >= lo) & (lam <= hi)
    return np.trapezoid(f[w], lam[w]) / (lam[w][-1] - lam[w][0]) if w.sum() > 1 else np.nan


def measure(lam, flux, indices):
    """Indices on a rest-frame spectrum (linear interpolation of the pseudo-continuum)."""
    out = {}
    for name, (band, blue, red, unit) in indices.items():
        if band[0] < lam[0] or blue[0] < lam[0] or red[1] > lam[-1]:
            out[name] = np.nan
            continue
        cb, cr = _mean_in(lam, flux, *blue), _mean_in(lam, flux, *red)
        lb, lr = np.mean(blue), np.mean(red)
        w = (lam >= band[0]) & (lam <= band[1])
        cont = cb + (cr - cb) * (lam[w] - lb) / (lr - lb)
        ratio = flux[w] / cont
        if unit == "mag":
            out[name] = -2.5 * np.log10(np.trapezoid(ratio, lam[w]) / (band[1] - band[0]))
        else:
            out[name] = np.trapezoid(1 - ratio, lam[w])
    return out


def run_linestrengths(plan, gal, noise, prev, rng):
    cfg = plan.cfg
    src = prev[cfg["from"]]
    if not src.get("ok"):
        raise RuntimeError(f"needs step '{cfg['from']}', which failed")
    clean = gal - np.nan_to_num(src["gas_bestfit"]) - np.nan_to_num(src["sky_bestfit"])
    vstep = prev[cfg.get("velocity_from", cfg["from"])]
    v = next(val[0] for k, val in vstep["kin"].items() if vstep["kinds"][k] == "stars")
    ok = np.isfinite(src["bestfit"])
    lam = np.exp(plan.ln_lam_full[ok]) / np.exp(v / C_KMS)       # stellar rest frame
    f, e = clean[ok], noise[ok]
    fwhm = cfg.get("fwhm")
    if fwhm:
        fwhm_now = np.interp(lam, plan.lam_lsf, plan.fwhm_lsf)
        sig = np.sqrt((fwhm**2 - fwhm_now**2).clip(0)) / 2.3548
        f = ppxf_util.varsmooth(lam, f, sig)
    idx = read_indices(cfg.get("indices", "default"))
    res = measure(lam, f, idx)
    n = int(cfg.get("mc", 0))
    if n:
        sims = np.array([[*measure(lam, f + rng.normal(0, e), idx).values()] for _ in range(n)])
        errs = {f"{k}_ERR": float(s) for k, s in zip(res, np.nanstd(sims, axis=0))}
        res.update(errs)
    return dict(ok=True, indices=res)
