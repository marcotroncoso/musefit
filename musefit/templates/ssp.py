"""Stellar template libraries: FITS folders (E-MILES, CB07, MILES, any 1D FITS) and pPXF .npz files.

Library config keys
-------------------
type        ssp (folder of FITS) | ssp_npz (pPXF sps_models format)
path        folder or .npz file
pattern     glob inside the folder (default ``*.fits``)
fwhm        template FWHM [A]; default from header FWHM, FWHMF file, or npz ``fwhm``
age_range   [min, max] Gyr;  metal_range: [min, max] dex
select / exclude   lists of filename glob patterns
norm_range  [lo, hi] rest A: each template normalised by its mean there, so the
            weights are light fractions in that band (default [5070, 5950]);
            ``null`` -> one common factor (weights proportional to initial mass)
"""
import fnmatch
import glob
import re
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..util import log
from .base import TemplateSet

_PATTERNS = [
    re.compile(r"Z([mp])(\d+\.\d+)T(\d+\.\d+)"),                 # E-MILES / MILES: Zm0.35T00.1500
    re.compile(r"Z(-?\d+\.?\d*)_Age(\d+\.?\d*(?:[eE][-+]?\d+)?)"),  # CB07_Z-0.4_Age0.001
]


def _age_metal(path, hdr):
    if "AGE" in hdr and "Z" in hdr:
        return float(hdr["AGE"]), float(hdr["Z"])
    name = Path(path).name
    m = _PATTERNS[0].search(name)
    if m:
        z = float(m.group(2)) * (-1 if m.group(1) == "m" else 1)
        return float(m.group(3)), z
    m = _PATTERNS[1].search(name)
    if m:
        return float(m.group(2)), float(m.group(1))
    return np.nan, np.nan


def _template_fwhm(folder, hdr, lam, cfg_fwhm):
    if cfg_fwhm is not None:
        return float(cfg_fwhm)
    if "FWHM" in hdr:
        return float(hdr["FWHM"])
    if "FWHMF" in hdr and (Path(folder) / hdr["FWHMF"]).exists():
        t = np.loadtxt(Path(folder) / hdr["FWHMF"], usecols=(0, 1))
        return np.interp(lam, t[:, 0], t[:, 1])
    log.warning(f"No template FWHM for {folder}: assuming templates are sharper than the data")
    return 0.0


def _masses_from_info(folder, ages, metals):
    """Stellar+remnant mass per template from templates_info.txt (if present), else ones."""
    f = Path(folder) / "templates_info.txt"
    if not f.exists():
        return np.ones(ages.size)
    lines = f.read_text().splitlines()
    head = lines[0].split()      # header tokens align with row tokens ('IMF slope' <-> 'Ch 1.30')
    iz, ia, im = head.index("Z"), head.index("Age"), head.index("M(*+remn)")
    rows = np.array([[float(r[iz]), float(r[ia]), float(r[im])]
                     for r in (l.split() for l in lines[1:]) if len(r) > im])
    out = np.ones(ages.size)
    for i, (a, z) in enumerate(zip(ages, metals)):
        d = np.abs(rows[:, 1] - a) / max(a, 1e-4) + np.abs(rows[:, 0] - z)
        k = np.argmin(d)
        if d[k] < 0.05:
            out[i] = rows[k, 2]
    return out


def _filter_names(paths, cfg):
    sel, exc = cfg.get("select"), cfg.get("exclude")
    out = []
    for p in paths:
        n = Path(p).name
        if sel and not any(fnmatch.fnmatch(n, s) for s in sel):
            continue
        if exc and any(fnmatch.fnmatch(n, s) for s in exc):
            continue
        out.append(p)
    return out


def load_ssp(name, cfg, grid):
    if cfg["type"] == "ssp_npz":
        lam, spectra, fwhm, ages, metals, masses, labels = _read_npz(cfg)
    else:
        lam, spectra, fwhm, ages, metals, masses, labels = _read_fits_folder(cfg)

    keep = np.ones(ages.size, bool)
    if cfg.get("age_range"):
        keep &= (ages >= cfg["age_range"][0]) & (ages <= cfg["age_range"][1])
    if cfg.get("metal_range"):
        keep &= (metals >= cfg["metal_range"][0]) & (metals <= cfg["metal_range"][1])
    spectra, ages, metals, masses = spectra[:, keep], ages[keep], metals[keep], masses[keep]
    labels = [l for l, k in zip(labels, keep) if k]

    # age-major ordering so the set is a regular (n_ages, n_metals) grid when possible
    order = np.lexsort((metals, ages))
    spectra, ages, metals, masses = spectra[:, order], ages[order], metals[order], masses[order]
    labels = [labels[i] for i in order]
    ua, um = np.unique(ages), np.unique(metals)
    grid_shape = (ua.size, um.size) if ua.size * um.size == ages.size and np.isfinite(ages).all() else None

    temps = grid.from_linear(lam, spectra, fwhm)
    norm_range = cfg.get("norm_range", [5070.0, 5950.0])
    if norm_range:
        band = (grid.lam >= norm_range[0]) & (grid.lam <= norm_range[1])
        flux = temps[band].mean(0)
    else:
        flux = np.full(temps.shape[1], np.median(temps[temps > 0]))
    temps = temps / flux
    log.info(f"Library '{name}': {temps.shape[1]} templates, grid {grid_shape}")
    return TemplateSet(name, "stars", temps, labels,
                       dict(age=ages, metal=metals, mass=masses, flux_norm=flux),
                       grid_shape)


def _read_fits_folder(cfg):
    folder = cfg["path"]
    files = _filter_names(sorted(glob.glob(str(Path(folder) / cfg.get("pattern", "*.fits")))), cfg)
    if not files:
        raise FileNotFoundError(f"No templates in {folder}")
    hdr0 = fits.getheader(files[0])
    step = hdr0.get("CD1_1", hdr0.get("CDELT1"))
    lam = hdr0["CRVAL1"] + (np.arange(hdr0["NAXIS1"]) + 1 - hdr0.get("CRPIX1", 1)) * step
    spectra = np.empty((lam.size, len(files)))
    ages, metals = np.empty(len(files)), np.empty(len(files))
    for i, f in enumerate(files):
        d, h = fits.getdata(f, header=True)
        if d.size != lam.size:
            raise ValueError(f"{f}: all templates in a folder must share the wavelength grid")
        spectra[:, i] = d
        ages[i], metals[i] = _age_metal(f, h)
    fwhm = _template_fwhm(folder, hdr0, lam, cfg.get("fwhm"))
    masses = _masses_from_info(folder, ages, metals)
    return lam, spectra, fwhm, ages, metals, masses, [Path(f).name for f in files]


def _read_npz(cfg):
    a = np.load(cfg["path"])
    t = a["templates"]
    na, nm = t.shape[1:]
    ages = np.repeat(a["ages"], nm)
    metals = np.tile(a["metals"], na)
    spectra = t.reshape(t.shape[0], -1)
    masses = a["masses"].reshape(-1) if "masses" in a.files else np.ones(ages.size)
    fwhm = cfg.get("fwhm", a["fwhm"] if "fwhm" in a.files else 0.0)
    labels = [f"age{x:.4g}_Z{y:+.2f}" for x, y in zip(ages, metals)]
    return a["lam"], spectra, fwhm, ages, metals, masses, labels
