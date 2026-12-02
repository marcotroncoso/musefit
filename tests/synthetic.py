"""Synthetic MUSE-like cube: E-MILES SSP x known LOSVD + gas lines + one real SKY_SPECTRUM + noise."""
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits
from ppxf import ppxf_util

from musefit.cube import read_sky_spectrum
from musefit.lsf import MODELS
from musefit.util import C_KMS, rebin, edges_from_centres

ROOT = Path("/nexus/posix0/MIA-astro-env/eschinner/matroncoso")
EMILES = ROOT / "ifu-pipeline/TardisPipeline/Templates/spectralTemplates/eMILES-noyoung"
SKY_P01 = sorted(glob.glob(str(ROOT / "data/NGC4254/P01/Sky/SKY_SPECTRUM_*")))
SKY_DECOYS = sorted(glob.glob(str(ROOT / "data/NGC3351/OB*/Sky/SKY_SPECTRUM_*")))


def make_cube(path, nx=3, ny=3, z=0.008, v=150.0, sigma=120.0, cont=40.0, sky_scale=1.0,
              sky_file=None, ha_flux=0.0, seed=1, lam_range=(4750.0, 7000.0)):
    rng = np.random.default_rng(seed)
    lam = np.arange(lam_range[0], lam_range[1], 1.25)
    tfile = sorted(EMILES.glob("*Zp0.06T07.0000*.fits"))[0]
    t, h = fits.getdata(tfile, header=True)
    lt = h["CRVAL1"] + np.arange(t.size) * h["CDELT1"]
    w = (lt > 4000) & (lt < 8000)
    lt, t = lt[w], t[w].astype(float)
    # instrumental: template 2.51 A (E-MILES optical) -> MUSE udf10, in the OBSERVED frame
    fwhm_obs = MODELS["udf10"](lt * (1 + z)) / (1 + z)
    sig_aa = np.sqrt((fwhm_obs**2 - 2.51**2).clip(0)) / 2.3548
    t = ppxf_util.varsmooth(lt, t, sig_aa)
    # LOSVD in log space
    ln_t, ln_lam, _ = ppxf_util.log_rebin(lt, t, velscale=10.0)
    k = np.arange(-60, 61) * 10.0
    ker = np.exp(-0.5 * ((k - 0) / sigma) ** 2)
    ln_t = np.convolve(ln_t, ker / ker.sum(), mode="same")
    lam_star = np.exp(ln_lam) * (1 + z) * np.exp(v / C_KMS)
    star = rebin(lam_star, ln_t, edges_from_centres(lam))
    star = star / np.nanmedian(star) * cont
    gas = np.zeros_like(lam)
    if ha_flux:
        l0 = 6562.79 * (1 + z) * np.exp(v / C_KMS)
        s = np.hypot(MODELS["udf10"](l0) / 2.3548, l0 * 60 / C_KMS)
        gas = ha_flux * np.exp(-0.5 * ((lam - l0) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    sky_file = sky_file or SKY_P01[1]
    ls, fs, _, _ = read_sky_spectrum(sky_file)
    sky = rebin(ls, fs, edges_from_centres(lam), fill=0.0) * sky_scale
    model = star + gas + sky
    var = 0.5 * np.abs(model) + 4.0
    data = model[:, None, None] + rng.normal(size=(lam.size, ny, nx)) * np.sqrt(var)[:, None, None]
    stat = np.broadcast_to(var[:, None, None], data.shape)

    hd = fits.Header()
    hd.update(dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=184.7, CRVAL2=14.4, CRPIX1=1, CRPIX2=1,
                   CD1_1=-5.55e-5, CD2_2=5.55e-5, CD1_2=0.0, CD2_1=0.0, CUNIT1="deg", CUNIT2="deg",
                   CTYPE3="AWAV", CUNIT3="Angstrom", CRVAL3=lam[0], CRPIX3=1, CD3_3=1.25,
                   BUNIT="10**(-20)*erg/s/cm**2/Angstrom"))
    ph = fits.Header()
    ph["HIERARCH ESO PRO REC2 PARAM1 NAME"] = "skymethod"
    ph["HIERARCH ESO PRO REC2 PARAM1 VALUE"] = "none"
    fits.HDUList([fits.PrimaryHDU(header=ph),
                  fits.ImageHDU(data.astype(np.float32), hd, name="DATA"),
                  fits.ImageHDU(stat.astype(np.float32), hd, name="STAT")]).writeto(path, overwrite=True)
    return dict(lam=lam, star=star, sky=sky, gas=gas, sky_file=sky_file, v=v, sigma=sigma, z=z)
