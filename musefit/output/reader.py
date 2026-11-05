"""Convenience access to a musefit run folder."""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table


class MusefitRun:
    """``r = MusefitRun(run_dir)``; ``r.steps``; ``r.table('kin')``; ``r.map('kin', 'stars.V')``;
    ``r.spectrum(bin)``; ``r.model('kin', bin)``."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        with fits.open(self.dir / "bins.fits") as h:
            self.spaxels = Table(h["SPAXELS"].data)
            self.bins = Table(h["BINS"].data)
            self.bin_map = np.asarray(h["BIN_MAP"].data)
            self.wcs_header = h["BIN_MAP"].header
        with fits.open(self.dir / "spectra.fits") as h:
            lam = h["LAM"].data
            self.lam_rest, self.lam_obs = np.asarray(lam["LAM_REST"]), np.asarray(lam["LAM_OBS"])
            self.fwhm_rest = np.asarray(lam["FWHM_REST"])
        self.steps = sorted(p.stem for p in (self.dir / "steps").glob("*.fits"))

    def table(self, step):
        return Table.read(self.dir / "steps" / f"{step}.fits", hdu="RESULTS")

    def columns(self, step):
        return self.table(step).colnames

    def per_spaxel(self, step):
        return bool(fits.getheader(self.dir / "steps" / f"{step}.fits").get("PERSPAX", False))

    def map(self, step, column):
        """2D map (full cube footprint) of a RESULTS column (bins or, for per_spaxel steps,
        spaxels)."""
        tab = self.table(step)
        col = np.asarray(tab[column], float)
        img = np.full(self.bin_map.shape, np.nan)
        if self.per_spaxel(step):
            img[np.asarray(tab["Y"], int), np.asarray(tab["X"], int)] = col
            return img
        ok = self.bin_map >= 0
        img[ok] = col[self.bin_map[ok]]
        return img

    def spectrum(self, bin_id):
        with fits.open(self.dir / "spectra.fits") as h:
            return self.lam_obs, h["SPEC"].data[bin_id].astype(float), h["ESPEC"].data[bin_id].astype(float)

    def model(self, step, bin_id):
        """dict with bestfit, gas_bestfit, sky_bestfit, goodpix for one bin (observed lam)."""
        with fits.open(self.dir / "steps" / f"{step}.fits") as h:
            out = {k.lower(): h[k].data[bin_id].astype(float)
                   for k in ("BESTFIT", "GAS_BESTFIT", "SKY_BESTFIT")}
            out["goodpix"] = h["GOODPIX"].data[bin_id].astype(bool)
            if "SKY_CANDIDATES" in h:
                out["sky_candidates"] = list(h["SKY_CANDIDATES"].data["LABEL"])
        out["lam_obs"] = self.lam_obs
        return out

    def weights(self, step):
        with fits.open(self.dir / "steps" / f"{step}.fits") as h:
            return np.asarray(h["WEIGHTS"].data, float), Table(h["TEMPLATES"].data)

    def sky_chi2(self, step):
        """(nbins, ncandidates) chi2 of every sky candidate (single mode) and candidate table."""
        with fits.open(self.dir / "steps" / f"{step}.fits") as h:
            return np.asarray(h["SKY_CHI2"].data, float), Table(h["SKY_CANDIDATES"].data)

    def plot_bin(self, step, bin_id, ax=None):
        import matplotlib.pyplot as plt
        lam, spec, err = self.spectrum(bin_id)
        m = self.model(step, bin_id)
        ax = ax or plt.subplots(figsize=(12, 4))[1]
        ax.plot(lam, spec, "k", lw=0.6, label="data")
        ax.plot(lam, m["bestfit"], "r", lw=0.8, label="best fit")
        if np.nanmax(np.abs(m["sky_bestfit"])) > 0:
            ax.plot(lam, m["sky_bestfit"], "c", lw=0.6, label="sky")
        if np.nanmax(np.abs(m["gas_bestfit"])) > 0:
            ax.plot(lam, m["gas_bestfit"], "m", lw=0.6, label="gas")
        res = spec - m["bestfit"]
        ax.plot(lam[m["goodpix"]], res[m["goodpix"]], "g.", ms=1, label="residual")
        ax.set_xlabel("observed wavelength [A]")
        ax.legend(fontsize=8)
        ax.set_title(f"{step}  bin {bin_id}")
        return ax
