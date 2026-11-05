"""Binned, log-rebinned spectra and pixel masks."""
from pathlib import Path

import numpy as np

from .util import C_KMS, log, edges_from_centres, ranges_to_mask, rebin, rebin_matrix

# OBSERVED-frame [A] defaults: bright sky-line residuals, telluric O2 B and A bands
DEFAULT_SKY_LINES = [(5570, 5585), (6295, 6305), (6358, 6368)]
DEFAULT_TELLURIC = [(6860, 6920), (7590, 7700)]


class BinnedSpectra:
    """Log-rebinned spectra of all bins on a common grid.

    Attributes
    ----------
    galaxy, noise : (npix, nbins) normalised by ``norm`` (per bin)
    valid : (npix, nbins) bool, enough finite spaxels in the channel
    ln_lam : (npix,) REST-frame ln(lambda); ``lam_obs`` observed lambda
    edges_obs : (npix+1,) observed-frame pixel edges [A]
    velscale : km/s per pixel; ``fwhm_rest``: LSF FWHM [A] in the rest frame
    """

    def __init__(self, cube, bins, cfg, lsf):
        z = cfg["data"]["redshift"]
        self.z = z
        lo, hi = np.asarray(cfg["spectra"]["lam_range"], float) * (1 + z)
        lo, hi = max(lo, cube.lam[0] + cube.dlam), min(hi, cube.lam[-1] - cube.dlam)
        k0, k1 = cube.channel_range(lo - 2 * cube.dlam, hi + 2 * cube.dlam)
        velscale = cfg["spectra"]["velscale"]
        if velscale is None:
            velscale = C_KMS * np.log(hi / lo) / np.count_nonzero((cube.lam >= lo) & (cube.lam <= hi))
        self.velscale = float(velscale)
        dln = self.velscale / C_KMS
        npix = int(np.floor(np.log(hi / lo) / dln))
        ln_edges = np.log(lo) + dln * np.arange(npix + 1)
        self.edges_obs = np.exp(ln_edges)
        self.lam_obs = np.exp(0.5 * (ln_edges[1:] + ln_edges[:-1]))
        self.ln_lam = np.log(self.lam_obs / (1 + z))
        self.lam = np.exp(self.ln_lam)
        self.fwhm_obs = lsf(self.lam_obs)
        self.fwhm_rest = self.fwhm_obs / (1 + z)

        log.info(f"Co-adding {bins['nbins']} bins over channels {k0}-{k1}")
        spec, var, valid = cube.coadd(bins["bin_id"], bins["nbins"], k0, k1,
                                      min_valid_frac=cfg["data"]["min_valid_frac"])
        W = rebin_matrix(cube.lam[k0:k1], self.edges_obs)
        self.W, self.lam_cube = W, cube.lam[k0:k1]     # reused to resample sky templates
        gal = W @ spec
        v = W.power(2) @ var
        val = (W @ valid.astype(float)) > 0.999
        val &= np.isfinite(gal) & np.isfinite(v) & (v > 0)

        norm = np.array([np.nanmedian(np.abs(gal[val[:, j], j])) if val[:, j].any() else 1.0
                         for j in range(gal.shape[1])])
        norm[~np.isfinite(norm) | (norm == 0)] = 1.0
        self.norm = norm
        self.galaxy = np.where(val, gal, 0) / norm
        self.noise = np.where(val, np.sqrt(np.where(v > 0, v, 1)), 1e10) / norm
        self.noise[~val] = 1e10
        self.valid = val
        self.npix, self.nbins = self.galaxy.shape

    def unnormalised(self, j):
        return self.galaxy[:, j] * self.norm[j], self.noise[:, j] * self.norm[j]

    def resampler(self, sl):
        """Resample external spectra (e.g. sky) like the data: ``rs.lin(lam, flux)`` puts
        them on the cube's linear channels, ``rs.W @`` that onto the log pixels ``sl``."""
        e_cube = edges_from_centres(self.lam_cube)
        lam_range = (self.edges_obs[sl.start], self.edges_obs[sl.stop])
        return Resampler(self.W[sl], self.lam_cube, lambda lam, flux: rebin(lam, flux, e_cube, fill=0.0),
                         lam_range)


class Resampler:
    def __init__(self, W, lam_cube, lin, lam_range):
        self.W, self.lam_cube, self.lin, self.lam_range = W, lam_cube, lin, lam_range


# ----------------------------------------------------------------------------- masks

def read_ranges_file(path):
    """``index lo hi`` (TardisPipeline sky_lines_ranges.setup) or ``lo hi`` per line."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].split()
        if len(line) >= 2:
            vals = [float(x) for x in line]
            rows.append(tuple(vals[-2:]))
    return rows


def _ranges(spec, default):
    if spec in (None, False, "none"):
        return []
    if spec == "default":
        return list(default)
    if isinstance(spec, str):
        return read_ranges_file(spec)
    return [tuple(r) for r in spec]


def build_goodpixels(spectra, step, cfg, gas_lines=None):
    """Boolean good-pixel array for a step (before per-bin ``valid`` is applied).

    ``step['mask']`` is a list whose entries can be:
      * ``sky_lines`` / ``telluric``: observed-frame ranges (``masks`` section)
      * ``emission_lines``: +-``emission_halfwidth`` km/s around gas lines
        (lines of the step's gas library, or of ``masks.emission_setup``)
      * ``masked_lines``: only the lines with action ``m`` in ``masks.emission_setup``
        (sky lines, HeI6678, ...), as TardisPipeline does when fitting the gas
      * ``{goodpix: <step>}``: per bin, the pixels kept by that step (e.g. after ``clean``);
        applied in the fit, not here
      * ``{rest: [[lo, hi], ...]}`` or ``{obs: [[lo, hi], ...]}``: explicit ranges
    """
    good = np.ones(spectra.npix, dtype=bool)
    mcfg = cfg["masks"]
    lam_rest, lam_obs = spectra.lam, spectra.lam_obs
    for m in step.get("mask") or []:
        if m == "sky_lines":
            good &= ~ranges_to_mask(lam_obs, _ranges(mcfg["sky_lines"], DEFAULT_SKY_LINES))
        elif m == "telluric":
            good &= ~ranges_to_mask(lam_obs, _ranges(mcfg["telluric"], DEFAULT_TELLURIC))
        elif m in ("emission_lines", "masked_lines"):
            lines = gas_lines if m == "emission_lines" else None
            if lines is None:
                from .templates.gas import read_lines
                lines = read_lines(mcfg.get("emission_setup") or "default")
            hw = mcfg["emission_halfwidth"]
            for ln in lines:
                if m == "masked_lines" and ln["action"] != "m":
                    continue
                if ln["action"] in ("f", "m") and ln["name"].lower() != "sky":
                    d = ln["lam"] * hw / C_KMS
                    good &= ~((lam_rest > ln["lam"] - d) & (lam_rest < ln["lam"] + d))
                elif ln["action"] == "m":   # sky lines in the setup file: observed frame
                    d = ln["lam"] * hw / C_KMS
                    good &= ~((lam_obs > ln["lam"] - d) & (lam_obs < ln["lam"] + d))
        elif isinstance(m, dict) and "goodpix" in m:
            continue
        elif isinstance(m, dict):
            good &= ~ranges_to_mask(lam_rest, m.get("rest"))
            good &= ~ranges_to_mask(lam_obs, m.get("obs"))
        else:
            raise ValueError(f"Unknown mask entry {m!r}")
    return good


def pixel_slice(spectra, lam_range_rest):
    """Index slice of the galaxy grid inside a REST-frame range (None = all)."""
    if lam_range_rest is None:
        return slice(0, spectra.npix)
    w = np.flatnonzero((spectra.lam >= lam_range_rest[0]) & (spectra.lam <= lam_range_rest[1]))
    return slice(w[0], w[-1] + 1)


__all__ = ["BinnedSpectra", "build_goodpixels", "pixel_slice", "edges_from_centres"]
