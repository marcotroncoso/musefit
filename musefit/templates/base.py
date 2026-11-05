"""Common log-lambda template grid and the TemplateSet container."""
from dataclasses import dataclass, field

import numpy as np
from ppxf import ppxf_util

from ..util import C_KMS, log_grid, rebin


class TemplateGrid:
    """REST-frame log grid shared by every stellar/gas template of a run.

    Step = galaxy velscale / velscale_ratio; it covers the galaxy range
    extended by ``template_margin`` (fraction) on each side.
    """

    def __init__(self, spectra, cfg):
        self.velscale_ratio = int(cfg["spectra"]["velscale_ratio"])
        self.velscale = spectra.velscale / self.velscale_ratio
        m = cfg["spectra"]["template_margin"]
        self.ln_lam, self.edges = log_grid(spectra.lam[0] * (1 - m), spectra.lam[-1] * (1 + m),
                                           self.velscale)
        self.lam = np.exp(self.ln_lam)
        self._lam_gal, self._fwhm_gal = spectra.lam, spectra.fwhm_rest

    def fwhm_gal(self, lam_rest):
        """Galaxy LSF FWHM [A] in the rest frame (constant beyond the galaxy range)."""
        return np.interp(lam_rest, self._lam_gal, self._fwhm_gal)

    def vsyst(self, ln_lam_gal0):
        return C_KMS * (self.ln_lam[0] - ln_lam_gal0)

    def from_linear(self, lam, spectra, fwhm_tem):
        """Convolve linear-lambda templates to the galaxy LSF and rebin onto this grid.

        ``spectra``: (n_lam, n_templates); ``fwhm_tem``: scalar or (n_lam,) [A].
        """
        lam = np.asarray(lam, float)
        sel = (lam > self.edges[0] * 0.98) & (lam < self.edges[-1] * 1.02)
        lam, spectra = lam[sel], np.asarray(spectra, float)[sel]
        if lam[0] > self.edges[0] or lam[-1] < self.edges[-1]:
            raise ValueError(f"Templates cover {lam[0]:.0f}-{lam[-1]:.0f} A but the grid needs "
                             f"{self.edges[0]:.0f}-{self.edges[-1]:.0f} A (reduce "
                             "spectra.template_margin or spectra.lam_range)")
        fwhm_tem = np.broadcast_to(np.asarray(fwhm_tem, float) if np.ndim(fwhm_tem) == 0
                                   else np.asarray(fwhm_tem, float)[sel], lam.shape)
        diff2 = (self.fwhm_gal(lam) ** 2 - fwhm_tem**2).clip(0)
        sigma = np.sqrt(diff2) / np.sqrt(4 * np.log(4))
        if np.any(sigma > 0):
            spectra = ppxf_util.varsmooth(lam, spectra, sigma)
        return rebin(lam, spectra, self.edges)


@dataclass
class TemplateSet:
    """Templates of one library on the TemplateGrid.

    ``templates``: (n_pix_temp, n). ``meta``: per-template arrays (age, metal,
    mass, flux_norm, ...). ``grid_shape``: (n_ages, n_metals) when the set is a
    regular SSP grid, ordered age-major so ``reg_dim`` works in pPXF.
    """
    name: str
    kind: str
    templates: np.ndarray
    labels: list
    meta: dict = field(default_factory=dict)
    grid_shape: tuple = None
    lines: list = None          # gas only: line dicts (see gas.py)

    @property
    def n(self):
        return self.templates.shape[1]

    def subset(self, idx):
        idx = np.asarray(idx)
        meta = {k: np.asarray(v)[idx] for k, v in self.meta.items()}
        return TemplateSet(self.name, self.kind, self.templates[:, idx],
                           [self.labels[i] for i in idx], meta, None, self.lines)
