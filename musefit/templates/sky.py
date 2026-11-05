"""Sky templates from MUSE calibration products (SKY_SPECTRUM, SKY_CONTINUUM, SKY_LINES).

Library config keys
-------------------
type    sky
files   list of globs (SKY_SPECTRUM files, or any 1D spectra: FITS table with
        ``lambda``+``data``/``flux`` columns, 1D FITS image, or ASCII lam/flux)
labels  optional: how to name candidates: ``path`` (default, last 3 path parts) or ``stem``

Sky spectra are in the OBSERVED frame and already contain the instrumental
LSF, so they are only rebinned (flux conserving) onto the galaxy pixels and
passed to pPXF via ``sky=`` (never shifted or broadened by the LOSVD).
"""
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..cube import read_sky_spectrum
from ..util import gaussian_pixel_integrated, log


class SkyLibrary:
    def __init__(self, name, cfg):
        self.name = name
        files = []
        for pat in (cfg["files"] if isinstance(cfg["files"], list) else [cfg["files"]]):
            hits = sorted(glob.glob(pat))
            if not hits:
                log.warning(f"Sky library '{name}': no files match {pat}")
            files += [h for h in hits if h not in files]
        if not files:
            raise FileNotFoundError(f"Sky library '{name}' is empty")
        self.files = files
        self.labels = ["/".join(Path(f).parts[-4:]) if cfg.get("labels", "path") == "path"
                       else Path(f).stem for f in files]
        self._raw = [read_sky_spectrum(f)[:2] for f in files]
        log.info(f"Sky library '{name}': {len(files)} candidate spectra")

    @property
    def n(self):
        return len(self.files)

    # Every method returns (templates on the log pixels, the same templates on the cube's
    # linear grid, labels). Both share one normalisation, so the fitted weights rebuild the
    # sky exactly on the native grid for the output cubes. ``rs`` is a BinnedSpectra.resampler.

    def spectra(self, rs):
        """Candidates resampled like the data, each normalised to median 1 on the log pixels."""
        lin = np.column_stack([rs.lin(l, f) for l, f in self._raw])
        out = rs.W @ lin
        med = np.median(np.abs(out), axis=0)
        med = np.where(med > 0, med, 1)
        return out / med, lin / med, list(self.labels)

    def components(self, ref, rs, lsf, min_line_frac=1e-3):
        """Continuum + one template per SKY_LINES group of candidate ``ref``.

        Looks for SKY_CONTINUUM_* and SKY_LINES_* next to the SKY_SPECTRUM file.
        """
        f = Path(self.files[ref])
        cont_f = f.with_name(f.name.replace("SKY_SPECTRUM", "SKY_CONTINUUM"))
        lines_f = f.with_name(f.name.replace("SKY_SPECTRUM", "SKY_LINES"))
        if not (cont_f.exists() and lines_f.exists()):
            raise FileNotFoundError(f"components mode needs {cont_f.name} and {lines_f.name}")
        lam_c, flux_c, _, _ = read_sky_spectrum(cont_f)
        temps, labels = [rs.lin(lam_c, flux_c)], ["continuum"]
        lo, hi = rs.lam_range
        fine_edges = np.arange(lo - 20, hi + 20, 0.1)
        fine = 0.5 * (fine_edges[1:] + fine_edges[:-1])
        with fits.open(lines_f) as h:
            d = h[1].data
            lam_l, flux_l, grp = (np.asarray(d["lambda"], float), np.asarray(d["flux"], float),
                                  np.asarray(d["group"], int))
        inside = (lam_l > lo) & (lam_l < hi)
        fmax = flux_l[inside].max() if inside.any() else 0
        for g in np.unique(grp[inside]):
            w = inside & (grp == g) & (flux_l > min_line_frac * fmax)
            if not w.any():
                continue
            t = np.zeros(fine.size)
            for lam0, fl in zip(lam_l[w], flux_l[w]):
                t += fl * gaussian_pixel_integrated(fine_edges, lam0, lsf(lam0) / 2.3548)
            temps.append(rs.lin(fine, t))
            labels.append(f"lines_g{g}")
        lin = np.column_stack(temps)
        out = rs.W @ lin
        mx = np.max(np.abs(out), axis=0)
        mx = np.where(mx > 0, mx, 1)
        return out / mx, lin / mx, labels

    def pca(self, rs, ncomp):
        """Mean sky and +/- the first ``ncomp`` principal components (pPXF sky weights are >= 0)."""
        s, s_lin, _ = self.spectra(rs)
        mean, mean_lin = s.mean(1), s_lin.mean(1)
        _, sv, vt = np.linalg.svd(s - mean[:, None], full_matrices=False)
        ncomp = min(ncomp, vt.shape[0])
        proj = vt[:ncomp].T / np.sqrt(s.shape[1])          # same linear combination on both grids
        pcs, pcs_lin = (s - mean[:, None]) @ proj, (s_lin - mean_lin[:, None]) @ proj

        def pm(m, p):
            return np.column_stack([m] + [x for k in range(ncomp) for x in (p[:, k], -p[:, k])])
        labels = ["mean"] + [f"{sgn}PC{k + 1}" for k in range(ncomp) for sgn in "+-"]
        return pm(mean, pcs), pm(mean_lin, pcs_lin), labels
