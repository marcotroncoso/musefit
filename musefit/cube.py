"""Reading MUSE cubes (DATA/STAT) and co-adding spaxels into bins."""
import numpy as np
import scipy.sparse as sp
from astropy.io import fits
from astropy.wcs import WCS

from .util import log, ccm89


class MuseCube:
    """Lazy access to a MUSE cube. Spaxel arrays are flattened as ``iy * nx + ix``
    over the (optionally cropped) field."""

    def __init__(self, cfg_data):
        self.cfg = cfg_data
        self.path = cfg_data["cube"]
        self.hdul = fits.open(self.path, memmap=True)
        self.ext_data, self.ext_stat = cfg_data["ext_data"], cfg_data["ext_stat"]
        self.primary_header = self.hdul[0].header
        h = self.header = self.hdul[self.ext_data].header
        nz = h["NAXIS3"]
        step = h.get("CD3_3", h.get("CDELT3"))
        self.lam = h["CRVAL3"] + (np.arange(nz) + 1 - h["CRPIX3"]) * step   # OBSERVED, air
        self.dlam = step
        self.bunit = h.get("BUNIT", "")
        self.wcs2d = WCS(h).celestial

        ny_full, nx_full = h["NAXIS2"], h["NAXIS1"]
        crop = cfg_data.get("crop")
        if crop:
            x0, x1, y0, y1 = crop
        else:
            x0, x1, y0, y1 = 0, nx_full, 0, ny_full
        self.xslice, self.yslice = slice(x0, x1), slice(y0, y1)
        self.x0, self.y0 = x0, y0
        self.ny, self.nx = y1 - y0, x1 - x0
        self.full_shape = (ny_full, nx_full)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        self.x, self.y = xx.ravel(), yy.ravel()   # full-cube pixel coordinates (0-based)

        ebv = cfg_data.get("ebv", 0.0) or 0.0
        rv = cfg_data.get("rv", 3.1)
        law = cfg_data.get("ext_law", "ccm89")
        self.dered = 10 ** (0.4 * ebv * rv * ccm89(self.lam, rv, law)) if ebv else None   # Galactic
        self.sky_subtracted = self._sky_flag()
        if self.sky_subtracted is not None:
            log.info(f"Cube sky subtraction according to header: {self.sky_subtracted}")

    def _sky_flag(self):
        """True/False if the muse_scipost sky method can be read from the header, else None."""
        h = self.primary_header
        for k, v in h.items():
            if k.startswith("ESO PRO REC") and k.endswith("NAME") and v == "skymethod":
                val = h.get(k.replace("NAME", "VALUE"))
                return str(val).lower() != "none"
        if "ESO QC SKY_YN" in h:
            return h["ESO QC SKY_YN"] == "Y"
        return None

    def slab(self, k0, k1, ext="data"):
        """Channels [k0:k1] as (k, nspax) float64 (dereddened if ebv given)."""
        e = self.ext_data if ext == "data" else self.ext_stat
        arr = np.asarray(self.hdul[e].section[k0:k1, self.yslice, self.xslice], dtype=float)
        arr = arr.reshape(k1 - k0, -1)
        if self.dered is not None:
            f = self.dered[k0:k1, None]
            arr = arr * (f if ext == "data" else f**2)
        return arr

    def channel_range(self, lam_lo, lam_hi):
        k = np.flatnonzero((self.lam >= lam_lo) & (self.lam <= lam_hi))
        if k.size == 0:
            raise ValueError(f"No cube channels in [{lam_lo}, {lam_hi}] A (cube covers "
                             f"{self.lam[0]:.1f}-{self.lam[-1]:.1f})")
        return k[0], k[-1] + 1

    @np.errstate(all="ignore")
    def snr_map(self, window_obs, sky_level=None):
        """Per-spaxel signal, noise in an OBSERVED window (median over channels).

        ``sky_level``: optional per-channel sky (same units as cube, per spaxel)
        removed from the signal, for SNR estimates on non-sky-subtracted cubes.
        """
        k0, k1 = self.channel_range(*window_obs)
        d = self.slab(k0, k1)
        v = self.slab(k0, k1, "stat")
        if sky_level is not None:
            d = d - sky_level[k0:k1, None]
        signal = np.nanmedian(d, axis=0)
        noise = np.sqrt(np.nanmedian(np.where(v > 0, v, np.nan), axis=0))
        return signal, noise

    def coadd(self, bin_of_spaxel, nbins, k0, k1, chunk=200, min_valid_frac=0.8):
        """Sum DATA and STAT over the spaxels of each bin, channels [k0:k1].

        Returns spec, var, valid with shape (k1-k0, nbins); ``valid`` is False
        where fewer than ``min_valid_frac`` of the bin's spaxels are finite.
        Bins are summed with a sparse matrix so arbitrarily large cubes stream
        through memory in chunks of channels.
        """
        use = bin_of_spaxel >= 0
        cols = np.flatnonzero(use)
        A = sp.csr_matrix((np.ones(cols.size), (bin_of_spaxel[use], cols)),
                          shape=(nbins, bin_of_spaxel.size))
        nspax = np.asarray(A.sum(1)).ravel()
        spec = np.empty((k1 - k0, nbins))
        var = np.empty_like(spec)
        nvalid = np.empty_like(spec)
        for a in range(k0, k1, chunk):
            b = min(a + chunk, k1)
            d, v = self.slab(a, b), self.slab(a, b, "stat")
            ok = np.isfinite(d) & np.isfinite(v) & (v > 0)
            spec[a - k0:b - k0] = (A @ np.where(ok, d, 0).T).T
            var[a - k0:b - k0] = (A @ np.where(ok, v, 0).T).T
            nvalid[a - k0:b - k0] = (A @ ok.T.astype(float)).T
        frac = nvalid / np.maximum(nspax, 1)
        valid = frac >= min_valid_frac
        # rescale partially covered channels to the full bin area
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.where(nvalid > 0, nspax / nvalid, 0)
        return spec * scale, var * scale**2, valid

    def close(self):
        self.hdul.close()


def read_sky_spectrum(path):
    """Read a 1D sky spectrum: MUSE SKY_SPECTRUM / SKY_CONTINUUM table, 1D image or 2-col ASCII.

    Returns (lam [A], flux, var or None, header).
    """
    p = str(path)
    if p.endswith((".txt", ".dat", ".ascii", ".csv")):
        arr = np.loadtxt(p, delimiter="," if p.endswith(".csv") else None)
        return arr[:, 0], arr[:, 1], (arr[:, 2] ** 2 if arr.shape[1] > 2 else None), fits.Header()
    with fits.open(p) as h:
        for e in h:
            if isinstance(e, fits.BinTableHDU):
                names = [n.lower() for n in e.columns.names]
                d = e.data
                lam = np.array(d[e.columns.names[names.index("lambda")]], dtype=float)
                fcol = "data" if "data" in names else ("flux" if "flux" in names else names[1])
                flux = np.array(d[e.columns.names[names.index(fcol)]], dtype=float)
                var = (np.array(d[e.columns.names[names.index("stat")]], dtype=float)
                       if "stat" in names else None)
                hdr = h[0].header.copy()
                hdr.update(e.header)
                return lam, flux, var, hdr
            if e.data is not None and e.data.ndim == 1:
                hh = e.header
                n = hh["NAXIS1"]
                step = hh.get("CD1_1", hh.get("CDELT1"))
                lam = hh["CRVAL1"] + (np.arange(n) + 1 - hh.get("CRPIX1", 1)) * step
                return lam, np.array(e.data, dtype=float), None, hh
    raise ValueError(f"Cannot read a 1D spectrum from {p}")
