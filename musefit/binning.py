"""Spatial binning: Voronoi, from an existing bin map, per spaxel, or one integrated bin."""
import numpy as np
from astropy.io import fits

from .cube import read_sky_spectrum
from .util import log, rebin, edges_from_centres


def compute_bins(cube, cfg):
    """Return a dict with per-spaxel arrays (signal, noise, snr, bin_id) and per-bin arrays."""
    bcfg = cfg["binning"]
    z = cfg["data"]["redshift"]
    window_obs = np.asarray(bcfg["snr_window"], dtype=float) * (1 + z)

    sky_level = None
    if bcfg.get("sky_for_snr"):
        lam_s, f_s, _, _ = read_sky_spectrum(bcfg["sky_for_snr"])
        sky_level = rebin(lam_s, f_s, edges_from_centres(cube.lam), fill=0.0)
        log.info(f"SNR computed after removing sky {bcfg['sky_for_snr']}")
    signal, noise = cube.snr_map(window_obs, sky_level)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = signal / noise

    good = np.isfinite(snr) & (noise > 0)
    if cfg["data"].get("spaxel_mask"):
        m = fits.getdata(cfg["data"]["spaxel_mask"])[cube.yslice, cube.xslice].ravel()
        good &= m == 0
    valid = good.copy()             # has data (and not masked)
    good &= snr >= bcfg["min_snr"]
    log.info(f"{good.sum()} / {good.size} spaxels pass min_snr={bcfg['min_snr']}")

    method = bcfg["method"]
    bin_id = np.full(snr.size, -1, dtype=int)
    if method == "spaxel":
        bin_id[good] = np.arange(good.sum())
    elif method == "integrated":
        bin_id[good] = 0
    elif method == "voronoi":
        import warnings
        warnings.filterwarnings("ignore", message=".*VorBin is deprecated.*")
        from vorbin.voronoi_2d_binning import voronoi_2d_binning
        xs, ys = cube.x[good].astype(float), cube.y[good].astype(float)
        if (snr[good] >= bcfg["target_snr"]).all():
            bin_id[good] = np.arange(good.sum())
        else:
            res = voronoi_2d_binning(xs, ys, np.clip(signal[good], 1e-30, None), noise[good],
                                     bcfg["target_snr"], plot=False, quiet=True, pixelsize=1)
            bin_id[good] = res[0]
    elif method == "from_file":
        bin_id = _bins_from_file(bcfg, cube)
        orig_id = bin_id.copy()
        bin_id[~(good if bcfg.get("apply_min_snr", False) else valid)] = -1
    if method != "from_file":
        orig_id = bin_id
    bin_id = _compact(bin_id)
    orig_bin = np.full(bin_id.max() + 1, -1, dtype=int)
    orig_bin[bin_id[bin_id >= 0]] = orig_id[bin_id >= 0]     # old BIN_ID of each new bin

    nbins = bin_id.max() + 1
    nspax = np.bincount(bin_id[bin_id >= 0], minlength=nbins)
    w = np.clip(signal, 0, None)
    w = np.where(np.isfinite(w), w, 0)
    sel = bin_id >= 0
    sumw = np.bincount(bin_id[sel], weights=w[sel], minlength=nbins)
    sumw = np.where(sumw > 0, sumw, 1)
    xbin = np.bincount(bin_id[sel], weights=(w * cube.x)[sel], minlength=nbins) / sumw
    ybin = np.bincount(bin_id[sel], weights=(w * cube.y)[sel], minlength=nbins) / sumw
    s_bin = np.bincount(bin_id[sel], weights=np.nan_to_num(signal)[sel], minlength=nbins)
    n_bin = np.sqrt(np.bincount(bin_id[sel], weights=np.nan_to_num(noise)[sel] ** 2, minlength=nbins))
    log.info(f"Binning '{method}': {nbins} bins")
    return dict(signal=signal, noise=noise, snr=snr, bin_id=bin_id, nbins=nbins,
                nspax=nspax, orig_bin=orig_bin, xbin=xbin, ybin=ybin, snrbin=s_bin / np.where(n_bin > 0, n_bin, np.inf))


def read_bin_map(path):
    """Read an old binning as (2D BIN_ID image, celestial WCS or None). Accepts:

    - TardisPipeline ``<ROOT>_binning_map.fits`` or any 2D BIN_ID image (any extension)
    - musefit ``bins.fits`` (``BIN_MAP`` extension)
    - GIST/TardisPipeline ``<ROOT>_table.fits`` (X/Y in arcsec from pixel 0, CD/CRPIX in header)
    """
    from astropy.wcs import WCS
    with fits.open(str(path)) as hl:
        h = []
        for k in range(1000):            # some Tardis maps have garbage after the first HDU
            try:
                e = hl[k]
                _ = e.data            # load now: a failed read of the next HDU closes the file
                h.append(e)
            except (IndexError, OSError, UnicodeDecodeError):
                break
        images = [e for e in h if e.is_image and e.data is not None and e.data.ndim == 2]
        named = [e for e in images if e.name in ("BIN_MAP", "BIN_ID", "BINNING_MAP")]
        if named or images:
            e = (named or images)[0]
            img = np.nan_to_num(np.asarray(e.data, dtype=float), nan=-1).astype(int)
            wcs = WCS(e.header).celestial if "CTYPE1" in e.header else None
            return img, wcs
        for e in h:
            if isinstance(e, fits.BinTableHDU) and {"BIN_ID", "X", "Y"} <= set(e.columns.names):
                d, hd = e.data, e.header
                pix = abs(hd.get("CD1_1", hd.get("CDELT1", 0.2 / 3600))) * 3600
                j = np.rint(np.asarray(d["X"]) / pix).astype(int)
                i = np.rint(np.asarray(d["Y"]) / pix).astype(int)
                img = np.full((i.max() + 1, j.max() + 1), -1, dtype=int)
                img[i, j] = np.asarray(d["BIN_ID"], dtype=int)    # Tardis: <0 = outside
                wcs = None
                if "CRVAL1" in hd and "CRPIX1" in hd:
                    wcs = WCS(naxis=2)
                    wcs.wcs.ctype = [hd.get("CTYPE1", "RA---TAN"), hd.get("CTYPE2", "DEC--TAN")]
                    wcs.wcs.crval = [hd["CRVAL1"], hd["CRVAL2"]]
                    wcs.wcs.crpix = [hd["CRPIX1"], hd["CRPIX2"]]
                    wcs.wcs.cd = [[hd["CD1_1"], hd.get("CD1_2", 0.0)],
                                  [hd.get("CD2_1", 0.0), hd["CD2_2"]]]
                return img, wcs
    raise ValueError(f"No bin-map image or BIN_ID/X/Y table found in {path}")


def _bins_from_file(bcfg, cube):
    """Per-spaxel bin IDs of the (cropped) cube taken from an old binning.

    ``binning.match``: ``pixel`` (same grid as the full cube), ``wcs`` (nearest map pixel at
    each spaxel's sky position, e.g. a mosaic map on a single exposure) or ``auto`` (pixel
    if the shapes agree, else wcs). ``binning.shift: [dx, dy]`` adds a shift in map pixels.
    """
    img, wcs = read_bin_map(bcfg["path"])
    match = bcfg.get("match", "auto")
    if match == "auto":
        match = "pixel" if img.shape == cube.full_shape else "wcs"
    dx, dy = bcfg.get("shift") or (0.0, 0.0)
    if match == "pixel":
        if img.shape != cube.full_shape:
            raise ValueError(f"bin map shape {img.shape} != cube {cube.full_shape}; "
                             "use binning.match: wcs")
        ix, iy = np.rint(cube.x + dx).astype(int), np.rint(cube.y + dy).astype(int)
    elif match == "wcs":
        if wcs is None:
            raise ValueError(f"{bcfg['path']} has no WCS; cannot use binning.match: wcs")
        sc = cube.wcs2d.pixel_to_world(cube.x, cube.y)
        px, py = wcs.world_to_pixel(sc)
        ix, iy = np.rint(px + dx).astype(int), np.rint(py + dy).astype(int)
        s_map = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600
        s_cube = np.sqrt(abs(np.linalg.det(cube.wcs2d.pixel_scale_matrix))) * 3600
        if abs(s_map / s_cube - 1) > 0.01:
            log.warning(f"bin map pixel {s_map:.3f}\" != cube pixel {s_cube:.3f}\" "
                        "(nearest-pixel matching)")
    else:
        raise ValueError("binning.match must be auto | pixel | wcs")
    inside = (ix >= 0) & (ix < img.shape[1]) & (iy >= 0) & (iy < img.shape[0])
    bin_id = np.full(cube.x.size, -1, dtype=int)
    bin_id[inside] = img[iy[inside], ix[inside]]

    # coverage: fraction of each old bin's spaxels that fall on this cube
    ids, n_map = np.unique(img[img >= 0], return_counts=True)
    used, n_cube = np.unique(bin_id[bin_id >= 0], return_counts=True)
    frac = n_cube / n_map[np.searchsorted(ids, used)]
    log.info(f"Bin map {bcfg['path']} ({match}): {used.size}/{ids.size} old bins on this cube, "
             f"{(frac < 1).sum()} only partly covered")
    return bin_id


def _compact(bin_id):
    """Renumber bins 0..N-1 (negative = unused)."""
    out = np.full_like(bin_id, -1)
    pos = bin_id >= 0
    _, inv = np.unique(bin_id[pos], return_inverse=True)
    out[pos] = inv
    return out
