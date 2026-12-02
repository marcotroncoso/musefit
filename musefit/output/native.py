"""Native run folder.

run_dir/
  config.yaml            copy of the resolved configuration
  musefit.log
  bins.fits              SPAXELS / BINS tables, BIN_MAP image (with WCS)
  spectra.fits           binned log spectra (cube units), errors, wavelength grid
  steps/<step>.fits      RESULTS table (one row per bin) + WEIGHTS, SKY_*, BESTFIT,
                         GAS_BESTFIT, SKY_BESTFIT, GOODPIX images, TEMPLATES table
  maps/<step>_maps.fits  one 2D image per numeric RESULTS column
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

PARAMS = ["V", "SIGMA", "H3", "H4", "H5", "H6"]


def write_bins(run_dir, cube, bins, spectra):
    n = cube.x.size
    full_id = cube.y * cube.full_shape[1] + cube.x
    spax = Table(dict(ID=full_id, X=cube.x, Y=cube.y, BIN_ID=bins["bin_id"],
                      SIGNAL=bins["signal"], NOISE=bins["noise"], SNR=bins["snr"]))
    b = Table(dict(BIN_ID=np.arange(bins["nbins"]), XBIN=bins["xbin"], YBIN=bins["ybin"],
                   SNRBIN=bins["snrbin"], NSPAX=bins["nspax"], NORM=spectra.norm,
                   BIN_ID_FILE=bins.get("orig_bin", np.arange(bins["nbins"]))))
    hdr = cube.wcs2d.to_header()
    hdr["REDSHIFT"] = spectra.z
    hdu = fits.HDUList([fits.PrimaryHDU(header=hdr),
                        fits.BinTableHDU(spax, name="SPAXELS"),
                        fits.BinTableHDU(b, name="BINS"),
                        fits.ImageHDU(bin_map(cube, bins["bin_id"]), header=hdr, name="BIN_MAP")])
    hdu.writeto(Path(run_dir) / "bins.fits", overwrite=True)
    assert n == bins["bin_id"].size


def write_spaxel_step(run_dir, plan, cols, spectra, cube):
    """RESULTS of a per_spaxel step (one row per spaxel: ID, X, Y, BIN_ID of its bin) + maps."""
    tab = Table(cols)
    hdr = fits.Header()
    hdr["STEP"] = plan.name
    hdr["STEPTYPE"] = plan.type
    hdr["PERSPAX"] = (True, "one row per spaxel; X, Y are cube pixels")
    hdr["REDSHIFT"] = spectra.z
    hdr["VSYS"] = (299792.458 * np.log1p(spectra.z), "V columns are relative to this [km/s]")
    steps = Path(run_dir) / "steps"
    steps.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(header=hdr), fits.BinTableHDU(tab, name="RESULTS")]).writeto(
        steps / f"{plan.name}.fits", overwrite=True)
    h2 = cube.wcs2d.to_header()
    maps = Path(run_dir) / "maps"
    maps.mkdir(exist_ok=True)
    hl = [fits.PrimaryHDU(header=h2)]
    iy, ix = np.asarray(tab["Y"], int), np.asarray(tab["X"], int)
    for name in tab.colnames:
        if name in ("ID", "X", "Y"):
            continue
        img = np.full(cube.full_shape, np.nan, np.float32)
        img[iy, ix] = np.asarray(tab[name], float)
        hl.append(fits.ImageHDU(img, header=h2, name=name[:68]))
    fits.HDUList(hl).writeto(maps / f"{plan.name}_maps.fits", overwrite=True)
    return tab


def bin_map(cube, bin_id):
    img = np.full(cube.full_shape, -1, dtype=np.int32)
    img[cube.y, cube.x] = bin_id
    return img


def write_spectra(run_dir, spectra):
    lam = Table(dict(LAM_REST=spectra.lam, LAM_OBS=spectra.lam_obs, FWHM_REST=spectra.fwhm_rest))
    h = fits.Header()
    h["VELSCALE"] = spectra.velscale
    h["REDSHIFT"] = spectra.z
    fits.HDUList([fits.PrimaryHDU(header=h),
                  fits.ImageHDU((spectra.galaxy * spectra.norm).T.astype(np.float32), name="SPEC"),
                  fits.ImageHDU((spectra.noise * spectra.norm).T.astype(np.float32), name="ESPEC"),
                  fits.ImageHDU(spectra.valid.T.astype(np.uint8), name="VALID"),
                  fits.BinTableHDU(lam, name="LAM")]).writeto(Path(run_dir) / "spectra.fits",
                                                               overwrite=True)


def flatten(res):
    """Scalar columns of one bin/step result."""
    row = {"OK": bool(res.get("ok", False))}
    if not res.get("ok"):
        return row
    row["CHI2"] = res.get("chi2", np.nan)
    for lab, sol in res.get("kin", {}).items():
        for i, v in enumerate(sol):
            row[f"{lab}.{PARAMS[i]}"] = v
            row[f"{lab}.{PARAMS[i]}_ERR"] = res["kin_err"][lab][i]
    sky = res.get("sky") or {}
    if res.get("sky_weights") is not None and len(res["sky_weights"]):
        row["SKY_ID"] = int(sky.get("id", -1))
        row["SKY_WEIGHT"] = float(np.sum(res["sky_weights"]))
        if "dchi2" in sky:
            row["SKY_DCHI2"] = sky["dchi2"]
    for k in ("reddening", "gas_reddening"):
        if k in res:
            row[k.upper()] = res[k]
    for line, d in (res.get("gas") or {}).items():
        for k, v in d.items():
            row[f"{line}.{k}"] = v
    for k, v in (res.get("pops") or {}).items():
        row[k] = v
    for k, v in (res.get("indices") or {}).items():
        row[k] = v
    up = lambda k: k.upper() if k in ("reddening", "gas_reddening") else k   # noqa: E731
    for k, v in (res.get("mc") or {}).items():
        row[f"{up(k)}_MCERR"] = v
    for k, v in (res.get("mc_mean") or {}).items():
        row[f"{up(k)}_MCMEAN"] = v
    return row


def write_step(run_dir, plan, results, spectra, cube, bins):
    """``results``: list (per bin) of this step's result dicts."""
    nb = len(results)
    rows = [flatten(r) for r in results]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    cols = {"BIN_ID": np.arange(nb)}
    for k in keys:
        if k == "OK":
            cols[k] = np.array([r.get(k, False) for r in rows])
        elif k == "SKY_ID":
            cols[k] = np.array([r.get(k, -1) for r in rows], dtype=np.int32)
        else:
            cols[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    tab = Table(cols)
    errs = Table(dict(BIN_ID=[j for j, r in enumerate(results) if not r.get("ok")],
                      ERROR=[r.get("error", "")[:200] for r in results if not r.get("ok")]))

    hdr = fits.Header()
    hdr["STEP"] = plan.name
    hdr["STEPTYPE"] = plan.type
    hdr["REDSHIFT"] = spectra.z
    hdr["VSYS"] = (299792.458 * np.log1p(spectra.z), "V columns are relative to this [km/s]")
    hl = [fits.PrimaryHDU(header=hdr), fits.BinTableHDU(tab, name="RESULTS"),
          fits.BinTableHDU(errs, name="ERRORS")]

    if plan.type == "ppxf":
        norm = spectra.norm[:, None]

        def stack(key, n, dtype=np.float32):
            out = np.full((nb, n), np.nan, dtype=dtype)
            for j, r in enumerate(results):
                if r.get("ok") and r.get(key) is not None and len(r[key]) == n:
                    out[j] = r[key]
            return out

        npix = spectra.npix
        ntemp = plan.templates.shape[1]
        hl.append(fits.ImageHDU(stack("weights", ntemp), name="WEIGHTS"))
        hl.append(fits.BinTableHDU(Table(dict(NAME=plan.template_names,
                                              COMPONENT=[plan.comps[c]["label"] for c in plan.component])),
                                   name="TEMPLATES"))
        for key in ("bestfit", "gas_bestfit", "sky_bestfit"):
            hl.append(fits.ImageHDU((stack(key, npix) * norm).astype(np.float32), name=key.upper()))
        gp = np.zeros((nb, npix), np.uint8)
        for j, r in enumerate(results):
            if r.get("ok"):
                gp[j] = r["goodpix"]
        hl.append(fits.ImageHDU(gp, name="GOODPIX"))
        if plan.sky_labels:
            nsky = len(plan.sky_labels)
            hl.append(fits.ImageHDU(stack("sky_weights", nsky), name="SKY_WEIGHTS"))
            cand = dict(LABEL=plan.sky_labels)
            if plan.sky_mode in ("single", "combination", "assigned"):
                cand["FILE"] = plan.sky_lib.files
            hl.append(fits.BinTableHDU(Table(cand), name="SKY_CANDIDATES"))
            if plan.sky_matrix_lin is not None:     # exact sky model on the cube channels
                h = fits.Header()
                h["LAM0"] = (float(plan.resample.lam_cube[0]), "first cube channel [A]")
                hl.append(fits.ImageHDU(plan.sky_matrix_lin.T.astype(np.float32), h,
                                        name="SKY_TEMPLATES_LIN"))
            if plan.sky_mode == "single":
                ch = np.full((nb, nsky), np.nan, np.float32)
                for j, r in enumerate(results):
                    if r.get("ok"):
                        ch[j] = r["sky"]["chi2"]
                hl.append(fits.ImageHDU(ch, name="SKY_CHI2"))
    steps = Path(run_dir) / "steps"
    steps.mkdir(exist_ok=True)
    fits.HDUList(hl).writeto(steps / f"{plan.name}.fits", overwrite=True)
    write_maps(run_dir, plan.name, tab, cube, bins)
    return tab


def write_maps(run_dir, step, tab, cube, bins):
    hdr = cube.wcs2d.to_header()
    maps = Path(run_dir) / "maps"
    maps.mkdir(exist_ok=True)
    hl = [fits.PrimaryHDU(header=hdr),
          fits.ImageHDU(bin_map(cube, bins["bin_id"]), header=hdr, name="BIN_ID")]
    bid = bins["bin_id"]
    for name in tab.colnames:
        if name in ("BIN_ID",):
            continue
        col = np.asarray(tab[name], dtype=float)
        img = np.full(cube.full_shape, np.nan, np.float32)
        img[cube.y, cube.x] = np.where(bid >= 0, col[np.clip(bid, 0, None)], np.nan)
        hl.append(fits.ImageHDU(img, header=hdr, name=name[:68]))
    fits.HDUList(hl).writeto(maps / f"{step}_maps.fits", overwrite=True)
