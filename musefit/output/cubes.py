"""Model cubes on the native MUSE grid: sky model, sky-subtracted data, best fit, residuals...

Each bin model (sum over the bin's spaxels, log grid) is rebinned back to the
cube's linear wavelength grid and divided by the number of spaxels in the bin,
which is exact for a spatially uniform sky. Channels outside the fitted range are NaN.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..config import load_config
from ..cube import MuseCube
from ..util import edges_from_centres, log, rebin

KINDS = ("sky", "skysub", "bestfit", "residual", "gas", "stars", "gassub")


def write_cubes(run_dir, step, kinds=("sky", "skysub"), chunk=100):
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    cube = MuseCube(cfg["data"])
    with fits.open(run_dir / "bins.fits") as h:
        bin_id = np.asarray(h["SPAXELS"].data["BIN_ID"])
        nspax = np.asarray(h["BINS"].data["NSPAX"], float)
        norm = np.asarray(h["BINS"].data["NORM"], float)
    with fits.open(run_dir / "spectra.fits") as h:
        lam_log = np.asarray(h["LAM"].data["LAM_OBS"])
    sky_exact = None
    with fits.open(run_dir / "steps" / f"{step}.fits") as h:
        models = {k: np.asarray(h[k].data, float) for k in ("BESTFIT", "GAS_BESTFIT", "SKY_BESTFIT")}
        if "SKY_TEMPLATES_LIN" in h:
            # rebuild the sky directly on the cube channels from the fitted weights
            T = np.asarray(h["SKY_TEMPLATES_LIN"].data, float)            # (ncand, nlam)
            k0 = int(np.argmin(np.abs(cube.lam - h["SKY_TEMPLATES_LIN"].header["LAM0"])))
            w = np.nan_to_num(np.asarray(h["SKY_WEIGHTS"].data, float))   # (nbins, ncand)
            sky_exact = np.full((cube.lam.size, w.shape[0]), np.nan)
            sky_exact[k0:k0 + T.shape[1]] = (w @ T).T * norm[None, :]

    edges = edges_from_centres(cube.lam)
    lin = {k: rebin(lam_log, v.T, edges) / nspax[None, :]
           for k, v in models.items()}                     # (nlam_cube, nbins)
    if sky_exact is not None:
        # same channels as the fitted range, but without log->linear smoothing of the lines
        sky_exact[np.isnan(lin["SKY_BESTFIT"])] = np.nan
        lin["BESTFIT"] = lin["BESTFIT"] - lin["SKY_BESTFIT"] + sky_exact / nspax[None, :]
        lin["SKY_BESTFIT"] = sky_exact / nspax[None, :]
    comp = dict(sky=lin["SKY_BESTFIT"], bestfit=lin["BESTFIT"], gas=lin["GAS_BESTFIT"],
                stars=lin["BESTFIT"] - lin["GAS_BESTFIT"] - lin["SKY_BESTFIT"])

    out_files = []
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"cube kind must be one of {KINDS}")
        path = run_dir / "cubes" / f"{step}_{kind}.fits"
        path.parent.mkdir(exist_ok=True)
        fits.PrimaryHDU(header=cube.primary_header).writeto(path, overwrite=True)
        hdr = cube.header.copy()
        hdr["EXTNAME"] = "DATA"
        hdr["MFSTEP"] = step
        hdr["MFKIND"] = kind
        s = fits.StreamingHDU(str(path), hdr)
        use = bin_id >= 0
        for k0 in range(0, cube.lam.size, chunk):
            k1 = min(k0 + chunk, cube.lam.size)
            plane = np.full((k1 - k0, *cube.full_shape), np.nan, np.float32)
            model = np.full((k1 - k0, bin_id.size), np.nan)
            base = {"skysub": "sky", "residual": "bestfit", "gassub": "gas"}.get(kind, kind)
            model[:, use] = comp[base][k0:k1][:, bin_id[use]]
            if cube.dered is not None:      # models live in Galactic-dereddened units
                model /= cube.dered[k0:k1, None]
            if kind in ("skysub", "residual", "gassub"):
                data = np.asarray(cube.hdul[cube.ext_data].section[k0:k1, cube.yslice, cube.xslice],
                                  float).reshape(k1 - k0, -1)
                model = data - model
            plane[:, cube.y, cube.x] = model
            s.write(plane)
        s.close()
        log.info(f"wrote {path}")
        out_files.append(path)
    cube.close()
    return out_files
