"""ESO SkyCalc (Cerro Paranal sky model) spectra for MUSE exposures.

Standalone on purpose: it only needs numpy, astropy and, to query ESO, ``skycalc_ipy``. It
does not import musefit, so it runs in any environment where skycalc_ipy is installed (e.g.
the ``musedr`` env) without installing musefit there:

    python /path/to/musefit/musefit/skycalc_models.py --out MODEL_DIR \
        [--grid pwv=1,2.5,5 --grid msolflux=80,130] [--set season=0] [--cache SKYCALC_CACHE] \
        EXPOSURE.fits [...]

Every exposure header gives RA, Dec, MJD-OBS (+EXPTIME/2) and the IWV (-> PWV). The ESO
almanac gives the airmass, moon geometry, solar flux and ecliptic coordinates at that time.
``--set`` overrides parameters and ``--grid`` adds variations (cartesian product): each
model is one candidate sky for musefit (library ``type: skycalc``).

Output: one FITS table per model, ``<exposure stem>[_<key><value>...].fits``, on a 0.3125 A
air-wavelength grid (4700-9400 A), NOT convolved by default (header SKYLSF='none'; musefit
applies its own LSF; ``--lsf udf10`` convolves here, as the notebook did), in
1e-20 erg/s/cm2/A per 0.2x0.2 arcsec spaxel. Columns:
    lam, trans, trans_ma, trans_o3, trans_rs, trans_ms,
    total, moon, stars, zodiacal, thermal, molecular_em, airglow_lines, airglow_cont
The SkyCalc parameters are stored in the header (``HIERARCH SKYCALC <KEY>``).
Same conventions as data/sky_test/ESO_sky_models/skycalc_test.ipynb, so the models saved by
that notebook can be read by musefit as well.
"""
if __name__ == "__main__":     # run as a script: keep musefit's own modules (util, config...) off sys.path
    import os as _os
    import sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import itertools
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

SPAXEL_AREA = 0.2 * 0.2              # arcsec^2 per MUSE WFM spaxel
MUSE_UNIT = 1e-20                    # erg/s/cm2/A
HC_ERG_A = 6.62607015e-27 * 2.99792458e18     # h*c [erg A]
MUSE_GRID = dict(wmin=470.0, wmax=940.0, wgrid_mode="fixed_wavelength_step", wdelta=0.03125,
                 vacair="air", lsf_type="none", observatory="paranal")
GRID_KEYS = {"wmin", "wmax", "wgrid_mode", "wdelta", "wres", "vacair", "lsf_type", "lsf_gauss_fwhm",
             "lsf_boxcar_fwhm", "ra", "dec", "mjd", "date"}
PWV_GRID = np.array([0.5, 1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10.0, 20.0])   # values the server accepts
COMPONENTS = {"flux": "total", "flux_sml": "moon", "flux_ssl": "stars", "flux_zl": "zodiacal",
              "flux_tie": "thermal", "flux_tme": "molecular_em", "flux_ael": "airglow_lines",
              "flux_arc": "airglow_cont"}
TRANS = ["trans", "trans_ma", "trans_o3", "trans_rs", "trans_ms"]


def snap_pwv(pwv):
    """Nearest PWV the ESO server accepts (other values fail with an IORegistryError)."""
    return float(PWV_GRID[np.argmin(np.abs(PWV_GRID - float(pwv)))])


def check_moon_geometry(airmass, moon_alt, moon_target_sep):
    """The server needs |z - z_moon| <= sep <= z + z_moon even when incl_moon='N'."""
    z = np.degrees(np.arccos(1.0 / airmass))
    zm = 90.0 - moon_alt
    if not (abs(z - zm) - 1e-6 <= moon_target_sep <= z + zm + 1e-6):
        raise ValueError(f"impossible moon geometry: airmass={airmass} (z={z:.1f} deg), moon_alt={moon_alt}, "
                         f"moon_target_sep={moon_target_sep} must be in [{abs(z - zm):.1f}, {min(z + zm, 180):.1f}]")


def muse_lsf_fwhm(lam):
    """MUSE WFM LSF FWHM [A] (Bacon+2017, UDF10)."""
    lam = np.asarray(lam, float)
    return 5.866e-8 * lam ** 2 - 9.187e-4 * lam + 6.040


def convolve_variable_gauss(lam, flux, fwhm):
    """Flux-conserving Gaussian convolution with a wavelength-dependent FWHM (constant step)."""
    from numpy.lib.stride_tricks import sliding_window_view
    dlam = np.median(np.diff(lam))
    sig = np.asarray(fwhm) / 2.354820045 / dlam
    n = int(np.ceil(5 * np.max(sig)))
    k = np.arange(-n, n + 1)
    kern = np.exp(-0.5 * (k[None, :] / sig[:, None]) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    win = sliding_window_view(np.pad(flux, n, mode="edge"), 2 * n + 1)
    return (win * kern).sum(axis=1)


def phot_to_muse(lam, f_phot):
    """ph/s/m2/um/arcsec2 -> 1e-20 erg/s/cm2/A per MUSE spaxel."""
    return f_phot * HC_ERG_A / lam * 1e-8 / MUSE_UNIT * SPAXEL_AREA


def _skycalc():
    try:
        from skycalc_ipy import SkyCalc
    except ImportError as err:
        raise ImportError("skycalc_ipy is not installed in this environment. Run this module with an "
                          "environment that has it (e.g. musedr), or pip install skycalc_ipy") from err
    return SkyCalc


def get_sky_model(params=None, lsf=True, **kwargs):
    """Query ESO SkyCalc on the MUSE grid -> Table (see module docstring). ``params`` (dict) and
    ``kwargs`` override SkyCalc parameters; grid keys in ``params`` are ignored."""
    import astropy.units as u
    SkyCalc = _skycalc()
    sc = SkyCalc()
    if params:
        sc.update({k: v for k, v in params.items() if k in sc.keys and k not in GRID_KEYS})
    sc.update(MUSE_GRID)
    sc.update(kwargs)
    sc["pwv"] = snap_pwv(sc["pwv"])
    check_moon_geometry(sc["airmass"], sc["moon_alt"], sc["moon_target_sep"])
    if not sc.validate_params():
        raise ValueError("invalid SkyCalc parameters (see the log above)")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = sc.get_sky_spectrum(return_type="tab-ext")
    except Exception as err:
        raise RuntimeError("ESO server did not return a spectrum: check the parameters (PWV grid, "
                           "moon geometry) and the internet connection") from err
    lam = raw["lam"].to(u.AA).value
    out = Table()
    out["lam"] = lam
    for c in TRANS:
        out[c] = np.asarray(raw[c].value, float)
    fwhm = muse_lsf_fwhm(lam)
    for col, name in COMPONENTS.items():
        f = phot_to_muse(lam, np.asarray(raw[col].value, float))
        out[name] = convolve_variable_gauss(lam, f, fwhm) if lsf else f
    out.meta.update({k: v for k, v in sc.values.items() if v is not None and k not in GRID_KEYS})
    return out


def header_to_params(hdr):
    """SkyCalc parameters for a MUSE exposure header (via the ESO almanac). Returns (params, info)."""
    SkyCalc = _skycalc()
    mjd_mid = float(hdr["MJD-OBS"]) + float(hdr.get("EXPTIME", 0.0)) / 2 / 86400
    sc = SkyCalc()
    sc.get_almanac_data(ra=float(hdr["RA"]), dec=float(hdr["DEC"]), mjd=mjd_mid, update_values=True)
    params = {k: sc[k] for k in sc.keys if k not in GRID_KEYS}
    iwv = [hdr[k] for k in ("HIERARCH ESO TEL AMBI IWV START", "HIERARCH ESO TEL AMBI IWV END") if k in hdr]
    iwv = float(np.mean(iwv)) if iwv else np.nan
    params["pwv"] = snap_pwv(iwv) if np.isfinite(iwv) else 3.5
    return params, dict(mjd_mid=mjd_mid, iwv=iwv)


def exposure_header(path):
    """Primary header merged with the first extension's (cubes/pixtables keep RA/MJD in the primary)."""
    with fits.open(path) as h:
        hdr = h[0].header.copy()
        if len(h) > 1 and "MJD-OBS" not in hdr:
            hdr.update(h[1].header)
    for k in ("RA", "DEC", "MJD-OBS"):
        if k not in hdr:
            raise KeyError(f"{path}: header has no {k}")
    return hdr


def _fmt(v):
    return f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v)


def grid_points(grid):
    """{key: [values]} -> list of dicts (cartesian product); [{}] when empty."""
    if not grid:
        return [{}]
    keys = sorted(grid)
    vals = [v if isinstance(v, (list, tuple)) else [v] for v in (grid[k] for k in keys)]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def model_label(path, point):
    """Candidate name: exposure file stem + one '_<key><value>' per grid parameter."""
    stem = Path(path).name
    for ext in (".fits.fz", ".fits.gz", ".fits"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    return stem + "".join(f"_{k}{_fmt(v)}" for k, v in sorted(point.items()))


def write_model(table, path, meta=None, lsf="none"):
    t = table.copy()
    t.meta = {}
    for k, v in table.meta.items():
        if isinstance(v, (str, int, float, bool, np.integer, np.floating)):
            t.meta[f"HIERARCH SKYCALC {k.upper()}"] = v
    t.meta.update(meta or {})
    t.meta["BUNIT"] = "1e-20 erg/s/cm2/A per spaxel"
    t.meta["SKYLSF"] = lsf          # 'none': not convolved (musefit applies the LSF itself)
    t.meta["COMMENT"] = ("ESO SkyCalc model (skycalc_ipy), air wavelengths, "
                         + ("no LSF" if lsf == "none" else "MUSE LSF (Bacon+2017)"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    t.write(path, overwrite=True)


def make_models(exposures, outdir, params=None, grid=None, overwrite=False, verbose=True, lsf="none"):
    """One model per exposure x grid point. Existing files are kept unless ``overwrite``.
    ``lsf``: 'none' (default; musefit convolves with its own, configurable LSF) or 'udf10'
    (convolved here with the Bacon+2017 MUSE LSF, as in the notebook).
    Returns the list of written/existing model paths."""
    outdir = Path(outdir)
    out = []
    for f in exposures:
        hdr = exposure_header(f)
        base = None
        for point in grid_points(grid):
            label = model_label(f, point)
            path = outdir / f"{label}.fits"
            out.append(path)
            if path.exists() and not overwrite:
                continue
            if base is None:
                base, info = header_to_params(hdr)
                base.update(params or {})
            p = {**base, **point}
            m = get_sky_model(p, lsf=(lsf != "none"))
            write_model(m, path, lsf=lsf, meta={"LABEL": label, "SOURCE": str(f), "MJD-OBS": hdr["MJD-OBS"],
                                       "OBJECT": hdr.get("OBJECT", ""), "DATE-OBS": hdr.get("DATE-OBS", "")})
            if verbose:
                print(f"{path.name}: airmass {p['airmass']:.3f}  moon_alt {p['moon_alt']:.1f}  "
                      f"msolflux {p['msolflux']}  pwv {snap_pwv(p['pwv'])}", flush=True)
    return out


def _parse_kv(items, multi):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        vals = []
        for x in v.split(","):
            try:
                vals.append(float(x))
            except ValueError:
                vals.append(x)
        out[k.strip()] = vals if multi else vals[0]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exposures", nargs="+", help="MUSE exposures (cube, pixtable or SKY_SPECTRUM) whose headers are used")
    ap.add_argument("--out", required=True, help="output directory for the model FITS files")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="override a SkyCalc parameter (repeat the flag for several)")
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2",
                    help="parameter variations, cartesian product (repeat the flag for several keys)")
    ap.add_argument("--cache", help="SKYCALC_IPY_CACHE_DIR (server responses are cached there)")
    ap.add_argument("--lsf", choices=["none", "udf10"], default="none",
                    help="'none' (default): unconvolved, musefit applies its LSF; 'udf10': convolve here")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.cache:
        os.environ["SKYCALC_IPY_CACHE_DIR"] = str(Path(a.cache).resolve())
    paths = make_models(a.exposures, a.out, _parse_kv(a.set, False), _parse_kv(a.grid, True), a.overwrite,
                        lsf=a.lsf)
    print(f"{len(paths)} models in {a.out}")


if __name__ == "__main__":
    sys.exit(main())
