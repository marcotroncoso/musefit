"""Export to TardisPipeline/GIST-style files so existing notebooks keep working.

Config::

    export:
      gist:
        prefix: NGC4254          # file prefix (default: run name)
        kin: kin4                # step -> _ppxf.fits, _ppxf-bestfit.fits
        emlines: gas             # step -> _emlines.fits, _ppxf-bestfit-emlines.fits
        sfh: sfh                 # step -> _ppxf_SFH.fits, _ppxf-bestfit-SFH.fits
        reddening: dust          # step whose A_V gives EBV_STARS = A_V / 4.05 (default: sfh)
        template_lum_unit: 1     # template flux unit in L_sun/A per M_sun (E-MILES: 1)
        V_absolute: false        # add c*ln(1+z) to velocities (GIST reports absolute V)

_MAPS.fits follows TardisPipeline (same extension names and units): line FLUX per spaxel,
line SIGMA = measured width (intrinsic (+) SIGMA_CORR, the instrumental sigma),
STELLAR_MASS_DENSITY in M_sun/pc^2, EBV_STARS = A_V / 4.05. *_ERR of the populations and
ERR_*_STARS need ``mc`` > 0 in that step (otherwise NaN / formal errors).

Differences to TardisPipeline: emission lines are fitted per BIN (not per spaxel);
X/Y in the _table are spaxel pixel coordinates.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from .reader import MusefitRun

C = 299792.458


def export_gist(run_dir, gcfg, redshift, run_name):
    r = MusefitRun(run_dir)
    out = Path(run_dir) / "gist"
    out.mkdir(exist_ok=True)
    pre = gcfg.get("prefix") or run_name
    voff = C * np.log1p(redshift) if gcfg.get("V_absolute", False) else 0.0
    sp, bins = r.spaxels, r.bins

    t = Table(dict(ID=sp["ID"], BIN_ID=sp["BIN_ID"], X=sp["X"], Y=sp["Y"], FLUX=sp["SIGNAL"],
                   SNR=sp["SNR"]))
    b = np.clip(np.asarray(sp["BIN_ID"]), 0, None)
    for k in ("XBIN", "YBIN", "SNRBIN", "NSPAX"):
        t[k] = np.where(sp["BIN_ID"] >= 0, np.asarray(bins[k])[b], np.nan)
    t.write(out / f"{pre}_table.fits", overwrite=True)

    with fits.open(Path(run_dir) / "spectra.fits") as h:
        spec, espec, lam = h["SPEC"].data, h["ESPEC"].data, h["LAM"].data
        cols = fits.ColDefs([fits.Column("SPEC", f"{spec.shape[1]}D", array=spec),
                             fits.Column("ESPEC", f"{spec.shape[1]}D", array=espec)])
        ll = fits.ColDefs([fits.Column("LOGLAM", "D", array=np.log(lam["LAM_REST"])),
                           fits.Column("LSF", "D", array=lam["FWHM_REST"])])
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="VOR_SPECTRA"),
                      fits.BinTableHDU.from_columns(ll, name="LOGLAM")]).writeto(
            out / f"{pre}_VorSpectra.fits", overwrite=True)

    maps = {}
    if gcfg.get("kin"):
        tab = r.table(gcfg["kin"])
        comp = _stars_label(tab)
        d = dict(BIN_ID=tab["BIN_ID"], CHI2=_col(tab, "CHI2"))
        for p in ("V", "SIGMA", "H3", "H4"):
            v, e = _col(tab, f"{comp}.{p}"), _col(tab, f"{comp}.{p}_ERR")
            mc = _col(tab, f"{comp}.{p}_MCERR") if f"{comp}.{p}_MCERR" in tab.colnames else e
            d[p] = v + (voff if p == "V" else 0)
            d[f"ERR_{p}"], d[f"FORM_ERR_{p}"] = mc, e
            maps[f"{p}_STARS"], maps[f"ERR_{p}_STARS"], maps[f"FORM_ERR_{p}_STARS"] = d[p], mc, e
        maps["CHI2_TOT"] = d["CHI2"]
        Table(d).write(out / f"{pre}_ppxf.fits", overwrite=True)
        _bestfit(r, gcfg["kin"], out / f"{pre}_ppxf-bestfit.fits", gas=False)

    if gcfg.get("emlines"):
        tab = r.table(gcfg["emlines"])
        comp = _stars_label(tab)
        spax = r.per_spaxel(gcfg["emlines"])        # TardisPipeline EMS_LINES=2
        if spax:
            iy, ix = np.asarray(tab["Y"], int), np.asarray(tab["X"], int)
            wrap = lambda v: ("spax", iy, ix, v)    # noqa: E731
            nspax = np.ones(len(tab))
        else:
            wrap = lambda v: v                      # noqa: E731
            nspax = np.asarray(r.bins["NSPAX"], float)
        d = dict(BIN_ID=tab["BIN_ID"], V_STARS2=_col(tab, f"{comp}.V", voff),
                 SIGMA_STARS2=_col(tab, f"{comp}.SIGMA"), CHI2_TOT=_col(tab, "CHI2"))
        if spax:
            d = dict(ID=tab["ID"], **d)
        maps["CHI2_TOT"] = wrap(d["CHI2_TOT"])
        for ln, q in _tardis_lines(r, tab, voff, nspax).items():
            for k, v in q.items():
                d[f"{ln}_{k}"] = v
                maps[f"{ln.upper()}_{k}"] = wrap(v)
        Table(d).write(out / f"{pre}_emlines.fits", overwrite=True)
        if not spax:
            _bestfit(r, gcfg["emlines"], out / f"{pre}_ppxf-bestfit-emlines.fits", gas=True)

    if gcfg.get("sfh"):
        tab = r.table(gcfg["sfh"])
        comp = _stars_label(tab)
        w, _ = r.weights(gcfg["sfh"])
        red = gcfg.get("reddening") or gcfg["sfh"]           # step with the fitted A_V
        av = _col(r.table(red), "REDDENING")
        d = dict(BIN_ID=tab["BIN_ID"], V_STARS=_col(tab, f"{comp}.V", voff),
                 SIGMA_STARS=_col(tab, f"{comp}.SIGMA"), REDDENING=av,
                 CHI2_SSP=_col(tab, "CHI2"))
        for i in range(w.shape[1]):
            d[f"w_{i}"] = w[:, i]
        Table(d).write(out / f"{pre}_ppxf_SFH.fits", overwrite=True)
        _bestfit(r, gcfg["sfh"], out / f"{pre}_ppxf-bestfit-SFH.fits", gas=False)
        p = "" if "MASS" in tab.colnames else f"{comp}."
        conv = _mass_density_factor(r, gcfg)
        nspax = np.asarray(r.bins["NSPAX"], float)
        maps["STELLAR_MASS_DENSITY"] = _col(tab, f"{p}MASS") * conv / nspax
        maps["STELLAR_MASS_DENSITY_ERR"] = _col(tab, f"pops.{p}MASS_MCERR") * conv / nspax
        for a, bname in (("LOGAGE_MW", "AGE_MW"), ("Z_MW", "Z_MW"), ("LOGAGE_LW", "AGE_LW"),
                         ("Z_LW", "Z_LW")):
            maps[bname] = _col(tab, p + a)
            maps[bname + "_ERR"] = _col(tab, f"pops.{p}{a}_MCERR")
        maps["EBV_STARS"] = av / R_V_CALZETTI
        maps["CHI2_SSP"] = d["CHI2_SSP"]

    _write_maps(r, maps, out / f"{pre}_MAPS.fits", gcfg)
    return out


R_V_CALZETTI = 4.05           # pPXF attenuation: E(B-V)_stars = A_V / 4.05
UNITS = {"FLUX": "1e-20 erg/s/cm2/spaxel", "FLUX_ERR": "1e-20 erg/s/cm2/spaxel", "VEL": "km/s",
         "VEL_ERR": "km/s", "SIGMA": "km/s", "SIGMA_ERR": "km/s", "SIGMA_CORR": "km/s",
         "STELLAR_MASS_DENSITY": "M_sun/pc2", "STELLAR_MASS_DENSITY_ERR": "M_sun/pc2",
         "AGE_MW": "log(Age/yr)", "AGE_MW_ERR": "log(Age/yr) dex", "Z_MW": "[Z/H] dex",
         "Z_MW_ERR": "dex", "AGE_LW": "log(Age/yr)", "AGE_LW_ERR": "log(Age/yr) dex",
         "Z_LW": "[Z/H] dex", "Z_LW_ERR": "dex", "EBV_STARS": "mag", "CHI2_SSP": "-"}


def _tardis_lines(r, tab, voff, nspax):
    """Per-line TardisPipeline quantities, in the order of the line list.

    FLUX per SPAXEL (bin flux / ``nspax``, 1 for per_spaxel steps); SIGMA is the MEASURED width, i.e. the intrinsic pPXF
    sigma added in quadrature to the instrumental SIGMA_CORR (subtract it back for the
    intrinsic dispersion), as in TardisPipeline.
    """
    from ..util import C_KMS
    lam_r, fwhm_r = r.lam_rest, r.fwhm_rest
    out = {}
    for ln in [c[:-5] for c in tab.colnames if c.endswith(".FLUX")]:
        lam0 = float("".join(ch for ch in ln if ch.isdigit() or ch == ".").lstrip(".") or "nan")
        s_inst = np.interp(lam0, lam_r, fwhm_r) / lam0 * C_KMS / 2.3548
        sig = _col(tab, f"{ln}.SIGMA")
        out[ln] = dict(FLUX=_col(tab, f"{ln}.FLUX") / nspax,
                       FLUX_ERR=_col(tab, f"{ln}.FLUX_ERR") / nspax,
                       VEL=_col(tab, f"{ln}.VEL", voff), VEL_ERR=_col(tab, f"{ln}.VEL_ERR"),
                       SIGMA=np.sqrt(sig**2 + s_inst**2), SIGMA_ERR=_col(tab, f"{ln}.SIGMA_ERR"),
                       SIGMA_CORR=np.full(len(tab), s_inst))
    return out


def _cube_header(r):
    import yaml
    try:
        c = yaml.safe_load((r.dir / "config.yaml").read_text())["data"]
        return fits.getheader(c["cube"], c.get("ext_data", "DATA"))
    except Exception:
        return fits.Header()


def _flux_unit(bunit):
    """Factor to erg/s/cm2/A of a cube BUNIT such as '10**(-20)*erg/s/cm**2/Angstrom'."""
    import astropy.units as u
    try:
        return float(u.Unit(bunit.replace("Angstrom", "AA")).to(u.erg / u.s / u.cm**2 / u.AA))
    except Exception:
        return 1e-20


def _mass_density_factor(r, gcfg):
    """MASS (template mass x cube flux units) per bin -> M_sun/pc^2 per spaxel x NSPAX.

    Templates in L_sun/A per M_sun (E-MILES) -> Sigma = F 4 pi / (Omega L_sun) x M/L, which does
    not depend on the distance (TardisPipeline util_ppxf_stellarpops). ``template_lum_unit``
    rescales other template units (in L_sun/A).
    """
    import astropy.units as u
    h = _cube_header(r)
    funit = gcfg.get("flux_unit") or _flux_unit(h.get("BUNIT", ""))
    from astropy.wcs import WCS
    pix = float(WCS(r.wcs_header).celestial.proj_plane_pixel_scales()[0].to(u.arcsec).value)
    omega = (pix * u.arcsec).to(u.rad).value ** 2
    pc = (1 * u.pc).to(u.cm).value
    lsun = (1 * u.solLum).to(u.erg / u.s).value
    return funit * 4 * np.pi * pc**2 / omega / lsun / float(gcfg.get("template_lum_unit", 1.0))


def _write_maps(r, maps, path, gcfg):
    """TardisPipeline-style _MAPS.fits: spaxel images ID/FLUX/SNR, then per-bin quantities."""
    hdr = fits.Header()
    hdr.update({k: v for k, v in r.wcs_header.items() if k.startswith(("CRPIX", "CRVAL", "CD", "CTYPE", "CUNIT", "WCSAXES", "PC", "CDELT", "RADESYS", "EQUINOX"))})
    shape = r.bin_map.shape
    sp = r.spaxels
    iy, ix = np.asarray(sp["Y"], int), np.asarray(sp["X"], int)
    b = np.asarray(sp["BIN_ID"], int)
    funit = _flux_unit(_cube_header(r).get("BUNIT", ""))

    def spax(v, fill=np.nan):
        img = np.full(shape, fill, np.float64)
        img[iy, ix] = v
        return img

    def hdu(img, name, unit=None):
        h = hdr.copy()
        if unit:
            h["BUNIT"] = unit
        return fits.ImageHDU(img, h, name=name)

    p0 = fits.PrimaryHDU()
    p0.header["DAPVER"] = ("musefit", "version of the Data Analysis pipeline")
    for k in ("kin", "emlines", "sfh", "reddening"):
        if gcfg.get(k):
            p0.header[f"STEP_{k[:3].upper()}"] = (gcfg[k], f"musefit step used for {k}")
    snrbin = np.asarray(r.bins["SNRBIN"], float)
    hl = [p0, hdu(spax(sp["ID"], -1), "ID"),
          hdu(spax(sp["SIGNAL"]), "FLUX", f"{funit:.0e} erg/s/cm2/AA/spaxel"),
          hdu(spax(sp["SNR"]), "SNR"),
          hdu(spax(np.where(b >= 0, snrbin[np.clip(b, 0, None)], np.nan)), "SNRBIN"),
          hdu(r.bin_map.astype(np.float64), "BIN_ID")]
    ok = r.bin_map >= 0
    for name, col in maps.items():
        img = np.full(shape, np.nan)
        if isinstance(col, tuple) and col[0] == "spax":     # per-spaxel quantity
            img[col[1], col[2]] = np.asarray(col[3], float)
        else:
            img[ok] = np.asarray(col, float)[r.bin_map[ok]]
        key = name if name in UNITS else name.split("_", 1)[-1]
        unit = UNITS.get(key) or ("km/s" if name.split("_")[0] in ("V", "SIGMA", "ERR", "FORM")
                                  and "H3" not in name and "H4" not in name else None)
        hl.append(hdu(img, name, unit))
    fits.HDUList(hl).writeto(path, overwrite=True)


def _col(tab, name, offset=0.0):
    return np.asarray(tab[name], float) + offset if name in tab.colnames else np.full(len(tab), np.nan)


def _stars_label(tab):
    for c in tab.colnames:
        if c.endswith(".V") and not c.split(".")[0].startswith("gas") and c.count(".") == 1:
            return c[:-2]
    return None


def _bestfit(r, step, path, gas):
    with fits.open(r.dir / "steps" / f"{step}.fits") as h:
        bf = h["BESTFIT"].data
        n = bf.shape[1]
        cols = [fits.Column("BIN_ID", "J", array=np.arange(bf.shape[0])),
                fits.Column("BESTFIT", f"{n}D", array=bf)]
        if gas:
            cols.append(fits.Column("GAS_BESTFIT", f"{n}D", array=h["GAS_BESTFIT"].data))
        mask = fits.Column("MASK", "J", array=h["GOODPIX"].data.any(0).astype(np.int32))
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="FIT"),
                      fits.BinTableHDU.from_columns([mask], name="MASK")]).writeto(path, overwrite=True)
