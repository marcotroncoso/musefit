"""End-to-end tests on synthetic cubes (real E-MILES templates + real MUSE sky spectra).

Run:  conda/my_envs/musefit/bin/python -m pytest musefit/tests -q
"""
import numpy as np
import pytest
from astropy.io import fits

from musefit import MusefitRun, run
from musefit.util import rebin, rebin_matrix
from synthetic import EMILES, SKY_DECOYS, SKY_P01, make_cube


def test_rebin_conserves_flux_and_variance():
    lam = np.arange(5000, 5100, 1.25)
    f = np.random.default_rng(0).normal(10, 1, lam.size)
    lo, hi = lam[2] - 0.625, lam[-3] + 0.625            # outer edges coincide with input edges
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), 60))
    W = rebin_matrix(lam, edges)
    a, b = W @ f, rebin(lam, f, edges)
    assert np.allclose(a, b)
    assert np.isclose(np.sum(a * np.diff(edges)), np.sum(f[2:-2]) * 1.25)
    assert np.allclose(W @ np.full(lam.size, 3.0), 3.0)
    # variance: average of many noise realisations
    sims = W @ np.random.default_rng(1).normal(0, 1, (lam.size, 4000))
    assert np.allclose(sims.var(1), W.power(2) @ np.ones(lam.size), rtol=0.1)


def _cfg(tmp, cube, z, steps, **kw):
    cfg = dict(run=dict(name="t", output_dir=str(tmp), overwrite=True),
               data=dict(cube=str(cube), redshift=z), binning=dict(method="spaxel"),
               spectra=dict(lam_range=[4750 / (1 + z) + 5, 6950 / (1 + z)]),
               libraries=dict(stars=dict(type="ssp", path=str(EMILES)),
                              gas=dict(type="gas", setup="default"),
                              sky=dict(type="sky", files=SKY_P01 + SKY_DECOYS)),
               steps=steps)
    cfg.update(kw)
    return cfg


@pytest.mark.skipif(not SKY_P01, reason="NGC4254 sky spectra not available")
def test_single_sky_selection_and_kinematics(tmp_path):
    truth = make_cube(tmp_path / "c.fits", nx=2, ny=1, cont=2000)
    steps = [dict(name="kin", components=dict(stars=dict(library="stars")),
                  sky=dict(library="sky", mode="single"), degree=-1, mdegree=6)]
    r = MusefitRun(run(_cfg(tmp_path, tmp_path / "c.fits", truth["z"], steps)))
    t = r.table("kin")
    assert t["OK"].all()
    assert np.allclose(t["stars.V"], truth["v"], atol=5)
    assert np.allclose(t["stars.SIGMA"], truth["sigma"], atol=6)
    assert np.allclose(t["CHI2"], 1, atol=0.15)
    _, cand = r.sky_chi2("kin")
    assert all(cand["FILE"][i] == truth["sky_file"] for i in t["SKY_ID"])


@pytest.mark.skipif(not SKY_P01, reason="NGC4254 sky spectra not available")
def test_chain_gas_fixed_stars_and_sky_cube(tmp_path):
    truth = make_cube(tmp_path / "c.fits", nx=1, ny=1, cont=300, ha_flux=3000.0)
    steps = [dict(name="kin", components=dict(stars=dict(library="stars")),
                  sky=dict(library="sky", mode="combination"), degree=-1, mdegree=6,
                  mask=["emission_lines"]),
             dict(name="gas", components=dict(stars=dict(library="stars", fixed="kin"),
                                              gas=dict(library="gas")),
                  sky={"from": "kin", "fixed": True}, degree=-1, mdegree=6)]
    cfg = _cfg(tmp_path, tmp_path / "c.fits", truth["z"], steps,
               export=dict(cubes=[dict(step="kin", kinds=["sky"])]))
    rd = run(cfg)
    r = MusefitRun(rd)
    g = r.table("gas")
    assert g["OK"][0]
    assert g["stars.V"][0] == r.table("kin")["stars.V"][0]          # fixed from step kin
    assert abs(g["Ha6562.FLUX"][0] - 3000) < 4 * g["Ha6562.FLUX_ERR"][0]
    sky = fits.getdata(rd / "cubes" / "kin_sky.fits", "DATA")[:, 0, 0]
    ok = np.isfinite(sky) & (truth["sky"] > 300)
    assert np.allclose(np.median(sky[ok] / truth["sky"][ok]), 1, atol=0.03)


# ----------------------------------------------------------------------------- SkyCalc library
def _fake_skycalc_model(path, label="fake_model", lsf="none"):
    """Synthetic SkyCalc-like model: smooth continua, a few airglow lines, flat transmissions."""
    from astropy.table import Table
    lam = np.arange(4700.0, 9400.0, 0.3125)
    t = Table()
    t["lam"] = lam
    for c in ("trans", "trans_ma", "trans_o3", "trans_rs", "trans_ms"):
        t[c] = np.ones(lam.size)
    lines = np.zeros(lam.size)
    for l0, a in [(5577.3, 50.0), (6300.3, 20.0), (6863.9, 30.0), (7340.9, 40.0)]:
        lines[np.argmin(np.abs(lam - l0))] += a / 0.3125          # unresolved lines (delta functions)
    cols = dict(moon=np.zeros(lam.size), stars=np.full(lam.size, 1.0), zodiacal=np.full(lam.size, 3.0),
                thermal=np.zeros(lam.size), molecular_em=np.zeros(lam.size),
                airglow_lines=lines, airglow_cont=np.full(lam.size, 2.0))
    for c, v in cols.items():
        t[c] = v
    t["total"] = sum(cols.values())
    t.meta = {"LABEL": label, "SKYLSF": lsf}
    path.parent.mkdir(parents=True, exist_ok=True)
    t.write(path, overwrite=True)
    return lam, cols


def _resampler(lo=4800.0, hi=7000.0):
    import scipy.sparse as sp
    from musefit.spectra import Resampler
    from musefit.util import edges_from_centres
    lam_cube = np.arange(lo, hi, 1.25)
    e = edges_from_centres(lam_cube)
    return Resampler(sp.identity(lam_cube.size, format="csr"), lam_cube,
                     lambda lam, f: rebin(lam, f, e, fill=0.0), (e[0], e[-1]))


def test_skycalc_library_lsf_scales_and_components(tmp_path):
    from musefit.templates.skycalc import SkyCalcLibrary
    _fake_skycalc_model(tmp_path / "m.fits")
    cfg = dict(type="skycalc", files=[str(tmp_path / "m.fits")], lsf_scale=[0.8, 1.0], ao_raman=True,
               undo_extinction=True, undo_telluric=True)
    lib = SkyCalcLibrary("sc", cfg, run_lsf={"model": "udf10"})
    assert lib.labels == ["fake_model_lsf0.8", "fake_model_lsf1"]
    rs = _resampler()
    S, S_lin, labels = lib.spectra(rs)
    assert S.shape == (rs.lam_cube.size, 2)
    # the 5577 line is narrower (higher peak) with the smaller LSF scale; same integrated flux
    j = np.argmin(np.abs(rs.lam_cube - 5577.3))
    w = slice(j - 8, j + 9)
    assert S_lin[j, 0] / S_lin[:, 0].min() > S_lin[j, 1] / S_lin[:, 1].min()
    cont = np.median(S_lin[:, 0])
    assert np.isclose((S_lin[w, 0] - cont).sum(), (S_lin[w, 1] - S_lin[:, 1].min()).sum() * S_lin[:, 0].min()
                      / S_lin[:, 1].min(), rtol=0.05)
    T, T_lin, clabels = lib.components(1, rs)
    assert {"stars_zodiacal", "airglow_cont", "lines_OI5577", "lines_OI6300_6364", "lines_OH_6700_7150",
            "extra_raman_O2", "extra_raman_N2"} <= set(clabels)
    assert "moon" not in clabels and "lines_OH_7150_7750" not in clabels   # no flux / outside range
    assert np.allclose(T.max(0), 1)
    # the components rebuild the total model (up to the normalisation of each column)
    i_line = clabels.index("lines_OI5577")
    assert T_lin[j, i_line] > 0.5 and T_lin[np.argmin(np.abs(rs.lam_cube - 6300)), i_line] == 0


def test_skycalc_library_missing_models_message(tmp_path):
    from musefit.templates.skycalc import SkyCalcLibrary
    try:
        import skycalc_ipy  # noqa: F401
        pytest.skip("skycalc_ipy installed: missing models would be computed on the fly")
    except ImportError:
        pass
    expo = tmp_path / "EXPO_0001.fits"
    h = fits.Header({"RA": 184.7, "DEC": 14.4, "MJD-OBS": 58224.1, "EXPTIME": 600.0})
    fits.PrimaryHDU(header=h).writeto(expo)
    cfg = dict(type="skycalc", exposures=[str(expo)], model_dir=str(tmp_path / "models"),
               grid={"pwv": [1, 5]})
    with pytest.raises(FileNotFoundError, match=r"skycalc_models\.py .*--grid pwv=1,5 .*EXPO_0001\.fits"):
        SkyCalcLibrary("sc", cfg)
    # once the models exist (here: fake ones with the expected names) they are just read
    from musefit import skycalc_models as scm
    for p in scm.grid_points(cfg["grid"]):
        _fake_skycalc_model(tmp_path / "models" / f"{scm.model_label(expo, p)}.fits",
                            label=scm.model_label(expo, p))
    lib = SkyCalcLibrary("sc", cfg)
    assert lib.labels == ["EXPO_0001_pwv1", "EXPO_0001_pwv5"]


# ----------------------------------------------------------------------------------------------
# overlaps between pointings
# ----------------------------------------------------------------------------------------------
def _pointing_cube(path, crpix, n=60, nz=20, dead=None):
    """Cube on a common 0.2" grid; value = global x + 1000 * global y (identical sky -> identical
    value in every pointing), 2-px NaN border, optional dead spaxel at global (x, y)."""
    hd = fits.Header()
    hd.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CTYPE3="AWAV", CUNIT1="deg", CUNIT2="deg",
              CUNIT3="Angstrom", CRVAL1=184.7, CRVAL2=14.4, CRVAL3=4700.0, CRPIX1=crpix[0],
              CRPIX2=crpix[1], CRPIX3=1.0, CD1_1=-0.2 / 3600, CD2_2=0.2 / 3600, CD3_3=1.25,
              CD1_2=0.0, CD2_1=0.0)
    gx = np.arange(n) + (1 - crpix[0])            # global pixel = local + offset (ref crpix 1)
    gy = np.arange(n) + (1 - crpix[1])
    img = gx[None, :] + 1000.0 * gy[:, None]
    data = np.repeat(img[None], nz, 0).astype(np.float32)
    data[:, :2] = data[:, -2:] = np.nan
    data[:, :, :2] = data[:, :, -2:] = np.nan
    if dead is not None:
        data[:, dead[1] - int(gy[0]), dead[0] - int(gx[0])] = np.nan
    stat = np.where(np.isfinite(data), 1.0, np.nan).astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hd, name="DATA"),
                  fits.ImageHDU(stat, hd, name="STAT")]).writeto(path)


def test_overlaps_clean_rectangle_and_bin_maps(tmp_path):
    from types import SimpleNamespace
    from musefit.binning import _bins_from_file, read_bin_map
    from musefit.overlaps import extract_overlap, find_overlaps, write_overlaps
    # P01 global x 0..59, P02 global x 40..99 (overlap 40..59), P03 far away
    _pointing_cube(tmp_path / "GAL_DATACUBE_FINAL_P01.fits", (1, 1))
    _pointing_cube(tmp_path / "GAL_DATACUBE_FINAL_P02.fits", (-39, 1), dead=(50, 45))
    _pointing_cube(tmp_path / "GAL_DATACUBE_FINAL_P03.fits", (-299, -299))
    good, skipped = find_overlaps(tmp_path, edge=3, nbins=8, return_skipped=True, verbose=False)
    assert [r.pair for r in good] == ["P01_P02"] and skipped == []
    r = good[0]
    # valid global x: P01 2..57, P02 42..97 -> trimmed by 3: 45..54; dead spaxel at y=45
    # kills y 42..48 after trimming -> largest clean block y 5..41
    assert r.rect_a == (45, 55, 5, 42) and r.rect_b == (5, 15, 5, 42)
    ids, cnt = np.unique(r.binmap, return_counts=True)
    assert list(ids) == list(range(8)) and cnt.max() - cnt.min() <= r.shape[1]
    assert (np.diff(r.binmap, axis=1) == 0).all()          # 1x8 along the long (y) axis
    ha, hb, bm = extract_overlap(r)
    assert np.array_equal(ha["DATA"].data, hb["DATA"].data)  # same sky pixels in both cuts
    assert np.isfinite(ha["DATA"].data).all()
    # padded TardisPipeline version passes its binning-map check
    _, _, tbm = extract_overlap(r, pad=1)
    assert len(np.unique(tbm)) - 1 == tbm.max() + 1 and (tbm[0] == -1).all()

    out = tmp_path / "out"
    write_overlaps(tmp_path, out, edge=3, nbins=8, verbose=False)
    img, wcs = read_bin_map(out / "P01_P02" / "GAL_overlap_P01_P02_binmap.fits")
    assert np.array_equal(img, r.binmap) and wcs is not None
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cube = SimpleNamespace(full_shape=(ny, nx), x=xx.ravel(), y=yy.ravel())
    bid = _bins_from_file(dict(path=str(out / "P01_P02" / "GAL_overlap_P01_P02_binmap.fits"),
                               match="pixel"), cube)
    assert np.unique(bid).size == 8
    t = fits.getdata(out / "P01_P02" / "tardis" / "GAL_P02_overlap_P01_P02" /
                     "GAL_P02_overlap_P01_P02_binning_map.fits", 0)
    assert t.shape == (ny + 2, nx + 2)
