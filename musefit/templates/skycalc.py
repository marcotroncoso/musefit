"""Sky templates from the ESO SkyCalc Cerro Paranal sky model (Noll+2012, Jones+2013).

The models themselves are made by ``musefit/skycalc_models.py`` (needs skycalc_ipy and an
internet connection; run it e.g. in the musedr env) or by the ESO_sky_models notebook. This
library only reads them, so fits run offline and need no extra dependency.

Library config keys
-------------------
type             skycalc
files            globs of model FITS files (one candidate sky per file)
exposures        globs of MUSE exposures, or ``cube`` (= data.cube): one model per exposure and
                 grid point, looked up in ``model_dir`` as ``<exposure stem>[_<key><value>...].fits``.
                 Missing models are computed on the fly if skycalc_ipy is importable, otherwise the
                 error message gives the command that makes them.
model_dir        directory of the models for ``exposures``
params           SkyCalc parameter overrides for ``exposures`` (e.g. {msolflux: 130})
grid             SkyCalc parameter variations for ``exposures`` (e.g. {pwv: [1, 2.5, 5]})
cache_dir        SKYCALC_IPY_CACHE_DIR used when models are computed on the fly
lsf              LSF applied to unconvolved models (header SKYLSF='none', the generator default):
                 any musefit ``lsf`` config; default: the run's ``lsf``. Models already convolved
                 (notebook files, ``--lsf udf10``) are used as they are.
lsf_scale        factor on that FWHM, or a list of factors: every model is then repeated once per
                 factor (label suffix ``_lsf<f>``), so ``mode: single`` also picks the line width.
                 The cube LSF (e.g. udf10) already contains the 1.25 A resampling, which musefit
                 applies again when it rebins the sky, so values ~0.85-0.95 usually fit best.
undo_extinction  true (default): divide by the continuum transmission trans_rs*trans_ms*trans_o3,
                 as the flux calibration did to the sky in a non-sky-subtracted cube
undo_telluric    true (default): divide by the molecular transmission inside ``telluric_bands``,
                 as the pipeline telluric correction did
telluric_bands   observed-frame [[lo, hi], ...] (default: MUSE-like O2/H2O bands)
min_trans        0.1: floor of the transmissions divided by
smooth_continuum width [A] of a running median applied to the continuum components (moon,
                 stars, zodiacal, airglow continuum, thermal): removes their absorption lines
                 (zodiacal light and moonlight are reflected sunlight). Default: off
line_bands       components mode: {name: [[lo, hi], ...]} windows of the airglow-line spectrum that
                 get their own free scale. Pixels go to the first band that contains them, so put
                 atomic lines ([OI], NaD...) before the broad OH bands. Default: DEFAULT_LINE_BANDS
continuum        components mode: ``split`` (default; moon, stars+zodiacal, airglow continuum,
                 thermal+molecular as separate templates) or ``total`` (one continuum template)
min_flux_frac    components mode: drop templates with less than this fraction of the total sky
                 flux inside the fitted range (default 1e-3)
extra_lines      components mode: {name: lam_air} lines that are not in the model, each added as a
                 free Gaussian template with the model's LSF (e.g. laser lines)
ao_raman         components mode, AO (WFM-AO) data: true adds the Raman-scattered laser lines
                 O2 6484.5 and N2 6827.6 A as extra lines. In other modes mask them instead, e.g.
                 ``{obs: [[6478, 6491], [6820, 6835]]}``, and mask the rotational-Raman wing of the
                 laser just red of the notch filter (about 5950-6050 A) in every mode.

Step modes (``sky: {library: <this>, mode: ...}``): ``single`` / ``combination`` / ``pca`` use the
total model of every candidate; ``components`` splits ONE model (``reference``: label or index,
or ``reference_from: <step>``, the candidate chosen per bin in a ``single`` step) into continuum
and airglow-line templates, each scaled freely by pPXF.
"""
import glob
import os
from pathlib import Path

import numpy as np
from astropy.table import Table

from ..util import log
from .sky import SkyLibrary
from .. import skycalc_models as scm

# observed-frame [A]; the pipeline telluric correction acts in these bands
DEFAULT_TELLURIC_BANDS = [(6270, 6330), (6856, 6956), (7150, 7350), (7585, 7700), (8090, 8340), (8915, 9300)]

# airglow-line windows with their own scale (observed frame, air). Atomic lines first: their
# intensity varies independently of OH. The OH bands then take whatever is left in their range.
DEFAULT_LINE_BANDS = {
    "NI5200": [(5194, 5206)],
    "OI5577": [(5570, 5586)],
    "NaD": [(5882, 5900)],
    "OI6300_6364": [(6293, 6309), (6356, 6372)],
    "OH_4700_6250": [(4700, 6250)],
    "OH_6250_6700": [(6250, 6700)],
    "OH_6700_7150": [(6700, 7150)],
    "OH_7150_7750": [(7150, 7750)],
    "OH_7750_8250": [(7750, 8250)],
    "OH_8250_8750": [(8250, 8750)],
    "OH_8750_9400": [(8750, 9400)],
}
# Raman scattering of the 589 nm AO laser by O2 and N2 (air wavelengths)
AO_RAMAN = {"raman_O2": 6484.5, "raman_N2": 6827.6}
CONT_SPLIT = {"moon": ["moon"], "stars_zodiacal": ["stars", "zodiacal"], "airglow_cont": ["airglow_cont"],
              "thermal": ["thermal", "molecular_em"]}
EMISSION = ["moon", "stars", "zodiacal", "thermal", "molecular_em", "airglow_lines", "airglow_cont"]


def _globs(pats):
    out = []
    for pat in (pats if isinstance(pats, list) else [pats]):
        hits = sorted(glob.glob(str(pat)))
        if not hits:
            log.warning(f"SkyCalc library: no files match {pat}")
        out += [h for h in hits if h not in out]
    return out


def read_model(path):
    """Model FITS -> dict of arrays (lam + the columns present)."""
    t = Table.read(path)
    out = {c: np.asarray(t[c], float) for c in t.colnames if t[c].ndim == 1 and t[c].dtype.kind == "f"}
    if "lam" not in out:
        raise ValueError(f"{path}: no 'lam' column (not a SkyCalc model?)")
    missing = [c for c in ["total"] + EMISSION if c not in out]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    out["_meta"] = dict(t.meta)
    return out


class SkyCalcLibrary(SkyLibrary):
    def __init__(self, name, cfg, cube_path=None, run_lsf=None):
        self.name, self.cfg = name, cfg
        files = _globs(cfg["files"]) if cfg.get("files") else []
        if cfg.get("exposures"):
            files += [f for f in self._exposure_models(cfg, cube_path) if f not in files]
        if not files:
            raise FileNotFoundError(f"SkyCalc library '{name}' is empty (give 'files' or 'exposures')")
        from ..lsf import make_lsf
        lsf = make_lsf(cfg.get("lsf") or run_lsf or {"model": "udf10"})
        scales = cfg.get("lsf_scale", 1.0)
        scales = [float(x) for x in (scales if isinstance(scales, list) else [scales])]
        self.files, self.labels, self.models, self.scales = [], [], [], []
        self._lsf = lsf
        n_conv = 0
        for f in files:
            m = read_model(f)
            base = str(m["_meta"].get("LABEL", Path(f).stem))
            done = str(m["_meta"].get("SKYLSF", "udf10")).lower() != "none"
            n_conv += done
            for sc in ([1.0] if done else scales):
                mm = m if done else self._convolved(m, lsf, sc)
                self.files.append(str(f))
                self.labels.append(base + (f"_lsf{sc:g}" if len(scales) > 1 and not done else ""))
                self.models.append(self._corrected(mm))
                self.scales.append(np.nan if done else sc)
        if n_conv and (len(scales) > 1 or scales[0] != 1.0):
            log.warning(f"SkyCalc library '{name}': {n_conv} model file(s) are already convolved "
                        f"(SKYLSF != 'none'); lsf_scale is not applied to them")
        self._raw = [(m["lam"], m["total"]) for m in self.models]
        log.info(f"SkyCalc library '{name}': {len(self.models)} candidate model(s) from {len(files)} "
                 f"file(s), lsf_scale={scales} (undo_extinction={cfg.get('undo_extinction', True)}, "
                 f"undo_telluric={cfg.get('undo_telluric', True)})")

    @staticmethod
    def _convolved(m, lsf, scale):
        """Convolve every spectrum column with ``scale`` x the LSF FWHM (observed-frame lam)."""
        lam = m["lam"]
        fwhm = scale * lsf(lam)
        out = dict(m)
        for c, v in m.items():
            if c not in ("lam", "_meta") and isinstance(v, np.ndarray) and v.shape == lam.shape:
                out[c] = scm.convolve_variable_gauss(lam, v, fwhm)
        return out

    # ------------------------------------------------------------------ models for exposures
    @staticmethod
    def _exposure_models(cfg, cube_path):
        ex = cfg["exposures"]
        ex = [ex] if not isinstance(ex, list) else ex
        exposures = []
        for e in ex:
            exposures += [cube_path] if e == "cube" else _globs(e)
        if not cfg.get("model_dir"):
            raise ValueError("SkyCalc library: 'exposures' needs 'model_dir'")
        mdir = Path(cfg["model_dir"])
        points = scm.grid_points(cfg.get("grid"))
        want = [(e, mdir / f"{scm.model_label(e, p)}.fits") for e in exposures for p in points]
        todo = sorted({e for e, f in want if not f.exists()})
        if todo:
            try:
                import skycalc_ipy  # noqa: F401
            except ImportError:
                grid = "".join(f" --grid {k}={','.join(scm._fmt(x) for x in (v if isinstance(v, list) else [v]))}"
                               for k, v in (cfg.get("grid") or {}).items())
                sets = "".join(f" --set {k}={scm._fmt(v)}" for k, v in (cfg.get("params") or {}).items())
                cmd = (f"python {Path(scm.__file__).resolve()} --out {mdir}" + sets + grid
                       + (f" --cache {cfg['cache_dir']}" if cfg.get("cache_dir") else "")
                       + " " + " ".join(todo))
                raise FileNotFoundError(
                    f"{sum(not f.exists() for _, f in want)} SkyCalc model(s) missing in {mdir} and "
                    f"skycalc_ipy is not installed here. Make them in an env that has it (e.g. musedr):\n"
                    f"  {cmd}") from None
            if cfg.get("cache_dir"):
                os.environ["SKYCALC_IPY_CACHE_DIR"] = str(Path(cfg["cache_dir"]).resolve())
            log.info(f"SkyCalc: computing models for {len(todo)} exposure(s) (ESO server)")
            scm.make_models(todo, mdir, cfg.get("params"), cfg.get("grid"), verbose=False)
        return [str(f) for _, f in want]

    # ------------------------------------------------------------------ pipeline-like corrections
    def _corrected(self, m):
        """Undo-extinction / telluric so the model looks like the sky in a calibrated cube."""
        lam = m["lam"]
        corr = np.ones_like(lam)
        floor = float(self.cfg.get("min_trans", 0.1))
        if self.cfg.get("undo_extinction", True):
            need = [c for c in ("trans_rs", "trans_ms", "trans_o3") if c in m]
            if len(need) < 3:
                raise ValueError(f"undo_extinction needs trans_rs/trans_ms/trans_o3 in the model "
                                 f"(set undo_extinction: false)")
            corr /= np.clip(m["trans_rs"] * m["trans_ms"] * m["trans_o3"], floor, None)
        if self.cfg.get("undo_telluric", True):
            if "trans_ma" not in m:
                raise ValueError("undo_telluric needs trans_ma in the model (set undo_telluric: false)")
            bands = self.cfg.get("telluric_bands") or DEFAULT_TELLURIC_BANDS
            inb = np.zeros(lam.size, bool)
            for lo, hi in bands:
                inb |= (lam >= lo) & (lam <= hi)
            corr[inb] /= np.clip(m["trans_ma"][inb], floor, None)
        out = dict(m)
        for c in ["total"] + EMISSION:
            out[c] = m[c] * corr
        width = self.cfg.get("smooth_continuum")
        if width:
            from scipy.ndimage import median_filter
            npx = max(3, int(round(float(width) / np.median(np.diff(lam)))) | 1)
            for c in EMISSION:
                if c != "airglow_lines":
                    out[c] = median_filter(out[c], size=npx, mode="nearest")
            out["total"] = sum(out[c] for c in EMISSION)
        return out

    # ------------------------------------------------------------------ components mode
    def components(self, ref, rs, lsf=None):
        """Continuum template(s) + one airglow-line template per ``line_bands`` window of model
        ``ref``. Same normalisation convention as SkyLibrary.components (max = 1 on the log pixels)."""
        m = self.models[ref]
        lam = m["lam"]
        lo, hi = rs.lam_range
        inr = (lam > lo) & (lam < hi)
        tot_in = np.sum(m["total"][inr]) or 1.0
        fmin = float(self.cfg.get("min_flux_frac", 1e-3))
        temps, labels = [], []

        def add(label, f):
            if np.sum(np.abs(f[inr])) > fmin * tot_in:
                temps.append(rs.lin(lam, f))
                labels.append(label)

        if self.cfg.get("continuum", "split") == "total":
            add("continuum", sum(m[c] for c in EMISSION if c != "airglow_lines"))
        else:
            for label, cols in CONT_SPLIT.items():
                add(label, sum(m[c] for c in cols))
        bands = self.cfg.get("line_bands") or DEFAULT_LINE_BANDS
        free = np.ones(lam.size, bool)
        for label, wins in bands.items():
            sel = np.zeros(lam.size, bool)
            for a, b in wins:
                sel |= (lam >= a) & (lam < b)
            sel &= free
            free &= ~sel
            add(f"lines_{label}", np.where(sel, m["airglow_lines"], 0.0))
        add("lines_other", np.where(free, m["airglow_lines"], 0.0))
        extra = dict(self.cfg.get("extra_lines") or {})
        if self.cfg.get("ao_raman"):
            extra = {**AO_RAMAN, **extra}
        sc = self.scales[ref] if np.isfinite(self.scales[ref]) else 1.0
        for label, lam0 in extra.items():
            if lo < lam0 < hi:
                sig = sc * float(self._lsf(lam0)) / 2.354820045
                temps.append(rs.lin(lam, np.exp(-0.5 * ((lam - lam0) / sig) ** 2)))
                labels.append(f"extra_{label}")
        if not temps:
            raise ValueError(f"SkyCalc model {self.labels[ref]} has no flux in {lo:.0f}-{hi:.0f} A")
        lin = np.column_stack(temps)
        out = rs.W @ lin
        mx = np.max(np.abs(out), axis=0)
        mx = np.where(mx > 0, mx, 1)
        return out / mx, lin / mx, labels
