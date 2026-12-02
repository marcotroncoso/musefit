"""One fit step = one (or a few, for sky selection) pPXF calls per bin.

Step config keys (all optional unless stated)
---------------------------------------------
name            (required) unique step name
lam_range       REST-frame [lo, hi] A for this step (default: full spectra range)
mask            list: sky_lines | telluric | emission_lines | {rest: [[lo,hi]]} | {obs: [[lo,hi]]}
components      ordered mapping  name -> component config (see below). Stellar
                components should come first when ``regul`` is used.
sky             null | {library, mode: single|combination|assigned|components|pca, ...}
                (assigned: {map: <SKY_CODE/SKY_FILES fits>, bin_rule: lowest|majority})
                | {from: <step>, fixed: false|true}
degree, mdegree additive / multiplicative Legendre degrees (default 4 / 0)
regul           regularisation (uses the (n_ages, n_metals) grid of the first component)
reddening, gas_reddening   A_V of the stellar / gas attenuation (pPXF ``dust``, Cappellari 2023
                curve). A number = free with that start; or a dict
                {start: 0.1, bounds: [0, 4], from: <step>, fixed: true}: ``from`` takes the
                value fitted in an earlier step (as start, or held fixed with ``fixed: true``)
clean           pPXF sigma clipping (default false); combine with ``mask: [{goodpix: <step>}]``
                in later steps to keep the clipped pixels out
mc              number of Monte Carlo realisations (default 0)
mc_method       wild (default; residuals x +-1, Davidson & Flachaire 2008) | gaussian (data
                + N(0, noise), as TardisPipeline)
mc_report       best (default: values of the best fit, MC gives *_MCERR) | mean (values are
                the MC means, as Sextl et al.; later ``from`` / ``fixed`` use the means)
pops            {age_split: 0.1}: young (< age_split Gyr) / old population quantities
per_spaxel      true: fit every spaxel of the bins instead of the bins (e.g. emission lines
                as TardisPipeline EMS_LINES=2); earlier steps are taken from the spaxel's bin.
                Only RESULTS (one row per spaxel) and maps are written.
ppxf_kwargs     dict passed verbatim to pPXF (overrides anything above)

Component config
----------------
library         library name (``libraries`` section)
moments         2..6 (default 2)
start           [V, sigma, ...] | <step> | {step: <step>, component: <label>}
fixed           true | [bool per moment] | <step> | {step, component, params: [V, SIGMA]}
bounds          {V: [lo, hi], SIGMA: [lo, hi], ...}
tied            {V: "stars.V", SIGMA: "gas.Ha6562.SIGMA"}
age_range, metal_range   template subset (stellar libraries)
groups          gas only: per-group overrides, e.g. {OIII5006: {moments: 4}}
weights         stars only: <step> | {from: <step>}. Freeze the template mix to the weights of
                that step: the component becomes ONE template (that step's best-fit stellar
                combination) and only its overall scale is fitted (e.g. to fit the reddening
                with the populations frozen). Needs the same library in both steps.

V is measured relative to c*ln(1+z) of ``data.redshift``.
"""
import numpy as np
from ppxf.ppxf import attenuation, ppxf
from scipy.optimize import lsq_linear

from ..spectra import build_goodpixels, pixel_slice
from ..util import C_KMS, log

PARAMS = ["V", "SIGMA", "H3", "H4", "H5", "H6"]


class StepPlan:
    """Everything about a step that does not depend on the bin."""

    def __init__(self, scfg, cfg, spectra, grid, libs):
        self.cfg = scfg
        self.name = scfg["name"]
        self.type = scfg.get("type", "ppxf")
        self.per_spaxel = bool(scfg.get("per_spaxel", False))
        self.goodpix_from = [m["goodpix"] for m in scfg.get("mask") or []
                             if isinstance(m, dict) and "goodpix" in m]
        self.goodpix_sl = {}
        self.z = spectra.z
        self.velscale = spectra.velscale
        self.grid = grid
        self.sl = pixel_slice(spectra, scfg.get("lam_range"))
        self.ln_lam_gal = spectra.ln_lam[self.sl]
        self.edges_obs = spectra.edges_obs[self.sl.start:self.sl.stop + 1]
        self.resample = spectra.resampler(self.sl)
        self.vsyst = grid.vsyst(self.ln_lam_gal[0])
        if self.type != "ppxf":
            self.ln_lam_full, self.lam_lsf, self.fwhm_lsf = spectra.ln_lam, spectra.lam, spectra.fwhm_rest
            return

        lam_lo, lam_hi = np.exp(self.ln_lam_gal[[0, -1]])
        temps, comp_idx, is_gas, names = [], [], [], []
        self.comps, self.tsets = [], []
        self.frozen = []          # [(label, step, columns)] stellar mixes frozen to an earlier step
        gas_lines = None
        for cname, c in (scfg.get("components") or {}).items():
            ts = libs[c["library"]]
            if ts.kind == "stars":
                ts = _subset_stars(ts, c)
                if c.get("weights") is not None:
                    w = c["weights"]
                    self.frozen.append((cname, w if isinstance(w, str) else w["from"],
                                        np.arange(len(names), len(names) + ts.n)))
                self.tsets.append((cname, ts, len(names)))
                self.comps.append(dict(label=cname, cfg=c, kind="stars",
                                       moments=int(c.get("moments", 2))))
                k = len(self.comps) - 1
                temps.append(ts.templates)
                comp_idx += [k] * ts.n
                is_gas += [False] * ts.n
                names += [f"{cname}:{l}" for l in ts.labels]
            elif ts.kind == "gas":
                inside = (ts.meta["lam"] > lam_lo * 1.002) & (ts.meta["lam"] < lam_hi * 0.998)
                ts = ts.subset(np.flatnonzero(inside))
                gas_lines = (gas_lines or []) + [l for l in ts.lines if lam_lo < l["lam"] < lam_hi]
                self.tsets.append((cname, ts, len(names)))
                for g in dict.fromkeys(ts.meta["group"]):
                    gc = dict(c, **(c.get("groups") or {}).get(g, {}))
                    self.comps.append(dict(label=f"{cname}.{g}", cfg=gc, kind="gas", group=g,
                                           moments=int(gc.get("moments", 2))))
                    k = len(self.comps) - 1
                    sel = ts.meta["group"] == g
                    temps.append(ts.templates[:, sel])
                    comp_idx += [k] * int(sel.sum())
                    is_gas += [True] * int(sel.sum())
                    names += [l for l, s in zip(ts.labels, sel) if s]
                # v/s ties from the setup file
                for l in ts.lines:
                    if l.get("tie_to"):
                        p = "V" if l["mode"] == "v" else "SIGMA"
                        comp = next(x for x in self.comps if x.get("group") == l["group"]
                                    and x["label"].startswith(cname + "."))
                        comp["cfg"] = dict(comp["cfg"], tied=dict(comp["cfg"].get("tied") or {},
                                           **{p: f"{cname}.{l['tie_to']}.{p}"}))
        if not temps:
            raise ValueError(f"step '{self.name}' has no components")
        self.templates = np.column_stack(temps)
        self.component = np.array(comp_idx)
        self.gas_component = np.array(is_gas)
        self.template_names = names
        self.moments = [c["moments"] for c in self.comps]
        self.gas_lines = gas_lines

        self.good = build_goodpixels(spectra, scfg, cfg, gas_lines)[self.sl]
        self.degree = int(scfg.get("degree", 4))
        self.mdegree = int(scfg.get("mdegree", 0))
        self.npoly = max(self.degree + 1, 0)
        self.regul = float(scfg.get("regul", 0))
        self.reg_dim = None
        if self.regul > 0 and self.frozen:
            log.warning(f"step '{self.name}': regul ignored, the template weights are frozen")
            self.regul = 0.0
        if self.regul > 0:
            first = self.tsets[0][1]
            if first.kind != "stars" or first.grid_shape is None:
                raise ValueError(f"step '{self.name}': regul needs a regular SSP grid as first component")
            self.reg_dim = first.grid_shape
        self.mc = int(scfg.get("mc", 0))
        self.mc_method = scfg.get("mc_method", "wild")
        self.mc_report = scfg.get("mc_report", "best")
        if self.mc_method not in ("wild", "gaussian") or self.mc_report not in ("best", "mean"):
            raise ValueError(f"step '{self.name}': mc_method wild|gaussian, mc_report best|mean")
        self.extra = dict(clean=bool(scfg.get("clean", False)))
        for k in ("linear_method", "bias", "global_search"):
            if k in scfg:
                self.extra[k] = scfg[k]
        self.extra.update(scfg.get("ppxf_kwargs") or {})
        self.dust_cfg = {k: scfg[k] for k in ("reddening", "gas_reddening") if scfg.get(k) is not None}
        self.dust_now, self.dust_keys = None, []     # per-bin pPXF ``dust`` list (set in run_step)
        self.T_now = None        # per-bin (templates, component, gas_component, expand) when frozen

        # ---- sky
        s = scfg.get("sky") or {}
        self.sky_mode = "from" if "from" in s else (s.get("mode", "combination") if s.get("library") else None)
        self.sky_cfg = s
        self.sky_labels, self.sky_matrix, self.sky_matrix_lin = [], None, None
        self.bin_sky, self.bin_now = None, None      # 'assigned': candidate of each bin
        if self.sky_mode == "assigned" and self.per_spaxel:
            raise ValueError(f"step '{self.name}': sky mode 'assigned' works on bins only; "
                             f"use sky: {{from: <bin step>}} in per-spaxel steps")
        if self.sky_mode in ("single", "combination", "assigned", "pca", "components"):
            lib = libs[s["library"]]
            self.sky_lib = lib
            if self.sky_mode in ("single", "combination", "assigned"):
                self.sky_matrix, self.sky_matrix_lin, self.sky_labels = lib.spectra(self.resample)
            elif self.sky_mode == "pca":
                self.sky_matrix, self.sky_matrix_lin, self.sky_labels = lib.pca(
                    self.resample, int(s.get("ncomp", 5)))
            else:
                self._comp_cache = {}
                ref = s.get("reference")
                if ref is not None and "reference_from" not in s:
                    ref = lib.labels.index(ref) if isinstance(ref, str) else int(ref)
                    self.sky_matrix, self.sky_matrix_lin, self.sky_labels = self.sky_components(ref)
        log.info(f"Step '{self.name}': {self.templates.shape[1]} templates, "
                 f"{len(self.comps)} components {[c['label'] for c in self.comps]}, "
                 f"sky={self.sky_mode}, pixels {self.good.sum()}/{self.good.size}")

    def assign_bins(self, cube, bins):
        """Sky mode 'assigned': the ONE sky of each bin comes from a map, not from a fit.

        ``sky.map`` is a FITS file on the full cube grid with an integer image ``SKY_CODE``
        (-1 = none) and a table ``SKY_FILES`` (CODE, FILE). Each FILE must be one of the
        library's candidates (same path, or a unique file name). A bin takes the sky of
        ``sky.bin_rule``: ``lowest`` (default: the lowest code among its spaxels) or
        ``majority`` (the code of most of its spaxels).
        """
        from pathlib import Path
        from astropy.io import fits
        s = self.sky_cfg
        with fits.open(s["map"]) as h:
            code = np.asarray(h["SKY_CODE"].data)
            tab = h["SKY_FILES"].data
            codes, files = np.asarray(tab["CODE"], int), [str(f).strip() for f in tab["FILE"]]
        if code.shape != tuple(cube.full_shape):
            raise ValueError(f"step '{self.name}': sky map {code.shape} != cube {cube.full_shape}")
        code = code[cube.yslice, cube.xslice].ravel().astype(int)
        lib_files = [str(Path(f).resolve()) for f in self.sky_lib.files]
        lib_names = [Path(f).name for f in lib_files]
        to_cand = {}
        for c, f in zip(codes, files):
            p = str(Path(f).resolve())
            if p in lib_files:
                to_cand[c] = lib_files.index(p)
            elif lib_names.count(Path(f).name) == 1:
                to_cand[c] = lib_names.index(Path(f).name)
            else:
                raise ValueError(f"step '{self.name}': sky {f} (code {c}) is not (uniquely) in "
                                 f"library '{s['library']}'")
        bid = bins["bin_id"]
        nb = int(bins["nbins"])
        sel = (bid >= 0) & (code >= 0)
        rule = s.get("bin_rule", "lowest")
        if rule == "lowest":
            best = np.full(nb, np.iinfo(int).max)
            np.minimum.at(best, bid[sel], code[sel])
            best = np.where(best == np.iinfo(int).max, -1, best)
        elif rule == "majority":
            u = np.unique(code[sel])
            cnt = np.zeros((nb, u.size), int)
            np.add.at(cnt, (bid[sel], np.searchsorted(u, code[sel])), 1)
            best = np.where(cnt.sum(1) > 0, u[np.argmax(cnt, 1)], -1)
        else:
            raise ValueError(f"step '{self.name}': bin_rule lowest|majority")
        self.bin_sky = np.array([to_cand.get(int(c), -1) for c in best])
        self.bin_code = best
        none = int((self.bin_sky < 0).sum())
        log.info(f"Step '{self.name}': assigned skies ({rule}) -> " + ", ".join(
            f"code {c}: {(best == c).sum()} bins" for c in np.unique(best[best >= 0]))
            + (f"; {none} bins without a sky (will fail)" if none else ""))

    def link(self, plans):
        """Resolve frozen weights: column of each template in the referenced step's weights."""
        self.goodpix_sl = {st: plans[st].sl for st in self.goodpix_from}
        self.frozen_idx = []
        for label, step, cols in self.frozen:
            other = plans[step]
            pos = {n: i for i, n in enumerate(other.template_names)
                   if not other.gas_component[i]}
            short = {n.split(":", 1)[1]: i for n, i in pos.items()}
            idx = np.array([pos.get(self.template_names[c], short.get(self.template_names[c].split(":", 1)[1], -1))
                            for c in cols])
            if (idx < 0).all():
                raise ValueError(f"step '{self.name}': no template of '{label}' is in step '{step}'")
            if (idx < 0).any():
                log.warning(f"step '{self.name}': {(idx < 0).sum()} templates of '{label}' "
                            f"not in step '{step}' (weight 0)")
            self.frozen_idx.append(idx)

    def frozen_templates(self, prev):
        """Per-bin template matrix with each frozen component collapsed to one column."""
        if not self.frozen:
            return None
        k_of = {c["label"]: k for k, c in enumerate(self.comps)}
        cols, comp, gas, blocks = [], [], [], {}
        for (label, step, fcols), idx in zip(self.frozen, self.frozen_idx):
            r = prev.get(step)
            if not r or not r.get("ok"):
                raise RuntimeError(f"needs the weights of step '{step}', which failed for this bin")
            w = np.where(idx >= 0, np.asarray(r["weights"])[np.clip(idx, 0, None)], 0.0)
            if w.sum() <= 0:
                raise RuntimeError(f"step '{step}' has zero stellar weights for this bin")
            w = w / w.sum()
            blocks[fcols[0]] = (fcols, w, k_of[label])
        T, expand = [], []
        frozen_cols = np.concatenate([b[0] for b in blocks.values()])
        for j in range(self.templates.shape[1]):
            if j in blocks:
                fcols, w, k = blocks[j]
                T.append(self.templates[:, fcols] @ w)
                expand.append((fcols, w))
                comp.append(k)
                gas.append(False)
            elif j not in frozen_cols:
                T.append(self.templates[:, j])
                expand.append(([j], np.ones(1)))
                comp.append(self.component[j])
                gas.append(self.gas_component[j])
        return np.column_stack(T), np.array(comp), np.array(gas), expand

    def full_weights(self, wfit):
        """Template weights of a fit, expanded back to every template of the step."""
        if self.T_now is None:
            return np.asarray(wfit, float)
        w = np.zeros(self.templates.shape[1])
        for x, (fcols, frac) in zip(wfit, self.T_now[3]):
            w[fcols] = x * frac
        return w

    @property
    def ntemp_fit(self):
        return self.templates.shape[1] if self.T_now is None else self.T_now[0].shape[1]

    def sky_components(self, ref):
        if ref not in self._comp_cache:
            from ..lsf import make_lsf
            lsf = make_lsf(self.sky_cfg.get("lsf") or {"model": "udf10"})
            self._comp_cache[ref] = self.sky_lib.components(ref, self.resample, lsf)
        return self._comp_cache[ref]

    # ------------------------------------------------------------- kinematics
    def kinematic_inputs(self, prev):
        """start, fixed, bounds, tied lists for pPXF, resolved against earlier results."""
        start, fixed = [], []
        for c in self.comps:
            m, cc = c["moments"], c["cfg"]
            default = [0.0, 100.0 if c["kind"] == "stars" else 50.0]
            st = _values(cc.get("start"), c, prev) if cc.get("start") is not None else default
            st = _pad(st, m)
            fx = [False] * m
            f = cc.get("fixed")
            if f is True:
                fx = [True] * m
            elif isinstance(f, list):
                fx = _pad([bool(x) for x in f], m, False)
            elif f:
                vals = _pad(_values(f, c, prev), m)
                params = f.get("params", PARAMS[:m]) if isinstance(f, dict) else PARAMS[:m]
                for p in params:
                    i = PARAMS.index(p.upper())
                    if i < m:
                        st[i], fx[i] = vals[i], True
            st[1] = max(st[1], self.velscale / 10)
            start.append(st)
            fixed.append(fx)

        offsets = np.cumsum([0] + self.moments)
        index = {f"{c['label']}.{PARAMS[i]}": offsets[k] + i
                 for k, c in enumerate(self.comps) for i in range(c["moments"])}
        tied = [[""] * m for m in self.moments]
        any_tied = False
        for k, c in enumerate(self.comps):
            for p, target in (c["cfg"].get("tied") or {}).items():
                key = target if target in index else target.replace(":", ".")
                if key not in index:
                    raise ValueError(f"step '{self.name}': tie target '{target}' unknown; "
                                     f"options: {sorted(index)}")
                i = PARAMS.index(p.upper())
                if index[key] == offsets[k] + i:      # e.g. gas-wide tie applied to its own target
                    continue
                tied[k][i] = f"p[{index[key]}]"
                any_tied = True

        bounds = None
        if any(c["cfg"].get("bounds") for c in self.comps):
            bounds = []
            for c, st in zip(self.comps, start):
                b = []
                for i in range(c["moments"]):
                    d = {"V": [st[0] - 2000, st[0] + 2000], "SIGMA": [self.velscale / 10, 1000]}
                    lo, hi = (c["cfg"].get("bounds") or {}).get(PARAMS[i], d.get(PARAMS[i], [-0.3, 0.3]))
                    b.append([min(lo, st[i]), max(hi, st[i])])
                bounds.append(b)
        return start, fixed, bounds, (tied if any_tied else None)

    def dust_inputs(self, prev):
        """pPXF ``dust`` list for this bin; values ``from`` earlier steps are resolved here."""
        dust, keys = [], []
        for key, comp, top in (("reddening", ~self.gas_component, 4.0),
                               ("gas_reddening", self.gas_component, 8.0)):
            spec = self.dust_cfg.get(key)
            if spec is None or not comp.any():
                continue
            spec = spec if isinstance(spec, dict) else {"start": spec}
            if "from" in spec:
                r = prev.get(spec["from"])
                if not r or not r.get("ok") or key not in r:
                    raise RuntimeError(f"needs {key} from step '{spec['from']}', which is missing")
                start = r[key]
            else:
                start = float(spec.get("start", 0.1))
            lo, hi = spec.get("bounds", [0.0, top])
            dust.append(dict(start=[start], bounds=[[min(lo, start), max(hi, start)]],
                             fixed=[bool(spec.get("fixed", False))], component=comp,
                             func=attenuation))
            keys.append(key)
        return (dust or None), keys

    # ------------------------------------------------------------------- pPXF
    def call_ppxf(self, gal, noise, goodpix, start, fixed, bounds, tied, sky, **over):
        gas = self.gas_component.any()
        moments = self.moments
        templates, component, gas_comp = self.templates, self.component, self.gas_component
        if self.T_now is not None:
            templates, component, gas_comp = self.T_now[:3]
        if len(self.comps) == 1:          # pPXF wants plain vectors for a single component
            start, fixed, moments = start[0], fixed[0], moments[0]
            bounds = bounds[0] if bounds is not None else None
            tied = tied[0] if tied is not None else None
        kw = dict(moments=moments, component=component, degree=self.degree,
                  mdegree=self.mdegree, velscale_ratio=self.grid.velscale_ratio,
                  goodpixels=goodpix, fixed=fixed, bounds=bounds, tied=tied, sky=sky,
                  gas_component=gas_comp if gas else None,
                  gas_names=np.array(self.template_names)[self.gas_component] if gas else None,
                  lam=np.exp(self.ln_lam_gal), lam_temp=self.grid.lam,
                  regul=self.regul, reg_dim=self.reg_dim, quiet=True, plot=False)
        if self.dust_now is not None:
            kw["dust"] = [dict(d) for d in self.dust_now]     # pPXF adds "sol" to these dicts
            if self.T_now is not None:
                for d, key in zip(kw["dust"], self.dust_keys):
                    d["component"] = gas_comp if key == "gas_reddening" else ~gas_comp
            if all(d["fixed"][0] for d in kw["dust"]) and np.all(np.concatenate(
                    [np.ravel(f) for f in (fixed if len(self.comps) > 1 else [fixed])])):
                # capfit fails with no free parameter: free A_V within a zero-width range
                d = kw["dust"][0]
                a = d["start"][0]
                d["fixed"], d["bounds"] = [False], [[a, a + 1e-6]]
        kw.update(self.extra)
        kw.update(over)
        return ppxf(templates, gal, noise, self.velscale, start, **kw)


def _subset_stars(ts, c):
    keep = np.ones(ts.n, bool)
    if c.get("age_range"):
        keep &= (ts.meta["age"] >= c["age_range"][0]) & (ts.meta["age"] <= c["age_range"][1])
    if c.get("metal_range"):
        keep &= (ts.meta["metal"] >= c["metal_range"][0]) & (ts.meta["metal"] <= c["metal_range"][1])
    if keep.all():
        return ts
    sub = ts.subset(np.flatnonzero(keep))
    ua, um = np.unique(sub.meta["age"]), np.unique(sub.meta["metal"])
    sub.grid_shape = (ua.size, um.size) if ua.size * um.size == sub.n else None
    return sub


def _pad(v, m, fill=0.0):
    v = list(v)[:m]
    return v + [fill] * (m - len(v))


def _values(spec, comp, prev):
    """Kinematic values from explicit list or an earlier step's result."""
    if isinstance(spec, (list, tuple)):
        return [float(x) for x in spec]
    step = spec if isinstance(spec, str) else spec["step"]
    r = prev.get(step)
    if r is None or not r.get("ok"):
        raise RuntimeError(f"needs step '{step}', which failed for this bin")
    label = spec.get("component") if isinstance(spec, dict) and spec.get("component") else comp["label"]
    kin = r["kin"]
    if label not in kin:
        # fall back: same kind (e.g. gas group missing in the reference step -> any gas; stars -> stars)
        cands = [k for k in kin if k.split(".")[0] == label.split(".")[0]] or \
                [k for k in kin if r["kinds"][k] == comp["kind"]]
        if not cands:
            raise RuntimeError(f"step '{step}' has no component '{label}' (has {list(kin)})")
        label = cands[0]
    return list(kin[label])


# ============================================================================ per-bin fit

def run_step(plan, gal_full, noise_full, valid_full, norm, prev, rng):
    sl = plan.sl
    gal, noise = gal_full[sl].copy(), noise_full[sl]
    good = plan.good & valid_full[sl]
    for st, rsl in plan.goodpix_sl.items():     # pixels clipped in an earlier step stay out
        r = prev.get(st)
        if not r or not r.get("ok"):
            raise RuntimeError(f"needs the good pixels of step '{st}', which failed")
        keep = np.ones(valid_full.size, bool)
        keep[rsl] = r["goodpix"][rsl]           # only inside that step's wavelength range
        good &= keep[sl]
    goodpix = np.flatnonzero(good)
    if goodpix.size < 50:
        raise RuntimeError("fewer than 50 good pixels")
    start, fixed, bounds, tied = plan.kinematic_inputs(prev)
    plan.dust_now, plan.dust_keys = plan.dust_inputs(prev)
    plan.T_now = plan.frozen_templates(prev)

    sky_fixed = None
    sky_info = {}
    mode = plan.sky_mode
    if mode == "from":
        ref = prev[plan.sky_cfg["from"]]
        if not ref.get("ok"):
            raise RuntimeError(f"needs step '{plan.sky_cfg['from']}', which failed")
        s_prev = np.nan_to_num(ref["sky_bestfit"][sl])
        if plan.sky_cfg.get("fixed", False):
            sky_fixed = s_prev
            gal = gal - sky_fixed
            sky = None
        else:
            sky = (s_prev / max(np.median(np.abs(s_prev)), 1e-30))[:, None]
        sky_info = dict(id=ref.get("sky", {}).get("id", -1))
    elif mode == "components" and plan.sky_matrix is None:
        r = prev[plan.sky_cfg["reference_from"]]
        sid = int(r["sky"]["id"])
        sky, _, labels = plan.sky_components(sid)
        sky_info = dict(id=sid, labels=labels)
    elif mode == "assigned":
        if plan.bin_sky is None or plan.bin_now is None:
            raise RuntimeError("sky mode 'assigned' without a bin assignment")
        sid = int(plan.bin_sky[plan.bin_now])
        if sid < 0:
            raise RuntimeError("no sky assigned to this bin")
        sky = plan.sky_matrix[:, [sid]]
        sky_info = dict(id=sid)
    else:
        sky = plan.sky_matrix

    if mode == "single":
        pp, sky_info = _select_single_sky(plan, gal, noise, goodpix, start, fixed, bounds, tied)
        sky = plan.sky_matrix[:, [sky_info["id"]]]
    else:
        pp = plan.call_ppxf(gal, noise, goodpix, start, fixed, bounds, tied, sky)

    res = _collect(plan, pp, sky, sky_fixed, norm, gal_full.size)
    for k, d in zip(plan.dust_keys, pp.dust or []):
        res[k] = float(d["sol"][0])
    if mode in ("single", "assigned"):
        w = np.zeros(plan.sky_matrix.shape[1])
        w[sky_info["id"]] = res["sky_weights"][0]
        res["sky_weights"] = w
    if mode in ("combination", "pca", "components"):
        res["sky"]["weights"] = res["sky_weights"]
        if mode == "combination":
            res["sky"]["id"] = int(np.argmax(res["sky_weights"]))
    res["sky"].update(sky_info)

    if plan.mc > 0:
        res["mc"], res["mc_mean"] = _monte_carlo(plan, pp, gal, noise, start, fixed, bounds,
                                                 tied, sky, norm, rng, res)
        if plan.mc_report == "mean":
            _use_mc_mean(res)
    return res


def _use_mc_mean(res):
    """Replace best-fit values by the Monte Carlo means (kinematics, A_V, populations, fluxes)."""
    for k, v in res["mc_mean"].items():
        if k in ("reddening", "gas_reddening"):
            res[k] = v
        elif k.startswith("pops."):
            res["pops"][k[5:]] = v
        elif k.endswith(".FLUX") and k[:-5] in (res.get("gas") or {}):
            res["gas"][k[:-5]]["FLUX"] = v
        else:
            label, p = k.rsplit(".", 1)
            if label in res["kin"] and p in PARAMS:
                kin = np.array(res["kin"][label], float)
                kin[PARAMS.index(p)] = v
                res["kin"][label] = kin


def _select_single_sky(plan, gal, noise, goodpix, start, fixed, bounds, tied):
    """Pick ONE sky candidate per bin.

    1) fit with all candidates together (gives kinematics + LOSVD-convolved templates);
    2) 'fast': for each candidate solve the bounded linear problem with the
       pPXF design matrix (templates fixed at 1)); 'full': one pPXF fit per candidate;
    3) refit with the best candidate.
    """
    S = plan.sky_matrix
    pre = plan.call_ppxf(gal, noise, goodpix, start, fixed, bounds, tied, S)
    g = pre.goodpixels
    sol = pre.sol if len(plan.comps) > 1 else [pre.sol]
    start2 = [list(s) for s in sol]
    nc = S.shape[1]
    chi2 = np.empty(nc)
    if plan.sky_cfg.get("selection", "fast") == "full":
        fits = []
        for k in range(nc):
            p = plan.call_ppxf(gal, noise, goodpix, start2, fixed, bounds, tied, S[:, [k]])
            chi2[k] = p.chi2
            fits.append(p)
        best = int(np.argmin(chi2))
        pp = fits[best]
    else:
        ncol = plan.npoly + plan.ntemp_fit
        base = pre.matrix[:, :ncol]
        lb = np.r_[np.full(plan.npoly, -np.inf), np.zeros(ncol - plan.npoly + 1)]
        b = gal[g] / noise[g]
        for k in range(nc):
            A = np.column_stack([base[g], S[g, k]]) / noise[g, None]
            r = lsq_linear(A, b, bounds=(lb, np.inf), method="bvls")
            chi2[k] = np.sum(r.fun**2) / g.size
        best = int(np.argmin(chi2))
        pp = plan.call_ppxf(gal, noise, goodpix, start2, fixed, bounds, tied, S[:, [best]])
    srt = np.sort(chi2)
    info = dict(id=best, chi2=chi2, dchi2=(srt[1] - srt[0]) * g.size if nc > 1 else np.nan)
    return pp, info


def _collect(plan, pp, sky, sky_fixed, norm, npix_full):
    sl = plan.sl
    ntemp = plan.ntemp_fit
    sol = pp.sol if len(plan.comps) > 1 else [pp.sol]
    err = pp.error if len(plan.comps) > 1 else [pp.error]
    scale = np.sqrt(max(pp.chi2, 1e-30))
    kin = {c["label"]: np.asarray(s, float) for c, s in zip(plan.comps, sol)}
    kin_err = {c["label"]: np.asarray(e, float) * scale for c, e in zip(plan.comps, err)}
    w = plan.full_weights(pp.weights[:ntemp])
    sky_w = np.asarray(pp.weights[ntemp:], float)

    def full(x):
        out = np.full(npix_full, np.nan)
        out[sl] = x
        return out

    gas_bf = pp.gas_bestfit if pp.gas_bestfit is not None else np.zeros_like(pp.bestfit)
    sky_bf = sky @ sky_w if sky is not None and sky_w.size else np.zeros_like(pp.bestfit)
    if sky_fixed is not None:
        sky_bf = sky_fixed
    bestfit = pp.bestfit + (sky_fixed if sky_fixed is not None else 0)
    mask = np.zeros(npix_full, bool)
    mask[sl.start + pp.goodpixels] = True

    res = dict(ok=True, kin=kin, kin_err=kin_err,
               kinds={c["label"]: c["kind"] for c in plan.comps},
               chi2=float(pp.chi2), weights=w, sky_weights=sky_w,
               bestfit=full(bestfit), gas_bestfit=full(gas_bf), sky_bestfit=full(sky_bf),
               goodpix=mask, sky=dict(id=-1, weight=float(sky_w.sum()) if sky_w.size else 0.0))

    from ..products.gas import line_fluxes
    from ..products.populations import population_quantities
    if plan.gas_component.any():
        res["gas"] = line_fluxes(plan, pp, kin, kin_err, bestfit - gas_bf - sky_bf, norm)
    res["pops"] = population_quantities(plan, w, norm)
    return res


def _monte_carlo(plan, pp, gal, noise, start, fixed, bounds, tied, sky, norm, rng, res0):
    """Monte Carlo realisations starting at the best fit; returns ({key: std}, {key: mean}).

    wild: best fit + residuals x random +-1 (Davidson & Flachaire 2008);
    gaussian: data + N(0, noise) (TardisPipeline).
    """
    from ..products.gas import line_fluxes
    from ..products.populations import population_quantities
    resid = gal - pp.bestfit
    sig = np.where(noise < 1e9, noise, 0.0)
    sol = pp.sol if len(plan.comps) > 1 else [pp.sol]
    st = [list(s) for s in sol]
    samples = {}
    for _ in range(plan.mc):
        if plan.mc_method == "gaussian":
            g = gal + rng.normal(0.0, 1.0, size=gal.size) * sig
        else:
            g = pp.bestfit + resid * rng.choice([-1.0, 1.0], size=resid.size)
        try:
            p = plan.call_ppxf(g, noise, pp.goodpixels, st, fixed, bounds, tied, sky, clean=False)
        except Exception:
            continue
        s = p.sol if len(plan.comps) > 1 else [p.sol]
        for c, v in zip(plan.comps, s):
            for i, x in enumerate(v):
                samples.setdefault(f"{c['label']}.{PARAMS[i]}", []).append(x)
        for k, d in zip(plan.dust_keys, p.dust or []):
            samples.setdefault(k, []).append(float(d["sol"][0]))
        w = plan.full_weights(p.weights[:plan.ntemp_fit])
        for k, v in population_quantities(plan, w, norm).items():
            samples.setdefault(f"pops.{k}", []).append(v)
        if plan.gas_component.any():
            kin = {c["label"]: np.asarray(v) for c, v in zip(plan.comps, s)}
            cont = p.bestfit - p.gas_bestfit
            for line, d in line_fluxes(plan, p, kin, res0["kin_err"], cont, norm).items():
                samples.setdefault(f"{line}.FLUX", []).append(d["FLUX"])
    return ({k: float(np.nanstd(v)) for k, v in samples.items()},
            {k: float(np.nanmean(v)) for k, v in samples.items()})
