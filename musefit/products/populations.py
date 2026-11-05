"""Light- and mass-weighted ages / metallicities from template weights."""
import numpy as np


def population_quantities(plan, weights, norm):
    """For every stellar component with (age, metal) metadata.

    Light weights are the pPXF weights (templates normalised in ``norm_range``),
    mass weights = weight / flux_norm * M(*+remnants). ``MASS`` is in template
    mass units x cube flux units (multiply by 4 pi D^2 / template luminosity unit
    to obtain solar masses).

    With ``pops: {age_split: <Gyr>}`` in the step, the same quantities are also given for the
    young (``*_YOUNG``, age < split) and old (``*_OLD``) templates, plus their light and
    mass fractions (``LFRAC_*``, ``MFRAC_*``).
    """
    out = {}
    split = (plan.cfg.get("pops") or {}).get("age_split")     # Gyr
    nstars = sum(ts.kind == "stars" for _, ts, _ in plan.tsets)
    for cname, ts, i0 in plan.tsets:
        if ts.kind != "stars" or "age" not in ts.meta or not np.isfinite(ts.meta["age"]).all():
            continue
        w = np.clip(weights[i0:i0 + ts.n], 0, None)
        if w.sum() <= 0:
            continue
        la, z = np.log10(ts.meta["age"] * 1e9), ts.meta["metal"]
        m = w / ts.meta["flux_norm"] * ts.meta["mass"]
        p = "" if nstars == 1 else f"{cname}."
        out.update(_averages(w, m, la, z, p, "", norm))
        if split:
            young = ts.meta["age"] < float(split)
            for sel, suf in ((young, "_YOUNG"), (~young, "_OLD")):
                out.update(_averages(np.where(sel, w, 0), np.where(sel, m, 0), la, z, p, suf, norm))
                out[f"{p}LFRAC{suf}"] = float(w[sel].sum() / w.sum())     # light fraction
                out[f"{p}MFRAC{suf}"] = float(m[sel].sum() / m.sum())     # mass fraction
    return out


def _averages(w, m, la, z, p, suf, norm):
    keys = ("LOGAGE_LW", "Z_LW", "LOGAGE_MW", "Z_MW", "MASS")
    if w.sum() <= 0 or m.sum() <= 0:
        return {f"{p}{k}{suf}": (0.0 if k == "MASS" else np.nan) for k in keys}
    lw, mw = w / w.sum(), m / m.sum()
    vals = (lw @ la, lw @ z, mw @ la, mw @ z, m.sum() * norm)
    return {f"{p}{k}{suf}": float(v) for k, v in zip(keys, vals)}
