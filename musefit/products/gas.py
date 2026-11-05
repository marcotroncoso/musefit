"""Emission-line fluxes, kinematics and equivalent widths from a pPXF gas fit."""
import numpy as np

from ..util import C_KMS


def line_fluxes(plan, pp, kin, kin_err, cont, norm):
    """Per-line quantities (``cont``: stellar continuum on the step's pixels). FLUX is the OBSERVED-frame integrated flux in cube
    units x Angstrom (e.g. 1e-20 erg/s/cm2); EW in rest-frame Angstrom (>0 = emission).

    pPXF ``gas_flux`` is a sum over pixels of the rest-frame spectrum, so it is
    multiplied by the rest-frame pixel size at the line and by (1+z).
    """
    out = {}
    gas_idx = np.flatnonzero(plan.gas_component)
    gflux = np.atleast_1d(pp.gas_flux)
    gerr = np.atleast_1d(pp.gas_flux_error)
    lam_gal = np.exp(plan.ln_lam_gal)
    for j, t in enumerate(gas_idx):
        owner = plan.template_names[t]
        comp = plan.comps[plan.component[t]]
        members = [l for l in plan.gas_lines if l["owner"] == owner]
        ratios = np.array([1.0 if l["label"] == owner else l["ratio"] for l in members])
        lam_owner = next(l["lam"] for l in members if l["label"] == owner)
        dlam = lam_owner * plan.velscale / C_KMS
        f_tot = gflux[j] * dlam * (1 + plan.z) * norm
        e_tot = gerr[j] * dlam * (1 + plan.z) * norm
        v, s = kin[comp["label"]][:2]
        ev, es = kin_err[comp["label"]][:2]
        for l, r in zip(members, ratios / ratios.sum()):
            i = np.argmin(np.abs(lam_gal - l["lam"] * np.exp(v / C_KMS)))
            c = cont[i] * norm if np.isfinite(cont[i]) else np.nan   # f_lambda, observed
            out[l["label"]] = dict(FLUX=f_tot * r, FLUX_ERR=e_tot * r, VEL=v, VEL_ERR=ev,
                                   SIGMA=s, SIGMA_ERR=es,
                                   EW=(f_tot * r / c / (1 + plan.z)) if c and c > 0 else np.nan)
    return out
