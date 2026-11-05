"""Small numerical helpers shared by all modules."""
import logging

import numpy as np

C_KMS = 299792.458
log = logging.getLogger("musefit")


def edges_from_centres(x):
    """Pixel edges for (possibly non-uniform) pixel centres."""
    x = np.asarray(x, dtype=float)
    mid = 0.5 * (x[1:] + x[:-1])
    return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])


def rebin(lam_in, spec_in, edges_out, fill=np.nan):
    """Flux-density conserving rebinning onto arbitrary output pixel edges.

    ``spec_in`` is a flux density (per Angstrom) sampled at pixel centres
    ``lam_in``; it can be 1D (npix,) or 2D (npix, nspec). The cumulative
    integral is interpolated at the output edges, so the integrated flux in
    every output pixel is exact for piecewise-constant input. Output pixels
    not fully covered by the input get ``fill``.
    """
    lam_in = np.asarray(lam_in, dtype=float)
    spec = np.asarray(spec_in, dtype=float)
    one_d = spec.ndim == 1
    if one_d:
        spec = spec[:, None]
    e_in = edges_from_centres(lam_in)
    cum = np.zeros((e_in.size, spec.shape[1]))
    cum[1:] = np.cumsum(spec * np.diff(e_in)[:, None], axis=0)

    edges_out = np.asarray(edges_out, dtype=float)
    pos = np.clip(np.searchsorted(e_in, edges_out) - 1, 0, e_in.size - 2)
    frac = ((edges_out - e_in[pos]) / (e_in[pos + 1] - e_in[pos]))[:, None]
    cum_out = cum[pos] * (1 - frac) + cum[pos + 1] * frac
    out = np.diff(cum_out, axis=0) / np.diff(edges_out)[:, None]

    bad = (edges_out[:-1] < e_in[0]) | (edges_out[1:] > e_in[-1])
    out[bad] = fill
    return out[:, 0] if one_d else out


def rebin_matrix(lam_in, edges_out):
    """Sparse (n_out, n_in) matrix W with W[i, j] = overlap(out_i, in_j) / width(out_i).

    ``W @ spec`` rebins a flux density; ``(W**2) @ var`` propagates independent
    per-pixel variances exactly (``rebin`` + variance scaling would ignore the
    fractional overlaps and overestimate the noise by up to ~20%).
    """
    import scipy.sparse as sp
    e_in = edges_from_centres(lam_in)
    e_out = np.asarray(edges_out, float)
    rows, cols, vals = [], [], []
    j0 = np.clip(np.searchsorted(e_in, e_out[:-1], side="right") - 1, 0, e_in.size - 2)
    j1 = np.clip(np.searchsorted(e_in, e_out[1:], side="left"), 1, e_in.size - 1)
    for i in range(e_out.size - 1):
        js = np.arange(j0[i], j1[i])
        ov = np.minimum(e_in[js + 1], e_out[i + 1]) - np.maximum(e_in[js], e_out[i])
        ok = ov > 0
        rows.append(np.full(ok.sum(), i))
        cols.append(js[ok])
        vals.append(ov[ok] / (e_out[i + 1] - e_out[i]))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(e_out.size - 1, lam_in.size))


def log_grid(lam_min, lam_max, velscale):
    """Log-uniform grid with step ``velscale`` [km/s]: returns (ln_lam centres, lam edges)."""
    dln = velscale / C_KMS
    npix = int(np.floor(np.log(lam_max / lam_min) / dln))
    ln_edges = np.log(lam_min) + dln * np.arange(npix + 1)
    ln_lam = 0.5 * (ln_edges[1:] + ln_edges[:-1])
    return ln_lam, np.exp(ln_edges)


def ln_edges_from_centres(ln_lam):
    d = ln_lam[1] - ln_lam[0]
    return np.exp(np.append(ln_lam - d / 2, ln_lam[-1] + d / 2))


def gaussian_pixel_integrated(lam_edges, lam0, sigma_aa):
    """Unit-area Gaussian (in Angstrom) integrated over pixels; returns flux density per Angstrom."""
    from scipy.special import erf
    x = (lam_edges - lam0) / (np.sqrt(2) * sigma_aa)
    cdf = 0.5 * (1 + erf(x))
    return np.diff(cdf) / np.diff(lam_edges)


def ranges_to_mask(lam, ranges):
    """Boolean mask, True inside any of the [lo, hi] ranges."""
    m = np.zeros(lam.shape, dtype=bool)
    for lo, hi in ranges or []:
        m |= (lam >= lo) & (lam <= hi)
    return m


def ccm89(lam_aa, rv=3.1, law="ccm89"):
    """Cardelli, Clayton & Mathis (1989) A_lambda / A_V (optical/NIR, air wavelengths fine).
    ``law="odonnell94"`` uses the O'Donnell (1994) optical coefficients instead."""
    x = 1e4 / np.asarray(lam_aa, dtype=float)
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    ir = x < 1.1
    a[ir], b[ir] = 0.574 * x[ir] ** 1.61, -0.527 * x[ir] ** 1.61
    op = (x >= 1.1) & (x < 3.3)
    y = x[op] - 1.82
    a[op] = (1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
             + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7)
    b[op] = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
             - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7)
    if law == "odonnell94":
        a[op] = (1 + 0.104 * y - 0.609 * y**2 + 0.701 * y**3 + 1.137 * y**4 - 1.718 * y**5
                 - 0.827 * y**6 + 1.647 * y**7 - 0.505 * y**8)
        b[op] = (1.952 * y + 2.908 * y**2 - 3.989 * y**3 - 7.985 * y**4 + 11.102 * y**5
                 + 5.491 * y**6 - 10.805 * y**7 + 3.347 * y**8)
    elif law != "ccm89":
        raise ValueError(f"data.ext_law must be ccm89 | odonnell94 (got {law!r})")
    return a + b / rv
