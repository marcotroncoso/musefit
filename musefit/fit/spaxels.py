"""Steps with ``per_spaxel: true``: every spaxel of the bins is fitted on its own, using the
results of the earlier (per-bin) steps of the bin it belongs to (TardisPipeline EMS_LINES=2)."""
import multiprocessing as mp

import numpy as np

from ..cube import MuseCube
from ..spectra import BinnedSpectra
from ..util import log
from . import chain


def run_spaxel_steps(cfg, cube, bins, lsf, spectra, plans, bin_results, ncpu):
    """Returns {step: {column: array}} with one entry per fitted spaxel (+ ID, X, Y, BIN_ID).

    The cube is read in slabs of rows (``run.spaxel_chunk`` spaxels) so the memory stays small.
    """
    rc = cfg["run"]
    nx, ny = cube.nx, cube.ny
    rows_per = max(1, int(rc.get("spaxel_chunk", 20000)) // nx)
    bid = bins["bin_id"]
    ntot = int((bid >= 0).sum())
    log.info(f"Per-spaxel steps {[p.name for p in plans]}: {ntot} spaxels in slabs of "
             f"{rows_per} rows on {ncpu} CPU(s)")
    # spaxel fits only need the scalar/kinematic parts of the bin results
    light = [None if r is None else {k: _strip(v) for k, v in r.items()} for r in bin_results]
    out = {p.name: {} for p in plans}
    try:
        from tqdm import tqdm
        bar = tqdm(total=ntot)
    except ImportError:          # pragma: no cover
        bar = None
    done = 0
    for r0 in range(0, ny, rows_per):
        r1 = min(r0 + rows_per, ny)
        loc = bid[r0 * nx:r1 * nx]
        use = np.flatnonzero(loc >= 0)
        if use.size == 0:
            continue
        sub = MuseCube(dict(cfg["data"], crop=[cube.x0, cube.x0 + nx, cube.y0 + r0, cube.y0 + r1]))
        b = dict(bin_id=np.full(loc.size, -1), nbins=use.size)
        b["bin_id"][use] = np.arange(use.size)
        sp = BinnedSpectra(sub, b, cfg, lsf)
        xs, ys = sub.x[use], sub.y[use]
        sub.close()
        if sp.npix != spectra.npix:
            raise RuntimeError("spaxel spectra are not on the grid of the bins")
        parent = loc[use]
        chain.init_spaxel_globals(plans, sp, parent, light, rc["seed"], done)
        rows = [None] * use.size
        if ncpu > 1:
            with mp.get_context("fork").Pool(ncpu) as pool:
                for j, r in pool.imap_unordered(chain.fit_spaxel, range(use.size),
                                                chunksize=rc["chunksize"]):
                    rows[j] = r
                    bar is not None and bar.update()
        else:
            for j in range(use.size):
                rows[j] = chain.fit_spaxel(j)[1]
                bar is not None and bar.update()
        ids = ys * cube.full_shape[1] + xs
        for p in plans:
            _append(out[p.name], [r[p.name] for r in rows],
                    dict(ID=ids, X=xs, Y=ys, BIN_ID=parent))
        done += use.size
    bar is not None and bar.close()
    return {k: _finish(v) for k, v in out.items()}


def _strip(v):
    if isinstance(v, dict):
        return {k: x for k, x in v.items() if k not in ("bestfit", "gas_bestfit")}
    return v


def _append(acc, rows, base):
    """Accumulate rows (list of dicts) as lists of column chunks; missing values -> NaN."""
    n = len(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    chunk = dict(base)
    for k in keys:
        if k == "OK":
            chunk[k] = np.array([bool(r.get(k, False)) for r in rows])
        else:
            chunk[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    nprev = sum(len(c) for c in acc.get("ID", []))
    for k, v in chunk.items():
        if k not in acc:       # new column: pad earlier chunks
            acc[k] = [np.full(nprev, False if k == "OK" else np.nan)] if nprev else []
        acc[k].append(v)
    for k in acc:
        if k not in chunk:
            acc[k].append(np.full(n, np.nan))


def _finish(acc):
    return {k: np.concatenate(v) for k, v in acc.items()}
