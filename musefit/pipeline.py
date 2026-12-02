"""Top-level driver: config -> bins -> spectra -> templates -> chained fits -> outputs."""
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from .binning import compute_bins
from .config import dump_config, load_config
from .cube import MuseCube
from .fit import chain
from .fit.step import StepPlan
from .lsf import make_lsf
from .output.native import write_bins, write_spaxel_step, write_spectra, write_step
from .spectra import BinnedSpectra
from .templates.base import TemplateGrid
from .templates.registry import Libraries
from .util import log


def _setup_logging(run_dir):
    log.setLevel(logging.INFO)
    for h in list(log.handlers):
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(Path(run_dir) / "musefit.log")):
        h.setFormatter(fmt)
        log.addHandler(h)


def _be_nice(rc):
    """Lower priority and cap BLAS threads: ncpu workers x threads_per_worker cores in total."""
    target = int(rc.get("nice") or 0)        # absolute niceness (no stacking with `nice`)
    cur = os.nice(0)
    if target > cur:
        os.nice(target - cur)
    from threadpoolctl import threadpool_limits
    threadpool_limits(int(rc.get("threads_per_worker", 1)))


def _check_load(ncpu, rc):
    n = os.cpu_count() or 1
    free = n - os.getloadavg()[0]
    need = ncpu * int(rc.get("threads_per_worker", 1))
    if need > free:
        log.warning(f"Requested {need} cores but only ~{max(free, 0):.0f} of {n} are idle "
                    f"(load {os.getloadavg()[0]:.0f}); consider lowering run.ncpu")


def prepare(cfg):
    """Read cube, bin, co-add and build step plans (no fitting). Returns a dict."""
    cube = MuseCube(cfg["data"])
    lsf = make_lsf(cfg["lsf"])
    bins = compute_bins(cube, cfg)
    spectra = BinnedSpectra(cube, bins, cfg, lsf)
    grid = TemplateGrid(spectra, cfg)
    libs = Libraries(cfg, grid)
    plans = [StepPlan(s, cfg, spectra, grid, libs) for s in cfg["steps"]]
    by_name = {p.name: p for p in plans}
    for p in plans:
        if p.type == "ppxf":
            p.link(by_name)
            if p.sky_mode == "assigned":
                p.assign_bins(cube, bins)
    return dict(cube=cube, lsf=lsf, bins=bins, spectra=spectra, grid=grid, libs=libs, plans=plans)


def run(config, bins_subset=None, ncpu=None):
    """Run a full analysis. ``config``: YAML path or dict. ``bins_subset``: optional list of bin
    indices to fit (quick tests; other bins are written as failed)."""
    cfg = load_config(config)
    rc = cfg["run"]
    run_dir = Path(rc["output_dir"]) / rc["name"]
    if run_dir.exists() and any(run_dir.iterdir()) and not rc["overwrite"]:
        raise FileExistsError(f"{run_dir} exists; set run.overwrite: true")
    run_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir)
    _be_nice(rc)          # inherited by the forked workers
    dump_config(cfg, run_dir / "config.yaml")
    t0 = time.time()

    P = prepare(cfg)
    cube, bins, spectra = P["cube"], P["bins"], P["spectra"]
    plans = [p for p in P["plans"] if not p.per_spaxel]
    spax_plans = [p for p in P["plans"] if p.per_spaxel]
    write_bins(run_dir, cube, bins, spectra)
    write_spectra(run_dir, spectra)

    todo = list(range(spectra.nbins)) if bins_subset is None else list(bins_subset)
    ncpu = ncpu or rc["ncpu"]
    _check_load(ncpu, rc)
    log.info(f"Fitting {len(todo)} bins x {len(plans)} steps on {ncpu} CPU(s)")
    chain.init_globals(plans, spectra, rc["seed"])
    results = [None] * spectra.nbins
    try:
        from tqdm import tqdm
    except ImportError:          # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731
    if ncpu > 1:
        ctx = mp.get_context("fork")      # workers inherit templates/spectra without pickling
        with ctx.Pool(ncpu) as pool:
            for j, res in tqdm(pool.imap_unordered(chain.fit_bin, todo, chunksize=rc["chunksize"]),
                               total=len(todo)):
                results[j] = res
    else:
        for j in tqdm(todo):
            results[j] = chain.fit_bin(j)[1]

    skipped = dict(ok=False, error="not fitted")
    for plan in plans:
        step_res = [(r or {}).get(plan.name, skipped) for r in results]
        nok = sum(bool(r.get("ok")) for r in step_res)
        log.info(f"Step '{plan.name}': {nok}/{len(todo)} bins OK")
        bad = [r for r in step_res if not r.get("ok") and r.get("error") != "not fitted"]
        if bad:
            log.warning(f"  first failure in '{plan.name}': {bad[0]['error']}\n{bad[0].get('trace', '')}")
        write_step(run_dir, plan, step_res, spectra, cube, bins)

    if spax_plans:
        from .fit.spaxels import run_spaxel_steps
        if bins_subset is not None:
            log.warning("bins subset: per-spaxel steps only fit the spaxels of those bins")
        tabs = run_spaxel_steps(cfg, cube, bins, P["lsf"], spectra, spax_plans, results, ncpu)
        for plan in spax_plans:
            t = tabs[plan.name]
            log.info(f"Step '{plan.name}' (per spaxel): {int(t['OK'].sum()) if 'OK' in t else 0}"
                     f"/{len(t.get('ID', []))} spaxels OK")
            write_spaxel_step(run_dir, plan, t, spectra, cube)

    if cfg["export"].get("gist"):
        from .output.gist import export_gist
        export_gist(run_dir, cfg["export"]["gist"], cfg["data"]["redshift"], rc["name"])
    for kind_cfg in cfg["export"].get("cubes") or []:
        from .output.cubes import write_cubes
        write_cubes(run_dir, kind_cfg["step"], kind_cfg.get("kinds", ["sky", "skysub"]))
    cube.close()
    log.info(f"Done in {time.time() - t0:.0f} s -> {run_dir}")
    return run_dir
