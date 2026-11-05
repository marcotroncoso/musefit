"""Command line: ``musefit run cfg.yaml``, ``musefit cubes RUN STEP``, ``musefit gist RUN``, ``musefit info cfg.yaml``."""
import argparse
import os

# one BLAS thread per process unless the user says otherwise (set before numpy is imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="musefit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a configuration")
    r.add_argument("config")
    r.add_argument("--ncpu", type=int)
    r.add_argument("--bins", help="subset for tests, e.g. 0:50 or 3,7,9")
    c = sub.add_parser("cubes", help="write model cubes for a step")
    c.add_argument("run_dir")
    c.add_argument("step")
    c.add_argument("--kinds", default="sky,skysub", help="sky,skysub,bestfit,residual,gas,stars,gassub")
    g = sub.add_parser("gist", help="(re)export GIST/TardisPipeline-style files")
    g.add_argument("run_dir")
    i = sub.add_parser("info", help="bins, templates and step setup without fitting")
    i.add_argument("config")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        from .pipeline import run
        subset = None
        if a.bins:
            subset = (range(*map(int, a.bins.split(":"))) if ":" in a.bins
                      else [int(x) for x in a.bins.split(",")])
        run(a.config, bins_subset=subset, ncpu=a.ncpu)
    elif a.cmd == "cubes":
        from .output.cubes import write_cubes
        write_cubes(a.run_dir, a.step, a.kinds.split(","))
    elif a.cmd == "gist":
        from pathlib import Path
        from .config import load_config
        from .output.gist import export_gist
        cfg = load_config(Path(a.run_dir) / "config.yaml")
        export_gist(a.run_dir, cfg["export"]["gist"] or {}, cfg["data"]["redshift"], cfg["run"]["name"])
    elif a.cmd == "info":
        import logging
        from .config import load_config
        from .pipeline import prepare
        from .util import log
        log.addHandler(logging.StreamHandler())
        log.setLevel(logging.INFO)
        P = prepare(load_config(a.config))
        sp = P["spectra"]
        print(f"bins: {sp.nbins}  pixels: {sp.npix}  velscale: {sp.velscale:.2f} km/s  "
              f"rest range {sp.lam[0]:.1f}-{sp.lam[-1]:.1f} A  cube sky-subtracted: {P['cube'].sky_subtracted}")
        for p in P["plans"]:
            if p.type == "ppxf":
                print(f"step {p.name}: comps {[c['label'] for c in p.comps]}, moments {p.moments}, "
                      f"{p.templates.shape[1]} templates, sky {p.sky_mode} ({len(p.sky_labels)} cand.)")


if __name__ == "__main__":
    main()
