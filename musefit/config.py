"""YAML configuration: defaults, path resolution and validation.

See ``examples/*.yaml`` for annotated configurations.
"""
import copy
from pathlib import Path

import yaml

DEFAULTS = {
    # nice: process priority increment; threads_per_worker: BLAS threads per worker, so the
    # run uses ncpu * threads_per_worker cores in total
    "run": {"name": "musefit_run", "output_dir": ".", "ncpu": 1, "overwrite": False,
            "chunksize": 4, "seed": 42, "nice": 10, "threads_per_worker": 1,
            "spaxel_chunk": 20000},       # spaxels read at once by per_spaxel steps
    "data": {"cube": None, "ext_data": "DATA", "ext_stat": "STAT", "redshift": 0.0,
             "ebv": 0.0, "rv": 3.1, "ext_law": "ccm89", "crop": None, "min_valid_frac": 0.8,
             "spaxel_mask": None},
    "lsf": {"model": "udf10"},
    "binning": {"method": "voronoi", "snr_window": [5300.0, 5500.0], "target_snr": 50.0,
                "min_snr": 0.0, "path": None, "sky_for_snr": None,
                "match": "auto", "shift": None, "apply_min_snr": False},
    # lam_range is REST-frame [A]; velscale None -> keep the number of cube channels
    "spectra": {"lam_range": [4800.0, 7000.0], "velscale": None, "velscale_ratio": 1,
                "template_margin": 0.03},
    "masks": {"sky_lines": "default", "telluric": "default", "emission_halfwidth": 400.0},
    "libraries": {},
    "steps": [],
    "export": {"gist": None, "cubes": []},     # cubes: [{step: kin, kinds: [sky, skysub]}]
}

PATH_KEYS = {("data", "cube"), ("data", "spaxel_mask"), ("binning", "path"),
             ("binning", "sky_for_snr"), ("run", "output_dir"), ("lsf", "path")}
LIB_PATH_KEYS = ("path", "setup", "files", "reference", "fwhm_file", "masses_file",
                 "exposures", "model_dir", "cache_dir")


def _merge(base, new):
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve(p, root):
    if p is None or not isinstance(p, str) or p in ("default", "cube"):
        return p
    p = Path(p).expanduser()
    return str(p if p.is_absolute() else (root / p))


def load_config(path_or_dict, root=None):
    """Load a YAML file (or dict), merge with defaults and resolve relative paths."""
    if isinstance(path_or_dict, dict):
        user = copy.deepcopy(path_or_dict)
        root = Path(root or ".").resolve()
    else:
        path = Path(path_or_dict).resolve()
        user = yaml.safe_load(path.read_text())
        root = Path(root or path.parent)
    cfg = _merge(DEFAULTS, user)

    for sec, key in PATH_KEYS:
        if key in cfg.get(sec, {}):
            cfg[sec][key] = _resolve(cfg[sec][key], root)
    for lib in cfg["libraries"].values():
        for key in LIB_PATH_KEYS:
            if key in lib:
                v = lib[key]
                lib[key] = [_resolve(x, root) for x in v] if isinstance(v, list) else _resolve(v, root)
    for key in ("sky_lines", "telluric"):
        v = cfg["masks"][key]
        if isinstance(v, str):
            cfg["masks"][key] = _resolve(v, root)
    validate(cfg)
    return cfg


def validate(cfg):
    if not cfg["data"]["cube"]:
        raise ValueError("config: data.cube is required")
    if not cfg["steps"]:
        raise ValueError("config: at least one entry in 'steps' is required")
    names = [s.get("name") for s in cfg["steps"]]
    if None in names or len(set(names)) != len(names):
        raise ValueError(f"config: every step needs a unique 'name' (got {names})")
    seen = set()
    spax = {s["name"] for s in cfg["steps"] if s.get("per_spaxel")}
    for s in cfg["steps"]:
        if not s.get("per_spaxel") and spax & set(_step_refs(s)):
            raise ValueError(f"step '{s['name']}' (per bin) cannot use per_spaxel steps "
                             f"{sorted(spax & set(_step_refs(s)))}")
        for ref in _step_refs(s):
            if ref not in seen:
                raise ValueError(f"step '{s['name']}' refers to '{ref}', which is not an earlier step")
        for c in (s.get("components") or {}).values():
            lib = c.get("library")
            if lib is not None and lib not in cfg["libraries"]:
                raise ValueError(f"step '{s['name']}': unknown library '{lib}'")
        sky = s.get("sky") or {}
        if sky.get("library") and sky["library"] not in cfg["libraries"]:
            raise ValueError(f"step '{s['name']}': unknown sky library '{sky['library']}'")
        seen.add(s["name"])
    if cfg["binning"]["method"] not in ("voronoi", "from_file", "spaxel", "integrated"):
        raise ValueError("binning.method must be voronoi | from_file | spaxel | integrated")


def _step_refs(step):
    """Names of earlier steps referenced by ``step`` (start/fixed/from/...)."""
    refs = []

    def grab(v):
        if isinstance(v, str):
            refs.append(v)
        elif isinstance(v, dict) and isinstance(v.get("step"), str):
            refs.append(v["step"])

    for c in (step.get("components") or {}).values():
        grab(c.get("start"))
        grab(c.get("fixed"))
        w = c.get("weights")
        refs += [w] if isinstance(w, str) else ([w["from"]] if isinstance(w, dict) else [])
        for g in (c.get("groups") or {}).values():
            grab(g.get("start"))
            grab(g.get("fixed"))
    sky = step.get("sky") or {}
    grab(sky.get("from"))
    grab(sky.get("reference_from"))
    grab(step.get("from"))
    for k in ("reddening", "gas_reddening"):
        if isinstance(step.get(k), dict) and "from" in step[k]:
            refs.append(step[k]["from"])
    for m in step.get("mask") or []:
        if isinstance(m, dict) and "goodpix" in m:
            refs.append(m["goodpix"])
    return refs


def dump_config(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
