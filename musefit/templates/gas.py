"""Gas emission-line templates.

Library config keys
-------------------
type   gas
setup  GIST/TardisPipeline ``emission_lines.setup`` file, or ``default``
       (copy of the TardisPipeline file), or omit and give ``lines``
lines  YAML list, e.g.::

         - {name: Ha,  lam: 6562.79, group: balmer}
         - {name: Hb,  lam: 4861.35, group: balmer}
         - {name: NII, lam: 6583.45, group: nii}
         - {name: NII, lam: 6548.05, ratio_to: NII6583, ratio: 0.34}

intrinsic  true (default): Gaussians have the instrumental LSF width, so pPXF
           returns the intrinsic sigma; false: delta functions (observed sigma)

Setup-file modes (column 5): ``f`` free; ``kNN`` kinematics tied to line NN;
``aNN`` kinematics tied and flux ratio fixed (A_i) -> same template as NN;
``vNN`` / ``sNN`` only velocity / sigma tied to line NN.
Every kinematic group becomes one pPXF component named after its leading line.
"""
from pathlib import Path

import numpy as np

from ..util import gaussian_pixel_integrated, log
from .base import TemplateSet

DEFAULT_SETUP = Path(__file__).resolve().parents[1] / "data" / "emission_lines.setup"


def read_lines(spec):
    """Return a list of line dicts {index, name, lam, action, mode, ref, ratio, label}."""
    if isinstance(spec, list):
        return _from_yaml(spec)
    path = DEFAULT_SETUP if spec in (None, "default") else Path(spec)
    lines = []
    for raw in path.read_text().splitlines():
        s = raw.split("#")[0].split()
        if len(s) < 6:
            continue
        idx, name, lam, action, mode, ratio = int(s[0]), s[1], float(s[2]), s[3], s[4], float(s[5])
        kind = mode[0]
        ref = int(mode[1:]) if len(mode) > 1 else None
        lines.append(dict(index=idx, name=name, lam=lam, action=action, mode=kind,
                          ref=ref, ratio=ratio, label=f"{name}{int(lam)}"))
    return lines


def _from_yaml(items):
    lines, leaders = [], {}
    for i, it in enumerate(items):
        lab = it.get("label", f"{it['name']}{int(it['lam'])}")
        lines.append(dict(index=i, name=it["name"], lam=float(it["lam"]),
                          action=it.get("action", "f"), mode="f", ref=None,
                          ratio=float(it.get("ratio", 1.0)), label=lab, group=it.get("group")))
    by_label = {l["label"]: l for l in lines}
    for l, it in zip(lines, items):
        if it.get("ratio_to"):
            l["mode"], l["ref"] = "a", by_label[it["ratio_to"]]["index"]
        elif l["group"] is not None:
            if l["group"] in leaders:
                l["mode"], l["ref"] = "k", leaders[l["group"]]
            else:
                leaders[l["group"]] = l["index"]
    return lines


def _resolve(lines):
    """Template owner (for 'a' lines) and kinematic group leader of every fitted line."""
    by_idx = {l["index"]: l for l in lines}

    def owner(l):
        return owner(by_idx[l["ref"]]) if l["mode"] == "a" else l

    def leader(l):
        if l["mode"] in ("k", "a"):
            return leader(by_idx[l["ref"]])
        return l

    for l in lines:
        if l["action"] != "f":
            continue
        if l["mode"] in ("k", "a", "v", "s") and l["ref"] not in by_idx:
            raise ValueError(f"line {l['label']} refers to missing line {l['ref']}")
        l["owner"] = owner(l)["label"]
        l["group"] = leader(l)["label"]
        if l["mode"] in ("v", "s"):
            l["tie_to"] = leader(by_idx[l["ref"]])["label"]
    return [l for l in lines if l["action"] == "f"]


def load_gas(name, cfg, grid):
    lines = _resolve(read_lines(cfg.get("lines") or cfg.get("setup", "default")))
    lines = [l for l in lines if grid.lam[0] < l["lam"] < grid.lam[-1]]
    owners = [l for l in lines if l["mode"] != "a"]
    intrinsic = cfg.get("intrinsic", True)
    temps = np.zeros((grid.lam.size, len(owners)))
    for j, o in enumerate(owners):
        for l in lines:
            if l["owner"] == o["label"]:
                fwhm = grid.fwhm_gal(l["lam"]) if intrinsic else 0.0
                sig = max(fwhm / 2.3548, 1e-3 * l["lam"] * grid.velscale / 3e5)
                temps[:, j] += (l["ratio"] if l is not o else 1.0) * \
                    gaussian_pixel_integrated(grid.edges, l["lam"], sig)
    meta = dict(lam=np.array([o["lam"] for o in owners]),
                group=np.array([o["group"] for o in owners]))
    log.info(f"Gas library '{name}': {len(owners)} templates, groups {sorted(set(meta['group']))}")
    return TemplateSet(name, "gas", temps, [o["label"] for o in owners], meta, None, lines)
