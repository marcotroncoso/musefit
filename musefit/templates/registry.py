"""Library registry: maps the ``type`` of a library config to a loader.

Add your own template source with::

    from musefit.templates.registry import register
    @register("my_type")
    def load_my_lib(name, cfg, grid):   # -> TemplateSet (stars/gas) on grid.ln_lam
        ...

and use ``type: my_type`` in the YAML ``libraries`` section.
"""
from .gas import load_gas
from .sky import SkyLibrary
from .skycalc import SkyCalcLibrary
from .ssp import load_ssp

LOADERS = {"ssp": load_ssp, "ssp_npz": load_ssp, "gas": load_gas}


def register(type_name):
    def deco(fn):
        LOADERS[type_name] = fn
        return fn
    return deco


class Libraries:
    """Loads each library once, the first time a step needs it."""

    def __init__(self, cfg, grid):
        self.cfg, self.grid = cfg["libraries"], grid
        self.cube_path = (cfg.get("data") or {}).get("cube")
        self.run_lsf = cfg.get("lsf")
        self._cache = {}

    def __getitem__(self, name):
        if name not in self._cache:
            c = self.cfg[name]
            if c["type"] == "sky":
                self._cache[name] = SkyLibrary(name, c)
            elif c["type"] == "skycalc":
                self._cache[name] = SkyCalcLibrary(name, c, self.cube_path, self.run_lsf)
            elif c["type"] in LOADERS:
                self._cache[name] = LOADERS[c["type"]](name, c, self.grid)
            else:
                raise ValueError(f"Unknown library type '{c['type']}' (known: "
                                 f"{sorted(LOADERS) + ['sky', 'skycalc']})")
        return self._cache[name]
