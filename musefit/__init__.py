"""musefit: flexible, step-chained pPXF analysis of MUSE cubes.

Typical use::

    musefit run config.yaml            # command line
    from musefit import run, MusefitRun
    run("config.yaml")
    r = MusefitRun("path/to/run_dir")
    vmap = r.map("kin", "stars.V")
"""
from .pipeline import run
from .output.reader import MusefitRun

__all__ = ["run", "MusefitRun"]
__version__ = "0.1.0"
