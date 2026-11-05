"""MUSE line-spread function models: FWHM [Angstrom] at OBSERVED wavelength."""
import numpy as np

# Tabulated MUSE pipeline LSF (from TardisPipeline readData/MUSE_WFM.py)
_PIPE_LAM = np.linspace(4650.0, 9300.00016785, 30)
_PIPE_FWHM = np.array([
    2.71341653, 2.67218614, 2.63285769, 2.59554322, 2.5603268, 2.52726421, 2.4963874,
    2.46771472, 2.44124781, 2.41698236, 2.39490904, 2.37501593, 2.35729457, 2.34174201,
    2.32836005, 2.31717184, 2.30819808, 2.30149535, 2.29711644, 2.29516249, 2.29575013,
    2.29902041, 2.30516998, 2.31442672, 2.32707595, 2.34346802, 2.3640224, 2.38924588,
    2.4196544, 2.45618387])


def _poly(a, b, c):
    return lambda lam: a * 1e-8 * lam**2 + b * 1e-4 * lam + c


MODELS = {
    "udf10": _poly(5.866, -9.187, 6.04),      # Bacon+17 eq. 8 as used by TardisPipeline
    "bacon17": _poly(5.835, -9.080, 5.983),   # Bacon+17 eq. 8 (paper coefficients)
    "hdfs": _poly(6.266, -9.824, 6.286),
    "pipeline": lambda lam: np.interp(lam, _PIPE_LAM, _PIPE_FWHM),
}


def make_lsf(cfg):
    """Return f(lam_obs) -> FWHM [A]. ``cfg``: {model: udf10|bacon17|hdfs|pipeline|constant|file, ...}."""
    model = cfg.get("model", "udf10").lower()
    if model in MODELS:
        return MODELS[model]
    if model == "constant":
        fwhm = float(cfg["fwhm"])
        return lambda lam: np.full(np.shape(lam), fwhm)
    if model == "file":
        lam_tab, fwhm_tab = np.loadtxt(cfg["path"], usecols=(0, 1), unpack=True)
        return lambda lam: np.interp(lam, lam_tab, fwhm_tab)
    raise ValueError(f"Unknown LSF model '{model}'. Options: {list(MODELS) + ['constant', 'file']}")
