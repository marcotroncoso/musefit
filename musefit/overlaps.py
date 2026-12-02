"""Overlap regions between MUSE pointings on a common pixel grid.

Given a folder of pointing cubes (e.g. the pymusepipe ``<GAL>_DATACUBE_FINAL_P01.fits`` ...,
all resampled onto one reference WCS), this module

1. checks from the headers alone which pairs of pointings can overlap,
2. builds the valid footprint of each pointing (finite DATA, STAT > 0), trims ``edge`` pixels
   from its border (and around internal dead spaxels),
3. finds the largest clean axis-aligned rectangle inside the intersection of the two trimmed
   footprints,
4. splits the rectangle into ``nbins`` slices along its long axis (bin map 0..nbins-1),
5. cuts the SAME sky pixels out of both cubes (DATA + STAT), so the bin map applies to both.

Use::

    from musefit.overlaps import find_overlaps, extract_overlap, write_overlaps
    regions = find_overlaps("/path/Cubes", edge=3, nbins=8)       # geometry only (fast)
    hdul_a, hdul_b, binmap = extract_overlap(regions[0])           # the two cut cubes in memory
    write_overlaps("/path/Cubes", "/path/out", edge=3, nbins=8)    # everything to disk

    python -m musefit.overlaps /path/Cubes --out /path/out --edge 3 --nbins 8

Outputs of ``write_overlaps`` (per pair, e.g. P01_P02/):
  <GAL>_P01_overlap_P01_P02.fits, <GAL>_P02_overlap_P01_P02.fits   clean rectangle (DATA, STAT)
  <GAL>_overlap_P01_P02_binmap.fits    BIN_MAP extension (0..n-1) -> musefit binning: from_file
  check_P01_P02.png                    white light of both cuts, ratio map, per-bin flux ratio
  tardis/<GAL>_P0x_overlap_P01_P02/    TardisPipeline copy (1-px NaN frame) + _binning_map.fits
"""
from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

__all__ = ["Pointing", "OverlapRegion", "read_pointing", "find_overlaps", "extract_overlap",
           "write_overlaps", "largest_rectangle", "split_bins"]


# ----------------------------------------------------------------------------------------------
# pointings
# ----------------------------------------------------------------------------------------------
@dataclass
class Pointing:
    path: Path
    name: str                      # e.g. "P01"
    shape: tuple                   # (ny, nx)
    wcs: WCS                       # celestial WCS of the DATA extension
    offset: tuple = (0, 0)         # (ox, oy): global pixel = local pixel + offset
    _valid: np.ndarray | None = field(default=None, repr=False)
    nslices: int = 25
    paths: list | None = None      # group mode: all exposure cubes of this pointing (same grid)
    pname: str = ""                # exposure mode: the pointing ('P01') of this exposure

    @property
    def files(self):
        return self.paths or [self.path]

    @property
    def valid(self):
        """Valid-footprint mask (read lazily: only for pointings that are part of a pair).
        In group mode a spaxel must be valid in EVERY exposure of the pointing."""
        if self._valid is None:
            v = _footprint(self.files[0], self.nslices)
            for f in self.files[1:]:
                v &= _footprint(f, self.nslices)
            self._valid = v
        return self._valid


def _cube_tag(path, pointing):
    """Name of one cut: the pointing ('P01') or, in group mode, the exposure ('P01_<OB>_0001')."""
    if not pointing.paths:
        return pointing.name
    m = re.search(rf"{pointing.name}.*$", Path(path).stem)
    return m.group(0) if m else Path(path).stem


def _pointing_name(path):
    m = re.findall(r"P\d\d", Path(path).stem)
    return m[-1] if m else Path(path).stem


def _galaxy_prefix(path):
    stem = Path(path).stem
    if "_DATACUBE" in stem:
        return stem.split("_DATACUBE")[0]
    return stem.split("_")[0]


def read_pointing(path, nslices=25):
    """Header-only read: name, spatial shape and celestial WCS (the footprint is read lazily)."""
    path = Path(path)
    with fits.open(path, memmap=True) as h:
        hd = h["DATA"].header
        shape = (int(hd["NAXIS2"]), int(hd["NAXIS1"]))
        wcs = WCS(hd).celestial
    return Pointing(path=path, name=_pointing_name(path), shape=shape, wcs=wcs, nslices=nslices)


def _footprint(path, nslices=25):
    """Spaxels with finite DATA and STAT > 0 in every sampled slice. Slices with no valid spaxel
    at all (e.g. the AO notch-filter gap) are ignored."""
    with fits.open(path, memmap=True) as h:
        d, s = h["DATA"].data, h["STAT"].data
        nz = d.shape[0]
        valid = np.ones(d.shape[1:], bool)
        for k in np.unique(np.linspace(0, nz - 1, nslices).astype(int)):
            dk, sk = np.asarray(d[k], dtype=float), np.asarray(s[k], dtype=float)
            ok = np.isfinite(dk) & np.isfinite(sk) & (sk > 0)
            if ok.any():
                valid &= ok
    return valid


def _common_grid(pointings, tol=0.01):
    """Set each pointing's integer offset in the frame of the first one; raise if the
    pointings are not on one common pixel grid (same CD/CTYPE, whole-pixel shifts)."""
    ref = pointings[0]
    cd_ref = ref.wcs.wcs.get_pc() * ref.wcs.wcs.get_cdelt()[:, None] if not ref.wcs.wcs.has_cd() \
        else ref.wcs.wcs.cd
    for p in pointings:
        cd = p.wcs.wcs.get_pc() * p.wcs.wcs.get_cdelt()[:, None] if not p.wcs.wcs.has_cd() \
            else p.wcs.wcs.cd
        if list(p.wcs.wcs.ctype) != list(ref.wcs.wcs.ctype) or \
                not np.allclose(cd, cd_ref, rtol=1e-6, atol=1e-12):
            raise ValueError(f"{p.path.name}: CTYPE/CD differ from {ref.path.name}; the pointings "
                             "are not on a common grid (reprojection is not supported)")
        # where do this pointing's pixels (0,0) and (nx-1, ny-1) fall in the reference frame?
        ny, nx = p.shape
        xs, ys = ref.wcs.world_to_pixel(p.wcs.pixel_to_world(np.array([0, nx - 1]),
                                                             np.array([0, ny - 1])))
        ox, oy = np.rint(xs[0]), np.rint(ys[0])
        if (abs(xs[0] - ox) > tol or abs(ys[0] - oy) > tol or
                abs(xs[1] - (ox + nx - 1)) > tol or abs(ys[1] - (oy + ny - 1)) > tol):
            raise ValueError(f"{p.path.name}: not a whole-pixel shift of {ref.path.name} "
                             f"(dx={xs[0]:.3f}, dy={ys[0]:.3f}); reprojection is not supported")
        p.offset = (int(ox), int(oy))
        for f in p.files[1:]:                    # group mode: every exposure on the same grid
            with fits.open(f, memmap=True) as h:
                hd = h["DATA"].header
                w = WCS(hd).celestial
                shp = (int(hd["NAXIS2"]), int(hd["NAXIS1"]))
            x, y = p.wcs.world_to_pixel(w.pixel_to_world(0, 0))
            if shp != p.shape or abs(x) > tol or abs(y) > tol:
                raise ValueError(f"{Path(f).name}: not on the grid of {p.path.name} "
                                 f"(shape {shp} vs {p.shape}, shift {x:.3f}, {y:.3f})")


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def largest_rectangle(mask):
    """Largest axis-aligned all-True rectangle of a 2D bool mask.
    Returns (x0, x1, y0, y1) with exclusive upper bounds, or None if the mask is empty."""
    mask = np.asarray(mask, bool)
    ny, nx = mask.shape
    hgt = np.zeros(nx, int)
    best_area, best = 0, None
    for y in range(ny):
        hgt = np.where(mask[y], hgt + 1, 0)
        stack = []                                    # (start x, height), heights increasing
        for x in range(nx + 1):
            cur = hgt[x] if x < nx else 0
            start = x
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (x - s)
                if area > best_area:
                    best_area, best = area, (s, x, y - hh + 1, y + 1)
                start = s
            stack.append((start, cur))
    return best


def split_bins(ny, nx, nbins=8):
    """Bin map (ny, nx) split into ``nbins`` near-equal slices along the long axis."""
    binmap = np.empty((ny, nx), int)
    if nx >= ny:
        for b, idx in enumerate(np.array_split(np.arange(nx), nbins)):
            binmap[:, idx] = b
    else:
        for b, idx in enumerate(np.array_split(np.arange(ny), nbins)):
            binmap[idx, :] = b
    return binmap


def _erode(valid, edge):
    if edge <= 0:
        return valid.copy()
    return ndimage.binary_erosion(valid, structure=np.ones((3, 3), bool), iterations=int(edge),
                                  border_value=0)


@dataclass
class OverlapRegion:
    a: Pointing
    b: Pointing
    rect_a: tuple | None = None        # (x0, x1, y0, y1) in a's own pixels (exclusive ends)
    rect_b: tuple | None = None        # same sky pixels in b's own pixels
    binmap: np.ndarray | None = field(default=None, repr=False)
    edge: int = 3
    ra: float = np.nan                 # rectangle centre
    dec: float = np.nan
    n_overlap: int = 0                 # spaxels valid in both (before trimming)
    reason: str | None = None          # why the pair was skipped (None = usable)

    @property
    def pair(self):
        return f"{self.a.name}_{self.b.name}"

    @property
    def ok(self):
        return self.reason is None

    @property
    def shape(self):
        if self.rect_a is None:
            return (0, 0)
        x0, x1, y0, y1 = self.rect_a
        return (y1 - y0, x1 - x0)

    @property
    def nspax(self):
        return int(np.prod(self.shape))


def _pair_region(a, b, edge, nbins, min_width, min_cell_spaxels):
    reg = OverlapRegion(a=a, b=b, edge=edge)
    (oxa, oya), (oxb, oyb) = a.offset, b.offset
    gx0, gx1 = max(oxa, oxb), min(oxa + a.shape[1], oxb + b.shape[1])
    gy0, gy1 = max(oya, oyb), min(oya + a.shape[0], oyb + b.shape[0])
    if gx1 <= gx0 or gy1 <= gy0:
        reg.reason = "no overlap (headers)"
        return reg
    sa = (slice(gy0 - oya, gy1 - oya), slice(gx0 - oxa, gx1 - oxa))
    sb = (slice(gy0 - oyb, gy1 - oyb), slice(gx0 - oxb, gx1 - oxb))
    both = a.valid[sa] & b.valid[sb]
    reg.n_overlap = int(both.sum())
    if reg.n_overlap == 0:
        reg.reason = "footprints do not overlap"
        return reg
    clean = _erode(a.valid, edge)[sa] & _erode(b.valid, edge)[sb]
    rect = largest_rectangle(clean)
    if rect is None:
        reg.reason = f"nothing left after trimming {edge} px"
        return reg
    x0, x1, y0, y1 = rect                                  # in the intersection-box frame
    gx = (gx0 + x0, gx0 + x1)
    gy = (gy0 + y0, gy0 + y1)
    reg.rect_a = (gx[0] - oxa, gx[1] - oxa, gy[0] - oya, gy[1] - oya)
    reg.rect_b = (gx[0] - oxb, gx[1] - oxb, gy[0] - oyb, gy[1] - oyb)
    ny, nx = reg.shape
    short, long_ = min(ny, nx), max(ny, nx)
    if short < min_width:
        reg.reason = f"rectangle {ny}x{nx} px narrower than min_width={min_width}"
        return reg
    nb = min(nbins, long_)          # tiny rectangles: at most one bin per pixel along the long side
    if short * (long_ // nb) < min_cell_spaxels:
        reg.reason = (f"rectangle {ny}x{nx} px gives cells < min_cell_spaxels={min_cell_spaxels}")
        return reg
    reg.binmap = split_bins(ny, nx, nb)
    xa0, xa1, ya0, ya1 = reg.rect_a
    c = a.wcs.pixel_to_world((xa0 + xa1 - 1) / 2, (ya0 + ya1 - 1) / 2)
    reg.ra, reg.dec = float(c.ra.deg), float(c.dec.deg)
    return reg


EXCLUDE = ("refwcs", "mask", "ker3d", "IMAGE_FOV")


def _find(folder, pattern, edge, nbins, min_width, min_cell_spaxels, nslices, verbose,
          exclude=EXCLUDE, group=False, exposures=False):
    paths = sorted(p for p in Path(folder).glob(pattern)
                   if not any(x in p.name for x in (exclude or ())))
    if len(paths) < 2:
        raise FileNotFoundError(f"fewer than 2 cubes match {pattern!r} in {folder}")
    if exposures:    # every exposure on its own; pairs only between DIFFERENT pointings
        pts = []
        for p in paths:
            pt = read_pointing(p, nslices)
            pt.pname = pt.name
            m = re.search(r"P\d\d.*$", p.stem)
            pt.name = m.group(0) if m else p.stem
            pts.append(pt)
    elif group:      # several exposures per pointing: one Pointing with all of them
        groups = {}
        for p in paths:
            groups.setdefault(_pointing_name(p), []).append(p)
        pts = []
        for name in sorted(groups):
            pt = read_pointing(groups[name][0], nslices)
            pt.paths = groups[name]
            pts.append(pt)
    else:
        pts = [read_pointing(p, nslices) for p in paths]
    _common_grid(pts)
    regions = []
    for a, b in itertools.combinations(pts, 2):
        if exposures and a.pname == b.pname:
            continue
        reg = _pair_region(a, b, edge, nbins, min_width, min_cell_spaxels)
        regions.append(reg)
        if verbose and reg.reason != "no overlap (headers)":
            msg = (f"{reg.shape[0]}x{reg.shape[1]} px rectangle, {reg.nspax} spaxels"
                   if reg.ok else f"skipped: {reg.reason}")
            print(f"  {reg.pair}: {reg.n_overlap} common spaxels -> {msg}")
    return pts, regions


def find_overlaps(folder, pattern="*DATACUBE_FINAL_P??.fits", edge=3, nbins=8, min_width=4,
                  min_cell_spaxels=20, nslices=25, verbose=True, return_skipped=False,
                  exclude=EXCLUDE):
    """Clean overlap rectangles between all pairs of pointing cubes in ``folder``.

    edge             : pixels trimmed from each pointing's valid footprint (and dead spaxels)
    nbins            : number of slices along the long axis of each rectangle
    min_width        : minimum short side (pixels) of a usable rectangle
    min_cell_spaxels : minimum spaxels per bin
    exclude          : files whose name contains any of these strings are ignored
                       (pymusepipe refwcs_/mask_ products match the same pattern)
    Returns the usable ``OverlapRegion`` list (plus the skipped ones if ``return_skipped``).
    Only headers and ~``nslices`` image planes per involved cube are read.
    """
    _, regions = _find(folder, pattern, edge, nbins, min_width, min_cell_spaxels, nslices,
                       verbose, exclude)
    good = [r for r in regions if r.ok]
    if return_skipped:
        return good, [r for r in regions if not r.ok and r.reason != "no overlap (headers)"]
    return good


# ----------------------------------------------------------------------------------------------
# cutting the cubes
# ----------------------------------------------------------------------------------------------
def _cut(pointing, rect, region, pad, path=None):
    x0, x1, y0, y1 = rect
    path = Path(path or pointing.path)
    with fits.open(path, memmap=True) as h:
        prim = h[0].header.copy()
        out = [fits.PrimaryHDU(header=prim)]
        for ext in ("DATA", "STAT"):
            hd = h[ext].header.copy()
            arr = np.array(h[ext].data[:, y0:y1, x0:x1], dtype=np.float32)
            if pad:
                arr = np.pad(arr, ((0, 0), (pad, pad), (pad, pad)), constant_values=np.nan)
            hd["CRPIX1"] = hd["CRPIX1"] - x0 + pad
            hd["CRPIX2"] = hd["CRPIX2"] - y0 + pad
            hd["OVLPAIR"] = (region.pair, "overlap pair")
            hd["OVLSRC"] = (path.name[:68], "source cube")
            hd["OVLEDGE"] = (region.edge, "[px] trimmed from each footprint edge")
            hd["OVLX0"] = (x0, "first x pixel (0-based) in the source cube")
            hd["OVLY0"] = (y0, "first y pixel (0-based) in the source cube")
            hd["OVLPAD"] = (pad, "[px] NaN frame added around the rectangle")
            hd.add_history(f"musefit.overlaps: cut [{y0}:{y1}, {x0}:{x1}] of {path.name}")
            for k in ("CHECKSUM", "DATASUM"):
                hd.remove(k, ignore_missing=True)
            out.append(fits.ImageHDU(arr, header=hd, name=ext))
    return fits.HDUList(out)


def extract_overlap(region, pad=0, ia=0, ib=0):
    """Cut the region out of both cubes. Returns (hdul_a, hdul_b, binmap); with ``pad`` > 0 the
    cubes get a NaN frame and the bin map a -1 frame of that width (TardisPipeline needs one).
    In group mode ``ia``/``ib`` choose the exposure of each pointing."""
    if not region.ok:
        raise ValueError(f"{region.pair} was skipped: {region.reason}")
    ha = _cut(region.a, region.rect_a, region, pad, region.a.files[ia])
    hb = _cut(region.b, region.rect_b, region, pad, region.b.files[ib])
    # both cuts must describe the same sky pixels
    wa, wb = WCS(ha["DATA"].header).celestial, WCS(hb["DATA"].header).celestial
    ny, nx = ha["DATA"].data.shape[1:]
    px = np.array([0, nx - 1, 0, nx - 1]); py = np.array([0, 0, ny - 1, ny - 1])
    sep = wa.pixel_to_world(px, py).separation(wb.pixel_to_world(px, py)).arcsec
    pix = abs(wa.wcs.cd[0, 0] if wa.wcs.has_cd() else wa.wcs.cdelt[0]) * 3600
    if np.max(sep) > 0.01 * pix:
        raise RuntimeError(f"{region.pair}: cut WCSs disagree by {np.max(sep):.4f} arcsec")
    binmap = region.binmap
    if pad:
        binmap = np.pad(binmap, pad, constant_values=-1)
    return ha, hb, binmap


def _binmap_hdul(binmap, header, region, tardis):
    wh = WCS(header).celestial.to_header()
    if tardis:                                   # TardisPipeline reads HDU 0
        h = fits.PrimaryHDU(binmap.astype(np.int32), header=wh)
        h.header["COMMENT"] = "-1 = outside the overlap rectangle (NaN frame of the cube)"
        hl = fits.HDUList([h])
    else:
        e = fits.ImageHDU(binmap.astype(np.int32), header=wh, name="BIN_MAP")
        hl = fits.HDUList([fits.PrimaryHDU(), e])
        h = e
    h.header["OVLPAIR"] = (region.pair, "overlap pair")
    h.header["OVLEDGE"] = (region.edge, "[px] trimmed from each footprint edge")
    h.header["NBINS"] = (int(binmap.max()) + 1, "bins 0..NBINS-1 along the long axis")
    return hl


# ----------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------
def _white(hdul, wave_range=(5000.0, 5800.0)):
    hd = hdul["DATA"].header
    nz = hdul["DATA"].data.shape[0]
    lam = hd["CRVAL3"] + (np.arange(nz) + 1 - hd.get("CRPIX3", 1.0)) * hd.get("CD3_3",
                                                                                hd.get("CDELT3"))
    sel = (lam >= wave_range[0]) & (lam <= wave_range[1])
    return (np.nansum(hdul["DATA"].data[sel], 0), np.nansum(hdul["STAT"].data[sel], 0), sel.sum())


def _check_plot(region, ha, hb, binmap, path, wave_range=(5000.0, 5800.0)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fa, va, _ = _white(ha, wave_range)
    fb, vb, _ = _white(hb, wave_range)
    nb = int(binmap.max()) + 1
    Fa = np.array([fa[binmap == k].sum() for k in range(nb)])
    Fb = np.array([fb[binmap == k].sum() for k in range(nb)])
    Ea = np.sqrt([va[binmap == k].sum() for k in range(nb)])
    Eb = np.sqrt([vb[binmap == k].sum() for k in range(nb)])
    R = Fa / Fb
    eR = np.abs(R) * np.sqrt((Ea / Fa) ** 2 + (Eb / Fb) ** 2)

    ny, nx = binmap.shape
    horiz = nx >= ny
    fig = plt.figure(figsize=(12, 7.5) if horiz else (11, 7.5))
    gs = fig.add_gridspec(4 if horiz else 1, 1 if horiz else 4)
    lo, hi = np.nanpercentile(np.r_[fa.ravel(), fb.ravel()], [2, 99.5])
    panels = [(fa, f"{region.a.name} white ({wave_range[0]:.0f}-{wave_range[1]:.0f} Å)",
               dict(vmin=lo, vmax=hi, cmap="gray")),
              (fb, f"{region.b.name} white", dict(vmin=lo, vmax=hi, cmap="gray")),
              (fa / fb, f"ratio {region.a.name}/{region.b.name}",
               dict(vmin=0.8, vmax=1.2, cmap="RdBu_r"))]
    edges = np.nonzero(np.diff(binmap, axis=1 if horiz else 0).any(axis=0 if horiz else 1))[0]
    for i, (img, title, kw) in enumerate(panels):
        ax = fig.add_subplot(gs[i, 0] if horiz else gs[0, i])
        im = ax.imshow(img, origin="lower", aspect="auto" if horiz else "equal", **kw)
        for e in edges:
            (ax.axvline if horiz else ax.axhline)(e + 0.5, color="C1", lw=1)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.01)
    ax = fig.add_subplot(gs[3, 0] if horiz else gs[0, 3])
    ax.errorbar(np.arange(nb), R, yerr=eR, fmt="o", capsize=3, color="C0")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("bin")
    ax.set_ylabel(f"F({region.a.name}) / F({region.b.name}) ±1σ")
    ax.set_title("per-bin white-light flux ratio", fontsize=9)
    fig.suptitle(f"{region.pair}: {ny}x{nx} px, edge trim {region.edge} px", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return R, eR


def _overview_plot(pointings, regions, edge, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ox = [p.offset[0] for p in pointings]; oy = [p.offset[1] for p in pointings]
    X0, Y0 = min(ox), min(oy)
    X1 = max(o + p.shape[1] for o, p in zip(ox, pointings))
    Y1 = max(o + p.shape[0] for o, p in zip(oy, pointings))
    cover = np.zeros((Y1 - Y0, X1 - X0), int)
    for p in pointings:
        x, y = p.offset[0] - X0, p.offset[1] - Y0
        cover[y:y + p.shape[0], x:x + p.shape[1]] += _erode(p.valid, edge)
    w = pointings[0].wcs.deepcopy()
    w.wcs.crpix = w.wcs.crpix - np.array([X0, Y0])
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection=w)
    ax.imshow(cover, origin="lower", cmap="Greys", vmin=0, vmax=3)
    for p in pointings:
        x, y = p.offset[0] - X0 + p.shape[1] / 2, p.offset[1] - Y0 + p.shape[0] / 2
        ax.text(x, y, p.name, ha="center", va="center", fontsize=14, color="C0")
    for k, r in enumerate(regions):
        x0, x1, y0, y1 = r.rect_a
        gx0, gy0 = x0 + r.a.offset[0] - X0, y0 + r.a.offset[1] - Y0
        ax.add_patch(Rectangle((gx0 - 0.5, gy0 - 0.5), x1 - x0, y1 - y0, fill=False,
                               color=f"C{(k % 9) + 1}", lw=1.2))
        ny, nx = r.shape
        cuts = np.nonzero(np.diff(r.binmap, axis=1 if nx >= ny else 0).any(
            axis=0 if nx >= ny else 1))[0]
        for c in cuts:
            if nx >= ny:
                ax.plot([gx0 + c + 0.5] * 2, [gy0 - 0.5, gy0 + ny - 0.5], color=f"C{(k % 9) + 1}",
                        lw=0.6)
            else:
                ax.plot([gx0 - 0.5, gx0 + nx - 0.5], [gy0 + c + 0.5] * 2, color=f"C{(k % 9) + 1}",
                        lw=0.6)
        ax.text(gx0 + nx / 2, gy0 + ny / 2, r.pair, fontsize=7, color=f"C{(k % 9) + 1}",
                ha="center", va="center",
                rotation=0 if nx >= ny else 90,
                bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.5))
    ax.set_xlabel("RA"); ax.set_ylabel("Dec")
    ax.set_title(f"footprints trimmed by {edge} px (grey: 1 / 2 pointings), overlap rectangles "
                 "and bins", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# writing everything
# ----------------------------------------------------------------------------------------------
def write_overlaps(folder, outdir, pattern="*DATACUBE_FINAL_P??.fits", edge=3, nbins=8,
                   min_width=4, min_cell_spaxels=20, nslices=25, prefix=None, tardis=True,
                   plots=True, overwrite=False, verbose=True, exclude=EXCLUDE,
                   skip_existing=True, group=False, exposures=False):
    """Find all overlaps and write, per pair, the two clean cubes, the bin map (musefit), a
    TardisPipeline-ready copy (``tardis=True``) and a check plot. Returns the usable regions.

    skip_existing : pairs whose cubes + bin map are already in ``outdir`` are not cut again
                    (they stay in the summary and overview; a warning is printed if the
                    existing cut differs from the recomputed rectangle). Ignored if
                    ``overwrite``.
    group         : the cubes are single EXPOSURES; those with the same 'Pxx' form one pointing.
                    The rectangle is valid in every exposure of both pointings and every
                    exposure is cut (<GAL>_<Pxx_OB_000n>_overlap_<pair>.fits); the check plot
                    uses the first exposure of each pointing.
    exposures     : the cubes are single exposures and EVERY pair of exposures of two different
                    pointings gets its own rectangle (valid in just those two). Written to
                    <outdir>/<Pa>_<Pb>/<expA>_<expB>/; the summary has one row per exposure pair."""
    from astropy.table import Table
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Scanning {folder} ({pattern}), edge={edge} px, nbins={nbins}, group={group}, "
              f"exposures={exposures}")
    pts, regions = _find(folder, pattern, edge, nbins, min_width, min_cell_spaxels, nslices,
                         verbose, exclude, group, exposures)
    if verbose:
        print("  cubes: " + ", ".join(p.path.name for p in pts))
    gal = prefix or _galaxy_prefix(pts[0].path)
    old = {}
    if (outdir / "overlaps_summary.ecsv").exists():
        try:
            t0 = Table.read(outdir / "overlaps_summary.ecsv")
            old = {str(x["pair"]): str(x["ratio_bins"]) for x in t0 if "ratio_bins" in t0.colnames}
        except Exception:
            old = {}
    rows = []
    good = []
    n_new = n_kept = 0
    for r in regions:
        if r.reason == "no overlap (headers)":
            continue
        row = dict(pair=r.pair, status="ok" if r.ok else "skipped", reason=r.reason or "",
                   n_common=r.n_overlap, ny=r.shape[0], nx=r.shape[1], nspax=r.nspax,
                   ra=r.ra, dec=r.dec,
                   rect_a=",".join(map(str, r.rect_a)) if r.rect_a else "",
                   rect_b=",".join(map(str, r.rect_b)) if r.rect_b else "",
                   ratio_bins="")
        if exposures:
            row = dict(pointings=f"{r.a.pname}_{r.b.pname}", **row)
        if r.ok:
            good.append(r)
            d = outdir / f"{r.a.pname}_{r.b.pname}" / r.pair if exposures else outdir / r.pair
            d.mkdir(parents=True, exist_ok=True)
            tag = f"overlap_{r.pair}"
            cuts = [(p, i, f"{gal}_{_cube_tag(f, p)}_{tag}") for p in (r.a, r.b)
                    for i, f in enumerate(p.files)]
            files = [d / f"{c[2]}.fits" for c in cuts] + [d / f"{gal}_{tag}_binmap.fits"]
            if skip_existing and not overwrite and all(f.exists() for f in files):
                hd = fits.getheader(files[0], "DATA")
                same = (hd.get("OVLX0") == r.rect_a[0] and hd.get("OVLY0") == r.rect_a[2] and
                        (hd["NAXIS2"], hd["NAXIS1"]) == r.shape and hd.get("OVLEDGE") == edge)
                if not same and verbose:
                    print(f"  WARNING {r.pair}: existing cut differs from the recomputed one "
                          "(use --overwrite to redo it)")
                row["ratio_bins"] = old.get(r.pair, "")
                rows.append(row)
                n_kept += 1
                if verbose:
                    print(f"  kept existing {d}")
                continue
            n_new += 1
            ha, hb, bm = extract_overlap(r)
            _binmap_hdul(bm, ha["DATA"].header, r, tardis=False).writeto(
                d / f"{gal}_{tag}_binmap.fits", overwrite=overwrite)
            if plots:
                R, eR = _check_plot(r, ha, hb, bm, d / f"check_{r.pair}.png")
                row["ratio_bins"] = " ".join(f"{x:.4f}+-{e:.4f}" for x, e in zip(R, eR))
            del ha, hb
            # every cube once (the WCS agreement was checked above on the first two; the other
            # exposures are on the same grid, see _common_grid)
            for p, i, root in cuts:
                rect = r.rect_a if p is r.a else r.rect_b
                hl = _cut(p, rect, r, 0, p.files[i])
                hl.writeto(d / f"{root}.fits", overwrite=overwrite)
                if tardis:
                    for e in ("DATA", "STAT"):
                        hl[e].data = np.pad(hl[e].data, ((0, 0), (1, 1), (1, 1)),
                                            constant_values=np.nan)
                        hl[e].header["CRPIX1"] += 1
                        hl[e].header["CRPIX2"] += 1
                        hl[e].header["OVLPAD"] = 1
                    td = d / "tardis" / root
                    td.mkdir(parents=True, exist_ok=True)
                    hl.writeto(td / f"{root}.fits", overwrite=overwrite)
                    _binmap_hdul(np.pad(bm, 1, constant_values=-1), hl["DATA"].header, r,
                                 tardis=True).writeto(td / f"{root}_binning_map.fits",
                                                      overwrite=overwrite)
                del hl
            if verbose:
                print(f"  wrote {d}")
        rows.append(row)
    tab = Table(rows=rows) if rows else Table()
    tab.meta.update(dict(folder=str(folder), pattern=pattern, edge=edge, nbins=nbins,
                         min_width=min_width, min_cell_spaxels=min_cell_spaxels))
    tab.write(outdir / "overlaps_summary.ecsv", overwrite=True)
    if plots:
        _overview_plot(pts, good, edge, outdir / "overview.png")
    if verbose:
        print(f"{len(good)} usable overlaps ({n_new} new, {n_kept} already there), "
              f"{sum(1 for r in rows if r['status'] == 'skipped')} skipped -> {outdir}")
    return good


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clean overlap rectangles + bin maps between all "
                                             "pairs of MUSE pointing cubes on a common grid.")
    ap.add_argument("folder", help="folder with the pointing cubes")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--pattern", default="*DATACUBE_FINAL_P??.fits")
    ap.add_argument("--edge", type=int, default=3, help="pixels trimmed from each footprint edge")
    ap.add_argument("--nbins", type=int, default=8)
    ap.add_argument("--exclude", nargs="*", default=list(EXCLUDE),
                    help="skip files whose name contains any of these strings")
    ap.add_argument("--min-width", type=int, default=4)
    ap.add_argument("--min-cell-spaxels", type=int, default=20)
    ap.add_argument("--prefix", default=None, help="galaxy prefix of the output names")
    ap.add_argument("--no-tardis", action="store_true", help="skip the TardisPipeline copies")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="redo pairs already written")
    ap.add_argument("--group-exposures", action="store_true",
                    help="cubes are exposures: group them by Pxx; rectangle valid in ALL of them")
    ap.add_argument("--exposure-pairs", action="store_true",
                    help="cubes are exposures: one rectangle per pair of exposures of different Pxx")
    a = ap.parse_args(argv)
    write_overlaps(a.folder, a.out, pattern=a.pattern, edge=a.edge, nbins=a.nbins,
                   min_width=a.min_width, min_cell_spaxels=a.min_cell_spaxels, prefix=a.prefix,
                   tardis=not a.no_tardis, plots=not a.no_plots, overwrite=a.overwrite,
                   exclude=a.exclude, group=a.group_exposures, exposures=a.exposure_pairs)


if __name__ == "__main__":
    main()
