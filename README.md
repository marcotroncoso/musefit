# musefit

musefit is a pPXF pipeline for MUSE cubes in which you chain fits in any order. Each step decides which components are fitted (stars, gas, sky), with which templates, and which parameters are free, fixed or started from an earlier step. The cube can also be fitted **without sky subtraction**, using MUSE `SKY_SPECTRUM` calibration files as sky templates.

## Install and run

```bash
ENV=/nexus/posix0/MIA-astro-env/eschinner/matroncoso/conda/my_envs/musefit
$ENV/bin/musefit info examples/ngc4254_sky.yaml          # bins / templates / steps, no fitting
nice -n 10 $ENV/bin/musefit run examples/ngc4254_sky.yaml [--ncpu 16] [--bins 0:50]
$ENV/bin/musefit cubes runs/<name> kin --kinds sky,skysub,residual
$ENV/bin/musefit gist runs/<name>                         # TardisPipeline/GIST-style files
```

The machine is shared, so check `uptime` before choosing `run.ncpu`. Each worker uses `run.threads_per_worker` BLAS threads (default 1) and runs at `run.nice` (default 10).

## Config (YAML)

| section | what |
|---|---|
| `data` | `cube`, `redshift`, Galactic `ebv`, `crop: [x0,x1,y0,y1]`, `spaxel_mask` |
| `lsf` | `model: udf10 \| bacon17 \| hdfs \| pipeline \| constant \| file` |
| `binning` | `voronoi \| from_file \| spaxel \| integrated`; `snr_window` (rest frame), `target_snr`, `min_snr`; `sky_for_snr` (a sky spectrum removed before the S/N is computed); `path`, `match`, `shift` for `from_file` (see below) |
| `spectra` | `lam_range` (rest frame), `velscale`, `velscale_ratio` |
| `masks` | `sky_lines`, `telluric` (observed frame; `default`, a file, or a list); `emission_halfwidth` |
| `libraries` | name → `type: ssp \| ssp_npz \| gas \| sky` (or your own, see `templates/registry.py`) |
| `steps` | ordered list; see the docstring of `musefit/fit/step.py` |
| `export` | `gist: {kin, emlines, sfh, reddening}`, `cubes: [{step, kinds}]` |

### Reusing an old binning

```yaml
binning:
  method: from_file
  path: .../NGC4254_binning_map.fits   # TardisPipeline map, GIST/Tardis *_table.fits, or musefit bins.fits
  match: auto                          # pixel | wcs | auto (pixel when the grids are the same, otherwise wcs)
  shift: [0, 0]                        # [dx, dy] in map pixels (optional)
```

With `match: wcs`, each spaxel takes the bin of the nearest map pixel at its sky position. This lets a mosaic map bin a single exposure. Spaxels without data are always dropped, and `apply_min_snr: true` also drops spaxels below `min_snr`. Bins are renumbered 0..N-1. The original ID of each bin is kept in `bins.fits` → `BINS.BIN_ID_FILE`, and the log reports how many old bins only partly overlap the cube.

### Steps

```yaml
- name: gas
  lam_range: [4800, 6800]          # optional, rest frame
  components:
    stars: {library: stars, fixed: kin}            # V, sigma fixed to step 'kin'
    gas:   {library: gas, moments: 2, start: [0, 50],
            tied: {SIGMA: gas.Ha6562.SIGMA},       # every gas group shares Ha's sigma
            groups: {OIII5006: {moments: 4}}}
  sky: {from: kin}                 # sky chosen in 'kin' (scale free); add fixed: true to subtract it
  degree: -1
  mdegree: 8
  mask: [emission_lines, telluric, {obs: [[5570, 5585]]}]
  regul: 0
  mc: 0
  clean: false
  ppxf_kwargs: {}                  # anything else for pPXF
- name: ls
  type: linestrengths
  from: gas
  fwhm: 8.4
  mc: 30
```

- **`weights: <step>`** (stellar components): freezes the template mix to that step's best-fit weights. The component becomes one template, and only its scale is fitted; see `examples/ngc4254_stellarpops_frozen.yaml` for fitting the reddening with frozen populations.
- **More step options:**
  - `per_spaxel: true` fits every spaxel of the bins, with earlier steps taken from the spaxel's bin. This is how TardisPipeline fits lines with EMS_LINES=2.
  - `clean: true` with `mask: [{goodpix: <step>}]` in later steps keeps the clipped pixels out.
  - `mc_method: wild | gaussian` sets the Monte Carlo method.
  - `mc_report: mean` reports the Monte Carlo means instead of the best fit.
  - `pops: {age_split: 0.1}` adds young/old quantities (`*_YOUNG`, `*_OLD`, `LFRAC_*`, `MFRAC_*`).
  - The mask entry `masked_lines` masks only the `m` lines of the setup.
  - `data.ext_law: ccm89 | odonnell94` sets the foreground extinction law.
- **Recipes:** `examples/ngc4254_tardis_v4.yaml` reproduces the PHANGS DAP (TardisPipeline v4). `examples/ngc4254_sextl.yaml` follows Sextl's two-fold E(B-V) → populations approach.
- **`start` / `fixed`** accept explicit values, a step name, or `{step, component, params: [V, SIGMA]}`.
- **Gas groups** come from the GIST setup file. `kNN` and `aNN` lines join the group of line NN, so you get one pPXF component per group, named after its leading line (e.g. `gas.Ha6562`).

### Sky modes

The candidate spectra go to pPXF's `sky=` input: they are not shifted or broadened by the LOSVD, and their weights are kept non-negative. They are resampled exactly like the data (cube channels → log pixels).

| mode | what |
|---|---|
| `single` | Picks ONE candidate per bin. `selection: fast` first fits all candidates together, then solves the linear problem once per candidate. `selection: full` runs one pPXF fit per candidate. Outputs `SKY_ID`, `SKY_DCHI2` (Δχ² best → second best) and `SKY_CHI2` (every candidate). |
| `combination` | Fits a non-negative combination of all candidates; outputs `SKY_WEIGHTS`. |
| `components` | Uses SKY_CONTINUUM plus one template per SKY_LINES group, taken from `reference` (fixed) or from the sky chosen in `reference_from: <step>`. |
| `pca` | Uses the mean sky plus/minus `ncomp` principal components of all candidates. |
| `from` | Reuses the best-fit sky of an earlier step, either scaled (default) or subtracted (`fixed: true`). |

Additive polynomials are degenerate with a smooth sky continuum. When fitting the sky, use `degree: -1` with `mdegree`.

## Outputs (`runs/<name>/`)

- **`bins.fits`:** spaxel and bin tables, and the `BIN_MAP` image.
- **`spectra.fits`:** the binned log spectra in cube units.
- **`steps/<step>.fits`:**
  - `RESULTS`: one row per bin. Columns such as `stars.V`, `stars.SIGMA_ERR`, `gas.Ha6562.V`, `Ha6562.FLUX` (observed, cube units × Å), `LOGAGE_LW`, `SKY_ID`.
  - Images: `WEIGHTS`, `BESTFIT`, `GAS_BESTFIT`, `SKY_BESTFIT`, `GOODPIX`, `SKY_*`.
- **`maps/<step>_maps.fits`:** one image per `RESULTS` column.
- **`cubes/<step>_<kind>.fits`:** sky, skysub, bestfit, residual, gas, stars and gassub cubes.
- **`gist/`:** `_table`, `_VorSpectra`, `_ppxf`, `_ppxf-bestfit`, `_emlines`, `_ppxf_SFH` and `_MAPS` files.
  - `_MAPS.fits` uses the same extensions and units as TardisPipeline:
    - spaxel images: `ID`, `FLUX`, `SNR`, `SNRBIN`, `BIN_ID`
    - stellar kinematics: `V/SIGMA/H3/H4_STARS` with `ERR_` and `FORM_ERR_`
    - lines: `CHI2_TOT`, then `<LINE>_FLUX/_FLUX_ERR/_VEL/_VEL_ERR/_SIGMA/_SIGMA_ERR/_SIGMA_CORR`
    - populations: `STELLAR_MASS_DENSITY` (M☉/pc²), `AGE/Z_MW/LW`, `EBV_STARS` (= A_V/4.05), `CHI2_SSP`
  - As in TardisPipeline, line fluxes are per spaxel, and `_SIGMA` is the measured width: the intrinsic σ added in quadrature to `_SIGMA_CORR`, the instrumental σ.
  - The `_ERR` maps of the populations need `mc > 0` in the `sfh` step.

V is relative to c·ln(1+z) of `data.redshift`; GIST export with `V_absolute: true` adds it back.

```python
from musefit import MusefitRun
r = MusefitRun("runs/ngc4254_P01_0001_sky")
r.map("kin", "stars.V")
r.plot_bin("kin", 0)
r.sky_chi2("kin")
```

## Tests

```bash
nice -n 10 $ENV/bin/python -m pytest tests -q
```

The tests use synthetic cubes built from real E-MILES templates, a real NGC4254 SKY_SPECTRUM, and 24 other sky spectra as decoys.
