# Scale-dependent association between geodetic strain rates and upper-plate seismicity in the Central Andes

Computational companion to the final manuscript (15 December 2026). Open the numbered notebooks in GitHub to see saved calculations, figures and tables. For live execution, use JupyterLab locally or Binder after the repository has been published. No web service is required for the bundled analysis.

| Notebook | Paper correspondence |
|---|---|
| [01 GNSS–InSAR](01_GNSS_InSAR_agreement.ipynb) | Fig. 4 / Table S4: 54 signed station observations, V46/V12 horizontal scatter and residuals (E/N only); V15 horizontal raster verification |
| [02 Velocity and tensor](02_Velocities_and_tensor.ipynb) | Figs. 4–6: horizontal components and tensor derivatives |
| [03 Multiscale](03_Multiscale_strain.ipynb) | Fig. 6: common footprint and scale agreement |
| [04 Seismicity](04_Strain_and_seismicity.ipynb) | Fig. 10: matched ranks and sectors |
| [05 Transects](05_Transect_correspondence.ipynb) | Figs. 9, 11–12: archived profile comparison and offsets |
| [06 Robustness](06_Robustness_and_faults.ipynb) | Fig. 13: sensitivity and fault proximity |
| [07 Spatial validation](07_Spatial_model_validation.ipynb) | Fig. 14: log-loss gain, spatially held-out models |
| [08 Tensor decomposition](08_Tensor_decomposition.ipynb) | Figs. 5–6: signed components, dilatation, principal strains, maximum tensorial shear, scale dependence, principal regimes; auxiliary vorticity |
| [09 Seismic catalogue coverage](09_Seismic_catalogue_coverage.ipynb) | Fig. 7: six-source coverage, overlap and native tectonic classes |
| [10 Transect atlas](10_Transect_atlas.ipynb) | Figs. 9–12: 13 final transects, DEM, signed normal strain, earthquake depths and Slab2 |

`paper_figures/` holds 13 **exact archived paper figures** and captions (original Fig. 4 omitted from this horizontal-only gallery), not new calculations. `figures/` holds notebook-generated figures; `results/` holds computed summaries; `archived_results/` holds the original PCE calculations. `data/` holds native inputs and archived intermediate tables. `historical_code/` contains recovered earlier scripts for provenance, not a validated turnkey pipeline. The three root-level analysis modules are the original PCE scripts.

## Run

Python 3.13, from repository root:

```sh
python -m pip install -r requirements.txt
python run_notebooks.py
jupyter lab
```

The default path recalculates GNSS metrics, grid diagnostics, ranks, offsets, and plot summaries while using the bundled, freshly recomputed full-analysis tables for 06 and 07 (or the archived tables if those are missing). For complete original PCE recomputation, including fault-distance calculations, matching, model refits and all 40 velocity-perturbation scenarios:

```sh
ANDES_RECOMPUTE=1 python run_notebooks.py
```

PowerShell: `$env:ANDES_RECOMPUTE='1'; python run_notebooks.py`. GitHub Actions uses full mode. To launch Binder after publishing: `https://mybinder.org/v2/gh/OWNER/REPOSITORY/HEAD?urlpath=lab` (replace OWNER and REPOSITORY). Binder/GitHub Actions are not tested until publication.

## Scientific scope and release checklist

54 archived stations (31 PRIOR, 10 CAL, 13 TEST) are distinct from the 53-site comparison in the original figure. Signed horizontal V12 predictions match V15 raster samples. This release displays horizontal GNSS agreement only; vertical agreement is outside the scope of the displayed validation. The original raw station CSV is preserved unchanged for provenance; the derived GNSS tables contain E/N only. The split labels do not by themselves prove independence; the original LOS/look vectors, vertical raster, inversion participation and complete covariance are missing. Perturbations are scenarios, not calibrated uncertainty. Spatial validation is conditional on observed catalogue footprints and does not predict future earthquakes. The expanded atlas recomputes derived tensor invariants, source coverage and depth sections; these new panels are not pixel-identical to the archived paper figures. The auxiliary vorticity uses the recovered Gaussian local-affine gradient implementation and is not the archived vorticity field; see results/auxiliary_gradient_check.csv. Exact LOS mosaics and local volcanic time-series inputs are still absent. Profile summaries use archived intermediate tables. No upstream InSAR reprocessing is claimed. Verify rights for redistribution of all catalogues, station-level observations and GEM data before making this repository public. Review source attribution in data/input_provenance.json; retain the manuscript citations. Do not add a blanket licence to third-party data.

## Catalogue and tensor conventions
The six-source catalogue-context table retains source records, not unique earthquakes. Its occupied fractions use the union of occupied 0.1° cells within the stated rectangle. Native classified events are a separate analysis subset. Maximum tensorial shear is (λ₁−λ₂)/2; the archived `shear` column stores the full eigenvalue difference. Vorticity is an antisymmetric derivative, not the vertical velocity Vz. Transect panels use the 13 final centres in `profile_ids.csv`, not the obsolete 19-row candidate registry.


## Added final transect figures

To make the repository easier to browse, the complete transect set is also exported as individually numbered figures after Figure 20:

- `21_transect_P02` through `34_transect_P17` in `figures/`
- full-resolution originals and per-profile CSV outputs in `figures/transect_individuals/`
- mapping between figure number and profile ID in `results/transect_figure_manifest.csv`

These complement the grouped atlas plates `20_transects_01` to `20_transects_05`.
