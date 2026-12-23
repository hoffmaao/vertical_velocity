# Thwaites Glacier: ApRES strain-rate assimilation

Ice-flow simulations for Hoffman et al., *Basal properties drive changes in englacial
deformation on Thwaites Glacier* (in prep., GRL).

We invert for ice fluidity and basal friction on Thwaites Glacier with
[icepack](https://icepack.github.io), assimilating satellite surface velocity (MEaSUREs 450 m)
and 91 ApRES/pRES vertical strain-rate profiles. We then run posterior ensembles of 50-yr
projections to compare mass loss between the hybrid (higher-order) model and the shallow-shelf
approximation (SSA, plug flow).

## Layout

| Path          | Contents                                                                                        |
|---------------|-------------------------------------------------------------------------------------------------|
| `scripts/`    | All code: ApRES processing (`apres/`), mesh, inversion, L-curve, eigendecomposition, UQ, MISMIP+ synthetic tests |
| `figures/`    | Generated figures (`strain_pipeline/` and `paper/`: the GRL manuscript's figures, see below)      |
| `output/logs/`| Run logs, grouped by stage (`prior`, `inversion`, `lcurve`, `eigendec`, `forward`, `mismip`)    |
| `manuscript/` | Methods text and bibliography                                                                   |
| `docs/`       | Geometry-consistency rule (`geometry_consistency.md`); notes on tlm_adjoint / pyadjoint Hessian issues |
| `data/`, `mesh/`, `results/` | Inputs, meshes/checkpoints and large numerical outputs (not tracked, ~57 GB)      |

## Pipeline

```
source ~/venv-firedrake/bin/activate && export OMP_NUM_THREADS=1

scripts/prepare_apres.py                      ApRES -> Legendre-fit eps_zz (data/apres_legendre_fits.h5)
scripts/lcurve_hybrid_apres.py <L_km>         prior correlation-length L-curve
scripts/physical_prior.py                     prior means: balance friction C_w0, thermo fluidity A_prior
scripts/invert.py --model {ssa,hybrid} --friction {weertman,rc} [--no-apres]
                                              MAP (prior-whitened L-BFGS from the prior mean)
scripts/run_eigendec.py --method gn           Gauss-Newton prior-preconditioned Hessian (hybrid)
scripts/run_eigendec_ssa.py                   same for SSA
scripts/uq_sample_posterior.py                Laplace posterior samples
scripts/uq_sample_forward{,_ssa}.py --idx N   50-yr forward per sample
scripts/uq_sample_aggregate.py                ensemble statistics
scripts/uq_ridgeline_compare.py               hybrid vs SSA mass-loss figure
```

Conventions (prior form, misfit normalization, file naming) are documented in the script headers.

## Paper chain (rc friction, bilaplacian prior)

The figures and numbers in the paper come from the MAPs
`sweep_{ssa,hybrid}_rc_bilap_d4e-04_L3km_thwaites_fixed_tau5km` (rc friction, bilaplacian
prior delta 4e-4, ELL 3 km, `VV_MESH=thwaites_fixed VV_TAU_SMOOTH=5000`), carried through:

```
scripts/sweep_regularization.py               MAP inversions over the (delta, ELL) prior surface
scripts/forward.py --gradient                 taped 50-yr ISMIP7 forward + dVAF/dtheta
scripts/eigendec.py --K 1500                  GN Hessian eigendecomposition at the MAP
scripts/uq_vaf_pcg.py                         exact posterior sigma of VAF(t) by PCG
scripts/uq_vaf.py --K 1500                    K-mode (low-rank) posterior sigma
scripts/paper_extract.py --model M            fields behind the paper figures (Firedrake)
scripts/paper_extract_profiles.py --model M   modelled ApRES eps_zz profiles (Firedrake)
scripts/paper_figures.py                      figures/paper/: figures, numbers.json, retreat-rate table
```

`output/launch/launch_bilap_chain.sh` runs the forward, eigendecomposition and UQ stages.
`paper_figures.py` is plain matplotlib on archived results; `figstyle.py` holds the
figure style (Morrow et al. 2026). It writes `figures/paper/`, which is copied to the
GRL manuscript repository, hoffmaao/paper-thwaites-nonlinear-deformation.

## GRL manuscript figures

The GRL manuscript ("Basal properties drive changes in englacial deformation on Thwaites
Glacier", on Overleaf) uses the same style:

```
scripts/manuscript_prepare.py    raw ApRES bursts, strain profiles, MEaSUREs and BedMachine
                                 -> results/manuscript/{apres,maps}.npz (run once)
scripts/manuscript_figures.py    Figs. 1-7 -> figures/manuscript/fig<NN>.{png,pdf}, numbers.json
```

`apres_dat.py` reads the ApRES `.dat` bursts for the return-power section. The manuscript
no longer uses these seven; its figures are listed below.

### Figures currently in the manuscript (ApRES strain pipeline)

The manuscript in hoffmaao/paper-thwaites-nonlinear-deformation uses the figures tabled
below, not the output of `manuscript_figures.py`. Those in `figures/strain_pipeline/`
come from a separate pipeline that processes the
raw repeat bursts itself, with the `apres/` package, instead of reading
`data/apres_legendre_fits.h5`. Its Legendre fit (`fit_legendre.py`, `apres/legendre.py`)
is not the same as the one in `manuscript_prepare.py`, so check which pipeline a number in
the text comes from until the manuscript switches to one set of figures. The scripts'
numbers are not the paper's, so figure labels avoid numbers and the captions supply them:

| Paper | Script | Output |
|---|---|---|
| Fig. 1 | `scripts/figures/fig01_overview.py` | `figures/strain_pipeline/fig01_overview` |
| Fig. 2 | `scripts/figures/fig02_section.py` | `figures/strain_pipeline/fig02_section` |
| Fig. 2, panel d | `scripts/figures/figS10_bed_link.py` | `figures/strain_pipeline/figS10_bed_link`, `results/vertical_velocity/bed_link.json`; needs `results/paper/extract_ssa.npz` (`paper_extract.py`) and `results/paper/dissipation_ssa.npz` (`dissipation_partition.py`), Firedrake scripts outside `run_pipeline.sh` |
| Fig. 3 | `scripts/figures/fig_legendre_map.py`: `fig05_legendre.py` as panels a-d over `fig04_map.py` as e-f | `figures/strain_pipeline/fig_legendre_map` |
| Fig. 4 (CESM2-WACCM) and Fig. S7 (MRI-ESM2-0) | `scripts/plot_ismip7_ensemble.py` | not in the repository yet; a separate PR adds the script |
| Fig. S1 | `scripts/paper_figures.py` (S2_controls) | `figures/paper/S2_controls` |
| Fig. S2 | `scripts/paper_figures.py` (S3_data_fit) | `figures/paper/S3_data_fit` |
| Fig. S3 | `scripts/figures/fig03_strain_regression.py` | `figures/strain_pipeline/fig03_strain_regression` |
| Fig. S4 | `scripts/paper_figures.py` (F_apres) | `figures/paper/F_apres` |
| Fig. S5 | `scripts/fig_apres_attribution.py` | not in the repository yet; a separate PR adds the script |
| Fig. S6 | `scripts/plot_ismip7_smb_split.py` | not in the repository yet; a separate PR adds the script |
| Fig. S8 | `scripts/figures/radar_layer_slopes.py`, then `scripts/figures/apparent_deflection.py` | `figures/strain_pipeline/apparent_deflection`, `results/layer_slopes/apparent_deflection.json`; needs the radar SAR images (`CRESIS_SAR_DIR`, not in the public archive) and `results/paper/velocity_profiles_apres.npz` (its script is not in the repository yet; a separate PR adds it) |
| Fig. S9 | `scripts/withheld_stations.py` | `figures/paper/withheld_stations`, `results/paper/withheld_stations.json`; needs `results/footprint/` and `data/apres_pipeline_v3.h5` (their scripts are not in the repository yet; a separate PR adds them), and `results/paper/profiles_{ssa,hybrid,hybrid_noapres}.npz` from `paper_extract_profiles.py` (its `--noapres` option and the v3 station set come with the same PR) |
| Table S1 | `scripts/paper_figures.py` | `figures/paper/numbers.json` |
| (dissipation, out of the paper for now) | `scripts/plot_dissipation.py` | `figures/paper/F_dissipation` |

The other figures `paper_figures.py` makes (S1_summary, S4_posterior_std, S5_sensitivity, S6_trajectories, S7_grounding, S8_spectrum, F_retreat_rates, F_setting) are not in the current paper.

```
scripts/run_pipeline.sh            all stages below, in order (env: PY_ANALYSIS, PY_FIGURES, JOBS)
scripts/run_pipeline.sh figures    figures only, from existing results/

scripts/build_site_catalog.py          data/{2022-2023,2023-2024} bursts -> results/sites/{site_catalog,repeat_pairs}.csv
scripts/compute_vertical_velocities.py repeat-pair cross-correlation -> results/vertical_velocity/{profiles.nc,site_summary.csv} (~30 min, 4 cores)
scripts/compute_strain_rates.py        -> results/vertical_velocity/strain_profiles.nc
scripts/compute_surface_strain.py      ASE annual velocity mosaics -> results/sites/surface_strain.csv
scripts/fit_legendre.py                -> results/vertical_velocity/legendre_fits.csv
scripts/figures/fig0{1..5}_*.py        -> figures/strain_pipeline/fig0N_*.{png,pdf} (PyGMT for fig01 and fig04)
scripts/figures/fig_legendre_map.py    -> figures/strain_pipeline/fig_legendre_map.{png,pdf} (paper Fig. 3: fig05 over fig04)
scripts/figures/figS10_bed_link.py     -> figures/strain_pipeline/figS10_bed_link.{png,pdf}, results/vertical_velocity/bed_link.json
```

These figures follow the paper's figure style (`scripts/figstyle.py`, after Morrow et
al. 2026) through `scripts/figures/style.py`, which also carries it over to PyGMT; its
module docstring lists the conventions and where these figures depart from them.

External datasets (BedMachine, MEaSUREs, ASE velocity mosaics, REMA, MOA, coastlines,
IceLines, grounding lines, the vibroseismic bed attributes, the CReSIS radar SAR images) are located through
`scripts/paths.py`, with an environment variable override for each. Fig. 1 also outlines
the model domain from the mesh extract written by `paper_extract.py` (`MODEL_EXTRACT`,
default `results/paper/extract_ssa.npz`); `figS10_bed_link.py` reads it too, with the basal
frictional power from `dissipation_partition.py` (`MODEL_DISSIPATION`, default
`results/paper/dissipation_ssa.npz`).
