# Figure-by-figure guide

Run commands below from the repository root after installing the required environment and placing inputs at the relative paths expected by the code. The paths are listed to identify the scripts, not to imply the repository is runnable without missing data. Outputs are created under the existing `src/` hierarchy. No complete raw-data-to-output run was repeated for this repository.

## Figure 2 — geomagnetic indices, energetic electrons and MLS observations

- Run: `python run_figures.py 2`.
- Driver: `src/planetary_waves/two_region_mechanism_profiles_20261021/plot_fig2_daily_points_centered.py`.
- Purpose: combines the Dst, Kp, AE and PCN indices, MEPED electron flux and MLS nighttime ozone and temperature panels. The driver uses previously computed daily nighttime MLS temperature and ozone means and delegates other panels to existing plotting modules. It includes two storm-onset markers and midnight UTC date ticks.
- Key related scripts in the same directory: `plot_figure1_f_min30_20261109.py`, `plot_figure2_indices_mainphase_20261101.py`, `plot_figure2_Dec28_Jan11_20261022.py`.
- Inputs: `figure2_temperature_dailymean_20261121/night_temperature_daily_means_and_counts.csv` and `night_ozone_daily_means_and_counts.csv`; preprocessed `night_ozone_temperature_native_daily.csv`, `MEPED_plotted_values.csv`, `AE_PCN_hourly.csv`, `Kp_3hourly_GFZ.csv` and `Dst_hourly_OMNI.csv`, plus related inputs. See [INTERMEDIATES.md](INTERMEDIATES.md).
- Outputs: PNG figure and marker notes under `src/planetary_waves/two_region_mechanism_profiles_20261021/figure2_two_storms_20261203/`.
- Scope: all panels were rendered in the previous working-package test using a mixture of raw and preprocessed inputs. Independent regeneration of every preprocessed input has not been checked.

## Figure 3 — atmospheric environment and planetary waves

- Run: `python run_figures.py 3`.
- Driver: `src/planetary_waves/plot_figure3_two_storms_20261203.py`.
- Purpose: assembles the atmospheric-environment, W1 amplitude and heat-flux proxy, and EP-flux diagnostic panels.
- Key modules: `plot_figure3_flux_amplitude_EP_nature_20261105.py`, `plot_daily_W1_EP_directions_20261010.py`, `ep_flux_display_20261011.py`, `build_acp2018_event_figures_20261010.py`, and `two_region_mechanism_profiles_20261021/plot_mechanism_chain_2x3_20261022.py`.
- Inputs: MLS-derived wave fields, background data, daily W1 EP fields and precomputed amplitude/proxy tables; exact files and derivations are described in [INTERMEDIATES.md](INTERMEDIATES.md).
- Outputs: PNG and plotting settings under `src/planetary_waves/figure3_two_storms_20261203/`.
- Scope: previous rendering used precomputed input fields; the upstream wave and background inputs have not all been regenerated from original MLS files.

## Figure 4 — wave phase and polar-vortex envelope

- Run: `python run_figures.py 4`.
- Driver: `src/era5/plot_figure4_two_storms_20261203.py`.
- Purpose: plots wave phase, vortex envelope and same-level wave-component reconstructions.
- Key modules: `plot_figure4_wave_vortex_reconstruction_20261027.py`, `figure4_full_depth_data_20261030.py`, `plot_era5_daily_vortex_boundaries.py` and `analyze_w1_w2_vortex_20261025.py` in the same directory.
- Inputs: ERA5-derived `daily_vortex_diagnostics.npz`, MLS wave fields, supporting tables and map boundaries. See [INTERMEDIATES.md](INTERMEDIATES.md).
- Outputs: PNG and diagnostics under `src/era5/results/Figure4_two_storms_20261203/`.
- Scope: the previous figure rendering used existing caches; the complete derivation of all inputs from original ERA5 and MLS datasets remains to be checked.

## Figure 5 — circulation, cold-air transport and surface temperature

- Run: `python run_figures.py 5`.
- Driver: `src/era5/plot_figure5_windkey_20261205.py`.
- Purpose: plots geopotential-height differences, meridional winds, 850-hPa horizontal temperature advection and 2-m temperature anomalies.
- Key modules: `plot_figure5_height_wind_weather_20261101.py`, `plot_actual_west_east_height_20261031.py`, `plot_figure5_snow_region_actual_20261031.py` and `plot_figure5_w2w3_troposphere_impact.py`.
- Inputs: ERA5-derived `actual_height_fields.npz`, `snow_region_actual_fields.npz` and `aligned_daily_fields.npz`; surface-temperature anomaly cache; boundary table and map assets. The old snow-region module name is historical and does not mean snow markers are displayed in this final driver.
- Outputs: PNG and figure settings under `src/era5/results/Figure5_windkey_20261205/`.
- Scope: previous rendering used cached products; the complete raw reanalysis-to-cache workflow has not been independently reproduced.

For all four figures, the previous test used a separate working package with additional files. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md); the present repository currently cannot execute the four commands on its own.

## Plotting updates (December 2026)

The latest drivers add two storm markers at 2024-12-31 16:18 and 2025-01-04 03:00 UTC and date ticks at 00:00 UTC. Daily values represent whole UTC days and must not be interpreted as instantaneous observations. Figure 3h uses a 0–2700 m colour scale and the Figure 3e yellow box starts on 4 January. Figure 5 includes a 10 m s⁻¹ wind reference arrow. Outputs are 600 dpi PNGs. Only plotting and presentation settings changed; see the figure scripts and input descriptions for details.

The December drivers were adapted to repository-relative paths and passed Python syntax checks. A complete run from the published repository has not been verified: the daily-mean tables, processed caches and other source inputs are not included. The original local renderings were checked separately.
