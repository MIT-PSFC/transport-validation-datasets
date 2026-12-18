# transport-validation-datasets
Consolidated methods for generating datasets to validate transport codes and train hybrid physics models

# Dataset structure

Every device is reduced to one schema, listed under [Datasets](#datasets).
Signal names are IMAS-like, units are SI, and each variable carries its IMAS
data dictionary path under its `ref` attribute in the stored files, with the
documentation page under `url`. The per-device sources of each signal live
next to their attributes in the device modules
(`SIGNAL_ATTRS` of `machine/cmod/cmod_dataset.py`, `machine/mast/mast_dataset.py`,
`machine/tcv/tcv_dataset.py` and `machine/d3d/d3d_dataset.py`).
The units and data dictionary paths every store shares are in `store_schema.py`,
and the GEQDSK block's attributes in `machine/generic.py` (`GEQDSK_SIGNAL_ATTRS`).
These conventions are applied to every variable during the stack stage.

COCOS is identified per-shot from the signs of the reconstruction's own Ip, B0, psi and q (`cocos_from_signs`).
This is necessary because an equilibrium produced by EFIT changes COCOS [depending on sign of Ip and B0](https://efit-ai.gitlab.io/efit/files.html).
Each unprocessed file records the COCOS index of its GEQDSK signals in a root
attribute `cocos`, while the final dataset carries it as a per-shot variable.
%%TODO(ZanderKeith): The following two sentences need work%%
The psi signals are per radian on every device (C-Mod, MAST and DIII-D from EFIT,
TCV from LIUQE, whose flux per 2 pi radians is rescaled),
while the IMAS nodes their `ref` points at hold the total flux in Wb, in COCOS 17.

Every file records where it came from in its root attributes.
The unprocessed files of C-Mod and DIII-D carry the source package that pulled the shot, disruption-py
(`source_package`, `source_version`, `source_url`, `source_retrieval_time`,
and `source_commit` when disruption-py was installed from git).
MAST and TCV are read without one and carry none.
Every unprocessed file carries this package as it read the source
(`pull_transport_validation_datasets_commit`, `_dirty`, `_branch`, `_url`, `_version`, plus `pull_dependency_versions`)
and as it filtered the shot, under the same names without `pull_`.
The stores merge those over every shot they hold
(a key the shots disagree on becomes a JSON list of its values),
all but `source_retrieval_time`, which differs between shots by nature,
and `cocos`, `r0`, and the device `per_shot_attrs` (DIII-D `ida_file`), which the stores carry as per-shot variables.
They add the build (`build_time`, `build_host`),
this package as it stacked the store (the same names with `build_` in front),
the run (`dataset_name`, `fit_method`, `fit_mode`, `sol_extension`, `rho_tor_norm_definition`, `time_definition`),
and the run configuration as JSON:
`device_settings` (the `[<device>]` table),
`filters` (every threshold the unprocessed and stack stages applied, see [Filtering](#filtering)),
and `fit_settings` (the fit staging knobs).
The published store carries the attributes of the internal store it is written from,
plus `stripped_signals`, the signals it leaves out.

# Workflow

1: Pull unprocessed data from source and filter down to regions of validity

2: Perform GP profile fitting (DIII-D carries GP fits from IDA onto the fit grid instead)

3: Stack shots into the internal dataset

4: Publish dataset, stripping the internal-only signals

TCV and DIII-D data has no release permission (yet), so those datasets stop at step 3 (`publishable` False):
`--stage all` leaves publishing out, and the publish stage and the IMAS export refuse them.

# Datasets

Two Zarr stores per dataset, under `<data_assembly_dir>/04_datasets/`:

- `<ds_name>_internal.zarr`, the store for internal use, carrying every signal below.
  Built by `DataWorkflow.stack_internal_dataset` (the stack stage).
- `<ds_name>_published.zarr`, the store for release, derived from the internal
  one with the device's `published_strip_signals` stripped out.
  Built by `DataWorkflow.publish_dataset` (the publish stage).

Shots are stacked along `shot` and NaN padded along every other dimension,
so shots of different lengths line up. Only one shot is ever held in memory while
the internal store is built, and the published store is written from it one chunk at a time.
Both are built beside the old store (`<name>.partial.zarr`) and replace it only once complete.
A shot that raises while stacking fails the stack and raises an error to be triaged.

The timebase is a uniform 1 kHz grid.
The pull reads each shot on it from 0 to the last reconstruction of the shot,
on TCV the last whose |Ip| passes the ip `min_filter` threshold and on MAST the last above 100 kA (`SHOT_WINDOW_MIN_IP`).
The unprocessed file and the stores hold only the grid times of the kept segment (step 7 of [Filtering](#filtering)),
and a windowed shotlist narrows the stores to the grid times inside its windows.
`time_idx` is the grid dimension, so shots of different lengths pad to a common size,
and the `time` variable carries the times themselves.

Profiles are from Thomson scattering and equilibria from a reconstruction,
both of which can be slower than 1 kHz or missing for certain timesteps,
so they are held forward over the grid times that follow them
and `fresh_profile` / `fresh_equilibrium` mark the grid times that correspond to an actual measurement.
A profile is held until the next one or the end of the shot on every device, whatever its Thomson cadence,
so dropped slices are bridged, no profile is NaN after a shot's first fitted slice,
and `fresh_profile` alone separates a fresh profile from a held one.
A device's `profile_max_hold` setting caps the hold instead.
The GEQDSK block of a reconstruction is held for at most `MAX_HOLD_PERIODS` (1.5) periods of the reconstruction clock,
or `EQUILIBRIUM_HOLD_FLOOR` (10 ms) when that is longer, so a few missing reconstructions do not cut the shot,
and nothing is carried across the end of the shot or a stretch the filtering cut away.
The 0D signals taken from the reconstruction (`EQUILIBRIUM_0D_SIGNALS`: ip, b0, energy_mhd, beta_tor_norm, volume, and the shape)
hold the last usable reconstruction until the next one, with no limit (`hold_from_usable_reconstructions`),
so they change exactly where `fresh_equilibrium` is 1.

| Group | Signals | Dimensions |
| ------ | ------ | ------ |
| 0D | ip, b0, energy_mhd, beta_tor_norm, volume, n_e_line_average, minor_radius, geometric_axis_r, elongation, triangularity_upper/lower, power_ohm/radiated/nbi/ic/lh/ec | (shot, time_idx) |
| Time | time, fresh_profile, fresh_equilibrium | (shot, time_idx) |
| Per shot | r0, cocos, and on DIII-D ida_file | (shot) |
| Fitted profiles | t_e, n_e, their _error, _latent_error, _gradient, _gradient_error, _fit_status | (shot, time_idx, rho_tor_norm) |
| Equilibrium | the full GEQDSK block: psirz, fpol, pres, ffprime, pprime, qpsi, rbdry, zbdry, rlim, zlim, rmagx, zmagx, simagx, sibdry, bcentr, current, rcentr, rleft, rdim, zmid, zdim | (shot, time_idx, grid) |
| Raw Thomson channels (internal store only) | ts_channel_r, ts_channel_z, ts_channel_t_e, ts_channel_n_e, their _error | (shot, time_idx, ts_channel) |
| IDA points, DIII-D (internal store only) | ida_psi_n, ida_t_e, ida_n_e, their _error | (shot, time_idx, ida_point) |

The profiles are fit on rho_tor_norm from 0 to 1.6, so every fit anchor is on the fit grid and in the fit plots.
Each profile has two errors.
`_error` is the predictive uncertainty, the uncertainty of a new measurement:
in the zk fits the latent std and the channel errors interpolated in rho, in quadrature.
`_latent_error` is the uncertainty of the fitted profile alone.
IDA gives one posterior interval for its profile, stored as both.
In the zk fits the gradient error is latent,
and where a fit is clipped at 0 its gradient and gradient error are 0.
The fit files, the stores, and the IMAS export keep profiles out to rho_tor_norm 1.1.

The heating powers are the launched powers (IMAS `power_launched_*`), not the absorbed ones.
A heating system the device does not have is zero at every grid time (`absent_heating_powers`), so the devices share one schema.
DIII-D stores its helicon power (476 MHz fast wave, the net launched rf `twapwr`) as power_lh,
since the schema has no helicon channel and DIII-D has no lower hybrid.
The power signals (power_ohm/radiated/nbi/ic/lh/ec) are clipped at zero since source records often dip negative
(bolometer baseline drift, channel pickup), and no heating or radiated power is physically negative.

Every stored value is causal, no grid time draws on a later sample, with these exceptions:
power_ohm, and power_radiated on C-Mod and MAST, are smoothed by a centered 5 ms boxcar applied twice (`smoothed_power`, `POWER_SMOOTHING_WINDOW`),
and the dW_pol/dt of power_ohm is first averaged over a centered 10 ms boxcar (`POLOIDAL_ENERGY_RATE_WINDOW`),
11 samples on the 1 kHz grid, since a boxcar always spans an odd count.
DIII-D's `\bolom::prad_tot` instead comes smoothed at the source by a 50 ms boxcar applied twice and is kept as it is,
and TCV's `PradTot` reads smooth at its ~17 ms cadence, so it is only held causally, for at least 60 ms over skipped samples.
TCV's n_e_line_average has the FIR fringe jumps removed from its raw samples, which looks across each jump
and up to 50 ms past it, keeping an isolated rise that decays back (a pellet, 78656) rather than reading it as a jump.
The EFIT, Thomson, and DIII-D IDA slices are snapped to the nearest grid time (`snap_to_grid`), up to 0.5 ms early,
and a Thomson or IDA slice can map through a reconstruction up to `EQ_MATCH_MAX_PERIODS` later than it (see [Filtering](#filtering)).
Each DIII-D IDA profile is a fit over a window centered on its slice time and is kept at that time,
so it uses data up to `max_ida_lookahead` (30 ms) after it.
The read drops the slices whose window ends later than that (`ida_dataset`),
and takes a file without window variables to meet the limit, since IDA-lite fits a 20 ms window by default.
Two Thomson screens judge a channel over every slice of the shot and drop it from all of them:
`cleaning.drop_broken_channels` on C-Mod and `cleaning.persistently_low_channels` on TCV.
Window-average mode fits one profile pooled over each window and fills the whole window with it
(see [Shotlists and time windows](#shotlists-and-time-windows)).
A few constants of a shot are whole-shot medians:
the reconstruction spacing that sets the Thomson reach and the equilibrium hold (`reconstruction_clock_period`),
the signs that fix the COCOS of the reconstructions (`cocos_from_signs`),
and the height of the faulty C-Mod Te channel (`TE_FAULTY_CHANNEL_Z`).
The shot gates also look at the whole kept segment, but they only decide whether a shot is kept.
The choice of the stored grid times also looks ahead, though no stored value is computed from a later sample:
the `end_margin` and the `failure_margin` cut the grid times before a later end or failed time,
the stored-energy crash filter looks its `window` ahead against the 99th percentile of energy_mhd before the end cut,
and the kept segment is the best of all the segments of the shot (`keep_best_segment`).

Every other 0D signal is placed on the 1 kHz grid without interpolation (`signal_on_grid`).
One sampled faster than the grid is averaged over each grid step, grid time t taking the mean of (t - 1 ms, t].
One sampled slower is held forward from its last finite sample for at most `MAX_HOLD_PERIODS` of its own sampling period.
The 0D signals taken from the reconstruction are held as above instead.
Derivatives are backward differences.

ip and b0 are the plasma current and the vacuum toroidal field of the reconstruction,
copied from the `current` and `bcentr` of its GEQDSK block (`EQUILIBRIUM_BLOCK_0D_SOURCES`).
b0 is the field at the fixed major radius r0 = rcentr, as IMAS defines it:
EFIT cpasma and bcentr at 0.66 m on C-Mod,
efm plasma_current_c and bvac_val at the bvac_r of 1.0 m on MAST,
LIUQE Ip and rBt / r0 at 0.88 m on TCV,
and the DISPY EFIT cpasma and bcentr at 1.6955 m on DIII-D.
They share the sign convention of the block, the cocos variable, identified from the current and field of the block.
The measured plasma current is read only to compare with ip, and is not stored.
On TCV it is `LX.Ip` of the MEQ database, the measured current LIUQE fits,
since DEFUSE `I_P` reads 15 to 21 kA low on some shots.
An accepted shot whose measured and reconstruction current magnitudes differ by more than 5 percent of the reconstruction |ip|
(`CURRENT_MISMATCH_WARN_FRACTION`) at a kept grid time with a usable reconstruction
is logged with the largest difference and the fraction of those times past it (`current_mismatch_note`).
The threshold is relative, since C-Mod EFIT cpasma reads about 1 percent above magnetics ip.
beta_tor_norm is normalized as IMAS defines it, 100 beta_tor a |b0| / |Ip|[MA] with beta_tor = 2 mu0 <p> / b0^2 and b0 at r0.
Every device builds it the same way (`generic.normalized_beta`),
from the reconstruction's own stored energy and volume, <p> = 2 W / (3 V), with its own a, b0 and Ip:
EFIT wplasm, vout, aout, bcentr and cpasma on C-Mod, efm plasma_energy, plasma_volume, minor_radius, bvac_val and plasma_current_c on MAST,
LIUQE Wk, Vp, aminor, rBt / r0, and Ip on TCV,
and the DISPY EFIT wmhd, volume, aminor, bcentr and ipmhd on DIII-D.
No reconstruction provides a betan calculated in the same way as IMAS's:
C-Mod's EFIT betan takes |btaxp|, the total field at the magnetic axis,
MAST's efm betan and DIII-D's tree betan take the vacuum field at the geometric axis,
and DEFUSE BETAN normalizes beta_tor by the volume-averaged vacuum field.
volume is that V, the plasma volume inside the boundary of the reconstruction (IMAS `global_quantities/volume`):
EFIT vout on C-Mod, efm plasma_volume on MAST, LIUQE Vp on TCV, and the DISPY EFIT volume on DIII-D.
energy_mhd on MAST is efm plasma_energy, 3/2 the volume integral of the reconstructed pressure.
power_ohm is Ip V_loop - dW_pol/dt, computed from the equilibrium reconstruction alone the same way on every device
(`DataWorkflow.add_equilibrium_signals`, `generic.ohmic_power_on_grid`):
V_loop = sigma_Bp 2 pi dpsi_boundary/dt is the loop voltage at the LCFS from the block's `sibdry`,
W_pol = (pi / mu0) int |grad psi|^2 / R dR dZ is the poloidal field energy inside the boundary from `psirz`
(`poloidal_field_energy`, LIUQE's own Wp to 0.1 percent over a TCV shot),
and Ip is the block's `current`, so the sign convention is the reconstruction's own.
Both derivatives are backward differences between consecutive usable reconstructions, each held like every signal taken from the reconstruction.
dW_pol/dt is then averaged over a centered 10 ms boxcar, 11 samples, on every device (`poloidal_energy_rate_on_grid`),
since the reconstruction jitter of W_pol, differenced 1 ms apart on DIII-D, is the largest noise of power_ohm,
and the difference is smoothed like power_radiated.
No measured loop voltage enters,
the wall flux loops (C-Mod `mflux:v0`, DIII-D `vloopb`) read 35-55 percent off the LCFS voltage at flattop on some shots.
n_e_line_average is the IMAS line average, the interferometer line integral over the chord length inside the plasma:
on C-Mod the TCI chord 4 `nl_04` over EFIT's `rco2v` for that chord (49 to 61 cm over a shot, held like the EFIT 0D signals),
on MAST the level 2 summary `line_average_n_e`,
on TCV the FIR interferometer `NEavg`,
and on DIII-D the EFIT tree's `\density` with the PCS `dssdenest` where the tree has none.

Everything is float32, flags included, because the padding between shots of different lengths is NaN.

# Filtering

Each stage drops what it can judge from its own inputs.
The stores record every threshold in their `filters` attribute,
and the device classes hold them (`min_filter`, `max_filter`, `transient_filter` and the attributes below).

A reconstruction is usable (`usable_reconstructions`) when its axis and boundary psi are finite and meaningfully different,
every value of its psirz is finite, and its q profile gives a reasonable Phi_N map (`phi_n_map`).
The map takes an infinite q at the LCFS, as a diverted reconstruction gives, but no NaN.
All three stages that touch the equilibrium use only the usable ones:
the unprocessed stage holds the reconstruction's 0D signals from them and starts each kept segment where one reaches (step 6 below),
the fit stage maps the Thomson channels through the nearest one,
before or after the slice, within `EQ_MATCH_MAX_PERIODS` (1.5) periods of the reconstruction clock,
and the stack stage holds them onto the grid, so an unusable one is held over by the one before and is not marked fresh.
The reach and the hold both run on the reconstruction clock (`reconstruction_clock_period`), which counts the unusable ones too.

Unprocessed stage (`make_unprocessed_data_files`, `filter_and_plot`), per shot.
Steps 3 to 5 and 9 are the filter spec every device store shares (`filters.py`).
Every check from 3 to 5 cuts the grid times it fails out as a gap (`slice_filter_mask`).
A failed grid time before the end-of-shot cut also cuts the `failure_margin` before it
(30 ms on MAST, 50 ms on C-Mod and TCV, 100 ms on DIII-D), so a segment that ends on a failure leaves out its lead-up:

1. A shot in `shot_blacklist` or numbered below `first_shot` is skipped before its source is read (`excluded_shot_reason`).
2. ip and b0 are copied from the GEQDSK block, the 0D signals of the reconstruction are held, and power_ohm is derived (`add_equilibrium_signals`).
3. End of shot (`end_of_shot_index`): the plasma ends at the last grid time with the reconstruction |ip| at or above its `min_filter` threshold,
   at or before the last usable reconstruction, since past it the held |ip| repeats a value no reconstruction confirmed.
   Everything after `end_margin` (30 ms on TCV and MAST, 50 ms on C-Mod, 100 ms on DIII-D) before that end is cut.
   A shot whose |ip| never reaches the threshold by the last usable reconstruction is rejected.
4. Every 0D signal must be finite, every `min_filter` signal at or above its threshold
   (ip compared as |ip|), and every `max_filter` signal at or below it, on the raw samples.
   The max filters take `greenwald_fraction` = n_e_line_average / n_GW with n_GW = Ip / (pi a^2),
   derived for the filter and not stored.
5. Transients:
   - grid times where a `transient_filter` signal is above its threshold after a centered boxcar of its own window,
     each entry `(threshold, window)`.
     Every device reads the stored power_ohm and power_radiated as they are (window 0),
     since they are smoothed already, or on TCV held from a smooth source.
     The window only selects grid times, no stored value is smoothed by it.
   - grid times a stored-energy crash follows (`energy_crash_filter`, `energy_crash_mask`):
     energy_mhd falls by at least `drop_over_peak` of the shot's peak and by at least `min_drop` within `window` ahead,
     with the peak the 99th percentile of energy_mhd before the end cut.
     The floor keeps the reconstruction noise of a low-energy shot from reading as most of its peak.
     On DIII-D it is half the peak within 50 ms and 100 kJ, fitted to hand-labeled impurity injections and reconnection events,
     which pass it, against the largest sawtooth crashes, which do not.
     On C-Mod it is half the peak within 10 ms and 25 kJ, due to shorter confinement time and lower stored energy.
     On TCV it is 0.65 of the peak within 10 ms and 1 kJ, which separates its largest crash train and a reconstruction spike
     from its ECH turn-offs and sawteeth.
     On MAST it is 0.55 of the peak within 20 ms and 50 kJ, which separates its hand-labeled reconnection events and collapses
     from its NBI turn-offs and ordinary crashes.
   The unprocessed plots shade the transients red (`machine/plots.plot_unprocessed_data`).
6. The leading grid times of each segment are cut up to its first sample
   that a usable reconstruction of the same segment reaches within the GEQDSK block's hold,
   since the store would have no equilibrium before it.
   This is mostly the early parts of a shot, before its first usable reconstruction.
7. Only one segment is kept, shaded green in the accepted-shot plots (`keep_best_segment`):
   the one with the most profile samples, Thomson samples or DIII-D IDA slices (`profile_sample_mask`),
   among those at least `min_pulse_length` long, then the longest.
   DIII-D leaves out the IDA slices its fit input drops whole (`prefit_dropped_samples`),
   so the count holds only slices the fit can use.
   A segment without profiles fits no profile, and the stack stage drops a shot without fits,
   so after a crash the longer side would otherwise win even where the profiles stop before the crash.
   Only the kept segment's reconstructions reach the store,
   so step 6 trims each segment as if it alone were kept, and the best is chosen after every trim.
8. The shot is rejected when the kept segment is shorter than `min_pulse_length` (C-Mod and TCV 0.3 s, DIII-D 0.5 s, MAST 0.2 s).
9. The shot is rejected when `shot_rejection_reason` finds a broken record in what is kept:
   - a mean `power_radiated` below `min_radiated_fraction` of the mean input power, ohmic plus auxiliary (a dead bolometer),
     or above `max_radiated_fraction` of it, since more cannot be radiated than is put in (`radiated_fraction_reason`)
   - a negative median `power_ohm`, the reconstruction's current and boundary flux disagreeing in sign (`ohmic_power_sign_reason`)
   - an `energy_mhd` rise greater than all the input power integrated to its peak (`energy_sanity_reason`),
     from the median over the first 20 ms of the kept times to the 99th percentile,
     with the input integrated at least over those 20 ms, so a reconstruction spike or held step at the start sets neither end

The standardized source pull of every shot is kept unfiltered in `01_unprocessed/source/`.
A rerun filters from it without touching the source.
Each pull is stamped with the code that read it (`pull_*` attributes, `prefixed_build_provenance`),
which the unprocessed file and the store carry, and the store lists the commits when its shots disagree.
A rerun does not check them, so delete `01_unprocessed/source/` after a change to a device read.
A rejection's note in `01_unprocessed/failed_shots/` records the filter settings that made it,
so a rerun skips a shot the same settings rejected and filters it again when they change.
Deleting the unprocessed files (`01_unprocessed/*.nc`) reruns a filter change on the shots that passed.
A change to the filter code alone needs the notes deleted too.
A shot that is accepted loses its note, so the notes count only the current rejections.

Fit stage: the Thomson channels map through the nearest usable reconstruction in reach,
the Thomson screens in `cleaning.py` run on every sample before fitting,
and the fit method's own checks give each slice a fit status.
The zk fits keep the Adam iteration cap of mkgp (`OPTIMIZER_MAXITER`),
and the fit files record in `t_e_fit_capped` and `n_e_fit_capped` whether the winning ascent of each fit stopped there.
The stores leave the flags out, with the hyperparameters.
Each device raises its error bars to its `error_floors` (`cleaning.floor_errors`), recorded in the fit settings:
on C-Mod 15 percent and 15 eV for Te and 10 percent and 1e18 m^-3 for ne, on TCV 5 percent and 10 eV and 1e18 m^-3, none on MAST.
DIII-D has none either, its IDA errors are used as they are.
MAST and TCV drop the channels past rho_tor_norm 1.1 (`MAX_FIT_RHO_TOR_NORM`), C-Mod screens its far SOL with `SOL_NE_MAX` instead.
A channel below psi_N 1 more than 5 mm outside its reconstruction's boundary contour sits in a private flux region,
under an X-point, so it is left unmapped (TCV's vertical chord reaches below the lower X-point, where such channels read a few eV).
DIII-D's IDA points map through the DISPY q profile instead,
and the ida fit method carries IDA's own GP fit onto the fit grid without refitting it,
so the shared Thomson screens do not run on them (`prefit_profiles`).

Before those, each device screens its TS channels in `prepare_fit_input`:

- C-Mod drops the Te of the core channel at z = 0.082 m (`TE_FAULTY_CHANNEL_Z`),
  which reads ~1.6x the low-field-side ECE at the same rho through 2016, and keeps its ne.
  It drops ne readings whose error exceeds 1e20 m^-3 (`NE_ERROR_MAX`),
  ne readings past the separatrix above 0.9e20 m^-3 (`SOL_NE_MAX`),
  readings or errors under 1 eV or 1e17 m^-3 (`READING_MIN`), analysis artifacts,
  Te under 0.4 keV inside rho_tor_norm 0.4 (`CORE_TE_MIN`),
  and readings under 0.35x both rho neighbours inside rho_tor_norm 0.97 (`cleaning.relative_dips`).
  A reading these screens drop takes the other variable of the channel with it (`cleaning.drop_in_both`),
  since Thomson scattering measures Te and ne from one spectrum.
  Channels biased against their neighbours all shot are dropped last,
  in the biased variable only (`cleaning.drop_broken_channels`).
  Errors are floored at 15 percent or 15 eV in Te and 10 percent or 1e18 m^-3 in ne,
  the systematic errors Hughes et al. quote (RSI 72, 1107, 2001).
- MAST drops readings whose error exceeds their value (`cleaning.drop_huge_error_readings`),
  and the inboard channels past rho_tor_norm 0.8 (`MAX_INBOARD_RHO_TOR_NORM`),
  which read 20-40 percent high in Te there (Te not a flux function, choosing outboard side as more conventional tokamak-like).
  Inside it, where the inboard and outboard branches disagree,
  both get half the disagreement added to their errors in quadrature (`cleaning.branch_disagreement_errors`).
- TCV drops readings whose error exceeds their value,
  and the channels of each variable that read far under their rho neighbours for most of a shot (`cleaning.persistently_low_channels`).
  Errors are floored at 5 percent or 10 eV in Te and 5 percent or 1e18 m^-3 in ne.
  Where the branches below and above the axis disagree, both get half the disagreement added to their errors in quadrature.
- DIII-D drops the IDA points whose value or error is not finite and positive
  and the IDA slices left without a usable Te or ne point (`_screened_ida_rows`).
  A point with a large error is kept.
  The read (`ida_dataset`) has already dropped the slices
  whose Te at the innermost psi_N point is over `max_ida_core_te` (20 keV).

The fit plots color the C-Mod core and edge arrays, the MAST inboard and outboard branches
and the TCV branches below and above the axis, and mark the dropped C-Mod Te in red.

Stack stage (`internal_shot_dataset`), per shot:

1. The shots excluded or rejected by the unprocessed stage checks above are left out again.
2. A slice is dropped (`_usable_slice_mask`) when
   - its Te or ne fit status is not usable (not OK or REPAIRED)
   - Te at rho_tor_norm 1 is above `FLAT_TE_EDGE_RATIO` (0.4) of its peak,
     a flat profile from inboard and outboard Thomson channels that disagree after mapping
   - the 1 sigma error of Te or ne anywhere inside the LCFS is larger than the peak of the profile,
     the huge error of one channel carried into the band

   The previous slice holds over a dropped one like over any gap.
3. In a build without time windows, the shot is dropped when it has too few usable slices (`_fresh_profile_rejection_reason`).
   Each usable slice is one fresh profile of the store.
   Every device needs at least 10 (`min_fresh_profiles`).
   C-Mod, MAST, and TCV also need 20 per second of the kept segment (`min_fresh_profile_rate`),
   so one profile is not held over a long stretch of the shot.
   DIII-D has no rate floor, its IDA profiles come at a median 22 per second of stored span
   over the 201 shots of the DIII-D store built from the HBP shotlist.
4. The shot is dropped when its fitted density disagrees with the interferometer (`fit_rejection_reason`).
   The shot median over its slices of mean(n_e over rho_tor_norm 0-1) / `n_e_line_average`
   must sit inside the device's `density_ratio_bounds`.
   A shot with no slice to compare is dropped too.
   The ratio is a proxy for the chord integral, and the bounds absorb its offset on each device.
5. The usable reconstructions are held onto the grid, as above.

Fit slices outside the unprocessed file's time span were fit before a filter change cut them and are dropped,
so a filter change restacks on the old fits.
`export_to_imas` runs checks 1-4 too (`_usable_shot_fit`), so the IMAS export holds the same shots as the stores.

MAST starts at shot 23809 (`first_shot`).
Before it the Thomson density reads ~0.87x the interferometer, against 0.98-1.00 after,
indicating a large change in the Thomson density calibration.

# Known limitations

- **Thomson against interferometer.** Inside the density bounds the two still differ shot to shot.
  The kept shots sit at 0.76-1.16 on C-Mod and 0.75-1.10 on MAST.
- **MAST EFIT vertical glitches.** Single reconstructions jump zmagx and zbdry by 5-10 cm and come back at the next one,
  e.g. 24623 at 0.29-0.33 s (39 reconstructions in 26 shots out of ~1000).
- **Equilibrium gaps.** The 10 ms hold floor bridges a missing reconstruction in the GEQDSK block,
  but not two in a row on MAST (a 15 ms step), which leaves the block NaN there.
  The 0D signals taken from the reconstruction hold across any gap.
  A Thomson slice inside a bridged gap maps through no reconstruction (it reaches only `EQ_MATCH_MAX_PERIODS`),
  so the profile before it is held there.
- **power_ohm is the reconstruction's.** Its loop voltage is the boundary flux derivative of the equilibrium, not a flux loop,
  so it carries the flux noise of the reconstruction (dW_pol/dt averaged over 11 ms, the result smoothed over 5 ms).
  Chosen as a reasonable tradeoff for a consistent definition.
- **MAST summary signals.** The level 2 summary group is the FAIR-MAST 1 kHz resampling of n_e_line_average, power_radiated, and power_nbi,
  whose causality this package does not verify.
- **EFIT `pres` goes slightly negative near the edge**, in 60 percent of C-Mod slices, down to ~2 percent of the core pressure.
  It is an artifact of the EFIT basis functions.
- **TCV density gate.** TCV Thomson ne is calibrated to the FIR interferometer, so `density_ratio_bounds` only catches a broken calibration of either.
  A dead FIR reads ~0 and its Thomson with it (70353, 70356), which the n_e_line_average floor catches instead.
- **TCV branches.** Below the axis Te reads 3-8 percent above the channels above it, ne a few percent.
  The branch error inflation (`cleaning.branch_disagreement_errors`) leaves the fit between the two.
- **TCV broken channels.** Some channels read far under their neighbours for a whole shot (64529 loses six upper ne channels),
  and `cleaning.persistently_low_channels` drops them per variable before fitting.
  A channel that is broken in fewer than half the slices of a shot stays, for the per-sample screens.
- **TCV Thomson timing.** The laser fires every ~17 ms at times like 17.34 ms, which `snap_to_grid` moves to 17 ms, up to 0.5 ms early.
- **DIII-D IDA mapping.** IDA's psi_N comes from its own reconstruction, which the files do not name,
  while the q profile that maps it onto rho_tor_norm comes from the DISPY EFIT.
  IDA gives no point covariance, so its gradient error is a stand-in, 10 percent of |gradient| with a floor of
  0.1 keV and 0.05e20 m^-3 per unit rho_tor_norm (`worker_ida.GRADIENT_ERROR_FRACTION`, `GRADIENT_ERROR_FLOOR`),
  the proportion the GP fits of the other devices show at mid radius.
- **DIII-D IDA file formats.** The older IDA-lite files hold the MAP profile and the standard deviation of the posterior samples (`T_e_err`).
  The newer ones hold the MAP profile, the posterior median (`T_e_med`),
  and the distances from the median to the 15.87 and 84.13 percent quantiles (`T_e_err_low`, `T_e_err_up`), and no samples.
  Both are read as the MAP profile.
  The newer error is the mean of the two distances, half the 68 percent interval (`ida._ida_errors`),
  the symmetric error IDA-lite also pairs with the MAP.
  The same holds for ne.

# Running

One device at a time, through the CLI:

```bash
# Every stage, C-Mod (needs MDSplus access through disruption-py)
uv run python -m transport_validation_datasets.cli cmod /path/to/data_assembly_dir

# 20 shots of MAST (public S3, works anywhere with internet), unprocessed data only
uv run python -m transport_validation_datasets.cli mast /path/to/data_assembly_dir \
    --max_num_shots 20 --stage unprocessed

# GP fitting only, dispatched to the SLURM cluster in the config files
uv run python -m transport_validation_datasets.cli mast /path/to/data_assembly_dir \
    --stage fit --config configs/orcd.toml,configs/$USER.user.toml

# Stack the internal Zarr store from what the first two stages left on disk
uv run python -m transport_validation_datasets.cli mast /path/to/data_assembly_dir \
    --stage stack

# Derive the published store from the internal one
uv run python -m transport_validation_datasets.cli mast /path/to/data_assembly_dir \
    --stage publish

# TCV, on a PSFC machine with the DEFUSE and MEQ NFS, the fits on the cluster, up to the internal store
uv run python -m transport_validation_datasets.cli tcv /path/to/data_assembly_dir \
    --config configs/orcd.toml,configs/$USER.user.toml

# DIII-D, on omega (DIII-D data servers and /fusion), the IDA fits carried over locally, up to the internal store
uv run python -m transport_validation_datasets.cli d3d /path/to/data_assembly_dir
```

TCV and DIII-D stop at the internal store (see [Workflow](#workflow)).
On omega the system MDSplus imports under numpy 1.26, the package's own lock, with Python 3.12
(numpy 1.26 has no Python 3.13 wheel).
Under numpy 2 disruption-py falls back to the mdsthin thin client by itself.

`--help` lists every flag, and the stages resume
so rerunning the same command picks up whatever is not on disk yet.
Stack and publish are the exceptions, each always rebuilds its store.
The fit stage plots every shot's fits to a PDF, about a minute per shot.
`--skip_fit_plots` leaves them out, and a later fit stage without it plots the shots that have no PDF yet.
`--max_fit_pages` caps the pages of each PDF.
The stage directories sit in `data_assembly_dir` itself, so datasets built there under different `--ds_name` share their unprocessed files and fits.
Each run logs to `logs/<ds_name>/`, and a cluster fit pulls each job's SLURM log back into `logs/<ds_name>/fit_jobs/`.
A shot's fit file is rewritten when its batch was refit or this package changed (its `fit_stamp`).
A batch result records the SHA-256 of the staged batch it was fit from.
A result that does not match the staged batch, left locally or on the cluster by another build of the same `--ds_name` and shots,
is deleted and the batch is fit again.

# Configuration

`--config` takes one or more TOML files, comma separated.
These configs are for the cluster the fits are dispatched to and the device-specific settings.
The files are layered so later ones override earlier ones.
For example, to run on the ORCD cluster with some per-user modifications, do something like this:

```bash
--config configs/orcd.toml,configs/$USER.user.toml
```

```toml
# configs/orcd.toml
[cluster]
ssh_host = "orcd-login"
partitions = "sched_mit_psfc_r8@11:00:00"
max_concurrent_jobs = 20

[cmod]
efit_trees = ["EFIT21"]

# configs/<user>.user.toml
[cluster]
ssh_host = "orcd-user"
partitions = "mit_preemptable@8:00:00"
remote_workdir = "/path/on/cluster"
venv_path = "/path/on/cluster/.venv"
```

Keys are dataclass field names:
`ClusterFitConfig` in `gp_fitting/dispatcher.py` for `[cluster]`,
the device workflow's `settings_cls` for `[cmod]`, `[mast]`, `[tcv]` and `[d3d]`
(`CModSettings` in `machine/cmod/cmod_dataset.py`, `MASTSettings` in `machine/mast/mast_dataset.py`,
`TCVSettings` in `machine/tcv/tcv_dataset.py`, `D3DSettings` in `machine/d3d/d3d_dataset.py`).
A key left out keeps its default.
A key the dataclass does not have, or a table that is neither `cluster` nor a device, is an error.
Without a `[cluster]` table each batch is fit locally, serially in this process,
and without `--config` everything keeps its default.
Run-specific choices (`--ds_name`, `--shotlist_file`, `--stage`, `--method`, ...) stay command line flags.

Every device table takes the fit anchors, the virtual observations every GP fit method adds to every Thomson slice
(the ida method on DIII-D fits nothing and ignores them).
Each is a list of `[rho_tor_norm, value, error]` rows in the fit units, Te in keV and ne in 1e20 m^-3, gradients per unit rho_tor_norm.
The defaults pin each profile to zero value and gradient at rho_tor_norm 1.3 to 1.6, and zero gradient at the axis.
They sit past the SOL channels, which rho_tor_norm stretches out to ~1.25.
An anchor outside the device's fit grid is refused, so moving one past 1.6 needs a grid that reaches it.

```toml
[mast]
te_value_anchors = [[1.3, 0.0, 0.01], [1.4, 0.0, 0.01], [1.5, 0.0, 0.01], [1.6, 0.0, 0.01]]
te_grad_anchors = [[0.0, 0.0, 0.0], [1.3, 0.0, 0.1], [1.4, 0.0, 0.1], [1.5, 0.0, 0.1], [1.6, 0.0, 0.1]]
# ne_value_anchors, ne_grad_anchors likewise
```

The anchors are staged into the fit batches,
so changing them needs `--clean_fit_state` or another `data_assembly_dir`.
The fit stage refuses batches staged under any other fit setting, the device's fit bounds and fit grid included.
The fit and stack stages also refuse batches and fit files older than the unprocessed file of their shot,
which a repull or a rerun of the unprocessed stage after a filter change rewrites (`_check_built_after_unprocessed`).
The check reads file times, so a build directory copied elsewhere must keep them (`cp -p`, `rsync -a`).

Every device table also takes `pedestal_rho_tor_norm`, the pedestal location every fit uses, 1.0 by default.
zk places its kernel's length-scale transition there, and akho centers its mtanh there.
One value for both Te and ne. It is staged and checked like the anchors.

```toml
[mast]
pedestal_rho_tor_norm = 1.0
```

Every device table also takes `profile_max_hold`, the longest a fitted profile is held forward onto the 1 kHz grid in seconds.
Left out, each profile is held until the next one or the end of the shot.
In window-average mode each window holds its one profile and `profile_max_hold` has no effect.
It only acts at the stack stage, so changing it needs a restack, not a refit,
and the stores record it in their `device_settings` attribute.

```toml
[tcv]
profile_max_hold = 0.1
```

Every device table also takes `sol_extension`, how the Thomson channels outside the LCFS are placed in rho_tor_norm.
Inside the LCFS the normalized toroidal flux Phi_N is the integral of |q| over psi_N (`phi_n_map`).
Where q diverges at the LCFS of a diverted plasma,
the integral runs past the last finite surface through q = a - b ln(1 - psi_N), fit to the surfaces inside it.
q is undefined outside the LCFS, so Phi_N continues linearly in psi_N,
with the slope from psi_N 0.95 to 1 (`"secant"`, the default) or the slope at the LCFS (`"tangent"`).
The staged positions depend on it, so it is checked like the anchors,
and it is recorded as the `sol_extension` attribute of the fit files and the stores.
The IMAS export maps the fit grid back onto psi through the same extension.

```toml
[cmod]
sol_extension = "tangent"
```

The `[cmod]` table also takes `efit_trees`, the EFIT trees a shot is read from, in order of preference.
The default is only EFIT21 (1 kHz magnetics-only), so a shot EFIT21 fails on is skipped.
Adding ANALYSIS after it turns on pulling those shots from the ANALYSIS tree instead (50 Hz magnetics-only).
Every retrieval reads the EFIT tree at least for its timebase, so a shot takes the first tree that serves all of them.
A tree fails when it is missing or its GEQDSK reconstruction is missing a node,
while a missing aeqdsk node reads NaN with a warning,
and the unprocessed file records the tree it used as its `efit_tree` attribute.
A tree slower than the 1 kHz grid (ANALYSIS reconstructs every ~20 ms) has its EFIT 0D signals held like EFIT21's,
from the last usable reconstruction until the next,
and `fresh_equilibrium` marks grid times where a usable reconstruction exists.
Shots already recorded in `01_unprocessed/failed_shots/` are not retried,
so their records need deleting for a rebuild to try another tree.

```toml
# Opt in to the ANALYSIS fallback
[cmod]
efit_trees = ["EFIT21", "ANALYSIS"]
```

The `[tcv]` table takes `defuse_dir` and `meqdb_dir`, the directories of the DEFUSE exports (`TCVno{shot}.h5`)
and of the MEQ databases holding the LIUQE reconstructions (`TCV{shot}_meqdb.mat`).
The defaults are the PSFC NFS paths, and only shots with both are built.

The `[d3d]` table takes `runtag`, the code_rundb runtag of the EFIT runs every EFIT signal comes from
(`"DISPY"`, the 1 kHz disruption-efit, a shot without one is skipped),
`ida_databases`, the IDA databases in priority order (`DEFAULT_IDA_DATABASES` in `machine/d3d/d3d_dataset.py`),
`max_ida_lookahead`, the longest time an IDA fit window may reach past its slice time (0.030 s),
and `max_ida_core_te`, the highest Te an IDA slice may hold at its innermost psi_N point (20e3 eV).
Each database is a `pattern` with `{shot}` and optional `*` wildcards,
and an optional `shotlist` file in `machine/d3d`, which limits the database to the shots on it.
The defaults limit TMDB_V1c, TMDB_V1a, and TokaMaker_database to the HBP shotlist (`HBP_shotlist_2013_2025`, 1,396 shots up to 204996),
so their later shots are read only by a config that lists them without it.
A shot is read from the first database that has a file for it, and the default shotlist is the union.
Of several files of a shot in one database, each fit over a window of the shot, the one with the most time slices is read.

```toml
[d3d]
runtag = "DISPY"
ida_databases = [
    { pattern = "/fusion/projects/results/ida-results/HBP_database/IDA_{shot}_.cdf" },
    { pattern = "/fusion/projects/results/ida-results/TMDB_V1c/Output/IDA_{shot}_.cdf", shotlist = "HBP_shotlist_2013_2025" },
]
```

A shot with IDA files in several folders can be built from each folder and the best build kept (`machine/d3d/ida_selection.py`).
Each folder is built up to its internal store in a `data_assembly_dir` of its own, with that folder as its only database,
since builds in one directory share their stage files.
`link_selected_builds` keeps for each shot the build whose store holds the most fresh profiles,
then the older file format, then the earlier build in the order given.
It links the unprocessed and fit files of that build into the final `data_assembly_dir`,
and lists every candidate in `ida_build_selection.csv` there.
The stack stage then runs in the final directory with the settings of the folder builds,
and the store names the IDA file of each shot (`ida_file`).

```bash
uv run python -m transport_validation_datasets.machine.d3d.ida_selection /path/to/final_dir /path/to/folder_build_1 /path/to/folder_build_2
uv run python -m transport_validation_datasets.cli d3d /path/to/final_dir --stage stack --config d3d_final.toml
```

# Shotlists and time windows

`--shotlist_file` takes one of two formats:

- plain: one shot number per line, blank lines and lines starting with `#` skipped
- windowed: 
  a CSV whose header holds `shot`, `t_start` and `t_end` [s],
  one row per window and a shot on as many rows as it has windows.
  Other columns are ignored.
  Windows of one shot may overlap, but no two may share a center (closer than 1 ms),
  because the center is where the averaged profile is labeled.

Without a shotlist file the device's own list is used
(C-Mod queries its SQL summary table, MAST reads the list shipped with the package).

The MAST list holds the M7-M9 shots whose stores carry every signal the workflow reads,
whose reconstruction current passes the ip gates of the workflow for at least `min_pulse_length`,
and whose Thomson chord passes within rho_tor_norm 0.1 of the magnetic axis for over 80% of that window.
The CSV records why each shot was rejected, and a rerun with it retries only the shots that could not be read:

```bash
uv run python -m transport_validation_datasets.machine.mast.shotlist build scratch/mast_shotlist/mast_scan.csv
```

The unprocessed stage is the same in every case:
the whole shot is read, filtered, and written,
so the unprocessed files can be reused when the windows change.
Windows act on the fit and stack stages, in one of two modes:

| Mode | Flags | Fit stage | Store |
| ---- | ----- | --------- | ----- |
| per sample | plain shotlist | every Thomson sample fit on its own | the whole accepted shot |
| windowed per sample | windowed shotlist | only the Thomson samples inside a window are fit, on their own | only the grid times inside the windows, profiles held forward but never across a window boundary |
| window average | windowed shotlist and `--average_windows` | every rho-mapped Thomson point inside a window is pooled and fit as one profile (a sample in overlapping windows goes into each) | only the grid times inside the windows, each window filled with its one profile, `fresh_profile` set at the grid time nearest the window center. Where windows overlap a grid time carries the profile of the holding window whose center is nearest |

`--average_windows` with a plain shotlist is an error. Every staged batch and
every fit result records the mode and the windows it was built with, and the
fit and stack stages compare them with the shotlist before doing anything.
A shot whose windows changed, a shot the shotlist no longer lists,
or a mode switch stops the run with an error,
so an edited shotlist can never quietly ship profiles fit for other windows.
`--clean_fit_state` restages everything (or build in another `data_assembly_dir`).
The window list of each shot and the window of each fitted row are
kept in the `03_fit_results` files for debugging (`windows` attribute, `window_index` coordinate).

```bash
# C-Mod scenarios, one fit per Thomson sample inside each window
uv run python -m transport_validation_datasets.cli cmod /path/to/scenarios_dir \
    --ds_name cmod_scenarios --shotlist_file scenarios.csv

# The same windows, one pooled fit per window, in a directory of its own since the fit mode differs
uv run python -m transport_validation_datasets.cli cmod /path/to/scenarios_avg_dir \
    --ds_name cmod_scenarios_avg --shotlist_file scenarios.csv --average_windows
```

# Sources

| Device | Source | Shotlist | Notes |
| ------ | ------ | -------- | ----- |
| C-Mod | MDSplus through disruption-py | 2016 campaign from the C-Mod SQL summary table (Ip above 100 kA, pulse above 0.3 s), kept only on days with blessed Thomson data, less the locked-mode shots and the MP805 (1160503) and MP807 (1160824) runs (`shot_blacklist`) | Needs to run somewhere with MDSplus tree access. A shot needs both the core and the edge Thomson system, the edge samples placed on the core's laser pulses one by one. |
| MAST | Level 1 Zarr store at https://s3.echo.stfc.ac.uk/mast/level1/shots (efm for the equilibrium, ayc for the Thomson profiles), plus the summary group of the level 2 store at https://s3.echo.stfc.ac.uk/mast/level2/shots | 1714 shots from the M7-M9 campaigns, shipped with the package and built by `machine/mast/shotlist.py` | Public, anonymous, read in a thread pool (`--prepare_workers`) |
| DIII-D | MDSplus through disruption-py: the 0D signals (PTDATA ip for the current check, the DISPY EFIT a-file scalars, `\bolom::prad_tot`, pinj, echpwrc, the helicon twapwr) and the full GEQDSK block of the DISPY EFIT run of the shot (the 1 kHz disruption-efit, `code_rundb` runtag DISPY). Te and ne from IDA files, already GP fit on IDA's psi_N points | Every shot an IDA database of `[d3d]` serves (`find_ida_shots`) | Runs on omega. Internal store only. The `ida` fit method is the only one that serves DIII-D, and no other device takes it |
| TCV | DEFUSE exports (`TCVno{shot}.h5`, MATLAB v7.3, h5py): the measured 0D signals and the raw Thomson channels (`SIG/{Te_rho,Ne_rho}/signal/raw`, the vertical chord at R = 0.9 m). The LIUQE reconstructions of the MEQ databases (`TCV{shot}_meqdb.mat`) as the full GEQDSK block (`liuqe_geqdsk_dataset`), the 0D signals of the reconstruction from `LY` (Wk, Vp, and the aminor, rgeom, kappa, deltau, and deltal of the LCFS), and the measured plasma current `LX.Ip` | Every shot with both, 964 from 60001 to 82878 | Runs where the PSFC NFS is mounted. Internal store only. DEFUSE's spline fits are not read |
