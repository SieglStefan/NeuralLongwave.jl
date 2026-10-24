### Climate Evaluation
###
### Evaluations of pre-generated multi-year climate rollouts (generate_rollout)
###         - 1) Helpers
###         - 2) Processing
###         - 3) Statistics
###         - 4) Plotting
###
### Rollout forms: rollout.___
###         - global_mean:  (sample, layer, traj)
###         - year_mean:    (year, gridpoint, layer, traj)
###
### Possible evaluations include:
###         - Climate table:            global bias (± t-interval) and RMSB (± bootstrap interval) per unit,
###                                     for the forest plot (plot_forest) and the skill planes (plot_skill_plane)
###         - Climate drift:            global bias vs. time
###         - Zonal cross sections:     layer vs. ring (heatmap) of the bias
###         - Lon-lat maps:             lon. vs. lat. (heatmap) of the bias, column mean or one layer










### 1) Helpers

# Check that a rollout and its reference are comparable: same start states and same sampling
function check_climate_pair(rollout, ref)

    # Settings that have to agree, with their values in the rollout and the reference
    checks = (;
        restart_scheme   = (rollout.restart_scheme, ref.restart_scheme),        # same restart state scheme folder
        restart_unit     = (rollout.restart_unit, ref.restart_unit),            # same restart state unit
        traj_run         = (rollout.traj_run, ref.traj_run),                    # same restart runs
        traj_season      = (rollout.traj_season, ref.traj_season),              # same restart seasons
        gap_days         = (rollout.gap_days, ref.gap_days),                    # same gap between samples
        samples_per_year = (rollout.samples_per_year, ref.samples_per_year),    # same total number of samples per year
    )

    # Throw an error naming every mismatching setting
    mismatch = [key for key in keys(checks) if checks[key][1] != checks[key][2]]
    isempty(mismatch) || error("Rollout and reference are not comparable - different settings: " *
                               join(["$(key) = $(checks[key][1]) vs. $(checks[key][2])" for key in mismatch], ", "))

    return nothing
end



# Calculate bias (unit - reference) of a specific probe, averaged over one or several years (e.g. 3 or 2:10)
#   - trajs: subset of the trajectories (e.g. 1:6), : = all
function bias_years(rollout, ref, probe, years; trajs = :)

    # Check that both rollouts are comparable
    check_climate_pair(rollout, ref)

    # Average the chosen years (vcat turns 3 into [3]) to obtain (gridpoint, layer, traj)
    run = dropdims(mean(rollout.year_mean[probe][vcat(years), :, :, trajs]; dims = 1); dims = 1)
    reference = dropdims(mean(ref.year_mean[probe][vcat(years), :, :, trajs]; dims = 1); dims = 1)

    return run .- reference
end



# Part of a curve between two days (days = nothing: keeps the whole curve)
#   - curve is of shape (; days = [...], mean = [...], std = [...], rms = [...], n_valid = [...])
#   - days = (start, end)
function crop(curve, days)

    # Keep the whole curve
    isnothing(days) && return curve

    # Calculate indices of to be kept curve
    keep = (curve.days .>= days[1]) .& (curve.days .<= days[2])

    # Crop curve to obtain e.g. (; days = [4,5,6], mean = [mean[4], ...], ...)
    return map(entry -> entry[keep], curve)
end










### 2) Processing

# Returns climate bias statistics (mean, std, min, max, rms, n_valid) of a specific probe
#   - every trajectory is smoothed FIRST, then the statistics are taken across trajectories
function climate_drift(rollout, ref, probe; smooth_days = 366)

    # Check that both rollouts are comparable
    check_climate_pair(rollout, ref)

    # Samples both rollouts have (the shorter rollout sets the length)
    n_samples = min(length(rollout.days), length(ref.days))
    days = rollout.days[1:n_samples]

    # Calculate bias between unit and reference and average over layers to obtain (sample, traj)
    diff = rollout.global_mean[probe][1:n_samples, :, :] .- ref.global_mean[probe][1:n_samples, :, :]
    column_bias = dropdims(mean(diff; dims = 2); dims = 2)

    # Smoothing window in samples units
    window = round(Int, smooth_days / rollout.gap_days)


    # No smoothing requested: statistics of the raw bias
    window == 0 && return (; days, traj_stats(column_bias)...)


    # Smooth every trajectory separately with a running mean
    n_traj = size(column_bias, 2)
    smoothed = [running_mean(days, view(column_bias, :, traj), window) for traj in 1:n_traj]

    # Shortened day axis (the same for every trajectory) and smoothed bias in form (sample, traj)
    smoothed_days = first(smoothed[1])
    smoothed_bias = zeros(length(smoothed_days), n_traj)
    for traj in 1:n_traj
        smoothed_bias[:, traj] = last(smoothed[traj])
    end

    # Alive trajectories of every raw sample (a trajectory never revives after its blow-up)
    alive_raw = [count(isfinite, view(column_bias, i, :)) for i in axes(column_bias, 1)]

    # Raw sample at the center of every smoothing window (as in running_mean)
    centers = (1:length(smoothed_days)) .+ window ÷ 2

    # Compute and return trajectory statistics of the smoothed biases (sample, ), but n_valid from the RAW
    # bias at the window center: the running mean skips NaNs, so a dead trajectory would otherwise count
    # as alive for half a window (the death line of draw_curve! came ~window/2 too late)
    return merge(traj_stats(smoothed_bias), (; days = smoothed_days, n_valid = alive_raw[centers]))
end



# Zonal cross section of the bias of given years in form of (ring, layer)
#   - the ring mean is taken per trajectory FIRST, then the mean over trajectories
function climate_zonal(rollout, ref, probe; years = 3:7)

    # Calculate bias of given years to obtain (gridpoint, layer, traj) and extract grid
    traj_bias = bias_years(rollout, ref, probe, years)
    grid = rollout.spectral_grid.grid

    # Calculate mean along grid dimension (group into rings) to obtain (ring, layer, traj)
    #   - eachring(grid) returns e.g. 1:20, 21:44, ... for every ring
    zonal_bias = [mean(view(traj_bias, ring, k, traj))
                  for ring in eachring(grid), k in axes(traj_bias, 2), traj in axes(traj_bias, 3)]


    # Calculate trajectory statistics per layer and reduce them to the metric (ring, layer)
    zonal = zeros(size(zonal_bias, 1), size(zonal_bias, 2))
    for k in axes(zonal_bias, 2)
        zonal[:, k] = traj_stats(view(zonal_bias, :, k, :)).mean
    end

    return zonal
end


# Lon-lat map of the bias of given years: one value per grid point, mean over trajectories
#   - layer = nothing: mean over all layers (column), a number: only that layer
function climate_lonlat(rollout, ref, probe; years = 3:7, layer = nothing)

    # Bias of given years (gridpoint, layer, traj)
    traj_bias = bias_years(rollout, ref, probe, years)

    # Chosen layers, averaged to (gridpoint, traj)
    layers    = isnothing(layer) ? axes(traj_bias, 2) : (layer:layer)
    map_bias  = dropdims(mean(view(traj_bias, :, layers, :); dims = 2); dims = 2)

    # Mean over trajectories (gridpoint, )
    return traj_stats(map_bias).mean
end










### 3) Statistics

# Two-sided 95 % quantile of Student's t distribution for df degrees of freedom 
#   - 95% of the area lies between -t_crit and + t_crit (2.5% in each tail)
#   - normal distribution: t_crit = 1.96 (≈ 2 SE)
#   - Student's t: the std is estimated from few samples, so the tails are wider (df = 11: t_crit ≈ 2.2)
#   - a mean further than t_crit * SE from 0 is not explained by chance
t_quantile(df) = df < 1 ? NaN : Distributions.quantile(Distributions.TDist(df), 0.975)



# Climate statistics of the bias (unit - reference), over the trajectories (= restarts)
#   - per trajectory i:     d_i = area-weighted mean of (unit - reference) over grid points and layers
#   - bias, std, se:        mean, standard deviation and standard error (std / sqrt(n)) of the d_i
#   - n_valid, n_traj:      trajectories that completed the years / all trajectories
function climate_stats(rollout, ref; probe = :T, years = 3:7, trajs = :)

    # Calculate bias of given years to obtain (gridpoint, layer, traj) and extract area weights
    traj_bias = bias_years(rollout, ref, probe, years; trajs)
    w = area_weights(rollout.spectral_grid)


    # Per trajectory, as a one-row matrix (1, traj): the global signed bias d_i
    #   - (1,12) form for traj_stats()
    global_bias = [wmean(view(traj_bias, :, :, traj), w) for _ in 1:1, traj in axes(traj_bias, 3)]

    # Statistics over trajectories
    stats = traj_stats(global_bias)


    return (; bias    = stats.mean[1],
              std     = stats.std[1],
              se      = stats.std[1] / sqrt(stats.n_valid[1]),
              n_valid = stats.n_valid[1],
              n_traj  = size(traj_bias, 3))
end



# Root mean square bias (RMSB) of a bias array (gridpoint, layer, traj), as in NeuralGCM
#   - first the bias field averaged over the trajectories (the mean climate difference), (gridpoint, layer)
#   - then the area-weighted root mean square of that field over all grid points and layers
rmsb(traj_bias, w) = sqrt(wmean(abs2.(dropdims(mean(traj_bias; dims = 3); dims = 3)), w))


# RMSB of a probe, its 95 % jackknife interval and the noise-corrected RMSB
#   - jackknife: the RMSB is recomputed n times, each time without one trajectory; the spread of these values gives
#     the standard error SE = sqrt((n-1)/n * sum((θ_i - mean(θ))²)), the interval is RMSB ± t_quantile(n-1) * SE
#   - even a perfect emulator has RMSB > 0 (ensemble noise): compare with the noise floor (climate_noise)
#   - corr: estimate of the RMSB of an infinite ensemble, sqrt(RMSB² - noise²) (0 if negative), where
#     noise² = area-weighted mean of (variance of the bias over the trajectories / n)
function climate_rmsb(rollout, ref; probe = :T, years = 3:7, trajs = :)

    # Bias of given years (gridpoint, layer, traj), area weights and number of trajectories
    traj_bias = bias_years(rollout, ref, probe, years; trajs)
    w = area_weights(rollout.spectral_grid)
    n = size(traj_bias, 3)

    # RMSB of all trajectories
    value = rmsb(traj_bias, w)

    # Jackknife: RMSB without trajectory i, its standard error and the 95 % interval
    leave_one_out = [rmsb(traj_bias[:, :, setdiff(1:n, i)], w) for i in 1:n]
    se   = sqrt((n - 1) / n * sum(abs2, leave_one_out .- mean(leave_one_out)))
    half = t_quantile(n - 1) * se

    # Noise-corrected RMSB
    noise2 = wmean(dropdims(var(traj_bias; dims = 3); dims = 3) ./ n, w)
    corr   = sqrt(max(value^2 - noise2, 0))

    return (; rmsb = value, se, lo = value - half, hi = value + half, corr)
end


# Climate skill of every rollout, one row per unit and for every probe:
#   - bias_<probe>, bias_<probe>_lo/hi:   global bias and its 95 % t-interval (climate_stats)
#   - rmsb_<probe>, rmsb_<probe>_lo/hi:   RMSB and its 95 % jackknife interval (climate_rmsb)
#   - rmsbcorr_<probe>:                   noise-corrected RMSB (estimate for an infinite ensemble)
#   - e.g. probes = (:T, :imb_TOA) -> bias_T, ..., rmsbcorr_imb_TOA
function climate_table(rollouts, ref; probes = (:T,), years = 3:7, trajs = :)

    return DataFrame(map(collect(keys(rollouts))) do unit

        # Columns of every probe
        columns = map(probes) do probe
            s    = climate_stats(rollouts[unit], ref; probe, years, trajs)
            r    = climate_rmsb(rollouts[unit], ref; probe, years, trajs)
            half = t_quantile(s.n_valid - 1) * s.se

            (Symbol("bias_$(probe)")    => s.bias,
             Symbol("bias_$(probe)_lo") => s.bias - half,
             Symbol("bias_$(probe)_hi") => s.bias + half,
             Symbol("rmsb_$(probe)")    => r.rmsb,
             Symbol("rmsb_$(probe)_lo") => r.lo,
             Symbol("rmsb_$(probe)_hi") => r.hi,
             Symbol("rmsbcorr_$(probe)") => r.corr)
        end

        return (; unit = string(unit), (column for probe_columns in columns for column in probe_columns)...)
    end)
end










### 4) Plotting

# Climate drift (bias=unit-reference) against time, one panel per probe, one line per rollout
function plot_climate_drift(
    rollouts,                                   # climate rollouts, keyed by unit
    ref,                                        # reference climate rollout (OBLW/climate_ref)
    probes = (:T, :imb_TOA, :olw, :slwd);       # one panel each
    days   = nothing,                           # shown days, e.g. (732, 1098) (nothing = the whole run)
    smooth_days = 366,                          # temporal smoothing window in days
    looks  = nothing,                           # appearance per unit
    title  = "",                                # figure title
    style  = (;),                               # entries of drift_style() to change
)

    # Full style and figure
    style     = checked_merge(drift_style(), style)
    n_panels  = length(probes)
    n_entries = n_legend_entries(looks, keys(rollouts))
    fig       = new_figure(style, n_panels; title, n_entries)


    # One panel per probe
    panel_ax = map(enumerate(probes)) do (i_panel, probe)

        # Define panel
        ax = panel(fig, style, i_panel, n_panels; xlabel = "time [days]", ylabel = axis_label(:bias, probe))

        # One line per rollout: the bias averaged over trajectories, smoothed by a running mean
        for (i_unit, (unit, rollout)) in enumerate(pairs(rollouts))
            curve = crop(climate_drift(rollout, ref, probe; smooth_days), days)
            draw_curve!(ax, curve, look_of(looks, unit, i_unit, style), style;
                        n_traj = length(rollout.traj_run))
        end

        return ax
    end

    # Add legend and title to the figure
    add_legend!(fig, first(panel_ax), style, n_panels, n_entries)
    add_title!(fig, style, title)

    return fig
end



# Zonal cross section (latitude x layer) of the bias of given years, one panel per rollout
function plot_climate_zonal(
    rollouts,               # climate rollouts, keyed by unit
    ref,                    # reference climate rollout (OBLW/climate_ref)
    probe;                  # probe (a profile, e.g. :T)
    years  = 3:7,           # averaged years (e.g. 3 or 2:10)
    looks  = nothing,       # labels per unit (panel titles)
    layout = nothing,       # panel layout, 0/1 matrix e.g. [0 1 0; 1 1 1; 1 1 1] (nothing = row by row)
    title  = "",            # figure title
    style  = (;),           # entries of zonal_style() to change
)

    # Compute sections for each rollout and extract latitude of rings
    sections = [climate_zonal(rollout, ref, probe; years) for rollout in values(rollouts)]
    latd     = RingGrids.get_latd(first(values(rollouts)).spectral_grid.grid)

    # Plot heatmaps
    return plot_zonal(sections, latd; titles = unit_names(looks, keys(rollouts)),
                      signed = true, label = axis_label(:bias, probe), title, layout, style)
end



# Lon-lat maps of the bias of given years, one panel per rollout
#   - layer = nothing: mean over all layers (column), a number: only that layer (1 = top, nlayers = surface)
function plot_climate_lonlat(
    rollouts,               # climate rollouts, keyed by unit
    ref,                    # reference climate rollout (OBLW/climate_ref)
    probe;                  # probe (e.g. :T, :olw)
    years  = 3:7,           # averaged years (e.g. 3 or 2:10)
    layer  = nothing,       # layer of a profile (nothing = column mean)
    looks  = nothing,       # labels per unit (panel titles)
    layout = nothing,       # panel layout, 0/1 matrix e.g. [0 1 0; 1 1 1; 1 1 1] (nothing = row by row)
    title  = "",            # figure title
    style  = (;),           # entries of lonlat_style() to change
)

    # Compute maps for each rollout
    maps = [climate_lonlat(rollout, ref, probe; years, layer) for rollout in values(rollouts)]
    grid = first(values(rollouts)).spectral_grid.grid

    # Plot heatmaps
    return plot_lonlat(maps, grid; titles = unit_names(looks, keys(rollouts)),
                       signed = true, label = axis_label(:bias, probe), title, layout, style)
end
