### Stage: climate
###
### Objective: Roll out a scheme (trained emulator or baseline) for years from restart states, reduced to
### drift curves (global means) and yearly mean maps
###     - experiment:   results/<experiment>/<series>/<unit>/rollout/climate.jld2
###     - setup:        results/<scheme>/<unit>/climate.jld2 (baselines only: reference climate, noise floor)
### (rollout_out_dir and rollout_scheme are defined in stages/weather.jl)





function stage_climate(c, job)

    # Set seed for reproducibility
    Random.seed!(c.seed)

    # Output folder
    dir = rollout_out_dir(c, job)
    isfile(joinpath(dir, "climate.jld2")) && !c.overwrite && error("climate.jld2 already exists in $(dir) - set overwrite = true")

    # Spectral grid and the rolled out scheme
    spectral_grid = SpectralGrid(truncation = c.truncation, nlayers = c.nlayers)
    scheme = rollout_scheme(c, job, spectral_grid)



    # Climate leg
    summary = generate_rollout(;
        dir     = dir,
        scheme  = scheme,
        weather = nothing,
        climate = (;
            spectral_grid  = spectral_grid,
            model_type     = c.model_type,
            co2            = c.co2,
            restart_scheme = c.restart_scheme,
            restart_unit   = c.restart_unit,
            restarts       = c.restarts,
            probes         = c.probes,
            n_years        = c.n_years,
            year_days      = c.year_days,
            sample_hours   = c.sample_hours,
            phase_shift    = c.phase_shift,
            fac_pert_T     = c.fac_pert_T,
            seed           = c.seed,
        ),
    )



    # Create and store the info file (probes are NamedTuples of functions, so only their names)
    write_info(;
        dir        = dir,
        file       = "info_climate.toml",
        job        = job,
        provenance = provenance(),
        config     = merge(c, (; probes = collect(string.(keys(c.probes))))),
        scheme     = (; source = isnothing(c.baseline) ? "trained" : "baseline", info_scheme(scheme)...),
        grid       = (; grid_type = string(nameof(spectral_grid.Grid))),
        climate    = (;
            n_traj        = summary.climate.n_traj,
            horizon_days  = summary.climate.horizon_days,
            survived_days = collect(summary.climate.survived_days),
        ),
    )

    return nothing
end
