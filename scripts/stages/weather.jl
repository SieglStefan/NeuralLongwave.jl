### Stage: weather
###
### Objective: Roll out a scheme (trained emulator or baseline) for 14 days from the states of a reference
### raw dataset, scored POINTWISE against it at matched lead times
###     - experiment:   results/<experiment>/<series>/<unit>/rollout/weather.jld2
###     - setup:        results/<scheme>/<unit>/weather.jld2 (baselines only)



# Output folder of a rollout (weather and climate of a unit share it, each writes only its own files)
rollout_out_dir(c, job) = job.group == "setup" ? mkpath(reference_dir(c.scheme, c.unit)) :
                                                 mkpath(rollout_dir(job.group, job.series, c.unit))


# Rolled out scheme: the trained emulator of the SAME experiment/series/unit, or a baseline from its recipe
function rollout_scheme(c, job, spectral_grid)

    if isnothing(c.baseline)
        job.group == "setup" && error("A setup file only rolls out baselines ($(c.unit))!")
        init_dir = emulator_dir(job.group, job.series, c.unit)
        scheme = NeuralLongwave.load(; dir = init_dir, file = "emulator.jld2")
        @info "Rolling out the trained emulator at $(init_dir)!"
    else
        scheme = build_scheme(c.baseline, spectral_grid; c...)
        @info "Rolling out the baseline :$(c.baseline)!"
    end

    # Neural emulators run batched (one forward pass per step, same outputs up to Float32 round-off)
    return scheme isa NeuralLW ? BatchedLW(scheme, spectral_grid) : scheme
end



function stage_weather(c, job)

    # Set seed for reproducibility
    Random.seed!(c.seed)

    # Output folder
    dir = rollout_out_dir(c, job)
    isfile(joinpath(dir, "weather.jld2")) && !c.overwrite && error("weather.jld2 already exists in $(dir) - set overwrite = true")

    # Spectral grid and the rolled out scheme
    spectral_grid = SpectralGrid(truncation = c.truncation, nlayers = c.nlayers)
    scheme = rollout_scheme(c, job, spectral_grid)



    # Weather leg (the SW model and its CO2 are taken from the reference raw data)
    summary = generate_rollout(;
        dir     = dir,
        scheme  = scheme,
        climate = nothing,
        weather = (;
            raw_dir      = raw_data_dir(c.raw_scheme, c.raw_series, c.raw_unit),
            trajs        = c.trajs,
            probes       = c.probes,
            horizon_days = c.horizon_days,
            n_starts     = c.n_starts,
            field_days   = c.field_days,
        ),
    )



    # Create and store the info file (probes are NamedTuples of functions, so only their names)
    write_info(;
        dir        = dir,
        file       = "info_weather.toml",
        job        = job,
        provenance = provenance(),
        config     = merge(c, (; probes = collect(string.(keys(c.probes))))),
        scheme     = (; source = isnothing(c.baseline) ? "trained" : "baseline", info_scheme(scheme)...),
        grid       = (; grid_type = string(nameof(spectral_grid.Grid))),
        weather    = (; n_traj = summary.weather.n_traj, horizon_days = summary.weather.horizon_days),
    )

    return nothing
end
