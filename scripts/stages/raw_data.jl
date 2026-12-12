### Stage: raw data
###
### Objective: Propagate a target scheme and store its full state on a fixed sampling cadence
###     - setup files only, ONE task = ONE trajectory (so all trajectories run in parallel)
###     - output: data/raw_data/<scheme>/<series>/<unit>/traj_XX.jld2





function stage_raw_data(c, job)

    # Output folder, shared by every trajectory of the unit (so it is never cleared, a trajectory file is overwritten)
    dir = mkpath(raw_data_dir(c.scheme, c.series, c.unit))
    file = joinpath(dir, NeuralLongwave.traj_file(c.traj))
    isfile(file) && !c.overwrite && error("$(file) already exists - set overwrite = true")


    # Spectral grid
    spectral_grid = SpectralGrid(truncation = c.truncation, nlayers = c.nlayers)

    # Target scheme, every recipe takes the keys it needs from the config and ignores the rest
    target = build_scheme(c.target_type, spectral_grid; c...)



    # Generate one raw data trajectory
    generate_raw_data(
        traj           = c.traj,
        start          = c.start,
        data_type      = c.data_type,
        dir            = dir,
        seed           = c.seed,

        spectral_grid  = spectral_grid,
        model_type     = c.model_type,
        lw_scheme      = target,
        co2            = c.co2,

        t_spinup       = c.t_spinup,
        start_date     = c.start_date,

        restart_scheme = c.scheme,
        restart_unit   = c.restart_unit,

        sample_hours   = c.sample_hours,
        phase_shift    = c.phase_shift,
        sim_days       = c.sim_days,
        offset_hours   = c.offset_hours,

        fac_pert_T     = c.fac_pert_T,
        fac_pert_q     = c.fac_pert_q,
    )



    # Create and store the info file of this trajectory
    write_info(;
        dir        = dir,
        file       = "info_traj_$(lpad(c.traj, 2, '0')).toml",
        job        = job,
        provenance = provenance(),
        config     = c,
        target     = (; info_scheme(target)...),
        grid       = (; grid_type = string(nameof(spectral_grid.Grid))),
    )

    return nothing
end
