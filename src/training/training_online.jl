### Trains a parameterization online in SpeedyWeather.jl
###
### Algorithm:
###
###     - Setup RNG
###     - Setup optimiser and simulations
###             - template: sim used for copying before perturbation
###             - target:   sim used as target for gradient computation
###             - train:    sim of to be trained LW emulator
###     - Prepare the n_starts reference trajectories, all run in parallel (odd ones driven by the emulator)
###     - Prepare the fixed validation states
###     - Prepare logging/saving and validate the warm start (baseline)
###
###     - Loop over updates: n_updates
###         - Block of the update: segment length n_seg (curriculum) and learning rate (warm-up, decay)
###
###         - Loop over reference trajectories and segments: n_starts x n_accum
###             - Copy the reference state onto sim_target and sim_train
###             - Compute gradients over a n_seg timesteps long trajectory
###             - Accumulate gradient
###             - Compute and log metrics
###             - Propagate the reference trajectory for n_seg + n_gap timesteps
###
###         - Calculate mean of accumulated gradients
###         - Update emulator, its running average and the simulations
###         - Validate the averaged emulator after every block
###
###     - Save training plots
###     - Return the averaged emulator





# Function for running an online training
function training_online(;
    spectral_grid,      # spectral_grid of the model
    emulator,           # longwave parameterization emulator to be trained
    tc,                 # run configuration (TrainConfigOnline)
)

    # Set seed for reproducibility
    Random.seed!(tc.seed)


    # Setup optimiser
    opt_state, _ = setup_optimiser(tc, ps=emulator.ps)

    # Setup simulations (template, training and target)
    sims = setup_simulations(spectral_grid, tc, emulator)


    # Reference trajectories, all prepared once and run in parallel
    #   - odd ones are driven by the emulator (its own drifted climate), even ones by the target
    driven   = [isodd(k) for k in 1:tc.n_starts]
    sim_refs = [prepare_reference(driven[k] ? sims.emulator : sims.template, tc, tc.n_seg_max,
                    pick_restart_state(tc.restart_scheme, tc.restart_unit, k, tc.n_starts, tc.restarts))
                for k in 1:tc.n_starts]

    # Fixed validation states, driven by the target (the same states at every validation)
    vals = [deepcopy(prepare_reference(sims.template, tc, tc.n_seg_val,
                restart_state(tc.restart_scheme, tc.restart_unit, run, season)).variables)
            for (run, season) in tc.val_restarts]


    # Parameters of the warm start (for the displacement) and their running average (the returned emulator)
    ps0    = deepcopy(emulator.ps)
    ps_ema = deepcopy(emulator.ps)


    # Initalize .csv files for logging
    metric_keys = keys(compute_metrics(
        residuals_online(sims.emulator.variables, sims.target.variables),
        tc.loss_config,
        emulator,
        make_zero(emulator.ps))
    )
    csv_init((:start, :update, :accum, :n_seg, :eta, :disp), metric_keys; dir=tc.dir, file="training.csv")
    csv_init((:update, :state), metric_keys; dir=tc.dir, file="validation_online.csv")

    # Initialize folder for training plots
    mkpath(joinpath(tc.dir, "train_plots"))


    # Print training config
    print_config(tc, sims.template.model.time_stepping.Δt)

    if !tc.do_autodiff
        @warn "Autodiff is deactivated! Enzyme.autodiff is NOT used!"
    end


    # Validation of the warm start: the baseline every later validation is compared to
    log_validation(sims, vals, tc, emulator, 0)

    # Print training start information
    @info "Online training started!"



    ### Main training loop
    for update in 1:tc.n_updates

        # Block of this update: 0 for the first n_block updates, then 1, 2, ...
        i_block = (update - 1) ÷ tc.n_block

        # Curriculum: the segment grows per block up to n_seg_max, the T normalization grows with it
        n_seg  = min(tc.n_seg_0 + i_block * tc.n_seg_inc, tc.n_seg_max)
        tc_seg = @set tc.loss_config = segment_loss_config(tc.loss_config, n_seg, tc.n_seg_0)

        # Learning rate: linear warm-up over n_warmup updates, then decay per block
        #   (Float32 throughout: the Adam rule was set up with a Float32 eta and cannot take a Float64)
        eta = tc.eta0 * min(1f0, Float32(update / tc.n_warmup)) * tc.eta_decay^i_block
        Optimisers.adjust!(opt_state, eta)

        # Print information of starting first training update step
        update == 1 && @info "Start 1st training step!"


        # Define gradient sum
        grad_sum = nothing

        ### Loop over reference trajectories and segments: every update sees all seasons
        for (i_start, sim_ref) in enumerate(sim_refs), accum in 1:tc.n_accum

            # Copy reference variables
            vars0 = deepcopy(sim_ref.variables)

            # Set target and training variables to reference variables
            restart_from!(sims.target, vars0, n_seg)
            restart_from!(sims.emulator, vars0, n_seg)


            # Compute gradients
            grads = compute_gradients(tc_seg, sims, vars0, n_seg)

            # Fail loudly: one NaN gradient turns every parameter into NaN permanently
            isfinite(tree_l2norm(grads)) || error("non-finite gradient at update $(update), start $(i_start), accum $(accum)")

            # Accumulate gradients
            grad_sum = isnothing(grad_sum) ? grads : tree_add(grad_sum, grads)


            # Compute metrics for logging (disp: relative distance of the parameters from the warm start)
            metrics = compute_metrics(
                residuals_online(sims.emulator.variables, sims.target.variables),
                tc_seg.loss_config,
                emulator,
                grads
            )
            disp = tree_l2norm(tree_sub(emulator.ps, ps0)) / tree_l2norm(ps0)
            csv_row!((; start = i_start, update, accum, n_seg, eta, disp); metrics, dir=tc.dir, file="training.csv")


            # Propagate reference trajectory forward (an emulator-driven one can blow up)
            sim_timesteps!(sim_ref, n_seg + tc.n_gap)
            isfinite(sum(SpeedyWeather.get_step(sim_ref.variables.grid.temperature))) ||
                error("reference trajectory $(i_start) went non-finite at update $(update)")
        end


        ### Update emulator after all segments
        # Calculate mean
        grad_mean = tree_scale(grad_sum, 1f0 / (tc.n_starts * tc.n_accum))

        # Update optimiser and emulator
        opt_state, ps_new = Optimisers.update(opt_state, emulator.ps, grad_mean)
        emulator = update_ps(emulator, ps_new)

        # Running average of the parameters (the returned emulator), written as ema += (1 - decay) * (ps - ema)
        #   so that unchanged parameters stay bit-identical
        ps_ema = tree_add(ps_ema, tree_scale(tree_sub(emulator.ps, ps_ema), 1f0 - tc.ema_decay))


        # Update training simulation and the emulator-driven reference trajectories
        sims     = @set sims.emulator.model.longwave_radiation = emulator
        sim_refs = [driven[k] ? (@set sim.model.longwave_radiation = emulator) : sim for (k, sim) in enumerate(sim_refs)]


        # Validate the averaged emulator after every block
        update % tc.n_block == 0 && log_validation(sims, vals, tc, update_ps(emulator, ps_ema), update)
    end

    # Log info
    @info "Training finished!"

    # Save training figures (one block = all segments of one update)
    save_training_plots(tc; n_block = tc.n_starts * tc.n_accum)


    # Return the averaged emulator
    return update_ps(emulator, ps_ema)
end



# Loss configuration of a segment of n_seg steps: the T error grows with the segment, so does its normalization
segment_loss_config(lc, n_seg, n_seg_0) = LossConfig(
    lc.loss_weights,
    merge(lc.norm_weights, (; T = lc.norm_weights.T .* Float32(n_seg / n_seg_0))),
    lc.area_weights,
)



# Validation: loss of an emulator against the target on the fixed validation states (forward only, no gradient)
function log_validation(sims, vals, tc, emulator, update)

    # Training simulation with the validated emulator, loss normalized to the validation segment
    sims_val = @set sims.emulator.model.longwave_radiation = emulator
    lc_val   = segment_loss_config(tc.loss_config, tc.n_seg_val, tc.n_seg_0)

    # One row per validation state
    for (state, vars0) in enumerate(vals)

        restart_from!(sims_val.target,   vars0, tc.n_seg_val)
        restart_from!(sims_val.emulator, vars0, tc.n_seg_val)

        metrics = compute_metrics(
            residuals_online(sims_val.emulator.variables, sims_val.target.variables),
            lc_val,
            emulator,
            make_zero(emulator.ps)
        )
        csv_row!((; update, state); metrics, dir=tc.dir, file="validation_online.csv")
    end

    return nothing
end
