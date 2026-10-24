### Online training tests (AD tier, ~1 h Enzyme compile per (emulator, output form) pair)
###
### Runs only if test_AD = true in runtests.jl, for every pair in AD_configs
###         - 1) The Enzyme gradient matches a finite difference of the loss
###         - 2) A short online training with AD runs, logs and changes the parameters

@isdefined(SG) || include("setup.jl")
@isdefined(AD_configs) || (AD_configs = [(:mlp, :planck)])





@testset "online training (AD): $(emulator) + $(of_name)" for (emulator, of_name) in AD_configs

    n_seg = 3

    tc = TrainConfigOnline(;
        unit           = "test_online_$(emulator)_$(of_name)",
        dir            = mktempdir(),
        seed           = 1,
        model          = PrimitiveWetModel,
        target         = oblw(),
        restart_scheme = RESTART.scheme,
        restart_unit   = RESTART.unit,
        restarts       = [(1, 1), (1, 7)],
        val_restarts   = [(1, 4)],
        eta0           = 1f-3,
        eta_decay      = 1f0,
        clip_norm      = 1f0,
        weight_decay   = 0f0,
        loss_config    = LossConfig(; spectral_grid = SG, ZSCORE..., n_seg_0 = n_seg, dt_sec = Leapfrog(SG).Δt,
                                      loss_weights = (; T = 1f0, olw = 1f0, slwd = 1f0)),
        t_spinup       = Hour(6),
        n_starts       = 2,
        n_updates      = 2,
        n_accum        = 1,
        n_block        = 1,
        n_warmup       = 1,
        ema_decay      = 0.5f0,
        n_seg_0        = n_seg,
        n_seg_inc      = 0,
        n_seg_max      = n_seg,
        n_seg_val      = n_seg,
        n_gap          = 2,
        fac_pert_T     = 1f0,
        fac_pert_q     = 0.1f0,
        do_autodiff    = true,
    )

    em0  = test_emulator(emulator, of_name)
    flat(ps) = first(Optimisers.destructure(ps))



    ### 1) Enzyme gradient == finite difference of the loss
    @testset "gradient vs finite difference" begin

        # One segment, exactly as training_online sets it up
        sims    = NL.setup_simulations(SG, tc, em0)
        sim_ref = NL.prepare_reference(sims.template, tc, tc.n_seg_max, restart(1, 1))
        vars0   = deepcopy(sim_ref.variables)
        NL.restart_from!(sims.target,   vars0, n_seg)
        NL.restart_from!(sims.emulator, vars0, n_seg)

        # Only the flux terms are checked: the T term is below Float32 resolution after a few steps
        #   (T residuals ~1e-4 K vs Float32 spacing ~1.5e-5 K at 250 K), so its finite difference is pure
        #   quantization noise (measured 09-28: FD jumps sign with h). olw/slwd matched AD to 3-4 digits.
        tc_flux = @set tc.loss_config.loss_weights = (; T = 0f0, olw = 1f0, slwd = 1f0)

        # Enzyme gradient (the compile takes ~1 h)
        grads = NL.compute_gradients(tc_flux, sims, vars0, n_seg)
        g = flat(grads)
        @test all(isfinite, g)
        @test norm(g) > 0

        # Loss after n_seg steps for other emulator parameters
        em_sim = sims.emulator.model.longwave_radiation
        p, re  = Optimisers.destructure(em_sim.ps)
        function loss_at(ps)
            sims_e = @set sims.emulator.model.longwave_radiation = NL.update_ps(em_sim, ps)      # @set returns the whole NamedTuple
            NL.restart_from!(sims_e.emulator, vars0, n_seg)
            return NL.loss_online(sims_e.emulator.variables, sims.target.variables, tc_flux.loss_config)
        end

        # Central difference along a random unit direction == directional derivative of the gradient
        #   step-size sweep: FD converging to the AD value -> AD correct; FD staying off -> AD misses a path
        d   = normalize(randn(Xoshiro(5), Float32, length(p)))
        hs  = (1f-1, 3f-2, 1f-2, 3f-3, 1f-3)
        fds = [(loss_at(re(p .+ h .* d)) - loss_at(re(p .- h .* d))) / (2h) for h in hs]
        @info "gradient check" directional = dot(g, d) steps = hs finite_differences = fds
        @test fds[2] ≈ fds[3] rtol = 0.01                  # FD itself converged (sanity of the check)
        @test dot(g, d) ≈ fds[3] rtol = 0.01
    end



    ### 2) Short online training with AD (reuses the compiled gradient)
    @testset "online training run" begin

        em = run_training(SG, em0, tc)

        train = NL.csv_read(; dir = tc.dir, file = "training.csv")
        @test size(train, 1) == tc.n_starts * tc.n_updates * tc.n_accum
        @test all(isfinite, train.loss_total)
        @test all(train.gnorm .> 0)
        @test flat(em.ps) != flat(em0.ps)
        @test isfile(joinpath(tc.dir, "emulator.jld2"))

        # Validation: the warm start (update 0) plus one row per block, one per validation state
        val = NL.csv_read(; dir = tc.dir, file = "validation_online.csv")
        @test size(val, 1) == (1 + tc.n_updates ÷ tc.n_block) * length(tc.val_restarts)
        @test all(isfinite, val.loss_total)
    end
end
