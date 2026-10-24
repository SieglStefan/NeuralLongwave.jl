### Offline <-> online consistency tests
###
### Offline training and online use must see the same emulator, the same inputs and the same outputs
###         - 1) Offline forward pass == in-sim forward pass (every tested emulator and output form)
###         - 2) Linear/Planck coefficient fits decode back to the targets (Y-ordering trap)
###         - 3) Handover: a stored (offline-trained) emulator enters the online simulations unchanged
###         - 4) update_ps reaches the simulation, without aliasing the old emulator
###         - 5) Online training loop without AD (restart picking, perturbation, logging, plots)

@isdefined(SG) || include("setup.jl")





@testset "offline <-> online" begin

    # Tiny OBLW raw data (4 daily states) and its column IO, exactly as derive_column_io builds it
    raw_dir = make_raw_data(mktempdir(); sim_days = 3)
    cio     = NL.create_column_io(raw_dir, [1])
    j       = 2                                     # stored state used below (d[j] is column_io index j+1)

    npoints, n = SG.npoints, NLAYERS
    flat(ps)   = first(Optimisers.destructure(ps))


    # Load state j of the raw data into a simulation
    load_state!(sim) = NL.with_raw_data(d -> copy!(sim.variables, d[j]), raw_dir, 1)

    # In-sim outputs of the simulation's longwave scheme for every column: (dT (n, npoints), olw, slwd)
    function sim_outputs(sim)
        dT, olw, slwd = zeros(Float32, n, npoints), zeros(Float32, npoints), zeros(Float32, npoints)
        for ij in 1:npoints
            olw[ij], slwd[ij], _ = NL.fill_targets!(view(dT, :, ij), ij, sim.variables, sim.model)
        end
        return (; dT, olw, slwd)
    end



    ### 1) Offline forward pass == in-sim forward pass
    @testset "column_io targets == OBLW in-sim" begin

        sim = new_sim(oblw())
        load_state!(sim)
        out = sim_outputs(sim)

        @test out.dT   == permutedims(cio.fields.dT[:, :, j+1])
        @test out.olw  == cio.fields.olw[:, j+1]
        @test out.slwd == cio.fields.slwd[:, j+1]
    end


    @testset "offline == in-sim: $(emulator) + $(of_name)" for (emulator, of_name) in EMULATOR_CONFIGS

        # Emulator inside a simulation at state j (ConstLW gets nonzero parameters, else it only returns means)
        em = test_emulator(emulator, of_name)
        if emulator === :const
            em = NL.update_ps(em, 0.5f0 .* randn(Xoshiro(2), Float32, length(em.ps)))
        end
        sim = new_sim(em)
        load_state!(sim)
        em = sim.model.longwave_radiation                       # the initialized emulator (flux_to_dT set)

        # Offline: the training set of state j, as setup_target builds it
        consts = (; center = em.zscore.center, flux_to_dT = NL.flux_to_dT_fac(sim.model))
        set    = NL.extract_set(cio.fields, em, j+1:j+1, NL.area_weights(SG), consts)

        # Inputs: the in-sim input vector of a column == its column in the offline input matrix
        if em isa NeuralLW
            X = similar(em.input_buffer)
            for ij in (1, npoints ÷ 2, npoints)
                NL.fill_inputs!(X, em.input_spec, ij, sim.variables, sim.model, em)
                @test NL.zscore(X, em.zscore.input_mean, em.zscore.input_std) ≈ set.X[:, ij] rtol = 1e-6
            end
        end

        # Outputs: decoded offline == written in-sim
        nn, st, zs, of = NL.offline_parts(em)
        Y       = NL.inv_zscore(NL.apply_offline(em.ps, nn, st, set.X), zs.output_mean, zs.output_std)
        offline = NL.decode(of, Y, set.col, set.consts)
        online  = sim_outputs(sim)

        @test online.dT   ≈ offline.dT   rtol = 1e-4
        @test online.olw  ≈ offline.olw  rtol = 1e-4
        @test online.slwd ≈ offline.slwd rtol = 1e-4
    end



    ### 2) Linear/Planck coefficient fits decode back to the targets (Y-ordering trap)
    #   Stacking the fitted coefficients in the order decode reads them must reproduce the targets;
    #   swapped olw/slwd coefficients would give errors of ~20 %.
    @testset "fit_coeffs -> decode: $(nameof(typeof(of)))" for of in (LinearOutput(), PlanckOutput())

        fit = fit_coeffs(of, cio)
        c   = fit.coeffs
        Y   = vcat(permutedims(c.t1), permutedims(c.t2),
                   permutedims(c.o1), permutedims(c.o2), permutedims(c.o3),
                   permutedims(c.s1), permutedims(c.s2), permutedims(c.s3))

        col = (; T_prof = permutedims(cio.fields.T[:, :, j+1]), ps = cio.fields.ps[:, j+1], slwu = cio.fields.slwu[:, j+1])
        out = NL.decode(of, Y, col, (; center = (; T = Float32.(fit.center.T)), flux_to_dT = nothing))

        @test relerr(out.olw,  cio.fields.olw[:, j+1])  < 1e-2
        @test relerr(out.slwd, cio.fields.slwd[:, j+1]) < 1e-2
        @test relerr(out.dT,   permutedims(cio.fields.dT[:, :, j+1])) < 0.5          # swapped t1/t2 gives >> 1
    end



    ### 3) Handover: stored (offline-trained) emulator -> online simulations
    @testset "handover offline -> online" begin

        # "Trained" emulator: random parameters, stored and loaded as run_training / stage_training do
        em0      = test_emulator(:mlp, :planck)
        p, re    = Optimisers.destructure(em0.ps)
        em_train = NL.update_ps(em0, re(p .+ 0.1f0 .* randn(Xoshiro(3), Float32, length(p))))

        tmp = mktempdir()
        NL.save(em_train; dir = tmp, file = "emulator.jld2")
        em_loaded = NL.load(; dir = tmp, file = "emulator.jld2")

        # Continuation check: passes for the matching config, errors for a mismatch
        config = (; emulator_type = :NeuralLW, output_form = PlanckOutput(), inputs = INPUT_NAMES, ZSCORE...)
        @test isnothing(check_continuation(em_loaded, config))
        @test_throws ErrorException check_continuation(em_loaded, merge(config, (; output_form = LinearOutput())))
        @test_throws ErrorException check_continuation(em_loaded, merge(config, (; inputs = [:T, :ps])))
        @test_throws ErrorException check_continuation(em_loaded, merge(config, (; zscore_unit = "test")))

        # Online simulations carry exactly the stored parameters, with initialized flux factors
        sims = NL.setup_simulations(SG, (; model = PrimitiveWetModel, target = oblw()), em_loaded)
        lw   = sims.emulator.model.longwave_radiation
        @test flat(lw.ps) == flat(em_train.ps)
        @test lw.flux_to_dT == NL.flux_to_dT_fac(sims.emulator.model)
        @test sims.target.model.longwave_radiation isa OneBandLongwave
    end



    ### 4) update_ps reaches the simulation (the pattern of training_online), without aliasing
    @testset "update_ps -> simulation" begin

        sim = new_sim(test_emulator(:mlp, :planck))
        load_state!(sim)
        em_old = sim.model.longwave_radiation
        out_old = sim_outputs(sim)

        # New parameters, swapped in with @set as training_online does
        p, re  = Optimisers.destructure(em_old.ps)
        em_new = NL.update_ps(em_old, re(p .+ 0.1f0 .* randn(Xoshiro(4), Float32, length(p))))
        sim_new = @set sim.model.longwave_radiation = em_new

        # The new simulation uses the new parameters, the old one still the old ones
        @test flat(sim_new.model.longwave_radiation.ps) == flat(em_new.ps)
        @test sim_outputs(sim_new).olw != out_old.olw
        @test sim_outputs(sim).olw == out_old.olw
        @test flat(em_old.ps) == p
    end



    ### 5) Online training loop without AD (zero gradients: runs everything but Enzyme)
    @testset "online loop without AD" begin

        n_seg_0 = 3
        tc = TrainConfigOnline(;
            unit           = "test_online_no_ad",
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
            loss_config    = LossConfig(; spectral_grid = SG, ZSCORE..., n_seg_0, dt_sec = Leapfrog(SG).Δt,
                                          loss_weights = (; T = 1f0, olw = 1f0, slwd = 1f0)),
            t_spinup       = Hour(6),
            n_starts       = 2,
            n_updates      = 2,
            n_accum        = 2,
            n_block        = 1,
            n_warmup       = 1,
            ema_decay      = 0.5f0,
            n_seg_0,
            n_seg_inc      = 1,
            n_seg_max      = n_seg_0 + 1,
            n_seg_val      = n_seg_0,
            n_gap          = 2,
            fac_pert_T     = 1f0,
            fac_pert_q     = 0.1f0,
            do_autodiff    = false,
        )

        em0 = test_emulator(:mlp, :planck)
        em  = run_training(SG, em0, tc)

        train = NL.csv_read(; dir = tc.dir, file = "training.csv")
        @test size(train, 1) == tc.n_starts * tc.n_updates * tc.n_accum
        @test all(isfinite, train.loss_total)
        @test all(train.loss_total .> 0)                            # an untrained emulator is not OBLW
        @test flat(em.ps) == flat(em0.ps)                           # zero gradients leave the parameters
        @test isfile(joinpath(tc.dir, "emulator.jld2"))
    end
end
