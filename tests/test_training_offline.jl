### Offline training tests
###
### A short offline training of every tested (emulator, output form) pair on the stored OBLW column_io data
### (data/column_io/OBLW/training_data, trajectories 1 and 2)
###         - 1) The full run_training path runs, logs and plots
###         - 2) The validation loss decreases and the parameters change
###         - 3) The stored emulator loads back identically and passes check_continuation

@isdefined(SG) || include("setup.jl")





@testset "offline training: $(emulator) + $(of_name)" for (emulator, of_name) in EMULATOR_CONFIGS

    dir = mktempdir()
    em0 = test_emulator(emulator, of_name)

    loss_config = LossConfigOffline(; ZSCORE..., loss_weights = (; olw = 1f0, slwd = 1f0, dT = 1f0))

    tc = TrainConfigOffline(;
        unit          = "test_$(emulator)_$(of_name)",
        dir,
        seed          = 1,
        target_scheme = TARGET_DATA.scheme,
        target_unit   = TARGET_DATA.unit,
        target_trajs  = 1:2,
        n_val_trajs   = 1,
        eta0          = 3f-3,
        eta_decay     = 1f0,
        clip_norm     = 1f0,
        weight_decay  = 0f0,
        loss_config,
        n_epochs      = 2,
        n_batches     = 50,
        batchsize     = 256,
    )

    # Validation loss of an emulator on the whole validation set
    _, val_set = NL.setup_target(tc, em0)
    val_loss(em) = NL.loss_offline(em.ps, NL.offline_parts(em)..., val_set, NL.batch_config(loss_config, val_set))


    ### 1) Full training path
    em = run_training(SG, em0, tc)

    @test isfile(joinpath(dir, "emulator.jld2"))
    @test isfile(joinpath(dir, "training.csv"))
    @test isfile(joinpath(dir, "validation.csv"))
    @test !isempty(readdir(joinpath(dir, "train_plots")))

    train = NL.csv_read(; dir, file = "training.csv")
    val   = NL.csv_read(; dir, file = "validation.csv")
    @test size(val, 1) == tc.n_epochs
    @test all(isfinite, train.loss_total)
    @test all(isfinite, val.loss_total)


    ### 2) Learning happened
    flat(ps) = first(Optimisers.destructure(ps))

    @test val_loss(em) < val_loss(em0)
    @test flat(em.ps) != flat(em0.ps)


    ### 3) Stored emulator == returned emulator
    em_loaded = NL.load(; dir, file = "emulator.jld2")

    @test typeof(em_loaded) == typeof(em)
    @test flat(em_loaded.ps) == flat(em.ps)

    # Identical offline forward pass
    X = randn(Xoshiro(1), Float32, length(em.zscore.input_mean), 5)
    nn, st, _, _ = NL.offline_parts(em)
    nn_l, st_l, _, _ = NL.offline_parts(em_loaded)
    @test NL.apply_offline(em_loaded.ps, nn_l, st_l, X) == NL.apply_offline(em.ps, nn, st, X)

    # Can be continued under the configuration it was built with
    config = (; emulator_type = nameof(typeof(em)), output_form = OUTPUT_FORMS[of_name], inputs = INPUT_NAMES, ZSCORE...)
    @test isnothing(check_continuation(em_loaded, config))
end
