### TEST: OFFLINE TRAINING + WEATHER + CLIMATE + TIMING (runs locally in minutes)
###
### Two tiny emulators (MLP, LSTM) trained offline on the QUICK data of scripts/setup/OBLW.jl (OBLW_test),
### rolled out and timed like a production experiment. Needs the QUICK setup first:
###     QUICK = true + every step in RUN, then     ENV["JOB"] = "setup OBLW all";       include("scripts/run.jl")
###                                                ENV["JOB"] = "test 00_test_offline all"; include("scripts/run.jl")





# Target and a tiny evaluation protocol on the OBLW_test data
TARGET = TARGETS.OBLW
EVAL   = (;
    weather = merge(EVAL_OBLW.weather, (; raw_scheme = "OBLW_test", trajs = 1:2, horizon_days = 2, n_starts = 1, field_days = [1, 2])),
    climate = merge(EVAL_OBLW.climate, (; restart_scheme = "OBLW_test", restarts = [(4, 1), (5, 1)], n_years = 2, year_days = 3)),
    timing  = merge(EVAL_OBLW.timing,  (; restart_scheme = "OBLW_test", n_warmup = 2, n_sweep_rounds = 10, n_step_rounds = 5)),
)


# Training defaults of every unit (a unit overrides single keys)
TRAINING = (;

    # General
    seed            = 5000,
    overwrite       = true,
    truncation      = 32,
    nlayers         = 8,
    TARGET...,

    # Emulator
    emulator_type   = :NeuralLW,
    output_form     = PlanckOutput(),
    inputs          = [:T, :sinlat2, :ps, :Usfc],
    zscore_scheme   = "OBLW_test",
    zscore_unit     = "default",

    # Architecture
    arch_type       = :MLP,
    n_hidden        = 1,
    width           = 16,
    act             = tanh,

    # Warm start (nothing = build a fresh emulator)
    init_experiment = nothing,
    init_series     = nothing,
    init_unit       = nothing,

    # Offline training
    mode            = :offline,
    loss_weights    = (; olw = 1f0, slwd = 1f0, dT = 1f0),
    target_scheme   = "OBLW_test",
    target_unit     = "training_data",
    target_trajs    = 1:4,
    n_val_trajs     = 1,

    # Learning
    eta0            = 1f-2,
    eta_decay       = 0.9f0,
    clip_norm       = 1f0,
    weight_decay    = 0f0,
    n_epochs        = 2,
    n_batches       = 5,
    batchsize       = 256,
)


# Units: baseline, a MLP and a LSTM with RelFluxOutput
UNITS = (;
    b_OBLW    = (; baseline = :OBLW),
    test_mlp  = (;),
    test_lstm = (; arch_type = :LSTM, output_form = RelFluxOutput()),
)


# Tasks of every stage
TASKS = (;
    training = trained(UNITS),
    weather  = collect(keys(UNITS)),
    climate  = trained(UNITS),
    timing   = [collect(keys(UNITS))],
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
