### TEST: ABR OFFLINE TRAINING + WEATHER + CLIMATE + TIMING (runs locally in ~half an hour, ABR is slow)
###
### Two tiny emulators trained offline on the QUICK data of scripts/setup/ABR.jl (ABR_test, all CO2 levels),
### rolled out at 280 ppm and timed. Needs the QUICK setup first:
###     QUICK = true + every step in RUN, then     ENV["JOB"] = "setup ABR all";           include("scripts/run.jl")
###                                                ENV["JOB"] = "test 00_test_ABR all";    include("scripts/run.jl")
### (the emulators do not see CO2 yet: no CO2 input - open)





# Target at 280 ppm and a tiny evaluation protocol on the ABR_test data of that level
TARGET = merge(TARGETS.ABR, (; co2 = ABR_CO2.co2_0280))
EVAL   = (;
    weather = merge(EVAL_ABR(:co2_0280).weather, (; raw_scheme = "ABR_test", trajs = 1:2, horizon_days = 2, n_starts = 1, field_days = [1, 2])),
    climate = merge(EVAL_ABR(:co2_0280).climate, (; restart_scheme = "ABR_test", restarts = [(4, 1)], n_years = 2, year_days = 2)),
    timing  = merge(EVAL_ABR(:co2_0280).timing,  (; restart_scheme = "ABR_test", n_warmup = 2, n_sweep_rounds = 5, n_step_rounds = 3)),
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
    inputs          = [:T, :log10q, :ps, :sst, :lst, :lf],
    zscore_scheme   = "ABR_test",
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
    target_scheme   = "ABR_test",
    target_unit     = "training_data",
    target_trajs    = 1:12,
    n_val_trajs     = 3,

    # Learning
    eta0            = 1f-2,
    eta_decay       = 0.9f0,
    clip_norm       = 1f0,
    weight_decay    = 0f0,
    n_epochs        = 2,
    n_batches       = 5,
    batchsize       = 256,
)


# Units: baseline (the ABR target), a MLP and a LSTM with RelFluxOutput
UNITS = (;
    b_ABR     = (; baseline = :ABR),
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
