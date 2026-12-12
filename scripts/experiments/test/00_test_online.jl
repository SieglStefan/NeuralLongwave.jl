### TEST: ONLINE TRAINING (runs locally in minutes)
###
### Tiny MLPs trained online from the QUICK restart states of scripts/setup/OBLW.jl (OBLW_test):
###     - test_online_no_autodiff   the loop without Enzyme (minutes)
###     - test_online_autodiff      the full Enzyme path (~20 min compile), only when asked for:
###                                     ENV["JOB"] = "test 00_test_online training 1"; include("scripts/run.jl")
###     ENV["JOB"] = "test 00_test_online training 0"; include("scripts/run.jl")





# Target and its evaluation protocol (no rollouts here)
TARGET = TARGETS.OBLW
EVAL   = EVAL_OBLW


# Training defaults of every unit (a unit overrides single keys)
TRAINING = (;

    # General
    seed            = 5000,
    overwrite       = true,
    truncation      = 32,
    nlayers         = 8,
    TARGET...,                                  # target scheme and its constants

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

    # Online training: differentiating through the SW timestepping
    mode            = :online,
    loss_weights    = (; T = 1f0, olw = 1f0, slwd = 1f0),
    model           = PrimitiveWetModel,
    t_spinup        = Day(1),
    restart_scheme  = "OBLW_test",
    restart_unit    = "default",
    restarts        = [(run, season) for season in 1:2 for run in 2:3],
    val_restarts    = [(1, 1)],

    # Learning
    eta0            = 5f-4,
    eta_decay       = 0.9f0,
    clip_norm       = 1f0,
    weight_decay    = 0f0,

    # Training loop
    n_starts        = 2,
    n_updates       = 2,
    n_accum         = 2,
    n_block         = 1,
    n_warmup        = 1,
    ema_decay       = 0.9f0,
    n_seg_0         = 5,
    n_seg_inc       = 1,
    n_seg_max       = 6,
    n_seg_val       = 5,
    n_gap           = 1,

    # Perturbation
    fac_pert_T      = 2f0,
    fac_pert_q      = 0.2f0,

    # Autodiff
    do_autodiff     = true,
)


# Units
UNITS = (;
    test_online_no_autodiff = (; do_autodiff = false),
    test_online_autodiff    = (; do_autodiff = true),
)


# Tasks of every stage
TASKS = (;
    training = trained(UNITS),
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
