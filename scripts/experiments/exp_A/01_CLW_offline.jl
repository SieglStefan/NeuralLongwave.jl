### EXPERIMENT A - 01: ConstLW OFFLINE
###
### Questions:
###     - How well does a calibrated globally CONSTANT longwave scheme perform?
###     - What role does output forms play?
###
### One unit per output form:
###     - Direct: dT_k, olw, slwd directly
###     - Linear: dT_k = a + b * T_k, olw/slwd = c + d * T_mid + e * T_bot
###     - Planck: similar to Linear, but with T^4
###
### Baselines (not trained, built from a recipe):
###     - b_OBLW        the target: weather sanity check (RMSE exactly 0), timing reference
###                     (its climate is results/OBLW/climate_ref, the noise floor results/OBLW/climate_noise)
###     - b_ZeroLW      no longwave: zero-skill floor (weather, climate, timing)
###
### Stages:
###     bash scripts/launch.sh exp_A 01_CLW_offline all         training, then weather + climate + timing
###     bash scripts/launch.sh exp_A 01_CLW_offline --list      every task of every stage
###     bash scripts/launch.sh exp_A 01_CLW_offline weather 2   a single task





# Target and its evaluation protocol (scripts/common.jl), climate shortened to 3 years
TARGET = TARGETS.OBLW
EVAL   = merge(EVAL_OBLW, (; climate = merge(EVAL_OBLW.climate, (; n_years = 3))))


# Training defaults of every unit (a unit overrides single keys)
TRAINING = (;

    # General
    seed            = 5000,                     # used seed for rng
    overwrite       = true,                     # whether an existing output folder is overwritten
    truncation      = 32,                       # truncation of the spectral grid
    nlayers         = 8,                        # number of vertical layers
    TARGET...,                                  # target scheme and its constants

    # Emulator
    emulator_type   = :ConstLW,                 # globally constant parameters, no network
    output_form     = PlanckOutput(),           # output form of the emulator
    zscore_scheme   = "OBLW",                   # zscore statistics: data/zscore/<zscore_scheme>/<zscore_unit>/
    zscore_unit     = "default",

    # Warm start (nothing = build a fresh emulator)
    init_experiment = nothing,
    init_series     = nothing,
    init_unit       = nothing,

    # Offline training
    mode            = :offline,                 # training mode
    loss_weights    = (; olw = 1f0, slwd = 1f0, dT = 1f0),      # weights of the loss terms
    target_scheme   = "OBLW",                   # target dataset: data/column_io/<target_scheme>/<target_unit>/
    target_unit     = "training_data",
    target_trajs    = 1:4,                      # raw data trajectories of the target dataset used
    n_val_trajs     = 1,                        # nr. of trajectories held out for validation (the last ones)

    # Learning
    eta0            = 1f-1,                     # initial learning rate
    eta_decay       = 0.9f0,                    # learning rate decay factor per epoch
    clip_norm       = 1f0,                      # gradient clipping norm
    weight_decay    = 0f0,                      # weight decay factor
    n_epochs        = 20,                       # number of epochs
    n_batches       = 100,                      # number of batches per epoch
    batchsize       = 1024,                     # training batch size
)


# Units: baselines and one trained unit per output form
UNITS = (;
    b_OBLW         = (; baseline = :OBLW),
    b_ZeroLW       = (; baseline = :ZeroLW),
    offline_direct = (; output_form = DirectOutput()),
    offline_linear = (; output_form = LinearOutput()),
    offline_planck = (; output_form = PlanckOutput()),
)


# Tasks of every stage (one entry = one job, a vector of units = one job running all of them)
TASKS = (;
    training = trained(UNITS),
    weather  = collect(keys(UNITS)),
    climate  = [:b_ZeroLW; trained(UNITS)],
    timing   = [collect(keys(UNITS))],          # first unit = reference of every runtime
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
