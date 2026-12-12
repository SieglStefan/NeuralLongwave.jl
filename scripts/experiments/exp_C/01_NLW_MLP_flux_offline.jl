### EXPERIMENT C - 01: NeuralLW MLP OFFLINE with FluxOutput (width and depth sweep)
###
### Questions:
###     - Can a MLP predict the net fluxes at all n+1 interfaces (FluxOutput: dT, olw, slwd derived)?
###     - How does it compare to the Planck MLP of exp_B?
###
### Sweep: (3 x 2)
###     - Width:        32, 64, 128
###     - Depth:        1, 2
###
### Baselines (not trained, built from a recipe):
###     - b_OBLW        the target: weather sanity check (RMSE exactly 0), timing reference
###                     (its climate is results/OBLW/climate_ref, the noise floor results/OBLW/climate_noise)
###
### Stages:
###     bash scripts/launch.sh exp_C 01_NLW_MLP_flux_offline all         training, then weather + climate + timing
###     bash scripts/launch.sh exp_C 01_NLW_MLP_flux_offline --list      every task of every stage





# Target and its evaluation protocol (scripts/common.jl)
TARGET = TARGETS.OBLW
EVAL   = EVAL_OBLW


# Training defaults of every unit (a unit overrides single keys)
TRAINING = (;

    # General
    seed            = 5000,                     # used seed for rng
    overwrite       = true,                     # whether an existing output folder is overwritten
    truncation      = 32,                       # truncation of the spectral grid
    nlayers         = 8,                        # number of vertical layers
    TARGET...,                                  # target scheme and its constants

    # Emulator
    emulator_type   = :NeuralLW,                # neural network emulator
    output_form     = FluxOutput(),             # output form of the emulator
    inputs          = [:T, :sinlat2, :ps, :Usfc],   # input names of the network (provably complete for OBLW)
    zscore_scheme   = "OBLW",                   # zscore statistics: data/zscore/<zscore_scheme>/<zscore_unit>/
    zscore_unit     = "default",

    # Architecture
    arch_type       = :MLP,                     # architecture type (MLP, RNN or LSTM)
    n_hidden        = 2,                        # number of hidden layers (MLP only)
    width           = 32,                       # width of the hidden layers
    act             = tanh,                     # activation function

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
    eta0            = 1f-2,                     # initial learning rate
    eta_decay       = 0.9f0,                    # learning rate decay factor per epoch
    clip_norm       = 1f0,                      # gradient clipping norm
    weight_decay    = 0f0,                      # weight decay factor
    n_epochs        = 60,                       # number of epochs
    n_batches       = 100,                      # number of batches per epoch
    batchsize       = 1024,                     # training batch size
)


# Architecture axes of the sweep
WIDTHS = (32, 64, 128)          # width of the hidden layers
DEPTHS = (1, 2)                 # number of hidden layers


# Units: baseline and one trained unit per (width, depth), e.g. flux_w064_h2
UNITS = (;
    b_OBLW = (; baseline = :OBLW),
    (Symbol("flux_w$(lpad(width, 3, '0'))_h$(depth)") => (; width, n_hidden = depth) for width in WIDTHS for depth in DEPTHS)...,
)


# Tasks of every stage (one entry = one job, a vector of units = one job running all of them)
TASKS = (;
    training = trained(UNITS),
    weather  = collect(keys(UNITS)),
    climate  = trained(UNITS),
    timing   = [collect(keys(UNITS))],          # first unit = reference of every runtime
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
