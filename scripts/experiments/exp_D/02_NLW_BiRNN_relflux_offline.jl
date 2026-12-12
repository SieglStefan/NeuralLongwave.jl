### EXPERIMENT D - 02: NeuralLW BiRNN OFFLINE with RelFluxOutput (cell and width sweep)
###
### Questions:
###     - Does predicting the net fluxes relative to the surface emission (F_k / slwu, per-interface z-score)
###       fix the SLWD/OLW weakness of the BiRNN in D 01?
###       (offline test 10-19: LSTM W64 val loss -30 %, robust over 2 seeds; does NOT help the flux MLP of exp_C)
###
### Sweep: (2 x 3)
###     - Cell:         vanilla (:RNN), LSTM (:LSTM)
###     - Width:        16, 32, 64 (hidden state carried between the layers)
###
### Baselines (not trained, built from a recipe):
###     - b_OBLW        the target: weather sanity check (RMSE exactly 0), timing reference
###                     (its climate is results/OBLW/climate_ref, the noise floor results/OBLW/climate_noise)
###
### Stages:
###     bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline all         training, then weather + climate + timing
###     bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline --list      every task of every stage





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
    output_form     = RelFluxOutput(),          # output form of the emulator
    inputs          = [:T, :sinlat2, :ps, :Usfc],   # input names of the network (provably complete for OBLW)
    zscore_scheme   = "OBLW",                   # zscore statistics: data/zscore/<zscore_scheme>/<zscore_unit>/
    zscore_unit     = "default",

    # Architecture
    arch_type       = :LSTM,                    # architecture type (MLP, RNN or LSTM)
    n_hidden        = 2,                        # number of hidden layers (MLP only)
    width           = 32,                       # width of the hidden layers (RNN: hidden state)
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


# Recurrent cells and width axis of the sweep, unit name -> arch type
CELLS  = (; rnn = :RNN, lstm = :LSTM)
WIDTHS = (16, 32, 64)           # width of the hidden state


# Units: baseline and one trained unit per (cell, width), e.g. lstm_w032
UNITS = (;
    b_OBLW = (; baseline = :OBLW),
    (Symbol("$(cell)_w$(lpad(width, 3, '0'))") => (; arch_type = CELLS[cell], width) for cell in keys(CELLS) for width in WIDTHS)...,
)


# Tasks of every stage (one entry = one job, a vector of units = one job running all of them)
TASKS = (;
    training = trained(UNITS),
    weather  = collect(keys(UNITS)),
    climate  = trained(UNITS),
    timing   = [collect(keys(UNITS))],          # first unit = reference of every runtime
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
