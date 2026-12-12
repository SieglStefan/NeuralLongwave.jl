### EXPERIMENT B - 02: NeuralLW MLP ONLINE LEARNING RATE SEARCH (fine tuning of an offline MLP)
###
### Questions:
###     - Which learning rate does online training of a warm-started offline MLP tolerate
###       (parallel starts, warm-up, n_seg curriculum, parameter average, validation)?
###     - Readout: validation_online.csv relative to update 0 and to the frozen control (eta0 = 0), disp in training.csv
###
### Sweep: (1 x 4)
###     - Planck, width 64, depth 2, warm started from 01_NLW_MLP_offline
###     - eta0:         0 (frozen control), 5e-4, 1e-3, 5e-3
###
### No rollouts: the chosen learning rate is rolled out with three seeds in 03_NLW_MLP_online
###
### Stages:
###     bash scripts/launch.sh exp_B 02_NLW_MLP_eta training     ONE job, the units share one Enzyme compilation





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
    output_form     = PlanckOutput(),           # output form of the emulator
    inputs          = [:T, :sinlat2, :ps, :Usfc],   # input names of the network (provably complete for OBLW)
    zscore_scheme   = "OBLW",                   # zscore statistics: data/zscore/<zscore_scheme>/<zscore_unit>/
    zscore_unit     = "default",

    # Architecture (of the warm start)
    arch_type       = :MLP,                     # architecture type (MLP, RNN or LSTM)
    n_hidden        = 2,                        # number of hidden layers (MLP only)
    width           = 64,                       # width of the hidden layers
    act             = tanh,                     # activation function

    # Warm start from the offline MLP
    init_experiment = "exp_B",
    init_series     = "01_NLW_MLP_offline",
    init_unit       = "planck_w064_h2",

    # Online training: differentiating through the SW timestepping
    mode            = :online,                  # training mode
    loss_weights    = (; T = 1f0, olw = 1f0, slwd = 1f0),       # weights of the loss terms
    model           = PrimitiveWetModel,        # used SW model
    t_spinup        = Day(30),                  # spinup time before training
    restart_scheme  = "OBLW",                   # restart states: data/restart_states/<restart_scheme>/<restart_unit>/
    restart_unit    = "default",
    restarts        = TRAIN_RESTARTS,           # (run, season) restart states the reference trajectories start from
    val_restarts    = VAL_RESTARTS,             # (run, season) restart states of the fixed validation states

    # Learning
    eta0            = 5f-4,                     # initial learning rate
    eta_decay       = 0.9f0,                    # learning rate decay factor per block
    clip_norm       = 1f0,                      # gradient clipping norm
    weight_decay    = 0f0,                      # weight decay factor

    # Training loop
    n_starts        = 10,                       # nr. of reference trajectories, run in parallel (odd ones driven by the emulator)
    n_updates       = 50,                       # nr. of emulator updates in total (reaches n_seg_max = 30 at update 41)
    n_accum         = 1,                        # nr. of segments per reference trajectory and update (10 segments, half of production)
    n_block         = 10,                       # nr. of updates per block (curriculum step, learning rate decay, validation)
    n_warmup        = 10,                       # nr. of updates of the linear learning rate warm-up
    ema_decay       = 0.9f0,                    # decay of the parameter average (the returned emulator)
    n_seg_0         = 10,                       # nr. of steps of the first differentiation segment
    n_seg_inc       = 5,                        # increase of the segment per block
    n_seg_max       = 30,                       # maximal segment length
    n_seg_val       = 30,                       # segment length of the validation (fixed over the run)
    n_gap           = 50,                       # nr. of timesteps between differentiation segments

    # Perturbation
    fac_pert_T      = 2f0,                      # additive perturbation factor for temperature
    fac_pert_q      = 0.2f0,                    # multiplicative perturbation factor for humidity

    # Autodiff
    do_autodiff     = true,                     # whether Enzyme.autodiff is used
)


# Swept learning rates, unit name suffix -> eta0
ETAS = (; eta0 = 0f0, eta5e4 = 5f-4, eta1e3 = 1f-3, eta5e3 = 5f-3)

# Units: one per learning rate, e.g. planck_w064_h2_eta5e4
UNITS = (; (Symbol("planck_w064_h2_$(eta)") => (; eta0 = ETAS[eta]) for eta in keys(ETAS))...)


# Tasks of every stage: ONE training job for all units (one Enzyme compilation)
TASKS = (;
    training = [trained(UNITS)],
)


PLAN = experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)
