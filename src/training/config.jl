### Training Configuration structs
###
### Structs for holding the training configuration parameters for offline and online training
###
### No field has a default: every value is set in the experiment file (scripts/experiments/, one place only)





# Struct holding offline training parameters (other parameters defined in the target data, generated from derive_column_io())
@kwdef struct TrainConfigOffline
    unit::String                        # name of the training run
    dir::String                         # directory for storing training runs
    seed::Int                           # seed for RNG

    target_scheme::String               # scheme of the target dataset
    target_unit::String                 # name of the target dataset unit

    target_trajs::AbstractVector{Int}   # raw data trajectories of the column IO dataset used for training and validation
    n_val_trajs::Int                    # number of trajectories held out for validation (the last ones, rest for training)

    eta0::Float32                       # initial learning rate
    eta_decay::Float32                  # learning rate decay after each epoch
    clip_norm::Float32                  # clip norm for gradients
    weight_decay::Float32               # weight decay for parameters
    loss_config::LossConfig             # weighting and normalization of the loss

    n_epochs::Int                       # number of epochs for training
    n_batches::Int                      # number of batches per epoch
    batchsize::Int                      # training batch size (number of samples per update)
end



# Struct holding online training parameters
@kwdef struct TrainConfigOnline
    unit::String                        # name of the training run
    dir::String                         # directory for storing training runs
    seed::Int                           # seed for RNG

    model::Type                         # model used for training
    target::Any                                 # target LW scheme (any scheme, e.g. ABR is no SW AbstractLongwave)

    restart_scheme::String              # scheme of the restart state data
    restart_unit::String                # name of the restart state data
    restarts::AbstractVector{Tuple{Int,Int}}        # (run, season) restart states of the reference trajectories
    val_restarts::AbstractVector{Tuple{Int,Int}}    # (run, season) restart states of the validation states

    eta0::Float32                       # learning rate after the warm-up
    eta_decay::Float32                  # learning rate decay after each block
    clip_norm::Float32                  # clip norm for gradients
    weight_decay::Float32               # weight decay for parameters
    loss_config::LossConfig             # weighting and normalization of the loss

    t_spinup::Period                    # spinup time before training

    n_starts::Int                       # nr. of reference trajectories, run in parallel (odd ones driven by the emulator)
    n_updates::Int                      # nr. of emulator updates in total
    n_accum::Int                        # nr. of segments per reference trajectory and update
    n_block::Int                        # nr. of updates per block (curriculum step, learning rate decay, validation)
    n_warmup::Int                       # nr. of updates of the linear learning rate warm-up
    ema_decay::Float32                  # decay of the exponential moving average of the parameters
    n_seg_0::Int                        # nr. of steps of the first differentiation segment
    n_seg_inc::Int                      # increase of the differentiation segment per block
    n_seg_max::Int                      # maximal differentiation segment
    n_seg_val::Int                      # differentiation segment of the validation (fixed over the run)
    n_gap::Int                          # nr. of timesteps between differentiation segments (for decorrelation of gradients)

    fac_pert_T::Float32                 # additive perturbation factor for temperature
    fac_pert_q::Float32                 # multiplicative perturbation factor for humidity

    do_autodiff::Bool                   # whether to use autodiff for training
end
