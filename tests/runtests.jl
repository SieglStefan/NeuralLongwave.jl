### NeuralLongwave test suite
###
### Run from the repo root (the folder is tests/, not test/, so Pkg.test() does not find it):
###
###     julia --project=. tests/runtests.jl
###
### Single files run on their own as well, e.g.   julia --project=. tests/test_sim_handling.jl
###
### Needs the stored data: data/zscore/OBLW/default, data/restart_states/OBLW/default,
### data/column_io/OBLW/training_data





### Switches
test_AD    = true                  # true: also run the online training with Enzyme (~1 h compile per pair)
AD_configs = [(:mlp, :planck)]      # (emulator, output form) pairs trained online, e.g. [(:mlp, :planck), (:birnn, :flux)]





include("setup.jl")

@testset "NeuralLongwave" begin

    ### Short tests (< 30 min)
    include("test_units.jl")                # pure functions: flux conversion, decode, zscore, loss, maps
    include("test_sw_interface.jl")         # every SpeedyWeather internal the package touches
    include("test_sim_handling.jl")         # restarts, leapfrog spinup, scaling, perturbation
    include("test_rollout.jl")              # raw data -> weather/climate rollouts, OBLW zero difference
    include("test_training_offline.jl")     # offline training of every (emulator, output form) pair
    include("test_offline_online.jl")       # offline == in-sim, handover, update_ps, online loop without AD
    include("test_batched.jl")              # BatchedLW == per-column NeuralLW, fused LSTM cell == vector cell


    ### Long tests (AD)
    if test_AD
        include("test_training_online.jl")
    else
        @info "Skipping online training with AD (test_AD = false)"
    end
end
