### TEST: re-run ONE weather rollout with the current (batched) code
###
### Rolls out the stored emulator exp_B/01_NLW_MLP_offline/planck_w064_h2 again (BatchedLW) with the settings of
### its original weather leg (info_weather.toml) and stores it NEXT TO the original, in rollout_recreate/.
### Expected: not bit-identical (summation order -> round-off -> chaos), but the same skill within the error bars.
###
### On the HPC from the repo root:
###     sbatch --partition=standard --qos=short --mem=64G --time=24:00:00 --job-name=recreate_rollout \
###            --wrap="module load julia/1.10.10 && OPENBLAS_NUM_THREADS=1 julia --project=. scripts/experiments/test/recreate_weather_rollout.jl"

using NeuralLongwave
using SpeedyWeather
using Random



# Unit to roll out again
EXP, SER, UNIT = "exp_B", "01_NLW_MLP_offline", "planck_w064_h2"

# Same grid and seed as the original rollout
spectral_grid = SpectralGrid(truncation = 32, nlayers = 8)
Random.seed!(7000)


# Stored emulator, run batched (as the rollout stage does now)
emulator = NeuralLongwave.load(; dir = emulator_dir(EXP, SER, UNIT), file = "emulator.jld2")
scheme   = BatchedLW(emulator, spectral_grid)

# Output folder next to the original rollout
dir = mkpath(joinpath(dirname(rollout_dir(EXP, SER, UNIT)), "rollout_recreate"))


# Weather leg only, settings of the original (scripts/defaults/rollout.jl: roll_oblw + roll_weather)
generate_rollout(;
    dir      = dir,
    scheme   = scheme,
    climate  = nothing,
    weather  = (;
        raw_dir      = raw_data_dir("OBLW", "03_reference", "weather"),
        trajs        = 1:2,
        probes       = WEATHER_PROBES,
        horizon_days = 14,
        n_starts     = 26,
        field_days   = [1, 3, 7, 14],
    ),
)
