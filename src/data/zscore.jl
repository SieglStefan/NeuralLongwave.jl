### Zscore functions
###
### Structs and functions for doing zscore transformations





### Transformations

# Calculate the z-score transformation of x
@inline zscore(x, μ, σ) = (x .- μ) ./ σ

# Calculate the inverse z-score transformation of z
@inline inv_zscore(z, μ, σ) = z .* σ .+ μ










### Struct Definition

# Struct holding zscore parameters
struct ZScoreStats{VI,VO,C}
    input_mean::VI          # input means, in the order of the emulator's input spec
    input_std::VI           # input stds

    output_mean::VO         # output means, in the order decode expects
    output_std::VO          # output stds
    center::C               # predictor center of the output form

    zscore_name::String     # name of the stats file
end

# Convenience constructor loading pre-calculated stats
#   - pooled: one mean/std per profile (all layers/interfaces together) instead of one per level, for
#     weight-shared architectures (BiRNN): they must see absolute values and level-to-level differences,
#     which a per-level normalization removes (an MLP undoes it with its per-input weights)
function ZScoreStats(zscore_scheme::String, zscore_unit::String, input_spec, output_form; pooled = false)

    # Load zscore stats
    data = load(; dir=zscore_dir(zscore_scheme, zscore_unit), file="zscore.jld2")


    # Collect input mean and std in the order of input_spec
    input_mean, input_std = collect_zscore(data.fields, keys(input_spec); pooled)


    # Collect output mean and std in the order decode expects
    group = data[output_group(output_form)]
    output_mean, output_std = collect_zscore(group, output_keys(output_form); pooled = pooled && pool_outputs(output_form))

    # Collect predictor center of the output form
    center = collect_center(group)


    return ZScoreStats(input_mean, input_std, output_mean, output_std, center, "$(zscore_scheme)_$(zscore_unit)")
end










### Collect zscore stats

# Collects zscore mean and std from a given group for a list of names
#   - pooled: profiles (more than one level) get one mean/std for all their levels
function collect_zscore(group, names; pooled = false)

    # Prepare mean and std containers
    mean = Float32[]
    std  = Float32[]

    # Collect mean/std for each var in names
    for var in names

        # Throw error if var is not represented in the stats file
        if !haskey(group, var)
            error("Zscore stats have no $var entry! Available: $(keys(group)).")
        end

        # Mean and std of this variable (a scalar, or one value per level of a profile)
        mean_var = Float32.(group[var].mean)
        std_var  = Float32.(group[var].std)

        # Pool a profile over its levels if requested
        if pooled && length(mean_var) > 1
            mean_var, std_var = pool_levels(mean_var, std_var)
        end

        # Append mean and std container
        append!(mean, mean_var)
        append!(std,  std_var)
    end

    return mean, std
end


# One mean and std for a whole profile from its per-level stats (every level weighted equally)
#   - exact for equally many samples per level (every column has all levels):
#     total variance = mean of the per-level variances + variance of the per-level means
function pool_levels(mean_level, std_level)

    # Number of levels
    n_level = length(mean_level)

    # Pooled mean and variance
    mean_pooled = sum(mean_level) / n_level
    var_pooled  = sum(std_level .^ 2 .+ (mean_level .- mean_pooled) .^ 2) / n_level

    # The pooled values repeated for every level (same layout as the per-level stats)
    return fill(mean_pooled, n_level), fill(sqrt(var_pooled), n_level)
end

# Collects center of predictors
function collect_center(group)

    # Check if group has a :center entry
    haskey(group, :center) || return nothing

    # Return center of predictors
    return (; T = Float32.(group.center.T))
end
