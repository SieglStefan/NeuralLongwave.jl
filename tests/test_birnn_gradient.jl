### BiRNN gradient check (offline, no simulation, a few minutes of Enzyme compile per emulator)
###
### Why: the offline BiRNNs of exp_D trained far worse than the MLPs (LSTM barely learned at all).
### This checks, per parameter group, whether the Enzyme gradient of the offline loss matches a
### finite difference - a group with a wrong or missing gradient shows up as a mismatch or as zeros.
###         - 1) Zero entries of the gradient per parameter group
###         - 2) Enzyme directional derivative vs central finite difference, per parameter group
###
### The MLP + FluxOutput is the reference (its gradient path is the one exp_C trained with).
###
### Run alone: julia --project=. tests/test_birnn_gradient.jl

@isdefined(SG) || include("setup.jl")





### Helpers on parameter trees

# Every array of a parameter tree with its path, e.g. (:cell_up, :weight) => array
leaves(x::AbstractArray, path) = [path => x]
leaves(x::NamedTuple, path)    = reduce(vcat, [leaves(x[k], (path..., k)) for k in keys(x)]; init = Pair[])

# Copy of a parameter tree with the array at path replaced by v
with_leaf(x::AbstractArray, path, v) = v
with_leaf(x::NamedTuple, path, v)    = merge(x, NamedTuple{(first(path),)}((with_leaf(x[first(path)], Base.tail(path), v),)))

# Scalar product of two parameter trees
tree_dot(a::AbstractArray, b::AbstractArray) = dot(a, b)
tree_dot(a::NamedTuple, b::NamedTuple)       = sum((tree_dot(a[k], b[k]) for k in keys(a)); init = 0f0)





@testset "BiRNN gradient: $(emulator) + $(of_name)" for (emulator, of_name) in ((:lstm, :flux), (:lstm, :relflux), (:birnn, :flux), (:mlp, :flux))

    # Small emulator and one batch of real training columns
    em = test_emulator(emulator, of_name; width = 8)

    loss_config = LossConfigOffline(; ZSCORE..., loss_weights = (; olw = 1f0, slwd = 1f0, dT = 1f0))
    tc = TrainConfigOffline(;
        unit = "gradcheck", dir = mktempdir(), seed = 1,
        target_scheme = TARGET_DATA.scheme, target_unit = TARGET_DATA.unit,
        target_trajs = 1:2, n_val_trajs = 1,
        eta0 = 1f-3, eta_decay = 1f0, clip_norm = 1f0, weight_decay = 0f0,
        loss_config, n_epochs = 1, n_batches = 1, batchsize = 256,
    )
    train_set, _ = NL.setup_target(tc, em)
    batch = NL.take_batch(train_set, 1:256)
    lc    = NL.batch_config(loss_config, batch)

    # Loss as a function of the parameters (everything else fixed)
    parts = NL.offline_parts(em)
    loss_at(ps) = NL.loss_offline(ps, parts..., batch, lc)

    # Enzyme gradient
    grads = NL.compute_gradients(tc, em, batch)
    @test isfinite(NL.tree_l2norm(grads))


    ### 1) Zero entries per parameter group (a group without any gradient never learns)
    @testset "no dead parameter group" begin
        for (path, g) in leaves(grads, ())
            frac_zero = count(iszero, g) / length(g)
            @info "gradient $(join(path, '.'))" size = size(g) norm = norm(g) frac_zero
            @test frac_zero < 0.5
        end
    end


    ### 2) Enzyme directional derivative == central finite difference, per parameter group
    @testset "matches finite difference" begin
        zero_ps = NL.tree_scale(em.ps, 0f0)

        for (path, p) in leaves(em.ps, ())

            # Random unit direction in this parameter group only
            d_leaf = normalize(randn(Xoshiro(7), Float32, size(p)))
            d      = with_leaf(zero_ps, path, d_leaf)

            # Enzyme: directional derivative, finite differences for a sweep of step sizes
            ad  = tree_dot(grads, d)
            hs  = (3f-2, 1f-2, 3f-3)
            fds = [(loss_at(NL.tree_add(em.ps, NL.tree_scale(d, h))) -
                    loss_at(NL.tree_add(em.ps, NL.tree_scale(d, -h)))) / (2h) for h in hs]

            @info "directional derivative $(join(path, '.'))" enzyme = ad finite_differences = fds
            @test ad ≈ fds[2] rtol = 0.05 atol = 1f-6
        end
    end
end
